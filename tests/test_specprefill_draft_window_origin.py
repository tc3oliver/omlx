# SPDX-License-Identifier: Apache-2.0
"""Draft prefix-cache reuse across moves of the SpecPrefill scoring window.

The draft cache is keyed by ``plan.tokens_to_score``, whose first token sits
at absolute prompt position ``max(cached_tokens, system_prompt_end)``. The
block hash chain is rooted at that first token, so these tests pin which
window moves keep reuse and which silently drop it. They drive the real
planner and a real ``BlockAwarePrefixCache``; only the cache payload is
synthetic, since the chain is a property of the token ids alone.
"""

from __future__ import annotations

import random

import mlx.core as mx
import pytest

from omlx.cache.paged_cache import PagedCacheManager
from omlx.cache.prefix_cache import BlockAwarePrefixCache
from omlx.specprefill.policy import plan_specprefill_scoring

BLOCK_SIZE = 4
THRESHOLD = 8
KEEP_PCT = 0.20


class _DraftModel:
    """Stand-in for the draft model: the cache reads only its layer count."""

    def __init__(self, num_layers: int = 1) -> None:
        self.layers = [object() for _ in range(num_layers)]


def _prompt(seed: int, length: int) -> list[int]:
    rng = random.Random(seed)
    return [rng.randrange(1_000, 50_000) for _ in range(length)]


def _draft_cache() -> BlockAwarePrefixCache:
    paged = PagedCacheManager(
        block_size=BLOCK_SIZE,
        max_blocks=256,
        model_name="draft-model",
        initial_blocks=256,
    )
    return BlockAwarePrefixCache(
        model=_DraftModel(), paged_cache_manager=paged, paged_ssd_cache_manager=None
    )


def _plan(prompt: list[int], *, cached_tokens: int, system_prompt_end: int):
    # Scheduler passes prompt[cached_tokens:] as remaining_tokens.
    plan = plan_specprefill_scoring(
        remaining_tokens=prompt[cached_tokens:],
        system_prompt_end=system_prompt_end,
        cached_tokens=cached_tokens,
        requested_threshold=THRESHOLD,
        requested_keep_pct=None,
        default_threshold=THRESHOLD,
        default_keep_pct=KEEP_PCT,
    )
    assert plan is not None
    # The window origin every case below reasons about.
    origin = max(cached_tokens, system_prompt_end)
    assert list(plan.tokens_to_score) == prompt[origin:]
    assert cached_tokens + plan.effective_system == origin
    return plan


def _kv_payload(n_tokens: int) -> list[dict]:
    keys = mx.ones((1, 1, n_tokens, 4))
    return [{"state": (keys, keys), "cache_type": "KVCache", "class_name": "KVCache"}]


def _store(cache: BlockAwarePrefixCache, request_id: str, tokens: list[int]) -> None:
    # Same call run_specprefill_draft_scoring makes after scoring.
    table = cache.store_cache(request_id, list(tokens), _kv_payload(len(tokens)))
    assert table is not None and table.num_tokens > 0
    cache.clear_request_entry(request_id)


def _fetched_tokens(
    cache: BlockAwarePrefixCache, request_id: str, tokens: list[int]
) -> int:
    # Same call run_specprefill_draft_scoring makes before scoring.
    table, remaining = cache.fetch_cache(request_id, list(tokens))
    matched = table.num_tokens if table is not None else 0
    assert list(remaining) == list(tokens)[matched:]
    cache.release_cache(request_id)
    return matched


def test_append_only_turn_reuses_the_whole_previous_window():
    cache = _draft_cache()
    first = _prompt(seed=1, length=42)
    second = first + _prompt(seed=2, length=13)

    turn1 = _plan(first, cached_tokens=0, system_prompt_end=0)
    _store(cache, "turn-1", turn1.tokens_to_score)
    turn2 = _plan(second, cached_tokens=0, system_prompt_end=0)

    # 42 tokens stored as 10 full blocks; the partial tail is never persisted.
    assert _fetched_tokens(cache, "turn-2", turn2.tokens_to_score) == 40


def test_target_frontier_progress_currently_misses_the_draft_cache():
    # Characterization of today's behavior, not the desired one.
    cache = _draft_cache()
    prompt = _prompt(seed=3, length=48)

    turn1 = _plan(prompt, cached_tokens=0, system_prompt_end=0)
    _store(cache, "turn-1", turn1.tokens_to_score)
    turn2 = _plan(prompt, cached_tokens=2 * BLOCK_SIZE, system_prompt_end=0)

    # prompt[8:] is a block-aligned suffix of the stored window, and still
    # nothing matches: its chain is rooted at prompt[8], not prompt[0].
    assert _fetched_tokens(cache, "turn-2", turn2.tokens_to_score) == 0


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Draft cache is keyed by tokens_to_score, which starts at "
        "max(cached_tokens, system_prompt_end); target cache progress moves "
        "that origin and re-roots the draft hash chain. Under the current "
        "scoring contract the miss is correct: reuse across the move needs "
        "full-prompt scoring semantics, which scored further from dense "
        "target logits than the moving window, so it is not the fix."
    ),
)
def test_draft_reuse_survives_target_frontier_progress():
    cache = _draft_cache()
    prompt = _prompt(seed=3, length=48)

    turn1 = _plan(prompt, cached_tokens=0, system_prompt_end=0)
    _store(cache, "turn-1", turn1.tokens_to_score)
    turn2 = _plan(prompt, cached_tokens=2 * BLOCK_SIZE, system_prompt_end=0)

    assert _fetched_tokens(cache, "turn-2", turn2.tokens_to_score) > 0


def test_system_end_change_below_the_cached_frontier_keeps_the_hit():
    # Scaled from cached 30 blocks, system_end 16 -> 17 blocks.
    cache = _draft_cache()
    cached = 30 * BLOCK_SIZE
    prompt = _prompt(seed=4, length=cached + 44)

    turn1 = _plan(prompt, cached_tokens=cached, system_prompt_end=16 * BLOCK_SIZE)
    _store(cache, "turn-1", turn1.tokens_to_score)
    turn2 = _plan(prompt, cached_tokens=cached, system_prompt_end=17 * BLOCK_SIZE)

    # Both system ends sit below cached, so the origin stays at cached.
    assert turn1.effective_system == turn2.effective_system == 0
    assert _fetched_tokens(cache, "turn-2", turn2.tokens_to_score) == 44


def test_system_end_past_the_cached_frontier_currently_moves_the_origin():
    # Characterization, scaled from cached 15360, system_end 15952 -> 20108
    # (roughly 1/256): the origin moves from 62 to 78.
    cache = _draft_cache()
    prompt = _prompt(seed=5, length=128)

    turn1 = _plan(prompt, cached_tokens=60, system_prompt_end=62)
    _store(cache, "turn-1", turn1.tokens_to_score)
    turn2 = _plan(prompt, cached_tokens=60, system_prompt_end=78)

    assert (turn1.effective_system, turn2.effective_system) == (2, 18)
    assert _fetched_tokens(cache, "turn-2", turn2.tokens_to_score) == 0


def test_history_mutation_stops_the_match_at_the_preceding_block():
    cache = _draft_cache()
    prompt = _prompt(seed=6, length=40)

    turn1 = _plan(prompt, cached_tokens=0, system_prompt_end=0)
    _store(cache, "turn-1", turn1.tokens_to_score)

    mutated = list(prompt)
    mutated[13] += 1  # inside block 3 (tokens 12..15)
    turn2 = _plan(mutated, cached_tokens=0, system_prompt_end=0)

    # Fails closed: blocks 4..9 are identical tokens but unreachable.
    assert _fetched_tokens(cache, "turn-2", turn2.tokens_to_score) == 3 * BLOCK_SIZE


@pytest.mark.parametrize("dropped_blocks", [1, 2, 5, 9])
def test_block_aligned_suffix_of_a_stored_window_never_matches(dropped_blocks):
    # The hybrid draft's recurrent state after prompt[0:K] is not the state
    # of a fresh run over prompt[w:K], so a suffix hit would be wrong, not
    # just stale. Pins that no lookup path offers one.
    cache = _draft_cache()
    stored = _prompt(seed=7, length=40)
    _store(cache, "turn-1", stored)

    suffix = stored[dropped_blocks * BLOCK_SIZE :]
    assert _fetched_tokens(cache, "turn-2", suffix) == 0
