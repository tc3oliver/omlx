# SPDX-License-Identifier: Apache-2.0
"""Draft-model scoring workflow for SpecPrefill."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from typing import Any, Protocol

import mlx.core as mx

from ..prefill_progress import get_prefill_tracker
from ..request import Request
from .policy import SpecPrefillScoringPlan


class DraftPrefixCache(Protocol):
    """Draft-cache operations used by the scoring workflow."""

    def fetch_cache(
        self, request_id: str, tokens: Sequence[int]
    ) -> tuple[Any, list[int]]: ...

    def preload_blocks(self, block_table: Any) -> int: ...

    def reconstruct_cache(self, block_table: Any) -> Any: ...

    def store_cache(
        self,
        request_id: str,
        tokens: Sequence[int],
        cache_data: list[Any],
        model_cache_config: Any = ...,
        boundary_snapshots: dict[int, list[Any]] | None = ...,
    ) -> Any: ...

    block_size: int


ExtractCacheStates = Callable[[list[Any]], tuple[list[dict[str, Any]], Any | None]]
SyncAndClearCache = Callable[[], None]

# Mirrors Scheduler._KNOWN_SLICEABLE_CACHE_TYPES. Importing it would make
# omlx.scheduler -> omlx.specprefill.draft -> omlx.scheduler circular, and the
# set is a property of the cache types rather than of the scheduler.
_SLICEABLE_CACHE_TYPES = frozenset(
    {
        "KVCache",
        "BatchKVCache",
        "QuantizedKVCache",
        "TurboQuantKVCache",
        "BatchTurboQuantKVCache",
        "ChunkedKVCache",
        "MiniMaxM3KVCache",
        "QSAKVCache",
        "QSAQuantizedKVCache",
    }
)

def _last_reachable_boundary(
    cached_len: int, n_to_score: int, step: int, block_size: int
) -> int | None:
    """Largest block boundary the draft prefill will actually report.

    ``_prefill_draft`` calls back at ``cached_len + j*step`` for
    ``j = 0..floor((m-1)/step)``, then once at ``m-1`` and once at ``m``,
    where ``m`` is the uncached suffix length. Knowing the positions up
    front means the state can be captured once, at the only boundary worth
    publishing, instead of at every block boundary on the way there.

    Returns ``None`` when no reported position is block-aligned and beyond
    ``cached_len`` -- there is then nothing new to publish at this step.
    """
    if block_size <= 0 or step <= 0:
        return None
    m = n_to_score - cached_len
    if m <= 0:
        return None
    best: int | None = None
    if m > 1:
        for j in range((m - 1) // step, -1, -1):
            candidate = cached_len + j * step
            if candidate > cached_len and candidate % block_size == 0:
                best = candidate
                break
    end = cached_len + m
    if end % block_size == 0 and end > cached_len and (best is None or end > best):
        best = end
    return best


def run_specprefill_draft_scoring(
    *,
    request: Request,
    plan: SpecPrefillScoringPlan,
    draft_model: Any,
    draft_prefix_cache: DraftPrefixCache | None,
    model_id: str,
    prefill_step_size: int,
    stream: Any,
    extract_cache_states: ExtractCacheStates,
    sync_and_clear_cache: SyncAndClearCache,
    log: logging.Logger,
) -> None:
    """Score draft tokens, persist reusable cache state, and update ``request``."""
    tokens_to_score = plan.tokens_to_score
    n_to_score = plan.n_to_score
    tracker = get_prefill_tracker()

    try:
        # Resolve patch helpers at call time so engine-specific patches apply.
        from ..patches.specprefill import score_tokens, select_chunks

        draft_cache = None
        draft_cached_tokens = 0
        if draft_prefix_cache is not None:
            try:
                block_table, _draft_remaining = draft_prefix_cache.fetch_cache(
                    request.request_id, tokens_to_score
                )
                if block_table and block_table.num_tokens > 0:
                    draft_prefix_cache.preload_blocks(block_table)
                    reconstructed_cache = draft_prefix_cache.reconstruct_cache(
                        block_table
                    )
                    if reconstructed_cache:
                        draft_cache = reconstructed_cache
                        draft_cached_tokens = block_table.num_tokens
            except Exception as error:
                log.debug(f"SpecPrefill: draft cache fetch failed: {error}")

        # Own the cache object even on a miss. score_tokens would otherwise
        # allocate it internally and only hand it back after scoring, leaving
        # no way to read state at a block boundary. A fresh cache has offset 0,
        # so the suffix it prefills is the whole prompt -- same work as before.
        if draft_cache is None and draft_prefix_cache is not None:
            try:
                from mlx_lm.models.cache import make_prompt_cache

                draft_cache = make_prompt_cache(draft_model)
            except Exception as error:  # noqa: BLE001
                log.debug(f"SpecPrefill: draft cache preallocation failed: {error}")

        # Boundary snapshots keyed by absolute token count, exactly as
        # Scheduler passes them for the target model. Without them every
        # stored draft block carries a placeholder for each recurrent layer,
        # because the only live state sits past the trailing partial block
        # that store_cache skips -- so no prefix is ever restorable.
        boundary_snapshots: dict[int, list[Any]] = {}
        extraction_count = 0
        snapshot_block_size = (
            getattr(draft_prefix_cache, "block_size", 0)
            if draft_prefix_cache is not None
            else 0
        )

        # Pick the one boundary worth publishing before scoring starts.
        # Extracting at every block boundary and keeping only the last cost
        # a full state extraction per block for nothing.
        scoring_step = prefill_step_size
        target_boundary = _last_reachable_boundary(
            draft_cached_tokens, n_to_score, scoring_step, snapshot_block_size
        )
        if target_boundary is None and snapshot_block_size > 0:
            # A suffix shorter than one prefill chunk crosses no reported
            # boundary, so the restore point would be republished forever and
            # reuse would stall there. Chunk on the block size instead, which
            # is what makes the next full block reachable.
            fallback = _last_reachable_boundary(
                draft_cached_tokens, n_to_score, snapshot_block_size, snapshot_block_size
            )
            if fallback is not None:
                scoring_step = snapshot_block_size
                target_boundary = fallback

        def capture_boundary(processed: int) -> None:
            nonlocal extraction_count
            if (
                draft_cache is None
                or target_boundary is None
                or processed != target_boundary
                or processed in boundary_snapshots
            ):
                return
            # Sliceable layers are re-sliced from the live cache at store
            # time, so carrying them here would pin the whole growing KV for
            # nothing. None marks them skipped, as the target path does.
            snapshot_cache = [
                None if type(layer).__name__ in _SLICEABLE_CACHE_TYPES else layer
                for layer in draft_cache
            ]
            if all(layer is None for layer in snapshot_cache):
                return
            try:
                extraction_count += 1
                extracted, _config = extract_cache_states(snapshot_cache)
            except Exception as error:  # noqa: BLE001
                log.debug(
                    f"SpecPrefill: draft boundary snapshot at {processed} "
                    f"failed: {error}"
                )
                return
            if not extracted:
                return
            boundary_snapshots[processed] = extracted

        tracker_extra = {
            "prompt_tokens": request.num_prompt_tokens,
            "system_tokens": request.specprefill_system_end,
            "conversation_tokens": request.num_prompt_tokens
            - request.specprefill_system_end,
            "cached_tokens": request.cached_tokens,
        }

        def report_score_progress(
            processed: int, total: int, phase: str
        ) -> None:
            # "scoring" is the prefill phase; _prefill_draft calls back right
            # after mx.eval'ing the chunk, so the cache holds exactly
            # ``processed`` tokens here. Later phases append lookahead tokens
            # and must not be snapshotted.
            if phase == "scoring":
                capture_boundary(processed)
            tracker.update(
                request.request_id,
                min(processed, total - 1),
                total,
                model_id,
                phase=f"specprefill_{phase}",
                detail="scoring draft tokens",
                extra=tracker_extra,
            )

        tracker.update(
            request.request_id,
            0,
            n_to_score,
            model_id,
            phase="specprefill_scoring",
            detail="scoring draft tokens",
            extra=tracker_extra,
        )
        scoring_started_at = time.monotonic()
        with mx.stream(stream):
            importance, used_cache = score_tokens(
                draft_model,
                tokens_to_score,
                prefill_step_size=scoring_step,
                existing_cache=draft_cache,
                progress_callback=report_score_progress,
            )
            # Keep the lazy selection ops on the scoring stream (#2183, #2197).
            selected_indices = select_chunks(importance, keep_pct=plan.keep_pct)
        scoring_seconds = time.monotonic() - scoring_started_at

        selected_token_count = selected_indices.shape[0]
        request.specprefill_indices = selected_indices
        request.specprefill_total_tokens = n_to_score
        request.specprefill_position_offset = (
            request.cached_tokens + plan.effective_system
        )
        # Scheduler-owned dynamic field.
        request._specprefill_system_tokens = plan.effective_system  # type: ignore[attr-defined]

        log_extra = []
        if draft_cached_tokens > 0:
            log_extra.append(f"draft cache hit {draft_cached_tokens}")
        if boundary_snapshots:
            log_extra.append(
                "draft boundary "
                + ",".join(str(tc) for tc in sorted(boundary_snapshots))
            )
        log_extra.append(f"draft extractions {extraction_count}")
        log_extra.append(
            f"prompt {request.num_prompt_tokens} = system "
            f"{request.specprefill_system_end} + conv "
            f"{request.num_prompt_tokens - request.specprefill_system_end}, "
            f"cached {request.cached_tokens}"
        )
        tracker.update(
            request.request_id,
            n_to_score - 1,
            n_to_score,
            model_id,
            phase="specprefill_selected",
            detail="selected sparse tokens",
            extra={
                **tracker_extra,
                "scored_tokens": n_to_score,
                "selected_tokens": selected_token_count,
                "keep_percent": round(selected_token_count / n_to_score * 100),
            },
        )
        log.info(
            f"SpecPrefill: scored {n_to_score} tokens in {scoring_seconds:.1f}s, "
            f"selected {selected_token_count}/{n_to_score} "
            f"(keep={selected_token_count / n_to_score * 100:.0f}%, "
            f"{', '.join(log_extra)})"
        )

        if draft_prefix_cache is not None and used_cache is not None:
            try:
                extracted_cache, model_cache_config = extract_cache_states(used_cache)
                if extracted_cache:
                    draft_prefix_cache.store_cache(
                        request.request_id,
                        tokens_to_score,
                        extracted_cache,
                        model_cache_config=model_cache_config,
                        boundary_snapshots=boundary_snapshots or None,
                    )
            except Exception as error:
                log.debug(f"SpecPrefill: draft cache store failed: {error}")

        # Drain the stream before releasing Metal buffers to avoid #557.
        del used_cache
        sync_and_clear_cache()
        tracker.update(request.request_id, n_to_score, n_to_score, model_id)
    except Exception as error:
        log.error(f"SpecPrefill scoring failed, falling back to normal path: {error}")
        request.specprefill_indices = None
        tracker.remove(request.request_id)
