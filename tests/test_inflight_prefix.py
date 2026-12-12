# SPDX-License-Identifier: Apache-2.0
"""A request whose prompt head another request is still prefilling waits for it."""

from collections import deque
from unittest.mock import MagicMock, call

import mlx.core as mx

import omlx.scheduler as scheduler_module
from omlx.request import Request, SamplingParams
from omlx.scheduler import Scheduler

HEAD = list(range(9000))


def _request(rid, prompt):
    return Request(
        request_id=rid,
        prompt=prompt,
        sampling_params=SamplingParams(max_tokens=16),
    )


def _scheduler(mock_model, mock_tokenizer, remaining):
    scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
    scheduler.block_aware_cache = MagicMock()
    scheduler._store_cache_executor = MagicMock()
    donor = _request("donor", HEAD + [1, 2, 3])
    scheduler.add_request(donor)
    scheduler.waiting.clear()
    scheduler._prefill_states["donor"] = scheduler_module._PrefillState(
        request=donor,
        cache=[],
        tokens_remaining=mx.zeros((1, remaining)),
        last_token=[3],
        tokens_processed=0,
        base_size=0,
        emitted_boundaries={},
        boundary_enabled=False,
        block_size=256,
        total_length=len(HEAD) + 3,
    )
    return scheduler


def test_defers_while_donor_prefills_then_releases(mock_model, mock_tokenizer):
    scheduler = _scheduler(mock_model, mock_tokenizer, remaining=2000)
    request = _request("next", HEAD + [7, 8])
    scheduler.add_request(request)

    assert scheduler._should_defer_for_cache_freshness(request) is True
    assert scheduler._prefill_donor_waits["next"][0] == "donor"

    del scheduler._prefill_states["donor"]  # donor finished prefill
    assert scheduler._should_defer_for_cache_freshness(request) is False


def test_donor_wait_expires(mock_model, mock_tokenizer):
    scheduler = _scheduler(mock_model, mock_tokenizer, remaining=2000)
    request = _request("next", HEAD + [7, 8])
    scheduler.add_request(request)
    assert scheduler._should_defer_for_cache_freshness(request) is True

    rid, _, common = scheduler._prefill_donor_waits["next"]
    scheduler._prefill_donor_waits["next"] = (rid, 0.0, common)
    assert scheduler._should_defer_for_cache_freshness(request) is False
    # an expired wait is not re-armed while the donor is still prefilling
    assert scheduler._should_defer_for_cache_freshness(request) is False


def test_defers_even_when_donor_has_barely_started(mock_model, mock_tokenizer):
    scheduler = _scheduler(mock_model, mock_tokenizer, remaining=len(HEAD) + 3)
    request = _request("next", HEAD + [7, 8])
    scheduler.add_request(request)
    assert scheduler._should_defer_for_cache_freshness(request) is True


def test_no_wait_for_unrelated_or_short_prompts(mock_model, mock_tokenizer):
    scheduler = _scheduler(mock_model, mock_tokenizer, remaining=2000)
    other = _request("other", list(range(100000, 109000)))
    scheduler.add_request(other)
    assert scheduler._should_defer_for_cache_freshness(other) is False
    short = _request("short", HEAD[:500])
    scheduler.add_request(short)
    assert scheduler._should_defer_for_cache_freshness(short) is False


def test_no_wait_for_mismatched_extra_keys(mock_model, mock_tokenizer):
    scheduler = _scheduler(mock_model, mock_tokenizer, remaining=2000)
    request = Request(
        request_id="next",
        prompt=HEAD + [7, 8],
        sampling_params=SamplingParams(max_tokens=16),
        vlm_image_hash="image-b",
        vlm_cache_key_start=0,
    )
    scheduler.add_request(request)
    assert scheduler._should_defer_for_cache_freshness(request) is False


def test_early_store_uses_its_own_key(mock_model, mock_tokenizer, monkeypatch):
    scheduler = _scheduler(mock_model, mock_tokenizer, remaining=0)
    donor = scheduler._prefill_states["donor"].request
    scheduler._prepare_live_cache_store = MagicMock(
        return_value=(list(donor.prompt_token_ids), [], None, None)
    )
    monkeypatch.setattr(scheduler_module, "_cache_base_sizes", lambda cache: 9000)
    monkeypatch.setattr(scheduler_module, "_safe_sync_stream", lambda stream: None)
    scheduler._store_cache_executor.submit.return_value = MagicMock()
    scheduler._pending_async_removes = deque()
    scheduler._prefill_donor_waits["next"] = ("donor", 0.0, 9000)

    scheduler._store_prompt_early(donor, [object()])

    assert "donor:early" in scheduler._inflight_store_futures
    assert "donor" not in scheduler._inflight_store_futures
    assert scheduler._pending_async_removes[0][1] == "donor:early"


def test_short_prompts_are_not_stored_early(mock_model, mock_tokenizer):
    scheduler = _scheduler(mock_model, mock_tokenizer, remaining=0)
    short = _request("short", HEAD[:500])
    scheduler.add_request(short)
    scheduler._prepare_live_cache_store = MagicMock()
    scheduler._store_prompt_early(short, [object()])
    scheduler._prepare_live_cache_store.assert_not_called()


def test_aborting_the_donor_releases_the_waiter(mock_model, mock_tokenizer):
    scheduler = _scheduler(mock_model, mock_tokenizer, remaining=2000)
    scheduler.prefilling = deque([scheduler._prefill_states["donor"].request])
    request = _request("next", HEAD + [7, 8])
    scheduler.add_request(request)
    assert scheduler._should_defer_for_cache_freshness(request) is True

    scheduler.abort_request("donor")
    scheduler._process_pending_aborts()

    assert "donor" not in scheduler._prefill_states
    assert scheduler._should_defer_for_cache_freshness(request) is False


def test_donor_that_does_not_store_is_not_waited_for(mock_model, mock_tokenizer):
    scheduler = _scheduler(mock_model, mock_tokenizer, remaining=2000)
    scheduler._prefill_states["donor"].request.skip_cache_store = True
    request = _request("next", HEAD + [7, 8])
    scheduler.add_request(request)
    assert scheduler._should_defer_for_cache_freshness(request) is False

    scheduler._prefill_states["donor"].request.skip_cache_store = False
    scheduler._prefill_states["donor"].request.specprefill_indices = mx.array([0])
    other = _request("other", HEAD + [9])
    scheduler.add_request(other)
    assert scheduler._should_defer_for_cache_freshness(other) is False


def test_no_wait_for_different_image_ranges(mock_model, mock_tokenizer):
    scheduler = _scheduler(mock_model, mock_tokenizer, remaining=2000)
    request = Request(
        request_id="next",
        prompt=HEAD + [7, 8],
        sampling_params=SamplingParams(max_tokens=16),
        vlm_cache_key_ranges=[(100, "image-b")],
    )
    scheduler.add_request(request)
    assert scheduler._should_defer_for_cache_freshness(request) is False


def test_waiter_does_not_hold_the_queue_head(mock_model, mock_tokenizer):
    scheduler = _scheduler(mock_model, mock_tokenizer, remaining=2000)
    scheduler._ensure_batch_generator = MagicMock()
    batch_generator = MagicMock()
    batch_generator.insert.return_value = [42]
    scheduler.batch_generator = batch_generator
    block_aware = scheduler.block_aware_cache
    block_aware.fetch_cache.return_value = (None, [42])

    waiter = _request("waiter", HEAD + [7, 8])
    scheduler.add_request(waiter)
    behind = Request(
        request_id="behind",
        prompt=[42],
        sampling_params=SamplingParams(max_tokens=16),
        prompt_token_ids=[42],
        num_prompt_tokens=1,
    )
    scheduler.add_request(behind)

    scheduled, rejected = scheduler._schedule_waiting()

    assert scheduled == [behind]
    assert rejected == []
    assert list(scheduler.waiting) == [waiter]
    assert scheduler._prefill_donor_waits["waiter"][0] == "donor"


def test_no_early_store_when_nobody_waits(mock_model, mock_tokenizer, monkeypatch):
    scheduler = _scheduler(mock_model, mock_tokenizer, remaining=0)
    donor = scheduler._prefill_states["donor"].request
    scheduler._prepare_live_cache_store = MagicMock()
    scheduler._store_prompt_early(donor, [object()])
    scheduler._prepare_live_cache_store.assert_not_called()


def test_head_promotion_uses_the_promoted_request(mock_model, mock_tokenizer):
    """The SSD-prefetch check must look at the request that is admitted."""
    scheduler = _scheduler(mock_model, mock_tokenizer, remaining=2000)
    scheduler._ensure_batch_generator = MagicMock()
    scheduler.batch_generator = MagicMock()
    scheduler.batch_generator.insert.return_value = [42]
    scheduler.block_aware_cache.fetch_cache.return_value = (None, [42])
    waiter = _request("waiter", HEAD + [7, 8])
    scheduler.add_request(waiter)
    behind = Request(
        request_id="behind",
        prompt=[42],
        sampling_params=SamplingParams(max_tokens=16),
        prompt_token_ids=[42],
        num_prompt_tokens=1,
    )
    scheduler.add_request(behind)
    # Only the waiter is SSD-deferred; the stale-head bug asked about it again.
    scheduler._should_defer_for_ssd_prefetch = lambda r: r.request_id == "waiter"

    scheduled, _ = scheduler._schedule_waiting()

    assert scheduled == [behind]


def _early_future(done):
    future = MagicMock()
    future.done.return_value = done
    future.exception.return_value = None
    return future


def test_snapshots_outlive_a_running_early_store(mock_model, mock_tokenizer):
    scheduler = _scheduler(mock_model, mock_tokenizer, remaining=2000)
    store = MagicMock()
    scheduler._boundary_snapshot_store = store
    scheduler.prefilling = deque([scheduler._prefill_states["donor"].request])
    future = _early_future(False)
    scheduler._inflight_store_futures["donor:early"] = future

    scheduler.abort_request("donor")
    scheduler._process_pending_aborts()
    store.cleanup_request.assert_not_called()

    future.done.return_value = True
    scheduler._pending_async_removes.append((None, "donor:early", future))
    scheduler._drain_pending_async_removes()
    assert call("donor") in store.cleanup_request.call_args_list


def test_early_drain_keeps_snapshots_of_a_running_request(mock_model, mock_tokenizer):
    scheduler = _scheduler(mock_model, mock_tokenizer, remaining=0)
    store = MagicMock()
    scheduler._boundary_snapshot_store = store
    future = _early_future(True)
    scheduler._inflight_store_futures["donor:early"] = future
    scheduler._pending_async_removes.append((None, "donor:early", future))

    scheduler._drain_pending_async_removes()  # donor is still in scheduler.requests

    assert call("donor") not in store.cleanup_request.call_args_list
