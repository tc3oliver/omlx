# SPDX-License-Identifier: Apache-2.0
"""Tests for the shadow-prefill decision layer.

These are the conditions an earlier background-densification prototype got
wrong, written as assertions rather than as review notes. Nothing here loads a
model: the point of keeping the policy free of MLX is that it can be tested at
this speed.
"""

import pytest

from omlx.shadow_prefill import (
    PublishMode,
    ShadowBudget,
    ShadowCounters,
    ShadowJob,
    canonical_debt,
    catch_up_ratio,
    safe_publish_boundary,
    shadow_is_runnable,
)


class TestSafeBoundary:
    def test_partial_block_is_never_publishable(self):
        assert safe_publish_boundary(tokens_committed=1023, block_size=1024) == 0

    def test_exact_boundary_publishes_itself(self):
        assert safe_publish_boundary(tokens_committed=2048, block_size=1024) == 2048

    def test_publication_floors_to_the_block_below(self):
        assert safe_publish_boundary(tokens_committed=2500, block_size=1024) == 2048

    @pytest.mark.parametrize("block_size", [0, -1])
    def test_a_nonpositive_block_size_publishes_nothing(self, block_size):
        assert safe_publish_boundary(tokens_committed=9999, block_size=block_size) == 0


class TestDebt:
    def test_debt_is_the_uncanonicalized_remainder(self):
        assert canonical_debt(prompt_tokens=48000, longest_committed_prefix=28672) == 19328

    def test_debt_never_goes_negative(self):
        assert canonical_debt(prompt_tokens=1000, longest_committed_prefix=4096) == 0

    def test_catch_up_ratio_is_none_when_context_did_not_grow(self):
        assert catch_up_ratio(
            delta_committed_tokens=1024, delta_required_context_tokens=0
        ) is None

    def test_catch_up_ratio_above_one_means_gaining(self):
        assert catch_up_ratio(
            delta_committed_tokens=16384, delta_required_context_tokens=8192
        ) == 2.0


class TestBudget:
    def test_a_zero_budget_never_allows_service(self):
        budget = ShadowBudget(pct=0.0, wall_start_s=0.0)
        assert not budget.allows(now=100.0)

    def test_service_below_the_share_is_allowed(self):
        budget = ShadowBudget(pct=10.0, wall_start_s=0.0)
        budget.note_service(5.0)
        assert budget.allows(now=100.0)      # 5% of 100 s, under 10%
        assert budget.share(now=100.0) == pytest.approx(0.05)

    def test_service_at_the_share_stops_allowing(self):
        budget = ShadowBudget(pct=10.0, wall_start_s=0.0)
        budget.note_service(10.0)
        assert not budget.allows(now=100.0)

    def test_negative_service_cannot_buy_back_budget(self):
        budget = ShadowBudget(pct=10.0, wall_start_s=0.0)
        budget.note_service(10.0)
        budget.note_service(-5.0)
        assert budget.service_s == 10.0


class TestRunnable:
    def _kwargs(self, **over):
        base = dict(
            enabled=True,
            budget=ShadowBudget(pct=10.0, wall_start_s=0.0),
            has_job=True,
            waiting_requests=0,
            running_requests=0,
            prefilling_requests=0,
            specprefill_active=False,
            inbound_requests=0,
            consecutive_idle_steps=2,
            now=1.0,
        )
        base.update(over)
        return base

    def test_idle_scheduler_with_budget_is_runnable(self):
        assert shadow_is_runnable(**self._kwargs())

    def test_an_active_specprefill_blocks_the_shadow(self):
        """The offset RoPE wrapper is installed on the shared model.

        A dense forward taken while it is installed would read the foreground
        request's position offset, so this is a correctness condition, not a
        fairness one.
        """
        assert not shadow_is_runnable(**self._kwargs(specprefill_active=True))

    def test_an_inbound_request_blocks_the_shadow(self):
        """A request is invisible to the scheduler until admission runs."""
        assert not shadow_is_runnable(**self._kwargs(inbound_requests=1))

    @pytest.mark.parametrize(
        "field", ["waiting_requests", "running_requests", "prefilling_requests"]
    )
    def test_any_foreground_work_blocks_the_shadow(self, field):
        assert not shadow_is_runnable(**self._kwargs(**{field: 1}))

    def test_one_idle_step_is_not_enough(self):
        """Back-to-back slices leave no window for a request to announce itself."""
        assert not shadow_is_runnable(**self._kwargs(consecutive_idle_steps=1))

    def test_an_exhausted_budget_blocks_the_shadow(self):
        budget = ShadowBudget(pct=10.0, wall_start_s=0.0)
        budget.note_service(50.0)
        assert not shadow_is_runnable(**self._kwargs(budget=budget, now=100.0))

    def test_no_job_is_not_runnable(self):
        assert not shadow_is_runnable(**self._kwargs(has_job=False))

    def test_disabled_is_not_runnable(self):
        assert not shadow_is_runnable(**self._kwargs(enabled=False))


class TestPublication:
    def _job(self, mode, **over):
        kwargs = dict(
            session_key="s", tokens=list(range(4096)), target_tokens=4096,
            block_size=1024, publish_mode=mode,
        )
        kwargs.update(over)
        return ShadowJob(**kwargs)

    def test_terminal_publishes_nothing_before_the_target_finishes(self):
        job = self._job(PublishMode.TERMINAL)
        job.processed_tokens = 3072
        assert job.publishable_boundary() == 0

    def test_terminal_publishes_at_the_target(self):
        job = self._job(PublishMode.TERMINAL)
        job.processed_tokens = 4096
        assert job.publishable_boundary() == 4096

    def test_progressive_publishes_each_new_boundary(self):
        job = self._job(PublishMode.PROGRESSIVE)
        job.processed_tokens = 1024
        assert job.publishable_boundary() == 1024
        job.note_published(1024)
        job.processed_tokens = 2048
        assert job.publishable_boundary() == 2048

    def test_progressive_does_not_republish_a_boundary(self):
        job = self._job(PublishMode.PROGRESSIVE)
        job.processed_tokens = 2048
        job.note_published(2048)
        job.processed_tokens = 2500
        assert job.publishable_boundary() == 0

    def test_an_interrupted_progressive_job_keeps_what_it_published(self):
        """This is the whole difference between PASS and Shadow-End."""
        progressive = self._job(PublishMode.PROGRESSIVE)
        terminal = self._job(PublishMode.TERMINAL)
        for job in (progressive, terminal):
            job.processed_tokens = 3072
            boundary = job.publishable_boundary()
            if boundary:
                job.note_published(boundary)
            job.cancelled = True
        assert progressive.committed_tokens == 3072
        assert terminal.committed_tokens == 0

    def test_a_cancelled_job_publishes_nothing_further(self):
        job = self._job(PublishMode.PROGRESSIVE)
        job.processed_tokens = 4096
        job.cancelled = True
        assert job.publishable_boundary() == 0


class TestSingleFlightGrowth:
    def test_an_append_extends_the_live_job(self):
        job = ShadowJob(
            session_key="s", tokens=list(range(1000)), target_tokens=1000, block_size=256
        )
        assert job.extend(list(range(1500)))
        assert job.target_tokens == 1500

    def test_a_shorter_prompt_is_not_a_growth(self):
        job = ShadowJob(
            session_key="s", tokens=list(range(1000)), target_tokens=1000, block_size=256
        )
        assert not job.extend(list(range(500)))
        assert job.target_tokens == 1000

    def test_a_rewritten_prefix_is_refused(self):
        """Publishing state for a prefix the session no longer has is the failure
        the placeholder rejection exists to prevent. Refuse it here too."""
        job = ShadowJob(
            session_key="s", tokens=list(range(1000)), target_tokens=1000, block_size=256
        )
        rewritten = list(range(1500))
        rewritten[10] = -1
        assert not job.extend(rewritten)
        assert job.target_tokens == 1000


class TestCounters:
    def test_counters_round_trip_to_a_dict(self):
        counters = ShadowCounters(runnable_steps=3, scheduled_steps=2, service_s=1.23456789)
        payload = counters.as_dict()
        assert payload["runnable_steps"] == 3
        assert payload["scheduled_steps"] == 2
        assert payload["service_s"] == pytest.approx(1.234568)

    def test_service_and_runnable_are_reported_separately(self):
        """"The shadow got no service" and "the shadow got service and it was
        not enough" are different results; the counters must tell them apart."""
        counters = ShadowCounters(runnable_steps=100, scheduled_steps=0)
        payload = counters.as_dict()
        assert payload["runnable_steps"] and not payload["scheduled_steps"]


class TestTargetCompletion:
    """The prefill path holds the last token back for the generation kickoff.

    A job whose completion is decided by ``processed_tokens >= target_tokens``
    therefore never completes: it tops out one token short, stays "live", and
    keeps the engine loop awake on an idle server forever.
    """

    def _job(self):
        return ShadowJob(
            session_key="s", tokens=list(range(8192)), target_tokens=8192,
            block_size=4096, publish_mode=PublishMode.TERMINAL,
        )

    def test_one_token_short_is_not_done_by_count_alone(self):
        job = self._job()
        job.processed_tokens = 8191
        assert not job.done

    def test_the_chunk_loop_can_declare_the_target_reached(self):
        job = self._job()
        job.processed_tokens = 8191
        job.note_reached_target()
        assert job.done
        # 8191 processed tokens floor to the block below, not to the target.
        assert job.publishable_boundary() == 4096

    def test_extending_a_finished_job_reopens_it(self):
        job = self._job()
        job.note_reached_target()
        assert job.done
        assert job.extend(list(range(12288)))
        assert not job.done
