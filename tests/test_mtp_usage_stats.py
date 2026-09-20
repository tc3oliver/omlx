"""Per-request native-MTP telemetry on the usage objects.

Covers the three seams the research harness depends on: the usage model
stays byte-identical when MTP did not run, a stats snapshot maps onto the
documented field names, and OMLX_MTP_FIXED_DEPTH parses and clamps.
"""

import json

import pytest

from omlx.api.anthropic_utils import create_message_delta_event
from omlx.api.openai_models import Usage
from omlx.patches.mlx_lm_mtp.batch_generator import (
    _MtpStats,
    mtp_stats_snapshot,
    parse_fixed_mtp_depth,
    pop_mtp_stats,
)
from omlx.server import _anthropic_mtp_usage, _mtp_usage_fields

MTP_FIELDS = [
    "mtp_cycles",
    "mtp_accepted_tokens",
    "mtp_drafted_tokens",
    "mtp_accept_rate",
    "mtp_zero_cycles",
    "mtp_backbone_ms",
    "mtp_head_ms",
    "mtp_sample_ms",
    "mtp_cache_ops_ms",
    "mtp_depth_accepted",
    "mtp_depth_drafted",
    "mtp_backbone_ms_is_equal_share",
]


class _Output:
    def __init__(self, mtp_stats=None):
        self.mtp_stats = mtp_stats


def _stats():
    stats = _MtpStats()
    stats.cycles = 10
    stats.accepts = 21
    stats.rejects = 4
    stats.init_emits = 2
    stats.draft_emits = 21
    stats.bonus_emits = 6
    stats.verify_emits = 4
    stats.zero_cycles = 1
    stats.depth_drafted = [10, 10, 8]
    stats.depth_accepted = [9, 7, 5]
    stats.backbone_ms = 120.125
    stats.mtp_head_ms = 30.5
    stats.sample_ms = 12.0
    stats.cache_ops_ms = 8.25
    return stats


# --- (a) Usage is unchanged when no MTP stats exist -------------------------


def test_usage_omits_mtp_fields_when_absent():
    usage = Usage(prompt_tokens=3, completion_tokens=5, total_tokens=8)
    dumped = usage.model_dump(exclude_none=True)
    for name in MTP_FIELDS:
        assert name not in dumped
    assert json.loads(usage.model_dump_json(exclude_none=True)) == dumped


def test_usage_fields_empty_for_non_mtp_output():
    assert _mtp_usage_fields(_Output()) == {}
    assert _mtp_usage_fields(_Output(mtp_stats={})) == {}
    assert _mtp_usage_fields(object()) == {}
    assert _anthropic_mtp_usage(_Output()) is None


def test_anthropic_message_delta_unchanged_without_mtp():
    baseline = create_message_delta_event("end_turn", output_tokens=7, input_tokens=3)
    assert (
        create_message_delta_event(
            "end_turn", output_tokens=7, input_tokens=3, mtp=None
        )
        == baseline
    )
    assert "mtp_" not in baseline


# --- (b) stats dict maps onto Usage ----------------------------------------


def test_snapshot_shape_and_accept_rate():
    snapshot = mtp_stats_snapshot(_stats())
    assert snapshot["cycles"] == 10
    assert snapshot["accepts"] == 21
    assert snapshot["drafted"] == 28  # sum(depth_drafted)
    assert snapshot["accept_rate"] == pytest.approx(21 / 28)
    assert snapshot["depth_accepted"] == [9, 7, 5]
    assert snapshot["depth_drafted"] == [10, 10, 8]
    assert snapshot["backbone_ms_is_equal_share"] is False


def test_snapshot_falls_back_to_cycles_as_denominator():
    stats = _MtpStats()
    stats.cycles = 4
    stats.accepts = 1
    snapshot = mtp_stats_snapshot(stats)
    assert snapshot["drafted"] == 4
    assert snapshot["accept_rate"] == pytest.approx(0.25)


def test_snapshot_marks_equal_share_backbone_time():
    stats = _stats()
    stats.shared_verify_cycles = 3
    assert mtp_stats_snapshot(stats)["backbone_ms_is_equal_share"] is True


def test_snapshot_maps_onto_usage():
    snapshot = mtp_stats_snapshot(_stats())
    usage = Usage(
        prompt_tokens=1,
        completion_tokens=2,
        total_tokens=3,
        **_mtp_usage_fields(_Output(mtp_stats=snapshot)),
    )
    dumped = usage.model_dump(exclude_none=True)
    assert dumped["mtp_cycles"] == 10
    assert dumped["mtp_accepted_tokens"] == 21
    assert dumped["mtp_drafted_tokens"] == 28
    assert dumped["mtp_accept_rate"] == pytest.approx(0.75)
    assert dumped["mtp_zero_cycles"] == 1
    assert dumped["mtp_backbone_ms"] == 120.12  # round() is banker's rounding
    assert dumped["mtp_head_ms"] == 30.5
    assert dumped["mtp_sample_ms"] == 12.0
    assert dumped["mtp_cache_ops_ms"] == 8.25
    assert dumped["mtp_depth_accepted"] == [9, 7, 5]
    assert dumped["mtp_depth_drafted"] == [10, 10, 8]
    assert dumped["mtp_backbone_ms_is_equal_share"] is False


def test_anthropic_usage_carries_mtp_fields():
    snapshot = mtp_stats_snapshot(_stats())
    mtp = _anthropic_mtp_usage(_Output(mtp_stats=snapshot))
    assert mtp["mtp_cycles"] == 10
    assert None not in mtp.values()
    event = create_message_delta_event(
        "end_turn", output_tokens=7, input_tokens=3, mtp=mtp
    )
    payload = json.loads(event.split("data: ", 1)[1].strip())
    assert payload["usage"]["mtp_accepted_tokens"] == 21
    assert payload["usage"]["output_tokens"] == 7


def test_publish_and_pop_round_trip():
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    bg._publish_mtp_stats("uid-test", _stats())
    popped = pop_mtp_stats("uid-test")
    assert popped is not None and popped["accepts"] == 21
    assert pop_mtp_stats("uid-test") is None


def test_published_stats_map_is_bounded():
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    for i in range(bg._MTP_FINAL_STATS_MAX + 20):
        bg._publish_mtp_stats(f"bounded-{i}", _stats())
    assert len(bg._MTP_FINAL_STATS) <= bg._MTP_FINAL_STATS_MAX
    bg._MTP_FINAL_STATS.clear()


# --- engine pass-through ----------------------------------------------------


def _terminal_request_output(**extra):
    from omlx.request import RequestOutput

    return RequestOutput(
        request_id="r1",
        output_text="hi",
        prompt_tokens=3,
        completion_tokens=5,
        finished=True,
        finish_reason="stop",
        **extra,
    )


def test_generation_output_defaults_to_no_mtp_stats():
    from omlx.engine.base import GenerationOutput

    assert GenerationOutput(text="hi").mtp_stats is None


@pytest.mark.parametrize(
    "module_name,needle",
    [
        # Every engine that can host the mlx_lm_mtp patch must carry the
        # snapshot from the scheduler output onto its GenerationOutput.
        ("omlx/engine/batched.py", 'mtp_stats=getattr(output, "mtp_stats", None)'),
        ("omlx/engine/vlm.py", 'mtp_stats=getattr(output, "mtp_stats", None)'),
    ],
)
def test_engine_passes_stats_through(module_name, needle):
    from pathlib import Path

    source = (Path(__file__).resolve().parents[1] / module_name).read_text()
    # Both the non-streaming return and the streaming yield.
    assert source.count(needle) >= 2, module_name


def test_vlm_stream_aggregating_wrappers_carry_stats():
    """chat()/generate() that re-aggregate their own stream keep the stats."""
    from pathlib import Path

    source = (Path(__file__).resolve().parents[1] / "omlx/engine/vlm.py").read_text()
    assert (
        source.count('mtp_stats=getattr(last_output, "mtp_stats", None)') == 2
    )


def test_output_collector_merge_keeps_terminal_stats():
    from omlx.output_collector import RequestOutputCollector

    collector = RequestOutputCollector()
    collector.put(_terminal_request_output())
    collector.put(_terminal_request_output(mtp_stats=mtp_stats_snapshot(_stats())))
    merged = collector.get_nowait()
    assert merged.mtp_stats["accepts"] == 21

    collector.put(_terminal_request_output(mtp_stats=mtp_stats_snapshot(_stats())))
    collector.put(_terminal_request_output())
    merged = collector.get_nowait()
    assert merged.mtp_stats["accepts"] == 21


# --- proxying engine --------------------------------------------------------


def test_backend_mtp_usage_extracts_only_mtp_fields():
    from omlx.engine.distributed import _backend_mtp_usage

    assert _backend_mtp_usage({"prompt_tokens": 3, "completion_tokens": 5}) is None
    assert _backend_mtp_usage(None) is None
    assert _backend_mtp_usage({"mtp_cycles": None}) is None
    assert _backend_mtp_usage(
        {"prompt_tokens": 3, "mtp_cycles": 10, "mtp_accept_rate": 0.75}
    ) == {"mtp_cycles": 10, "mtp_accept_rate": 0.75}


def test_usage_fields_pass_through_already_flat_stats():
    """A proxied backend hands over usage-shaped fields, not the snapshot."""
    forwarded = {"mtp_cycles": 10, "mtp_accept_rate": 0.75, "bogus_key": 1}
    fields = _mtp_usage_fields(_Output(mtp_stats=forwarded))
    assert fields == {"mtp_cycles": 10, "mtp_accept_rate": 0.75}
    usage = Usage(
        prompt_tokens=1, completion_tokens=2, total_tokens=3, **fields
    )
    assert usage.model_dump(exclude_none=True)["mtp_cycles"] == 10


# --- (c) fixed-depth env parsing -------------------------------------------


@pytest.mark.parametrize(
    "raw,expected",
    [
        (None, None),
        ("", None),
        ("   ", None),
        ("abc", None),
        ("3.5", None),
        ("1", 1),
        (" 4 ", 4),
        ("8", 8),
        ("9", 8),  # clamped to MAX_LIGHTNING_MTP_DRAFT_TOKENS
        ("100", 8),
        ("0", 1),
        ("-2", 1),
    ],
)
def test_parse_fixed_mtp_depth(raw, expected):
    assert parse_fixed_mtp_depth(raw) == expected


def test_fixed_depth_reads_environment(monkeypatch):
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    monkeypatch.delenv("OMLX_MTP_FIXED_DEPTH", raising=False)
    assert bg._fixed_mtp_depth() is None
    monkeypatch.setenv("OMLX_MTP_FIXED_DEPTH", "2")
    assert bg._fixed_mtp_depth() == 2


def test_fixed_depth_disables_batch_policy(monkeypatch):
    """The multi-row policy is skipped so batched rows keep the pinned depth."""
    from types import SimpleNamespace

    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    gen_batch = SimpleNamespace(uids=(1, 2), model=object())
    gen_batch._omlx_mtp_batch_policy = "stale"
    monkeypatch.setenv("OMLX_MTP_FIXED_DEPTH", "3")
    assert bg._batch_policy_for_next(gen_batch) is None
    assert gen_batch._omlx_mtp_batch_policy is None
