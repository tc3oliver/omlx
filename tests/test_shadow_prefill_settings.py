# SPDX-License-Identifier: Apache-2.0
"""Tests for shadow prefill (EXP-003) settings plumbing and usage telemetry."""

import json
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any
from unittest.mock import MagicMock

import pytest

from omlx.engine.base import BaseEngine
from omlx.model_settings import ModelSettings
from omlx.scheduler import SchedulerConfig
from omlx.shadow_prefill import (
    apply_shadow_prefill_settings,
    resolve_shadow_scheduler,
    shadow_usage_fields,
)


class TestModelSettingsRoundTrip:
    def test_defaults(self):
        settings = ModelSettings()
        assert settings.shadow_prefill_enabled is False
        assert settings.shadow_prefill_budget_pct == 0.0
        assert settings.shadow_prefill_publish_mode == "progressive"

    def test_round_trip_through_to_dict_and_from_dict(self):
        settings = ModelSettings(
            shadow_prefill_enabled=True,
            shadow_prefill_budget_pct=15.0,
            shadow_prefill_publish_mode="terminal",
        )
        data = settings.to_dict()
        assert data["shadow_prefill_enabled"] is True
        assert data["shadow_prefill_budget_pct"] == 15.0
        assert data["shadow_prefill_publish_mode"] == "terminal"

        restored = ModelSettings.from_dict(data)
        assert restored.shadow_prefill_enabled is True
        assert restored.shadow_prefill_budget_pct == 15.0
        assert restored.shadow_prefill_publish_mode == "terminal"


class TestModelSettingsValidation:
    def test_invalid_publish_mode_rejected(self):
        with pytest.raises(ValueError, match="shadow_prefill_publish_mode"):
            ModelSettings(shadow_prefill_publish_mode="sideways")

    def test_budget_pct_below_zero_rejected(self):
        with pytest.raises(ValueError, match="shadow_prefill_budget_pct"):
            ModelSettings(shadow_prefill_budget_pct=-1.0)

    def test_budget_pct_above_hundred_rejected(self):
        with pytest.raises(ValueError, match="shadow_prefill_budget_pct"):
            ModelSettings(shadow_prefill_budget_pct=101.0)

    def test_budget_pct_boundaries_accepted(self):
        ModelSettings(shadow_prefill_budget_pct=0.0)
        ModelSettings(shadow_prefill_budget_pct=100.0)

    def test_terminal_mode_accepted(self):
        settings = ModelSettings(shadow_prefill_publish_mode="terminal")
        assert settings.shadow_prefill_publish_mode == "terminal"


class TestReachesSchedulerConfig:
    def test_enabled_settings_land_on_scheduler_config(self):
        scheduler_config = SchedulerConfig()
        settings = ModelSettings(
            shadow_prefill_enabled=True,
            shadow_prefill_budget_pct=7.5,
            shadow_prefill_publish_mode="terminal",
        )
        apply_shadow_prefill_settings(scheduler_config, settings)
        assert scheduler_config.shadow_prefill_enabled is True
        assert scheduler_config.shadow_prefill_budget_pct == 7.5
        assert scheduler_config.shadow_prefill_publish_mode == "terminal"

    def test_default_settings_leave_scheduler_config_disabled(self):
        scheduler_config = SchedulerConfig()
        settings = ModelSettings()
        apply_shadow_prefill_settings(scheduler_config, settings)
        assert scheduler_config.shadow_prefill_enabled is False
        assert scheduler_config.shadow_prefill_budget_pct == 0.0
        assert scheduler_config.shadow_prefill_publish_mode == "progressive"

    def test_missing_settings_object_defaults_safely(self):
        # A model with no ModelSettings entry (getattr falls back).
        scheduler_config = SchedulerConfig()
        apply_shadow_prefill_settings(scheduler_config, object())
        assert scheduler_config.shadow_prefill_enabled is False
        assert scheduler_config.shadow_prefill_budget_pct == 0.0
        assert scheduler_config.shadow_prefill_publish_mode == "progressive"


class TestShadowUsageFields:
    def test_absent_when_scheduler_has_no_shadow_stats(self):
        scheduler = MagicMock(spec=[])  # no shadow_stats attribute at all
        assert shadow_usage_fields(scheduler) is None

    def test_absent_when_disabled(self):
        scheduler = MagicMock()
        scheduler.shadow_stats.return_value = {
            "enabled": False,
            "budget_pct": 0.0,
            "service_share": 0.0,
            "committed_tokens": 0,
            "target_tokens": 0,
            "processed_tokens": 0,
            "canonical_debt_tokens": 0,
            "runnable_steps": 0,
            "scheduled_steps": 0,
            "yielded_steps": 0,
            "resumed_steps": 0,
            "publishes": 0,
            "chunks": 0,
            "service_s": 0.0,
        }
        assert shadow_usage_fields(scheduler) is None

    def test_present_with_prefix_when_enabled(self):
        scheduler = MagicMock()
        scheduler.shadow_stats.return_value = {
            "enabled": True,
            "budget_pct": 10.0,
            "service_share": 0.05,
            "committed_tokens": 4096,
            "target_tokens": 8192,
            "processed_tokens": 4096,
            "canonical_debt_tokens": 4096,
            "runnable_steps": 12,
            "scheduled_steps": 3,
            "yielded_steps": 9,
            "resumed_steps": 2,
            "publishes": 1,
            "chunks": 3,
            "service_s": 0.021,
        }
        fields = shadow_usage_fields(scheduler)
        assert fields is not None
        assert fields == {
            "shadow_enabled": True,
            "shadow_budget_pct": 10.0,
            "shadow_service_share": 0.05,
            "shadow_committed_tokens": 4096,
            "shadow_target_tokens": 8192,
            "shadow_processed_tokens": 4096,
            "shadow_canonical_debt_tokens": 4096,
            "shadow_runnable_steps": 12,
            "shadow_scheduled_steps": 3,
            "shadow_yielded_steps": 9,
            "shadow_resumed_steps": 2,
            "shadow_publishes": 1,
            "shadow_chunks": 3,
            "shadow_service_s": 0.021,
        }


class TestUsageModelsOmitShadowFieldsWhenAbsent:
    def test_openai_usage_excludes_shadow_keys_when_disabled(self):
        from omlx.api.openai_models import Usage

        usage = Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15)
        dumped = usage.model_dump(exclude_none=True)
        assert not any(k.startswith("shadow_") for k in dumped)

    def test_openai_usage_includes_shadow_keys_when_enabled(self):
        from omlx.api.openai_models import Usage

        scheduler = MagicMock()
        scheduler.shadow_stats.return_value = {
            "enabled": True,
            "budget_pct": 10.0,
            "service_share": 0.05,
            "committed_tokens": 4096,
            "target_tokens": 8192,
            "processed_tokens": 4096,
            "canonical_debt_tokens": 4096,
            "runnable_steps": 12,
            "scheduled_steps": 3,
            "yielded_steps": 9,
            "resumed_steps": 2,
            "publishes": 1,
            "chunks": 3,
            "service_s": 0.021,
        }
        fields = shadow_usage_fields(scheduler)
        usage = Usage(
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
            **fields,
        )
        dumped = usage.model_dump(exclude_none=True)
        assert dumped["shadow_enabled"] is True
        assert dumped["shadow_scheduled_steps"] == 3

    def test_anthropic_usage_excludes_shadow_keys_when_disabled(self):
        from omlx.api.anthropic_models import AnthropicUsage

        usage = AnthropicUsage(input_tokens=10, output_tokens=5)
        dumped = usage.model_dump(exclude_none=True)
        assert not any(k.startswith("shadow_") for k in dumped)

    def test_anthropic_usage_includes_shadow_keys_when_enabled(self):
        from omlx.api.anthropic_models import AnthropicUsage

        scheduler = MagicMock()
        scheduler.shadow_stats.return_value = {
            "enabled": True,
            "budget_pct": 10.0,
            "service_share": 0.05,
            "committed_tokens": 4096,
            "target_tokens": 8192,
            "processed_tokens": 4096,
            "canonical_debt_tokens": 4096,
            "runnable_steps": 12,
            "scheduled_steps": 3,
            "yielded_steps": 9,
            "resumed_steps": 2,
            "publishes": 1,
            "chunks": 3,
            "service_s": 0.021,
        }
        fields = shadow_usage_fields(scheduler)
        usage = AnthropicUsage(input_tokens=10, output_tokens=5, **fields)
        dumped = usage.model_dump(exclude_none=True)
        assert dumped["shadow_enabled"] is True
        assert dumped["shadow_scheduled_steps"] == 3


def _shadow_stats(enabled: bool) -> dict[str, Any]:
    return {
        "enabled": enabled,
        "budget_pct": 10.0 if enabled else 0.0,
        "service_share": 0.05 if enabled else 0.0,
        "committed_tokens": 4096 if enabled else 0,
        "target_tokens": 8192 if enabled else 0,
        "processed_tokens": 4096 if enabled else 0,
        "canonical_debt_tokens": 4096 if enabled else 0,
        "runnable_steps": 12 if enabled else 0,
        "scheduled_steps": 3 if enabled else 0,
        "yielded_steps": 9 if enabled else 0,
        "resumed_steps": 2 if enabled else 0,
        "publishes": 1 if enabled else 0,
        "chunks": 3 if enabled else 0,
        "service_s": 0.021 if enabled else 0.0,
    }


class TestResolveShadowScheduler:
    """``engine.scheduler`` alone misses the real, pooled-engine shape."""

    def test_direct_scheduler_attribute_is_used(self):
        scheduler = MagicMock()
        engine = MagicMock(spec=["scheduler"])
        engine.scheduler = scheduler
        assert resolve_shadow_scheduler(engine) is scheduler

    def test_falls_back_to_nested_engine_pool_shape(self):
        # This is the shape a served engine actually has: no direct
        # `.scheduler`, but `._engine.engine.scheduler` nested underneath
        # (see EnginePool._resolve_scheduler_from_engine and
        # tests/integration/test_specprefill_static_prefix_real_model.py).
        scheduler = MagicMock()
        engine = MagicMock(spec=["_engine"])
        engine._engine = MagicMock(spec=["engine"])
        engine._engine.engine = MagicMock(spec=["scheduler"])
        engine._engine.engine.scheduler = scheduler
        assert resolve_shadow_scheduler(engine) is scheduler

    def test_returns_none_when_nothing_is_reachable(self):
        engine = MagicMock(spec=[])
        assert resolve_shadow_scheduler(engine) is None


@dataclass
class _StreamOutput:
    """Minimal stand-in for an engine streaming output."""

    prompt_tokens: int = 10
    completion_tokens: int = 0
    finish_reason: str | None = None
    new_text: str = ""
    finished: bool = False
    tool_calls: list[dict[str, Any]] | None = None
    cached_tokens: int = 0
    generated_at: float | None = None
    first_token_at: float | None = None


class _StreamTokenizer:
    eos_token_id = 2

    def encode(self, text: str) -> list[int]:
        return [100 + i for i, _ in enumerate(text.split())]

    def decode(self, tokens: list[int], skip_special_tokens: bool = True) -> str:
        return f"<decoded:{len(tokens)} tokens>"

    def apply_chat_template(self, messages, tokenize: bool = False, **kwargs) -> str:
        return "\n".join(f"{m.get('role')}: {m.get('content')}" for m in messages)


class _PooledStreamEngine(BaseEngine):
    """Mimics what EnginePool actually hands ``stream_chat_completion``.

    No direct ``.scheduler``; the real scheduler is nested at
    ``self._engine.engine.scheduler``, matching production engine wrappers.
    """

    def __init__(self, scheduler: Any):
        self._tokenizer = _StreamTokenizer()
        self._engine = MagicMock(spec=["engine"])
        self._engine.engine = MagicMock(spec=["scheduler"])
        self._engine.engine.scheduler = scheduler

    @property
    def model_name(self) -> str:
        return "test-model"

    @property
    def tokenizer(self):
        return self._tokenizer

    @property
    def model_type(self) -> str | None:
        return "llama"

    async def start(self) -> None:
        pass

    async def stop(self) -> None:
        pass

    async def generate(self, prompt: str, **kwargs) -> _StreamOutput:
        return _StreamOutput(completion_tokens=1, finish_reason="stop")

    async def stream_generate(self, prompt: str, **kwargs) -> AsyncIterator[_StreamOutput]:
        yield _StreamOutput(new_text="hi", completion_tokens=1, finish_reason="stop")

    async def chat(self, messages, **kwargs) -> _StreamOutput:
        return _StreamOutput(completion_tokens=1, finish_reason="stop")

    async def stream_chat(self, messages, **kwargs) -> AsyncIterator[_StreamOutput]:
        yield _StreamOutput(new_text="hi", completion_tokens=1)
        yield _StreamOutput(
            new_text=" there",
            completion_tokens=2,
            finish_reason="stop",
            finished=True,
        )

    def get_stats(self) -> dict[str, Any]:
        return {}

    def get_cache_stats(self) -> dict[str, Any] | None:
        return None


async def _final_usage_chunk_from_stream(scheduler: Any) -> dict[str, Any] | None:
    from omlx.api.openai_models import ChatCompletionRequest, Message
    from omlx.server import stream_chat_completion

    engine = _PooledStreamEngine(scheduler)
    request = ChatCompletionRequest(
        model="test-model",
        messages=[Message(role="user", content="Hi")],
        stream=True,
        stream_options={"include_usage": True},
    )
    messages = [{"role": "user", "content": "Hi"}]

    last_usage_event = None
    async for event in stream_chat_completion(
        engine,
        messages,
        request,
        max_tokens=16,
        temperature=0.7,
        top_p=0.9,
        top_k=40,
    ):
        if event == "data: [DONE]\n\n":
            continue
        data = json.loads(event[len("data: ") : -2])
        if data.get("usage") is not None:
            last_usage_event = data["usage"]
    return last_usage_event


class TestStreamingChatCompletionUsageAssembly:
    """Regression coverage for the actual streamed-response usage path.

    A previous fix wired ``shadow_usage_fields`` into this site but reached
    it via ``getattr(engine, "scheduler", None)``, which is None for a
    pooled/served engine whose scheduler is nested at
    ``engine._engine.engine.scheduler``. That made the fields silently and
    permanently absent even with shadow prefill enabled.
    """

    @pytest.mark.asyncio
    async def test_shadow_fields_present_in_streamed_usage_when_enabled(self):
        scheduler = MagicMock()
        scheduler.shadow_stats.return_value = _shadow_stats(enabled=True)

        usage = await _final_usage_chunk_from_stream(scheduler)

        assert usage is not None
        assert usage.get("shadow_enabled") is True
        assert usage.get("shadow_scheduled_steps") == 3

    @pytest.mark.asyncio
    async def test_shadow_fields_absent_in_streamed_usage_when_disabled(self):
        scheduler = MagicMock()
        scheduler.shadow_stats.return_value = _shadow_stats(enabled=False)

        usage = await _final_usage_chunk_from_stream(scheduler)

        assert usage is not None
        assert not any(k.startswith("shadow_") for k in usage)

    @pytest.mark.asyncio
    async def test_shadow_fields_absent_in_streamed_usage_when_no_scheduler(self):
        usage = await _final_usage_chunk_from_stream(None)

        assert usage is not None
        assert not any(k.startswith("shadow_") for k in usage)
