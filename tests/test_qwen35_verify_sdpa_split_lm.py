# SPDX-License-Identifier: Apache-2.0
"""mlx-lm install of the Qwen3.5/3.6 verify-width attention split.

The patch swaps ``mlx_lm.models.qwen3_next.scaled_dot_product_attention``; it
must claim only a batch-1 plain ``KVCache`` verify block and hand everything
else to the function it replaced.
"""

from __future__ import annotations

import mlx.core as mx
import pytest
from mlx_lm.models import qwen3_next
from mlx_lm.models.cache import BatchKVCache, KVCache

import omlx.patches.qwen35_verify_sdpa_split as split

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")

HQ, HKV, HD = 24, 4, 256


@pytest.fixture
def installed(monkeypatch):
    calls = []

    def original(queries, keys, values, cache=None, scale=1.0, mask=None, **kw):
        calls.append(kw)
        return mx.fast.scaled_dot_product_attention(
            queries, keys, values, scale=scale, mask=mask
        )

    monkeypatch.setattr(qwen3_next, "scaled_dot_product_attention", original)
    monkeypatch.setattr(split, "_LM_PATCHED", False)
    assert split.apply_qwen35_verify_sdpa_split_lm_patch()
    yield qwen3_next.scaled_dot_product_attention, calls, original


def _qkv(q_len, kv_len=64, dtype=mx.bfloat16, b=1):
    mx.random.seed(3)
    q = mx.random.normal((b, HQ, q_len, HD)).astype(dtype)
    k = mx.random.normal((b, HKV, kv_len, HD)).astype(dtype)
    v = mx.random.normal((b, HKV, kv_len, HD)).astype(dtype)
    return q, k, v


def test_eligible_verify_block_matches_reference(installed):
    patched, calls, _ = installed
    q, k, v = _qkv(4)
    scale = HD**-0.5
    got = patched(q, k, v, cache=KVCache(), scale=scale, mask="causal")
    ref = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask="causal")
    assert not calls
    assert mx.abs(got.astype(mx.float32) - ref.astype(mx.float32)).max().item() < 2e-2


@pytest.mark.parametrize(
    "case", ["decode", "batch2", "batch_cache", "float32", "head_dim", "array_mask"]
)
def test_ineligible_delegates(installed, case):
    patched, calls, _ = installed
    q, k, v = _qkv(4)
    cache, mask = KVCache(), "causal"
    if case == "decode":
        q, k, v = _qkv(1)
        mask = None
    elif case == "batch2":
        q, k, v = _qkv(4, b=2)
    elif case == "batch_cache":
        cache = BatchKVCache([0])
    elif case == "float32":
        q, k, v = _qkv(4, dtype=mx.float32)
    elif case == "head_dim":
        q, k, v = q[..., :128], k[..., :128], v[..., :128]
    elif case == "array_mask":
        mask = mx.zeros((4, 64), dtype=q.dtype)
    patched(q, k, v, cache=cache, scale=0.1, mask=mask)
    assert len(calls) == 1


def test_failure_delegates(installed, monkeypatch):
    patched, calls, _ = installed

    def boom(*a, **kw):
        raise RuntimeError("kernel")

    monkeypatch.setattr(split, "_split_causal_sdpa", boom)
    q, k, v = _qkv(4)
    patched(q, k, v, cache=KVCache(), scale=0.1, mask="causal")
    assert len(calls) == 1


def test_install_is_idempotent(installed):
    patched, _, _ = installed
    assert split.apply_qwen35_verify_sdpa_split_lm_patch()
    assert qwen3_next.scaled_dot_product_attention is patched


@pytest.mark.parametrize("q_len", [10, 128, 2048])
def test_prefill_width_delegates(installed, q_len):
    patched, calls, _ = installed
    q, k, v = _qkv(q_len, kv_len=2048)
    patched(q, k, v, cache=KVCache(), scale=0.1, mask="causal")
    assert len(calls) == 1


@pytest.mark.parametrize("q_len", [2, 4, 9])
def test_verify_widths_engage(installed, q_len):
    patched, calls, _ = installed
    q, k, v = _qkv(q_len, kv_len=64)
    patched(q, k, v, cache=KVCache(), scale=0.1, mask="causal")
    assert not calls
