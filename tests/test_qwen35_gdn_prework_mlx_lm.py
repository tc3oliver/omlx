# SPDX-License-Identifier: Apache-2.0
"""Fused verify prework on mlx-lm Qwen3.5 ``GatedDeltaNet._process_chunk``."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx_lm.models import qwen3_5 as q35
from mlx_lm.models.gated_delta import gated_delta_update, normalize_qk

from omlx.patches import qwen35_gdn_prework as prework_mod

pytestmark = pytest.mark.skipif(
    not mx.metal.is_available(), reason="requires Metal"
)

HK, HV, DK, DV = 2, 4, 128, 128


def _stock_process_chunk(
    self, qkv_chunk, a_chunk, b_chunk, conv_state, ssm_state, ssm_mask=None,
    lengths=None,
):
    """The MTP patch's ``_process_chunk`` (mlx_lm_mtp/qwen35_model.py)."""
    batch, rows = qkv_chunk.shape[:2]
    conv_in = mx.concatenate([conv_state, qkv_chunk], axis=1)
    n_keep = self.conv_kernel_size - 1
    if lengths is not None:
        ends = mx.clip(lengths, 0, rows)
        positions = (ends[:, None] + mx.arange(n_keep))[..., None]
        new_conv_state = mx.take_along_axis(conv_in, positions, axis=1)
    else:
        new_conv_state = mx.contiguous(conv_in[:, -n_keep:])
    conv_out = nn.silu(self.conv1d(conv_in))
    q, k, v = [
        t.reshape(batch, rows, h, d)
        for t, h, d in zip(
            mx.split(conv_out, [self.key_dim, 2 * self.key_dim], -1),
            [self.num_k_heads, self.num_k_heads, self.num_v_heads],
            [self.head_k_dim, self.head_k_dim, self.head_v_dim],
        )
    ]
    q, k = normalize_qk(q, k, inv_scale=self.head_k_dim**-0.5, eps=1e-6)
    out, new_ssm_state = gated_delta_update(
        q, k, v, a_chunk, b_chunk, self.A_log, self.dt_bias, ssm_state, ssm_mask,
        use_kernel=not self.training,
    )
    return out, new_conv_state, new_ssm_state


@pytest.fixture
def patched(monkeypatch):
    monkeypatch.setattr(
        q35.GatedDeltaNet, "_process_chunk", _stock_process_chunk, raising=False
    )
    assert prework_mod.apply_qwen35_mlx_lm_gdn_prework_patch()
    monkeypatch.setattr(prework_mod, "_MLX_LM_PREWORK_WARNED", False)
    yield q35.GatedDeltaNet._process_chunk


def _layer(dtype=mx.bfloat16):
    mx.random.seed(5)
    cfg = SimpleNamespace(
        hidden_size=256,
        linear_num_value_heads=HV,
        linear_num_key_heads=HK,
        linear_key_head_dim=DK,
        linear_value_head_dim=DV,
        linear_conv_kernel_dim=4,
        rms_norm_eps=1e-6,
    )
    layer = q35.GatedDeltaNet(cfg)
    layer.eval()
    layer.conv1d.weight = (layer.conv1d.weight * 4).astype(dtype)
    return layer


def _inputs(layer, batch, seq, dtype=mx.bfloat16):
    c = layer.conv_dim
    qkv = (mx.random.normal((batch, seq, c)) * 0.5).astype(dtype)
    conv_state = (mx.random.normal((batch, 3, c)) * 0.5).astype(dtype)
    a = mx.random.normal((batch, seq, HV)).astype(dtype)
    b = mx.random.normal((batch, seq, HV)).astype(dtype)
    ssm = (mx.random.normal((batch, HV, DV, DK)) * 0.1).astype(mx.float32)
    return qkv, a, b, conv_state, ssm


def _equal(ref, got):
    assert len(ref) == len(got)
    for r, g in zip(ref, got):
        assert r.shape == g.shape and r.dtype == g.dtype
        assert bool((r == g).all().item())


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("seq", [2, 4, 9])
@pytest.mark.parametrize("batch", [1, 3])
def test_fused_matches_stock_chain(patched, batch, seq, dtype, monkeypatch):
    layer = _layer(dtype)
    args = _inputs(layer, batch, seq, dtype)
    ref = _stock_process_chunk(layer, *args)

    calls = []
    real = prework_mod.gdn_prework_fused
    monkeypatch.setattr(
        prework_mod, "gdn_prework_fused", lambda *a: calls.append(1) or real(*a)
    )
    _equal(ref, patched(layer, *args))
    assert calls, "fused kernel did not engage"


def test_install_is_idempotent(patched):
    first = q35.GatedDeltaNet._process_chunk
    assert prework_mod.apply_qwen35_mlx_lm_gdn_prework_patch()
    assert q35.GatedDeltaNet._process_chunk is first


def test_not_installed_without_process_chunk(monkeypatch):
    monkeypatch.delattr(q35.GatedDeltaNet, "_process_chunk", raising=False)
    assert prework_mod.apply_qwen35_mlx_lm_gdn_prework_patch() is False
    assert not hasattr(q35.GatedDeltaNet, "_process_chunk")


def _delegates(patched, layer, args, monkeypatch, **kwargs):
    def boom(*a, **k):
        raise AssertionError("fused kernel must not run")

    monkeypatch.setattr(prework_mod, "gdn_prework_fused", boom)
    _equal(_stock_process_chunk(layer, *args, **kwargs), patched(layer, *args, **kwargs))


def test_delegates_outside_verify_width(patched, monkeypatch):
    layer = _layer()
    for seq in (1, 10):
        _delegates(patched, layer, _inputs(layer, 1, seq), monkeypatch)


def test_delegates_with_mask_or_lengths(patched, monkeypatch):
    layer = _layer()
    args = _inputs(layer, 2, 4)
    mask = mx.array([[True] * 4, [True, True, False, False]])
    _delegates(patched, layer, args, monkeypatch, ssm_mask=mask)
    _delegates(patched, layer, args, monkeypatch, lengths=mx.array([4, 2]))


def test_delegates_on_dtype_and_state_mismatch(patched, monkeypatch):
    layer = _layer()
    qkv, a, b, conv_state, ssm = _inputs(layer, 1, 4)
    _delegates(
        patched, layer, (qkv, a, b, conv_state.astype(mx.float16), ssm), monkeypatch
    )
    assert not prework_mod._mlx_lm_prework_eligible(
        layer, qkv, conv_state[:, :2], None, None
    )
    _delegates(
        patched,
        layer,
        (qkv.astype(mx.float32), a, b, conv_state.astype(mx.float32), ssm),
        monkeypatch,
    )


def test_ineligible_for_other_geometry_and_training():
    layer = _layer()
    qkv, _, _, conv_state, _ = _inputs(layer, 1, 4)
    assert prework_mod._mlx_lm_prework_eligible(layer, qkv, conv_state, None, None)
    layer.head_k_dim = 64
    assert not prework_mod._mlx_lm_prework_eligible(layer, qkv, conv_state, None, None)
    layer.head_k_dim = DK
    layer.train()
    assert not prework_mod._mlx_lm_prework_eligible(layer, qkv, conv_state, None, None)


def test_subclass_is_not_claimed(patched, monkeypatch):
    class Sub(q35.GatedDeltaNet):
        pass

    layer = _layer()
    layer.__class__ = Sub
    _delegates(patched, layer, _inputs(layer, 1, 4), monkeypatch)


def test_kernel_failure_warns_once_and_delegates(patched, monkeypatch, caplog):
    layer = _layer()
    args = _inputs(layer, 1, 4)

    def boom(*a, **k):
        raise RuntimeError("kernel unavailable")

    monkeypatch.setattr(prework_mod, "gdn_prework_fused", boom)
    ref = _stock_process_chunk(layer, *args)
    with caplog.at_level(logging.WARNING, logger=prework_mod.logger.name):
        _equal(ref, patched(layer, *args))
        _equal(ref, patched(layer, *args))
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1


def test_engaged_log_once_per_width(patched, monkeypatch, caplog):
    monkeypatch.setattr(prework_mod, "_MLX_LM_PREWORK_ENGAGED", set())
    layer = _layer()
    with caplog.at_level(logging.INFO, logger=prework_mod.logger.name):
        for seq in (4, 4, 3):
            patched(layer, *_inputs(layer, 1, seq))
    lines = [r.getMessage() for r in caplog.records if "engaged" in r.getMessage()]
    assert lines == [
        "[gdn-prework] mlx-lm fused verify prework engaged (S=4)",
        "[gdn-prework] mlx-lm fused verify prework engaged (S=3)",
    ]
