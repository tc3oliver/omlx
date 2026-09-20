# SPDX-License-Identifier: Apache-2.0
"""Structured trace for the shadow-prefill publication boundary. Diagnostic only.

Enabled by setting ``OMLX_SHADOW_TRACE`` to a writable path; inert otherwise, so
nothing here runs in an ordinary serve. It exists to answer one question that
ordinary logging could not: the shadow reports a committed canonical prefix of
20,480 tokens while the ordinary restore path recovers 0, and the two ends have
to be compared record by record, keyed on the block hash, to find the first
boundary where they disagree.

Records are one JSON object per line, each with an ``event`` and a monotonic
sequence number, so store-side and restore-side records interleave in causal
order in a single file.
"""

from __future__ import annotations

import itertools
import json
import os
import threading
from typing import Any

_PATH = os.environ.get("OMLX_SHADOW_TRACE") or ""
_LOCK = threading.Lock()
_SEQ = itertools.count()
_ENABLED = bool(_PATH)


def enabled() -> bool:
    return _ENABLED


def _plain(value: Any) -> Any:
    """Make a value JSON-safe without importing mlx or touching device memory."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, bytes):
        return value.hex()[:32]
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value[:64]]
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in list(value.items())[:64]}
    shape = getattr(value, "shape", None)
    if shape is not None:
        return {"shape": list(shape), "dtype": str(getattr(value, "dtype", ""))}
    return repr(value)[:200]


def record(event: str, **fields: Any) -> None:
    if not _ENABLED:
        return
    payload = {"seq": next(_SEQ), "event": event}
    payload.update({k: _plain(v) for k, v in fields.items()})
    line = json.dumps(payload, sort_keys=True)
    try:
        with _LOCK, open(_PATH, "a") as handle:
            handle.write(line + "\n")
    except OSError:
        pass
