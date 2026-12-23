# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Return admission credits to a fixed proxy outside the scheduler thread."""

from __future__ import annotations

import threading
from time import monotonic
from uuid import uuid4

import httpx
from vllm.logger import logger


class HandoffFeedback:
    """One sender per DP engine. Snapshot active leases and retry completions until acknowledged."""

    def __init__(self, url, role, rank, dp, slots, seqs, runtime):
        self.url = url.rstrip("/") + "/internal/handoff"
        self.info = dict(role=role, rank=rank, dp=dp, slots=slots, seqs=seqs, boot=uuid4().hex, **runtime)
        logger.info(
            "P8 handoff feedback role=%s dp=%d/%d slots=%d seqs=%d runtime=%s", role, rank, dp, slots, seqs, runtime
        )
        self._lock = threading.Lock()
        self._active: dict[str, str] = {}
        self._pending: dict[str, str] = {}
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._send, name="handoff-feedback", daemon=True)
        self._thread.start()

    def register(self, key: str, params: dict) -> None:
        credit = params.pop("handoff_credit", None)
        if not isinstance(credit, str) or len(credit) != 32 or any(c not in "0123456789abcdef" for c in credit):
            return
        with self._lock:
            self._active[key] = credit

    def release(self, key: str, reason: str) -> None:
        with self._lock:
            credit = self._active.pop(key, None)
            if credit is None:
                return
            self._pending[credit] = reason
        self._wake.set()

    def _flush(self, client) -> None:
        with self._lock:
            pending = self._pending.copy()
            active = list(self._active.values())
        response = client.post(self.url, json=dict(self.info, done=pending, active=active))
        response.raise_for_status()
        if response.json() != {"ok": True}:
            raise ValueError("Invalid proxy acknowledgement")
        with self._lock:
            for key in pending:
                self._pending.pop(key, None)

    def _send(self) -> None:
        warn_at = 0.0
        with httpx.Client(trust_env=False, timeout=2.0) as client:
            while not self._stop.is_set():
                self._wake.clear()
                try:
                    self._flush(client)
                except (httpx.HTTPError, ValueError) as exc:
                    if monotonic() >= warn_at:
                        logger.warning(
                            "Handoff feedback unavailable dp=%d (%s), retrying", self.info["rank"], type(exc).__name__
                        )
                        warn_at = monotonic() + 15
                    self._stop.wait(0.5)
                else:
                    self._wake.wait(2.0)

    def close(self) -> None:
        self._stop.set()
        self._wake.set()
        self._thread.join(timeout=3)
