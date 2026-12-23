# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Single authority for a trusted, dedicated, internally load-balanced P/D pair."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import os
from collections import Counter, deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from time import monotonic
from urllib.parse import urlsplit
from uuid import uuid4

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

logger = logging.getLogger("uvicorn.error")
ROLES = ("P", "D")
HEARTBEAT_TTL = 8


def trace(stage, ref, **values):
    marker = os.environ.get("VLLM_ASCEND_HANDOFF_TRACE", "")
    if marker == "1" or (os.path.isabs(marker) and os.path.isfile(marker)):
        logger.info("P8TRACE %s", json.dumps(dict(ref=ref, stage=stage, **values), separators=(",", ":")))


class Feedback(BaseModel):
    role: str
    rank: int = Field(ge=0)
    dp: int = Field(gt=0)
    slots: int = Field(gt=0)
    seqs: int = Field(gt=0)
    block: int
    mbt: int = Field(gt=0)
    async_scheduling: bool
    speculative_tokens: int = Field(ge=0)
    boot: str = Field(min_length=32, max_length=32)
    done: dict[str, str]
    active: list[str]


@dataclass
class Lease:
    p: int
    d: int
    started: float
    queued_ms: float
    token: str = field(default_factory=lambda: uuid4().hex)
    ref: str = ""
    sent: set = field(default_factory=set)
    released: dict = field(default_factory=dict)
    ended: float | None = None
    depth: int = 0
    p_load: int = 0
    d_load: int = 0
    ticket: bool = False
    error: str | None = None
    stream_done: bool = False

    def rank(self, role):
        return self.p if role == "P" else self.d


class Gate:
    """All state transitions run synchronously on one event loop. No worker-local duplicate quotas."""

    def __init__(self, sizes, limits, *, queue_limit=4096, queue_timeout=300, policy="joint"):
        if min(*sizes.values(), *limits.values(), queue_limit, queue_timeout) <= 0:
            raise ValueError("All capacities and timeouts must be positive")
        self.sizes, self.limits = sizes, limits
        self.queue_limit, self.queue_timeout, self.policy = queue_limit, queue_timeout, policy
        self.in_use = {r: [0] * sizes[r] for r in ROLES}
        self.peak = {r: [0] * sizes[r] for r in ROLES}
        self.cursor = dict.fromkeys(ROLES, 0)
        self.leases: dict[str, Lease] = {}
        self.boot = uuid4().hex
        self.engines = {}
        self.rank_reports = {}
        self.conflicts = set()
        self.waiters = deque()
        self.counts = Counter(
            dict.fromkeys(
                (
                    "total_requests",
                    "ticket_received",
                    "no_ticket",
                    "ticket_forwarded",
                    "normal_handoff",
                    "ticket_removed",
                    "errors",
                    "orphans",
                    "rank_conflicts",
                ),
                0,
            )
        )

    def ready(self):
        now = monotonic()
        return (
            not self.conflicts
            and len(self.engines) == sum(self.sizes.values())
            and all(now - t < HEARTBEAT_TTL for _, t in self.engines.values())
            and len({cfg[3] for cfg, _ in self.engines.values()}) == 1
        )

    def snapshot(self):
        return dict(
            self.counts,
            boot=self.boot,
            ready=self.ready(),
            conflicting_ranks=sorted(f"{r}{i}" for r, i in self.conflicts),
            policy=self.policy,
            waiting=len(self.waiters),
            outstanding=len(self.leases),
            in_use=self.in_use,
            peaks=self.peak,
            limits=self.limits,
            ranks={
                f"{r}{i}": dict(
                    age_s=round(monotonic() - t, 2),
                    slots=cfg[1],
                    seqs=cfg[2],
                    block=cfg[3],
                    mbt=cfg[4],
                    async_scheduling=cfg[5],
                    speculative_tokens=cfg[6],
                )
                for (r, i), (cfg, t) in self.engines.items()
            },
            engine_boot={f"{r}{i}": cfg[0] for (r, i), (cfg, t) in self.engines.items()},
        )

    def feedback(self, msg):
        role, rank = msg.role, msg.rank
        if role not in ROLES or rank >= self.sizes[role]:
            raise HTTPException(409, "Unknown role or rank")
        owner = role, rank
        previous = self.engines.get(owner)
        identity = (msg.boot, msg.slots, msg.seqs, msg.block, msg.mbt, msg.async_scheduling, msg.speculative_tokens)
        # A 409 alone leaves the original registration live. Remember both
        # reporters so another heartbeat cannot silently reopen admission.
        now = monotonic()
        reports = self.rank_reports.setdefault(owner, {})
        reports[identity] = now
        for source, at in list(reports.items()):
            if now - at >= HEARTBEAT_TTL:
                del reports[source]
        if len(reports) > 1:
            if owner not in self.conflicts:
                self.counts["rank_conflicts"] += 1
                logger.error("P8 admission paused, duplicate rank %s%d", role, rank)
            self.conflicts.add(owner)
            # The incumbent can still drain existing requests in this state.
            if not previous or previous[0] != identity:
                raise HTTPException(409, "Duplicate live rank")
        if msg.dp != self.sizes[role] or min(msg.slots, msg.seqs) < self.limits[role]:
            self.engines.pop(owner, None)
            raise HTTPException(409, "Inconsistent DP size or per-rank capacity")
        # After a proxy restart wait for pre-existing requests to drain.
        if any(key not in self.leases for key in msg.active):
            self.engines.pop((role, rank), None)
            raise HTTPException(409, "Untracked engine leases, drain before admitting work")
        for key in (*msg.active, *msg.done):
            lease = self.leases.get(key)
            if lease and (lease.rank(role) != rank or role not in lease.sent):
                self.engines.pop((role, rank), None)
                self.counts["rank_mismatch"] += 1
                raise HTTPException(409, "Engine ignored DP routing")
        if not previous or previous[0] != identity:
            logger.info(
                "P8 rank online role=%s rank=%d slots=%d seqs=%d block=%d mbt=%d async=%s drafts=%d",
                role,
                rank,
                msg.slots,
                msg.seqs,
                msg.block,
                msg.mbt,
                msg.async_scheduling,
                msg.speculative_tokens,
            )
        self.engines[owner] = identity, now
        if len(reports) == 1 and owner in self.conflicts:
            self.conflicts.remove(owner)
            logger.info("P8 duplicate rank cleared %s%d", role, rank)
        for key, reason in msg.done.items():
            if lease := self.leases.get(key):
                self.release(lease, role, reason)
        # Only reconcile ambiguous transport failures after the client has
        # gone AND the owning scheduler reports no such request after grace.
        for lease in list(self.leases.values()):
            if (
                lease.ended is not None
                and monotonic() - lease.ended >= 60
                and lease.rank(role) == rank
                and role not in lease.released
                and lease.token not in msg.active
            ):
                self.counts["orphans"] += 1
                logger.warning("P8 missing release reconciled ref=%s role=%s rank=%d", lease.ref, role, rank)
                self.release(lease, role, "orphan")
        self.dispatch()

    def pick(self, role):
        loads = self.in_use[role]
        pos = self.cursor[role]
        rank = min(range(len(loads)), key=lambda i: (loads[i], (i - pos) % len(loads)))
        if self.policy == "joint" and loads[rank] >= self.limits[role]:
            return None
        return rank

    def dispatch(self):
        while self.waiters and self.ready():
            p, d = (self.pick(r) for r in ROLES)
            if p is None or d is None:
                return
            future, queued, depth = self.waiters.popleft()
            if future.cancelled():
                continue
            now = monotonic()
            lease = Lease(p, d, now, round(1000 * (now - queued), 3))
            self.leases[lease.token] = lease
            for role, rank in (("P", p), ("D", d)):
                self.in_use[role][rank] += 1
                self.cursor[role] = (rank + 1) % self.sizes[role]
                self.peak[role][rank] = max(self.peak[role][rank], self.in_use[role][rank])
            self.counts["admitted"] += 1
            lease.depth, lease.p_load, lease.d_load = depth, self.in_use["P"][p], self.in_use["D"][d]
            future.set_result(lease)

    async def acquire(self):
        self.counts["total_requests"] += 1
        if not self.ready() or len(self.waiters) >= self.queue_limit:
            self.counts["rejected"] += 1
            raise HTTPException(503, "Ranks not ready or queue full")
        item = asyncio.get_running_loop().create_future(), monotonic(), len(self.waiters)
        self.waiters.append(item)
        self.dispatch()
        try:
            return await asyncio.wait_for(item[0], timeout=self.queue_timeout)
        except (TimeoutError, asyncio.CancelledError) as exc:
            self.counts["queue_abort"] += 1
            if item[0].done() and not item[0].cancelled():
                self.end(item[0].result())
            elif item in self.waiters:
                self.waiters.remove(item)
            if isinstance(exc, asyncio.TimeoutError):
                logger.warning("P8 ingress timeout queued=%d in_use=%s", len(self.waiters), self.in_use)
                raise HTTPException(503, "Admission queue timeout") from exc
            raise

    def fail(self, lease, reason):
        # A bad stream and a later scheduler error can describe the same request.
        if lease.error is None:
            lease.error = reason
            self.counts["errors"] += 1
            if lease.ref:
                trace("Proxy.error", lease.ref, reason=reason, p=lease.p, d=lease.d)

    def release(self, lease, role, reason):
        if role in lease.released:
            return
        lease.released[role] = (reason, round((monotonic() - lease.started) * 1000, 3))
        self.in_use[role][lease.rank(role)] -= 1
        self.counts[role + "_returned"] += 1
        if reason == "expired":
            self.counts["expired"] += 1
        if (role == "D" and reason != "finished") or (role == "P" and reason not in ("finished_sending", "no_ticket")):
            self.fail(lease, "abnormal_" + role + "_release")
        self._retire(lease)

    def _retire(self, lease):
        if len(lease.released) == 2 and lease.ended is not None and self.leases.pop(lease.token, None):
            if lease.ref:
                if lease.ticket and not lease.error:
                    self.counts["normal_handoff"] += 1
                trace("Proxy.return", lease.ref, p=lease.p, d=lease.d, releases=lease.released, error=lease.error)
            else:
                logger.warning(
                    "P8 admission ended before handoff p=%s d=%s releases=%s", lease.p, lease.d, lease.released
                )

    def end(self, lease):
        if lease.ended is not None:
            return
        lease.ended = monotonic()
        for role in ROLES:
            if role not in lease.sent:
                self.release(lease, role, "unsent")
        self._retire(lease)
        self.dispatch()


def prefill(body, token):
    data = dict(
        body,
        stream=False,
        max_tokens=1,
        kv_transfer_params=dict(
            do_remote_decode=True,
            do_remote_prefill=False,
            cache_only=True,
            handoff_credit=token,
            remote_engine_id=None,
            remote_block_ids=None,
            remote_host=None,
            remote_port=None,
        ),
    )
    for key in ("stream_options", "min_tokens"):
        data.pop(key, None)
    if "max_completion_tokens" in data:
        data["max_completion_tokens"] = 1
    return data


def handoff(result, lease):
    if (
        not isinstance(result, dict)
        or not isinstance(result.get("kv_transfer_params"), dict)
        or not isinstance(result.get("usage"), dict)
    ):
        raise HTTPException(502, "Missing encoder-only response fields")
    params = result["kv_transfer_params"]
    length, covered = params.get("remote_num_prompt_tokens"), params.get("remote_num_cached_tokens")
    blocks = params.get("remote_block_ids")
    if (
        params.get("handoff_producer_dp") != lease.p
        or params.get("cache_only") is not True
        or params.get("do_remote_prefill") is not True
        or params.get("do_remote_decode")
        or params.get("do_virtual")
        or result["usage"].get("completion_tokens") != 0
        or not isinstance(params.get("remote_request_id"), str)
        or type(covered) is not int
        or type(length) is not int
        or not 0 <= covered <= length
        or not isinstance(blocks, list)
        or not all(isinstance(group, list) for group in blocks)
        or (covered and not any(blocks))
        or not all(params.get(k) for k in ("remote_host", "remote_port", "remote_engine_id", "remote_request_id"))
    ):
        raise HTTPException(502, "Wrong P rank or invalid encoder-only response")
    lease.ref = hashlib.sha256(params["remote_request_id"].encode()).hexdigest()[:24]
    lease.ticket = params.get("encoder_ticket") is not None
    trace(
        "Proxy.admit",
        lease.ref,
        p=lease.p,
        d=lease.d,
        queue_ms=lease.queued_ms,
        depth=lease.depth,
        p_load=lease.p_load,
        d_load=lease.d_load,
        ticket=params.get("encoder_ticket") is not None,
    )
    return dict(params, handoff_credit=lease.token)


def checked_choices(payload):
    if not isinstance(payload, dict) or payload.get("error") is not None or payload.get("object") == "error":
        raise ValueError("Backend reported an error")
    choices = payload.get("choices", [])
    if not isinstance(choices, list) or any(
        not isinstance(choice, dict) or choice.get("finish_reason") in ("error", "abort", "aborted")
        for choice in choices
    ):
        raise ValueError("Invalid completion")
    return choices


async def relay_stream(response, gate, lease, timed, rid, urls, start, p_start, p_done, d_start):
    """vLLM can return HTTP 200 before reporting generation errors in SSE data."""
    first = last = None
    seen_choices = False
    done = False
    frame = []
    tokens = 0
    async for line in response.aiter_lines():
        if not line:
            # Send each complete SSE event in one write. A truncated [DONE]
            # without the terminating blank line is not a complete event.
            yield "\n".join(frame) + "\n\n"
            frame.clear()
            if done:
                lease.stream_done = True
            continue
        frame.append(line)
        if line.startswith("event:") and line[6:].strip() == "error":
            gate.fail(lease, "stream_error")
        if line.startswith("data:"):
            data = line[5:].strip()
            if data == "[DONE]":
                done = True
                if not seen_choices:
                    gate.fail(lease, "empty_stream")
                if timed and first is not None and not lease.error:
                    timing = dict(
                        request_id=rid,
                        status="ok",
                        p_endpoint=urls["P"],
                        d_endpoint=urls["D"],
                        output_tokens=tokens,
                        proxy_ingress_ms=(p_start - start) * 1000,
                        p_prefill_ms=(p_done - p_start) * 1000,
                        proxy_handoff_ms=(d_start - p_done) * 1000,
                        d_ttft_ms=(first - d_start) * 1000,
                        proxy_ttft_ms=(first - start) * 1000,
                        d_stream_tpot_ms=(last - first) * 1000 / (tokens - 1) if tokens > 1 else None,
                    )
                    yield "data: " + json.dumps({"p8_timing": timing}) + "\n\n"
            elif data:
                try:
                    choices = checked_choices(json.loads(data))
                    seen_choices |= bool(choices)
                    if timed:
                        for choice in choices:
                            if ids := choice.get("token_ids"):
                                last = monotonic()
                                first = first or last
                                tokens += len(ids)
                except (ValueError, TypeError):
                    # Preserve the original error for the client.
                    gate.fail(lease, "stream_error")
    if frame:
        gate.fail(lease, "incomplete_stream")
        yield "\n".join(frame) + "\n"


class Relay(StreamingResponse):
    """Own the backend connection even if the client disconnects before the first chunk."""

    def __init__(self, content, upstream, gate, lease):
        self.upstream, self.gate, self.lease = upstream, gate, lease
        super().__init__(content, media_type="text/event-stream")

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            if not self.lease.stream_done:
                self.gate.fail(self.lease, "incomplete_stream")
            self.gate.end(self.lease)
            await self.upstream.aclose()


async def watch_disconnect(request, owner):
    while True:
        if (await request.receive())["type"] == "http.disconnect":
            owner.cancel()
            return


def make_app(gate, urls, peers, *, transport=None):
    @asynccontextmanager
    async def lifespan(app):
        limits = httpx.Limits(max_connections=None, max_keepalive_connections=256)
        async with httpx.AsyncClient(trust_env=False, limits=limits, timeout=600, transport=transport) as client:
            app.state.client = client
            yield

    app = FastAPI(lifespan=lifespan)

    @app.post("/internal/handoff")
    async def report(request: Request, msg: Feedback):
        if not request.client or request.client.host not in peers:
            raise HTTPException(403, "Unexpected feedback peer")
        gate.feedback(msg)
        return {"ok": True}

    @app.get("/arm_stats")
    async def stats():
        return gate.snapshot()

    @app.get("/healthcheck")
    async def health():
        return dict(
            mode="p8",
            timing_schema=1,
            experiment="B",
            endpoints={r: [url] for r, url in urls.items()},
            prefill_instances=1,
            decode_instances=1,
            request_num=len(gate.waiters) + len(gate.leases),
            ready=gate.ready(),
            policy=gate.policy,
        )

    @app.get("/v1/models")
    async def models(request: Request):
        reply = await app.state.client.get(urls["D"] + "/v1/models", headers=auth(request))
        return Response(reply.content, status_code=reply.status_code, media_type="application/json")

    def auth(request):
        return {"Authorization": request.headers["authorization"]} if "authorization" in request.headers else {}

    @app.post("/v1/chat/completions")
    @app.post("/v1/completions")
    async def serve(request: Request):
        start = monotonic()
        body = await request.json()
        if (
            not isinstance(body, dict)
            or body.get("n", 1) != 1
            or body.get("use_beam_search")
            or body.get("best_of", 1) not in (None, 1)
            or "kv_transfer_params" in body
        ):
            raise HTTPException(400, "One request per lease, no external KV routing")
        prompt = body.get("prompt")
        if isinstance(prompt, list) and not all(type(i) is int for i in prompt):
            raise HTTPException(400, "Batched prompts are unsupported")
        rid = request.headers.get("X-Request-Id") or body.get("request_id") or uuid4().hex
        body["request_id"] = rid
        client = app.state.client
        watcher = asyncio.create_task(watch_disconnect(request, asyncio.current_task()))
        lease = None
        upstream = None
        streaming = False
        try:
            lease = await gate.acquire()

            def headers(role):
                return {**auth(request), "X-Request-Id": rid, "X-data-parallel-rank": str(lease.rank(role))}

            path = request.url.path
            p_start = monotonic()
            lease.sent.add("P")
            producer = await client.post(urls["P"] + path, headers=headers("P"), json=prefill(body, lease.token))
            p_done = monotonic()
            if not producer.is_success:
                gate.fail(lease, "prefill_http_error")
                if 400 <= producer.status_code < 500:
                    gate.release(lease, "P", "rejected")
                return Response(producer.content, status_code=producer.status_code, media_type="application/json")
            params = handoff(producer.json(), lease)
            gate.counts["ticket_received" if lease.ticket else "no_ticket"] += 1
            body["kv_transfer_params"] = params
            message = client.build_request("POST", urls["D"] + path, headers=headers("D"), json=body)
            d_start = monotonic()
            lease.sent.add("D")
            upstream = await client.send(message, stream=True)
            if not upstream.is_success:
                gate.fail(lease, "decode_http_error")
                if 400 <= upstream.status_code < 500:
                    gate.release(lease, "D", "rejected")
                return Response(await upstream.aread(), status_code=upstream.status_code, media_type="application/json")
            if lease.ticket:
                gate.counts["ticket_forwarded"] += 1
            if not body.get("stream"):
                raw = await upstream.aread()
                result = json.loads(raw)
                if not checked_choices(result) and not result.get("token_ids"):
                    raise ValueError("Missing completion")
                return Response(raw, media_type="application/json")
            timed = request.headers.get("X-P8-Timing") == "1" and body.get("return_token_ids")
            content = relay_stream(upstream, gate, lease, timed, rid, urls, start, p_start, p_done, d_start)
            relay = Relay(content, upstream, gate, lease)
            streaming = True
            return relay
        except (HTTPException, asyncio.CancelledError):
            if lease:
                gate.fail(lease, "rejected_or_cancelled")
            raise
        except (httpx.HTTPError, ValueError) as exc:
            if lease:
                gate.fail(lease, "invalid_backend_response")
            raise HTTPException(502, "Backend unavailable or invalid response") from exc
        finally:
            watcher.cancel()
            if lease and not streaming:
                gate.end(lease)
                if upstream is not None:
                    await upstream.aclose()

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18700)
    parser.add_argument("--prefill", required=True)
    parser.add_argument("--decode", required=True)
    parser.add_argument("--p-dp", type=int, default=4)
    parser.add_argument("--d-dp", type=int, default=8)
    parser.add_argument("--p-limit", type=int, default=16)
    parser.add_argument("--d-limit", type=int, default=16)
    parser.add_argument("--queue-limit", type=int, default=4096)
    parser.add_argument("--queue-timeout", type=float, default=300)
    parser.add_argument("--feedback-peer", action="append", default=[], help="Additional trusted engine source IP")
    parser.add_argument("--policy", choices=("joint", "observe"), default="joint")
    args = parser.parse_args()
    endpoints = {"P": args.prefill.rstrip("/"), "D": args.decode.rstrip("/")}
    allowed = set(args.feedback_peer)
    for endpoint in endpoints.values():
        origin = urlsplit(endpoint)
        if (
            origin.scheme not in ("http", "https")
            or not origin.hostname
            or origin.path
            or origin.username
            or origin.query
            or origin.fragment
        ):
            parser.error("Use a P/D HTTP origin with no path")
        allowed.add(origin.hostname)
    ledger = Gate(
        {"P": args.p_dp, "D": args.d_dp},
        {"P": args.p_limit, "D": args.d_limit},
        queue_limit=args.queue_limit,
        queue_timeout=args.queue_timeout,
        policy=args.policy,
    )
    uvicorn.run(
        make_app(ledger, endpoints, allowed),
        host=args.host,
        port=args.port,
        workers=1,
        proxy_headers=False,
        access_log=False,
    )
