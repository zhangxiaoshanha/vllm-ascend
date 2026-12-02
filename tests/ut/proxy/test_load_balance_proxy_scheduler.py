import asyncio
import json
from contextlib import aclosing
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import HTTPException

from examples.disaggregated_prefill_v1 import load_balance_proxy_server_example as proxy


def test_cache_only_prefill_payload_preserves_the_decode_request():
    request = {"prompt": [10, 20], "stream": True, "max_tokens": 64, "min_tokens": 4}
    prefill = proxy.build_prefill_request(request, cache_only=True)

    assert prefill["kv_transfer_params"]["do_remote_decode"] is True
    assert prefill["kv_transfer_params"]["cache_only"] is True
    assert prefill["stream"] is False
    assert prefill["max_tokens"] == 1
    assert "min_tokens" not in prefill
    assert request == {"prompt": [10, 20], "stream": True, "max_tokens": 64, "min_tokens": 4}
    assert "cache_only" not in proxy.build_prefill_request(request)["kv_transfer_params"]


@pytest.mark.parametrize("payload", [{"prompt": ["a", "b"]}, {"prompt": "a", "n": 2}])
def test_cache_only_prefill_rejects_multiple_outputs(payload):
    with pytest.raises(HTTPException) as exc:
        proxy.build_prefill_request(payload, cache_only=True)
    assert exc.value.status_code == 400


@pytest.mark.parametrize("valid_handoff", [True, False])
def test_cache_only_completions_requires_a_producer_handoff(monkeypatch, valid_handoff):
    handoff = {"do_remote_prefill": True, "cache_only": True, "remote_num_cached_tokens": 0, "remote_block_ids": [[]]}
    received = []

    def backend(request):
        received.append((request.url.host, json.loads(request.content)))
        if request.url.host == "prefill":
            return httpx.Response(200, json={"kv_transfer_params": handoff if valid_handoff else {}})
        return httpx.Response(200, json={"choices": [{"text": "x", "index": 0, "finish_reason": "length"}]})

    assignments = {"begin_request": {"key": "p"}, "pick_decoder": {"key": "d", "host": "decode", "port": 8002}}
    schedule = AsyncMock(side_effect=lambda op, *args, **kwargs: assignments.get(op))
    monkeypatch.setattr(
        proxy,
        "get_global_args",
        lambda: SimpleNamespace(enable_prefill_affinity=False, cache_only_prefill=True, max_retries=1, retry_delay=0),
    )

    async def run():
        transport = httpx.MockTransport(backend)
        async with (
            httpx.AsyncClient(transport=transport, base_url="http://prefill") as prefill,
            httpx.AsyncClient(transport=transport, base_url="http://decode") as decode,
            httpx.AsyncClient(transport=httpx.ASGITransport(app=proxy.app), base_url="http://proxy") as client,
        ):
            clients = {proxy.ServerRole.PREFILL: prefill, proxy.ServerRole.DECODE: decode}
            get_client = AsyncMock(side_effect=lambda role, _: clients[role])
            runtime = SimpleNamespace(schedule=schedule, get_client=get_client)
            monkeypatch.setattr(proxy, "get_runtime", lambda: runtime)
            return await client.post("/v1/completions", json={"prompt": "test", "max_tokens": 4})

    response = asyncio.run(run())
    assert received[0][0] == "prefill"
    assert received[0][1]["kv_transfer_params"]["cache_only"] is True
    assert received[0][1]["max_tokens"] == 1
    if valid_handoff:
        assert response.status_code == 200
        assert response.json()["choices"][0]["text"] == "x"
        assert received[1] == ("decode", {"prompt": "test", "max_tokens": 4, "kv_transfer_params": handoff})
    else:
        assert response.status_code == 502
        assert len(received) == 1
        assert schedule.await_args.args[0] == "finish_request"


def test_replayed_first_chunk_closes_preopened_decoder_on_retry():
    async def run():
        closed = False

        async def source():
            nonlocal closed
            try:
                yield b"first"
                yield b"unused"
            finally:
                closed = True

        decoder = source()
        first = await anext(decoder)
        async with aclosing(proxy._replay_first_chunk(first, decoder)) as replay:
            assert await anext(replay) == first
        assert closed

    asyncio.run(run())


@pytest.mark.parametrize(
    "failure",
    [RuntimeError("retry prefill failed"), asyncio.CancelledError()],
    ids=["prefill-error", "request-cancelled"],
)
def test_failed_reassignment_releases_previous_decoder_once(monkeypatch, failure):
    scheduler = proxy.SharedProxyScheduler(
        prefiller_instances=[("127.0.0.1", 19001)],
        decoder_instances=[("127.0.0.1", 19002)],
    )
    runtime = proxy.WorkerRuntime(scheduler)
    monkeypatch.setattr(proxy, "runtime", runtime)

    prefiller_score = 100.0
    decoder_score = 1000.0
    prefiller = scheduler.begin_request(prefiller_score)
    decoder = scheduler.pick_decoder(decoder_score)
    previous_instance = proxy.InstanceInfo(
        request_id="request-0",
        prefiller_key=prefiller["key"],
        prefiller_score=prefiller_score,
        decoder_key=decoder["key"],
        decoder_score=decoder_score,
        decoder_host=decoder["host"],
        decoder_port=decoder["port"],
    )

    async def fail_assignment(*args, **kwargs):
        raise failure

    monkeypatch.setattr(proxy, "assign_instances", fail_assignment)

    async def run_reassignment_and_cleanup():
        with pytest.raises(type(failure)):
            await proxy.reassign_instances(
                "/v1/chat/completions",
                {},
                128,
                previous_instance,
                previous_prefiller_kv_released=True,
            )
        await proxy._finish_instance(runtime, previous_instance, release_prefill_kv=False)

    asyncio.run(run_reassignment_and_cleanup())

    decoder_state = scheduler.decoders[decoder["key"]]
    assert decoder_state.active_tokens == 0.0
    assert scheduler.request_num == 0
