# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import ctypes
import json
import runpy
from concurrent.futures import Future
from contextlib import nullcontext
from pathlib import Path
from queue import Queue
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import httpx
import pytest
import torch

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import dsv41_encoder_only as mc
from vllm_ascend.models.deepseek_v41 import encoder_handoff
from vllm_ascend.models.deepseek_v41.encoder_handoff import EncoderPool, Ticket


def scheduler():
    obj = object.__new__(mc.DeepseekV41EncoderOnlyPrefillScheduler)
    obj._handoff_block_size = 64
    obj._accept_handoff = True
    obj.engine_id = "P"
    obj._waiting_lengths = {}
    obj._reqs_need_recv = {}
    obj._reqs_recv_info = {}
    obj._reqs_need_send = {}
    obj._reqs_in_batch = set()
    return obj


def test_short_hit_pressure_and_preemption_reuse():
    producer = scheduler()
    producer._exports = {}
    producer._available = [0]
    requests = [
        NS(req_id=key, prompt_token_ids=[1] * length, num_computed_tokens=computed)
        for key, length, computed in (
            ("short", 256, 0),
            ("partial", 440, 257),
            ("first", 384, 256),
            ("other", 384, 256),
        )
    ]
    output = NS(
        scheduled_new_reqs=requests,
        scheduled_cached_reqs=NS(req_ids=[], num_computed_tokens=[]),
        num_scheduled_tokens={req.req_id: 128 for req in requests},
        finished_req_ids=set(),
        preempted_req_ids=None,
    )
    first = producer.build_connector_meta(output).encoder_exports
    assert set(first) == {"first"}
    output.preempted_req_ids = {"first"}
    output.scheduled_new_reqs = [requests[-1]]
    second = producer.build_connector_meta(output).encoder_exports
    assert set(second) == {"other"}
    assert first["first"][0] == second["other"][0] and first["first"][1] != second["other"][1]


@pytest.mark.parametrize("first_start", [0, 385])
def test_reserve_before_first_chunk_and_release_unused_slot(first_start):
    p = scheduler()
    p._logged_mamba_allocation = True
    p._exports, p._available, p._reserved, p._wait_since, p._wait_ms = {}, [0], {}, {}, 50
    req = NS(request_id="x", kv_transfer_params={"do_remote_decode": True}, num_prompt_tokens=513)
    for _ in range(2):
        assert p.get_num_new_matched_tokens(req, 0) == (0, False)
        assert p._available == [0]
    p.update_state_after_alloc(req, None, 0)
    assert p._reserved == {"x": 0} and not p._available
    new = NS(req_id="x", prompt_token_ids=[1] * 513, num_computed_tokens=first_start)
    step = NS(
        scheduled_new_reqs=[new],
        scheduled_cached_reqs=NS(req_ids=[], num_computed_tokens=[]),
        num_scheduled_tokens={"x": 128},
        finished_req_ids=set(),
        preempted_req_ids=None,
    )
    assert not p.build_connector_meta(step).encoder_exports
    if first_start == 0:
        assert p._reserved == {"x": 0}
        step.scheduled_new_reqs = []
        step.preempted_req_ids = {"x"}
        step.num_scheduled_tokens.clear()
        p.build_connector_meta(step)
    assert p._available == [0] and not p._reserved and not p._exports


def test_timeout_allows_bounded_replay_without_stealing_slot(monkeypatch):
    p = scheduler()
    p._logged_mamba_allocation = True
    p._exports, p._available, p._reserved, p._wait_since, p._wait_ms = {}, [], {"first": 0}, {}, 50
    req = NS(request_id="slow", kv_transfer_params={"do_remote_decode": True}, num_prompt_tokens=513)
    now = 0.0
    monkeypatch.setattr(mc, "monotonic", lambda: now)
    assert p.get_num_new_matched_tokens(req, 0) == (None, False)
    now = 0.04
    assert p.get_num_new_matched_tokens(req, 0) == (None, False)
    now = 0.051
    assert p.get_num_new_matched_tokens(req, 0) == (0, False)
    p.update_state_after_alloc(req, None, 0)
    assert not p._wait_since and p._reserved == {"first": 0}
    p._waiting_lengths["slow"] = 513
    p._try_export("slow", 384, {"slow": 129})
    assert not p._exports and not p._waiting_lengths and not p._available
    # A reserved slot remains private through earlier chunks.
    p._waiting_lengths["first"] = 513
    p._try_export("first", 384, {"first": 129})
    assert p._exports["first"].slot == 0 and not p._reserved
    assert p.get_num_new_matched_tokens(req, 0) == (None, False)
    with patch.object(mc.MooncakePullConnectorScheduler, "request_finished", return_value=(False, None)):
        req.prompt_token_ids = [1] * 513
        p.request_finished(req, ())
    assert not p._wait_since and not p._available


@pytest.mark.parametrize(
    "overrides",
    [
        {"num_prompt_tokens": 256},
        {"skip_reading_external_kv": True},
        {"kv_transfer_params": None},
        {"kv_transfer_params": {"do_virtual": True, "do_remote_decode": True}},
    ],
)
def test_admission_bypasses_ineligible_requests(overrides):
    p = scheduler()
    p._exports, p._available, p._reserved, p._wait_since, p._wait_ms = {}, [], {}, {}, 50
    req = NS(request_id="x", kv_transfer_params={"do_remote_decode": True}, num_prompt_tokens=513)
    vars(req).update(overrides)
    assert p.get_num_new_matched_tokens(req, 0) == (0, False)
    assert not p._wait_since


@pytest.mark.parametrize("ticket", [False, True])
def test_no_external_read_ack_and_trace_once(ticket, monkeypatch):
    d = scheduler()
    d._logged_mamba_allocation = True
    d._recving_thread, d._heartbeat_thread = Mock(), None
    trace = Mock()
    monkeypatch.setattr(mc, "trace_handoff", trace)
    params = dict(handoff(), do_remote_prefill=True)
    if ticket:
        params["encoder_ticket"] = [1]
    req = NS(request_id="local", kv_transfer_params=params)
    assert d.get_num_new_matched_tokens(req, 384) == (0, False)
    for _ in range(2):
        d.update_state_after_alloc(req, None, 0)
    d._recving_thread.add_request.assert_called_once_with("producer", 15, "abc")
    assert not d._reqs_need_recv
    trace.assert_called_once_with(
        "D.no_read", "abc", dp=0, received=ticket, external=0, lookup_local=384, remote_cached=384
    )


def test_slot_lease_follows_delayed_ack():
    p = scheduler()
    p._exports = {}
    p._available = [0]
    new = NS(req_id="abc", prompt_token_ids=[1] * 384, num_computed_tokens=0)
    output = NS(
        scheduled_new_reqs=[new], num_scheduled_tokens={"abc": 300}, finished_req_ids=set(), preempted_req_ids=None
    )
    first = p.build_connector_meta(output).encoder_exports["abc"]
    output.scheduled_new_reqs = []
    output.num_scheduled_tokens["abc"] = 84
    assert p.build_connector_meta(output).encoder_exports["abc"] == first
    p._reqs_need_send["abc"] = 1
    with patch.object(mc.MooncakePullConnectorScheduler, "request_finished", return_value=(True, handoff())):
        delayed, params = p.request_finished(NS(request_id="abc", prompt_token_ids=new.prompt_token_ids), ())
    ticket = Ticket.parse(params, new.prompt_token_ids)
    assert delayed and ticket is not None and ticket.for_request("P", "abc") == Ticket(*first)
    output.finished_req_ids.add("abc")
    output.num_scheduled_tokens.clear()
    p.build_connector_meta(output)
    assert not p._available
    p._sending_thread = Mock()
    p._sending_thread.get_and_clear_finished_requests.return_value = {"abc"}
    p.update_connector_output(NS(finished_recving=set(), finished_sending=None))
    assert p._available == [0] and not p._exports


@pytest.mark.parametrize(
    "invalid",
    [
        None,
        [],
        [1, 0, "ab", 384],
        [2, 0, "ab" * 16, 384],
        [1, 0, "ab" * 16, 384, "old-version"],
        [2, -1, "ab" * 16, 384, "bad"],
        [2, True, "ab" * 16, 384, "bad"],
        [2, 0, "zz" * 16, 384, "bad"],
        [2, 0, "ab" * 16, 385, "bad"],
        [2, 0, "00" * 16, 384, "bad"],
        [2, 0, "ab" * 16, 384, None],
    ],
)
def test_invalid_ticket_never_changes_existing_kv(invalid):
    assert Ticket.parse({"encoder_ticket": invalid}, [1] * 384) is None


def handoff():
    return dict(
        remote_num_cached_tokens=384,
        remote_block_ids=([23],),
        remote_host="producer",
        remote_port=15,
        remote_engine_id="P",
        remote_request_id="abc",
        remote_num_prompt_tokens=384,
    )


def incoming(ticket, external=384, *, enabled=True, sampling=None, **overrides):
    d = scheduler()
    d._accept_handoff = enabled
    params = handoff()
    tokens = [1] * 384
    params["encoder_ticket"] = ticket.encode(params, tokens)
    params.update(overrides)
    d._reqs_need_recv["req"] = (
        NS(kv_transfer_params=params, prompt_token_ids=tokens, num_prompt_tokens=384, sampling_params=sampling),
        ([3],),
        ([3],),
        external,
    )
    return d.build_connector_meta(None).requests["req"]


@pytest.mark.parametrize(
    "result",
    ["ok", "misrouted", "stale", "error", "raise", "invalid_slot", "mismatch", "no_region", "kv_failure", "abort"],
)
def test_pull_joins_optional_read_and_keeps_kv_status(result):
    p = EncoderPool(1, 64, torch.device("cpu"))
    d = EncoderPool(1, 64, torch.device("cpu"))
    ticket = Ticket(0, "09" * 16, 384)
    p.capture(
        ticket.for_request("P", "abc"),
        256,
        torch.ones_like(p.views["states"][0, :128]),
        torch.ones_like(p.views["mix"][0, :128]),
        (),
        0,
    )
    if result == "stale":
        ticket = Ticket(0, "08" * 16, 384)
    if result == "invalid_slot":
        ticket = Ticket(2, ticket.generation, 384)
    req = incoming(ticket)
    assert req.encoder_ticket == (ticket.slot, ticket.generation)
    assert incoming(ticket, 0).encoder_ticket is None
    if result == "misrouted":
        req.remote_request_id = "another-request"
    d.reserve("req", req)
    assert not d.available
    thread = object.__new__(mc.DeepseekV41EncoderOnlyPullRecvingThread)
    thread.encoder_pool = d
    thread.can_report_invalid_block_ids = False
    thread.finished_requests = Queue()
    thread.executor = Mock()
    kv = Future()
    extra = Future()
    thread.executor.submit.return_value = extra
    peer = NS(local_ip="producer", te_rpc_port=42, encoder_region=None if result == "no_region" else p.region)
    pp = NS(block_size=128 if result == "mismatch" else 64, metadata_by_pcp_rank={0: NS(metadata_by_tp_rank={0: peer})})
    metadata = NS(pp_size=1, tp_size=1, pcp_size=1, dcp_size=1, metadata_by_pp_rank={0: pp})

    def read(session, local, remote, length):
        assert session == "producer:42"
        assert local == [d.storage.data_ptr()] and remote == [p.storage.data_ptr()]
        assert length == [p.wire_bytes(384)]
        assert length[0] < p.stride
        if result == "raise":
            raise RuntimeError("read failure")
        ctypes.memmove(local[0], remote[0], length[0])
        return -1 if result == "error" else 0

    thread.engine = NS(batch_transfer_sync_read=read)
    with patch.object(
        mc.MooncakePullRecvingThread, "_submit_transfer_group", return_value=({kv: (0, 0, 0, {"req"})}, None)
    ):
        tasks, error = thread._submit_transfer_group("P", metadata, {"req": req})
    thread._track_request("req", req, tasks, error)
    if result == "kv_failure":
        kv.set_exception(RuntimeError("KV failed"))
    else:
        kv.set_result(None)
    if result == "abort":
        d.cancel("req")
        assert not d.available
    if result not in ("no_region", "mismatch"):
        assert thread.finished_requests.empty() and not d.ready
        fn, *args = thread.executor.submit.call_args.args
        fn(*args)
        extra.set_result(None)
    key, failed = thread.finished_requests.get_nowait()
    assert failed == (result == "kv_failure")
    d.complete(key, failed)
    if result == "ok":
        assert d.ready == {"req": (0, 384)} and d.views["states"][0, :128].eq(1).all()
        d.cancel("req")
    assert not d.ready and d.available == [0] and not d.pending


def test_receive_completion_publishes_only_after_join_and_clears_on_abort():
    worker = object.__new__(mc.DeepseekV41EncoderOnlyPullWorker)
    pool = worker.encoder_pool = EncoderPool(1, 64, torch.device("cpu"))
    worker.kv_transfer_config = NS(is_kv_consumer=True)
    thread = worker._recving_thread = Mock()
    req = incoming(Ticket(0, "ab" * 16, 384))
    worker.start_load_kv(NS(requests={"ok": req}))
    thread.add_requests.assert_called_once_with("P", {"ok": req})
    assert req.encoder_target == 0 and not pool.ready
    overflow = incoming(Ticket(1, "cd" * 16, 384))
    worker.start_load_kv(NS(requests={"overflow": overflow}))
    assert overflow.encoder_target is None and thread.add_requests.call_count == 2
    req.encoder_received = True
    thread.get_and_clear_finished_requests.return_value = NS(finished_recving={"ok", "overflow"}, failed_recving=set())
    connector = object.__new__(mc.DeepseekV41EncoderOnlyPullConnector)
    connector.connector_worker = worker
    connector.get_transfer_results(set())
    assert pool.ready == {"ok": (0, 384)}
    connector.get_transfer_results({"ok"})
    assert not pool.ready and pool.available == [0]


def test_registration_preserves_original_kv_groups():
    worker = object.__new__(mc.DeepseekV41EncoderOnlyPullWorker)
    worker.encoder_pool = EncoderPool(2, 128, torch.device("cpu"))
    addr, stride, count = worker.encoder_pool.region
    with patch.object(mc.MooncakePullConnectorWorker, "_register_transfer_buffers") as register:
        worker._register_transfer_buffers([45], [10])
        register.assert_called_once_with([45, addr], [10, stride * count])


@pytest.mark.parametrize(
    "key,value",
    [
        ("remote_engine_id", "another-engine"),
        ("remote_request_id", "another-request"),
        ("remote_block_ids", ([24],)),
        ("remote_num_cached_tokens", 320),
    ],
)
def test_same_length_mismatched_ticket_is_not_used(key, value):
    ticket = Ticket(0, "12" * 16, 384)
    req = incoming(ticket, **{key: value})
    assert req.encoder_ticket is None and req.num_external_tokens == 384
    params = handoff()
    params["encoder_ticket"] = ticket.encode(params, [1] * 384)
    assert Ticket.parse(params, [1] * 383 + [2]) is None


def test_registration_counts_extra_region():
    from vllm_ascend.distributed.kv_transfer.utils.utils import MAX_HCCL_REGISTER_REGIONS

    worker = object.__new__(mc.DeepseekV41EncoderOnlyPullWorker)
    worker.encoder_pool = EncoderPool(1, 64, torch.device("cpu"))
    with pytest.raises(RuntimeError, match="exceeds HCCL"):
        worker._register_transfer_buffers([100] * MAX_HCCL_REGISTER_REGIONS, [1024] * MAX_HCCL_REGISTER_REGIONS)


@pytest.mark.parametrize("block,rows", [(64, 184), (128, 248)])
@pytest.mark.parametrize("joint", [False, True])
def test_non_aligned_prompt_from_producer_to_mixed_l20_batch(block, rows, joint, monkeypatch, tmp_path):
    from tests.ut.models.test_deepseek_v41_encoder_handoff import batch_for, make_stage
    from vllm_ascend.models.deepseek_v41.encoder_stage import make_step, select_slots

    events = []
    monkeypatch.setenv("VLLM_ASCEND_HANDOFF_TRACE", "1")
    monkeypatch.setattr(encoder_handoff, "logger", NS(info=lambda fmt, data: events.append(fmt % data)))
    length = 43000
    tokens = [1] * length
    start = length - rows
    p, d = scheduler(), scheduler()
    p._handoff_block_size = d._handoff_block_size = block
    p._available, p._exports = [0], {}
    p._transfer_group_ids = {0}
    p.group_unique_specs = [[NS(dcp_sharded=False)], [NS(dcp_sharded=False)]]
    p.group_block_size = [block, block]
    p._sending_thread, p._heartbeat_thread = Mock(), None
    p.side_channel_host, p.side_channel_port, p._kv_lease_duration = "p", 42, 30
    producer = EncoderPool(1, block, torch.device("cpu"))
    consumer = EncoderPool(1, block, torch.device("cpu"))
    if joint:
        proxy = proxy_module()
        monkeypatch.setattr(
            proxy.logger, "info", lambda fmt, *args: events.append(fmt % args) if "P8TRACE" in fmt else None
        )
        gate = proxy.Gate(dict(P=1, D=1), dict(P=1, D=1))
        for role in ("P", "D"):
            gate.feedback(feedback(proxy, gate, role))
        lease = asyncio.run(gate.acquire())
        lease.sent.update(("P", "D"))
        p._feedback, d._feedback = Mock(), Mock()
        p._reserved, p._wait_since, p._logged_mamba_allocation = {}, {}, True
        p.update_state_after_alloc(
            NS(request_id="abc", num_prompt_tokens=length, kv_transfer_params={"do_remote_decode": True}), None, 0
        )
    output = NS(
        scheduled_new_reqs=[NS(req_id="abc", prompt_token_ids=tokens, num_computed_tokens=start)],
        num_scheduled_tokens={"abc": rows},
        finished_req_ids=set(),
        preempted_req_ids=None,
    )
    exports = p.build_connector_meta(output).encoder_exports
    hidden = torch.arange(rows, dtype=torch.bfloat16)[:, None, None].expand(rows, 4, 5120)
    mix = torch.ones_like(producer.views["mix"][0, :rows])
    producer.capture_batch(
        exports,
        NS(req_ids=["abc"], num_reqs=1, num_computed_prefill_tokens_np=[start], query_start_loc_np=[0, rows]),
        (),
        hidden,
        mix,
    )
    prompt = NS(
        request_id="abc",
        kv_transfer_params={"do_remote_decode": True},
        status=mc.RequestStatus.FINISHED_STOPPED,
        num_computed_tokens=length,
        num_prompt_tokens=length,
        prompt_token_ids=tokens,
        output_token_ids=[],
    )
    blocks = list(range(1, length // block + 2))
    delayed, payload = p.request_finished(prompt, (blocks, [33, 34]))
    assert delayed and not p._available
    params = json.loads(json.dumps(payload))
    if joint:
        params = proxy.handoff(dict(kv_transfer_params=params, usage=dict(completion_tokens=0)), lease)
        p._feedback.release.assert_not_called()
    assert params["remote_block_ids"] == [blocks[:-1], []]
    new = NS(kv_transfer_params=params, prompt_token_ids=tokens, num_prompt_tokens=length)
    external, async_load = d.get_num_new_matched_tokens(new, 0)
    assert async_load and external == start + 128
    d._reqs_need_recv["new"] = (new, ([3], []), ([3], []), external)
    req = d.build_connector_meta(None).requests["new"]
    worker = object.__new__(mc.DeepseekV41EncoderOnlyPullWorker)
    worker.encoder_pool = consumer
    worker.kv_transfer_config = NS(is_kv_consumer=True)
    worker._recving_thread = Mock()
    worker.start_load_kv(NS(requests={"new": req}))

    def read(session, local, remote, sizes):
        assert sizes == [producer.wire_bytes(length)]
        ctypes.memmove(local[0], remote[0], sizes[0])
        return 0

    thread = object.__new__(mc.DeepseekV41EncoderOnlyPullRecvingThread)
    thread.encoder_pool = consumer
    thread.engine = NS(batch_transfer_sync_read=read)
    thread._read_encoder(NS(encoder_region=producer.region, local_ip="p", te_rpc_port=42), req)
    consumer.complete("new", False)
    batch, replay = batch_for(length, block)
    selected = select_slots(batch, consumer, replay, [False] * 4)
    assert selected == {1: 0}
    step = make_step(batch, selected, consumer, None, 1)
    out = hidden.new_empty(batch.num_tokens_after_padding, *hidden.shape[1:])
    mix_out = mix.new_empty(batch.num_tokens_after_padding, *mix.shape[1:])
    adapter, _ = make_stage(monkeypatch, block=block)
    if joint:
        adapter.admitted_blocks["new"] = ()
        adapter.keeps_rows = [False] * 4
        assert adapter._plan(batch, consumer, replay) == ({1: 0}, [])
    adapter.step = step
    monkeypatch.setattr(adapter, "early_context", lambda *args: nullcontext())
    monkeypatch.setattr(
        "vllm_ascend.models.deepseek_v41.model.run_backbone_layers", lambda model, h, m, *args, **kwargs: (h, m, None)
    )
    adapter.run(
        torch.full_like(out, -1),
        torch.zeros_like(mix_out),
        batch.positions,
        batch.positions,
        [],
        torch.empty(0),
        out,
        mix_out,
    )
    assert torch.equal(out[1 : 1 + rows], hidden) and torch.equal(mix_out[1 : 1 + rows], mix)
    assert out[step.early].eq(-1).all() and out[batch.num_tokens :].eq(0).all()

    check = runpy.run_path(str(Path(__file__).resolve().parents[6] / "tools/check_encoder_handoff.py"))["check"]
    log = tmp_path / "worker.log"
    log.write_text("\n".join(reversed(events)))
    assert check([log], 1)
    assert not check([log], 2)
    if joint:
        adapter.finish()
        p._sending_thread.get_and_clear_finished_requests.return_value = {"abc"}
        p.update_connector_output(NS(finished_recving=set(), finished_sending=None))
        p._feedback.release.assert_called_once_with("abc", "finished_sending")
        d._heartbeat_thread = None
        params["do_remote_prefill"] = False
        new.status, new.request_id = mc.RequestStatus.FINISHED_LENGTH_CAPPED, "new"
        d.request_finished(new, ())
        d._feedback.release.assert_called_once_with("new", "finished")
        gate.end(lease)
        for role, reason in (("P", "finished_sending"), ("D", "finished")):
            gate.feedback(feedback(proxy, gate, role, done={lease.token: reason}))
        audit = runpy.run_path(str(Path(__file__).resolve().parents[6] / "tools/check_encoder_handoff.py"))[
            "check_round"
        ]
        log.write_text("\n".join(events))
        assert audit([log], 1, 1, external, 0, joint=True)
        for bad in ("FINISHED_ERROR", "FINISHED_ABORTED", "FINISHED_IGNORED", "UNKNOWN"):
            log.write_text("\n".join(events).replace("FINISHED_LENGTH_CAPPED", bad))
            assert not audit([log], 1, 1, external, 0, joint=True)
            assert not check([log], 1)
        log.write_text("\n".join(events).replace('"error":null', '"error":"incomplete_stream"'))
        assert not audit([log], 1, 1, external, 0, joint=True)
        for missing in ("P.admit", "P.release", "Proxy.admit", "Proxy.return", "D.restore", "D.finish", "D.retire"):
            log.write_text("\n".join(line for line in events if missing not in line))
            assert not audit([log], 1, 1, external, 0, joint=True)
        return
    # Dropped ticket, a failed READ, and READ-only cannot prove a resume.
    for name, field in [("D.ticket", "received"), ("D.read", "valid"), ("D.ready", "published")]:
        log.write_text(
            "\n".join(line.replace(f'"{field}":true', f'"{field}":false') if name in line else line for line in events)
        )
        assert not check([log], 1)
    log.write_text("\n".join(events[:-1]))
    assert not check([log], 1)
    log.write_text("")
    assert not check([log], 1)


def test_trace_reopens_without_restarting_or_resetting_the_pool(monkeypatch, tmp_path):
    lines = []
    monkeypatch.setattr(encoder_handoff, "logger", NS(info=lambda fmt, data: lines.append(json.loads(data))))
    marker = tmp_path / "trace"
    ticket = Ticket(0, "12" * 16, 384)
    monkeypatch.delenv("VLLM_ASCEND_HANDOFF_TRACE", raising=False)
    assert incoming(ticket).encoder_ticket and not lines
    monkeypatch.setenv("VLLM_ASCEND_HANDOFF_TRACE", str(marker))
    for enabled in (False, True, False, True):
        if enabled:
            marker.touch()
        else:
            marker.unlink(missing_ok=True)
        lines.clear()
        assert incoming(ticket, encoder_ticket=None).encoder_ticket is None
        if enabled:
            assert [event["stage"] for event in lines] == ["D.ticket", "D.dispatch"]
            assert not lines[0]["received"] and not lines[1]["attached"]
        else:
            assert not lines


def proxy_module():
    path = Path(__file__).resolve().parents[6] / "examples/disaggregated_prefill_v1/p8_v3_proxy.py"
    return NS(**runpy.run_path(str(path)))


def feedback(module, gate, role, rank=0, done=None, **kwargs):
    return module.Feedback(
        role=role,
        rank=rank,
        dp=gate.sizes[role],
        slots=16,
        seqs=16,
        block=64,
        mbt=512,
        async_scheduling=True,
        speculative_tokens=0,
        done=done or {},
        active=[],
        boot="b" * 32,
        **kwargs,
    )


@pytest.mark.parametrize("failed", [False, True])
def test_joint_cancel_defers_d_credit_until_worker_read_drains(failed):
    proxy = proxy_module()

    async def scenario():
        gate = proxy.Gate(dict(P=1, D=1), dict(P=2, D=1))
        for role in ("P", "D"):
            gate.feedback(feedback(proxy, gate, role))
        lease = await gate.acquire()
        lease.sent.update(("P", "D"))
        gate.end(lease)
        d = scheduler()
        d._feedback, d._heartbeat_thread, d._recving_thread, d._sending_thread = Mock(), Mock(), Mock(), None
        d.kv_transfer_config = NS(kv_load_failure_policy="fail")
        d._reqs_recv_info["x"] = ("p", 42, "remote")
        pool = EncoderPool(1, 64, torch.device("cpu"))
        pool.reserve("x", NS(remote_request_id="remote"))
        pool.cancel("x")
        req = NS(
            request_id="x", kv_transfer_params={"remote_request_id": "remote"}, status=mc.RequestStatus.FINISHED_ABORTED
        )
        d.request_finished(req, ())
        d._feedback.release.assert_not_called()
        d._heartbeat_thread.remove_request.assert_not_called()
        waiting = asyncio.create_task(gate.acquire())
        await asyncio.sleep(0)
        assert not waiting.done() and not pool.available

        pool.complete("x", failed)
        result = NS(finished_recving={"x"}, failed_recving={"x"} if failed else set(), finished_sending=None)
        d.update_connector_output(result)
        d._heartbeat_thread.remove_request.assert_called_once_with("x")
        d.update_connector_output(result)
        d._recving_thread.add_request.assert_called_once_with("p", 42, "remote")
        reason = "read_failed" if failed else "finished_aborted"
        d._feedback.release.assert_called_once_with("x", reason)
        gate.feedback(feedback(proxy, gate, "D", done={lease.token: reason}))
        next_lease = await asyncio.wait_for(waiting, timeout=1)
        target = NS(encoder_target=None)
        pool.reserve("next", target)
        assert target.encoder_target == 0 and not pool.stats["capacity"]
        gate.feedback(feedback(proxy, gate, "P", done={lease.token: "finished_sending"}))
        assert not d._finish_after_read and gate.counts["errors"] == 1
        gate.end(next_lease)
        assert not gate.leases

    asyncio.run(scenario())


def test_joint_abort_before_read_returns_d_credit_immediately():
    d = scheduler()
    d._feedback, d._heartbeat_thread = Mock(), None
    req = NS(request_id="x", kv_transfer_params={"do_remote_prefill": True}, status=mc.RequestStatus.FINISHED_ABORTED)
    d.request_finished(req, ())
    d._feedback.release.assert_called_once_with("x", "finished_aborted")
    assert not d._finish_after_read


@pytest.mark.parametrize("survivor", ["incumbent", "replacement"])
def test_joint_proxy_duplicate_rank_blocks_queued_and_new_requests(monkeypatch, survivor):
    proxy = proxy_module()
    now = [0]
    monkeypatch.setitem(proxy.Gate.ready.__globals__, "monotonic", lambda: now[0])

    async def scenario():
        gate = proxy.Gate(dict(P=1, D=1), dict(P=1, D=1))
        primary, other = feedback(proxy, gate, "D"), feedback(proxy, gate, "D")
        other.boot = "c" * 32
        gate.feedback(feedback(proxy, gate, "P"))
        gate.feedback(primary)
        first = await gate.acquire()
        first.sent.update(("P", "D"))
        waiting = asyncio.create_task(gate.acquire())
        await asyncio.sleep(0)
        for _ in range(2):
            with pytest.raises(proxy.HTTPException) as err:
                gate.feedback(other)
            assert err.value.status_code == 409
            gate.feedback(primary)
            assert not gate.ready() and gate.snapshot()["conflicting_ranks"] == ["D0"]
        with pytest.raises(proxy.HTTPException) as err:
            await gate.acquire()
        assert err.value.status_code == 503 and gate.counts["rank_conflicts"] == 1
        gate.end(first)
        gate.feedback(feedback(proxy, gate, "P", done={first.token: "finished_sending"}))
        gate.feedback(feedback(proxy, gate, "D", done={first.token: "finished"}))
        assert not gate.leases and not waiting.done()
        now[0] += proxy.HEARTBEAT_TTL
        gate.feedback(feedback(proxy, gate, "P"))
        gate.feedback(primary if survivor == "incumbent" else other)
        assert gate.ready() and not gate.conflicts
        gate.end(await asyncio.wait_for(waiting, timeout=1))
        assert not gate.leases

    asyncio.run(scenario())


def test_joint_proxy_backpressure_and_independent_returns():
    proxy = proxy_module()

    async def scenario():
        gate = proxy.Gate(dict(P=4, D=8), dict(P=16, D=16))
        with pytest.raises(proxy.HTTPException):
            await gate.acquire()
        for role, size in gate.sizes.items():
            for rank in range(size):
                gate.feedback(feedback(proxy, gate, role, rank))
        first = [await gate.acquire() for _ in range(64)]
        assert gate.in_use == dict(P=[16] * 4, D=[8] * 8)
        waiting = [asyncio.create_task(gate.acquire()) for _ in range(192)]
        await asyncio.sleep(0)
        assert len(gate.waiters) == 192
        waiting[-1].cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting.pop()

        def finish(one, role):
            one.sent.add(role)
            msg = feedback(proxy, gate, role, one.rank(role), {one.token: "finished"})
            gate.feedback(msg)
            gate.feedback(msg)  # response lost, same release replayed

        for one in first:
            finish(one, "P")
        second = await asyncio.gather(*waiting[:64])
        assert gate.in_use == dict(P=[16] * 4, D=[16] * 8)
        for one in second:
            finish(one, "P")
        assert gate.in_use == dict(P=[0] * 4, D=[16] * 8) and len(gate.waiters) == 127
        for one in first + second:
            finish(one, "D")
            gate.end(one)
        third = await asyncio.gather(*waiting[64:128])
        for one in third:
            gate.end(one)
        for one in await asyncio.gather(*waiting[128:]):
            gate.end(one)
        assert gate.peak == dict(P=[16] * 4, D=[16] * 8)
        assert not gate.leases and not gate.waiters and gate.in_use == dict(P=[0] * 4, D=[0] * 8)
        assert gate.counts["P_returned"] == gate.counts["D_returned"] == 255

    asyncio.run(scenario())


def test_joint_proxy_disconnect_and_reconcile():
    proxy = proxy_module()

    async def scenario():
        gate = proxy.Gate(dict(P=1, D=1), dict(P=1, D=1))
        for role in ("P", "D"):
            gate.feedback(feedback(proxy, gate, role))
        lease = await gate.acquire()
        lease.sent.add("P")
        gate.end(lease)
        assert gate.in_use == dict(P=[1], D=[0])
        lease.ended -= 62
        msg = feedback(proxy, gate, "P")
        msg.active = [lease.token]
        gate.feedback(msg)
        assert gate.in_use["P"] == [1]
        msg.active = []
        gate.feedback(msg)
        assert not gate.leases and gate.counts["orphans"] == 1
        msg.dp = 2
        with pytest.raises(proxy.HTTPException):
            gate.feedback(msg)

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "case",
    ["ok", "sse", "timed", "truncated", "partial_done", "malformed", "empty", "late_abort", "json_error", "bad_p"],
)
def test_joint_proxy_terminal_errors(case):
    proxy = proxy_module()
    gate = proxy.Gate(dict(P=1, D=1), dict(P=1, D=1))
    for role in ("P", "D"):
        gate.feedback(feedback(proxy, gate, role))

    def backend(request):
        key = json.loads(request.content)["kv_transfer_params"]["handoff_credit"]
        if request.url.host == "p":
            gate.feedback(feedback(proxy, gate, "P", done={key: "finished_sending"}))
            if case == "bad_p":
                return httpx.Response(200, json={"error": "no kv"})
            kv = dict(
                do_remote_prefill=True,
                cache_only=True,
                remote_engine_id="p",
                remote_host="p",
                remote_block_ids=[[1]],
                remote_request_id=key,
                remote_port=1,
                remote_num_cached_tokens=512,
                remote_num_prompt_tokens=513,
                handoff_producer_dp=0,
                encoder_ticket=[1],
            )
            return httpx.Response(200, json=dict(usage=dict(completion_tokens=0), kv_transfer_params=kv))
        if case != "late_abort":
            gate.feedback(feedback(proxy, gate, "D", done={key: "finished_error" if case == "timed" else "finished"}))
        if case == "json_error":
            return httpx.Response(200, json={"error": {"message": "failed"}})
        raw = b'data: {"choices":[{"token_ids":[1]}]}\n\n' if case != "empty" else b""
        if case in ("sse", "timed"):
            raw += b'data: {"error":{"message":"forced error"}}\n\n'
        if case == "malformed":
            raw += b"data: broken\n\n"
        if case == "partial_done":
            raw += b"data: [DONE]\n"
        elif case != "truncated":
            raw += b"data: [DONE]\n\n"
        return httpx.Response(200, content=raw)

    async def scenario():
        app = proxy.make_app(gate, dict(P="http://p", D="http://d"), set(), transport=httpx.MockTransport(backend))
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy") as client,
        ):
            response = await client.post(
                "/v1/completions",
                headers={"X-P8-Timing": "1" if case == "timed" else "0"},
                json={"prompt": [1] * 513, "max_tokens": 10, "stream": case != "json_error", "return_token_ids": True},
            )
            assert response.status_code == (502 if case in ("json_error", "bad_p") else 200)
            if case in ("sse", "timed"):
                assert "forced error" in response.text and "p8_timing" not in response.text
            if case == "late_abort":
                assert not gate.counts["normal_handoff"]
                gate.feedback(feedback(proxy, gate, "D", done={next(iter(gate.leases)): "finished_aborted"}))
            assert not gate.leases and gate.counts["ticket_forwarded"] == int(case != "bad_p")
            assert gate.counts["normal_handoff"] == int(case == "ok")
            assert gate.counts["errors"] == int(case != "ok")

    asyncio.run(scenario())


def test_joint_proxy_http(monkeypatch, tmp_path):
    proxy = proxy_module()
    gate = proxy.Gate(dict(P=1, D=1), dict(P=1, D=1))
    marker = tmp_path / "trace"
    monkeypatch.setenv("VLLM_ASCEND_HANDOFF_TRACE", str(marker))
    events = []
    monkeypatch.setattr(
        proxy.logger, "info", lambda fmt, *args: events.append(json.loads(args[0])) if "P8TRACE" in fmt else None
    )
    seen = {}

    def backend(request):
        data = json.loads(request.content)
        params = data["kv_transfer_params"]
        assert request.headers["X-data-parallel-rank"] == "0"
        if request.url.host == "p":
            assert not data["stream"] and params["cache_only"] and data["max_tokens"] == 1
            seen["credit"] = params["handoff_credit"]
            kv = dict(
                do_remote_prefill=True,
                cache_only=True,
                remote_engine_id="p",
                remote_host="p",
                remote_block_ids=[[1]],
                remote_request_id=seen["credit"],
                remote_port=1,
                remote_num_cached_tokens=64,
                remote_num_prompt_tokens=65,
                handoff_producer_dp=0,
            )
            return httpx.Response(200, json=dict(usage=dict(completion_tokens=0), kv_transfer_params=kv))
        assert params["handoff_credit"] == seen["credit"] and data["max_tokens"] == 10
        assert params["do_remote_prefill"]
        if not data["stream"]:
            return httpx.Response(200, json={"token_ids": [1]})
        return httpx.Response(200, content=b'data: {"choices":[{"token_ids":[1,2]}]}\n\ndata: [DONE]\n\n')

    async def scenario():
        app = proxy.make_app(
            gate, dict(P="http://p", D="http://d"), {"127.0.0.1"}, transport=httpx.MockTransport(backend)
        )
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy") as client,
        ):

            async def report(role, done):
                msg = feedback(proxy, gate, role, done=done)
                response = await client.post("/internal/handoff", json=msg.model_dump())
                assert response.status_code == 200

            for role in ("P", "D"):
                await report(role, {})
            for i in range(3):
                if i == 1:
                    marker.unlink()
                else:
                    marker.touch()
                response = await client.post(
                    "/v1/completions",
                    headers={"X-P8-Timing": "1", "X-Request-Id": "foo"},
                    json={"prompt": [1] * 65, "max_tokens": 10, "stream": bool(i), "return_token_ids": True},
                )
                assert response.status_code == 200
                if i:
                    assert '"p8_timing"' in response.text and response.text.endswith("[DONE]\n\n")
                assert gate.in_use == dict(P=[1], D=[1])
                await report("P", {seen["credit"]: "no_ticket"})
                await report("D", {seen["credit"]: "finished"})
            assert not gate.leases and gate.counts["no_ticket"] == 3
            assert [e["stage"] for e in events] == ["Proxy.admit", "Proxy.return"] * 2

    asyncio.run(scenario())


def test_feedback_retry_idempotent():
    with patch("threading.Thread.start"):
        sender = mc.HandoffFeedback("http://proxy:18700", "P", 0, 1, 1, 1, {})
    params = {"handoff_credit": "b" * 32}
    sender.register("key", params)
    assert not params
    sender.release("key", "finished_sending")
    sender.release("key", "duplicate")
    client = Mock()
    ack = Mock()
    ack.json.return_value = {"ok": True}
    client.post.side_effect = [httpx.ConnectError("offline"), ack, ack]
    with pytest.raises(httpx.ConnectError):
        sender._flush(client)
    sender._flush(client)
    sender._flush(client)
    assert [entry.kwargs["json"]["done"] for entry in client.post.call_args_list] == [
        {"b" * 32: "finished_sending"},
        {"b" * 32: "finished_sending"},
        {},
    ]


def test_joint_swa_restore_merges_only_contiguous_pages():
    pool = EncoderPool(1, 64, torch.device("cpu"))
    cache = torch.zeros(5, 64, 1, 512, dtype=torch.bfloat16)
    pool.planes = [encoder_handoff.Plane(0, cache, "swa", 1)]
    pool.views["swa"][0, 0].fill_(1)
    for pages, count in [([1, 2, 3], 1), ([1, 3, 2], 3)]:
        cache.zero_()
        plan = pool.plan_restore(0, 513, [[0] * 6 + pages])
        assert len(plan) == count
        for dst, src in plan:
            dst.copy_(src)
        assert cache.sum().item() == 128 * 512
        assert not cache[1, 0].any() and not cache[pages[-1], 1:].any()
    assert pool.plan_restore(0, 513, [[0] * 6 + [1, 2, 1]]) is None


def test_round_audit_distinguishes_capacity_from_zero_external(tmp_path):
    report = runpy.run_path(str(Path(__file__).resolve().parents[6] / "tools/check_encoder_handoff.py"))["check_round"]
    events = [
        ("a", "P.admit", dict(reserved=True, waited_ms=0)),
        ("a", "P.capture", dict(length=513)),
        ("a", "P.issue", dict(issued=True, budget_ms=50, length=513, mono_ns=100, rows=129)),
        ("a", "P.release", dict(reason="finished_sending", mono_ns=500)),
        ("a", "D.ticket", dict(received=True)),
        ("a", "D.dispatch", dict(external=512, parsed=True, attached=True)),
        ("a", "D.reserve", dict(accepted=True)),
        ("a", "D.read", dict(valid=True)),
        ("a", "D.ready", dict(published=True, failed=False, cancelled=False)),
        ("a", "D.resumed", dict(rows=129)),
        ("b", "P.wait", dict(budget_ms=50)),
        ("b", "P.admit", dict(reserved=False, waited_ms=51)),
        ("b", "P.skip", dict(reason="capacity")),
        ("b", "P.issue", dict(issued=False, budget_ms=50, length=513)),
        ("b", "D.ticket", dict(received=False)),
        ("b", "D.dispatch", dict(external=512, parsed=False, attached=False)),
        ("c", "P.admit", dict(reserved=True, waited_ms=0)),
        ("c", "P.capture", dict(length=513)),
        ("c", "P.issue", dict(issued=True, budget_ms=50, length=513, mono_ns=100)),
        ("c", "P.release", dict(reason="finished_sending", mono_ns=300)),
        ("c", "D.no_read", dict(external=0, received=True)),
    ]
    log = tmp_path / "round.log"
    lines = ["P8TRACE " + json.dumps(dict(ref=k, stage=name, dp=0, **values)) for k, name, values in events]
    log.write_text("\n".join(reversed(lines)))
    assert report([log], 3, 2, 1024, 50)
    assert not report([log], 3, 2, 1024, 0)
    assert not report([log], 3, 2, 512, 50)
    for missing in ("D.no_read", "P.release", "D.ticket", "D.resumed", "P.wait"):
        log.write_text("\n".join(line for line in lines if missing not in line))
        assert not report([log], 3, 2, 1024, 50)
    log.write_text("\n".join(lines + lines[:1]))
    with pytest.raises(ValueError, match="duplicate"):
        report([log], 3, 2, 1024, 50)


def test_delayed_export_uses_actual_overlap_and_never_publishes_a_partial_tail():
    p = scheduler()
    p._exports, p._available = {}, [0]
    new = NS(req_id="long", prompt_token_ids=[1] * 43000, num_computed_tokens=0)
    out = NS(
        scheduled_new_reqs=[new],
        scheduled_cached_reqs=NS(req_ids=[], num_computed_tokens=[]),
        num_scheduled_tokens={"long": 4096},
        preempted_req_ids=None,
        finished_req_ids=set(),
    )
    assert not p.build_connector_meta(out).encoder_exports
    assert p._available == [0]
    out.scheduled_new_reqs = []
    out.scheduled_cached_reqs = NS(req_ids=["long"], num_computed_tokens=[40960])
    out.num_scheduled_tokens = {"long": 1856}
    assert not p.build_connector_meta(out).encoder_exports  # ends exactly at 42816
    assert p._available == [0]
    out.scheduled_cached_reqs.num_computed_tokens = [42816]
    out.num_scheduled_tokens = {"long": 100}
    ticket = p.build_connector_meta(out).encoder_exports["long"]
    assert not p._available
    out.scheduled_new_reqs = [NS(req_id="lost", prompt_token_ids=[3] * 43000, num_computed_tokens=42816)]
    out.scheduled_cached_reqs.num_computed_tokens = [42916]
    out.num_scheduled_tokens = {"long": 84, "lost": 50}
    assert p.build_connector_meta(out).encoder_exports == {"long": ticket}
    out.preempted_req_ids = {"long"}
    out.scheduled_new_reqs = []
    out.scheduled_cached_reqs = NS(req_ids=["lost"], num_computed_tokens=[42866])
    out.num_scheduled_tokens = {"lost": 134}
    assert not p.build_connector_meta(out).encoder_exports
    assert not p._waiting_lengths and not p._exports and p._available == [0]


def test_skip_read_when_the_consumer_cannot_resume():
    ticket = Ticket(0, "12" * 16, 384)
    assert incoming(ticket).encoder_ticket
    for request in (
        incoming(ticket, enabled=False),
        incoming(ticket, sampling=NS(prompt_logprobs=0)),
        incoming(ticket, sampling=NS(prompt_logprob_token_ids=[1])),
    ):
        assert request.encoder_ticket is None and request.num_external_tokens == 384


def test_worker_snapshot_counts_tickets_separately_from_ready_and_chunks():
    pool = EncoderPool(1, 64, torch.device("cpu"))
    assert pool.snapshot()["resumed_pct_of_tickets"] is None
    for key in ("cancel_before", "replay", "ok"):
        req = NS(encoder_received=True, remote_request_id=key, local_num_prompt_tokens=43000)
        pool.reserve(key, req)
        if key == "cancel_before":
            pool.cancel(key)
        pool.complete(key, False)
        if key == "replay":
            pool.cancel(key, "draft_layout")
    pool.stats.update(resumed=1, chunks=3, rows=184, split_started=1, split_completed=1)
    snap = pool.snapshot()
    assert snap["tickets"] == 3 and snap["ready"] == 2
    assert snap["cancelled_before_ready"] == 1
    assert snap["resumed_pct_of_tickets"] == 33.33
    assert snap["pct_of_ready"] == {"resumed": 50, "draft_layout": 50}
    obj = object.__new__(mc.DeepseekV41EncoderOnlyPullConnector)
    obj.connector_worker = NS(encoder_pool=pool)
    with patch.object(mc.MooncakePullConnector, "shutdown") as close, patch.object(mc.logger, "info") as log:
        obj.shutdown()
    close.assert_called_once()
    assert log.call_args.args[-1] == snap
