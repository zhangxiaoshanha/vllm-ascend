# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU invariants of Flash encoder handoff, independent of CANN kernels."""

import json
from contextlib import nullcontext
from dataclasses import make_dataclass
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from vllm.config import CUDAGraphMode

from vllm_ascend.models.deepseek_v41 import encoder_stage as stage
from vllm_ascend.models.deepseek_v41.encoder_handoff import C2_SOURCES, CUT, WINDOW, EncoderPool, Ticket


def make_pool(block, length, source):
    pool = EncoderPool(1, block, torch.device("cpu"))
    groups, tables, caches = [], [], {}
    for layer in range(CUT):
        prefix = f"model.layers.{layer}.self_attn."
        layers = {"swa_cache": [(block, 512, torch.bfloat16)]}
        if layer in C2_SOURCES:
            layers.update(
                {
                    "compressor.state_cache": [(32, 1024, torch.float32)],
                    "long_kv_cache": [(block // 2, 512, torch.bfloat16)],
                    "indexer.k_cache": [(block // 2, 128, torch.int8), (block // 2, 1, torch.float16)],
                }
            )
        for name, specs in layers.items():
            key = prefix + name
            groups.append(NS(layer_names=[key]))
            # Null leading pages simulate the released SWA history.
            table = torch.zeros((3, (length + block - 1) // block), dtype=torch.int32)
            table[1, -3:] = torch.tensor([2, 1, 3] if source else [1, 3, 2])
            table[1, 0] = 1 if source else 2
            tables.append(table)
            values = []
            for n, dim, dtype in specs:
                tensor = torch.zeros((4, n, 1, dim), dtype=dtype)
                if source:
                    values_by_row = torch.arange(4 * n).view(4, n, 1, 1) % 100 + layer + 1
                    tensor.copy_(values_by_row)
                values.append(tensor)
            caches[key] = values if len(values) > 1 else values[0]
    pool.bind(groups, caches)
    return pool, tables


@pytest.mark.parametrize("block", [64, 128])
@pytest.mark.parametrize("length", [43000, 43008, 43009, 43011, 43135])
def test_chunked_payload_restores_only_owned_rows(block, length):
    p, src = make_pool(block, length, True)
    d, dst = make_pool(block, length, False)
    ticket = Ticket(0, "a1" * 16, length)
    width = WINDOW + length % block
    n = width + 16
    hidden = torch.arange(n, dtype=torch.bfloat16).view(-1, 1, 1).expand(n, 4, 5120)
    mix = torch.arange(n * 4, dtype=torch.float32).reshape(n, 4)
    for begin, end in [(0, 88), (88, n)]:
        batch = NS(
            num_reqs=2,
            req_ids=["other", "target"],
            query_start_loc_np=np.array([0, 1, end - begin + 1]),
            num_computed_prefill_tokens_np=[3, length - n + begin],
        )
        p.capture_batch(
            {"target": (0, ticket.generation, length)},
            batch,
            src,
            torch.cat([hidden[:1], hidden[begin:end]]),
            torch.cat([mix[:1], mix[begin:end]]),
        )
        assert p.valid(0, ticket) == (end == n)
    size = p.wire_bytes(length)
    assert size <= p.stride
    d.storage[:, :size].copy_(p.storage[:, :size])
    assert d.valid(0, ticket)
    torch.testing.assert_close(d.views["states"][0, :width], hidden[-width:])
    torch.testing.assert_close(d.views["mix"][0, :width], mix[-width:])
    d.copy_window(0, length, dst, 1, restore=True)
    for origin, target in zip(p.planes, d.planes, strict=True):
        expected = torch.zeros_like(target.cache)
        if origin.name == "ring":
            if length % 2:
                expected[2, (length - 1) % 32] = origin.cache[1, (length - 1) % 32]
        else:
            first = length - (WINDOW if origin.name == "swa" else length % block)
            for token in range(first, length - origin.ratio + 1, origin.ratio):
                page, offset = divmod(token, block)
                row = offset // origin.ratio
                expected[dst[target.group][1, page], row] = origin.cache[src[origin.group][1, page], row]
        torch.testing.assert_close(target.cache, expected)


def test_generation_gap_and_stale_slot_are_not_published():
    pool = EncoderPool(1, 64, torch.device("cpu"))
    hidden, mix = pool.views["states"][0, :128].clone(), pool.views["mix"][0, :128].clone()
    t = Ticket(0, "01" * 16, 384)
    pool.capture(t, 256, hidden, mix, (), 0)
    assert pool.valid(0, t)
    assert not pool.valid(0, Ticket(0, "02" * 16, 384))
    pool.capture(t, 256, hidden[:32], mix[:32], (), 0)
    pool.capture(t, 300, hidden[44:], mix[44:], (), 0)
    assert not pool.valid(0, t)
    pool.capture(t, 256, hidden, mix, (), 0)
    pool.end_tag(0, t.length).zero_()
    assert not pool.valid(0, t)


def batch_for(length=43000, block=64):
    start = length - length % block - WINDOW
    width = length - start
    # The largest 128-page tail plus decode and three drafts needs 260 rows.
    padded = 256 if width + 5 <= 256 else 320
    fields = dict(
        req_ids=["decode", "new", "verify"],
        num_reqs=3,
        idx_mapping_np=np.array([3, 1, 0]),
        num_tokens=width + 5,
        num_tokens_after_padding=padded,
        is_dummy=False,
        is_prefilling_np=np.array([False, True, False]),
        prefill_runs_as_decode_np=None,
        num_scheduled_tokens=np.array([1, width, 4], np.int32),
        num_admitted_draft_tokens=None,
        num_draft_tokens_per_req=np.array([0, 0, 3]),
        num_computed_prefill_tokens_np=np.array([300, start, 20]),
        prefill_len_np=np.array([300, length, 20]),
        num_computed_tokens_np=np.array([500, start, 25]),
        seq_lens_np=np.array([501, length, 29]),
        seq_lens=torch.tensor([501, length, 29]),
        positions=torch.arange(padded),
        query_start_loc_np=np.array([0, 1, width + 1, width + 5], np.int32),
        query_start_loc=None,
        max_query_len=width,
        attn_state=None,
    )
    return make_dataclass("Batch", fields.keys())(**fields), np.array([0, start, 0], np.int32)


def make_stage(monkeypatch, dp=1, block=64):
    pool = EncoderPool(1, block, torch.device("cpu"))
    pool.available.clear()
    pool.ready["new"] = 0, 43000
    connector = NS(connector_worker=NS(encoder_pool=pool))
    monkeypatch.setattr(stage, "get_kv_transfer_group", lambda: connector)
    monkeypatch.setattr(stage, "has_kv_transfer_group", lambda: True)
    monkeypatch.setattr(stage, "get_mrv2_in_profile_run", lambda: False)
    monkeypatch.setattr(stage, "build_attn_metadata", lambda **kwargs: kwargs)
    model = NS(_encoder_only_prefill=False, local_engram_layer_ids=(), config=NS(), decoder_replay_layers=None)
    cfg = NS(
        scheduler_config=NS(max_num_seqs=4),
        parallel_config=NS(data_parallel_size=dp),
        model_config=NS(max_model_len=65536),
    )
    adapter = stage.EncoderStage(model, cfg)
    adapter.early_groups = []
    return adapter, pool


def test_batch_ordinal_includes_idle_full_and_marker_gaps(monkeypatch):
    adapter, pool = make_stage(monkeypatch)
    adapter.separate_tail = True
    pool.ready.clear()
    batch, replay = batch_for()
    emitted = []
    enabled = iter([True, False, True])
    monkeypatch.setattr(stage, "handoff_trace_enabled", lambda: next(enabled))
    monkeypatch.setattr(stage.logger, "info", lambda fmt, value: emitted.append(json.loads(value)))
    for profile, idle, mode in [
        (True, True, CUDAGraphMode.NONE),
        (False, True, CUDAGraphMode.FULL),
        (False, True, CUDAGraphMode.NONE),
        (False, False, CUDAGraphMode.PIECEWISE),
    ]:
        monkeypatch.setattr(stage, "get_mrv2_in_profile_run", lambda profile=profile: profile)
        batch.is_dummy = idle
        adapter.prepare(batch, mode, (), None, [], None, replay)
        adapter.finish()
    assert [(e["step"], e["dp"], e["dp_size"], e["idle"]) for e in emitted] == [(1, 0, 1, True), (3, 0, 1, False)]


@pytest.mark.parametrize(
    "reason", ["prompt_scores", "chunk", "replay", "preempt", "draft", "adaptive", "full", "missing"]
)
def test_unsafe_request_preserves_bounded_replay(monkeypatch, reason):
    adapter, pool = make_stage(monkeypatch)
    batch, replay = batch_for()
    mode = CUDAGraphMode.PIECEWISE
    if reason == "prompt_scores":
        adapter.keeps_rows[1] = True
    if reason == "chunk":
        batch.query_start_loc_np[2] -= 1
    if reason == "replay":
        replay[1] = 0
    if reason == "preempt":
        batch.prefill_len_np[1] += 1
    if reason == "draft":
        batch.num_draft_tokens_per_req[1] = 1
    if reason == "adaptive":
        batch.num_admitted_draft_tokens = object()
    if reason == "full":
        mode = CUDAGraphMode.FULL
    if reason == "missing":
        pool.cancel("new")
    assert adapter.prepare(batch, mode, (), None, [], None, replay) is None
    assert not pool.ready and pool.available == [0]
    assert adapter.step is None


@pytest.mark.parametrize("mode", [CUDAGraphMode.NONE, CUDAGraphMode.PIECEWISE])
def test_mixed_stage_retains_decode_and_dspark(monkeypatch, mode):
    adapter, pool = make_stage(monkeypatch)
    batch, replay = batch_for()
    slots = torch.arange(256).expand(2, -1).clone()
    slots[0, 1:129] = -1
    tables = (torch.arange(12).reshape(3, 4),)
    before = slots.clone()
    adapter.prepare(batch, mode, tables, slots, [], None, replay)
    step = adapter.step
    assert step.early.tolist() == [0, 185, 186, 187, 188]
    assert step.metadata["query_start_loc_cpu"].tolist() == [0, 1, 5]
    assert step.metadata["block_tables"][0].tolist() == tables[0][[0, 2]].tolist()
    assert step.metadata["slot_mappings"][0].tolist() == step.early.tolist()
    assert replay.tolist() == [0, 42816, 0]
    assert torch.equal(before, slots)
    assert batch.query_start_loc_np.tolist() == [0, 1, 185, 189]
    calls = []

    class Layer:
        engram = None

        def __call__(self, pos, h, m, scale, input_ids, *, next_layer, mhc_state):
            calls.append(pos.tolist())
            assert torch.equal(input_ids, pos + 100)
            return h + 1, m + 2

    adapter.model.layers = [Layer() for _ in range(CUT)]
    for i, layer in enumerate(adapter.model.layers):
        layer.layer_idx = i
    monkeypatch.setattr(adapter, "early_context", lambda *args: nullcontext())
    pool.views["states"].fill_(42)
    pool.views["mix"].fill_(7)
    positions = batch.positions
    hidden = torch.zeros(256, 4, 5120, dtype=torch.bfloat16)
    mix = torch.zeros(256, 4)
    outputs = [torch.empty_like(t) for t in [hidden, mix]]
    adapter.run(hidden, mix, positions, positions + 100, [], torch.empty(0), *outputs)
    assert pool.stats["resumed"] == 1 and pool.stats["rows"] == 184
    h, m = outputs
    assert len(calls) == 20 and all(rows == step.early.tolist() for rows in calls)
    assert torch.all(h[1:185] == 42) and torch.all(m[1:185] == 7)
    assert torch.all(h[step.early] == 20) and torch.all(m[step.early] == 40)
    assert not h[189:].any()
    assert not m[189:].any()
    assert pool.available == []
    adapter.finish()
    assert pool.available == [0] and adapter.step is None


@pytest.mark.parametrize("mode", [CUDAGraphMode.NONE, CUDAGraphMode.PIECEWISE])
def test_separate_tail_two_prompts_keep_dspark_rows(monkeypatch, mode):
    from vllm_ascend.models.deepseek_v41.model import forward_consumer_tail

    adapter, _ = make_stage(monkeypatch)
    adapter.separate_tail = True
    pool = EncoderPool(2, 64, torch.device("cpu"))
    pool.available.clear()
    pool.ready.update(a=(1, 513), b=(0, 576))
    pool.remote_ids = {1: "first", 0: "second"}
    monkeypatch.setattr(stage, "get_kv_transfer_group", lambda: NS(connector_worker=NS(encoder_pool=pool)))
    monkeypatch.setattr(pool, "plan_restore", lambda *args: [])
    monkeypatch.setattr(adapter, "_early_metadata", lambda *args: pytest.fail("unexpected early metadata"))
    monkeypatch.setattr(stage.EncoderStep, "merge", lambda *args: pytest.fail("unexpected batch scatter"))
    batch, _ = batch_for()
    batch.req_ids = ["a", "b"]
    batch.num_reqs = 2
    batch.is_prefilling_np = np.array([True, True])
    batch.prefill_len_np = np.array([513, 576])
    batch.num_computed_prefill_tokens_np = np.array([384, 448])
    batch.num_scheduled_tokens = np.array([129, 128])
    batch.num_draft_tokens_per_req = None
    batch.query_start_loc_np = np.array([0, 129, 257])
    batch.num_tokens, batch.num_tokens_after_padding = 257, 320
    batch.positions = torch.arange(320)
    pool.views["states"][1].fill_(3)
    pool.views["states"][0].fill_(5)
    pool.views["mix"][1].fill_(7)
    pool.views["mix"][0].fill_(9)
    adapter.prepare(batch, mode, (), None, [], None, batch.num_computed_prefill_tokens_np)
    assert adapter.step.tail_only and adapter.step.early.numel() == 0 and adapter.step.metadata is None
    context = NS(all_moe_layers=["model.layers.2.moe", "model.layers.19.moe", "model.layers.20.moe"], moe_layer_index=0)
    monkeypatch.setattr(stage, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(stage, "get_forward_context", lambda: context)
    out = torch.empty(320, 4, 5120, dtype=torch.bfloat16)
    mix = torch.empty(320, 4)
    adapter.run(
        torch.zeros_like(out), torch.zeros_like(mix), batch.positions, batch.positions, [], torch.empty(0), out, mix
    )
    assert context.moe_layer_index == 2
    assert out[:129].eq(3).all() and out[129:257].eq(5).all() and not out[257:].any()
    assert mix[:129].eq(7).all() and mix[129:257].eq(9).all() and not mix[257:].any()
    seen = []

    class Layer:
        engram = None

        def __init__(self, idx):
            self.layer_idx = idx

        def __call__(self, pos, h, m, scale, input_ids, *, next_layer, mhc_state):
            seen.append(self.layer_idx)
            return h + 1, m

    model = adapter.model
    model.end_layer = 40
    model.layers = [Layer(i) for i in range(40)]
    model.aux_hidden_state_layers = (0, 37, 38, 39)
    aux = [torch.tensor(999)]
    final, _, last = forward_consumer_tail(model, out, mix, batch.positions, batch.positions, torch.empty(0), aux)
    assert seen == list(range(20, 40)) and last.layer_idx == 39
    assert len(aux) == 4 and aux[0].item() == 999 and aux[1][:129].eq(20).all()
    assert final[:129].eq(23).all() and final[129:257].eq(25).all()
    assert pool.stats["resumed"] == 2 and pool.stats["rows"] == 257
    adapter.finish()
    assert sorted(pool.available) == [0, 1]


@pytest.mark.parametrize("dp", [1, 8])
def test_all_resumed_empty_early_stage(dp):
    batch, _ = batch_for()
    batch.num_reqs = 1
    batch.query_start_loc_np = np.array([0, 184])
    step = stage.make_step(batch, {0: 0}, None, None, dp)
    assert step.early.tolist() == ([] if dp == 1 else [0])
    assert step.dummy == (dp == 8)
    assert step.offsets.tolist() == [0, 184]


@pytest.mark.parametrize("local", [False, True])
def test_ep8_coordination_includes_idle_peer(monkeypatch, local):
    adapter, pool = make_stage(monkeypatch, 8)
    batch, replay = batch_for()
    batch.is_dummy = not local
    monkeypatch.setattr(stage, "should_skip_dp_coordination", lambda: False)
    monkeypatch.setattr(stage, "get_dp_group", lambda: NS(rank_in_group=1, cpu_group="cpu"))

    def reduce(info, group):
        assert group == "cpu" and info.shape == (2, 8)
        assert info[:, 1].tolist() == [int(local), 5 if local else 256]
        info[0, 0] = 1
        info[1, 0] = 7

    monkeypatch.setattr(stage.dist, "all_reduce", reduce)
    adapter.prepare(batch, CUDAGraphMode.PIECEWISE, (), torch.zeros(2, 256), [], None, replay)
    assert adapter.step.counts[0] == 7
    assert bool(adapter.step.slots) == local
    if not local:
        assert pool.ready and adapter.step.metadata is None


def test_mc2_skips_dp_collective_and_provides_local_sizes(monkeypatch):
    monkeypatch.setattr(stage, "should_skip_dp_coordination", lambda: True)
    monkeypatch.setattr(stage.dist, "all_reduce", Mock(side_effect=AssertionError("must stay local")))
    active, counts = stage.coordinate_width(8, True, 7)
    assert active and counts.tolist() == [7] * 8


@pytest.mark.parametrize("block", [64, 128])
def test_every_partial_page_and_permuted_batch(block):
    for tail in range(block):
        length = block * 10 + tail
        batch, replay = batch_for(length, block)
        pool = NS(block=block, ready={"new": (7, length)})
        chosen = stage.select_slots(batch, pool, replay, np.zeros(4, dtype=np.bool_))
        assert chosen == {1: 7}
        step = stage.make_step(batch, chosen, pool, None, 1)
        assert step.early.tolist() == [0, *range(WINDOW + tail + 1, WINDOW + tail + 5)]
        assert step.offsets is batch.query_start_loc_np
        assert int(step.offsets[2] - step.offsets[1]) == length - replay[1]


def test_two_handoffs_around_decode_keep_slot_ownership():
    pool = NS(
        views={
            "states": torch.tensor([3, 7])[:, None].expand(-1, 255),
            "mix": torch.tensor([5, 9])[:, None].expand(-1, 255),
        }
    )
    batch = NS(positions=torch.arange(400), num_reqs=3, query_start_loc_np=np.array([0, 184, 185, 391, 400]))
    step = stage.make_step(batch, {0: 1, 2: 0}, pool, None, 1)
    output, mix = torch.full((400,), -1), torch.full((400,), -1)
    step.merge(torch.tensor([11]), torch.tensor([13]), output, mix)
    assert output.tolist() == [7] * 184 + [11] + [3] * 206 + [0] * 9
    assert mix.tolist() == [9] * 184 + [13] + [5] * 206 + [0] * 9


def test_stage_op_graph_schema_has_stable_output_buffers():
    with FakeTensorMode():
        a = torch.empty(128, 4, 5120)
        b = torch.empty(128, 4)
        p = torch.arange(128)
        args = (a, b, p, p, [], p, a.clone(), b.clone(), "stage")
        assert torch.ops.vllm.dsv41_encoder_stage(*args) is None


def test_retirement_waits_for_runner_stream():
    pool = EncoderPool(1, 64, torch.device("cpu"))
    pool.available.clear()
    pool.retired[0] = Mock(query=Mock(side_effect=[False, True]))
    req = NS(encoder_target=None)
    pool.reserve("a", req)
    assert req.encoder_target is None
    pool.reserve("b", req)
    assert req.encoder_target == 0


@pytest.mark.parametrize("block", [64, 128])
def test_encoder_memory_is_reserved_before_kv_planning(block):
    from vllm_ascend.worker.worker import NPUWorker

    cfg = NS(
        additional_config={"encoder_handoff_slots": 3},
        cache_config=NS(block_size=block),
        attention_config=NS(hisparse_config=None),
    )
    worker = NS(vllm_config=cfg, get_kv_cache_spec=lambda: {}, get_kv_cache_layer_configs=lambda: {})
    pool = EncoderPool(3, block, torch.device("cpu"))
    reserved = pool.storage.numel() + 2 * 1024 * 1024 - 1
    budget = NPUWorker._scale_kv_cache_memory_for_multi_group
    assert budget(worker, reserved + 1234) == 1234
    with pytest.raises(ValueError, match="Encoder handoff"):
        budget(worker, reserved)
    cfg.additional_config.clear()
    assert budget(worker, reserved) == reserved


@pytest.mark.parametrize("block,length", [(64, 43000), (128, 43000), (128, 43135), (64, 43008)])
def test_full_replay_state_reaches_cut_and_next_layer(block, length):
    # An impulse in the earliest replayed row propagates through L20 and
    # changes the last L21 output if the handoff drops the unaligned prefix.
    pool = EncoderPool(1, block, torch.device("cpu"))
    batch, replay = batch_for(length, block)
    start = int(replay[1])
    q = length - start
    signal = torch.zeros(q, 1, 1, dtype=torch.bfloat16)
    signal[0] = 1
    mix = torch.arange(q * 4, dtype=torch.float32).reshape(q, 4)
    ticket = Ticket(0, "a1" * 16, length)
    pool.capture(ticket, start, signal.expand(-1, 4, 5120), mix, (), 0)
    assert pool.valid(0, ticket)
    step = stage.make_step(batch, {1: 0}, pool, None, 1)
    width = batch.num_tokens_after_padding
    output = torch.empty(width, 4, 5120, dtype=torch.bfloat16)
    mix_out = torch.empty(width, 4)
    step.merge(output.new_zeros(5, 4, 5120), mix.new_zeros(5, 4), output, mix_out)
    assert torch.equal(mix_out[1 : q + 1], mix)

    def two_layers(x):
        csum = torch.nn.functional.pad(x.double().cumsum(0), (1, 0))
        ends = torch.arange(q - WINDOW + 1, q + 1)
        begins = (ends - WINDOW).clamp_min(0)
        return ((csum[ends] - csum[begins]) / (ends - begins)).mean()

    reference = two_layers(signal[:, 0, 0])
    assert reference > 0 and two_layers(output[1 : q + 1, 0, 0]) == reference


@pytest.mark.parametrize("block", [64, 128])
@pytest.mark.parametrize("bad", [0, -1, 4, None])
def test_restore_rejects_invalid_last_plane_before_any_write(monkeypatch, block, bad):
    adapter, _ = make_stage(monkeypatch, block=block)
    batch, replay = batch_for(43000, block)
    pool, tables = make_pool(block, 43000, False)
    pool.views["swa"].fill_(9)
    pool.ready["new"] = (0, 43000)
    pool.available.clear()
    ids = [t[1].tolist() for t in tables]
    last = ids[pool.planes[-1].group]
    if bad is None:
        last.pop()
    else:
        last[-1] = bad
    adapter.admitted_blocks["new"] = tuple(ids)
    monkeypatch.setattr(stage, "get_kv_transfer_group", lambda: NS(connector_worker=NS(encoder_pool=pool)))
    adapter.prepare(batch, CUDAGraphMode.PIECEWISE, tables, torch.zeros(1, 256), [], None, replay)
    assert adapter.step is None and pool.available == [0] and not pool.ready
    assert pool.stats["invalid_destination"] == 1
    assert all(not plane.cache.any() for plane in pool.planes)
    adapter.finish()
    assert not adapter.admitted_blocks


@pytest.mark.parametrize("block", [64, 128])
@pytest.mark.parametrize("bad", ["null", "short", "missing_group", "missing_row", "out_of_bounds"])
def test_invalid_source_never_publishes_success(block, bad):
    length = 43000
    pool, tables = make_pool(block, length, True)
    group = pool.planes[-1].group
    if bad == "short":
        tables[group] = tables[group][:, :-1]
    elif bad == "missing_group":
        tables.pop()
    elif bad == "missing_row":
        tables[group] = tables[group][:1]
    else:
        tables[group][1, -1] = 0 if bad == "null" else 4
    ticket = Ticket(0, "cd" * 16, length)
    width = 128 + length % block
    pool.capture(
        ticket,
        length - width,
        torch.ones_like(pool.views["states"][0, :width]),
        torch.ones_like(pool.views["mix"][0, :width]),
        tables,
        1,
    )
    assert not pool.valid(0, ticket)


@pytest.mark.parametrize("block", [64, 128])
def test_admission_uses_cpu_destinations_and_releases_on_finish(monkeypatch, block):
    adapter, _ = make_stage(monkeypatch, block=block)
    pool, tables = make_pool(block, 43000, False)
    batch, replay = batch_for(43000, block)
    monkeypatch.setattr(stage, "get_kv_transfer_group", lambda: NS(connector_worker=NS(encoder_pool=pool)))
    req = NS(encoder_received=True, remote_request_id="prod", local_num_prompt_tokens=43000)
    pool.reserve("new", req)
    pool.complete("new", False)
    assert pool.remote_ids == {0: "prod"} and pool.stats["ready"] == 1
    pool.views["swa"].fill_(9)
    adapter.admitted_blocks["new"] = tuple(t[1].tolist() for t in tables)
    adapter.prepare(batch, CUDAGraphMode.PIECEWISE, tables, torch.zeros(1, 256), [], None, replay)
    assert adapter.step.slots == {1: 0}
    assert pool.planes[0].cache[0].count_nonzero().item() == 0
    assert pool.planes[0].cache.count_nonzero().item() == 128 * 512
    adapter.finish()
    assert pool.available == [0] and not pool.remote_ids


def _chunk(batch, floor, offset, size):
    batch.num_computed_prefill_tokens_np[1] = floor + offset
    batch.num_scheduled_tokens[1] = size
    batch.num_tokens = size + 5
    batch.query_start_loc_np = np.array([0, 1, 1 + size, size + 5], dtype=np.int32)
    batch.seq_lens[1] = int(floor + offset + size)
    batch.seq_lens_np[1] = floor + offset + size
    batch.decode_graph_eligible = size == 1
    return batch


@pytest.mark.parametrize("block,length", [(64, 43000), (128, 43000), (64, 43008), (128, 43009), (128, 43135)])
@pytest.mark.parametrize("mode", [CUDAGraphMode.NONE, CUDAGraphMode.PIECEWISE])
@pytest.mark.parametrize("separate", [False, True])
def test_split_handoff_pins_slot_and_restores_only_at_last_chunk(monkeypatch, block, length, mode, separate):
    adapter, _ = make_stage(monkeypatch, block=block)
    adapter.separate_tail = separate
    pool, tables = make_pool(block, length, False)
    monkeypatch.setattr(stage, "get_kv_transfer_group", lambda: NS(connector_worker=NS(encoder_pool=pool)))
    pool.reserve("new", NS(encoder_received=True, remote_request_id="p", local_num_prompt_tokens=length))
    pool.complete("new", False)
    pool.views["states"][0].copy_(torch.arange(pool.views["states"].shape[1])[:, None, None])
    pool.views["mix"][0].copy_(torch.arange(pool.views["mix"].shape[1])[:, None])
    for name in ("swa", "ring", "main", "index", "scale"):
        pool.views[name].fill_(7)
    batch, replay = batch_for(length, block)
    floor = int(replay[1])
    total = length - floor
    # The final physical page can arrive with a later CachedRequestData.
    ids = tuple(t[1].tolist() for t in tables)
    initial = tuple(pages[: length // block] for pages in ids)
    adapter.admitted_blocks["new"] = initial
    delta = tuple(pages[length // block :] for pages in ids)
    monkeypatch.setattr(adapter, "early_context", lambda *args: nullcontext())
    monkeypatch.setattr(
        "vllm_ascend.models.deepseek_v41.model.run_backbone_layers",
        lambda m, h, mix, *args, **kwargs: (h + 1, mix + 2, None),
    )
    resumed = []
    monkeypatch.setattr(stage, "trace_handoff", lambda event, key, **data: resumed.append((event, key, data)))
    pos = 0
    for i, size in enumerate([100, total - 101, 1]):
        _chunk(batch, floor, pos, size)
        if separate:
            batch.req_ids = ["new"]
            batch.num_reqs = 1
            batch.num_tokens = size
            batch.is_prefilling_np[0] = True
            batch.num_computed_prefill_tokens_np[0] = floor + pos
            batch.prefill_len_np[0] = length
            batch.num_scheduled_tokens[0] = size
            batch.query_start_loc_np = np.array([0, size], dtype=np.int32)
            replay[0] = floor
        cached = NS(req_ids=["new"], new_block_ids=[delta if i == 1 else None])
        assert adapter.prepare_dispatch(batch, cached) == (i == 2)
        adapter.prepare(batch, mode, tables, torch.zeros(len(tables), 320), [], None, replay)
        row = 0 if separate else 1
        assert adapter.step.slots == {row: 0} and adapter.step.early.numel() == (0 if separate else 5)
        assert adapter.step.tail_only == separate
        assert not pool.available and not pool.ready
        h = torch.zeros(batch.num_tokens_after_padding, 4, 5120, dtype=torch.bfloat16)
        m = torch.zeros(batch.num_tokens_after_padding, 4)
        out, mix = torch.empty_like(h), torch.empty_like(m)
        adapter.run(h, m, batch.positions, batch.positions, [], torch.empty(0), out, mix)
        assert torch.equal(out[row : size + row], pool.views["states"][0, pos : pos + size])
        assert torch.equal(mix[row : size + row], pool.views["mix"][0, pos : pos + size])
        assert torch.all(out[adapter.step.early] == 1) and not out[batch.num_tokens :].any()
        pos += size
        if pos < total:
            assert all(not plane.cache.any() for plane in pool.planes)
            assert adapter.continuations["new"].next_pos == floor + pos
            assert not pool.stats["resumed"]
        adapter.finish()
        if pos < total:
            overflow = NS(encoder_target=None)
            pool.reserve("other", overflow)
            assert overflow.encoder_target is None and not pool.available
    assert pool.available == [0] and not adapter.continuations and not pool.remote_ids
    assert len(resumed) == 2
    assert resumed[0][:2] == ("D.restore", "p")
    assert resumed[0][2]["split"] and resumed[0][2]["slot"] == 0 and resumed[0][2]["copies"] > 0
    assert resumed[1] == ("D.resumed", "p", {"rows": total, "slot": 0})
    assert pool.stats["rows"] == total and pool.stats["chunks"] == 3
    assert pool.stats["split_completed"] == pool.stats["split_started"] == pool.stats["resumed"] == 1
    assert pool.planes[0].cache.count_nonzero() == 128 * 512
    assert all(not plane.cache[0].any() for plane in pool.planes)
    for plane, index in pool._active_planes(length):
        assert plane.cache.any()


@pytest.mark.parametrize("reason", ["preempt", "abort", "failed", "gap", "bad_page", "full"])
def test_split_cleanup_and_discontinuity(monkeypatch, reason):
    adapter, _ = make_stage(monkeypatch)
    pool, tables = make_pool(64, 43000, False)
    monkeypatch.setattr(stage, "get_kv_transfer_group", lambda: NS(connector_worker=NS(encoder_pool=pool)))
    pool.ready["new"] = (0, 43000)
    pool.available.clear()
    batch, replay = batch_for()
    adapter.admitted_blocks["new"] = tuple(t[1].tolist() for t in tables)
    _chunk(batch, 42816, 0, 100)
    adapter.prepare(batch, CUDAGraphMode.NONE, tables, torch.zeros(1, 256), [], None, replay)
    adapter.finish(failed=reason == "failed")
    if reason in ("preempt", "abort"):
        from vllm_ascend.models.deepseek_v41.engram.model_state import AscendModelState, EngramModelState

        monkeypatch.setattr(AscendModelState, "remove_request", lambda self, key: None)
        state = EngramModelState.__new__(EngramModelState)
        state.encoder_stage = adapter
        state.remove_request("new")
        state.remove_request("new")
    elif reason != "failed":
        _chunk(batch, 42816, 101 if reason == "gap" else 100, 84)
        if reason == "bad_page":
            adapter.continuations["new"].blocks[pool.planes[-1].group][-1] = 0
        mode = CUDAGraphMode.FULL if reason == "full" else CUDAGraphMode.NONE
        with pytest.raises(RuntimeError, match="Flash"):
            adapter.prepare(batch, mode, tables, torch.zeros(1, 256), [], None, replay)
        adapter.finish(failed=True)
    assert not adapter.continuations and pool.available == [0]
    assert pool.stats["split_aborted"] == 1
    assert all(not plane.cache.any() for plane in pool.planes)


@pytest.mark.parametrize(
    "accepted,host,device", [(0, [1, 1], [1, 1]), (1, [2, 1], [1, 2]), (3, [3, 2], [2, 3]), (6, [4, 4], [4, 4])]
)
@pytest.mark.parametrize("block", [64, 128])
def test_adaptive_verification_keeps_distinct_device_boundaries(monkeypatch, block, accepted, host, device):
    adapter, pool = make_stage(monkeypatch, block=block)
    batch, replay = batch_for(43000, block)
    width = int(43000 - replay[1])
    order = [0, 2, 1]
    for name in (
        "is_prefilling_np",
        "idx_mapping_np",
        "num_computed_prefill_tokens_np",
        "prefill_len_np",
        "seq_lens_np",
        "seq_lens",
    ):
        setattr(batch, name, getattr(batch, name)[order])
    batch.req_ids = ["verify0", "verify1", "new"]
    batch.num_scheduled_tokens = np.array([4, 4, width], np.int32)
    batch.num_draft_tokens_per_req = np.array([3, 3, 0], np.int32)
    batch.num_draft_tokens = accepted
    batch.num_tokens = 2 + accepted + width
    batch.query_start_loc_np = np.cumsum([0, *host, width], dtype=np.int32)
    batch.query_start_loc = torch.tensor([0, *device, width]).cumsum(0, dtype=torch.int32)
    original = batch.query_start_loc.clone()
    adapter.prepare(batch, CUDAGraphMode.PIECEWISE, (), torch.zeros(1, 256), [], None, replay[order])
    assert adapter.step.slots == {2: 0}
    meta = adapter.step.metadata
    assert meta["num_tokens"] == 2 + accepted
    assert meta["query_start_loc_gpu"].tolist() == original[:3].tolist()
    assert meta["query_start_loc_cpu"].tolist() == batch.query_start_loc_np[:3].tolist()
    assert meta["max_query_len"] >= max(device)
    assert torch.equal(batch.query_start_loc, original)
    adapter.finish()
    assert pool.available == [0]
