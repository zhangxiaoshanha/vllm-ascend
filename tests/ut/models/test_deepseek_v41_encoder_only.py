# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

pytest.importorskip(
    "vllm.transformers_utils.configs.deepseek_v41",
    reason="DeepSeek V4.1 is unavailable on this vLLM release",
)

import torch
from torch import nn

from vllm_ascend.models.deepseek_v41 import model as model_mod
from vllm_ascend.models.deepseek_v41.model import (
    AscendDeepseekV41LLMForCausalLM,
    DeepseekV41DecoderLayer,
    DeepseekV41Model,
)


@pytest.fixture
def encoder_only_model(monkeypatch):
    pp = SimpleNamespace(world_size=1, is_first_rank=True, is_last_rank=True)
    tp = SimpleNamespace(world_size=1)
    context = SimpleNamespace(cudagraph_runtime_mode=model_mod.CUDAGraphMode.NONE, attn_metadata={})
    monkeypatch.setattr(model_mod, "get_pp_group", lambda: pp)
    monkeypatch.setattr(model_mod, "get_tensor_model_parallel_world_size", lambda: tp.world_size)
    monkeypatch.setattr(model_mod, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(model_mod, "get_forward_context", lambda: context)

    class Layer(nn.Module):
        def __init__(self, index, calls, writes, encoder_only):
            super().__init__()
            self.engram = None
            self.layer_idx = index
            self.calls = calls
            self.writes = writes
            self.encoder_only = encoder_only

        def prepare_kv_input(self, hidden, pre_mix, positions):
            return hidden[:, 0] + pre_mix[:, :1]

        def write_kv(self, hidden, pre_mix, positions, input_ids):
            self.calls.append("write_kv")
            projected = self.prepare_kv_input(hidden, pre_mix, positions)
            self.writes.append((projected, positions, input_ids))
            return projected

        def forward(self, positions, hidden, pre_mix, scaling, input_ids, *, next_layer=None, mhc_state=None):
            self.calls.append(self.layer_idx)
            if self.layer_idx == 19 and self.encoder_only:
                assert next_layer is None
            if self.layer_idx == 20:
                self.write_kv(hidden, pre_mix, positions, input_ids)
            return hidden + 1, pre_mix + 2

        @staticmethod
        def hc_collapse(hidden, pre_mix):
            return hidden.mean(dim=1)

    def make_model(*, encoder_only=True):
        calls = []
        writes = []
        backbone = DeepseekV41Model.__new__(DeepseekV41Model)
        nn.Module.__init__(backbone)
        # The compile decorator normally sets this when the model is initialized.
        backbone.do_not_compile = True
        backbone.config = SimpleNamespace(
            num_hidden_layers=40,
            kv_source_layer_ids=(2, 8, 14, 20),
            index_source_layer_ids=(2, 8, 14, 20, 24, 28, 32, 36),
            engram_layer_ids=(1, 14),
        )
        backbone._encoder_only_prefill = encoder_only
        backbone.start_layer = 0
        backbone.end_layer = 21 if encoder_only else backbone.config.num_hidden_layers
        backbone.layers = nn.ModuleList(Layer(i, calls, writes, encoder_only) for i in range(backbone.end_layer))
        backbone.hc_mult = 2
        backbone.use_sequence_parallel = False
        backbone.decoder_replay_layers = None
        backbone.decoder_replay_start = backbone.end_layer
        backbone.aux_hidden_state_layers = (1, 20, 39)
        backbone._mtp_hidden_buffer = None
        backbone.shared_attention_state = Mock()
        backbone.norm = Mock(side_effect=lambda hidden: hidden)

        model = AscendDeepseekV41LLMForCausalLM.__new__(AscendDeepseekV41LLMForCausalLM)
        nn.Module.__init__(model)
        model.model = backbone
        model.use_flashmla = False
        return SimpleNamespace(model=model, tp=tp, context=context, calls=calls, writes=writes)

    return make_model


@pytest.mark.parametrize("offset", [0, 127])
@pytest.mark.parametrize("tp_size", [1, 4])
def test_encoder_only_writes_same_boundary_input_for_every_chunk_row(encoder_only_model, offset, tp_size):
    normal = encoder_only_model(encoder_only=False)
    fixture = encoder_only_model()
    fixture.tp.world_size = tp_size
    positions = torch.arange(offset, offset + 3)
    tokens = torch.tensor([4, 12, 8])
    kwargs = {
        "input_ids": tokens,
        "positions": positions,
        "inputs_embeds": torch.arange(9, dtype=torch.float32).view(3, 3),
        "engram_lookups": {},
        "engram_mask": torch.empty(0, dtype=torch.bool),
    }

    _, aux = normal.model(**kwargs)
    assert len(aux) == 3
    normal.model.model.norm.assert_called_once()
    ((expected, _, _),) = normal.writes

    result = fixture.model(**kwargs)

    assert fixture.calls == [*range(20), "write_kv"]
    ((projected, written_positions, written_tokens),) = fixture.writes
    torch.testing.assert_close(projected, expected)
    assert result is projected
    assert written_positions is positions
    assert written_tokens is tokens
    fixture.model.model.norm.assert_not_called()


@pytest.mark.parametrize("profile", [False, True])
def test_truncated_producer_forward_uses_boundary_with_or_without_kv_metadata(encoder_only_model, profile):
    fixture = encoder_only_model()
    backbone = fixture.model.model
    if profile:
        fixture.context.attn_metadata = None

    result = fixture.model(
        input_ids=torch.tensor([4, 12, 8]),
        positions=torch.arange(127, 130),
        inputs_embeds=torch.arange(9, dtype=torch.float32).view(3, 3),
        engram_lookups={},
        engram_mask=torch.empty(0, dtype=torch.bool),
    )

    expected_calls = list(range(20))
    if not profile:
        expected_calls.append("write_kv")
        assert fixture.writes[0][0] is result
    assert fixture.calls == expected_calls
    assert result.shape == (3, 3)
    backbone.norm.assert_not_called()


def test_encoder_only_rejects_engram_graph_before_writing_kv(encoder_only_model):
    fixture = encoder_only_model()
    backbone = fixture.model.model

    with pytest.raises(ValueError, match="Encoder-only prefill requires eager execution"):
        fixture.model(None, torch.arange(2), engram_query_start_loc=torch.arange(2))

    assert not fixture.calls
    backbone.shared_attention_state.reset.assert_not_called()


@pytest.mark.parametrize("use_sequence_parallel", [False, True])
def test_cache_only_layer_returns_the_tensor_sent_to_kv_writer(monkeypatch, use_sequence_parallel):
    layer = DeepseekV41DecoderLayer.__new__(DeepseekV41DecoderLayer)
    nn.Module.__init__(layer)
    layer.use_sequence_parallel = use_sequence_parallel
    layer.prefill_context_parallel_size = 1
    layer.hc_attn_fn = Mock()
    layer.hc_attn_scale = Mock()
    layer.hc_attn_base = Mock()
    hidden = torch.ones(2, 2, 3)
    pre_mix = torch.zeros(2, 2)
    mixed = torch.ones(2, 3)
    projected = torch.zeros(2, 3)
    layer.hc_pre = Mock(return_value=(mixed, None, None, None))
    layer.input_layernorm = Mock(return_value=projected)
    layer.self_attn = Mock()
    gathered = torch.arange(12, dtype=projected.dtype).view(4, 3)
    all_gather = Mock(return_value=gathered)
    monkeypatch.setattr(model_mod, "sp_all_gather", all_gather)
    positions = torch.arange(3 if use_sequence_parallel else 2)

    result = layer.write_kv(hidden, pre_mix, positions)

    if use_sequence_parallel:
        all_gather.assert_called_once_with(projected)
        torch.testing.assert_close(result, gathered[: positions.shape[0]])
    else:
        all_gather.assert_not_called()
        assert result is projected
    layer.hc_pre.assert_called_once_with(hidden, layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base, pre_mix)
    layer.input_layernorm.assert_called_once_with(mixed)
    layer.self_attn.write_kv.assert_called_once_with(result)


@pytest.mark.parametrize("aux_layers", [(37, 38, 39), (0, 37, 38, 39)])
def test_local_l19_roundtrip_matches_full_forward_and_aux(encoder_only_model, monkeypatch, aux_layers):
    from vllm_ascend.models.deepseek_v41 import encoder_stage as stage
    from vllm_ascend.models.deepseek_v41.encoder_handoff import EncoderPool

    normal, producer, consumer = (
        encoder_only_model(encoder_only=False),
        encoder_only_model(),
        encoder_only_model(encoder_only=False),
    )
    pool = EncoderPool(1, 64, torch.device("cpu"))
    config = SimpleNamespace(scheduler_config=SimpleNamespace(max_num_seqs=2))
    for f in (normal, producer, consumer):
        f.model.model.hc_mult = 4
        f.model.model.aux_hidden_state_layers = aux_layers
    p = producer.model.model.encoder_stage = stage.EncoderStage(producer.model.model, config)
    d = consumer.model.model.encoder_stage = stage.EncoderStage(consumer.model.model, config)
    consumer.model.model.encoder_stage_name = "stage"
    from vllm_ascend.models.deepseek_v41.vl_model import AscendDeepseekV41ForCausalLM

    wrapper = AscendDeepseekV41ForCausalLM.__new__(AscendDeepseekV41ForCausalLM)
    nn.Module.__init__(wrapper)
    wrapper.language_model = consumer.model
    assert wrapper.encoder_stage is d
    exports = {"p": (0, "cd" * 16, 440)}
    connector = SimpleNamespace(_get_connector_metadata=lambda: SimpleNamespace(encoder_exports=exports))
    monkeypatch.setattr(stage, "get_kv_transfer_group", lambda: connector)
    context = SimpleNamespace(no_compile_layers={"stage": d}, all_moe_layers=None)
    monkeypatch.setattr(stage, "get_forward_context", lambda: context)
    monkeypatch.setattr(torch.ops.vllm, "dsv41_encoder_stage", stage.encoder_stage)
    batch = SimpleNamespace(
        req_ids=["p"],
        num_reqs=1,
        query_start_loc_np=[0, 184],
        num_computed_prefill_tokens_np=[256],
        positions=torch.arange(256, 440),
    )
    kwargs = dict(
        input_ids=torch.arange(184),
        positions=batch.positions,
        inputs_embeds=torch.randn(184, 5120, dtype=torch.bfloat16),
        engram_lookups={},
        engram_mask=torch.empty(0, dtype=torch.bool),
    )
    expected, expected_aux = normal.model(**kwargs)
    p.export = pool, batch, ()
    producer.model(**kwargs)
    d.step = stage.make_step(batch, {0: 0}, pool, None, 1)
    actual, aux = consumer.model(**kwargs)
    assert producer.calls == [*range(20), "write_kv"]
    assert consumer.calls == [20, "write_kv", *range(21, 40)]
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(aux, expected_aux)
    d.finish()
    consumer.calls.clear()
    # A no-hit eager step must not touch the custom op. This also checks
    # that mutable handoff state is cleared after the previous step.
    monkeypatch.setattr(torch.ops.vllm, "dsv41_encoder_stage", Mock(side_effect=AssertionError("unexpected op")))
    again, _ = consumer.model(**kwargs)
    assert consumer.calls[:20] == list(range(20))
    torch.testing.assert_close(again, expected)


@pytest.mark.parametrize(
    "mode,compiling,expected", [("NONE", False, 0), ("FULL", False, 0), ("PIECEWISE", False, 1), ("NONE", True, 1)]
)
def test_no_hit_uses_original_loop_except_dynamic_graph_boundaries(
    encoder_only_model, monkeypatch, mode, compiling, expected
):
    from vllm_ascend.models.deepseek_v41 import encoder_stage as stage

    f = encoder_only_model(encoder_only=False)
    backbone = f.model.model
    backbone.aux_hidden_state_layers = (0, 20, 39)
    backbone.encoder_stage_name = "stage"
    backbone.encoder_stage = stage.EncoderStage(
        backbone, SimpleNamespace(scheduler_config=SimpleNamespace(max_num_seqs=4))
    )
    context = SimpleNamespace(
        no_compile_layers={"stage": backbone.encoder_stage},
        cudagraph_runtime_mode=getattr(model_mod.CUDAGraphMode, mode),
    )
    monkeypatch.setattr(stage, "get_forward_context", lambda: context)
    monkeypatch.setattr(model_mod, "get_forward_context", lambda: context)
    op = Mock(wraps=stage.encoder_stage)
    monkeypatch.setattr(torch.ops.vllm, "dsv41_encoder_stage", op)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: compiling)
    hidden, aux = f.model(
        input_ids=torch.arange(4),
        positions=torch.arange(4),
        inputs_embeds=torch.zeros(4, 16),
        engram_lookups={},
        engram_mask=torch.empty(0, dtype=torch.bool),
    )
    assert op.call_count == expected
    assert f.calls == [*range(21), "write_kv", *range(21, 40)]
    assert hidden.eq(40).all() and [a[0, 0].item() for a in aux] == [0, 20, 39]


@pytest.mark.parametrize("packed", [True, False])
def test_shared_layer_loop_maps_engram_by_checkpoint_id(encoder_only_model, monkeypatch, packed):
    from vllm_ascend.models.deepseek_v41 import encoder_stage as stage

    f = encoder_only_model(encoder_only=False)
    model = f.model.model
    model.config.engram_layer_ids = (14, 1)
    model._engram_use_packed_wkv = packed
    model.engram_rotated = False
    model.aux_hidden_state_layers = ()
    model.encoder_stage = stage.EncoderStage(model, SimpleNamespace(scheduler_config=SimpleNamespace(max_num_seqs=4)))
    lookups = {}

    class Gate(nn.Module):
        def __init__(self, i):
            super().__init__()
            self.i = i

        def forward(self, h, lookup, mask, rotation):
            k = lookup[0] if packed else lookup
            assert k.shape[0] == h.shape[0] and k.eq(self.i).all()
            if packed:
                assert lookup[1].eq(-self.i).all()
            return h + k[:, None, None]

    for i in model.config.engram_layer_ids:
        model.layers[i].engram = Gate(i)
        key = torch.full((8,), i)
        lookups[i] = (key, -key) if packed else key
    context = SimpleNamespace(
        no_compile_layers={"stage": model.encoder_stage}, cudagraph_runtime_mode=model_mod.CUDAGraphMode.PIECEWISE
    )
    monkeypatch.setattr(stage, "get_forward_context", lambda: context)
    monkeypatch.setattr(model_mod, "get_forward_context", lambda: context)
    monkeypatch.setattr(torch.ops.vllm, "dsv41_encoder_stage", stage.encoder_stage)
    kwargs = dict(
        input_ids=torch.arange(4),
        positions=torch.arange(4),
        inputs_embeds=torch.zeros(4, 16),
        engram_lookups=lookups,
        engram_mask=torch.ones(8, dtype=torch.bool),
    )
    full = f.model(**kwargs)
    model.encoder_stage_name = "stage"
    actual = f.model(**kwargs)
    assert actual.eq(55).all() and torch.equal(full, actual)
