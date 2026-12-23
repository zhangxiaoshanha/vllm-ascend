# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from collections import deque
from concurrent.futures import Future
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine.core import EngineCore
from vllm.v1.outputs import ModelRunnerOutput

from vllm_ascend.core.dsv41_cache_only_scheduler import (
    DeepseekV41CacheOnlyScheduler,
    DeepseekV41DecodeReplayScheduler,
    DeepseekV41TailScheduler,
)
from vllm_ascend.models.deepseek_v41 import encoder_only_config
from vllm_ascend.patch.platform import patch_dsv41_cache_only


def make_vllm_config(role="kv_producer", enabled=True):
    return SimpleNamespace(
        additional_config={"dsv41_encoder_only_prefill": enabled},
        kv_transfer_config=SimpleNamespace(
            kv_connector="MooncakeConnectorV2", kv_role=role, kv_connector_extra_config={}
        ),
        model_config=SimpleNamespace(
            architecture="DeepseekV41ForCausalLM",
            enforce_eager=True,
            hf_text_config=SimpleNamespace(
                num_hidden_layers=40,
                kv_source_layer_ids=[2, 8, 14, 20],
                index_source_layer_ids=[2, 8, 14, 20, 24, 28, 32, 36],
                engram_layer_ids=[1, 14],
                sliding_window=128,
            ),
        ),
        is_mm_encoder_only=False,
        cache_config=SimpleNamespace(swa_bounded_replay=True),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            use_ubatching=False,
            use_sequence_parallel_moe=False,
        ),
        scheduler_config=SimpleNamespace(
            async_scheduling=False, scheduler_cls=None, disable_hybrid_kv_cache_manager=False
        ),
        speculative_config=None,
    )


def make_engine_core(monkeypatch, config, *, batch_queue=None, **state):
    original_cache_result = object()
    monkeypatch.setattr(patch_dsv41_cache_only, "_original_initialize_kv_caches", lambda *_: original_cache_result)
    core = EngineCore.__new__(EngineCore)
    core.vllm_config = config
    assert core._initialize_kv_caches(config) is original_cache_result
    core.batch_queue = batch_queue
    core.is_pooling_model = False
    core.step_fn = core.step if batch_queue is None else core.step_with_batch_queue
    vars(core).update(state)
    return core


@pytest.mark.parametrize(
    ("role", "enabled", "selects_scheduler"),
    [
        ("kv_producer", True, True),
        ("kv_consumer", True, False),
        ("kv_producer", False, False),
    ],
)
@pytest.mark.parametrize("async_scheduling", [False, True])
def test_cache_only_platform_selects_scheduler_for_enabled_producer(
    monkeypatch, role, enabled, selects_scheduler, async_scheduling
):
    config = make_vllm_config(role, enabled)
    config.scheduler_config.async_scheduling = async_scheduling
    monkeypatch.setattr(
        encoder_only_config, "get_current_hardware_profile", lambda: SimpleNamespace(supports=lambda _: False)
    )
    ascend_config = SimpleNamespace(finegrained_tp_config=SimpleNamespace(lmhead_tensor_parallel_size=1))

    encoder_only_config._validate_dsv41_encoder_only_p_config(config, ascend_config)

    expected_cls = "vllm_ascend.core.dsv41_cache_only_scheduler.DeepseekV41CacheOnlyScheduler"
    assert config.scheduler_config.scheduler_cls == (expected_cls if selects_scheduler else None)
    assert config.scheduler_config.async_scheduling is async_scheduling
    assert config.is_mm_encoder_only is False


@pytest.mark.parametrize(
    ("dspark", "context_only", "accepted"),
    [(True, True, True), (True, False, False), (False, True, False), (True, None, False)],
)
def test_cache_only_producer_requires_context_only_dspark(monkeypatch, dspark, context_only, accepted):
    config = make_vllm_config()
    spec = SimpleNamespace(use_dspark=lambda: dspark)
    if context_only is not None:
        spec.prefill_context_kv_only = context_only
    config.speculative_config = spec
    monkeypatch.setattr(
        encoder_only_config, "get_current_hardware_profile", lambda: SimpleNamespace(supports=lambda _: False)
    )
    ascend_config = SimpleNamespace(finegrained_tp_config=SimpleNamespace(lmhead_tensor_parallel_size=1))

    if accepted:
        encoder_only_config._validate_dsv41_encoder_only_p_config(config, ascend_config)
        runner_config = encoder_only_config.get_encoder_only_runner_config(config)
        assert runner_config is not config
        assert runner_config.speculative_config is None
        assert runner_config.scheduler_config is config.scheduler_config
        assert config.speculative_config is spec
    else:
        with pytest.raises(ValueError, match="prefill_context_kv_only"):
            encoder_only_config._validate_dsv41_encoder_only_p_config(config, ascend_config)


def test_cache_only_platform_rejects_producer_with_pcp(monkeypatch):
    config = make_vllm_config()
    config.parallel_config.prefill_context_parallel_size = 4
    monkeypatch.setattr(
        encoder_only_config, "get_current_hardware_profile", lambda: SimpleNamespace(supports=lambda _: False)
    )

    with pytest.raises(ValueError, match="PP=PCP=1"):
        encoder_only_config._validate_dsv41_encoder_only_p_config(config, SimpleNamespace())


@pytest.mark.parametrize("failed", [False, True])
def test_cache_only_scheduler_scopes_the_core_completion_flag(monkeypatch, failed):
    scheduler = DeepseekV41CacheOnlyScheduler.__new__(DeepseekV41CacheOnlyScheduler)
    scheduler.is_mm_encoder_only = False
    caller_output = ModelRunnerOutput(req_ids=["r"], sampled_token_ids=[[]])

    def process(scheduler, _schedule, output):
        assert scheduler.is_mm_encoder_only
        assert output is caller_output
        if failed:
            raise ValueError("core failed")
        return {}

    monkeypatch.setattr(Scheduler, "update_from_output", process)
    if failed:
        with pytest.raises(ValueError, match="core failed"):
            scheduler.update_from_output(None, caller_output)
    else:
        assert scheduler.update_from_output(None, caller_output) == {}
    assert scheduler.is_mm_encoder_only is False


def test_cache_only_scheduler_rejects_sampled_tokens():
    scheduler = DeepseekV41CacheOnlyScheduler.__new__(DeepseekV41CacheOnlyScheduler)
    with pytest.raises(RuntimeError, match="returned sampled tokens"):
        scheduler.update_from_output(None, ModelRunnerOutput(req_ids=["r"], sampled_token_ids=[[42]]))


@pytest.mark.parametrize(
    ("num_computed_tokens", "num_new_tokens", "num_in_flight_tokens", "expected"),
    [(128, 128, 128, 128), (512, 88, 128, 0), (512, 88, 0, 88)],
)
def test_cache_only_scheduler_waits_for_earlier_chunks_before_scheduling_the_last(
    num_computed_tokens, num_new_tokens, num_in_flight_tokens, expected
):
    scheduler = DeepseekV41CacheOnlyScheduler.__new__(DeepseekV41CacheOnlyScheduler)
    scheduler.num_prefill_lookahead = 0
    scheduler.prefill_chunk_alignment = 1
    request = SimpleNamespace(num_tokens=600, num_prompt_tokens=600, num_in_flight_tokens=num_in_flight_tokens)

    clip_chunk = (
        scheduler._clip_prefill_chunk_end
        if hasattr(Scheduler, "_clip_prefill_chunk_end")
        else scheduler._reserve_prefill_lookahead
    )
    assert clip_chunk(request, num_computed_tokens, num_new_tokens) == expected


def test_cache_only_batch_queue_consumes_execute_results_without_sampling(monkeypatch):
    first_batch = SimpleNamespace(total_num_scheduled_tokens=128, pending_structured_output_tokens=False)
    second_batch = SimpleNamespace(total_num_scheduled_tokens=128, pending_structured_output_tokens=False)
    first_result, second_result = Future(), Future()
    runner_output = ModelRunnerOutput(req_ids=["r"], sampled_token_ids=[[]])
    core = make_engine_core(
        monkeypatch,
        make_vllm_config(),
        batch_queue=deque(maxlen=2),
        batch_queue_size=2,
        deferred_step=None,
        is_mm_encoder_only=False,
        num_executed_steps=0,
        scheduler=Mock(),
        model_executor=Mock(),
        _pp_admission=False,
        _should_throttle_prefills=lambda: False,
        capture_iteration_details=lambda _: nullcontext(),
        log_error_detail=lambda _: nullcontext(),
        _untimed_iteration_details=Mock(),
        _wait_for_output=lambda future: future.result(timeout=0),
        _process_aborts_queue=Mock(),
        _attach_iteration_details=Mock(),
        _attach_weight_version=Mock(),
    )
    core.vllm_config.scheduler_config.async_scheduling = True
    core.scheduler.schedule.side_effect = [first_batch, second_batch]
    core.scheduler.update_from_output.return_value = {}
    core.model_executor.execute_model.side_effect = [first_result, second_result]

    assert core.step_fn == core.step_with_batch_queue
    assert core.preprocess_add_request.__func__ is EngineCore.preprocess_add_request
    assert core.step_fn() == (None, True)
    core.scheduler.update_from_output.assert_not_called()
    first_result.set_result(runner_output)
    assert core.step_fn() == ({}, True)
    core.scheduler.update_from_output.assert_called_once_with(first_batch, runner_output)
    core.model_executor.sample_tokens.assert_not_called()
    assert core.is_pooling_model is False


@pytest.mark.parametrize(("role", "enabled"), [("kv_producer", False), ("kv_consumer", True)])
def test_ordinary_core_keeps_its_original_batch_queue_step(monkeypatch, role, enabled):
    core = make_engine_core(monkeypatch, make_vllm_config(role, enabled), batch_queue=deque(maxlen=2))

    assert core.step_fn.__func__ is EngineCore.step_with_batch_queue
    assert core.preprocess_add_request.__func__ is EngineCore.preprocess_add_request


def test_cache_only_batch_queue_restores_pooling_flag_on_error(monkeypatch):
    def step(core):
        assert core.is_pooling_model is True
        raise RuntimeError("worker failed")

    monkeypatch.setattr(EngineCore, "step_with_batch_queue", step)
    core = make_engine_core(monkeypatch, make_vllm_config(), batch_queue=deque(maxlen=2))

    with pytest.raises(RuntimeError, match="worker failed"):
        core.step_fn()

    assert core.is_pooling_model is False


def test_cache_only_core_keeps_single_batch_step(monkeypatch):
    core = make_engine_core(monkeypatch, make_vllm_config())

    assert core.step_fn.__func__ is EngineCore.step
    assert core.preprocess_add_request.__func__ is EngineCore.preprocess_add_request


@pytest.mark.parametrize("throttle_prefills", [False, True])
def test_decode_replay_preserves_the_coordinated_prefill_step(monkeypatch, throttle_prefills):
    scheduler = DeepseekV41DecodeReplayScheduler.__new__(DeepseekV41DecodeReplayScheduler)
    scheduler.prefill_capacity_bound = True
    output = object()

    def schedule(scheduler, throttle):
        assert throttle is throttle_prefills
        assert scheduler.prefill_capacity_bound is not throttle_prefills
        return output

    monkeypatch.setattr(AsyncScheduler, "schedule", schedule)
    assert scheduler.schedule(throttle_prefills) is output


def test_separate_tail_dp_phase_uses_global_votes_and_resets_on_idle():
    ranks = [object.__new__(DeepseekV41TailScheduler) for _ in range(8)]
    for tail, decode, idle, expected in [
        (False, True, False, False),
        (True, True, False, True),
        (True, True, False, False),
        (True, False, False, True),
        (True, False, False, True),
        (False, True, False, False),
        (False, False, True, True),
    ]:
        rows = [[float(i == 0 and tail), float(i == 7 and decode)] for i in range(8)]
        for sched in ranks:
            sched.update_dp_state(rows, all_idle=idle)
            assert sched._tail_step is expected


def test_separate_tail_deferred_kv_and_capacity_restored_on_exception(monkeypatch):
    sched = object.__new__(DeepseekV41TailScheduler)
    sched.parallel_config = SimpleNamespace(data_parallel_size=8)
    sched.kv_holding_waiting = [SimpleNamespace(ready=False)]
    sched.waiting = sched.async_kv_waiting = []
    sched._can_start_waiting = lambda req: req.ready
    sched._needs_no_more_steps = lambda req: False
    sched.running = [SimpleNamespace(is_prefill_chunk=False)]
    sched.num_waiting_for_streaming_input = 0
    sched.max_num_active_reqs = 2
    assert sched.collect_dp_state() == (0, 1)
    sched.kv_holding_waiting[0].ready = True
    assert sched.collect_dp_state() == (1, 1)
    sched.max_num_active_reqs = 1
    assert sched.collect_dp_state() == (0, 1)
    sched.running[0].is_prefill_chunk = True
    assert sched.collect_dp_state() == (1, 0)
    sched._tail_step = False

    def fail(self, throttle):
        assert self.max_num_active_reqs == 1
        raise RuntimeError("test")

    monkeypatch.setattr(Scheduler, "schedule", fail)
    with pytest.raises(RuntimeError, match="test"):
        sched.schedule()
    assert sched.max_num_active_reqs == 1


@pytest.mark.parametrize("role", ["kv_producer", "kv_consumer"])
@pytest.mark.parametrize("block", [64, 128])
def test_l19_handoff_retains_async_and_bounded_replay(role, block, monkeypatch):
    import torch

    cfg = make_vllm_config(role)
    cfg.additional_config["encoder_handoff_slots"] = 4
    cfg.scheduler_config.async_scheduling = True
    cfg.model_config.dtype = torch.bfloat16
    text = cfg.model_config.hf_text_config
    text.compress_ratios = [0, 0] + [2] * 18 + [1] * 20
    text.candidate_source_layer_id = 20
    text.hc_mult, text.hidden_size, text.head_dim, text.index_head_dim = 4, 5120, 512, 128
    cfg.cache_config.block_size = block
    cfg.cache_config.cache_dtype = "auto"
    cfg.cache_config.enable_prefix_caching = True
    cfg.lora_config = None
    ascend = SimpleNamespace(
        encoder_handoff_slots=4, finegrained_tp_config=SimpleNamespace(lmhead_tensor_parallel_size=1)
    )
    monkeypatch.setattr(
        encoder_only_config, "get_current_hardware_profile", lambda: SimpleNamespace(supports=lambda _: False)
    )
    if role == "kv_consumer":
        draft = SimpleNamespace(
            sliding_window=128, layer_types=["sliding_attention"], dspark_target_layer_ids=[0, 37, 38, 39]
        )
        cfg.speculative_config = SimpleNamespace(
            use_dspark=lambda: True, draft_model_config=SimpleNamespace(hf_config=draft)
        )
    encoder_only_config._validate_dsv41_encoder_only_p_config(cfg, ascend)
    assert cfg.scheduler_config.async_scheduling and cfg.cache_config.swa_bounded_replay
    if role == "kv_consumer":
        assert cfg.scheduler_config.scheduler_cls is None
        ascend.encoder_handoff_separate_tail = True
        for asynchronous in (False, True):
            cfg.scheduler_config.scheduler_cls = None
            cfg.scheduler_config.async_scheduling = asynchronous
            encoder_only_config._validate_dsv41_encoder_only_p_config(cfg, ascend)
            cls = "DeepseekV41AsyncTailScheduler" if asynchronous else "DeepseekV41TailScheduler"
            assert cfg.scheduler_config.scheduler_cls.endswith("." + cls)
        cfg.scheduler_config.enable_prefill_hold = True
        with pytest.raises(ValueError, match="prefill hold"):
            encoder_only_config._validate_dsv41_encoder_only_p_config(cfg, ascend)
        cfg.scheduler_config.enable_prefill_hold = False
        cfg.scheduler_config.scheduler_cls = "other.Scheduler"
        with pytest.raises(ValueError, match="Tail scheduler"):
            encoder_only_config._validate_dsv41_encoder_only_p_config(cfg, ascend)
        cfg.scheduler_config.scheduler_cls = None
        ascend.encoder_handoff_separate_tail = False
    cfg.cache_config.enable_prefix_caching = False
    with pytest.raises(ValueError, match="prefix caching"):
        encoder_only_config._validate_dsv41_encoder_only_p_config(cfg, ascend)
    cfg.cache_config.enable_prefix_caching = True
    if role == "kv_consumer":
        draft.dspark_target_layer_ids = [1, 38]
        with pytest.raises(ValueError, match="auxiliary"):
            encoder_only_config._validate_dsv41_encoder_only_p_config(cfg, ascend)
    cfg.parallel_config.tensor_parallel_size = 2
    with pytest.raises(ValueError, match="encoder_handoff_slots"):
        encoder_only_config._validate_dsv41_encoder_only_p_config(cfg, ascend)
