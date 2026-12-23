# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Real-Scheduler regression for the V2 Mooncake pull connector with speculative decoding.

Mirrors tests/ut/distributed/kv_transfer/kv_p2p/test_hybrid_prefix_truncation.py: the producer
scheduler truncates the last prompt token before the local prefix-cache
lookup. Building the real Scheduler mutates process-global state (KVCacheSpec
registry, prefix-cache hash seed); the autouse fixture below restores it.
"""

from unittest.mock import MagicMock

import pytest
import torch
from vllm import SamplingParams
from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.utils.hashing import sha256
from vllm.v1.core import kv_cache_utils
from vllm.v1.core.kv_cache_utils import (
    get_request_block_hasher,
    init_none_hash,
    resolve_kv_cache_block_sizes,
)
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request
from vllm.v1.structured_output import StructuredOutputManager

from tests.ut.distributed.kv_transfer.kv_connector_utils import (
    assert_scheduler_empty,
    create_model_runner_output,
    create_vllm_config,
)
from vllm_ascend.core.dsv41_cache_only_scheduler import DeepseekV41CacheOnlyScheduler
from vllm_ascend.core.kv_cache_compat import (
    CircularBufferSpec,
    KVCacheGroupSpec,
    KVCacheSpecRegistry,
    register_all_kvcache_specs,
)
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec, AscendSlidingWindowMLASpec
from vllm_ascend.utils import vllm_version_is

# Factory registration names -> registered class, mirroring
# vllm_ascend/distributed/kv_transfer/__init__.py: both load the same V2
# pull connector implementation.
CONNECTOR_CLASSES = {
    "MooncakeConnectorV2": "MooncakeConnector",
    "MooncakePullConnector": "MooncakePullConnector",
}
NUM_SPECULATIVE_TOKENS = 5
RING_BLOCK_SIZE = 32
WARM_PREFIX_BLOCKS = 5
HIT_BOUNDARY_BLOCKS = 4


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("chunked", [False, True])
def test_separate_tail_real_scheduler(monkeypatch, asynchronous, chunked):
    from tests.ut.distributed.kv_transfer import kv_connector_utils as helpers
    from vllm_ascend.core.dsv41_cache_only_scheduler import DeepseekV41AsyncTailScheduler, DeepseekV41TailScheduler

    config = create_vllm_config(block_size=16)
    init_none_hash(sha256)
    monkeypatch.setattr(helpers, "_none_hash_initialized", True)
    config.kv_transfer_config = None
    config.scheduler_config.async_scheduling = asynchronous
    if chunked:
        config.scheduler_config.long_prefill_token_threshold = 12
    cls = DeepseekV41AsyncTailScheduler if asynchronous else DeepseekV41TailScheduler
    monkeypatch.setattr(helpers, "Scheduler", cls)
    sched = helpers.create_scheduler(config, num_blocks=128)
    reqs = [helpers.create_request(i, num_tokens=n, block_size=16) for i, n in enumerate((12, 18, 23))]
    first, second, third = reqs
    sched.add_request(first)
    step = sched.schedule()
    assert step.num_scheduled_tokens == {first.request_id: 12}
    sched.update_from_output(step, create_model_runner_output([first]))
    sched.add_request(second)
    sched.add_request(third)
    limit = sched.max_num_active_reqs
    decode = sched.schedule()
    assert decode.num_scheduled_tokens == {first.request_id: 1}
    assert sched.max_num_active_reqs == limit
    if not asynchronous:
        sched.update_from_output(decode, create_model_runner_output([first]))
    tail = sched.schedule()
    expected = [12, 12] if chunked else [18, 23]
    assert tail.num_scheduled_tokens == {second.request_id: expected[0], third.request_id: expected[1]}
    if asynchronous:
        # One older decode is in flight while the tail is scheduled.
        sched.update_from_output(decode, create_model_runner_output([first]))
    if chunked:
        partial = create_model_runner_output([second, third])
        partial.sampled_token_ids = [[], []]
        sched.update_from_output(tail, partial)
        continuation = sched.schedule()
        assert continuation.num_scheduled_tokens == {first.request_id: 1}
        sched.update_from_output(continuation, create_model_runner_output([first]))
        tail = sched.schedule()
        assert tail.num_scheduled_tokens == {second.request_id: 6, third.request_id: 11}
    sched.update_from_output(tail, create_model_runner_output([second, third]))
    together = sched.schedule()
    assert together.num_scheduled_tokens == {req.request_id: 1 for req in reqs}
    sched.update_from_output(together, create_model_runner_output(reqs))
    assert [req.num_output_tokens for req in reqs] == [3 + int(chunked), 2, 2]
    assert all(req.num_output_placeholders == 0 for req in reqs)
    sched.shutdown()


@pytest.fixture(autouse=True)
def _preserve_global_kv_state():
    """Restore the KVCacheSpec registry and prefix-cache hash state on exit."""
    if vllm_version_is("0.34.0"):
        from vllm.v1 import kv_cache_spec_registry

        registries = (kv_cache_spec_registry._REGISTRY_KVCACHESPEC_LIST, kv_cache_spec_registry._REGISTRY_ROLE_MANAGERS)
    else:
        registries = (KVCacheSpecRegistry._managers, KVCacheSpecRegistry._uniform_types)
    saved_registries = [registry.copy() for registry in registries]
    none_hash_seed = kv_cache_utils._NONE_HASH_SEED
    none_hash = getattr(kv_cache_utils, "NONE_HASH", None)
    yield
    for registry, saved in zip(registries, saved_registries, strict=True):
        registry.clear()
        registry.update(saved)
    kv_cache_utils._NONE_HASH_SEED = none_hash_seed
    if none_hash is not None:
        kv_cache_utils.NONE_HASH = none_hash
    elif hasattr(kv_cache_utils, "NONE_HASH"):
        del kv_cache_utils.NONE_HASH


def _flash_scheduler(monkeypatch, scheduler_cls, role, joint, asynchronous, dspark=False):
    monkeypatch.setattr(KVConnectorFactory, "_registry", KVConnectorFactory._registry.copy())
    name = "TestFlashHandoff"
    KVConnectorFactory.register_connector(
        name,
        "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.dsv41_encoder_only",
        "DeepseekV41EncoderOnlyPullConnector",
    )
    config = create_vllm_config(
        block_size=64,
        kv_transfer_config=KVTransferConfig(kv_connector=name, kv_role=role),
        speculative_method="dspark" if dspark else None,
        num_speculative_tokens=NUM_SPECULATIVE_TOKENS,
    )
    feedback = MagicMock()
    monkeypatch.setattr(
        "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.dsv41_encoder_only.HandoffFeedback",
        lambda *args: feedback,
    )
    config.additional_config.update(
        dsv41_encoder_only_prefill=True,
        encoder_handoff_slots=1,
        encoder_handoff_wait_ms=0 if joint or role == "kv_consumer" else 5000,
        encoder_handoff_separate_tail=role == "kv_consumer",
        encoder_handoff_coordinator="http://localhost:18700" if joint else "",
    )
    config.scheduler_config.async_scheduling = asynchronous
    config.cache_config.swa_bounded_replay = True
    config.scheduler_config.disable_hybrid_kv_cache_manager = False
    config.model_config.hf_config.compress_ratios = [1, 2]
    full = AscendMLAAttentionSpec(block_size=64, num_kv_heads=1, head_size=8, dtype=torch.bfloat16)
    swa = AscendSlidingWindowMLASpec(
        block_size=64, num_kv_heads=1, head_size=8, dtype=torch.bfloat16, sliding_window=128, bounded_replay=True
    )
    groups = [KVCacheGroupSpec(["full"], full), KVCacheGroupSpec(["swa"], swa, enable_kv_transfer=False)]
    if not vllm_version_is("0.34.0"):
        from vllm.v1.kv_cache_interface import KVCacheGroup

        groups = [
            KVCacheGroup(g.kv_cache_specs, g.manager_config, g.block_size, enable_kv_transfer=g.enable_kv_transfer)
            for g in groups
        ]
    plan = KVCacheConfig(num_blocks=128, kv_cache_tensors=[], kv_cache_groups=groups)
    plan.kv_transfer_config = config.kv_transfer_config
    config.cache_config.num_gpu_blocks = plan.num_blocks
    register_all_kvcache_specs(None)
    init_none_hash(sha256)
    block, size = resolve_kv_cache_block_sizes(plan, config)
    plan.hash_block_size = size
    scheduler = scheduler_cls(config, plan, StructuredOutputManager(config), block_size=block, hash_block_size=size)
    return scheduler, config, size, feedback


@pytest.mark.parametrize("asynchronous,dspark", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("case", ["remote", "no_ticket", "local_hit", "full_budget", "limited_loads"])
def test_separate_tail_pulls_during_decode(monkeypatch, asynchronous, dspark, case):
    from vllm.v1.request import RequestStatus

    from vllm_ascend.core.dsv41_cache_only_scheduler import DeepseekV41AsyncTailScheduler, DeepseekV41TailScheduler
    from vllm_ascend.models.deepseek_v41.encoder_handoff import TAG_BYTES, Ticket

    cls = DeepseekV41AsyncTailScheduler if asynchronous else DeepseekV41TailScheduler
    sched, config, size, _ = _flash_scheduler(monkeypatch, cls, "kv_consumer", False, asynchronous, dspark)
    decode_width = 1 + (NUM_SPECULATIVE_TOKENS if dspark else 0)
    d = sched.connector.connector_scheduler
    d._recving_thread = MagicMock()
    d._heartbeat_thread = MagicMock()
    if case == "limited_loads":
        config.scheduler_config.max_num_inflight_kv_loads = 1

    def request(key, token, params):
        return Request(
            request_id=key,
            prompt_token_ids=[token] * 513,
            pooling_params=None,
            sampling_params=SamplingParams(max_tokens=32, extra_args={"kv_transfer_params": params}),
            block_hasher=get_request_block_hasher(size, sha256, config.num_hash_lookahead_tokens),
        )

    try:
        active = request("active", 1, {})
        sched.add_request(active)
        for count in (513, decode_width):
            step = sched.schedule()
            assert step.num_scheduled_tokens == {"active": count}
            sched.update_from_output(step, create_model_runner_output([active]))
        # A prefill would win the alternating vote now. A cold READ must not.
        params = dict(
            do_remote_prefill=True,
            do_remote_decode=False,
            remote_request_id="p-new",
            remote_block_ids=(list(range(1, 9)), []),
            remote_engine_id="test",
            remote_host="127.0.0.1",
            remote_port=10000,
            remote_kv_lease_duration=d._kv_lease_duration,
            remote_num_prompt_tokens=513,
            remote_num_cached_tokens=512,
            remote_tp_size=1,
            remote_dcp_size=1,
            remote_pcp_size=1,
        )
        new = request("new", 1 if case in ("local_hit", "full_budget") else 2, params)
        if case != "no_ticket":
            new.kv_transfer_params["encoder_ticket"] = Ticket(0, "aa" * TAG_BYTES, 513).encode(
                params, new.prompt_token_ids
            )
        if case == "full_budget":
            sched.max_num_scheduled_tokens = decode_width
        sched.add_request(new)
        assert sched.collect_dp_state() == (0, 1)
        step = sched.schedule()
        assert step.num_scheduled_tokens == {"active": decode_width}
        sched.update_from_output(step, create_model_runner_output([active]))
        if case in ("local_hit", "full_budget"):
            assert not step.kv_connector_metadata.requests
            sched.max_num_scheduled_tokens = 1024
        else:
            meta = step.kv_connector_metadata.requests["new"]
            assert meta.num_external_tokens == 512
            assert (meta.encoder_ticket is not None) == (case != "no_ticket")
            assert new.status == RequestStatus.WAITING_FOR_REMOTE_KVS
            assert sched.collect_dp_state() == (0, 1)
            pending = sched.schedule()
            assert pending.num_scheduled_tokens == {"active": decode_width}
            assert not pending.kv_connector_metadata.requests
            sched.update_from_output(pending, create_model_runner_output([active], finished_recving={"new"}))
        assert sched.collect_dp_state() == (1, 1)
        replay = sched.schedule()
        assert replay.num_scheduled_tokens == {"new": 129}
        assert new.replay_start == 384
        sched.update_from_output(replay, create_model_runner_output([new]))
        assert sched.schedule().num_scheduled_tokens == {"active": decode_width, "new": decode_width}
    finally:
        sched.shutdown()


@pytest.mark.parametrize("joint", [False, True])
def test_cache_only_admission_retries_after_empty_step_ack(monkeypatch, joint):
    """A single P slot must limit same-step admission and progress on an idle ACK."""
    scheduler, config, size, feedback = _flash_scheduler(
        monkeypatch, DeepseekV41CacheOnlyScheduler, "kv_producer", joint, True
    )
    p = scheduler.connector.connector_scheduler
    p._sending_thread = MagicMock()
    p._sending_thread.get_and_clear_finished_requests.return_value = set()
    requests = {}
    for i, key in enumerate(("first", "second")):
        req = Request(
            request_id=key,
            prompt_token_ids=[1 + i] * 385,
            pooling_params=None,
            sampling_params=SamplingParams(max_tokens=1, extra_args={"kv_transfer_params": {"do_remote_decode": True}}),
            block_hasher=get_request_block_hasher(size, sha256, config.num_hash_lookahead_tokens),
        )
        if not joint:
            scheduler.add_request(req)
        requests[key] = req
    for key in requests:
        if joint:
            # Proxy sends the next request only after the previous ACK,
            # including when Core is advancing empty scheduler steps.
            feedback.reset_mock()
            scheduler.add_request(requests[key])
            feedback.register.assert_called_once()
        step = scheduler.schedule()
        assert step.num_scheduled_tokens == {key: 385}
        assert set(step.kv_connector_metadata.encoder_exports) == {key}
        result = create_model_runner_output([requests[key]])
        result.sampled_token_ids = [[]]
        scheduler.update_from_output(step, result)
        assert key in p._reqs_need_send and not p._available
        idle = scheduler.schedule()
        assert not idle.num_scheduled_tokens
        idle_result = ModelRunnerOutput.with_kv_conn_output_only(KVConnectorOutput())
        scheduler.update_from_output(idle, idle_result)
        assert not p._available and key in p._reqs_need_send
        feedback.release.assert_not_called()
        idle = scheduler.schedule()
        assert not idle.num_scheduled_tokens
        p._sending_thread.get_and_clear_finished_requests.return_value = {key}
        scheduler.update_from_output(idle, idle_result)
        p._sending_thread.get_and_clear_finished_requests.return_value = set()
        assert idle_result.kv_connector_output is None
        assert p._available == [0] and key not in scheduler.requests
        if joint:
            feedback.release.assert_called_once_with(key, "finished_sending")
        else:
            feedback.release.assert_not_called()
    assert not p._wait_since and not p._reserved


@pytest.mark.parametrize("block_size", [128, 64])
@pytest.mark.parametrize("kv_connector", list(CONNECTOR_CLASSES))
@pytest.mark.parametrize("speculative_method", [None, "mtp", "dspark"])
def test_prefill_truncation_precedes_local_prefix_lookup(speculative_method, kv_connector, block_size, monkeypatch):
    monkeypatch.setattr(KVConnectorFactory, "_registry", KVConnectorFactory._registry.copy())
    if kv_connector not in KVConnectorFactory._registry:
        KVConnectorFactory.register_connector(
            kv_connector,
            "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.connector",
            CONNECTOR_CLASSES[kv_connector],
        )
    config = create_vllm_config(
        max_num_batched_tokens=2 * block_size,
        block_size=block_size,
        speculative_method=speculative_method,
        num_speculative_tokens=NUM_SPECULATIVE_TOKENS,
        kv_transfer_config=KVTransferConfig(kv_connector=kv_connector, kv_role="kv_producer"),
    )
    config.model_config.hf_config.compress_ratios = [1, 2]
    config.scheduler_config.disable_hybrid_kv_cache_manager = False
    full = AscendMLAAttentionSpec(block_size=block_size, num_kv_heads=1, head_size=8, dtype=torch.bfloat16)
    swa = AscendSlidingWindowMLASpec(
        block_size=block_size, num_kv_heads=1, head_size=8, dtype=torch.bfloat16, sliding_window=block_size
    )
    ring = CircularBufferSpec(
        block_size=RING_BLOCK_SIZE, num_kv_heads=1, head_size=16, head_size_v=0, dtype=torch.float32
    )
    plan = KVCacheConfig(
        num_blocks=128,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(["full"], full),
            KVCacheGroupSpec(["state"], ring),
            KVCacheGroupSpec(["swa"], swa, is_eagle_group=speculative_method is not None),
        ],
    )
    plan.kv_transfer_config = config.kv_transfer_config
    config.cache_config.num_gpu_blocks = plan.num_blocks
    register_all_kvcache_specs(None)
    init_none_hash(sha256)
    resolved_block_size, hash_size = resolve_kv_cache_block_sizes(plan, config)
    # Match EngineCore initialization because the connector reads the cache config.
    plan.hash_block_size = hash_size
    scheduler = Scheduler(
        config, plan, StructuredOutputManager(config), block_size=resolved_block_size, hash_block_size=hash_size
    )
    # The producer scheduler normally starts its metadata thread when workers
    # register; this regression exercises scheduling only, so stub the thread.
    scheduler.connector.connector_scheduler._sending_thread = MagicMock(get_and_clear_finished_requests=lambda: set())

    def run(req_id, length):
        request = Request(
            request_id=req_id,
            prompt_token_ids=list(range(length)),
            pooling_params=None,
            sampling_params=SamplingParams(max_tokens=1, extra_args={"kv_transfer_params": {"do_remote_decode": True}}),
            block_hasher=get_request_block_hasher(hash_size, sha256, config.num_hash_lookahead_tokens),
        )
        scheduler.add_request(request)
        starts = []
        for _ in range(12):
            output = scheduler.schedule()
            scheduled = output.num_scheduled_tokens.get(req_id, 0)
            if scheduled:
                starts.append(request.num_computed_tokens - scheduled)
            result = create_model_runner_output([request] if scheduled else [])
            if scheduled and request.num_computed_tokens < request.num_prompt_tokens:
                result.sampled_token_ids = [[]]
            scheduler.update_from_output(output, result)
            if request.is_finished():
                # Remote transport completion is downstream of the failing lookup.
                output = scheduler.schedule()
                result = create_model_runner_output([])
                result.kv_connector_output = KVConnectorOutput(finished_sending={req_id})
                scheduler.update_from_output(output, result)
                scheduler.schedule()
                break
        assert request.is_finished()
        assert request.num_prompt_tokens == length - 1
        assert_scheduler_empty(scheduler)
        return starts

    def expected_first_start(raw_length):
        # One token truncated by the producer, one reserved by the
        # always-recomputed last token, then floored to the block boundary.
        return (raw_length - 2) // block_size * block_size

    run("warm", WARM_PREFIX_BLOCKS * block_size + 1)
    starts = run("hit", HIT_BOUNDARY_BLOCKS * block_size + 1)
    assert starts[0] == expected_first_start(HIT_BOUNDARY_BLOCKS * block_size + 1)
    assert run("shorter", HIT_BOUNDARY_BLOCKS * block_size)[0] == expected_first_start(HIT_BOUNDARY_BLOCKS * block_size)
    assert run("longer", HIT_BOUNDARY_BLOCKS * block_size + 2)[0] == expected_first_start(
        HIT_BOUNDARY_BLOCKS * block_size + 2
    )
