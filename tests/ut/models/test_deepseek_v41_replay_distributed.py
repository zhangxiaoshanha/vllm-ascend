# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Exercise replay coordination with real DP/PCP collectives on four CPUs."""

from dataclasses import dataclass
from datetime import timedelta
from importlib import import_module
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

PCP_SIZE = 2
DP_SIZE = 2
LOCAL_WIDTH = 4
WINDOW = 2


@dataclass
class ReplayBatch:
    num_reqs: int
    num_tokens: int
    num_tokens_after_padding: int
    num_scheduled_tokens: np.ndarray
    num_computed_tokens_np: np.ndarray
    query_start_loc_np: np.ndarray
    query_start_loc: torch.Tensor
    input_ids: torch.Tensor
    positions: torch.Tensor
    seq_lens_np: np.ndarray
    is_prefilling_np: np.ndarray
    idx_mapping_np: np.ndarray
    max_query_len: int
    is_dummy: bool = False


class PCPGroup:
    world_size = PCP_SIZE

    def __init__(self, group, rank):
        self.group = group
        self.rank_in_group = rank

    def all_gather(self, tensor, dim=0):
        outputs = [torch.empty_like(tensor) for _ in range(PCP_SIZE)]
        dist.all_gather(outputs, tensor, group=self.group)
        return torch.cat(outputs, dim=dim)


def _distributed_replay_worker(rank, init_method):
    # Spawned ranks start outside pytest and need the same CPU dependency setup.
    import_module("tests.ut.conftest")

    from vllm.config import CUDAGraphMode

    from vllm_ascend.models.deepseek_v41 import decoder_replay_state as replay_mod
    from vllm_ascend.models.deepseek_v41.decoder_replay_layers import AscendDecoderReplayLayers
    from vllm_ascend.worker.v2.pcp_manager import AscendPCPAttentionContext

    dist.init_process_group(
        "gloo",
        init_method=init_method,
        rank=rank,
        world_size=DP_SIZE * PCP_SIZE,
        timeout=timedelta(seconds=30),
    )
    dp_rank, pcp_rank = divmod(rank, PCP_SIZE)
    pcp_groups = [dist.new_group([d * PCP_SIZE + p for p in range(PCP_SIZE)]) for d in range(DP_SIZE)]
    dp_groups = [dist.new_group([d * PCP_SIZE + p for d in range(DP_SIZE)]) for p in range(PCP_SIZE)]
    pcp = PCPGroup(pcp_groups[dp_rank], pcp_rank)
    dp = SimpleNamespace(cpu_group=dp_groups[pcp_rank], rank_in_group=dp_rank)
    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(replay_mod, "get_dp_group", lambda: dp)
            patch.setattr(replay_mod, "get_pcp_group", lambda: pcp)
            patch.setattr(replay_mod, "should_skip_allreduce_across_dp_group", lambda _: False)
            patch.setattr(replay_mod, "should_skip_dp_coordination", lambda: False)
            patch.setattr(replay_mod, "get_mrv2_in_profile_run", lambda: False)
            config = SimpleNamespace(
                scheduler_config=SimpleNamespace(max_num_seqs=1, max_num_batched_tokens=16),
                parallel_config=SimpleNamespace(
                    tensor_parallel_size=1,
                    prefill_context_parallel_size=PCP_SIZE,
                    data_parallel_size=DP_SIZE,
                ),
            )
            layers = AscendDecoderReplayLayers(WINDOW, lambda *states: states, [])
            state = replay_mod.DecoderReplayState(config, layers, torch.device("cpu"))
            state.slots = torch.empty(1, 16, dtype=torch.int64)

            def gather(inputs, **kwargs):
                # Only replace the device kernel. Decisions, counts, ownership
                # restoration and collectives run through the production code.
                offsets = inputs.batch.query_start_loc_np
                dropped = np.diff(state.dropped_before.np[: offsets.size])
                rows = np.concatenate(
                    [np.arange(start + drop, end) for start, end, drop in zip(offsets, offsets[1:], dropped)]
                )
                state.rows[: rows.size] = torch.from_numpy(rows)

            patch.setattr(state, "_gather", gather)
            patch.setattr(state, "_build_metadata", lambda *args: {})
            for scenario in ("both-trim", "decode-peer", "idle-peer", "no-trim", "capped-uneven-prefix"):
                compact = scenario != "no-trim" and (dp_rank == 0 or scenario == "both-trim")
                idle = dp_rank == 1 and scenario == "idle-peer"
                uneven_prefix = compact and scenario == "capped-uneven-prefix"
                layers.window = LOCAL_WIDTH + 1 if uneven_prefix else WINDOW
                cached = 8 if uneven_prefix else 0
                actual = LOCAL_WIDTH if compact else (1 if pcp_rank == 0 and not idle else 0)
                start = pcp_rank * LOCAL_WIDTH
                segments = [(start, start + actual)]
                if uneven_prefix:
                    # Seven scheduled tokens split into four chunks of up to
                    # two. Rank 0 owns the outer chunks; rank 1 owns the middle.
                    segments = [(0, 2), (6, 7)] if pcp_rank == 0 else [(2, 4), (4, 6)]
                num_reqs = len(segments)
                lengths = np.array([end - start for start, end in segments], dtype=np.int32)
                actual = int(lengths.sum())
                offsets = np.insert(lengths.cumsum(dtype=np.int32), 0, 0)
                local_indices = torch.cat([torch.arange(start, end) for start, end in segments])
                slots = torch.arange(PCP_SIZE * LOCAL_WIDTH).reshape(1, -1)
                batch = ReplayBatch(
                    num_reqs=num_reqs,
                    num_tokens=actual,
                    num_tokens_after_padding=LOCAL_WIDTH,
                    num_scheduled_tokens=lengths,
                    num_computed_tokens_np=np.array([cached + start for start, _ in segments]),
                    query_start_loc_np=offsets,
                    query_start_loc=torch.from_numpy(offsets),
                    input_ids=torch.arange(LOCAL_WIDTH),
                    positions=torch.nn.functional.pad(local_indices + cached, (0, LOCAL_WIDTH - actual)),
                    seq_lens_np=np.array([cached + end for _, end in segments]),
                    is_prefilling_np=np.full(num_reqs, compact),
                    idx_mapping_np=np.zeros(num_reqs, dtype=np.int32),
                    max_query_len=int(lengths.max()),
                    is_dummy=idle,
                )
                global_tokens = 7 if uneven_prefix else (8 if compact else 1)
                global_batch = ReplayBatch(
                    num_reqs=1,
                    num_tokens=global_tokens,
                    num_tokens_after_padding=8,
                    num_scheduled_tokens=np.array([global_tokens]),
                    num_computed_tokens_np=np.array([cached]),
                    query_start_loc_np=np.array([0, global_tokens], dtype=np.int32),
                    query_start_loc=torch.tensor([0, global_tokens], dtype=torch.int32),
                    input_ids=torch.arange(global_tokens),
                    positions=torch.arange(cached, cached + global_tokens),
                    seq_lens_np=np.array([cached + global_tokens]),
                    is_prefilling_np=np.array([compact]),
                    idx_mapping_np=np.array([0]),
                    max_query_len=global_tokens,
                )
                context = AscendPCPAttentionContext(
                    global_batch=global_batch,
                    global_block_tables=(),
                    global_slot_mappings=slots,
                    hidden_restore_idx=torch.empty(0, dtype=torch.int64),
                    local_token_indices=local_indices,
                    local_num_tokens=LOCAL_WIDTH,
                )
                state.prepare(
                    replay_mod.DecoderReplayInputs(
                        batch, (), slots, [], torch.zeros(num_reqs, dtype=torch.int32), context
                    ),
                    CUDAGraphMode.NONE,
                )
                expected_counts = [WINDOW, WINDOW if scenario == "both-trim" else LOCAL_WIDTH]
                if scenario == "capped-uneven-prefix":
                    expected_counts = [LOCAL_WIDTH, LOCAL_WIDTH]
                if scenario == "no-trim":
                    assert layers.context_factory is None
                    assert layers.rows is None
                    dist.monitored_barrier(timeout=timedelta(seconds=30))
                    continue
                assert state.dp_tokens.tolist() == expected_counts
                assert layers.context_factory is not None
                values = batch.positions.clone()
                if compact:
                    expected_local_rows = (1, LOCAL_WIDTH) if uneven_prefix else (0, WINDOW)
                    replay_context = state.replay_pcp_context
                    assert replay_context is not None
                    assert layers.rows.numel() == expected_local_rows[pcp_rank]
                    assert replay_context.local_num_tokens == layers.num_padded_rows == expected_counts[dp_rank]
                    assert replay_context.hidden_restore_idx.numel() == layers.window
                    padded = torch.full((replay_context.local_num_tokens,), -1, dtype=torch.int64)
                    padded[: state.num_actual_tokens] = values.index_select(0, layers.rows)
                    restored = pcp.all_gather(padded)[replay_context.hidden_restore_idx]
                    assert restored.tolist() == global_batch.positions[-layers.window :].tolist()
                    values = padded
                else:
                    assert layers.rows is None
                    assert state.replay_pcp_context is None
                # Exercise the DP-then-PCP gather order used by AllGather MoE.
                width = max(expected_counts)
                padded = torch.nn.functional.pad(values, (0, width - values.numel()))
                dp_outputs = [torch.empty_like(padded) for _ in range(DP_SIZE)]
                dist.all_gather(dp_outputs, padded, group=dp.cpu_group)
                gathered = pcp.all_gather(torch.cat(dp_outputs))
                assert gathered.numel() == width * DP_SIZE * PCP_SIZE
                dist.monitored_barrier(timeout=timedelta(seconds=30))
        # Reuse the same four Gloo workers as a single DP group without PCP.
        from vllm.distributed.kv_transfer import kv_transfer_state
        from vllm.v1.worker.gpu.kv_connector import ActiveKVConnector

        from vllm_ascend.models.deepseek_v41 import encoder_stage

        with pytest.MonkeyPatch.context() as patch:
            world = SimpleNamespace(cpu_group=dist.group.WORLD, rank_in_group=rank)
            patch.setattr(encoder_stage, "get_dp_group", lambda: world)
            patch.setattr(encoder_stage, "should_skip_dp_coordination", lambda: False)
            for owner in (None, 0, 3, None):
                active, counts = encoder_stage.coordinate_width(dist.get_world_size(), rank == owner, rank + 1)
                assert active == (owner is not None)
                assert counts.tolist() == [1, 2, 3, 4]

            # Reproduce Core's runtime _dummy_run. Merely calling coordinate_width
            # on every rank misses an early exit when the connector is disabled.
            patch.setattr(kv_transfer_state, "_KV_CONNECTOR_AGENT", None)
            connector = ActiveKVConnector.__new__(ActiveKVConnector)
            pool = SimpleNamespace(
                ready={}, remote_ids={0: "p"}, retire=lambda slots: None, plan_restore=lambda *args: []
            )
            connector.kv_connector = SimpleNamespace(connector_worker=SimpleNamespace(encoder_pool=pool))
            config.parallel_config.data_parallel_size = dist.get_world_size()
            stage = encoder_stage.EncoderStage(SimpleNamespace(_encoder_only_prefill=False), config)
            patch.setattr(encoder_stage, "get_mrv2_in_profile_run", lambda: False)
            patch.setattr(stage, "_early_metadata", lambda *args: {})
            for mode in (CUDAGraphMode.PIECEWISE, CUDAGraphMode.NONE, CUDAGraphMode.FULL):
                for owner in (None, 0, 3):
                    idle = rank not in (0, owner)
                    connector.set_disabled(idle)
                    assert encoder_stage.has_kv_transfer_group() != idle
                    batch = SimpleNamespace(
                        is_dummy=idle,
                        num_tokens_after_padding=192,
                        num_tokens=184,
                        num_reqs=1,
                        positions=torch.arange(192),
                        query_start_loc_np=np.array([0, 184]),
                        req_ids=["new"],
                        num_scheduled_tokens=np.array([184]),
                        is_prefilling_np=[True],
                        idx_mapping_np=[0],
                        prefill_len_np=[43000],
                        num_computed_prefill_tokens_np=[42816],
                        num_draft_tokens_per_req=None,
                    )
                    pool.block = 64
                    pool.ready = {"new": (0, 43000)} if rank == owner and mode != CUDAGraphMode.FULL else {}
                    stage.prepare(batch, mode, (), None, [], None, np.array([42816]))
                    if owner is None or mode == CUDAGraphMode.FULL:
                        assert stage.step is None
                    else:
                        expected = [192] * dist.get_world_size()
                        expected[owner] = 1
                        assert stage.step.counts.tolist() == expected
                        assert stage.step.dummy == (rank == owner)
                        assert bool(stage.step.slots) == (rank == owner)
                    stage.finish()
                    assert stage.step is None
                    dist.monitored_barrier(timeout=timedelta(seconds=30))
            # Only a unanimous vote can remove the first 20 MoEs. Exercise
            # idle peers and a peer needing normal replay on real Gloo ranks.
            stage.separate_tail = True
            for miss in (False, True, False):
                batch.is_dummy = rank in (1, 2)
                connector.set_disabled(batch.is_dummy)
                selected = rank == 0 or (rank == 3 and not miss)
                pool.ready = {"new": (0, 43000)} if selected else {}
                stage.prepare(batch, CUDAGraphMode.PIECEWISE, (), None, [], None, np.array([42816]))
                assert stage.step.tail_only == (not miss)
                if miss:
                    assert stage.step.counts.tolist() == [1, 192, 192, 192]
                else:
                    assert stage.step.metadata is None and not stage.step.early.numel()
                    if batch.is_dummy:
                        h = torch.ones(192, 1)
                        m = torch.ones_like(h)
                        stage.run(h, m, batch.positions, batch.positions, [], torch.empty(0), h, m)
                        assert not h.any() and not m.any()
                stage.finish()
                dist.monitored_barrier(timeout=timedelta(seconds=30))
            stage.separate_tail = False
            # Every active and idle peer must have the same forward ordinal.
            ordinals = [None] * dist.get_world_size()
            dist.all_gather_object(ordinals, stage._batch_step)
            assert ordinals == [12] * dist.get_world_size()
            # A split handoff stays pinned while a peer runs an idle
            # forward with its connector disabled between chunks.
            from collections import Counter

            pool.stats = Counter()
            pool.plan_restore = lambda *args, **kwargs: []
            for broken in (False, True):
                for begin, size in ((0, 100), (100, 84)):
                    batch.is_dummy = rank != 0 and (rank != 1 or not begin)
                    connector.set_disabled(batch.is_dummy)
                    batch.num_tokens = size
                    batch.query_start_loc_np = np.array([0, size])
                    batch.num_scheduled_tokens = np.array([size])
                    batch.num_computed_prefill_tokens_np = [42816 + begin + int(bool(begin and broken))]
                    if rank == 0 and not begin:
                        stage.admitted_blocks["new"] = ()
                        pool.ready["new"] = 0, 43000
                    if broken and begin:
                        with pytest.raises(RuntimeError, match="Flash"):
                            stage.prepare(batch, CUDAGraphMode.PIECEWISE, (), None, [], None, np.array([42816]))
                        stage.finish(failed=True)
                    else:
                        stage.prepare(batch, CUDAGraphMode.PIECEWISE, (), None, [], None, np.array([42816]))
                        assert stage.step.counts.tolist() == [1, 192, 192, 192]
                        stage.finish()
                assert not stage.continuations
                dist.monitored_barrier(timeout=timedelta(seconds=30))
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="The replay test requires Gloo collectives")
def test_pcp_dp_replay_collectives(tmp_path):
    mp.spawn(
        _distributed_replay_worker,
        args=((tmp_path / "rendezvous").as_uri(),),
        nprocs=DP_SIZE * PCP_SIZE,
    )
