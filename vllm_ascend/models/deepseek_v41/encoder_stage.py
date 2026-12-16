# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MRV2 request-level continuation at the Flash L19/L20 boundary."""

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace

import numpy as np
import torch
import torch.distributed as dist
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import CUDAGraphMode, set_current_vllm_config
from vllm.distributed import get_dp_group
from vllm.distributed.kv_transfer import get_kv_transfer_group, has_kv_transfer_group
from vllm.forward_context import get_forward_context, is_forward_context_available, set_forward_context
from vllm.logger import logger
from vllm.utils.torch_utils import direct_register_custom_op
from vllm.v1.worker.dp_utils import should_skip_dp_coordination

from vllm_ascend.ascend_forward_context import get_mc2_mask, get_mrv2_in_profile_run
from vllm_ascend.attention.utils import apply_prefill_as_decode_mask
from vllm_ascend.worker.v2.attn_utils import build_attn_metadata
from vllm_ascend.worker.v2.model_states.default import ReplayAttnMetadata

from .encoder_handoff import CUT, EncoderPool, replay_rows


@dataclass
class EncoderStep:
    pool: EncoderPool | None
    slots: dict[int, int]
    early: torch.Tensor
    offsets: np.ndarray
    counts: torch.Tensor | None
    metadata: dict | None = None
    dummy: bool = False

    def merge(self, hidden, mix, output, mix_out):
        # Only L0-L19 are compacted. Put every row back at its original
        # scheduler index before any L20 consumer (including replay and DSpark).
        # Every scheduled row is filled exactly once by the two disjoint
        # sets below. Only graph padding needs initialization.
        end = int(self.offsets[-1])
        output[end:].zero_()
        mix_out[end:].zero_()
        if self.early.numel() and not self.dummy:
            output.index_copy_(0, self.early, hidden)
            mix_out.index_copy_(0, self.early, mix)
        assert self.pool is not None
        for row, slot in self.slots.items():
            begin, end = self.offsets[row : row + 2]
            count = int(end - begin)
            output[begin:end].copy_(self.pool.views["states"][slot, :count])
            mix_out[begin:end].copy_(self.pool.views["mix"][slot, :count])


def coordinate_width(dp_size, chosen, early_width):
    """Match MRV2's DP dispatch decision, including local-only MC2 execution."""
    if dp_size == 1:
        return bool(chosen), None
    if should_skip_dp_coordination():
        # Passing None would let set_forward_context start a new collective
        # on a single rank while other ranks may already be replaying FULL.
        return bool(chosen), torch.full((dp_size,), early_width, dtype=torch.int32)
    group = get_dp_group()
    info = torch.zeros((2, dp_size), dtype=torch.int32)
    info[0, group.rank_in_group] = int(bool(chosen))
    info[1, group.rank_in_group] = early_width
    dist.all_reduce(info, group=group.cpu_group)
    return bool(info[0].any()), info[1]


def make_step(batch, slots, pool, counts, dp_size):
    device = batch.positions.device
    offsets = batch.query_start_loc_np
    if not slots:
        # Only the cross-rank counts change on an untrimmed peer.
        return EncoderStep(pool, slots, batch.positions[:0], offsets, counts)
    if len(offsets) > batch.num_reqs + 1:
        offsets = offsets[: batch.num_reqs + 1]
    retained = []
    for row in range(batch.num_reqs):
        if row not in slots:
            retained.extend(range(offsets[row], offsets[row + 1]))
    dummy = bool(slots) and not retained and dp_size > 1
    # One masked, non-writing query keeps empty EP ranks in the collectives.
    early = torch.tensor([0] if dummy else retained, dtype=torch.long, device="cpu").to(device, non_blocking=True)
    return EncoderStep(pool, slots, early, offsets, counts, dummy=dummy)


def select_slots(batch, pool, replay, keeps_rows):
    selected = {}
    for row, key in enumerate(batch.req_ids[: batch.num_reqs]):
        if key not in pool.ready:
            continue
        slot, length = pool.ready[key]
        start = length - replay_rows(length, pool.block)
        if not batch.is_prefilling_np[row] or batch.prefill_len_np[row] != length:
            reason = "stale"
        elif keeps_rows[batch.idx_mapping_np[row]]:
            reason = "prompt_scores"
        elif not (batch.num_computed_prefill_tokens_np[row] == replay[row] == start):
            reason = "floor"
        elif batch.query_start_loc_np[row + 1] - batch.query_start_loc_np[row] != length - start:
            reason = "split"
        elif (
            batch.num_tokens != batch.query_start_loc_np[batch.num_reqs]
            or getattr(batch, "num_admitted_draft_tokens", None) is not None
            or (batch.num_draft_tokens_per_req is not None and batch.num_draft_tokens_per_req[row] != 0)
        ):
            reason = "draft_layout"
        else:
            selected[row] = slot
            continue
        pool.cancel(key, reason)
        logger.debug("Flash fallback request=%s reason=%s", key, reason)
    return selected


class EncoderStage:
    def __init__(self, model, config):
        self.model = model
        self.config = config
        self.step: EncoderStep | None = None
        self.export = None
        self.early_groups = None
        self.admitted_blocks: dict[str, tuple[list[int], ...]] = {}
        self.keeps_rows = np.zeros(config.scheduler_config.max_num_seqs, dtype=np.bool_)

    def finish(self):
        if self.step is not None and self.step.slots:
            assert self.step.pool is not None
            self.step.pool.retire(list(self.step.slots.values()))
        self.step = None
        self.export = None
        self.admitted_blocks.clear()

    def capture(self, hidden, mix):
        if self.export is not None:
            pool, batch, tables = self.export
            meta = get_kv_transfer_group()._get_connector_metadata()
            pool.capture_batch(meta.encoder_exports, batch, tables, hidden, mix)

    def prepare(self, batch, mode, tables, slots, groups, cache_config, replay):
        if get_mrv2_in_profile_run():
            return
        # Core disables the connector during runtime idle DP forwards. Such
        # ranks still dispatch MoE and must join the same width collective.
        pool = get_kv_transfer_group().connector_worker.encoder_pool if has_kv_transfer_group() else None
        if self.model._encoder_only_prefill:
            if pool is not None and not batch.is_dummy:
                self.export = pool, batch, tables
            return
        if mode == CUDAGraphMode.FULL:
            # A one-token chunk may have been admitted as a decode.
            if not batch.is_dummy and pool is not None and pool.ready:
                for key in batch.req_ids[: batch.num_reqs]:
                    pool.cancel(key, "full")
            return
        chosen = {}
        copies = []
        if not batch.is_dummy and pool is not None and pool.ready:
            for row, slot in select_slots(batch, pool, replay, self.keeps_rows).items():
                key = batch.req_ids[row]
                plan = pool.plan_restore(slot, int(batch.prefill_len_np[row]), self.admitted_blocks.get(key))
                if plan is None:
                    pool.cancel(key, "invalid_destination")
                    logger.debug("Flash fallback request=%s reason=invalid_destination", key)
                    continue
                chosen[row] = slot
                copies.extend(plan)
        dp_size = self.config.parallel_config.data_parallel_size
        early_width = batch.num_tokens_after_padding
        if chosen:
            early_width = max(1, batch.num_tokens - sum(int(batch.num_scheduled_tokens[i]) for i in chosen))
        active, counts = coordinate_width(dp_size, chosen, early_width)
        if not active:
            return

        step = self.step = make_step(batch, chosen, pool, counts, dp_size)
        if not chosen:
            return
        assert pool is not None
        logger.debug(
            "Flash selected %d/%d requests for L20, early rows=%d, original rows=%d, padded rows=%d",
            len(chosen),
            batch.num_reqs,
            0 if step.dummy else step.early.numel(),
            batch.num_tokens,
            batch.num_tokens_after_padding,
        )
        for row in chosen:
            pool.ready.pop(batch.req_ids[row])
        if step.early.numel():
            step.metadata = self._early_metadata(batch, tables, slots, groups, cache_config, replay, step)
        for dst, src in copies:
            dst.copy_(src)

    def _early_metadata(self, batch, tables, slots, groups, cache_config, replay, step):
        # The two calls must not reuse builder-owned SMLA or C2 workspaces.
        device = slots.device
        if self.early_groups is None:
            self.early_groups = []
            with set_current_vllm_config(self.config):
                for group_list in groups:
                    clones = []
                    for group in group_list:
                        builder = group.backend.get_builder_cls()(
                            group.kv_cache_spec, group.layer_names, self.config, device
                        )
                        if hasattr(builder, "prepare_source_rope"):
                            builder.prepare_source_rope()
                        clones.append(replace(group, metadata_builders=[builder]))
                    self.early_groups.append(clones)

        if step.dummy:
            lens = seq_np = np.ones(1, np.int32)
            seq = batch.seq_lens.new_ones(1)
            positions = batch.positions.new_zeros(1)
            mappings = slots.new_full((slots.shape[0], 1), -1)
            early_tables = tuple(torch.zeros_like(t[:1]) for t in tables)
            flags = torch.zeros(1, dtype=torch.bool)
            extra = None
        else:
            retained = [i for i in range(batch.num_reqs) if i not in step.slots]
            index = torch.tensor(retained, device="cpu").to(device, non_blocking=True)
            lens = batch.num_scheduled_tokens[retained]
            seq_np = batch.seq_lens_np[retained]
            seq = batch.seq_lens.index_select(0, index)
            positions = batch.positions.index_select(0, step.early)
            mappings = slots.index_select(1, step.early)
            early_tables = tuple(t.index_select(0, index) for t in tables)
            flags = torch.from_numpy(
                apply_prefill_as_decode_mask(batch.is_prefilling_np, batch.prefill_runs_as_decode_np)[retained]
            )
            floor = replay[retained]
            extra = ReplayAttnMetadata(torch.from_numpy(floor).to(device, non_blocking=True)) if floor.any() else None
        offsets = torch.zeros(len(lens) + 1, dtype=torch.int32)
        np.cumsum(lens, out=offsets.numpy()[1:])
        return build_attn_metadata(
            attn_groups=self.early_groups,
            num_reqs=len(lens),
            num_tokens=step.early.numel(),
            query_start_loc_gpu=offsets.to(device, non_blocking=True),
            query_start_loc_cpu=offsets,
            max_query_len=int(lens.max()),
            seq_lens=seq,
            seq_lens_np=seq_np,
            max_seq_len=self.config.model_config.max_model_len,
            block_tables=early_tables,
            slot_mappings=mappings,
            kv_cache_config=cache_config,
            parallel_config=self.config.parallel_config,
            positions=positions,
            attn_state=batch.attn_state,
            is_prefilling=flags,
            model_specific_attn_metadata=extra,
        )

    @contextmanager
    def early_context(self, step, width):
        outer = get_forward_context()
        padding = outer.is_padding
        if step.dummy:
            padding = torch.ones(1, device=step.early.device, dtype=torch.bool)
        elif step.slots and padding is not None:
            padding = padding.index_select(0, step.early)
        mask = get_mc2_mask()
        saved = mask.clone() if mask is not None else None
        try:
            with set_forward_context(
                step.metadata if step.slots else outer.attn_metadata,
                self.config,
                num_tokens=width,
                num_tokens_across_dp=step.counts,
                cudagraph_runtime_mode=CUDAGraphMode.NONE,
                slot_mapping=None if step.slots else outer.slot_mapping,
                is_padding=padding,
            ):
                context = get_forward_context()
                context.moe_layer_index = outer.moe_layer_index
                early_mask = context.additional_kwargs.get("mc2_mask")
                if early_mask is not None and padding is not None:
                    early_mask[:width].logical_and_(~padding[:width])
                yield
                outer.moe_layer_index = context.moe_layer_index
        finally:
            if saved is not None:
                mask.copy_(saved)

    def run(self, hidden, mix, positions, ids, lookups, mask, output, mix_out):
        from .model import run_backbone_layers

        step = self.step
        compact = step is not None and bool(step.slots)
        if compact:
            hidden, mix, positions, ids = (x.index_select(0, step.early) for x in (hidden, mix, positions, ids))
            if step.dummy:
                positions.zero_()
                ids.zero_()
            if mask.numel():
                mask = mask.index_select(0, step.early)
                lookups = [x.index_select(0, step.early) for x in lookups]
        if hidden.shape[0]:
            with self.early_context(step, hidden.shape[0]) if step is not None else nullcontext():
                # Reconstruct lookup ownership by checkpoint ID, including
                # configurations whose Engram layers are not sorted.
                by_layer = {}
                if mask.numel():
                    it = iter(lookups)
                    packed = getattr(self.model, "_engram_use_packed_wkv", False)
                    for index in self.model.local_engram_layer_ids:
                        by_layer[index] = (next(it), next(it)) if packed else next(it)
                hidden, mix, _ = run_backbone_layers(
                    self.model,
                    hidden,
                    mix,
                    positions,
                    ids,
                    by_layer,
                    mask,
                    start=0,
                    layer_end=CUT,
                    fusion_end=CUT,
                    aux_hidden_states=[],
                )
        elif is_forward_context_available():
            outer = get_forward_context()
            if outer.all_moe_layers:
                while outer.moe_layer_index < len(outer.all_moe_layers):
                    name = outer.all_moe_layers[outer.moe_layer_index]
                    if not any(f".layers.{i}." in f".{name}" for i in range(CUT)):
                        break
                    outer.moe_layer_index += 1
        if compact:
            step.merge(hidden, mix, output, mix_out)
            assert step.pool is not None
            for row, slot in step.slots.items():
                rows = int(step.offsets[row + 1] - step.offsets[row])
                step.pool.stats["resumed"] += 1
                step.pool.stats["rows"] += rows
                logger.debug("Flash resumed remote_request=%s rows=%d", step.pool.remote_ids.get(slot), rows)
        else:
            output.copy_(hidden)
            mix_out.copy_(mix)


@eager_break_during_capture
def encoder_stage(
    hidden: torch.Tensor,
    mix: torch.Tensor,
    positions: torch.Tensor,
    ids: torch.Tensor,
    lookups: list[torch.Tensor],
    mask: torch.Tensor,
    output: torch.Tensor,
    mix_out: torch.Tensor,
    layer_name: str,
) -> None:
    stage = get_forward_context().no_compile_layers[layer_name]
    stage.run(hidden, mix, positions, ids, lookups, mask, output, mix_out)


def _fake(*args, **kwargs):
    return None


direct_register_custom_op(
    op_name="dsv41_encoder_stage",
    op_func=encoder_stage,
    mutates_args=["output", "mix_out"],
    fake_impl=_fake,
    dispatch_key="PrivateUse1",
)
