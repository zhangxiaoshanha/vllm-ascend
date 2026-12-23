# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MRV2 request-level continuation at the Flash L19/L20 boundary."""

import json
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, replace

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
from vllm.v1.worker.gpu.model_states.interface import ModelSpecificAttnMetadata

from vllm_ascend.ascend_forward_context import get_mc2_mask, get_mrv2_in_profile_run
from vllm_ascend.attention.utils import apply_prefill_as_decode_mask
from vllm_ascend.ops.rope_dsv4 import get_cos_and_sin_dsa
from vllm_ascend.worker.v2.attn_utils import build_attn_metadata

from .encoder_handoff import CUT, EncoderPool, handoff_trace_enabled, replay_rows, trace_handoff


class _EarlyAttnMetadata(ModelSpecificAttnMetadata):
    """Keep compact RoPE rows live while the full batch prepares its decode buffers."""

    def __init__(self, positions: torch.Tensor, replay_start: torch.Tensor | None):
        # A one-row continuation can make both batches look like decode.
        # The full batch fills the global RoPE buffers before the first layer runs.
        self.rope = get_cos_and_sin_dsa(positions, use_cache=False)
        self.replay_start = replay_start

    def get_extra_common_attn_kwargs(self, kv_cache_group_id, num_reqs):
        return {} if self.replay_start is None else {"replay_start": self.replay_start[:num_reqs]}

    def get_extra_attn_kwargs(self, attn_metadata_builder, num_reqs):
        return {"rope_views": self.rope}


@dataclass
class EncoderContinuation:
    """A D slot pinned between consecutive chunks of the same remote prompt."""

    pool: EncoderPool
    slot: int
    length: int
    next_pos: int
    blocks: tuple[list[int], ...]


@dataclass
class EncoderStep:
    pool: EncoderPool | None
    slots: dict[int, int]
    early: torch.Tensor
    offsets: np.ndarray
    counts: torch.Tensor | None
    metadata: dict | None = None
    dummy: bool = False
    tail_only: bool = False
    # Only split requests need a nontrivial source interval or a longer lease.
    source_offsets: dict[int, int] = field(default_factory=dict)
    unfinished: set[int] = field(default_factory=set)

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
        self.load_boundary(output, mix_out)

    def load_boundary(self, output, mix_out):
        assert self.pool is not None
        for row, slot in self.slots.items():
            begin, end = self.offsets[row : row + 2]
            count = int(end - begin)
            first = self.source_offsets.get(row, 0)
            output[begin:end].copy_(self.pool.views["states"][slot, first : first + count])
            mix_out[begin:end].copy_(self.pool.views["mix"][slot, first : first + count])


def coordinate_width(dp_size, chosen, early_width, *, tail_eligible=False):
    """Match MRV2's DP dispatch decision, including local-only MC2 execution."""
    if dp_size == 1:
        return bool(chosen), None
    if should_skip_dp_coordination():
        # Passing None would let set_forward_context start a new collective
        # on a single rank while other ranks may already be replaying FULL.
        return bool(chosen), torch.full((dp_size,), early_width, dtype=torch.int32)
    group = get_dp_group()
    info = torch.zeros((2, dp_size), dtype=torch.int32)
    # Bit 0 indicates actual handoff work. Bit 1 permits bypassing L0-L19
    # on this rank, including a runtime-idle peer. Preserve every original
    # width for a veto so fallback keeps the normal EP padding on all ranks.
    info[0, group.rank_in_group] = int(bool(chosen)) | (int(tail_eligible) << 1)
    info[1, group.rank_in_group] = early_width
    dist.all_reduce(info, group=group.cpu_group)
    if early_width >= 0 and (info[1] < 0).any():
        raise RuntimeError("A DP peer rejected a discontinuous Flash encoder replay")
    active = bool((info[0] & 1).any())
    if active and bool((info[0] & 2).all()):
        return True, None
    return active, info[1]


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


def _valid_layout(batch, lens):
    # CPU draft widths can be estimates. Core preserves the total width of
    # the verification prefix and the exact boundaries of every prefill.
    if batch.query_start_loc_np[0] != 0 or batch.query_start_loc_np[batch.num_reqs] != batch.num_tokens:
        return False
    scheduled = batch.num_scheduled_tokens[: batch.num_reqs]
    if np.any(lens <= 0):
        return False
    if np.array_equal(lens, scheduled):
        return getattr(batch, "num_admitted_draft_tokens", None) is None
    drafts = batch.num_draft_tokens_per_req
    if drafts is None or batch.query_start_loc is None:
        return False
    drafts = drafts[: batch.num_reqs]
    if batch.num_draft_tokens == 0:
        return np.array_equal(lens, scheduled - drafts)
    n = np.count_nonzero(drafts)
    total = int(drafts.sum())
    return (
        n > 0
        and np.all(drafts[:n] > 0)
        and np.array_equal(lens[n:], scheduled[n:])
        and 0 < batch.num_draft_tokens < total
        and batch.num_tokens == scheduled.sum() - total + batch.num_draft_tokens
    )


def select_slots(batch, pool, replay, keeps_rows, continuations=None):
    selected = {}
    lens = np.diff(batch.query_start_loc_np[: batch.num_reqs + 1])
    layout_ok = _valid_layout(batch, lens)
    for row, key in enumerate(batch.req_ids[: batch.num_reqs]):
        cursor = continuations.get(key) if continuations else None
        if cursor is not None:
            slot, length = cursor.slot, cursor.length
        elif key in pool.ready:
            slot, length = pool.ready[key]
        else:
            continue
        start = length - replay_rows(length, pool.block)
        expected = cursor.next_pos if cursor is not None else start
        if not batch.is_prefilling_np[row] or batch.prefill_len_np[row] != length:
            reason = "stale"
        elif keeps_rows[batch.idx_mapping_np[row]]:
            reason = "prompt_scores"
        elif replay[row] != start or batch.num_computed_prefill_tokens_np[row] != expected:
            reason = "floor"
        elif not layout_ok or (batch.num_draft_tokens_per_req is not None and batch.num_draft_tokens_per_req[row] != 0):
            reason = "draft_layout"
        elif expected + lens[row] > length:
            reason = "overrun"
        else:
            selected[row] = slot
            continue
        if cursor is not None:
            # Once L0-L19 have been skipped, restarting in the middle would
            # read an unbuilt window. Normal preemption removes the cursor.
            raise RuntimeError(f"Discontinuous Flash encoder replay for {key}: {reason}")
        pool.cancel(key, reason)
        logger.debug("Flash fallback request=%s reason=%s", key, reason)
    return selected


class EncoderStage:
    def __init__(self, model, config, *, separate_tail=False):
        self.model = model
        self.separate_tail = separate_tail
        self.config = config
        self._batch_step = 0
        self.step: EncoderStep | None = None
        self.export = None
        self.early_groups = None
        self.admitted_blocks: dict[str, tuple[list[int], ...]] = {}
        self.continuations: dict[str, EncoderContinuation] = {}
        self.keeps_rows = np.zeros(config.scheduler_config.max_num_seqs, dtype=np.bool_)

    def remove_request(self, key: str):
        self.admitted_blocks.pop(key, None)
        cursor = self.continuations.pop(key, None)
        if cursor is not None:
            cursor.pool.stats["split_aborted"] += 1
            cursor.pool.retire([cursor.slot])

    def prepare_dispatch(self, batch_state, cached):
        """Mirror MRV2's page appends before dispatch, including a one-row tail."""
        if self.model._encoder_only_prefill:
            return False
        if self.continuations:
            for key, extra in zip(cached.req_ids, cached.new_block_ids, strict=True):
                cursor = self.continuations.get(key)
                if cursor is not None and extra is not None:
                    for pages, added in zip(cursor.blocks, extra, strict=True):
                        pages.extend(added)
        if not batch_state.decode_graph_eligible:
            return False
        # A one-token chunk over existing context looks like decode to
        # Core. Keep it on the mixed route before the cross-DP graph vote.
        if any(key in self.continuations for key in batch_state.req_ids):
            return True
        if self.admitted_blocks and has_kv_transfer_group():
            pool = get_kv_transfer_group().connector_worker.encoder_pool
            return pool is not None and any(key in pool.ready for key in batch_state.req_ids)
        return False

    def finish(self, *, failed=False):
        if self.step is not None and self.step.slots:
            assert self.step.pool is not None
            self.step.pool.retire([slot for row, slot in self.step.slots.items() if row not in self.step.unfinished])
        if failed:
            for key in list(self.continuations):
                self.remove_request(key)
        self.step = None
        self.export = None
        self.admitted_blocks.clear()

    def capture(self, hidden, mix):
        if self.export is not None:
            pool, batch, tables = self.export
            meta = get_kv_transfer_group()._get_connector_metadata()
            pool.capture_batch(meta.encoder_exports, batch, tables, hidden, mix)

    def _trace_batch(self, batch, mode, selected=0, tail_only=False):
        # Core executes one forward per live DP rank, including idle peers.
        # Count those forwards even while the trace marker is absent. This
        # keeps a shared ordinal without an extra per-step collective.
        self._batch_step += 1
        if handoff_trace_enabled():
            count = 0 if batch.is_dummy else batch.num_reqs
            prompts = int(np.count_nonzero(batch.is_prefilling_np[:count])) if count else 0
            logger.info(
                "P8BATCH %s",
                json.dumps(
                    dict(
                        step=self._batch_step,
                        dp=getattr(self.config.parallel_config, "data_parallel_index", 0),
                        dp_size=self.config.parallel_config.data_parallel_size,
                        separate=self.separate_tail,
                        mode=mode.name,
                        prefill=prompts,
                        decode=int(count - prompts),
                        selected=selected,
                        tail_only=bool(tail_only),
                        rows=int(batch.num_tokens) if count else 0,
                        idle=bool(batch.is_dummy),
                    ),
                    separators=(",", ":"),
                ),
            )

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
            self._trace_batch(batch, mode)
            # A one-token chunk may have been admitted as a decode.
            if (
                self.continuations
                and not batch.is_dummy
                and any(key in self.continuations for key in batch.req_ids[: batch.num_reqs])
            ):
                raise RuntimeError("An active Flash replay cannot enter a FULL graph")
            if not batch.is_dummy and pool is not None and pool.ready:
                for key in batch.req_ids[: batch.num_reqs]:
                    pool.cancel(key, "full")
            return
        dp_size = self.config.parallel_config.data_parallel_size
        chosen = {}
        copies = []
        if not batch.is_dummy and (self.continuations or (pool is not None and pool.ready)):
            try:
                chosen, copies = self._plan(batch, pool, replay)
            except RuntimeError:
                # Do not strand peers (including idle ranks) in their width
                # reduction if a pinned stream is no longer safe to continue.
                coordinate_width(dp_size, {}, -1)
                raise
        early_width = batch.num_tokens_after_padding
        if chosen:
            early_width = max(1, batch.num_tokens - sum(int(batch.num_scheduled_tokens[i]) for i in chosen))
        vote = self.separate_tail and (batch.is_dummy or len(chosen) == batch.num_reqs)
        active, counts = coordinate_width(dp_size, chosen, early_width, tail_eligible=vote)
        tail_only = active and vote and counts is None
        self._trace_batch(batch, mode, len(chosen), tail_only)
        if not active:
            return

        if tail_only:
            offsets = batch.query_start_loc_np[: batch.num_reqs + 1] if chosen else np.zeros(1, dtype=np.int32)
            step = EncoderStep(pool, chosen, batch.positions[:0], offsets, counts, tail_only=True)
        else:
            step = make_step(batch, chosen, pool, counts, dp_size)
        self.step = step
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
            key = batch.req_ids[row]
            cursor = self.continuations.get(key)
            length = int(batch.prefill_len_np[row])
            pos = int(batch.num_computed_prefill_tokens_np[row])
            end = pos + int(batch.num_scheduled_tokens[row])
            if cursor is None:
                pool.ready.pop(key)
            else:
                step.source_offsets[row] = pos - (length - replay_rows(length, pool.block))
            if end < length:
                if cursor is None:
                    blocks = tuple(list(pages) for pages in self.admitted_blocks[key])
                    self.continuations[key] = EncoderContinuation(pool, chosen[row], length, end, blocks)
                    pool.stats["split_started"] += 1
                else:
                    cursor.next_pos = end
                step.unfinished.add(row)
            elif cursor is not None:
                del self.continuations[key]
        if step.early.numel():
            step.metadata = self._early_metadata(batch, tables, slots, groups, cache_config, replay, step)
        for dst, src in copies:
            dst.copy_(src)

    def _plan(self, batch, pool, replay):
        if pool is None:
            raise RuntimeError("Lost Flash encoder pool during replay")
        chosen = {}
        copies = []
        for row, slot in select_slots(batch, pool, replay, self.keeps_rows, self.continuations).items():
            key = batch.req_ids[row]
            cursor = self.continuations.get(key)
            length = int(batch.prefill_len_np[row])
            end = int(batch.num_computed_prefill_tokens_np[row]) + int(batch.num_scheduled_tokens[row])
            if end < length and cursor is not None:
                chosen[row] = slot
                continue
            blocks = cursor.blocks if cursor is not None else self.admitted_blocks.get(key)
            if end < length:
                # Reject a mixed FULL configuration before skipping any row.
                compilation = getattr(self.config, "compilation_config", None)
                if getattr(compilation, "cudagraph_mode", None) == CUDAGraphMode.FULL:
                    pool.cancel(key, "full")
                    continue
                plan = pool.plan_restore(slot, length, blocks, through=end) if blocks is not None else None
            else:
                plan = pool.plan_restore(slot, length, blocks)
            if plan is None:
                if cursor is not None:
                    raise RuntimeError(f"Invalid final Flash cache allocation for {key}")
                pool.cancel(key, "invalid_destination")
                logger.debug("Flash fallback request=%s reason=invalid_destination", key)
                continue
            chosen[row] = slot
            if end == length:
                trace_handoff(
                    "D.restore", pool.remote_ids.get(slot, key), slot=slot, copies=len(plan), split=cursor is not None
                )
                copies.extend(plan)
        return chosen, copies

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
            replay_start = None
        else:
            retained = [i for i in range(batch.num_reqs) if i not in step.slots]
            index = torch.tensor(retained, device="cpu").to(device, non_blocking=True)
            lens = np.diff(step.offsets)[retained]
            seq_np = batch.seq_lens_np[retained]
            seq = batch.seq_lens.index_select(0, index)
            positions = batch.positions.index_select(0, step.early)
            mappings = slots.index_select(1, step.early)
            early_tables = tuple(t.index_select(0, index) for t in tables)
            flags = torch.from_numpy(
                apply_prefill_as_decode_mask(batch.is_prefilling_np, batch.prefill_runs_as_decode_np)[retained]
            )
            floor = replay[retained]
            replay_start = torch.from_numpy(floor).to(device, non_blocking=True) if floor.any() else None
        offsets = torch.zeros(len(lens) + 1, dtype=torch.int32)
        np.cumsum(lens, out=offsets.numpy()[1:])
        max_query_len = int(lens.max())
        if not step.dummy and int(batch.num_scheduled_tokens[: batch.num_reqs].sum()) != batch.num_tokens:
            # MRV2 balances the draft budget on CPU but redistributes it on
            # device. Keep both layouts, as in the original DSA metadata.
            # Verification rows form a prefix and are never removed.
            actual = batch.query_start_loc[: batch.num_reqs + 1]
            widths = (actual[1:] - actual[:-1]).index_select(0, index)
            offsets_gpu = torch.cat((actual[:1], widths.cumsum(0, dtype=actual.dtype)))
            max_query_len = max(max_query_len, int(batch.num_scheduled_tokens[retained].max()))
        else:
            offsets_gpu = offsets.to(device, non_blocking=True)
        return build_attn_metadata(
            attn_groups=self.early_groups,
            num_reqs=len(lens),
            num_tokens=step.early.numel(),
            query_start_loc_gpu=offsets_gpu,
            query_start_loc_cpu=offsets,
            max_query_len=max_query_len,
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
            model_specific_attn_metadata=_EarlyAttnMetadata(positions, replay_start),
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
        if step is not None and step.tail_only:
            # Keep the original L0 auxiliary output for DSpark. No early
            # attention metadata, gather, encoder or scatter on any peer.
            hidden = hidden[:0]
        elif compact:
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
        if step is not None and step.tail_only:
            if not step.slots:
                # Runtime-idle rank has no slot but still runs the latter MoEs.
                output.zero_()
                mix_out.zero_()
                return
            end = int(step.offsets[-1])
            output[end:].zero_()
            mix_out[end:].zero_()
            step.load_boundary(output, mix_out)
        elif compact:
            step.merge(hidden, mix, output, mix_out)
        else:
            output.copy_(hidden)
            mix_out.copy_(mix)
            return
        if compact:
            assert step.pool is not None
            for row, slot in step.slots.items():
                rows = int(step.offsets[row + 1] - step.offsets[row])
                step.pool.stats["chunks"] += 1
                step.pool.stats["rows"] += rows
                if row not in step.unfinished:
                    step.pool.stats["resumed"] += 1
                    if row in step.source_offsets:
                        step.pool.stats["split_completed"] += 1
                    trace_handoff(
                        "D.resumed",
                        step.pool.remote_ids.get(slot, ""),
                        slot=slot,
                        rows=int(step.source_offsets.get(row, 0)) + rows,
                    )
                    logger.debug(
                        "Flash resumed remote_request=%s rows=%d",
                        step.pool.remote_ids.get(slot),
                        step.source_offsets.get(row, 0) + rows,
                    )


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
