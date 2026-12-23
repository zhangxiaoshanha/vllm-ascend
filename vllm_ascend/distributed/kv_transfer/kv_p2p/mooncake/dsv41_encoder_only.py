# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project
"""DeepSeek V4.1 Flash encoder-only P/D handoff over Mooncake Pull."""

from __future__ import annotations

from dataclasses import replace
from time import monotonic
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import numpy as np
import torch
from vllm.logger import logger
from vllm.v1.core.kv_cache_utils import resolve_kv_cache_block_sizes
from vllm.v1.request import RequestStatus

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_scheduler import MooncakeBaseConnectorScheduler
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.connector import MooncakePullConnector
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.handoff_feedback import HandoffFeedback
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_scheduler import MooncakePullConnectorScheduler
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_worker import (
    MooncakePullConnectorWorker,
    MooncakePullRecvingThread,
)
from vllm_ascend.distributed.kv_transfer.utils.mooncake_transfer_engine import batch_transfer_sync_read
from vllm_ascend.distributed.kv_transfer.utils.utils import RegisterRegions, validate_register_region_count
from vllm_ascend.models.deepseek_v41.encoder_handoff import WINDOW, EncoderPool, Ticket, replay_rows, trace_handoff

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.distributed.kv_transfer.kv_connector.utils import BlockIds
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

    from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.metadata import ReqMeta


class DeepseekV41EncoderOnlyPrefillScheduler(MooncakePullConnectorScheduler):
    """Produce and consume the zero-output handoff while sharing Pull leases."""

    _exports: dict[str, Ticket] | None = None
    _accept_handoff: bool = False
    _wait_ms: int = 0
    _dp_rank: int = 0
    _feedback: HandoffFeedback | None = None
    _finish_after_read: dict[str, tuple[str, str]] | None = None

    def __init__(self, vllm_config: VllmConfig, engine_id: str, kv_cache_config: KVCacheConfig) -> None:
        # Validate the layout before the Pull scheduler starts its background threads.
        self._transfer_group_ids = frozenset(kv_cache_config.transfer_group_ids)
        replay_group_ids = {
            group_id
            for group_id, group in enumerate(kv_cache_config.kv_cache_groups)
            if getattr(group, "kv_cache_spec", group).prefix_replay_tokens > 0
        }
        if (
            not self._transfer_group_ids
            or not replay_group_ids
            or not self._transfer_group_ids.isdisjoint(replay_group_ids)
        ):
            raise ValueError("DeepSeek V4.1 cache-only handoff requires separate global and SWA replay KV groups.")
        self._handoff_block_size, _ = resolve_kv_cache_block_sizes(kv_cache_config, vllm_config)
        super().__init__(vllm_config, engine_id, kv_cache_config)
        self._dp_rank = vllm_config.parallel_config.data_parallel_index
        slots = getattr(self.ascend_config, "encoder_handoff_slots", 0)
        if slots and self.kv_transfer_config.is_kv_producer:
            self._exports = {}
            self._available = list(range(slots))
            self._waiting_lengths: dict[str, int] = {}
            self._wait_ms = self.ascend_config.encoder_handoff_wait_ms
            self._wait_since: dict[str, float] = {}
            self._reserved: dict[str, int] = {}
            logger.info("Flash producer handoff slots=%d wait_ms=%d dp=%d", slots, self._wait_ms, self._dp_rank)
        self._accept_handoff = bool(slots and self.kv_transfer_config.is_kv_consumer)
        coordinator = getattr(self.ascend_config, "encoder_handoff_coordinator", "")
        if coordinator:
            self._feedback = HandoffFeedback(
                coordinator,
                "P" if self._exports is not None else "D",
                self._dp_rank,
                vllm_config.parallel_config.data_parallel_size,
                slots,
                vllm_config.scheduler_config.max_num_seqs,
                dict(
                    block=self._handoff_block_size,
                    mbt=vllm_config.scheduler_config.max_num_batched_tokens,
                    async_scheduling=bool(vllm_config.scheduler_config.async_scheduling),
                    speculative_tokens=getattr(vllm_config.speculative_config, "num_speculative_tokens", 0) or 0,
                ),
            )

    def shutdown(self) -> None:
        if self._feedback is not None:
            self._feedback.close()
        super().shutdown()

    def _release_export(self, request_id: str, reason: str = "cancel") -> None:
        if self._exports is None:
            return
        self._waiting_lengths.pop(request_id, None)
        ticket = self._exports.pop(request_id, None)
        slot = ticket.slot if ticket is not None else None
        if self._wait_ms or self._feedback is not None:
            self._wait_since.pop(request_id, None)
            if slot is None:
                slot = self._reserved.pop(request_id, None)
        if slot is not None:
            self._available.append(slot)
            trace_handoff(
                "P.release", request_id, dp=self._dp_rank, slot=slot, reason=reason, free=len(self._available)
            )

    def _can_reserve(self, request: Request) -> bool:
        params = request.kv_transfer_params
        return bool(
            (self._wait_ms or self._feedback is not None)
            and self._exports is not None
            and params
            and params.get("do_remote_decode")
            and not params.get("do_virtual")
            and not getattr(request, "skip_reading_external_kv", False)
            and request.num_prompt_tokens > 2 * WINDOW
            and request.request_id not in self._reqs_need_send
            and request.request_id not in self._reserved
            and request.request_id not in self._exports
        )

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        params = request.kv_transfer_params
        receiving = self._accept_handoff and params and params.get("do_remote_prefill")
        super().update_state_after_alloc(request, blocks, num_external_tokens)
        if receiving and not num_external_tokens and not params.get("do_virtual") and params.get("remote_request_id"):
            trace_handoff(
                "D.no_read",
                params["remote_request_id"],
                dp=self._dp_rank,
                received=params.get("encoder_ticket") is not None,
                external=0,
                lookup_local=params.get("num_computed_tokens"),
                remote_cached=params.get("remote_num_cached_tokens"),
            )
        # Only a successful allocation consumes a credit. Repeated match
        # probes (including KV allocation failures) must never pin a slot.
        if self._can_reserve(request):
            key = request.request_id
            started = self._wait_since.pop(key, None)
            if self._available:
                self._reserved[key] = self._available.pop()
            trace_handoff(
                "P.admit",
                key,
                dp=self._dp_rank,
                reserved=key in self._reserved,
                slot=self._reserved.get(key),
                joint=self._feedback is not None,
                waited=started is not None,
                waited_ms=round((monotonic() - started) * 1000, 2) if started is not None else 0,
                free=len(self._available),
            )

    def _schedule_exports(self, output, meta):
        assert self._exports is not None
        for key in (output.preempted_req_ids or set()) | output.finished_req_ids:
            if key not in self._reqs_need_send:
                self._release_export(key, "preempt" if key in (output.preempted_req_ids or ()) else "finish")
        # A resumed request arrives as new with its full token history.
        for req in output.scheduled_new_reqs:
            if req.req_id in self._reqs_need_send:
                continue
            if req.req_id in self._exports or req.req_id in self._waiting_lengths:
                self._release_export(req.req_id, "restart")
            length = len(req.prompt_token_ids or ())
            if length > 2 * WINDOW:
                self._waiting_lengths[req.req_id] = length
                self._try_export(req.req_id, req.num_computed_tokens, output.num_scheduled_tokens)
        if self._waiting_lengths:
            cached = output.scheduled_cached_reqs
            for key, start in zip(cached.req_ids, cached.num_computed_tokens, strict=True):
                if key in self._waiting_lengths:
                    self._try_export(key, start, output.num_scheduled_tokens)
        for key in output.num_scheduled_tokens:
            ticket = self._exports.get(key)
            if ticket is not None:
                bound = ticket.for_request(self.engine_id, key)
                meta.encoder_exports[key] = (bound.slot, bound.generation, bound.length)

    def _try_export(self, key, start, scheduled):
        length = self._waiting_lengths[key]
        floor = length - replay_rows(length, self._handoff_block_size)
        if start + scheduled[key] <= floor:
            return
        # A missed first overlap cannot be recovered by a subsequent chunk.
        del self._waiting_lengths[key]
        reserved = (self._wait_ms or self._feedback is not None) and key in self._reserved
        if start > floor or (not reserved and not self._available):
            if reserved:
                self._release_export(key, "prefix")
            trace_handoff("P.skip", key, dp=self._dp_rank, reason="prefix" if start > floor else "capacity")
            logger.debug("Flash export skipped request=%s reason=%s", key, "prefix" if start > floor else "capacity")
            return
        assert self._exports is not None
        slot = self._reserved.pop(key) if reserved else self._available.pop()
        self._exports[key] = Ticket(slot, uuid4().hex, length)

    def _incoming_ticket(self, req, external):
        params = req.kv_transfer_params or {}
        if self._accept_handoff and params.get("remote_request_id"):
            trace_handoff("D.ticket", params["remote_request_id"], received=params.get("encoder_ticket") is not None)
        if not self._accept_handoff or not external or params.get("do_virtual") or params.get("encoder_ticket") is None:
            return None
        sampling = getattr(req, "sampling_params", None)
        # Reject known fallbacks before hashing a long prompt or issuing an
        # optional READ. The D worker can consume a ticket across several steps.
        if (
            getattr(sampling, "prompt_logprobs", None) is not None
            or getattr(sampling, "prompt_logprob_token_ids", None) is not None
        ):
            return None
        return Ticket.parse(params, req.prompt_token_ids)

    def build_connector_meta(self, scheduler_output):
        incoming = {
            key: self._incoming_ticket(req, external) for key, (req, _, _, external) in self._reqs_need_recv.items()
        }
        meta = super().build_connector_meta(scheduler_output)
        for key, ticket in incoming.items():
            item = meta.requests[key]
            if (
                ticket is not None
                and ticket.length == item.remote_num_prompt_tokens
                and item.num_external_tokens > 0
                and item.num_computed_tokens + item.num_external_tokens
                == ticket.length - ticket.length % self._handoff_block_size
                and not item.do_virtual
            ):
                item.encoder_ticket = ticket.slot, ticket.generation
            if self._accept_handoff:
                trace_handoff(
                    "D.dispatch",
                    item.remote_request_id,
                    dp=self._dp_rank,
                    parsed=ticket is not None,
                    attached=item.encoder_ticket is not None,
                    external=int(item.num_external_tokens),
                )
        if self._exports is not None:
            self._schedule_exports(scheduler_output, meta)
        return meta

    def request_finished(self, request, block_ids):
        delayed, handoff = super().request_finished(request, block_ids)
        if not delayed:
            self._release_export(request.request_id)
        elif self._exports and handoff is not None and request.request_id in self._exports:
            handoff["encoder_ticket"] = self._exports[request.request_id].encode(handoff, request.prompt_token_ids)
            logger.debug("Flash ticket issued request=%s", request.request_id)
        if self._exports is not None:
            length = len(request.prompt_token_ids or ())
            issued = bool(handoff and handoff.get("encoder_ticket"))
            if self._feedback is not None:
                if handoff is not None:
                    handoff["handoff_producer_dp"] = self._dp_rank
                # A preemption is not a terminal event. Keep the logical
                # reservation across chunks/restarts until here or the ACK.
                if not issued:
                    self._feedback.release(request.request_id, "no_ticket")
            trace_handoff(
                "P.issue",
                request.request_id,
                dp=self._dp_rank,
                budget_ms=self._wait_ms,
                length=length,
                issued=issued,
                joint=self._feedback is not None,
                rows=replay_rows(length, self._handoff_block_size),
            )
        elif self._feedback is not None:
            params = request.kv_transfer_params or {}
            remote = params.get("remote_request_id")
            reason = (
                "finished"
                if request.status in (RequestStatus.FINISHED_STOPPED, RequestStatus.FINISHED_LENGTH_CAPPED)
                else request.status.name.lower()
            )
            # Core may finish an aborted request before its asynchronous KV
            # load drains. Keep its D credit active in feedback snapshots
            # until the same worker completion that lets Core free the KV.
            pending = request.request_id in self._reqs_recv_info
            if remote:
                trace_handoff("D.finish", remote, dp=self._dp_rank, status=request.status.name, deferred=pending)
            if pending:
                if self._finish_after_read is None:
                    self._finish_after_read = {}
                self._finish_after_read.setdefault(request.request_id, (remote or request.request_id, reason))
            else:
                self._feedback.release(request.request_id, reason)
        return delayed, handoff

    def update_connector_output(self, connector_output):
        super().update_connector_output(connector_output)
        if self._feedback is not None and self._finish_after_read:
            for key in connector_output.finished_recving or ():
                deferred = self._finish_after_read.pop(key, None)
                if deferred is not None:
                    remote, reason = deferred
                    failed = key in (connector_output.failed_recving or ())
                    trace_handoff("D.drain", remote, dp=self._dp_rank, failed=failed, reason=reason)
                    self._feedback.release(key, "read_failed" if failed else reason)
        for req_id in connector_output.finished_sending or ():
            expired = getattr(self._sending_thread, "last_expired", None)
            reason = "expired" if isinstance(expired, set) and req_id in expired else "finished_sending"
            self._release_export(req_id, reason)
            if self._feedback is not None and self._exports is not None:
                self._feedback.release(req_id, reason)

    def _needs_prefill_token_truncation(self) -> bool:
        # P receives the full original prompt and does not sample an output token.
        return False

    def on_new_request(self, request: Request) -> None:
        params = request.kv_transfer_params
        if params is not None and params.get("do_remote_decode"):
            params["cache_only"] = True
        super().on_new_request(request)
        if self._feedback is not None and params and not params.get("do_virtual"):
            self._feedback.register(request.request_id, params)

    def get_num_new_matched_tokens(self, request: Request, num_computed_tokens: int) -> tuple[int | None, bool]:
        params = request.kv_transfer_params
        if not (params and params.get("do_remote_prefill")):
            # Core retries a pending lookup on a later pass. Do not sleep in
            # the scheduler: it must drain running chunks and delayed ACKs.
            if self._wait_ms and not self._available and self._can_reserve(request):
                key = request.request_id
                now = monotonic()
                if key not in self._wait_since:
                    self._wait_since[key] = now
                    trace_handoff("P.wait", key, dp=self._dp_rank, budget_ms=self._wait_ms)
                if (now - self._wait_since[key]) * 1000 < self._wait_ms:
                    return None, False
            return super().get_num_new_matched_tokens(request, num_computed_tokens)

        # Core replays from a scheduler block boundary when the SWA groups
        # are missing. The consumer geometry can differ from the producer's.
        end = params["remote_num_cached_tokens"]
        end -= end % self._handoff_block_size
        params["num_computed_tokens"] = num_computed_tokens
        count = max(end - num_computed_tokens, 0)
        return count, count > 0

    def _get_completed_prefill(
        self, request: Request, block_ids: BlockIds
    ) -> tuple[BlockIds, int, dict[str, Any]] | None:
        if (
            request.status != RequestStatus.FINISHED_STOPPED
            or request.num_computed_tokens < request.num_prompt_tokens
            or request.output_token_ids
        ):
            return None

        prompt_len = request.num_prompt_tokens
        cached_tokens = prompt_len - prompt_len % self._handoff_block_size
        # Use the full-prefix block selection. SWA groups are excluded below.
        prompt_blocks = MooncakeBaseConnectorScheduler._get_transfer_block_ids(self, block_ids, cached_tokens)
        transfer_blocks = tuple(
            blocks if group_id in self._transfer_group_ids else [] for group_id, blocks in enumerate(prompt_blocks)
        )
        return transfer_blocks, prompt_len, {"cache_only": True, "remote_num_cached_tokens": cached_tokens}


class DeepseekV41EncoderOnlyPullRecvingThread(MooncakePullRecvingThread):
    encoder_pool: EncoderPool | None = None

    def _submit_transfer_group(self, remote_engine_id, remote_metadata, requests, selection_index_offset=0):
        tasks, error = super()._submit_transfer_group(
            remote_engine_id, remote_metadata, requests, selection_index_offset
        )
        if self.encoder_pool is None or error is not None:
            return tasks, error
        # Join the extra read with the existing futures in both request and
        # batch modes. Never signal DONE before a partially submitted read drains.
        try:
            if (
                remote_metadata.pp_size,
                remote_metadata.tp_size,
                remote_metadata.pcp_size,
                remote_metadata.dcp_size,
            ) != (1, 1, 1, 1):
                return tasks, error
            pp = remote_metadata.metadata_by_pp_rank[0]
            peer = pp.metadata_by_pcp_rank[0].metadata_by_tp_rank[0]
            if pp.block_size != self.encoder_pool.block or getattr(peer, "encoder_region", None) is None:
                return tasks, error
            for key, req in requests.items():
                if req.encoder_target is not None:
                    future = self.executor.submit(self._read_encoder, peer, req)
                    tasks[future] = (0, 0, 0, {key})
        except Exception as exc:
            logger.warning("Cannot submit optional encoder read, retaining bounded replay: %s", exc)
        return tasks, error

    @torch.inference_mode()
    def _read_encoder(self, peer, req):
        pool = self.encoder_pool
        assert pool is not None and req.encoder_ticket is not None and req.encoder_target is not None
        ticket = Ticket(*req.encoder_ticket, req.local_num_prompt_tokens)
        try:
            base, stride, capacity = peer.encoder_region
            if not (0 <= ticket.slot < capacity and stride == pool.stride and base > 0):
                trace_handoff("D.read", req.remote_request_id, valid=False, reason="remote_region")
                return
            started = monotonic()
            result = batch_transfer_sync_read(
                self.engine,
                f"{peer.local_ip}:{peer.te_rpc_port}",
                np.asarray([pool.storage[req.encoder_target].data_ptr()], dtype=np.uint64),
                np.asarray([base + stride * ticket.slot], dtype=np.uint64),
                np.asarray([pool.wire_bytes(ticket.length)], dtype=np.uint64),
            )
            read_end = monotonic()
            req.encoder_received = result >= 0 and pool.valid(
                req.encoder_target, ticket.for_request(req.remote_engine_id, req.remote_request_id)
            )
            trace_handoff(
                "D.read",
                req.remote_request_id,
                valid=bool(req.encoder_received),
                size=pool.wire_bytes(ticket.length),
                source=ticket.slot,
                slot=req.encoder_target,
                read_ms=round((read_end - started) * 1000, 3),
                validate_ms=round((monotonic() - read_end) * 1000, 3),
            )
            logger.debug(
                "Flash read request=%s bytes=%d valid=%s",
                req.remote_request_id,
                pool.wire_bytes(ticket.length),
                req.encoder_received,
            )
        except Exception as exc:
            trace_handoff("D.read", req.remote_request_id, valid=False, reason=type(exc).__name__)
            logger.warning("Optional encoder read failed, retaining bounded replay: %s", exc)

    def _get_transfer_end_token(self, request_metadata: ReqMeta) -> int:
        return request_metadata.num_computed_tokens + request_metadata.num_external_tokens


class DeepseekV41EncoderOnlyPullWorker(MooncakePullConnectorWorker):
    """Publish the model's transferable KV groups in the Mooncake handshake."""

    receiving_thread_cls = DeepseekV41EncoderOnlyPullRecvingThread
    encoder_pool: EncoderPool | None = None

    def __init__(self, vllm_config, engine_id, kv_cache_config):
        super().__init__(vllm_config, engine_id, kv_cache_config)
        count = getattr(self.ascend_config, "encoder_handoff_slots", 0)
        if count:
            self.encoder_pool = EncoderPool(count, self.block_size, torch.device("npu", torch.npu.current_device()))
            logger.info("Flash encoder handoff enabled with %d slots of %d bytes", count, self.encoder_pool.stride)

    def _register_transfer_buffers(self, ptrs, lengths):
        if self.encoder_pool is not None:
            addr, stride, count = self.encoder_pool.region
            ptrs, lengths = [*ptrs, addr], [*lengths, stride * count]
            validate_register_region_count(RegisterRegions(ptrs, lengths))
        super()._register_transfer_buffers(ptrs, lengths)

    def register_kv_caches(self, kv_caches):
        if self.encoder_pool is not None:
            self.encoder_pool.bind(self.kv_cache_config.kv_cache_groups, kv_caches)
        super().register_kv_caches(kv_caches)
        if self.encoder_pool is not None:
            if self._recving_thread is not None:
                self._recving_thread.encoder_pool = self.encoder_pool
            self.xfer_handshake_metadata = replace(
                self.xfer_handshake_metadata, encoder_region=self.encoder_pool.region
            )

    def start_load_kv(self, metadata):
        if self.encoder_pool is not None:
            for req_id, req in metadata.requests.items():
                if req.encoder_ticket is not None and not req.do_virtual:
                    self.encoder_pool.reserve(req_id, req)
                    trace_handoff(
                        "D.reserve",
                        req.remote_request_id,
                        accepted=req.encoder_target is not None,
                        slot=req.encoder_target,
                        free=len(self.encoder_pool.available),
                    )
                    if self.encoder_pool.stats["tickets"] % 128 == 0:
                        logger.info("Flash encoder handoff cumulative worker counts %s", self.encoder_pool.snapshot())
        super().start_load_kv(metadata)

    def get_transfer_results(self):
        result = super().get_transfer_results()
        if self.encoder_pool is not None:
            for key in result.finished_recving:
                self.encoder_pool.complete(key, key in result.failed_recving)
        return result

    def _get_handshake_group_ids(self) -> frozenset[int]:
        return frozenset(self.kv_cache_config.transfer_group_ids)


class DeepseekV41EncoderOnlyPullConnector(MooncakePullConnector):
    """Select the encoder-only scheduling and registration policy by role."""

    supports_dsv41_encoder_only_prefill = True

    def shutdown(self) -> None:
        pool = getattr(self.connector_worker, "encoder_pool", None)
        if pool is not None and pool.stats["tickets"]:
            logger.info("Flash encoder handoff final worker counts %s", pool.snapshot())
        super().shutdown()

    def get_transfer_results(self, finished_req_ids):
        pool = getattr(self.connector_worker, "encoder_pool", None)
        if pool is not None:
            for req_id in finished_req_ids:
                pool.cancel(req_id)
        return super().get_transfer_results(finished_req_ids)

    def _create_scheduler(
        self, vllm_config: VllmConfig, kv_cache_config: KVCacheConfig
    ) -> DeepseekV41EncoderOnlyPrefillScheduler:
        return DeepseekV41EncoderOnlyPrefillScheduler(vllm_config, str(self.engine_id), kv_cache_config)

    def _create_worker(
        self, vllm_config: VllmConfig, kv_cache_config: KVCacheConfig
    ) -> DeepseekV41EncoderOnlyPullWorker:
        return DeepseekV41EncoderOnlyPullWorker(vllm_config, str(self.engine_id), kv_cache_config)
