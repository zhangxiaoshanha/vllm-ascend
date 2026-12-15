# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project
"""DeepSeek V4.1 Flash encoder-only P/D handoff over Mooncake Pull."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import numpy as np
import torch
from vllm.logger import logger
from vllm.v1.core.kv_cache_utils import resolve_kv_cache_block_sizes
from vllm.v1.request import RequestStatus

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_scheduler import MooncakeBaseConnectorScheduler
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.connector import MooncakePullConnector
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_scheduler import MooncakePullConnectorScheduler
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_worker import (
    MooncakePullConnectorWorker,
    MooncakePullRecvingThread,
)
from vllm_ascend.distributed.kv_transfer.utils.mooncake_transfer_engine import batch_transfer_sync_read
from vllm_ascend.distributed.kv_transfer.utils.utils import RegisterRegions, validate_register_region_count
from vllm_ascend.models.deepseek_v41.encoder_handoff import WINDOW, EncoderPool, Ticket, replay_rows

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.distributed.kv_transfer.kv_connector.utils import BlockIds
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

    from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.metadata import ReqMeta


class DeepseekV41EncoderOnlyPrefillScheduler(MooncakePullConnectorScheduler):
    """Produce and consume the zero-output handoff while sharing Pull leases."""

    _exports: dict[str, Ticket] | None = None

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
        slots = getattr(self.ascend_config, "encoder_handoff_slots", 0)
        if slots and self.kv_transfer_config.is_kv_producer:
            self._exports = {}
            self._available = list(range(slots))

    def _release_export(self, request_id: str) -> None:
        if self._exports is not None and (ticket := self._exports.pop(request_id, None)) is not None:
            self._available.append(ticket.slot)

    def build_connector_meta(self, scheduler_output):
        incoming = {
            key: Ticket.parse(req.kv_transfer_params, req.prompt_token_ids)
            for key, (req, *_) in self._reqs_need_recv.items()
            if (req.kv_transfer_params or {}).get("encoder_ticket") is not None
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
        if self._exports is not None:
            for request_id in (scheduler_output.preempted_req_ids or set()) | scheduler_output.finished_req_ids:
                if request_id in self._reqs_need_send:
                    continue
                self._release_export(request_id)
            for req in scheduler_output.scheduled_new_reqs:
                if req.req_id in self._reqs_need_send:
                    continue
                self._release_export(req.req_id)
                length = len(req.prompt_token_ids or ())
                if (
                    self._available
                    and length > 2 * WINDOW
                    and req.num_computed_tokens <= length - replay_rows(length, self._handoff_block_size)
                ):
                    self._exports[req.req_id] = Ticket(self._available.pop(), uuid4().hex, length)
            for req_id in scheduler_output.num_scheduled_tokens:
                ticket = self._exports.get(req_id)
                if ticket is not None:
                    bound = ticket.for_request(self.engine_id, req_id)
                    meta.encoder_exports[req_id] = (bound.slot, bound.generation, bound.length)
        return meta

    def request_finished(self, request, block_ids):
        delayed, handoff = super().request_finished(request, block_ids)
        if not delayed:
            self._release_export(request.request_id)
        elif self._exports and handoff is not None and request.request_id in self._exports:
            handoff["encoder_ticket"] = self._exports[request.request_id].encode(handoff, request.prompt_token_ids)
        return delayed, handoff

    def update_connector_output(self, connector_output):
        super().update_connector_output(connector_output)
        for req_id in connector_output.finished_sending or ():
            self._release_export(req_id)

    def _needs_prefill_token_truncation(self) -> bool:
        # P receives the full original prompt and does not sample an output token.
        return False

    def on_new_request(self, request: Request) -> None:
        params = request.kv_transfer_params
        if params is not None and params.get("do_remote_decode"):
            params["cache_only"] = True
        super().on_new_request(request)

    def get_num_new_matched_tokens(self, request: Request, num_computed_tokens: int) -> tuple[int | None, bool]:
        params = request.kv_transfer_params
        if not (params and params.get("do_remote_prefill")):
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
                return
            result = batch_transfer_sync_read(
                self.engine,
                f"{peer.local_ip}:{peer.te_rpc_port}",
                np.asarray([pool.storage[req.encoder_target].data_ptr()], dtype=np.uint64),
                np.asarray([base + stride * ticket.slot], dtype=np.uint64),
                np.asarray([pool.wire_bytes(ticket.length)], dtype=np.uint64),
            )
            req.encoder_received = result >= 0 and pool.valid(
                req.encoder_target, ticket.for_request(req.remote_engine_id, req.remote_request_id)
            )
        except Exception as exc:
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
