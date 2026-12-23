# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from __future__ import annotations

from copy import copy
from typing import TYPE_CHECKING

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import RequestStatus

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.engine import EngineCoreOutputs
    from vllm.v1.outputs import ModelRunnerOutput
    from vllm.v1.request import Request


_PREFILL_CHUNK_HOOK = (
    "_clip_prefill_chunk_end" if hasattr(Scheduler, "_clip_prefill_chunk_end") else "_reserve_prefill_lookahead"
)


class DeepseekV41CacheOnlyScheduler(Scheduler):
    """Complete dedicated producer requests after the last prefill chunk."""

    def _clip_prefill_chunk_end(self, request: Request, num_computed_tokens: int, num_new_tokens: int) -> int:
        clip_chunk = getattr(super(), _PREFILL_CHUNK_HOOK)
        num_new_tokens = clip_chunk(request, num_computed_tokens, num_new_tokens)
        # Core counts scheduled tokens before their KV is ready. Wait for older
        # chunks before scheduling the last one so only its output can finish P.
        if request.num_in_flight_tokens and num_computed_tokens + num_new_tokens >= request.num_prompt_tokens:
            return 0
        return num_new_tokens

    # vLLM releases with the previous hook enter the same cache-only path.
    _reserve_prefill_lookahead = _clip_prefill_chunk_end

    def update_from_output(
        self, scheduler_output: SchedulerOutput, model_runner_output: ModelRunnerOutput
    ) -> dict[int, EngineCoreOutputs]:
        if any(model_runner_output.sampled_token_ids):
            raise RuntimeError("A DeepSeek V4.1 cache-only producer returned sampled tokens.")

        # no_forward() drops empty worker KV outputs. Mooncake ACKs arrive
        # on the scheduler, so an idle producer still needs the connector
        # update to drain them. Never mutate Core's shared empty result.
        if not model_runner_output.req_ids and model_runner_output.kv_connector_output is None and self.connector:
            model_runner_output = copy(model_runner_output)
            model_runner_output.kv_connector_output = KVConnectorOutput()

        # The Core consumes runner output after the KV-ready event. Reuse its
        # prompt-completion path and keep the flag scoped to this scheduler step.
        was_encoder_only = self.is_mm_encoder_only
        self.is_mm_encoder_only = True
        try:
            return super().update_from_output(scheduler_output, model_runner_output)
        finally:
            self.is_mm_encoder_only = was_encoder_only


class DeepseekV41DecodeReplayScheduler(AsyncScheduler):
    """Align Decode replay with the prefill steps coordinated across DP ranks."""

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        if throttle_prefills:
            # During Decode, a saturated rank waits for the shared prefill step.
            # Otherwise its mixed replay step interrupts Decode graphs on its peers.
            self.prefill_capacity_bound = False
        return super().schedule(throttle_prefills)


class DeepseekV41TailScheduler(Scheduler):
    """Separate D prompt work from autoregressive steps without splitting Core outputs.

    EngineCore exchanges the two votes at the end of every DP step, including
    idle ranks. Arrivals after that exchange wait for the next prompt turn.
    """

    _tail_step = True
    _decode_budget_bound = False

    def _needs_tail(self, req: Request) -> bool:
        if not self._can_start_waiting(req):
            return False
        # A new Mooncake pull can be issued alongside decode. Core decides
        # whether an external read is needed after its local prefix lookup.
        # A local hit clipped below is requeued in deferred_waiting. A
        # completed (or failed) read is already in kv_holding_waiting.
        return (
            self._decode_budget_bound
            or self.connector is None
            or req in self.deferred_waiting
            or req.skip_reading_external_kv
            or not self.connector.may_load_async(req)
        )

    def collect_dp_state(self):
        decode = any(not req.is_prefill_chunk and not self._needs_no_more_steps(req) for req in self.running)
        tail = any(req.is_prefill_chunk for req in self.running)
        if not tail and len(self.running) + self.num_waiting_for_streaming_input < self.max_num_active_reqs:
            tail = any(self._can_start_waiting(req) for req in self.kv_holding_waiting) or any(
                self._needs_tail(req) for queue in (self.waiting, self.async_kv_waiting) for req in queue
            )
        return (float(tail), float(decode))

    def update_dp_state(self, scheduler_states, all_idle):
        # Alternate only under contention. A rank without local work joins
        # the chosen step via Core's normal runtime-idle forward.
        tail = any(row[0] for row in scheduler_states)
        decode = any(row[1] for row in scheduler_states)
        self._tail_step = all_idle or not decode or (tail and not self._tail_step)

    def _clip_prefill_chunk_end(self, request, num_computed_tokens, num_new_tokens):
        # Core bypasses this hook for async loads. Block only real compute,
        # including a waiting local hit padded to a single decode quantum.
        prefill = request.status != RequestStatus.RUNNING or request.is_prefill_chunk
        if prefill != self._tail_step:
            return 0
        return super()._clip_prefill_chunk_end(request, num_computed_tokens, num_new_tokens)

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        if self.parallel_config.data_parallel_size == 1:
            self.update_dp_state([self.collect_dp_state()], all_idle=False)
        output = super().schedule(False)
        self._decode_budget_bound = False
        if not self._tail_step and (self.waiting or self.async_kv_waiting):
            # If decode exhausted Core's budget before the prefix lookup
            # or draft padding, give the queue a turn to avoid starvation.
            spec = self.vllm_config.speculative_config
            slots = spec.max_num_new_slots_for_drafting if spec is not None else 0
            used = output.total_num_scheduled_tokens
            remaining = min(
                self.max_num_scheduled_tokens - used,
                self.scheduler_config.max_num_batched_tokens - used - (len(output.num_scheduled_tokens) + 1) * slots,
            )
            self._decode_budget_bound = remaining < 1 + self.num_spec_tokens
        return output


class DeepseekV41AsyncTailScheduler(DeepseekV41TailScheduler, AsyncScheduler):
    """Use Core's async placeholder accounting and update hooks unchanged."""
