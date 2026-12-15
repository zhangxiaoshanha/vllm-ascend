# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput

from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.sparse_kv_offload_manager import d2h_record_source_ready
from vllm_ascend.hisparse.host_mirror import HostMirrorConnector
from vllm_ascend.models.deepseek_v41.engram.model_state import EngramModelState

if TYPE_CHECKING:
    from vllm.distributed.kv_transfer.kv_connector.base import KVConnectorBaseType
    from vllm.v1.outputs import KVConnectorOutput

    from vllm_ascend.worker.v2.model_runner import NPUModelRunner


class _CacheOnlyPrefillOutput(AsyncModelRunnerOutput):
    """Delay the host result until the P rank's KV writes are visible."""

    def __init__(self, output: ModelRunnerOutput, device: torch.device):
        self._output = output
        self._kv_ready = torch.npu.Event(blocking=True)
        self._kv_ready.record(torch.npu.current_stream(device))

    def get_output(self) -> ModelRunnerOutput:
        self._kv_ready.synchronize()
        return self._output

    def get_kv_connector_output(self) -> KVConnectorOutput | None:
        return self._output.kv_connector_output


class DeepseekV41CacheOnlyModelState(EngramModelState):
    """Complete DeepSeek V4.1 producer batches directly from execute_model."""

    returns_prefill_output = True

    def dummy_sampler_run(self, sampler, hidden_states: torch.Tensor) -> bool:
        # Cache-only producers do not use the LM head or sampler.
        return True

    def validate_prefill_output_connector(self, connector: KVConnectorBaseType | None) -> None:
        if not getattr(connector, "supports_dsv41_encoder_only_prefill", False):
            raise ValueError("Encoder-only prefill requires a KV connector with zero-output completion support.")

    def finish_prefill_output(self, runner: NPUModelRunner) -> AsyncModelRunnerOutput:
        state = runner.execute_model_state
        if state is None:
            raise RuntimeError("Returning a prefill output requires a pending execute_model_state.")
        runner.execute_model_state = None

        input_batch = state.input_batch
        runner.postprocess_num_computed_tokens(input_batch)
        self.postprocess_state(input_batch.idx_mapping, 0)
        req_ids = input_batch.req_ids
        kv_connector_output = runner.kv_connector.post_forward(state.finished_req_ids)
        result = _CacheOnlyPrefillOutput(
            ModelRunnerOutput(
                req_ids=req_ids,
                sampled_token_ids=[[] for _ in req_ids],
                kv_connector_output=kv_connector_output,
                ec_connector_output=state.ec_connector_output,
                cudagraph_stats=state.cudagraph_stats,
            ),
            self.device,
        )
        runner.eplb.step(is_dummy=False, is_profile=False)
        d2h_record_source_ready(runner)
        runner._lmhead_pad_size = None
        runner._finalize_dump_data()
        if isinstance(mirror := runner.kv_connector, HostMirrorConnector):
            mirror.join_pending()
        return result
