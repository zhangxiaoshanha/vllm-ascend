# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

"""Bind the execute-only batch queue step to the cache-only producer EngineCore."""

from __future__ import annotations

from functools import wraps
from typing import TYPE_CHECKING, Any

from vllm.v1.engine.core import EngineCore

from vllm_ascend.models.deepseek_v41.encoder_only_config import is_dsv41_encoder_only_prefill_instance

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.engine import EngineCoreOutputs


def _bind_execute_only_step(core: EngineCore) -> None:
    step_with_batch_queue = core.step_with_batch_queue

    @wraps(step_with_batch_queue)
    def execute_only_step() -> tuple[dict[int, EngineCoreOutputs] | None, bool]:
        # Reuse the queue's execute-only branch for the KV-ready result.
        was_pooling_model = core.is_pooling_model
        core.is_pooling_model = True
        try:
            return step_with_batch_queue()
        finally:
            core.is_pooling_model = was_pooling_model

    core.step_with_batch_queue = execute_only_step  # type: ignore[method-assign]


_original_initialize_kv_caches = EngineCore._initialize_kv_caches


@wraps(_original_initialize_kv_caches)
def _initialize_kv_caches(self: EngineCore, vllm_config: VllmConfig, *args: Any, **kwargs: Any) -> Any:
    result = _original_initialize_kv_caches(self, vllm_config, *args, **kwargs)
    # Core loads the platform patches before creating the cache and selects
    # its step function afterward. This also covers in-process initialization.
    if is_dsv41_encoder_only_prefill_instance(vllm_config):
        _bind_execute_only_step(self)
    return result


EngineCore._initialize_kv_caches = _initialize_kv_caches  # type: ignore[method-assign]
