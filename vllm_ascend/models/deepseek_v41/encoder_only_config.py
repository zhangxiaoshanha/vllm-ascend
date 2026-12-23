# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from __future__ import annotations

from collections.abc import Mapping
from copy import copy
from typing import TYPE_CHECKING

from vllm.logger import logger

from vllm_ascend.ascend_config import is_draft_config_context, validate_additional_config_bool
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from vllm_ascend.ascend_config import AscendConfig


DSV41_ENCODER_ONLY_BOUNDARY_LAYER = 20


def is_dsv41_encoder_only_p_enabled(vllm_config: VllmConfig) -> bool:
    additional_config = getattr(vllm_config, "additional_config", None) or {}
    if not isinstance(additional_config, Mapping):
        return False
    enabled = additional_config.get("dsv41_encoder_only_prefill", False)
    if isinstance(enabled, bool):
        return enabled
    return validate_additional_config_bool(enabled, "additional_config.dsv41_encoder_only_prefill")


def is_dsv41_encoder_only_prefill_instance(vllm_config: VllmConfig) -> bool:
    if not is_dsv41_encoder_only_p_enabled(vllm_config):
        return False
    transfer = vllm_config.kv_transfer_config
    return transfer is not None and transfer.kv_role == "kv_producer"


def preserves_encoder_only_block_size(vllm_config: VllmConfig) -> bool:
    """Keep explicitly requested 64-token pages for encoder-only P/D."""
    return getattr(
        vllm_config.model_config, "architecture", None
    ) == "DeepseekV41ForCausalLM" and is_dsv41_encoder_only_p_enabled(vllm_config)


def get_encoder_only_runner_config(vllm_config: VllmConfig) -> VllmConfig:
    if not is_dsv41_encoder_only_prefill_instance(vllm_config) or vllm_config.speculative_config is None:
        return vllm_config
    # DSpark consumes late target states. Keep its original configuration for
    # EngineCore and omit the local drafter only on the truncated producer.
    runner_config = copy(vllm_config)
    runner_config.speculative_config = None
    logger.info_once("DeepSeek V4.1 encoder-only P delegates DSpark execution to D.")
    return runner_config


def _validate_handoff(vllm_config: VllmConfig) -> None:
    parallel = vllm_config.parallel_config
    model = vllm_config.model_config
    text = model.hf_text_config
    if not vllm_config.cache_config.enable_prefix_caching:
        raise ValueError("encoder_handoff_slots requires prefix caching on both roles.")
    if (
        parallel.tensor_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or parallel.use_sequence_parallel_moe
        or vllm_config.lora_config is not None
        or vllm_config.cache_config.block_size not in (64, 128)
        or vllm_config.cache_config.cache_dtype not in ("auto", "bfloat16")
        or str(model.dtype) != "torch.bfloat16"
        or tuple(text.kv_source_layer_ids) != (2, 8, 14, 20)
        or tuple(text.index_source_layer_ids) != (2, 8, 14, 20, 24, 28, 32, 36)
        or tuple(text.compress_ratios[i] for i in (2, 8, 14, 20)) != (2, 2, 2, 1)
        or text.candidate_source_layer_id != 20
        or max(text.engram_layer_ids, default=-1) >= 20
        or (text.hc_mult, text.hidden_size, text.head_dim, text.index_head_dim) != (4, 5120, 512, 128)
    ):
        raise ValueError("encoder_handoff_slots requires Flash BF16, TP=DCP=1, 64/128-token blocks, no SP or LoRA.")
    spec = vllm_config.speculative_config
    if vllm_config.kv_transfer_config.kv_role == "kv_consumer" and spec is not None:
        draft = getattr(getattr(spec, "draft_model_config", None), "hf_config", None)
        window = getattr(draft, "sliding_window", None)
        aux = getattr(draft, "eagle_aux_hidden_state_layer_ids", None) or getattr(
            draft, "dspark_target_layer_ids", None
        )
        if (
            not window
            or window > text.sliding_window
            or any(t != "sliding_attention" for t in (getattr(draft, "layer_types", None) or ()))
            or any(0 < layer < 20 for layer in (aux or ()))
        ):
            raise ValueError("Encoder handoff requires DSpark sliding attention and L0 or L20+ auxiliary states.")


def _validate_dsv41_encoder_only_p_config(vllm_config: VllmConfig, ascend_config: AscendConfig) -> None:
    if not is_dsv41_encoder_only_p_enabled(vllm_config) or is_draft_config_context():
        return

    transfer = vllm_config.kv_transfer_config
    if (
        transfer is None
        or transfer.kv_connector != "MooncakeConnectorV2"
        or transfer.kv_role not in ("kv_producer", "kv_consumer")
    ):
        raise ValueError("V4.1 encoder-only prefill requires MooncakeConnectorV2 with a dedicated P or D role.")
    extra_config = transfer.kv_connector_extra_config or {}
    if extra_config.get("transfer_backend") == "memfabric":
        raise ValueError("V4.1 encoder-only prefill requires the Direct transport backend.")
    scheduler = vllm_config.scheduler_config
    if not vllm_config.cache_config.swa_bounded_replay or scheduler.disable_hybrid_kv_cache_manager:
        raise ValueError("V4.1 encoder-only prefill requires SWA bounded replay and the hybrid KV cache manager.")

    model = vllm_config.model_config
    if model.architecture != "DeepseekV41ForCausalLM" or vllm_config.is_mm_encoder_only:
        raise ValueError("Encoder-only prefill requires the DeepSeek V4.1 Flash text generation model.")
    text_config = model.hf_text_config
    sources = getattr(text_config, "kv_source_layer_ids", ()) or ()
    if (
        getattr(text_config, "num_hidden_layers", None) != 40
        or max(sources, default=-1) != DSV41_ENCODER_ONLY_BOUNDARY_LAYER
        or not set(sources).issubset(getattr(text_config, "index_source_layer_ids", ()) or ())
        or DSV41_ENCODER_ONLY_BOUNDARY_LAYER in (getattr(text_config, "engram_layer_ids", ()) or ())
    ):
        raise ValueError("V4.1 encoder-only prefill requires a 40-layer Main-KV/Indexer-K boundary at L20.")
    if getattr(text_config, "sliding_window", None) != 128:
        raise ValueError("V4.1 encoder-only prefill requires a 128-token SWA window.")
    if get_current_hardware_profile().supports(HardwareCapability.DSV41_PACKED_CACHE):
        raise ValueError("V4.1 encoder-only prefill requires the unpacked Main-KV and Indexer-K cache layout.")

    parallel = vllm_config.parallel_config
    if parallel.pipeline_parallel_size != 1 or parallel.prefill_context_parallel_size != 1 or parallel.use_ubatching:
        raise ValueError("V4.1 encoder-only prefill requires PP=PCP=1 and microbatching disabled.")
    if getattr(ascend_config, "encoder_handoff_slots", 0):
        _validate_handoff(vllm_config)
    if transfer.kv_role == "kv_consumer":
        spec = vllm_config.speculative_config
        if spec is not None:
            if not spec.use_dspark():
                raise ValueError("V4.1 encoder-only prefill only supports DSpark.")
        if getattr(ascend_config, "encoder_handoff_separate_tail", False):
            if (
                getattr(scheduler, "enable_prefill_hold", False)
                or getattr(scheduler, "prefill_schedule_interval", 1) != 1
            ):
                raise ValueError(
                    "Separate Tail owns DP scheduling. Disable prefill hold and set prefill_schedule_interval=1."
                )
            name = "DeepseekV41AsyncTailScheduler" if scheduler.async_scheduling else "DeepseekV41TailScheduler"
            cls = f"vllm_ascend.core.dsv41_cache_only_scheduler.{name}"
            if scheduler.scheduler_cls not in (None, cls):
                raise ValueError("Separate Tail requires the Ascend Tail scheduler.")
            scheduler.scheduler_cls = cls
            logger.info_once("Flash D separate Tail scheduling enabled with %s", name)
        return

    if (
        parallel.decode_context_parallel_size != 1
        or ascend_config.finegrained_tp_config.lmhead_tensor_parallel_size > 1
        or not model.enforce_eager
    ):
        raise ValueError("V4.1 encoder-only P requires DCP=1, eager execution, and no fine-grained LM-head TP.")
    spec = vllm_config.speculative_config
    if spec is not None and (not spec.use_dspark() or not getattr(spec, "prefill_context_kv_only", False)):
        raise ValueError("V4.1 encoder-only P requires prefill_context_kv_only for its DSpark configuration.")
    scheduler_cls = "vllm_ascend.core.dsv41_cache_only_scheduler.DeepseekV41CacheOnlyScheduler"
    if scheduler.scheduler_cls not in (None, scheduler_cls):
        raise ValueError("V4.1 encoder-only P requires the Ascend cache-only Scheduler.")
    scheduler.scheduler_cls = scheduler_cls
