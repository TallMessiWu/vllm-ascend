# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Opt-in, fixed-recipe KV numerical experiment configuration."""

from dataclasses import dataclass

import torch

from .kv_fp4 import FP4Recipe

FORMATS = (
    ("g16-b", 16, "bf16"),
    ("g32-b", 32, "bf16"),
    ("g16-e", 16, "e4m3"),
    ("g32-e", 32, "e4m3"),
    ("mx4", 32, "e8m0"),
)


@dataclass(frozen=True)
class KVQDQSettings:
    format: str
    target: str
    k_recipe: FP4Recipe
    v_recipe: FP4Recipe
    diagnostic_copy: bool = False
    diagnostic_trace: bool = False
    kv_rotation: str = "none"


def parse_kv_qdq(value: dict | None) -> KVQDQSettings | None:
    if value is None:
        return None
    keys = {
        "format",
        "target",
        "k_outer_scale",
        "v_outer_scale",
        "diagnostic_copy",
        "diagnostic_trace",
        "mx4_scale_selection",
        "kv_rotation",
    }
    if not isinstance(value, dict) or set(value) - keys or not {"format", "target"} <= set(value):
        raise ValueError(
            "kv_fp4_qdq requires format/target; optional outer scales, diagnostics, mx4_scale_selection, or kv_rotation"
        )
    if value["target"] not in ("off", "k", "v", "kv"):
        raise ValueError("kv_fp4_qdq.target must be off/k/v/kv")
    diagnostic_copy = value.get("diagnostic_copy", False)
    if type(diagnostic_copy) is not bool:
        raise ValueError("kv_fp4_qdq.diagnostic_copy must be a boolean")
    diagnostic_trace = value.get("diagnostic_trace", False)
    if type(diagnostic_trace) is not bool:
        raise ValueError("kv_fp4_qdq.diagnostic_trace must be a boolean")
    if diagnostic_trace and (diagnostic_copy or value["format"] != "mx4" or value["target"] != "kv"):
        raise ValueError("diagnostic_trace requires ordinary mx4 K+V QDQ")
    selection = value.get("mx4_scale_selection", "ceil")
    if selection not in ("ceil", "mse", "floor") or ("mx4_scale_selection" in value and value["format"] != "mx4"):
        raise ValueError("mx4_scale_selection must be ceil/mse/floor and is only valid for mx4")
    if selection != "ceil" and (value["target"] != "kv" or diagnostic_copy or diagnostic_trace):
        raise ValueError(f"MX4 {selection} scale selection requires K+V QDQ without copy/trace diagnostics")
    rotation = value.get("kv_rotation", "none")
    if rotation not in ("none", "hadamard") or ("kv_rotation" in value and value["format"] != "mx4"):
        raise ValueError("kv_rotation must be none/hadamard and is only valid for mx4")
    if rotation == "hadamard" and (value["target"] != "kv" or diagnostic_copy or diagnostic_trace):
        raise ValueError("KV Hadamard rotation requires MX4 K+V QDQ without copy/trace diagnostics")
    for name, group, scale in FORMATS:
        if value["format"] == name:
            return KVQDQSettings(
                name,
                value["target"],
                FP4Recipe(group, scale, value.get("k_outer_scale"), scale_selection=selection),
                FP4Recipe(group, scale, value.get("v_outer_scale"), scale_selection=selection),
                diagnostic_copy=diagnostic_copy,
                diagnostic_trace=diagnostic_trace,
                kv_rotation=rotation,
            )
    raise ValueError("Unknown kv_fp4_qdq format")


def validate_kv_qdq_runtime(vllm_config):
    """Reject unsupported combinations without rewriting any runtime settings."""
    model, cache, parallel = vllm_config.model_config, vllm_config.cache_config, vllm_config.parallel_config
    if model.hf_config.model_type != "qwen3_moe" or model.dtype != torch.bfloat16:
        raise ValueError("KV QDQ reference currently requires plain BF16 Qwen3 MoE")
    if getattr(model, "runner_type", "generate") != "generate":
        raise ValueError("KV QDQ reference supports the generation runner only")
    if cache.cache_dtype not in ("auto", "bfloat16"):
        raise ValueError("KV QDQ reference must keep BF16 cache storage")
    for name in (
        "tensor_parallel_size",
        "data_parallel_size",
        "pipeline_parallel_size",
        "prefill_context_parallel_size",
        "decode_context_parallel_size",
    ):
        if getattr(parallel, name, 1) != 1:
            raise ValueError("KV QDQ reference currently requires single-rank execution")
    for name in ("lora_config", "speculative_config", "kv_transfer_config", "quant_config"):
        if getattr(vllm_config, name, None) is not None:
            raise ValueError("KV QDQ reference does not support LoRA, speculation, KV transfer or W/A quantization")
    if getattr(cache, "enable_prefix_caching", False):
        raise ValueError("KV QDQ prefix-cache sharing needs separate validation")
