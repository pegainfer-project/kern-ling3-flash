#!/usr/bin/env python3
"""Emit analytical `op_specs.json` for `gpu-roofline` scoring of Ling-3.0-flash-fp4.

Produces SOLAR-style minimum algorithmic HBM bytes (read/write separated) and FLOPs
for every operator in `serve.json` so `roofline_report.py` computes accurate practical
`%SOL` and recoverable GPU time with zero `NEEDS-SPEC` blind spots.

For polymorphic cuBLAS ops (`gemm_bf16`, `gemm_bf16_f32`) whose shapes vary across calls
(e.g., 40 tiny 512x2560 MoE routers + 1-4 huge 157184x2560 `lm_head` calls), exact
per-scenario totals are computed when `--bench` or `--manifest` is supplied, and exact
`per_scenario` formulas are also emitted as fallback.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

# Model architecture constants (Ling-3.0-flash-fp4 / BailingMoeV3ForCausalLM)
H = 2560
V = 157184
NUM_LAYERS = 42
NUM_KDA_LAYERS = 35
NUM_MLA_LAYERS_MAIN = 7
NUM_EXPERTS = 512
TOP_K = 8
MOE_INTER = 768
SHARED_INTER = 768
DENSE_INTER = 6144
MLA_H = 32
MLA_LAT = 512
MLA_ROPE = 64
MLA_KVDIM = 576
MLA_SLOT_BYTES = 672
KDA_H = 32
KDA_D = 128
KDA_STATE_BYTES = KDA_H * KDA_D * KDA_D * 4  # 2,097,152 B/layer/seq
KDA_QKV = 12288


def _e_act_expr(mvar: str) -> str:
    """Expected unique active experts out of 512 for `mvar * 8` routing draws."""
    return f"(512 * (1 - (511 / 512) ** ({mvar} * 8)))"


def build_base_specs() -> dict[str, Any]:
    ops: dict[str, dict[str, Any]] = {}

    # 1. Routed MXFP4 MoE (E=512, top_k=8, group-32 UE8M0 -> 17/32 bytes/param)
    for rv, mvar in (("tokens", "tokens"), ("seqs", "groups")):
        e_act = _e_act_expr(mvar)
        ops[f"moe_gate_up_swiglu_{rv}"] = {
            "op_class": "grouped_gemm",
            "dtype": "nvfp4",
            "bytes_read": f"{mvar} * 2560 * 2 + {e_act} * 1536 * 2560 * 17 / 32",
            "bytes_write": f"{mvar} * 8 * 768 * 2",
            "flops": f"2 * {mvar} * 8 * 1536 * 2560",
            "mma_m": f"max(16, ({mvar} * 8) / max(1, {e_act}))",
            "is_fusable_glue": False,
        }
        ops[f"moe_down_{rv}"] = {
            "op_class": "grouped_gemm",
            "dtype": "nvfp4",
            "bytes_read": f"{mvar} * 8 * 768 * 2 + {e_act} * 2560 * 768 * 17 / 32",
            "bytes_write": f"{mvar} * 8 * 2560 * 2",
            "flops": f"2 * {mvar} * 8 * 2560 * 768",
            "mma_m": f"max(16, ({mvar} * 8) / max(1, {e_act}))",
            "is_fusable_glue": False,
        }
        ops[f"moe_route_{rv}"] = {
            "op_class": "elementwise_rw",
            "dtype": "fp32",
            "bytes_read": f"{mvar} * 512 * 4 + 512 * 4",
            "bytes_write": f"{mvar} * 8 * 8",
            "flops": "0",
            "is_fusable_glue": True,
        }
        ops[f"moe_bucket_scan_{rv}"] = {
            "op_class": "elementwise_rw",
            "dtype": "fp32",
            "bytes_read": f"{mvar} * 8 * 4",
            "bytes_write": "513 * 4 + 512 * 8",
            "flops": "0",
            "is_fusable_glue": True,
        }
        ops[f"moe_bucket_scatter_{rv}"] = {
            "op_class": "elementwise_rw",
            "dtype": "fp32",
            "bytes_read": f"{mvar} * 8 * 4 + 512 * 4",
            "bytes_write": f"{mvar} * 8 * 8",
            "flops": "0",
            "is_fusable_glue": True,
        }
        ops[f"moe_combine_add_{rv}"] = {
            "op_class": "elementwise_rw",
            "dtype": "bf16",
            "bytes_read": f"{mvar} * 8 * 2560 * 2 + {mvar} * 2560 * 4 + {mvar} * 8 * 4",
            "bytes_write": f"{mvar} * 2560 * 2",
            "flops": "0",
            "is_fusable_glue": True,
        }

    # 2. FP8 E4M3 128x128 block-quantized GEMMs
    fp8_shapes_tokens = [
        (20480, 2560),
        (2560, 4096),
        (6144, 2560),
        (12288, 2560),
        (2560, 6144),
        (1536, 2560),
        (2560, 768),
        (2560, 5120),
    ]
    for N, K in fp8_shapes_tokens:
        scale_b = (N // 128) * (K // 128)
        ops[f"fp8_mm_{N}x{K}_tokens"] = {
            "op_class": "gemm",
            "dtype": "fp8",
            "bytes_read": f"tokens * {K} * 2 + {N * K} + {scale_b}",
            "bytes_write": f"tokens * {N} * 2",
            "flops": f"2 * tokens * {N} * {K}",
            "mma_m": "tokens",
            "is_fusable_glue": False,
        }

    fp8_shapes_seqs = [
        (2560, 5120),
        (6144, 2560),
        (2560, 4096),
        (1536, 2560),
        (2560, 768),
    ]
    for N, K in fp8_shapes_seqs:
        scale_b = (N // 128) * (K // 128)
        ops[f"fp8_mm_{N}x{K}_seqs"] = {
            "op_class": "gemm",
            "dtype": "fp8",
            "bytes_read": f"groups * {K} * 2 + {N * K} + {scale_b}",
            "bytes_write": f"groups * {N} * 2",
            "flops": f"2 * groups * {N} * {K}",
            "mma_m": "groups",
            "is_fusable_glue": False,
        }

    # 3. KDA (Kimi Delta Attention) ops
    ops["kda_conv1d_prefill"] = {
        "op_class": "elementwise_rw",
        "dtype": "bf16",
        "bytes_read": "tokens * 12288 * 2 + 12288 * 4 * 2 + 3 * 12288 * 2",
        "bytes_write": "tokens * 12288 * 2 + 3 * 12288 * 2",
        "flops": "0",
        "is_fusable_glue": True,
    }
    ops["kda_conv1d_decode"] = {
        "op_class": "elementwise_rw",
        "dtype": "bf16",
        "bytes_read": "groups * 12288 * 2 + 12288 * 4 * 2 + groups * 3 * 12288 * 2",
        "bytes_write": "groups * 12288 * 2 + groups * 3 * 12288 * 2",
        "flops": "0",
        "is_fusable_glue": True,
    }
    ops["kda_conv1d_verify"] = {
        "op_class": "elementwise_rw",
        "dtype": "bf16",
        "bytes_read": "tokens * 12288 * 2 + 12288 * 4 * 2 + groups * 3 * 12288 * 2",
        "bytes_write": "tokens * 12288 * 2 + tokens * 12288 * 2",
        "flops": "0",
        "is_fusable_glue": True,
    }
    ops["kda_conv1d_commit"] = {
        "op_class": "elementwise_rw",
        "dtype": "bf16",
        "bytes_read": "35 * tokens * 12288 * 2 + 35 * groups * 2 * 12288 * 2",
        "bytes_write": "35 * groups * 3 * 12288 * 2",
        "flops": "0",
        "is_fusable_glue": True,
    }
    # Chunkwise WY KDA prefill can use BF16 Tensor Cores (6 * H * D * D FLOPs/tok)
    ops["kda_recurrent_prefill"] = {
        "op_class": "gemm",
        "dtype": "bf16",
        "bytes_read": f"{KDA_STATE_BYTES} + tokens * (12288 + 4096 + 32) * 2 + 4096 * 4",
        "bytes_write": f"{KDA_STATE_BYTES} + tokens * 4096 * 2",
        "flops": f"6 * tokens * {KDA_H} * {KDA_D} * {KDA_D}",
        "mma_m": "min(64, tokens)",
        "is_fusable_glue": False,
    }
    ops["kda_decode_step"] = {
        "op_class": "elementwise_rw",
        "dtype": "fp32",
        "bytes_read": f"groups * {KDA_STATE_BYTES} + groups * (12288 + 4096 + 32) * 2 + 4096 * 4",
        "bytes_write": f"groups * {KDA_STATE_BYTES} + groups * 4096 * 2",
        "flops": f"6 * groups * {KDA_H} * {KDA_D} * {KDA_D}",
        "is_fusable_glue": False,
    }
    # Algorithmic floor for speculative KDA verify: read S once, write final S once per seq
    ops["kda_verify_step"] = {
        "op_class": "elementwise_rw",
        "dtype": "fp32",
        "bytes_read": f"groups * {KDA_STATE_BYTES} + tokens * (12288 + 4096 + 32) * 2 + 4096 * 4",
        "bytes_write": f"groups * {KDA_STATE_BYTES} + tokens * 4096 * 2",
        "flops": f"6 * tokens * {KDA_H} * {KDA_D} * {KDA_D}",
        "is_fusable_glue": False,
    }
    ops["kda_state_commit"] = {
        "op_class": "elementwise_rw",
        "dtype": "fp32",
        "bytes_read": f"35 * groups * {KDA_STATE_BYTES}",
        "bytes_write": f"35 * groups * {KDA_STATE_BYTES}",
        "flops": "0",
        "is_fusable_glue": True,
    }

    # 4. Gated MLA ops (absorbed, FP8 E4M3 paged KV cache = 672 B/tok/layer)
    ops["mla_attn_prefill"] = {
        "op_class": "attention",
        "dtype": "bf16",
        "bytes_read": f"tokens * {MLA_H} * {MLA_KVDIM} * 2 + (context + rows) * {MLA_SLOT_BYTES}",
        "bytes_write": f"tokens * {MLA_H} * {MLA_LAT} * 2",
        "flops": f"2 * tokens * {MLA_H} * (context + rows / 2) * ({MLA_KVDIM} + {MLA_LAT})",
        "mma_m": "rows",
        "is_fusable_glue": False,
    }
    for rv, mvar in (("tokens", "tokens"), ("seqs", "groups")):
        ops[f"mla_attn_split_{rv}"] = {
            "op_class": "attention",
            "dtype": "bf16",
            "bytes_read": f"{mvar} * {MLA_H} * {MLA_KVDIM} * 2 + (sum_context + {mvar}) * {MLA_SLOT_BYTES}",
            "bytes_write": f"{mvar} * {MLA_H} * {MLA_LAT} * 2",
            "flops": f"2 * {mvar} * {MLA_H} * max(1, context + rows) * ({MLA_KVDIM} + {MLA_LAT})",
            "mma_m": "max(16, rows * 32)",
            "is_fusable_glue": False,
        }
        ops[f"mla_attn_reduce_{rv}"] = {
            "op_class": "elementwise_rw",
            "dtype": "fp32",
            "bytes_read": f"{mvar} * {MLA_H} * 16 * ({MLA_LAT} + 2) * 4",
            "bytes_write": f"{mvar} * {MLA_H} * {MLA_LAT} * 2",
            "flops": "0",
            "is_fusable_glue": True,
        }
        ops[f"mla_kv_cache_{rv}"] = {
            "op_class": "elementwise_rw",
            "dtype": "bf16",
            "bytes_read": f"{mvar} * {MLA_KVDIM} * 2 + 512 * 2",
            "bytes_write": f"{mvar} * {MLA_SLOT_BYTES}",
            "flops": "0",
            "is_fusable_glue": True,
        }
        ops[f"mla_q_absorb_{rv}"] = {
            "op_class": "gemm",
            "dtype": "bf16",
            "bytes_read": f"{mvar} * 32 * 128 * 2 + 32 * 128 * 512 * 2",
            "bytes_write": f"{mvar} * 32 * 512 * 2",
            "flops": f"2 * {mvar} * 32 * 128 * 512",
            "mma_m": mvar,
            "is_fusable_glue": False,
        }
        ops[f"mla_q_rope_{rv}"] = {
            "op_class": "elementwise_rw",
            "dtype": "bf16",
            "bytes_read": f"{mvar} * 32 * 64 * 2",
            "bytes_write": f"{mvar} * 32 * 64 * 2",
            "flops": "0",
            "is_fusable_glue": True,
        }
        ops[f"mla_v_up_gate_{rv}"] = {
            "op_class": "gemm",
            "dtype": "bf16",
            "bytes_read": f"{mvar} * 32 * 512 * 2 + 32 * 512 * 128 * 2 + {mvar} * 32 * 2",
            "bytes_write": f"{mvar} * 32 * 128 * 2",
            "flops": f"2 * {mvar} * 32 * 512 * 128",
            "mma_m": mvar,
            "is_fusable_glue": False,
        }

    # 5. Basic BF16 elementwise & normalization glue
    for rv, mvar in (("tokens", "tokens"), ("seqs", "groups")):
        ops[f"embed_{rv}"] = {
            "op_class": "elementwise_rw",
            "dtype": "bf16",
            "bytes_read": f"{mvar} * 2560 * 2 + {mvar} * 8",
            "bytes_write": f"{mvar} * 2560 * 2",
            "flops": "0",
            "is_fusable_glue": True,
        }
        ops[f"rms_norm_{rv}"] = {
            "op_class": "elementwise_rw",
            "dtype": "bf16",
            "bytes_read": f"{mvar} * 2560 * 2 + 2560 * 2",
            "bytes_write": f"{mvar} * 2560 * 2",
            "flops": "0",
            "is_fusable_glue": True,
        }
        ops[f"add_rms_norm_{rv}"] = {
            "op_class": "elementwise_rw",
            "dtype": "bf16",
            "bytes_read": f"{mvar} * 2560 * 4 + 2560 * 2",
            "bytes_write": f"{mvar} * 2560 * 4",
            "flops": "0",
            "is_fusable_glue": True,
        }
        ops[f"eh_cat_norm_{rv}"] = {
            "op_class": "elementwise_rw",
            "dtype": "bf16",
            "bytes_read": f"{mvar} * 5120 * 2 + 5120 * 2",
            "bytes_write": f"{mvar} * 5120 * 2",
            "flops": "0",
            "is_fusable_glue": True,
        }
        ops[f"silu_mul_shared_{rv}"] = {
            "op_class": "elementwise_rw",
            "dtype": "bf16",
            "bytes_read": f"{mvar} * 1536 * 2",
            "bytes_write": f"{mvar} * 768 * 2",
            "flops": "0",
            "is_fusable_glue": True,
        }
        ops[f"sample_{rv}"] = {
            "op_class": "elementwise_rw",
            "dtype": "fp32",
            "bytes_read": f"{mvar} * {V} * 4",
            "bytes_write": f"{mvar} * 8",
            "flops": "0",
            "is_fusable_glue": False,
        }

    ops["argmax_seqs"] = {
        "op_class": "elementwise_rw",
        "dtype": "fp32",
        "bytes_read": f"groups * {V} * 4",
        "bytes_write": "groups * 8",
        "flops": "0",
        "is_fusable_glue": False,
    }
    ops["add_h_tokens"] = {
        "op_class": "elementwise_rw",
        "dtype": "bf16",
        "bytes_read": "tokens * 2560 * 4",
        "bytes_write": "tokens * 2560 * 2",
        "flops": "0",
        "is_fusable_glue": True,
    }
    ops["silu_mul_dense_tokens"] = {
        "op_class": "elementwise_rw",
        "dtype": "bf16",
        "bytes_read": f"tokens * {2 * DENSE_INTER} * 2",
        "bytes_write": f"tokens * {DENSE_INTER} * 2",
        "flops": "0",
        "is_fusable_glue": True,
    }
    ops["copy_last_row"] = {
        "op_class": "elementwise_rw",
        "dtype": "bf16",
        "bytes_read": "2560 * 2",
        "bytes_write": "2560 * 2",
        "flops": "0",
        "is_fusable_glue": True,
    }
    ops["kda_o_norm_tokens"] = {
        "op_class": "elementwise_rw",
        "dtype": "bf16",
        "bytes_read": "tokens * 4096 * 4 + 128 * 2",
        "bytes_write": "tokens * 4096 * 2",
        "flops": "0",
        "is_fusable_glue": True,
    }

    # 6. MTP glue ops
    for name in (
        "mtp_prefill_build",
        "mtp_prefill_save_carry",
        "mtp_decode_prep",
        "mtp_decode_save_carry",
        "mtp_round_draft_prep",
        "mtp_round_draft_next",
        "mtp_spec_count_and_commit",
    ):
        mvar = "tokens" if name == "mtp_prefill_build" else "groups"
        ops[name] = {
            "op_class": "elementwise_rw",
            "dtype": "bf16",
            "bytes_read": f"{mvar} * 2560 * 2",
            "bytes_write": f"{mvar} * 2560 * 2",
            "flops": "0",
            "is_fusable_glue": True,
        }
    for name in ("mtp_splice_verify", "mtp_splice_verify_k1", "mtp_expand_sampling"):
        ops[name] = {
            "op_class": "elementwise_rw",
            "dtype": "fp32",
            "bytes_read": "tokens * 16",
            "bytes_write": "tokens * 32",
            "flops": "0",
            "is_fusable_glue": True,
            "launch_only": True,
        }

    # 7. Fallback polymorphic cuBLAS ops (per-scenario exact overrides populated when --manifest/--bench given)
    ops["gemm_bf16_f32"] = {
        "op_class": "gemm",
        "dtype": "bf16",
        "bytes_read": f"40 * (tokens * 2560 * 2 + 512 * 2560 * 2) + (tokens * 2560 * 2 + {V} * 2560 * 2)",
        "bytes_write": f"40 * tokens * 512 * 4 + tokens * {V} * 4",
        "flops": f"40 * 2 * tokens * 512 * 2560 + 2 * tokens * {V} * 2560",
        "mma_m": "tokens",
        "per_scenario": True,
        "is_fusable_glue": False,
    }
    ops["lm_head_bf16_f32"] = {
        "op_class": "gemm",
        "dtype": "bf16",
        "bytes_read": f"groups * 2560 * 2 + {V} * 2560 * 2",
        "bytes_write": f"groups * {V} * 4",
        "flops": f"2 * groups * {V} * 2560",
        "mma_m": "groups",
        "per_scenario": True,
        "is_fusable_glue": False,
    }
    for rv, mvar in (("seqs", "groups"), ("tokens", "tokens")):
        ops[f"lm_head_int8_{rv}"] = {
            "op_class": "gemm",
            "dtype": "bf16",
            "bytes_read": f"{mvar} * 2560 * 2 + {V} * 2560 + {V} * 4",
            "bytes_write": f"{mvar} * {V} * 4",
            "flops": f"2 * {mvar} * {V} * 2560",
            "mma_m": mvar,
            "per_scenario": True,
            "is_fusable_glue": False,
        }
    ops["lm_head_int4_seqs"] = {
        "op_class": "gemm",
        "dtype": "bf16",
        "bytes_read": f"groups * 2560 * 2 + {V} * 1280 + {V} * 80 * 2",
        "bytes_write": f"groups * {V} * 4",
        "flops": f"2 * groups * {V} * 2560",
        "mma_m": "groups",
        "per_scenario": True,
        "is_fusable_glue": False,
    }
    ops["lm_head_int4_argmax_seqs"] = {
        "op_class": "gemm",
        "dtype": "bf16",
        "bytes_read": f"groups * 2560 * 2 + {V} * 1280 + {V} * 20 * 2",
        "bytes_write": "groups * 8",
        "flops": f"2 * groups * {V} * 2560",
        "mma_m": "groups",
        "per_scenario": True,
        "is_fusable_glue": False,
    }
    for rv, mvar in (("tokens", "tokens"), ("seqs", "groups")):
        ops[f"gemm_bf16_32x2560_{rv}"] = {
            "op_class": "gemm",
            "dtype": "bf16",
            "bytes_read": f"{mvar} * 2560 * 2 + 32 * 2560 * 2",
            "bytes_write": f"{mvar} * 32 * 2",
            "flops": f"2 * {mvar} * 32 * 2560",
            "mma_m": mvar,
            "is_fusable_glue": False,
        }
        ops[f"gemm_bf16_f32_{rv}"] = {
            "op_class": "gemm",
            "dtype": "bf16",
            "bytes_read": f"{mvar} * 2560 * 2 + 256 * 2560 * 2",
            "bytes_write": f"{mvar} * 256 * 4",
            "flops": f"2 * {mvar} * 256 * 2560",
            "mma_m": mvar,
            "per_scenario": True,
            "is_fusable_glue": False,
        }
    ops["gemm_bf16"] = {
        "op_class": "gemm",
        "dtype": "bf16",
        "bytes_read": "35 * (tokens * 2560 * 2 + 32 * 2560 * 2) + 8 * (tokens * 2560 * 2 + 608 * 2560 * 2)",
        "bytes_write": "35 * tokens * 32 * 2 + 8 * tokens * 608 * 2",
        "flops": "35 * 2 * tokens * 32 * 2560 + 8 * 2 * tokens * 608 * 2560",
        "mma_m": "tokens",
        "per_scenario": True,
        "is_fusable_glue": False,
    }

    return {
        "schema_version": 1,
        "constants": {
            "hidden": H,
            "vocab": V,
            "num_experts": NUM_EXPERTS,
            "top_k": TOP_K,
            "moe_inter": MOE_INTER,
            "mla_heads": MLA_H,
            "kda_heads": KDA_H,
        },
        "ops": ops,
        "patterns": {},
        "by_scenario": {},
    }


def _resolve_arg(arg: dict[str, Any], vars_map: dict[str, int]) -> int:
    if "i32" in arg:
        return int(arg["i32"])
    if "var" in arg:
        return int(vars_map[arg["var"]])
    raise ValueError(f"Unsupported arg for GEMM shape: {arg}")


def populate_by_scenario_from_manifest(
    specs: dict[str, Any],
    manifest: dict[str, Any],
    bench: dict[str, Any] | None = None,
) -> None:
    """Populate exact `by_scenario` specs for polymorphic `gemm_bf16` and `gemm_bf16_f32`."""
    programs = manifest.get("programs", {})

    # Collect (scenario_id, program_name, vars_map) pairs from bench if provided.
    scenarios: list[tuple[str, str, dict[str, int]]] = []
    if bench is not None:
        for sc in bench.get("scenarios", []):
            sid = sc["scenario"]["id"]
            pname = sc.get("program", "")
            vmap = {k: int(v) for k, v in sc.get("vars", {}).items()}
            if pname in programs:
                scenarios.append((sid, pname, vmap))

    for sid, pname, vmap in scenarios:
        prog = programs[pname]
        by_op: dict[str, dict[str, float]] = {}
        for c in prog.get("calls", []):
            op = c["op"]
            if op in ("lm_head_int8_seqs", "lm_head_int8_tokens", "lm_head_int4_seqs", "lm_head_int4_argmax_seqs"):
                args = c["args"]
                # Signature: [A, W, S, out, M, N, K]
                M = _resolve_arg(args[4], vmap)
                N = _resolve_arg(args[5], vmap)
                K = _resolve_arg(args[6], vmap)
                if op == "lm_head_int4_argmax_seqs":
                    br = M * K * 2 + N * (K // 2) + N * (K // 128) * 2
                    bw = M * 8
                elif op == "lm_head_int4_seqs":
                    br = M * K * 2 + N * (K // 2) + N * (K // 32) * 2
                    bw = M * N * 4
                else:
                    br = M * K * 2 + N * K + N * 4
                    bw = M * N * 4
                fl = 2 * M * N * K
                acc = by_op.setdefault(op, {"br": 0.0, "bw": 0.0, "fl": 0.0, "max_m": 1.0, "calls": 0.0})
                acc["br"] += br
                acc["bw"] += bw
                acc["fl"] += fl
                acc["max_m"] = max(acc["max_m"], float(M))
                acc["calls"] += 1.0
                continue
            if op not in ("gemm_bf16", "gemm_bf16_f32", "gemm_bf16_f32_tokens", "gemm_bf16_f32_seqs", "lm_head_bf16_f32", "gemm_bf16_32x2560_tokens", "gemm_bf16_32x2560_seqs"):
                continue
            args = c["args"]
            # Signature: [A, B, C, M, N, K]
            M = _resolve_arg(args[3], vmap)
            N = _resolve_arg(args[4], vmap)
            K = _resolve_arg(args[5], vmap)
            out_elem = 4 if op in ("gemm_bf16_f32", "gemm_bf16_f32_tokens", "gemm_bf16_f32_seqs", "lm_head_bf16_f32") else 2
            br = M * K * 2 + N * K * 2
            bw = M * N * out_elem
            fl = 2 * M * N * K
            acc = by_op.setdefault(op, {"br": 0.0, "bw": 0.0, "fl": 0.0, "max_m": 1.0, "calls": 0.0})
            acc["br"] += br
            acc["bw"] += bw
            acc["fl"] += fl
            acc["max_m"] = max(acc["max_m"], float(M))
            acc["calls"] += 1.0

        sc_map = specs["by_scenario"].setdefault(sid, {})
        for op, acc in by_op.items():
            sc_map[op] = {
                "op_class": "gemm",
                "dtype": "bf16",
                "bytes_read": int(acc["br"]),
                "bytes_write": int(acc["bw"]),
                "flops": int(acc["fl"]),
                "mma_m": int(acc["max_m"]),
                "launches_per_call": 1,
                "per_scenario": True,
                "is_fusable_glue": False,
            }


def main() -> None:
    ap = argparse.ArgumentParser(description="Emit gpu-roofline op_specs.json for Ling-3.0-flash-fp4")
    ap.add_argument("--manifest", type=Path, default=None, help="Optional serve.json for exact per-scenario cuBLAS specs")
    ap.add_argument("--bench", type=Path, default=None, help="Optional kern bench JSON to resolve scenario IDs")
    ap.add_argument("--out", type=Path, default=Path(".kern/optimize/op_specs.json"), help="Output op_specs.json path")
    args = ap.parse_args()

    specs = build_base_specs()
    if args.manifest and args.manifest.is_file():
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        bench = json.loads(args.bench.read_text(encoding="utf-8")) if (args.bench and args.bench.is_file()) else None
        populate_by_scenario_from_manifest(specs, manifest, bench)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(specs, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out} ({len(specs['ops'])} ops, {len(specs['by_scenario'])} scenario overrides)")


if __name__ == "__main__":
    main()
