#!/usr/bin/env python3
"""Self-contained kern schema v7 manifest generator for Ling-3.0-flash-fp4.

Emits a complete single-GPU serving manifest with:
  - 42 main layers: 35 KDA (FP32 state, safe_gate=-5) + 7 Gated MLA (FP8 E4M3 paged KV)
  - 2 dense MLP layers + 40 MoE layers (512 MXFP4 routed experts, top-8 noaux_tc, 1 FP8 shared expert,
    per-layer Bailing V3 SwiGLU clamping)
  - 1 MTP layer (layer 42, Gated MLA + MoE) wired into:
      * `prefill` (`groups=1, rows=tokens`): target forward + last-row sample + MTP KV populate
      * `decode`  (`groups=max_seqs, rows=1`, graph): target forward + sample + MTP KV catch-up
      * `round`   (`groups=max_seqs, rows=2`, graph): MTP k=1 draft -> target verify (rows=2) ->
                  exact sampling & prefix accept -> KDA/conv/MTP state commit

Self-contained: stdlib only, no import of `$KERN/tools`.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tomllib
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

# Fixed architectural constants (validated against checkpoint config.json when supplied).
PAGE_SIZE = 16
MLA_SLOT_BYTES = 672
NUM_MLA_LAYERS = 8               # 7 main + 1 MTP
KV_BYTES_PER_TOKEN = NUM_MLA_LAYERS * MLA_SLOT_BYTES  # 5376
NUM_KDA_LAYERS = 35
KDA_LINE_BYTES = 2170880         # 32*128*128*4 (FP32 S) + 3*12288*2 (BF16 conv)
KDA_BYTES_PER_SEQ = NUM_KDA_LAYERS * KDA_LINE_BYTES   # 75,980,800
MTP_CARRY_BYTES = 2560 * 2       # 5120
MLA_SPLITS = 8
MLA_KV_CHUNK = 24576
MLA_UNABS_MIN_TOKENS = 256


def _ceil_div(expr: Any, divisor: int) -> dict[str, Any]:
    return {"ceil_div": [expr, divisor]}


def _mul(expr: Any, factor: int) -> dict[str, Any]:
    return {"mul": [expr, factor]}


def _clamp(expr: Any, start: int, length: int) -> dict[str, Any]:
    return {"clamp": [expr, start, length]}


def _b(name: str, offset: int | None = None) -> dict[str, Any]:
    return {"buf": name} if offset is None else {"buf": name, "offset": offset}


def _s(name: str) -> dict[str, Any]:
    return {"state": name}


def _v(name: str) -> dict[str, Any]:
    return {"var": name}


def _i32(val: int) -> dict[str, Any]:
    return {"i32": val}


def _f32(val: float) -> dict[str, Any]:
    return {"f32": val}


class ManifestBuilder:
    """Minimal, self-contained helper for constructing kern schema v7 manifests."""

    def __init__(self, model: str, *, topology: dict[str, Any] | None = None, chat: dict[str, Any] | None = None):
        self.doc: dict[str, Any] = {
            "schema_version": 7,
            "model": model,
            "vars": {},
            "states": {},
            "buffers": {},
            "modules": {},
            "ops": {},
            "programs": {},
        }
        if topology:
            self.doc["topology"] = topology
        if chat:
            self.doc["chat"] = chat

    def var(self, name: str, max_val: int, *, axis: str | None = None) -> None:
        entry: dict[str, Any] = {"max": max_val}
        if axis is not None:
            entry["axis"] = axis
        self.doc["vars"][name] = entry

    def state(self, name: str, **spec: Any) -> None:
        self.doc["states"][name] = spec

    def buffer(self, name: str, dtype: str, shape: list[int | str], kind: str, **extra: Any) -> None:
        entry: dict[str, Any] = {"dtype": dtype, "shape": shape, "kind": kind}
        entry.update(extra)
        self.doc["buffers"][name] = entry

    def module_from_index(self, name: str, build_index: dict[str, Any], *, mod_key: str | None = None) -> None:
        key = mod_key or name
        rec = build_index["modules"][key]
        self.doc["modules"][name] = {
            "source": Path(rec["artifact"]).name,
            "sha256": rec["sha256"],
        }

    def op(
        self,
        name: str,
        params: list[str],
        launches: list[dict[str, Any]],
        *,
        scratch: dict[str, Any] | None = None,
    ) -> None:
        imp: dict[str, Any] = {"launches": launches}
        if scratch:
            imp["scratch"] = scratch
        self.doc["ops"][name] = {"params": params, "impl": imp}

    def program(self, name: str, calls: list[dict[str, Any]], **meta: Any) -> None:
        entry = dict(meta)
        entry["calls"] = calls
        self.doc["programs"][name] = entry

    def to_dict(self) -> dict[str, Any]:
        return self.doc


def build_manifest(
    model_cfg: dict[str, Any],
    precision_cfg: dict[str, Any],
    build_index: dict[str, Any],
    profile: str,
    checkpoint_cfg: dict[str, Any] | None,
) -> dict[str, Any]:
    prof = model_cfg["profiles"][profile]
    cfg = checkpoint_cfg or {}

    H = int(cfg.get("hidden_size", 2560))
    V = int(cfg.get("vocab_size", 157184))
    num_layers = int(cfg.get("num_hidden_layers", 42))
    num_mtp = int(cfg.get("num_nextn_predict_layers", 1))
    layer_group_size = int(cfg.get("layer_group_size", 6))
    first_k_dense = int(cfg.get("first_k_dense_replace", 2))
    dense_inter = int(cfg.get("intermediate_size", 6144))
    moe_inter = int(cfg.get("moe_intermediate_size", 768))
    shared_inter = int(cfg.get("moe_shared_expert_intermediate_size", 768))
    num_experts = int(cfg.get("num_experts", 512))
    top_k = int(cfg.get("num_experts_per_tok", 8))
    num_heads = int(cfg.get("num_attention_heads", 32))
    eps = float(cfg.get("rms_norm_eps", 1e-6))

    expert_swiglu_limits = list(cfg.get("expert_swiglu_limit_list", [0] * 35 + [4] * 7))
    share_swiglu_limits = list(cfg.get("share_expert_swiglu_limit_list", [0] * 34 + [5] * 6 + [7] * 2))

    assert H == 2560 and num_layers == 42 and num_mtp == 1
    assert num_experts == 512 and top_k == 8 and num_heads == 32
    assert moe_inter == 768 and shared_inter == 768 and dense_inter == 6144

    max_seqs = int(prof.get("max_seqs", 16))
    max_chunk = int(prof.get("max_chunk", 2048))
    max_context = int(prof.get("max_context", 32768))
    max_blocks = (max_context + PAGE_SIZE - 1) // PAGE_SIZE
    max_spec_rows = 4
    max_spec_k = max_spec_rows - 1
    max_round_rows = max_seqs * max_spec_rows

    mb = ManifestBuilder(
        model_cfg["model"]["name"],
        topology=prof.get("topology") or None,
    )

    # ------------------------------------------------------------------------
    # 1. Vars & States
    # ------------------------------------------------------------------------
    mb.var("tokens", max_chunk, axis="rows")
    mb.var("seqs", max_seqs, axis="groups")
    mb.var("ctx", max_context)

    mb.state("kv", bytes_per_token=KV_BYTES_PER_TOKEN)
    mb.state("kda", bytes_per_seq=KDA_BYTES_PER_SEQ)
    mb.state("mtp_carry", bytes_per_seq=MTP_CARRY_BYTES)

    # ------------------------------------------------------------------------
    # 2. Protocol Input & Output Buffers
    # ------------------------------------------------------------------------
    mb.buffer("token_ids", "i64", ["tokens"], "input", fill="token", domain={"min": 0, "max": V - 1})
    mb.buffer("positions", "i64", ["tokens"], "input", fill="position", domain={"min": 0, "max": max_context - 1})
    mb.buffer("slot_mapping", "i64", ["tokens"], "input", fill="slot", domain={"index_into": "kv"})
    mb.buffer("block_table", "i32", ["seqs", max_blocks], "input", domain={"index_into": "kv", "stride": PAGE_SIZE})
    mb.buffer("seq_lens", "i32", ["seqs"], "input", fill="seq_len", domain={"min": 1, "max": max_context})
    mb.buffer("kda_lines", "i32", [NUM_KDA_LAYERS, "seqs"], "input", domain={"index_into": "kda", "stride": KDA_LINE_BYTES})
    mb.buffer("mtp_lines", "i32", [1, "seqs"], "input", domain={"index_into": "mtp_carry", "stride": MTP_CARRY_BYTES})

    # Sampling fills (all 5 required by kern serving protocol for stochastic sampling)
    mb.buffer("temperature", "f32", ["seqs"], "input", fill="temperature", domain={"min": 0.0})
    mb.buffer("top_k", "i32", ["seqs"], "input", fill="top_k", domain={"min": 0})
    mb.buffer("top_p", "f32", ["seqs"], "input", fill="top_p", domain={"min": 0.0, "max": 1.0})
    mb.buffer("min_p", "f32", ["seqs"], "input", fill="min_p", domain={"min": 0.0, "max": 1.0})
    mb.buffer("seed", "i64", ["seqs"], "input", fill="seed")

    # Outputs
    mb.buffer("next_token", "i64", ["seqs"], "output", fill="tokens", domain={"min": 0, "max": V - 1})
    mb.buffer("round_tokens", "i64", ["seqs", 2], "output", fill="tokens", domain={"min": 0, "max": V - 1})
    mb.buffer("round_tokens_k3", "i64", ["seqs", 4], "output", fill="tokens", domain={"min": 0, "max": V - 1})
    mb.buffer("round_count", "i32", ["seqs"], "output", fill="count", domain={"min": 1, "max": max_spec_rows})

    # ------------------------------------------------------------------------
    # 3. Workspaces
    # ------------------------------------------------------------------------
    mb.buffer("hidden", "bf16", ["tokens", H], "workspace")
    mb.buffer("h_norm", "bf16", ["tokens", H], "workspace")
    mb.buffer("h_final", "bf16", ["tokens", H], "workspace")
    mb.buffer("last_h", "bf16", ["seqs", H], "workspace")
    mb.buffer("attn_out", "bf16", ["tokens", H], "workspace")
    mb.buffer("mlp_out", "bf16", ["tokens", H], "workspace")

    # KDA workspaces
    mb.buffer("kda_qkvfg", "bf16", ["tokens", 20480], "workspace")
    mb.buffer("kda_b", "bf16", ["tokens", 32], "workspace")
    mb.buffer("kda_qkv_conv", "bf16", ["tokens", 12288], "workspace")
    mb.buffer("kda_o_normed", "bf16", ["tokens", 4096], "workspace")
    mb.buffer("kda_conv_raw_step", "bf16", [NUM_KDA_LAYERS, max_seqs, max_spec_rows, 12288], "workspace")
    mb.buffer("kda_replay_kvdb", "f32", [NUM_KDA_LAYERS, max_seqs, max_spec_k, 32, 388], "workspace")

    # MLA workspaces
    mb.buffer("mla_q_proj", "bf16", ["tokens", 6144], "workspace")
    mb.buffer("mla_kv_a", "bf16", ["tokens", 576], "workspace")
    mb.buffer("mla_g_raw", "bf16", ["tokens", 32], "workspace")
    mb.buffer("mla_q_abs", "bf16", ["tokens", 32, 576], "workspace")
    mb.buffer("mla_o_lat", "bf16", ["tokens", 32, 512], "workspace")
    mb.buffer("mla_attn_h", "bf16", ["tokens", 4096], "workspace")
    mb.buffer("mla_partial_o", "f32", [max_round_rows, 32, MLA_SPLITS, 512], "workspace")
    mb.buffer("mla_partial_m", "f32", [max_round_rows, 32, MLA_SPLITS], "workspace")
    mb.buffer("mla_partial_l", "f32", [max_round_rows, 32, MLA_SPLITS], "workspace")

    # Dense MLP & Shared Expert & MoE workspaces
    mb.buffer("dense_gu", "bf16", ["tokens", 2 * dense_inter], "workspace")
    mb.buffer("dense_act", "bf16", ["tokens", dense_inter], "workspace")
    mb.buffer("shared_gu", "bf16", ["tokens", 2 * shared_inter], "workspace")
    mb.buffer("shared_act", "bf16", ["tokens", shared_inter], "workspace")
    mb.buffer("router_scores", "f32", ["tokens", num_experts], "workspace")
    mb.buffer("topk_ids", "i32", ["tokens", top_k], "workspace")
    mb.buffer("topk_weights", "f32", ["tokens", top_k], "workspace")
    mb.buffer("expert_offsets", "i32", [num_experts + 1], "workspace")
    mb.buffer("expert_write_pos", "i32", [num_experts], "workspace")
    mb.buffer("active_experts", "i32", [num_experts], "workspace")
    mb.buffer("moe_meta", "i32", [4], "workspace")
    mb.buffer("sorted_tok_idx", "i32", ["tokens", top_k], "workspace")
    mb.buffer("sorted_orig_slot", "i32", ["tokens", top_k], "workspace")
    mb.buffer("moe_inter", "bf16", ["tokens", top_k, moe_inter], "workspace")
    mb.buffer("moe_expert_out", "bf16", ["tokens", top_k, H], "workspace")

    # FP8 activation quant scratch (for Triton W8A8 prefill GEMMs; max K across all FP8 linears = 6144)
    mb.buffer("fp8_aq", "fp8e4m3", ["tokens", 6144], "workspace")
    mb.buffer("fp8_sa", "f32", ["tokens", 48], "workspace")

    # MTP workspaces
    mb.buffer("mtp_tok", "i64", ["tokens"], "workspace")
    mb.buffer("mtp_pos", "i64", ["tokens"], "workspace")
    mb.buffer("mtp_slot", "i64", ["tokens"], "workspace")
    mb.buffer("mtp_h_in", "bf16", ["tokens", H], "workspace")
    mb.buffer("mtp_emb", "bf16", ["tokens", H], "workspace")
    mb.buffer("mtp_eh_cat", "bf16", ["tokens", 2 * H], "workspace")
    mb.buffer("mtp_hidden", "bf16", ["tokens", H], "workspace")
    mb.buffer("mtp_h_norm", "bf16", ["tokens", H], "workspace")
    mb.buffer("mtp_final", "bf16", ["seqs", H], "workspace")
    mb.buffer("mtp_draft_tok", "i64", ["seqs"], "workspace")
    mb.buffer("mtp_draft_toks", "i64", ["seqs", max_spec_k], "workspace")
    mb.buffer("verify_ids", "i64", ["tokens"], "workspace")

    # M = 4 dynamic speculative tree workspaces (round_k3 only)
    mb.buffer("mtp_top4_ids", "i64", ["seqs", 4], "workspace")
    mb.buffer("mtp_top4_probs", "f32", ["seqs", 4], "workspace")
    mb.buffer("mtp_h_stage0", "bf16", ["seqs", H], "workspace")
    mb.buffer("tree_cand_ids", "i64", ["seqs", 5], "workspace")
    mb.buffer("tree_cand_probs", "f32", ["seqs", 5], "workspace")
    mb.buffer("tree_branch", "i32", ["seqs"], "workspace")
    mb.buffer("tree_positions", "i64", ["tokens"], "workspace")
    mb.buffer("tree_topo", "u32", ["seqs"], "workspace")
    mb.buffer("verify_sampled_toks", "i64", ["tokens"], "workspace")
    mb.buffer("tree_win_path", "u32", ["seqs"], "workspace")

    # Round expanded sampling params (size = max_round_rows = 32)
    mb.buffer("row_temperature", "f32", [max_round_rows], "workspace")
    mb.buffer("row_top_k", "i32", [max_round_rows], "workspace")
    mb.buffer("row_top_p", "f32", [max_round_rows], "workspace")
    mb.buffer("row_min_p", "f32", [max_round_rows], "workspace")
    mb.buffer("row_seed", "i64", [max_round_rows], "workspace")
    mb.buffer("row_seq_lens", "i32", [max_round_rows], "workspace")

    # Logits / Scores buffers:
    # ONLY `logits` ends in `logits*` so `kern test e2e-logits` unambiguously binds to it!
    mb.buffer("logits", "f32", ["seqs", V], "workspace")
    mb.buffer("verify_scores", "f32", [max_round_rows, V], "workspace")

    # ------------------------------------------------------------------------
    # 4. Weights (direct safetensors bind, zero load-time duplication!)
    # ------------------------------------------------------------------------
    mb.buffer("word_embeddings", "bf16", [V, H], "weight", bind=[{"tensor": "model.word_embeddings.weight"}])
    mb.buffer("model_norm", "bf16", [H], "weight", bind=[{"tensor": "model.norm.weight"}])
    mb.buffer("lm_head", "bf16", [V, H], "source", bind=[{"tensor": "lm_head.weight"}])
    mb.buffer("lm_head_int8", "i8", [V, H], "carry")
    mb.buffer("lm_head_scale", "f32", [V], "carry")
    mb.buffer("lm_head_int4", "u8", [V, H // 2], "carry")
    mb.buffer("lm_head_int4_scale", "bf16", [V, H // 128], "carry")

    kda_idx_map: dict[int, int] = {}
    mla_idx_map: dict[int, int] = {}
    kda_counter = 0
    mla_counter = 0

    for L in range(num_layers + num_mtp):
        p = f"model.layers.{L}"
        mb.buffer(f"l{L}.in_norm", "bf16", [H], "weight", bind=[{"tensor": f"{p}.input_layernorm.weight"}])
        mb.buffer(f"l{L}.post_norm", "bf16", [H], "weight", bind=[{"tensor": f"{p}.post_attention_layernorm.weight"}])

        is_mla = (L == num_layers) or ((L + 1) % layer_group_size == 0)
        if not is_mla:
            kda_idx_map[L] = kda_counter
            kda_counter += 1
            mb.buffer(
                f"l{L}.kda.qkvfg_w", "fp8e4m3", [20480, H], "weight",
                bind=[
                    {"tensor": f"{p}.attention.q_proj.weight"},
                    {"tensor": f"{p}.attention.k_proj.weight"},
                    {"tensor": f"{p}.attention.v_proj.weight"},
                    {"tensor": f"{p}.attention.f_proj.weight"},
                    {"tensor": f"{p}.attention.g_proj.weight"},
                ],
            )
            mb.buffer(
                f"l{L}.kda.qkvfg_s", "fp8e8m0", [160, H // 128], "weight",
                bind=[
                    {"tensor": f"{p}.attention.q_proj.weight_scale_inv"},
                    {"tensor": f"{p}.attention.k_proj.weight_scale_inv"},
                    {"tensor": f"{p}.attention.v_proj.weight_scale_inv"},
                    {"tensor": f"{p}.attention.f_proj.weight_scale_inv"},
                    {"tensor": f"{p}.attention.g_proj.weight_scale_inv"},
                ],
            )
            mb.buffer(f"l{L}.kda.b_w", "bf16", [32, H], "weight", bind=[{"tensor": f"{p}.attention.b_proj.weight"}])
            mb.buffer(
                f"l{L}.kda.conv_w", "bf16", [12288, 1, 4], "weight",
                bind=[
                    {"tensor": f"{p}.attention.q_conv1d.weight"},
                    {"tensor": f"{p}.attention.k_conv1d.weight"},
                    {"tensor": f"{p}.attention.v_conv1d.weight"},
                ],
            )
            mb.buffer(f"l{L}.kda.A_log", "f32", [32], "weight", bind=[{"tensor": f"{p}.attention.A_log"}])
            mb.buffer(f"l{L}.kda.dt_bias", "f32", [4096], "weight", bind=[{"tensor": f"{p}.attention.dt_bias"}])
            mb.buffer(f"l{L}.kda.o_norm_w", "bf16", [128], "weight", bind=[{"tensor": f"{p}.attention.o_norm.weight"}])
            mb.buffer(f"l{L}.kda.o_w", "fp8e4m3", [H, 4096], "weight", bind=[{"tensor": f"{p}.attention.o_proj.weight"}])
            mb.buffer(f"l{L}.kda.o_s", "fp8e8m0", [H // 128, 32], "weight", bind=[{"tensor": f"{p}.attention.o_proj.weight_scale_inv"}])
        else:
            mla_idx_map[L] = mla_counter
            mla_counter += 1
            mb.buffer(f"l{L}.mla.q_w", "fp8e4m3", [6144, H], "weight", bind=[{"tensor": f"{p}.attention.q_proj.weight"}])
            mb.buffer(f"l{L}.mla.q_s", "fp8e8m0", [48, H // 128], "weight", bind=[{"tensor": f"{p}.attention.q_proj.weight_scale_inv"}])
            mb.buffer(f"l{L}.mla.kv_a_w", "bf16", [576, H], "weight", bind=[{"tensor": f"{p}.attention.kv_a_proj_with_mqa.weight"}])
            mb.buffer(f"l{L}.mla.kv_norm_w", "bf16", [512], "weight", bind=[{"tensor": f"{p}.attention.kv_a_layernorm.weight"}])
            mb.buffer(f"l{L}.mla.kv_b_w", "bf16", [8192, 512], "weight", bind=[{"tensor": f"{p}.attention.kv_b_proj.weight"}])
            mb.buffer(f"l{L}.mla.g_w", "bf16", [32, H], "weight", bind=[{"tensor": f"{p}.attention.g_proj.weight"}])
            mb.buffer(f"l{L}.mla.o_w", "fp8e4m3", [H, 4096], "weight", bind=[{"tensor": f"{p}.attention.dense.weight"}])
            mb.buffer(f"l{L}.mla.o_s", "fp8e8m0", [H // 128, 32], "weight", bind=[{"tensor": f"{p}.attention.dense.weight_scale_inv"}])

        if L < first_k_dense:
            mb.buffer(
                f"l{L}.mlp.gu_w", "fp8e4m3", [2 * dense_inter, H], "weight",
                bind=[
                    {"tensor": f"{p}.mlp.gate_proj.weight"},
                    {"tensor": f"{p}.mlp.up_proj.weight"},
                ],
            )
            mb.buffer(
                f"l{L}.mlp.gu_s", "fp8e8m0", [2 * dense_inter // 128, H // 128], "weight",
                bind=[
                    {"tensor": f"{p}.mlp.gate_proj.weight_scale_inv"},
                    {"tensor": f"{p}.mlp.up_proj.weight_scale_inv"},
                ],
            )
            mb.buffer(f"l{L}.mlp.down_w", "fp8e4m3", [H, dense_inter], "weight", bind=[{"tensor": f"{p}.mlp.down_proj.weight"}])
            mb.buffer(f"l{L}.mlp.down_s", "fp8e8m0", [H // 128, dense_inter // 128], "weight", bind=[{"tensor": f"{p}.mlp.down_proj.weight_scale_inv"}])
        else:
            mb.buffer(f"l{L}.moe.gate_w", "bf16", [num_experts, H], "weight", bind=[{"tensor": f"{p}.mlp.gate.weight"}])
            mb.buffer(f"l{L}.moe.gate_bias", "f32", [num_experts], "weight", bind=[{"tensor": f"{p}.mlp.gate.expert_bias"}])
            mb.buffer(
                f"l{L}.moe.sh_gu_w", "fp8e4m3", [2 * shared_inter, H], "weight",
                bind=[
                    {"tensor": f"{p}.mlp.shared_experts.gate_proj.weight"},
                    {"tensor": f"{p}.mlp.shared_experts.up_proj.weight"},
                ],
            )
            mb.buffer(
                f"l{L}.moe.sh_gu_s", "fp8e8m0", [2 * shared_inter // 128, H // 128], "weight",
                bind=[
                    {"tensor": f"{p}.mlp.shared_experts.gate_proj.weight_scale_inv"},
                    {"tensor": f"{p}.mlp.shared_experts.up_proj.weight_scale_inv"},
                ],
            )
            mb.buffer(f"l{L}.moe.sh_down_w", "fp8e4m3", [H, shared_inter], "weight", bind=[{"tensor": f"{p}.mlp.shared_experts.down_proj.weight"}])
            mb.buffer(f"l{L}.moe.sh_down_s", "fp8e8m0", [H // 128, shared_inter // 128], "weight", bind=[{"tensor": f"{p}.mlp.shared_experts.down_proj.weight_scale_inv"}])

            w13_bind, s13_bind, w2_bind, s2_bind = [], [], [], []
            for e in range(num_experts):
                ep = f"{p}.mlp.experts.{e}"
                w13_bind.append({"tensor": f"{ep}.gate_proj.weight"})
                w13_bind.append({"tensor": f"{ep}.up_proj.weight"})
                s13_bind.append({"tensor": f"{ep}.gate_proj.weight_scale_inv"})
                s13_bind.append({"tensor": f"{ep}.up_proj.weight_scale_inv"})
                w2_bind.append({"tensor": f"{ep}.down_proj.weight"})
                s2_bind.append({"tensor": f"{ep}.down_proj.weight_scale_inv"})
            mb.buffer(f"l{L}.moe.w13_src", "i8", [num_experts, 2 * moe_inter, H // 2], "source", bind=w13_bind)
            mb.buffer(f"l{L}.moe.s13_src", "fp8e8m0", [num_experts, 2 * moe_inter, H // 32], "source", bind=s13_bind)
            mb.buffer(f"l{L}.moe.w2_src", "i8", [num_experts, H, moe_inter // 2], "source", bind=w2_bind)
            mb.buffer(f"l{L}.moe.s2_src", "fp8e8m0", [num_experts, H, moe_inter // 32], "source", bind=s2_bind)
            mb.buffer(f"l{L}.moe.w13", "u32", [num_experts, (2 * moe_inter) // 256, H // 16, 8, 64], "carry")
            mb.buffer(f"l{L}.moe.s13", "fp8e8m0", [num_experts, (2 * moe_inter) // 256, H // 32, 256], "carry")
            mb.buffer(f"l{L}.moe.w2", "u32", [num_experts, H // 256, moe_inter // 16, 8, 64], "carry")
            mb.buffer(f"l{L}.moe.s2", "fp8e8m0", [num_experts, H // 256, moe_inter // 32, 256], "carry")

        if L == num_layers:
            mb.buffer("l42.enorm", "bf16", [H], "weight", bind=[{"tensor": f"{p}.enorm.weight"}])
            mb.buffer("l42.hnorm", "bf16", [H], "weight", bind=[{"tensor": f"{p}.hnorm.weight"}])
            mb.buffer("l42.eh_w", "fp8e4m3", [H, 2 * H], "weight", bind=[{"tensor": f"{p}.eh_proj.weight"}])
            mb.buffer("l42.eh_s", "fp8e8m0", [H // 128, (2 * H) // 128], "weight", bind=[{"tensor": f"{p}.eh_proj.weight_scale_inv"}])
            mb.buffer("l42.final_norm", "bf16", [H], "weight", bind=[{"tensor": f"{p}.final_layernorm.weight"}])

    assert kda_counter == NUM_KDA_LAYERS and mla_counter == NUM_MLA_LAYERS

    # ------------------------------------------------------------------------
    # 5. Modules (pinned by SHA-256 from build_index.json)
    # ------------------------------------------------------------------------
    for mod in (
        "ops_basic",
        "fp8_gemv",
        "fp8_gemm_sm120",
        "bf16_gemm",
        "lm_head_int8",
        "fp8_act_quant_128_bm32",
        "fp8_w8a8_block128_gemm_64x128_ev",
        "kda_ops",
        "mla_ops",
        "moe_mxfp4",
        "moe_mxfp4_tc",
        "sampling",
        "spec_mtp",
    ):
        mb.module_from_index(mod, build_index)

    fp8_sm120_rec = build_index["modules"]["fp8_gemm_sm120"]
    fp8_sm120_abi = fp8_sm120_rec["abi"]
    fp8_sm120_entries = list(fp8_sm120_rec.get("entries", {}).keys())
    fp8_coop_entry = next(e for e in fp8_sm120_entries if "KernelCoop128" in e)
    fp8_ping_entry = next(e for e in fp8_sm120_entries if "KernelPing64" in e)

    def _build_fp8_sm120_pack(
        variant: dict[str, Any],
        sm_count: int,
        *,
        swizzle: int = 1,
        raster: str = "M",
    ) -> dict[str, Any]:
        abi = variant["abi"]
        off = abi["offsets"]
        tile_m = int(variant["tile_m"])
        fields: list[dict[str, Any]] = []
        covered: set[int] = set()

        def add_field(at: int, width: int, **kv: Any) -> None:
            covered.update(range(at, at + width))
            fields.append({"at": at, **kv})

        add_field(off["problem_shapes"], 8, scratch="problem_sizes")
        add_field(off["scheduler_problem_shapes"], 8, scratch="problem_sizes")
        add_field(off["ptr_A"], 8, scratch="A_ptr")
        add_field(off["dA"], 8, scratch="stride_A")
        add_field(off["ptr_B"], 8, scratch="B_ptr")
        add_field(off["dB"], 8, scratch="stride_B")
        add_field(off["ptr_SFA"], 8, scratch="SFA_ptr")
        add_field(off["layout_SFA"], 8, scratch="layout_SFA")
        add_field(off["ptr_SFB"], 8, scratch="SFB_ptr")
        add_field(off["layout_SFB"], 8, scratch="layout_SFB")
        add_field(off["ptr_D"], 8, scratch="D_ptr")
        add_field(off["dD"], 8, scratch="stride_D")
        add_field(off["mainloop_tensormaps"], 8, scratch="main_ws")
        add_field(off["epilogue_tensormaps"], 8, scratch="epi_ws")
        add_field(off["hw_info_sm_count"], 4, i32=int(sm_count))
        add_field(off["scheduler_blocks_across_problem"], 8, i64=int(sm_count))
        add_field(off["scheduler_max_swizzle_size"], 4, i32=int(swizzle))
        raster_val = int(abi["raster_along_n"] if raster == "N" else abi["raster_along_m"])
        add_field(off["scheduler_raster_order"], 4, i32=raster_val)

        # 3 static template TMA descriptors (dims/strides/ptrs overwritten on-device via
        # tensormap.replace; param 1 is W [N, K] >= 1.97 MB, valid for all tokens >= 1).
        add_field(
            off["tma_load_a"],
            128,
            tensormap={
                "param": 1,
                "dtype": "u8",
                "dims": [128, 128],
                "strides": [128],
                "box": [128, tile_m],
                "swizzle": 128,
                "l2_promotion": 128,
            },
        )
        add_field(
            off["tma_load_b"],
            128,
            tensormap={
                "param": 1,
                "dtype": "u8",
                "dims": [128, 128],
                "strides": [128],
                "box": [128, 128],
                "swizzle": 128,
                "l2_promotion": 128,
            },
        )
        add_field(
            off["tma_store_d"],
            128,
            tensormap={
                "param": 1,
                "dtype": "bf16",
                "dims": [128, tile_m],
                "strides": [256],
                "box": [32, 64],
                "swizzle": 64,
                "l2_promotion": 128,
            },
        )

        static_fields = [
            {"at": at, "u8": val}
            for at, val in enumerate(abi["bytes"])
            if val and at not in covered
        ]
        return {"size": int(abi["size"]), "fields": static_fields + fields}

    triton_quant_rec = build_index["modules"]["fp8_act_quant_128_bm32"]
    triton_quant_entry = str(triton_quant_rec.get("entry", "fp8_act_quant_128_vec"))
    triton_quant_smem = int(triton_quant_rec.get("shared_mem", 128))
    triton_gemm_ev_rec = build_index["modules"]["fp8_w8a8_block128_gemm_64x128_ev"]
    triton_gemm_ev_entry = str(triton_gemm_ev_rec.get("entry", "fp8_w8a8_block128_gemm_swizzled"))
    triton_gemm_ev_smem = int(triton_gemm_ev_rec.get("shared_mem", 49152))

    # ------------------------------------------------------------------------
    # 6. Ops
    # ------------------------------------------------------------------------
    # Extern cuBLASLt GEMMs
    mb.op(
        "gemm_bf16",
        ["in buffer<bf16>", "in buffer<bf16>", "out buffer<bf16>", "i32", "i32", "i32"],
        [{"entry": "extern:cublaslt_bf16_tn"}],
    )
    for rv, max_m in (("tokens", max_chunk), ("seqs", max_seqs)):
        launches_32: list[dict[str, Any]] = [
            {"module": "bf16_gemm", "entry": "bf16_smalln_bf16_n1_m1", "grid": [32, 1, 1], "block": [160, 1, 1], "pdl": True, "when": {"var": rv, "max": 1}},
            {"module": "bf16_gemm", "entry": "bf16_smalln_bf16_n1_m2", "grid": [32, 1, 1], "block": [160, 1, 1], "pdl": True, "when": {"var": rv, "min": 2, "max": 2}},
            {"module": "bf16_gemm", "entry": "bf16_hmma_n1_m4", "grid": [32, 1, 1], "block": [128, 1, 1], "shared_mem": 25680, "pdl": True, "when": {"var": rv, "min": 3, "max": 4}},
            {"module": "bf16_gemm", "entry": "bf16_hmma_n2_m8", "grid": [16, 1, 1], "block": [128, 1, 1], "shared_mem": 51360, "pdl": True, "when": {"var": rv, "min": 5, "max": 8}},
        ]
        if max_m > 16:
            launches_32.extend([
                {"module": "bf16_gemm", "entry": "bf16_kpar_mma_n2_m16", "grid": [16, 1, 1], "block": [256, 1, 1], "pdl": True, "when": {"var": rv, "min": 9, "max": 16}},
                {"entry": "extern:cublaslt_bf16_tn", "when": {"var": rv, "min": 17}},
            ])
        elif max_m > 8:
            launches_32.append({"module": "bf16_gemm", "entry": "bf16_kpar_mma_n2_m16", "grid": [16, 1, 1], "block": [256, 1, 1], "pdl": True, "when": {"var": rv, "min": 9}})
        mb.op(
            f"gemm_bf16_32x2560_{rv}",
            ["in buffer<bf16>", "in buffer<bf16>", "out buffer<bf16>", "i32", "i32", "i32"],
            launches_32,
        )
    for rv in ("tokens", "seqs"):
        mb.op(
            f"gemm_bf16_f32_{rv}",
            ["in buffer<bf16>", "in buffer<bf16>", "out buffer<f32>", "i32", "i32", "i32"],
            [
                {"module": "bf16_gemm", "entry": "bf16_router_f32_n1_m1", "grid": [num_experts, 1, 1], "block": [160, 1, 1], "pdl": True, "when": {"var": rv, "max": 1}},
                {"module": "bf16_gemm", "entry": "bf16_router_f32_n1_m2", "grid": [num_experts, 1, 1], "block": [160, 1, 1], "pdl": True, "when": {"var": rv, "min": 2, "max": 2}},
                {"module": "bf16_gemm", "entry": "bf16_router_f32_n1_m4", "grid": [num_experts, 1, 1], "block": [160, 1, 1], "pdl": True, "when": {"var": rv, "min": 3, "max": 4}},
                {"module": "bf16_gemm", "entry": "bf16_router_f32_n1_m8", "grid": [num_experts, 1, 1], "block": [160, 1, 1], "pdl": True, "when": {"var": rv, "min": 5, "max": 8}},
                {"entry": "extern:cublas_bf16_tn_f32", "when": {"var": rv, "min": 9}},
            ],
        )
    # Load-time per-row INT8 (target) + group-128 16-level INT4 (MTP draft) lm_head derivation
    mb.op(
        "lm_head_quant_int8",
        ["in buffer<bf16>", "out buffer<i8>", "out buffer<f32>", "i32", "i32"],
        [{"module": "lm_head_int8", "entry": "lm_head_quant_int8_per_row", "grid": [1024, 1, 1], "block": [256, 1, 1]}],
    )
    mb.op(
        "lm_head_quant_int4_g128",
        ["in buffer<bf16>", "out buffer<u8>", "out buffer<bf16>", "i32", "i32"],
        [{"module": "lm_head_int8", "entry": "lm_head_quant_int4_g128", "grid": [1024, 1, 1], "block": [256, 1, 1]}],
    )
    lm_head_int4_part_params = [
        "in buffer<bf16>",
        "in buffer<u8>",
        "in buffer<bf16>",
        "out buffer<f32>",
        "out buffer<i32>",
        "i32",
        "i32",
        "i32",
    ]
    lm_head_int4_part_args = [
        {"param": 0},
        {"param": 1},
        {"param": 2},
        {"scratch": "part_val"},
        {"scratch": "part_idx"},
        {"param": 4},
        {"param": 5},
        {"param": 6},
    ]
    mb.op(
        "lm_head_int4_argmax_seqs",
        [
            "in buffer<bf16>",
            "in buffer<u8>",
            "in buffer<bf16>",
            "out buffer<i64>",
            "i32",
            "i32",
            "i32",
        ],
        [
            {
                "module": "lm_head_int8",
                "entry": "lm_head_int4_g128_m1_argmax_part",
                "grid": [144, 1, 1],
                "block": [256, 1, 1],
                "pdl": True,
                "when": {"var": "seqs", "max": 1},
                "params": lm_head_int4_part_params,
                "args": lm_head_int4_part_args,
            },
            {
                "module": "lm_head_int8",
                "entry": "lm_head_int4_g128_m8_argmax_part",
                "grid": [144, 1, 1],
                "block": [256, 1, 1],
                "pdl": True,
                "when": {"var": "seqs", "min": 2, "max": 8},
                "params": lm_head_int4_part_params,
                "args": lm_head_int4_part_args,
            },
            {
                "module": "lm_head_int8",
                "entry": "lm_head_int4_g128_m16_argmax_part",
                "grid": [144, 1, 1],
                "block": [256, 1, 1],
                "pdl": True,
                "when": {"var": "seqs", "min": 9, "max": 16},
                "params": lm_head_int4_part_params,
                "args": lm_head_int4_part_args,
            },
            {
                "module": "lm_head_int8",
                "entry": "lm_head_argmax_finalize",
                "grid": ["seqs", 1, 1],
                "block": [256, 1, 1],
                "pdl": True,
                "params": ["in buffer<f32>", "in buffer<i32>", "out buffer<i64>", "i32", "i32"],
                "args": [{"scratch": "part_val"}, {"scratch": "part_idx"}, {"param": 3}, {"param": 4}, {"i32": 144}],
            },
        ],
        scratch={
            "part_val": {"dtype": "f32", "shape": [max_seqs, 144]},
            "part_idx": {"dtype": "i32", "shape": [max_seqs, 144]},
        },
    )
    lm_head_int4_top4_part_params = [
        "in buffer<bf16>",
        "in buffer<u8>",
        "in buffer<bf16>",
        "out buffer<f32>",
        "out buffer<i32>",
        "out buffer<f32>",
        "out buffer<f32>",
        "i32",
        "i32",
        "i32",
    ]
    lm_head_int4_top4_part_args = [
        {"param": 0},
        {"param": 1},
        {"param": 2},
        {"scratch": "part_val"},
        {"scratch": "part_idx"},
        {"scratch": "part_max"},
        {"scratch": "part_sum"},
        {"param": 5},
        {"param": 6},
        {"param": 7},
    ]
    mb.op(
        "lm_head_int4_top4_seqs",
        [
            "in buffer<bf16>",
            "in buffer<u8>",
            "in buffer<bf16>",
            "out buffer<i64>",
            "out buffer<f32>",
            "i32",
            "i32",
            "i32",
        ],
        [
            {
                "module": "lm_head_int8",
                "entry": "lm_head_int4_g128_m1_top4_part",
                "grid": [144, 1, 1],
                "block": [256, 1, 1],
                "pdl": True,
                "when": {"var": "seqs", "max": 1},
                "params": lm_head_int4_top4_part_params,
                "args": lm_head_int4_top4_part_args,
            },
            {
                "module": "lm_head_int8",
                "entry": "lm_head_int4_g128_m8_top4_part",
                "grid": [144, 1, 1],
                "block": [256, 1, 1],
                "pdl": True,
                "when": {"var": "seqs", "min": 2, "max": 8},
                "params": lm_head_int4_top4_part_params,
                "args": lm_head_int4_top4_part_args,
            },
            {
                "module": "lm_head_int8",
                "entry": "lm_head_int4_g128_m16_top4_part",
                "grid": [144, 1, 1],
                "block": [256, 1, 1],
                "pdl": True,
                "when": {"var": "seqs", "min": 9, "max": 16},
                "params": lm_head_int4_top4_part_params,
                "args": lm_head_int4_top4_part_args,
            },
            {
                "module": "lm_head_int8",
                "entry": "lm_head_top4_finalize",
                "grid": ["seqs", 1, 1],
                "block": [256, 1, 1],
                "pdl": True,
                "params": [
                    "in buffer<f32>",
                    "in buffer<i32>",
                    "in buffer<f32>",
                    "in buffer<f32>",
                    "out buffer<i64>",
                    "out buffer<f32>",
                    "i32",
                    "i32",
                ],
                "args": [
                    {"scratch": "part_val"},
                    {"scratch": "part_idx"},
                    {"scratch": "part_max"},
                    {"scratch": "part_sum"},
                    {"param": 3},
                    {"param": 4},
                    {"param": 5},
                    {"i32": 144},
                ],
            },
        ],
        scratch={
            "part_val": {"dtype": "f32", "shape": [max_seqs, 144, 4]},
            "part_idx": {"dtype": "i32", "shape": [max_seqs, 144, 4]},
            "part_max": {"dtype": "f32", "shape": [max_seqs, 144]},
            "part_sum": {"dtype": "f32", "shape": [max_seqs, 144]},
        },
    )
    lm_head_int8_params = [
        "in buffer<bf16>",
        "in buffer<i8>",
        "in buffer<f32>",
        "out buffer<f32>",
        "i32",
        "i32",
        "i32",
    ]
    mb.op(
        "lm_head_int8_seqs",
        lm_head_int8_params,
        [
            {"module": "lm_head_int8", "entry": "lm_head_int8_m1_f32", "grid": [192, 1, 1], "block": [256, 1, 1], "pdl": True, "when": {"var": "seqs", "max": 1}},
            {"module": "lm_head_int8", "entry": "lm_head_int8_m8_f32", "grid": [192, 1, 1], "block": [256, 1, 1], "pdl": True, "when": {"var": "seqs", "min": 2, "max": 8}},
            {"module": "lm_head_int8", "entry": "lm_head_int8_m16_f32", "grid": [144, 1, 1], "block": [256, 1, 1], "pdl": True, "when": {"var": "seqs", "min": 9, "max": 16}},
        ],
    )
    mb.op(
        "lm_head_int8_tokens",
        lm_head_int8_params,
        [
            {"module": "lm_head_int8", "entry": "lm_head_int8_m1_f32", "grid": [192, 1, 1], "block": [256, 1, 1], "pdl": True, "when": {"var": "tokens", "max": 1}},
            {"module": "lm_head_int8", "entry": "lm_head_int8_m8_f32", "grid": [192, 1, 1], "block": [256, 1, 1], "pdl": True, "when": {"var": "tokens", "min": 2, "max": 8}},
            {"module": "lm_head_int8", "entry": "lm_head_int8_m16_f32", "grid": [144, 1, 1], "block": [256, 1, 1], "pdl": True, "when": {"var": "tokens", "min": 9, "max": 16}},
            {"module": "lm_head_int8", "entry": "lm_head_int8_m32_f32", "grid": [96, 1, 1], "block": [256, 1, 1], "pdl": True, "when": {"var": "tokens", "min": 17, "max": 32}},
            {"module": "lm_head_int8", "entry": "lm_head_int8_m64_f32", "grid": [96, 1, 1], "block": [256, 1, 1], "pdl": True, "when": {"var": "tokens", "min": 33}},
        ],
    )

    # Basic BF16 ops parameterized by row_var ("tokens" or "seqs") — bit-exact vectorized PDL v2
    for rv in ("tokens", "seqs"):
        mb.op(
            f"embed_{rv}",
            ["in buffer<i64>", "in buffer<bf16>", "out buffer<bf16>", "i32", "i32"],
            [{"module": "ops_basic", "entry": "embed_bf16_pdl", "grid": [rv, 1, 1], "block": [256, 1, 1], "pdl": True}],
        )
        mb.op(
            f"rms_norm_{rv}",
            ["in buffer<bf16>", "in buffer<bf16>", "out buffer<bf16>", "i32", "i32", "f32"],
            [{"module": "ops_basic", "entry": "rms_norm_bf16_v2", "grid": [rv, 1, 1], "block": [256, 1, 1], "pdl": True}],
        )
        if rv == "seqs":
            mb.op(
                "add_rms_norm_seqs",
                ["inout buffer<bf16>", "in buffer<bf16>", "in buffer<bf16>", "out buffer<bf16>", "i32", "i32", "f32"],
                [{"module": "ops_basic", "entry": "add_rms_norm_bf16_v2", "grid": ["seqs", 1, 1], "block": [256, 1, 1], "pdl": True}],
            )
        mb.op(
            f"eh_cat_norm_{rv}",
            ["in buffer<bf16>", "in buffer<bf16>", "in buffer<bf16>", "in buffer<bf16>", "out buffer<bf16>", "i32", "i32", "f32"],
            [{"module": "ops_basic", "entry": "eh_cat_norm_bf16_v2", "grid": [rv, 2, 1], "block": [256, 1, 1], "pdl": True}],
        )

    mb.op(
        "rms_norm_fp8_tokens",
        ["in buffer<bf16>", "in buffer<bf16>", "out buffer<bf16>", "out buffer<fp8e4m3>", "out buffer<f32>", "i32", "i32", "f32"],
        [
            {
                "module": "ops_basic",
                "entry": "rms_norm_bf16_v2",
                "grid": ["tokens", 1, 1],
                "block": [256, 1, 1],
                "pdl": True,
                "when": {"var": "tokens", "max": 511},
                "params": ["in buffer<bf16>", "in buffer<bf16>", "out buffer<bf16>", "i32", "i32", "f32"],
                "args": [{"param": 0}, {"param": 1}, {"param": 2}, {"param": 5}, {"param": 6}, {"param": 7}],
            },
            {
                "module": "ops_basic",
                "entry": "rms_norm_bf16_fp8_v2",
                "grid": ["tokens", 1, 1],
                "block": [256, 1, 1],
                "pdl": True,
                "when": {"var": "tokens", "min": 512},
            },
        ],
    )
    mb.op(
        "add_rms_norm_fp8_tokens",
        ["inout buffer<bf16>", "in buffer<bf16>", "in buffer<bf16>", "out buffer<bf16>", "out buffer<fp8e4m3>", "out buffer<f32>", "i32", "i32", "f32"],
        [
            {
                "module": "ops_basic",
                "entry": "add_rms_norm_bf16_v2",
                "grid": ["tokens", 1, 1],
                "block": [256, 1, 1],
                "pdl": True,
                "when": {"var": "tokens", "max": 511},
                "params": ["inout buffer<bf16>", "in buffer<bf16>", "in buffer<bf16>", "out buffer<bf16>", "i32", "i32", "f32"],
                "args": [{"param": 0}, {"param": 1}, {"param": 2}, {"param": 3}, {"param": 6}, {"param": 7}, {"param": 8}],
            },
            {
                "module": "ops_basic",
                "entry": "add_rms_norm_bf16_fp8_v2",
                "grid": ["tokens", 1, 1],
                "block": [256, 1, 1],
                "pdl": True,
                "when": {"var": "tokens", "min": 512},
            },
        ],
    )

    mb.op(
        "add_h_tokens",
        ["inout buffer<bf16>", "in buffer<bf16>", "i32", "i32"],
        [{"module": "ops_basic", "entry": "add_bf16_v2", "grid": [_ceil_div(_mul("tokens", H // 8), 256), 1, 1], "block": [256, 1, 1], "pdl": True}],
    )

    mb.op(
        "silu_mul_dense_fp8_tokens",
        ["in buffer<bf16>", "out buffer<bf16>", "out buffer<fp8e4m3>", "out buffer<f32>", "i32", "i32", "f32"],
        [
            {
                "module": "ops_basic",
                "entry": "silu_mul_bf16_v2",
                "grid": ["tokens", (dense_inter // 8 + 127) // 128, 1],
                "block": [128, 1, 1],
                "pdl": True,
                "when": {"var": "tokens", "max": 511},
                "params": ["in buffer<bf16>", "out buffer<bf16>", "i32", "i32", "f32"],
                "args": [{"param": 0}, {"param": 1}, {"param": 4}, {"param": 5}, {"param": 6}],
            },
            {
                "module": "ops_basic",
                "entry": "silu_mul_fp8_sm120_v2",
                "grid": ["tokens", (dense_inter // 128 + 7) // 8, 1],
                "block": [128, 1, 1],
                "pdl": True,
                "when": {"var": "tokens", "min": 512},
                "params": ["in buffer<bf16>", "out buffer<fp8e4m3>", "out buffer<f32>", "i32", "i32", "f32"],
                "args": [{"param": 0}, {"param": 2}, {"param": 3}, {"param": 4}, {"param": 5}, {"param": 6}],
            },
        ],
    )
    mb.op(
        "copy_last_row",
        ["in buffer<bf16>", "out buffer<bf16>", "i32", "i32"],
        [{"module": "ops_basic", "entry": "copy_last_row_bf16_v2", "grid": [1, 1, 1], "block": [256, 1, 1], "pdl": True}],
    )

    # FP8 block128 UE8M0 linear ops:
    # - row_var="tokens": bit-exact SM121 GEMV (M<=16), W8A16 MMA (M=17..32),
    #   tuned Triton W8A8 GEMM (M=33..768 / 1536), CUTLASS SM120 TMA blockwise FP8 GEMM (M>=769 / 1537)
    # - row_var="seqs"  : bit-exact single-pass SM121 W8A16 GEMV (always seqs <= 16)
    fp8_gemv_params = ["in buffer<bf16>", "in buffer<fp8e4m3>", "in buffer<fp8e8m0>", "out buffer<bf16>", "i32", "i32", "i32"]
    fp8_gemv_args = [{"param": 0}, {"param": 1}, {"param": 2}, {"param": 3}, {"param": 6}, {"param": 7}, {"param": 8}]
    fp8_prep_params = [
        "in buffer<bf16>",      # A
        "in buffer<fp8e4m3>",   # W
        "in buffer<fp8e8m0>",   # S_W
        "out buffer<bf16>",     # C
        "out buffer<fp8e4m3>",  # AQ
        "out buffer<f32>",      # SA
        "out buffer<f32>",      # SW_f32 (scratch)
        "out buffer<u8>",       # problem_sizes
        "out buffer<u64>",      # A_ptr
        "out buffer<u64>",      # B_ptr
        "out buffer<u64>",      # SFA_ptr
        "out buffer<u64>",      # SFB_ptr
        "out buffer<u64>",      # D_ptr
        "out buffer<u8>",       # stride_A
        "out buffer<u8>",       # stride_B
        "out buffer<u8>",       # stride_D
        "out buffer<u8>",       # layout_SFA
        "out buffer<u8>",       # layout_SFB
        "i32", "i32", "i32",    # M, N, K
    ]
    fp8_prep_args = [
        {"param": 0}, {"param": 1}, {"param": 2}, {"param": 3}, {"param": 4}, {"param": 5},
        {"scratch": "sw_f32"},
        {"scratch": "problem_sizes"},
        {"scratch": "A_ptr"}, {"scratch": "B_ptr"}, {"scratch": "SFA_ptr"}, {"scratch": "SFB_ptr"}, {"scratch": "D_ptr"},
        {"scratch": "stride_A"}, {"scratch": "stride_B"}, {"scratch": "stride_D"},
        {"scratch": "layout_SFA"}, {"scratch": "layout_SFB"},
        {"param": 6}, {"param": 7}, {"param": 8},
    ]
    fp8_prep_only_params = [
        "in buffer<fp8e4m3>",   # W
        "in buffer<fp8e8m0>",   # S_W
        "out buffer<bf16>",     # C
        "in buffer<fp8e4m3>",   # AQ (already written by fused norm/silu)
        "in buffer<f32>",       # SA (already written by fused norm/silu)
        "out buffer<f32>",      # SW_f32 (scratch)
        "out buffer<u8>",       # problem_sizes
        "out buffer<u64>",      # A_ptr
        "out buffer<u64>",      # B_ptr
        "out buffer<u64>",      # SFA_ptr
        "out buffer<u64>",      # SFB_ptr
        "out buffer<u64>",      # D_ptr
        "out buffer<u8>",       # stride_A
        "out buffer<u8>",       # stride_B
        "out buffer<u8>",       # stride_D
        "out buffer<u8>",       # layout_SFA
        "out buffer<u8>",       # layout_SFB
        "i32", "i32", "i32",    # M, N, K
    ]
    fp8_prep_only_args = [
        {"param": 1}, {"param": 2}, {"param": 3}, {"param": 4}, {"param": 5},
        {"scratch": "sw_f32"},
        {"scratch": "problem_sizes"},
        {"scratch": "A_ptr"}, {"scratch": "B_ptr"}, {"scratch": "SFA_ptr"}, {"scratch": "SFB_ptr"}, {"scratch": "D_ptr"},
        {"scratch": "stride_A"}, {"scratch": "stride_B"}, {"scratch": "stride_D"},
        {"scratch": "layout_SFA"}, {"scratch": "layout_SFB"},
        {"param": 6}, {"param": 7}, {"param": 8},
    ]
    coop_v = fp8_sm120_abi["coop128"]
    ping_v = fp8_sm120_abi["ping64"]
    fp8_sm_count = int(coop_v["sm_count"])
    fp8_sz = coop_v["sizeof"]
    coop_pack_ms4 = _build_fp8_sm120_pack(coop_v, fp8_sm_count, swizzle=4, raster="M")
    coop_pack_ms8 = _build_fp8_sm120_pack(coop_v, fp8_sm_count, swizzle=8, raster="M")
    coop_pack_ns4 = _build_fp8_sm120_pack(coop_v, fp8_sm_count, swizzle=4, raster="N")
    ping_pack_ns4 = _build_fp8_sm120_pack(ping_v, fp8_sm_count, swizzle=4, raster="N")
    epi_ws_bytes = max(int(coop_v["epi_ws_bytes"]), int(ping_v["epi_ws_bytes"]))
    main_ws_bytes = max(int(coop_v["main_ws_bytes"]), int(ping_v["main_ws_bytes"]))

    def _fp8_cutlass_launch(
        entry: str,
        variant: dict[str, Any],
        pack: dict[str, Any],
        when: dict[str, Any],
        *,
        raster: str = "M",
    ) -> dict[str, Any]:
        return {
            "module": "fp8_gemm_sm120",
            "entry": entry,
            "grid": [1, fp8_sm_count, 1] if raster == "N" else [fp8_sm_count, 1, 1],
            "block": [int(variant["max_threads"]), 1, 1],
            "shared_mem": int(variant["shared_mem"]),
            "when": when,
            "params": [f"bytes<{int(variant['abi']['size'])}>"],
            "args": [{"pack": pack}],
        }

    def _fp8_gemv_launches(
        rv: str,
        N_out: int,
        K_in: int,
        with_params: bool,
        max_m: int,
    ) -> list[dict[str, Any]]:
        g8 = (N_out + 7) // 8
        g16 = (N_out + 15) // 16
        use_m16_mma_n8 = (N_out, K_in) in ((2560, 4096), (1536, 2560), (2560, 768), (2560, 5120))
        use_m16_mma_n16 = (N_out, K_in) == (2560, 6144)
        use_m32_mma_n16 = (N_out, K_in) in ((2560, 4096), (2560, 6144), (2560, 5120))
        specs: list[tuple[str, int, int, dict[str, Any]]] = [
            ("fp8_block128_gemv_m1_bf16", g8, 256, {"var": rv, "max": 1}),
            ("fp8_block128_gemv_m2_bf16", g8, 256, {"var": rv, "min": 2, "max": 2}),
            ("fp8_block128_gemv_var8_bf16", g8, 256, {"var": rv, "min": 3, "max": 3}),
            ("fp8_block128_gemv_m4_bf16", g8, 256, {"var": rv, "min": 4, "max": 4}),
            ("fp8_block128_gemv_var8_bf16", g8, 256, {"var": rv, "min": 5, "max": 7}),
        ]
        if use_m16_mma_n8 or use_m16_mma_n16:
            specs.append(("fp8_block128_gemv_m8_bf16", g8, 128, {"var": rv, "min": 8, "max": 8}))
            m16_when = {"var": rv, "min": 9} if max_m <= 16 else {"var": rv, "min": 9, "max": 16}
            if use_m16_mma_n16:
                specs.append(("fp8_block128_mma_m16_n16_bf16", g16, 128, m16_when))
            else:
                specs.append(("fp8_block128_mma_m16_n8_bf16", g8, 128, m16_when))
        else:
            specs.extend([
                ("fp8_block128_gemv_m8_bf16", g8, 128, {"var": rv, "min": 8, "max": 8}),
                ("fp8_block128_gemv_var16_bf16", g8, 256, {"var": rv, "min": 9, "max": 15}),
                ("fp8_block128_gemv_m16_bf16", g8, 128, {"var": rv, "min": 16} if max_m <= 16 else {"var": rv, "min": 16, "max": 16}),
            ])
        if max_m > 16:
            mma_entry, mma_g = (
                ("fp8_block128_mma_m32_bf16", g16)
                if use_m32_mma_n16
                else ("fp8_block128_mma_m32_n8_bf16", g8)
            )
            specs.append((mma_entry, mma_g, 128, {"var": rv, "min": 17, "max": 32}))
        out: list[dict[str, Any]] = []
        for entry, gx, blk, when in specs:
            rec: dict[str, Any] = {
                "module": "fp8_gemv",
                "entry": entry,
                "grid": [gx, 1, 1],
                "block": [blk, 1, 1],
                "pdl": True,
                "when": when,
            }
            if with_params:
                rec["params"] = fp8_gemv_params
                rec["args"] = fp8_gemv_args
            out.append(rec)
        return out

    def _make_fp8_scratch(N_out: int, K_in: int) -> dict[str, Any]:
        return {
            "sw_f32": {"dtype": "f32", "shape": [(N_out // 128) * (K_in // 128)]},
            "problem_sizes": {"dtype": "u8", "shape": [int(fp8_sz["problem_shape"])]},
            "A_ptr": {"dtype": "u64", "shape": [1]},
            "B_ptr": {"dtype": "u64", "shape": [1]},
            "SFA_ptr": {"dtype": "u64", "shape": [1]},
            "SFB_ptr": {"dtype": "u64", "shape": [1]},
            "D_ptr": {"dtype": "u64", "shape": [1]},
            "stride_A": {"dtype": "u8", "shape": [int(fp8_sz["stride_a"])]},
            "stride_B": {"dtype": "u8", "shape": [int(fp8_sz["stride_b"])]},
            "stride_D": {"dtype": "u8", "shape": [int(fp8_sz["stride_d"])]},
            "layout_SFA": {"dtype": "u8", "shape": [int(fp8_sz["layout_sfa"])]},
            "layout_SFB": {"dtype": "u8", "shape": [int(fp8_sz["layout_sfb"])]},
            "epi_ws": {"dtype": "u8", "shape": [epi_ws_bytes]},
            "main_ws": {"dtype": "u8", "shape": [main_ws_bytes]},
        }

    # Shapes whose input activation at tokens >= 512 is ALREADY pre-quantized into (fp8_aq, fp8_sa)
    # by the immediately preceding fused norm (`rms_norm_fp8_tokens`, `add_rms_norm_fp8_tokens`)
    # or fused SwiGLU (`silu_mul_dense_fp8_tokens`, `fp8_sh_gu_swiglu_tokens`).
    fp8_prequant_shapes = {
        (20480, 2560),
        (6144, 2560),
        (12288, 2560),
        (2560, 6144),
        (2560, 768),
    }

    fp8_shapes_tokens = [
        (20480, 2560, ""),
        (2560, 4096, ""),
        (2560, 4096, "_kda"),
        (6144, 2560, ""),
        (12288, 2560, ""),
        (2560, 6144, ""),
        (2560, 768, ""),
        (2560, 5120, ""),
    ]
    for N_out, K_in, op_suffix in fp8_shapes_tokens:
        fp8_scratch = _make_fp8_scratch(N_out, K_in)
        launches: list[dict[str, Any]] = _fp8_gemv_launches(
            "tokens", N_out, K_in, with_params=True, max_m=32
        )
        triton_min = 33
        cutlass_min = 512
        triton_max = cutlass_min - 1
        launches.extend([
            {
                "module": "fp8_act_quant_128_bm32",
                "entry": triton_quant_entry,
                "grid": [_ceil_div("tokens", 32), K_in // 128, 1],
                "block": [128, 1, 1],
                "shared_mem": triton_quant_smem,
                "when": {"var": "tokens", "min": triton_min, "max": triton_max},
                "params": ["in buffer<bf16>", "out buffer<fp8e4m3>", "out buffer<f32>", "i32", "i32", "i64", "i64"],
                "args": [{"param": 0}, {"param": 4}, {"param": 5}, {"param": 6}, {"param": 8}, {"i64": 0}, {"i64": 0}],
            },
            {
                "module": "fp8_w8a8_block128_gemm_64x128_ev",
                "entry": triton_gemm_ev_entry,
                "grid": [_mul(_ceil_div("tokens", 64), (N_out + 127) // 128), 1, 1],
                "block": [128, 1, 1],
                "shared_mem": triton_gemm_ev_smem,
                "when": {"var": "tokens", "min": triton_min, "max": triton_max},
                "params": ["in buffer<fp8e4m3>", "in buffer<f32>", "in buffer<fp8e4m3>", "in buffer<fp8e8m0>", "out buffer<bf16>", "i32", "i32", "i32", "i64", "i64"],
                "args": [{"param": 4}, {"param": 5}, {"param": 1}, {"param": 2}, {"param": 3}, {"param": 6}, {"param": 7}, {"param": 8}, {"i64": 0}, {"i64": 0}],
            },
        ])
        is_prequant = ((N_out, K_in) in fp8_prequant_shapes) or (op_suffix == "_kda")
        if is_prequant:
            launches.append({
                "module": "fp8_gemm_sm120",
                "entry": "fp8_prep_only_sm120",
                "grid": [1, 1, 1],
                "block": [128, 1, 1],
                "pdl": True,
                "when": {"var": "tokens", "min": cutlass_min},
                "params": fp8_prep_only_params,
                "args": fp8_prep_only_args,
            })
        else:
            launches.append({
                "module": "fp8_gemm_sm120",
                "entry": "fp8_quant_and_prep_row_sm120",
                "grid": ["tokens", 1, 1],
                "block": [256, 1, 1],
                "pdl": True,
                "when": {"var": "tokens", "min": cutlass_min},
                "params": fp8_prep_params,
                "args": fp8_prep_args,
            })

        if (N_out, K_in) in ((20480, 2560), (6144, 2560)):
            launches.extend([
                _fp8_cutlass_launch(fp8_coop_entry, coop_v, coop_pack_ms8, {"var": "tokens", "min": cutlass_min, "max": 1024}, raster="M"),
                _fp8_cutlass_launch(fp8_coop_entry, coop_v, coop_pack_ms4, {"var": "tokens", "min": 1025}, raster="M"),
            ])
        elif (N_out, K_in) == (12288, 2560):
            launches.append(
                _fp8_cutlass_launch(fp8_coop_entry, coop_v, coop_pack_ms4, {"var": "tokens", "min": cutlass_min}, raster="M")
            )
        elif (N_out, K_in) == (2560, 768):
            launches.extend([
                _fp8_cutlass_launch(fp8_coop_entry, coop_v, coop_pack_ns4, {"var": "tokens", "min": cutlass_min, "max": 768}, raster="N"),
                _fp8_cutlass_launch(fp8_ping_entry, ping_v, ping_pack_ns4, {"var": "tokens", "min": 769}, raster="N"),
            ])
        else:
            # N = 2560 < M at c4096 (2560x4096, 2560x6144, 2560x5120): AlongN + swizzle=4 keeps AQ & W L2-resident
            launches.append(
                _fp8_cutlass_launch(fp8_coop_entry, coop_v, coop_pack_ns4, {"var": "tokens", "min": cutlass_min}, raster="N")
            )

        aq_dir = "inout" if is_prequant else "out"
        mb.op(
            f"fp8_mm_{N_out}x{K_in}{op_suffix}_tokens",
            [
                "in buffer<bf16>",          # 0: A
                "in buffer<fp8e4m3>",       # 1: W
                "in buffer<fp8e8m0>",       # 2: S
                "out buffer<bf16>",         # 3: C
                f"{aq_dir} buffer<fp8e4m3>",  # 4: AQ scratch
                f"{aq_dir} buffer<f32>",    # 5: SA scratch
                "i32",                      # 6: M
                "i32",                      # 7: N
                "i32",                      # 8: K
            ],
            launches,
            scratch=fp8_scratch,
        )

    # Fused Shared-Expert FP8 Gate+Up + Optional Bailing V3 SwiGLU (1536x2560 -> 768):
    # - M <= 32: single fused kernel writing directly to `shared_act` (0 `silu_mul_shared` launches)
    # - M = 33..511: Triton W8A8 -> `shared_gu` -> `silu_mul_bf16_v2` -> `shared_act`
    # - M >= 512: pre-quantized `(fp8_aq, fp8_sa)` from `add_rms_norm_fp8_tokens` -> `fp8_prep_only_sm120`
    #             -> CUTLASS SM120 AlongN sw4 -> `shared_gu` -> `silu_mul_fp8_sm120_v2` -> `(fp8_aq, fp8_sa)` for `sh_down`
    sh_fus_params = ["in buffer<bf16>", "in buffer<fp8e4m3>", "in buffer<fp8e8m0>", "out buffer<bf16>", "i32", "i32", "i32", "f32"]

    def _sh_gu_swiglu_smallm_launches(rv: str, with_params: bool, max_m: int) -> list[dict[str, Any]]:
        g4 = (shared_inter + 3) // 4
        g8 = (shared_inter + 7) // 8
        specs: list[tuple[str, int, int, dict[str, Any]]] = [
            ("fp8_sh_gu_swiglu_m1_bf16", g4, 128, {"var": rv, "max": 1}),
            ("fp8_sh_gu_swiglu_m2_bf16", g4, 128, {"var": rv, "min": 2, "max": 2}),
            ("fp8_sh_gu_swiglu_var8_bf16", g4, 128, {"var": rv, "min": 3, "max": 3}),
            ("fp8_sh_gu_swiglu_m4_bf16", g4, 128, {"var": rv, "min": 4, "max": 4}),
            ("fp8_sh_gu_swiglu_var8_bf16", g4, 128, {"var": rv, "min": 5, "max": 7}),
            ("fp8_sh_gu_swiglu_m8_bf16", g4, 128, {"var": rv, "min": 8, "max": 8}),
            ("fp8_sh_gu_swiglu_mma_m16_bf16", g8, 128, {"var": rv, "min": 9} if max_m <= 16 else {"var": rv, "min": 9, "max": 16}),
        ]
        if max_m > 16:
            specs.append(("fp8_sh_gu_swiglu_mma_m32_bf16", g8, 128, {"var": rv, "min": 17, "max": 32}))
        out: list[dict[str, Any]] = []
        for entry, gx, blk, when in specs:
            rec: dict[str, Any] = {
                "module": "fp8_gemv",
                "entry": entry,
                "grid": [gx, 1, 1],
                "block": [blk, 1, 1],
                "pdl": True,
                "when": when,
            }
            if with_params:
                rec["params"] = sh_fus_params
                rec["args"] = [{"param": 0}, {"param": 1}, {"param": 2}, {"param": 4}, {"param": 7}, {"param": 8}, {"param": 9}, {"param": 10}]
            out.append(rec)
        return out

    sh_gu_tokens_launches: list[dict[str, Any]] = _sh_gu_swiglu_smallm_launches("tokens", with_params=True, max_m=32)
    sh_gu_tokens_launches.extend([
        {
            "module": "fp8_act_quant_128_bm32",
            "entry": triton_quant_entry,
            "grid": [_ceil_div("tokens", 32), H // 128, 1],
            "block": [128, 1, 1],
            "shared_mem": triton_quant_smem,
            "when": {"var": "tokens", "min": 33, "max": 511},
            "params": ["in buffer<bf16>", "out buffer<fp8e4m3>", "out buffer<f32>", "i32", "i32", "i64", "i64"],
            "args": [{"param": 0}, {"param": 5}, {"param": 6}, {"param": 7}, {"param": 9}, {"i64": 0}, {"i64": 0}],
        },
        {
            "module": "fp8_w8a8_block128_gemm_64x128_ev",
            "entry": triton_gemm_ev_entry,
            "grid": [_mul(_ceil_div("tokens", 64), (2 * shared_inter + 127) // 128), 1, 1],
            "block": [128, 1, 1],
            "shared_mem": triton_gemm_ev_smem,
            "when": {"var": "tokens", "min": 33, "max": 511},
            "params": ["in buffer<fp8e4m3>", "in buffer<f32>", "in buffer<fp8e4m3>", "in buffer<fp8e8m0>", "out buffer<bf16>", "i32", "i32", "i32", "i64", "i64"],
            "args": [{"param": 5}, {"param": 6}, {"param": 1}, {"param": 2}, {"param": 3}, {"param": 7}, {"i32": 2 * shared_inter}, {"param": 9}, {"i64": 0}, {"i64": 0}],
        },
        {
            "module": "ops_basic",
            "entry": "silu_mul_bf16_v2",
            "grid": ["tokens", (shared_inter // 8 + 127) // 128, 1],
            "block": [128, 1, 1],
            "pdl": True,
            "when": {"var": "tokens", "min": 33, "max": 511},
            "params": ["in buffer<bf16>", "out buffer<bf16>", "i32", "i32", "f32"],
            "args": [{"param": 3}, {"param": 4}, {"param": 7}, {"param": 8}, {"param": 10}],
        },
        {
            "module": "fp8_gemm_sm120",
            "entry": "fp8_prep_only_sm120",
            "grid": [1, 1, 1],
            "block": [128, 1, 1],
            "pdl": True,
            "when": {"var": "tokens", "min": 512},
            "params": fp8_prep_only_params,
            "args": [
                {"param": 1}, {"param": 2}, {"param": 3}, {"param": 5}, {"param": 6},
                {"scratch": "sw_f32"},
                {"scratch": "problem_sizes"},
                {"scratch": "A_ptr"}, {"scratch": "B_ptr"}, {"scratch": "SFA_ptr"}, {"scratch": "SFB_ptr"}, {"scratch": "D_ptr"},
                {"scratch": "stride_A"}, {"scratch": "stride_B"}, {"scratch": "stride_D"},
                {"scratch": "layout_SFA"}, {"scratch": "layout_SFB"},
                {"param": 7}, {"i32": 2 * shared_inter}, {"param": 9},
            ],
        },
        _fp8_cutlass_launch(fp8_coop_entry, coop_v, coop_pack_ns4, {"var": "tokens", "min": 512}, raster="N"),
        {
            "module": "ops_basic",
            "entry": "silu_mul_fp8_sm120_v2",
            "grid": ["tokens", 1, 1],
            "block": [96, 1, 1],
            "pdl": True,
            "when": {"var": "tokens", "min": 512},
            "params": ["in buffer<bf16>", "out buffer<fp8e4m3>", "out buffer<f32>", "i32", "i32", "f32"],
            "args": [{"param": 3}, {"param": 5}, {"param": 6}, {"param": 7}, {"param": 8}, {"param": 10}],
        },
    ])
    mb.op(
        "fp8_sh_gu_swiglu_tokens",
        [
            "in buffer<bf16>",         # 0: h_norm
            "in buffer<fp8e4m3>",      # 1: sh_gu_w
            "in buffer<fp8e8m0>",      # 2: sh_gu_s
            "out buffer<bf16>",        # 3: shared_gu
            "out buffer<bf16>",        # 4: shared_act
            "inout buffer<fp8e4m3>",   # 5: fp8_aq
            "inout buffer<f32>",       # 6: fp8_sa
            "i32",                     # 7: M (tokens)
            "i32",                     # 8: inter (768)
            "i32",                     # 9: K (2560)
            "f32",                     # 10: limit
        ],
        sh_gu_tokens_launches,
        scratch=_make_fp8_scratch(2 * shared_inter, H),
    )
    mb.op(
        "fp8_sh_gu_swiglu_seqs",
        sh_fus_params,
        _sh_gu_swiglu_smallm_launches("seqs", with_params=False, max_m=16),
    )

    fp8_shapes_seqs = [
        (2560, 5120),
        (6144, 2560),
        (2560, 4096),
        (2560, 768),
    ]
    for N_out, K_in in fp8_shapes_seqs:
        mb.op(
            f"fp8_mm_{N_out}x{K_in}_seqs",
            fp8_gemv_params,
            _fp8_gemv_launches("seqs", N_out, K_in, with_params=False, max_m=16),
        )

    # KDA ops (single-kernel zero-workspace fused WY TC prefill for T>=9, bit-exact qw8 for T<=8, zero-spill decode/verify/commit)
    mb.op(
        "kda_conv1d_commit",
        ["in buffer<bf16>", "inout state", "in buffer<i32>", "in buffer<i32>", "i32", "i32", "i32"],
        [{"module": "kda_ops", "entry": "kda_conv1d_commit_vec", "grid": [12, "seqs", NUM_KDA_LAYERS], "block": [128, 1, 1], "pdl": True}],
    )
    mb.op(
        "kda_recurrent_prefill",
        [
            "in buffer<bf16>",   # 0: kda_qkvfg
            "in buffer<bf16>",   # 1: conv_w
            "in buffer<bf16>",   # 2: kda_b
            "in buffer<f32>",    # 3: A_log
            "in buffer<f32>",    # 4: dt_bias
            "in buffer<bf16>",   # 5: o_norm_w
            "inout state",       # 6: kda state
            "in buffer<i32>",    # 7: kda_lines
            "in buffer<i64>",    # 8: positions
            "out buffer<bf16>",  # 9: kda_o_normed
            "i32",               # 10: T
            "i32",               # 11: layer_kda_idx
            "i32",               # 12: max_seqs
            "f32",               # 13: eps
            "out buffer<bf16>",     # 14: kda_qkv_conv (T<=511 scratch)
            "out buffer<fp8e4m3>",  # 15: fp8_aq (T>=512 fused prequant)
            "out buffer<f32>",      # 16: fp8_sa (T>=512 fused prequant scales)
        ],
        [
            {
                "module": "kda_ops",
                "entry": "kda_conv1d_prefill_vec",
                "grid": [12, _ceil_div("tokens", 64), 1],
                "block": [128, 1, 1],
                "pdl": True,
                "when": {"var": "tokens", "max": 511},
                "params": ["in buffer<bf16>", "in buffer<bf16>", "in state", "in buffer<i32>", "in buffer<i64>", "out buffer<bf16>", "i32", "i32", "i32"],
                "args": [{"param": 0}, {"param": 1}, {"param": 6}, {"param": 7}, {"param": 8}, {"param": 14}, {"param": 10}, {"param": 11}, {"param": 12}],
            },
            {
                "module": "kda_ops",
                "entry": "kda_conv1d_prefill_save_hist",
                "grid": [12, 1, 1],
                "block": [128, 1, 1],
                "pdl": True,
                "when": {"var": "tokens", "max": 511},
                "params": ["in buffer<bf16>", "inout state", "in buffer<i32>", "in buffer<i64>", "i32", "i32", "i32"],
                "args": [{"param": 0}, {"param": 6}, {"param": 7}, {"param": 8}, {"param": 10}, {"param": 11}, {"param": 12}],
            },
            {
                "module": "kda_ops",
                "entry": "kda_recurrent_prefill_qw8_fused",
                "grid": [32, 1, 1],
                "block": [512, 1, 1],
                "pdl": True,
                "when": {"var": "tokens", "max": 511},
                "params": ["in buffer<bf16>", "in buffer<bf16>", "in buffer<bf16>", "in buffer<f32>", "in buffer<f32>", "in buffer<bf16>", "inout state", "in buffer<i32>", "in buffer<i64>", "out buffer<bf16>", "i32", "i32", "i32", "f32"],
                "args": [{"param": 14}, {"param": 0}, {"param": 2}, {"param": 3}, {"param": 4}, {"param": 5}, {"param": 6}, {"param": 7}, {"param": 8}, {"param": 9}, {"param": 10}, {"param": 11}, {"param": 12}, {"param": 13}],
            },
            {
                "module": "kda_ops",
                "entry": "kda_wy_prefill_bf16_tc_fp8",
                "grid": [32, 1, 1],
                "block": [512, 1, 1],
                "shared_mem": 99200,
                "pdl": True,
                "when": {"var": "tokens", "min": 512},
                "params": ["in buffer<bf16>", "in buffer<bf16>", "in buffer<bf16>", "in buffer<f32>", "in buffer<f32>", "in buffer<bf16>", "inout state", "in buffer<i32>", "in buffer<i64>", "out buffer<fp8e4m3>", "out buffer<f32>", "i32", "i32", "i32", "f32"],
                "args": [{"param": 0}, {"param": 1}, {"param": 2}, {"param": 3}, {"param": 4}, {"param": 5}, {"param": 6}, {"param": 7}, {"param": 8}, {"param": 15}, {"param": 16}, {"param": 10}, {"param": 11}, {"param": 12}, {"param": 13}],
            },
        ],
    )
    mb.op(
        "kda_decode_step",
        ["in buffer<bf16>", "in buffer<bf16>", "in buffer<bf16>", "in buffer<bf16>", "in buffer<f32>", "in buffer<f32>", "in buffer<bf16>", "inout state", "in buffer<i32>", "out buffer<bf16>", "i32", "i32", "i32", "f32"],
        [{"module": "kda_ops", "entry": "kda_decode_fused_b", "grid": [32, "seqs", 1], "block": [256, 1, 1]}],
    )
    mb.op(
        "kda_verify_step",
        ["in buffer<bf16>", "in buffer<bf16>", "in buffer<bf16>", "in buffer<bf16>", "in buffer<f32>", "in buffer<f32>", "in buffer<bf16>", "inout state", "in buffer<i32>", "out buffer<bf16>", "out buffer<f32>", "out buffer<bf16>", "i32", "i32", "i32", "i32", "f32"],
        [{"module": "kda_ops", "entry": "kda_verify_fused_b", "grid": [32, "seqs", 1], "block": [256, 1, 1]}],
    )
    mb.op(
        "kda_state_commit",
        ["in buffer<f32>", "inout state", "in buffer<i32>", "in buffer<i32>", "i32", "i32", "i32"],
        [{"module": "kda_ops", "entry": "kda_state_commit_replay", "grid": [32, "seqs", NUM_KDA_LAYERS], "block": [256, 1, 1], "pdl": True}],
    )
    mb.op(
        "kda_verify_step_tree4",
        [
            "in buffer<bf16>", "in buffer<bf16>", "in buffer<bf16>", "in buffer<bf16>",
            "in buffer<f32>", "in buffer<f32>", "in buffer<bf16>",
            "inout state", "in buffer<i32>", "in buffer<u32>",
            "out buffer<bf16>", "out buffer<f32>", "out buffer<bf16>",
            "i32", "i32", "i32", "f32",
        ],
        [{"module": "kda_ops", "entry": "kda_verify_fused_b_tree4", "grid": [32, "seqs", 1], "block": [256, 1, 1]}],
    )
    mb.op(
        "kda_conv1d_commit_tree4",
        ["in buffer<bf16>", "inout state", "in buffer<i32>", "in buffer<i32>", "in buffer<u32>", "i32", "i32"],
        [{"module": "kda_ops", "entry": "kda_conv1d_commit_tree4_vec", "grid": [12, "seqs", NUM_KDA_LAYERS], "block": [128, 1, 1], "pdl": True}],
    )
    mb.op(
        "kda_state_commit_tree4",
        ["in buffer<f32>", "inout state", "in buffer<i32>", "in buffer<i32>", "in buffer<u32>", "i32", "i32"],
        [{"module": "kda_ops", "entry": "kda_state_commit_replay_tree4", "grid": [32, "seqs", NUM_KDA_LAYERS], "block": [256, 1, 1], "pdl": True}],
    )

    # MLA ops (parameterized by row_var) — bit-exact vectorized/tiled PDL v2
    for rv in ("tokens", "seqs"):
        mb.op(
            f"mla_kv_cache_{rv}",
            ["in buffer<bf16>", "in buffer<bf16>", "in buffer<i64>", "in buffer<i64>", "inout state", "i32", "i32", "f32"],
            [{"module": "mla_ops", "entry": "mla_kv_norm_rope_cache_fp8_v2", "grid": [rv, 1, 1], "block": [256, 1, 1], "pdl": True}],
        )
        if rv == "seqs":
            q_abs_rope_launches = [
                {"module": "mla_ops", "entry": "mla_q_absorb_rope_tc", "grid": [4, _ceil_div("seqs", 64), 32], "block": [256, 1, 1], "pdl": True},
            ]
            v_up_launches = [
                {"module": "mla_ops", "entry": "mla_v_up_gate_tc_v2", "grid": [4, _ceil_div("seqs", 64), 32], "block": [256, 1, 1], "pdl": True},
            ]
        else:
            q_abs_rope_launches = [
                {"module": "mla_ops", "entry": "mla_q_absorb_rope_tc", "grid": [4, _ceil_div("tokens", 64), 32], "block": [256, 1, 1], "pdl": True, "when": {"var": "tokens", "max": MLA_UNABS_MIN_TOKENS - 1}},
            ]
            v_up_launches = [
                {"module": "mla_ops", "entry": "mla_v_up_gate_tc_v2", "grid": [4, _ceil_div("tokens", 64), 32], "block": [256, 1, 1], "pdl": True, "when": {"var": "tokens", "max": 32}},
                {"module": "mla_ops", "entry": "mla_v_up_gate_tc", "grid": [2, _ceil_div("tokens", 64), 32], "block": [256, 1, 1], "pdl": True, "when": {"var": "tokens", "min": 33, "max": MLA_UNABS_MIN_TOKENS - 1}},
            ]
        mb.op(
            f"mla_q_absorb_rope_{rv}",
            ["in buffer<bf16>", "in buffer<bf16>", "in buffer<i64>", "out buffer<bf16>", "i32"],
            q_abs_rope_launches,
        )
        mb.op(
            f"mla_v_up_gate_{rv}",
            ["in buffer<bf16>", "in buffer<bf16>", "in buffer<bf16>", "out buffer<bf16>", "i32"],
            v_up_launches,
        )

    mla_split_params = [
        "in buffer<bf16>", "in state", "in buffer<i32>", "in buffer<i64>",
        "out buffer<f32>", "out buffer<f32>", "out buffer<f32>",
        "i32", "i32", "i32", "i32", "i32",
    ]
    mla_red_params = ["in buffer<f32>", "in buffer<f32>", "in buffer<f32>", "out buffer<bf16>", "i32", "i32"]

    mla_buckets_r1 = [
        ({"var": "seqs", "max": 1}, 32),
        ({"var": "seqs", "min": 2, "max": 2}, 24),
        ({"var": "seqs", "min": 3, "max": 4}, 12),
        ({"var": "seqs", "min": 5, "max": 8}, 6),
        ({"var": "seqs", "min": 9}, 6),
    ]
    mla_buckets_r2 = [
        ({"var": "seqs", "max": 1}, 48),
        ({"var": "seqs", "min": 2, "max": 2}, 24),
        ({"var": "seqs", "min": 3, "max": 4}, 12),
        ({"var": "seqs", "min": 5, "max": 8}, 6),
        ({"var": "seqs", "min": 9}, 3),
    ]
    mla_buckets_r4 = [
        ({"var": "seqs", "max": 1}, 24),
        ({"var": "seqs", "min": 2, "max": 2}, 12),
        ({"var": "seqs", "min": 3, "max": 4}, 6),
        ({"var": "seqs", "min": 5, "max": 8}, 3),
        ({"var": "seqs", "min": 9}, 2),
    ]

    def _mla_split_r1_launches(buckets: list[tuple[dict[str, Any], int]]) -> list[dict[str, Any]]:
        return [
            {
                "module": "mla_ops",
                "entry": "mla_attn_fp8_split_tc_r1_v2",
                "grid": ["seqs", 1, s_val],
                "block": [128, 1, 1],
                "shared_mem": 47232,
                "pdl": True,
                "when": when_cond,
                "params": mla_split_params,
                "args": [{"param": i} for i in range(11)] + [{"i32": s_val}],
            }
            for when_cond, s_val in buckets
        ]

    def _mla_split_m64_launches(r_grps: int, buckets: list[tuple[dict[str, Any], int]]) -> list[dict[str, Any]]:
        use_v2 = (r_grps >= 2)
        return [
            {
                "module": "mla_ops",
                "entry": "mla_attn_fp8_split_tc_m64_v2" if use_v2 else "mla_attn_fp8_split_tc_m64",
                "grid": [r_grps, "seqs", s_val],
                "block": [256, 1, 1],
                "shared_mem": 94976 if use_v2 else 94464,
                "pdl": True,
                "when": when_cond,
                "params": mla_split_params,
                "args": [{"param": i} for i in range(11)] + [{"i32": s_val}],
            }
            for when_cond, s_val in buckets
        ]

    def _mla_red_launches(rv: str, buckets: list[tuple[dict[str, Any], int]]) -> list[dict[str, Any]]:
        return [
            {
                "module": "mla_ops",
                "entry": "mla_attn_fp8_reduce_vec_pdl",
                "grid": [rv, 32, 1],
                "block": [128, 1, 1],
                "pdl": True,
                "when": when_cond,
                "params": mla_red_params,
                "args": [{"param": i} for i in range(5)] + [{"i32": s_val}],
            }
            for when_cond, s_val in buckets
        ]

    mb.op(
        "mla_attn_prefill",
        ["in buffer<bf16>", "in state", "in buffer<i32>", "in buffer<i64>", "out buffer<bf16>", "i32", "i32", "i32"],
        [{
            "module": "mla_ops",
            "entry": "mla_attn_fp8_prefill_tc",
            "grid": ["tokens", 1, 1],
            "block": [128, 1, 1],
            "shared_mem": 47232,
            "pdl": True,
            "when": {"var": "tokens", "max": MLA_UNABS_MIN_TOKENS - 1},
        }],
    )
    num_kv_chunks = (max_context + MLA_KV_CHUNK - 1) // MLA_KV_CHUNK
    mla_unabs_launches: list[dict[str, Any]] = [
        {
            "module": "mla_ops",
            "entry": "mla_q_rope_unabs_bf16",
            "grid": ["tokens", 1, 1],
            "block": [256, 1, 1],
            "pdl": True,
            "when": {"var": "tokens", "min": MLA_UNABS_MIN_TOKENS},
            "params": ["inout buffer<bf16>", "in buffer<i64>", "i32"],
            "args": [{"param": 0}, {"param": 3}, {"param": 7}],
        }
    ]
    for c in range(num_kv_chunks):
        kv_start = c * MLA_KV_CHUNK
        kv_len_c = _clamp("ctx", kv_start, MLA_KV_CHUNK)
        acc_dir = "out" if c == 0 else "inout"
        mla_unabs_launches.extend([
            {
                "module": "mla_ops",
                "entry": "mla_kv_gather_dequant",
                "grid": [_ceil_div(kv_len_c, 4), 1, 1],
                "block": [128, 1, 1],
                "when": {"var": "tokens", "min": MLA_UNABS_MIN_TOKENS},
                "params": ["in state", "in buffer<i32>", "out buffer<bf16>", "out buffer<bf16>", "i32", "i32", "i32", "i32"],
                "args": [
                    {"param": 1}, {"param": 2},
                    {"scratch": "kv_a_bf16"}, {"scratch": "k_rope_bf16"},
                    {"i32": kv_start}, {"param": 11 + c}, {"param": 9}, {"param": 10},
                ],
            },
            {
                "entry": "extern:cublaslt_bf16_tn",
                "when": {"var": "tokens", "min": MLA_UNABS_MIN_TOKENS, "max": 1023},
                "params": ["in buffer<bf16>", "in buffer<bf16>", "out buffer<bf16>", "i32", "i32", "i32"],
                "args": [
                    {"scratch": "kv_a_bf16"}, {"param": 4}, {"scratch": "kv_decomp"},
                    {"param": 11 + c}, {"i32": 8192}, {"i32": 512},
                ],
            },
            {
                "module": "mla_ops",
                "entry": "mla_mha_prefill_bf16_chunk",
                "grid": [_ceil_div("tokens", 64), _ceil_div(kv_len_c, MLA_KV_CHUNK), 32],
                "block": [128, 1, 1],
                "shared_mem": 40960,
                "when": {"var": "tokens", "min": MLA_UNABS_MIN_TOKENS, "max": 1023},
                "params": [
                    "in buffer<bf16>", "in buffer<bf16>", "in buffer<bf16>",
                    "in buffer<i64>", "in buffer<bf16>",
                    f"{acc_dir} buffer<f32>", f"{acc_dir} buffer<f32>",
                    "out buffer<bf16>",
                    "i32", "i32", "i32", "i32",
                ],
                "args": [
                    {"param": 0}, {"scratch": "kv_decomp"}, {"scratch": "k_rope_bf16"},
                    {"param": 3}, {"param": 5},
                    {"scratch": "o_acc"}, {"scratch": "ml_acc"},
                    {"param": 6},
                    {"param": 7}, {"i32": kv_start}, {"param": 11 + c}, {"param": 8},
                ],
            },
            {
                "module": "mla_ops",
                "entry": "mla_kv_b_quant_int8",
                "grid": [64, _ceil_div(kv_len_c, 128), 1],
                "block": [256, 1, 1],
                "shared_mem": 49152,
                "when": {"var": "tokens", "min": 1024},
                "params": [
                    "in buffer<bf16>", "in buffer<bf16>", "in buffer<bf16>",
                    "out buffer<u8>", "out buffer<u8>",
                    "i32",
                ],
                "args": [
                    {"scratch": "kv_a_bf16"}, {"param": 4}, {"scratch": "k_rope_bf16"},
                    {"scratch": "kv_packed"}, {"scratch": "kr_packed"},
                    {"param": 11 + c},
                ],
            },
            {
                "module": "mla_ops",
                "entry": "mla_mha_prefill_int8_chunk",
                "grid": [_ceil_div("tokens", 64), _ceil_div(kv_len_c, MLA_KV_CHUNK), 32],
                "block": [128, 1, 1],
                "shared_mem": 43520,
                "when": {"var": "tokens", "min": 1024},
                "params": [
                    "in buffer<bf16>",
                    "in buffer<u8>", "in buffer<u8>",
                    "in buffer<i64>", "in buffer<bf16>",
                    f"{acc_dir} buffer<f32>", f"{acc_dir} buffer<f32>",
                    "out buffer<bf16>",
                    "i32", "i32", "i32", "i32",
                ],
                "args": [
                    {"param": 0},
                    {"scratch": "kv_packed"}, {"scratch": "kr_packed"},
                    {"param": 3}, {"param": 5},
                    {"scratch": "o_acc"}, {"scratch": "ml_acc"},
                    {"param": 6},
                    {"param": 7}, {"i32": kv_start}, {"param": 11 + c}, {"param": 8},
                ],
            },
        ])
    mb.op(
        "mla_prefill_unabs",
        [
            "inout buffer<bf16>",  # 0: mla_q_proj [tokens, 32, 192]
            "in state",            # 1: kv
            "in buffer<i32>",      # 2: block_table
            "in buffer<i64>",      # 3: positions
            "in buffer<bf16>",     # 4: l{L}.mla.kv_b_w [8192, 512]
            "in buffer<bf16>",     # 5: mla_g_raw [tokens, 32]
            "out buffer<bf16>",    # 6: mla_attn_h [tokens, 32, 128]
            "i32",                 # 7: tokens
            "i32",                 # 8: ctx
            "i32",                 # 9: mla_idx
            "i32",                 # 10: max_blocks
        ] + ["i32"] * num_kv_chunks,
        mla_unabs_launches,
        scratch={
            "kv_a_bf16": {"dtype": "bf16", "shape": [MLA_KV_CHUNK, 512]},
            "k_rope_bf16": {"dtype": "bf16", "shape": [MLA_KV_CHUNK, 64]},
            "kv_decomp": {"dtype": "bf16", "shape": [MLA_KV_CHUNK, 8192]},
            "kv_packed": {"dtype": "u8", "shape": [32, MLA_KV_CHUNK // 64, 17408]},
            "kr_packed": {"dtype": "u8", "shape": [MLA_KV_CHUNK // 64, 4352]},
            "o_acc": {"dtype": "f32", "shape": [32, "tokens", 128]},
            "ml_acc": {"dtype": "f32", "shape": [32, "tokens", 2]},
        },
    )
    mb.op("mla_attn_split_tokens", mla_split_params, _mla_split_r1_launches(mla_buckets_r1))
    mb.op("mla_attn_split_seqs", mla_split_params, _mla_split_r1_launches(mla_buckets_r1))
    mb.op("mla_attn_split_r2", mla_split_params, _mla_split_m64_launches(1, mla_buckets_r2))
    mla_split_tree4_params = [
        "in buffer<bf16>", "in state", "in buffer<i32>", "in buffer<i64>", "in buffer<u32>",
        "out buffer<f32>", "out buffer<f32>", "out buffer<f32>",
        "i32", "i32", "i32", "i32", "i32",
    ]
    mb.op(
        "mla_attn_split_r4_tree4",
        mla_split_tree4_params,
        [
            {
                "module": "mla_ops",
                "entry": "mla_attn_fp8_split_tc_m64_tree4",
                "grid": [2, "seqs", s_val],
                "block": [256, 1, 1],
                "shared_mem": 94976,
                "pdl": True,
                "when": when_cond,
                "params": mla_split_tree4_params,
                "args": [{"param": i} for i in range(12)] + [{"i32": s_val}],
            }
            for when_cond, s_val in mla_buckets_r4
        ],
    )
    mb.op(
        "mla_kv_compact_tree4",
        ["inout state", "in buffer<i64>", "in buffer<i32>", "in buffer<u32>", "i32"],
        [{"module": "mla_ops", "entry": "mla_kv_compact_tree4", "grid": [7, "seqs", 1], "block": [64, 1, 1], "pdl": True}],
    )
    mb.op("mla_attn_reduce_tokens", mla_red_params, _mla_red_launches("tokens", mla_buckets_r1))
    mb.op("mla_attn_reduce_seqs", mla_red_params, _mla_red_launches("seqs", mla_buckets_r1))
    mb.op("mla_attn_reduce_r2", mla_red_params, _mla_red_launches("tokens", mla_buckets_r2))
    mb.op("mla_attn_reduce_r4", mla_red_params, _mla_red_launches("tokens", mla_buckets_r4))

    # MoE load-time derive repack ops (zero-padding coalesced MMA-tile layout)
    mb.op(
        "moe_repack_w13",
        ["in buffer<i8>", "out buffer<u32>"],
        [{"module": "moe_mxfp4_tc", "entry": "moe_repack_w13_mxfp4", "grid": [(2 * moe_inter) // 32, num_experts, 1], "block": [256, 1, 1]}],
    )
    mb.op(
        "moe_repack_s13",
        ["in buffer<fp8e8m0>", "out buffer<fp8e8m0>"],
        [{"module": "moe_mxfp4_tc", "entry": "moe_repack_s13_mxfp4", "grid": [(2 * moe_inter) // 32, num_experts, 1], "block": [256, 1, 1]}],
    )
    mb.op(
        "moe_repack_w2",
        ["in buffer<i8>", "out buffer<u32>"],
        [{"module": "moe_mxfp4_tc", "entry": "moe_repack_w2_mxfp4", "grid": [H // 32, num_experts, 1], "block": [256, 1, 1]}],
    )
    mb.op(
        "moe_repack_s2",
        ["in buffer<fp8e8m0>", "out buffer<fp8e8m0>"],
        [{"module": "moe_mxfp4_tc", "entry": "moe_repack_s2_mxfp4", "grid": [H // 32, num_experts, 1], "block": [256, 1, 1]}],
    )

    # MoE ops (parameterized by row_var)
    gu_tma_params = [
        "in buffer<bf16>", "bytes<128>", "bytes<128>",
        "in buffer<i32>", "in buffer<i32>", "out buffer<bf16>", "f32", "inout buffer<i32>",
    ]
    gu_tma_args = [
        {"param": 0},
        {"pack": {"size": 128, "fields": [{"at": 0, "tensormap": {
            "param": 1, "dtype": "u64",
            "dims": [256, H // 16, num_experts * ((2 * moe_inter) // 256)],
            "strides": [2048, (H // 16) * 2048],
            "box": [256, 4, 1], "swizzle": 0, "l2_promotion": 256,
        }}]}},
        {"pack": {"size": 128, "fields": [{"at": 0, "tensormap": {
            "param": 2, "dtype": "u8",
            "dims": [256, H // 32, num_experts * ((2 * moe_inter) // 256)],
            "strides": [256, (H // 32) * 256],
            "box": [256, 2, 1], "swizzle": 0, "l2_promotion": 128,
        }}]}},
        {"param": 4}, {"param": 5}, {"param": 6}, {"param": 7}, {"param": 8},
    ]
    dn_tma_params = [
        "bytes<128>", "bytes<128>", "bytes<128>",
        "in buffer<i32>", "in buffer<i32>", "out buffer<bf16>", "inout buffer<i32>",
    ]

    def _dn_tma_args(bm: int) -> list[dict[str, Any]]:
        return [
            {"pack": {"size": 128, "fields": [{"at": 0, "tensormap": {
                "param": 0, "dtype": "bf16",
                "dims": [moe_inter, 0],
                "strides": [moe_inter * 2],
                "box": [64, bm], "swizzle": 128, "l2_promotion": 128,
            }}]}},
            {"pack": {"size": 128, "fields": [{"at": 0, "tensormap": {
                "param": 1, "dtype": "u64",
                "dims": [256, moe_inter // 16, num_experts * (H // 256)],
                "strides": [2048, (moe_inter // 16) * 2048],
                "box": [256, 4, 1], "swizzle": 0, "l2_promotion": 256,
            }}]}},
            {"pack": {"size": 128, "fields": [{"at": 0, "tensormap": {
                "param": 2, "dtype": "u8",
                "dims": [256, moe_inter // 32, num_experts * (H // 256)],
                "strides": [256, (moe_inter // 32) * 256],
                "box": [256, 2, 1], "swizzle": 0, "l2_promotion": 128,
            }}]}},
            {"param": 4}, {"param": 5}, {"param": 6}, {"param": 7},
        ]

    for rv in ("tokens", "seqs"):
        grid_y = _clamp(_mul(rv, top_k), 0, num_experts)
        mb.op(
            f"moe_route_{rv}",
            [
                "in buffer<f32>",   # 0: router_scores
                "in buffer<f32>",   # 1: gate_bias
                "out buffer<i32>",  # 2: topk_ids
                "out buffer<f32>",  # 3: topk_weights
                "out buffer<i32>",  # 4: expert_offsets
                "out buffer<i32>",  # 5: expert_write_pos
                "out buffer<i32>",  # 6: active_experts
                "out buffer<i32>",  # 7: sorted_tok_idx
                "out buffer<i32>",  # 8: sorted_orig_slot
                "out buffer<i32>",  # 9: moe_meta
                "i32",              # 10: T
            ],
            [
                {
                    "module": "moe_mxfp4",
                    "entry": "moe_route_bucket_m1_meta",
                    "grid": [1, 1, 1],
                    "block": [256, 1, 1],
                    "when": {"var": rv, "max": 1},
                    "params": ["in buffer<f32>", "in buffer<f32>", "out buffer<i32>", "out buffer<f32>", "out buffer<i32>", "out buffer<i32>", "out buffer<i32>", "out buffer<i32>", "out buffer<i32>", "i32"],
                    "args": [{"param": 0}, {"param": 1}, {"param": 2}, {"param": 3}, {"param": 4}, {"param": 6}, {"param": 7}, {"param": 8}, {"param": 9}, {"param": 10}],
                },
                {
                    "module": "moe_mxfp4",
                    "entry": "moe_route_bucket_fused_w8_meta",
                    "grid": [1, 1, 1],
                    "block": [512, 1, 1],
                    "pdl": True,
                    "when": {"var": rv, "min": 2, "max": 2},
                    "params": ["in buffer<f32>", "in buffer<f32>", "out buffer<i32>", "out buffer<f32>", "out buffer<i32>", "out buffer<i32>", "out buffer<i32>", "out buffer<i32>", "out buffer<i32>", "i32"],
                    "args": [{"param": 0}, {"param": 1}, {"param": 2}, {"param": 3}, {"param": 4}, {"param": 6}, {"param": 7}, {"param": 8}, {"param": 9}, {"param": 10}],
                },
                {
                    "module": "moe_mxfp4",
                    "entry": "moe_route_noaux_tc_v2",
                    "grid": [rv, 1, 1],
                    "block": [256, 1, 1],
                    "pdl": True,
                    "when": {"var": rv, "min": 3, "max": 64},
                    "params": ["in buffer<f32>", "in buffer<f32>", "out buffer<i32>", "out buffer<f32>", "i32"],
                    "args": [{"param": 0}, {"param": 1}, {"param": 2}, {"param": 3}, {"param": 10}],
                },
                {
                    "module": "moe_mxfp4",
                    "entry": "moe_bucket_scan_scatter_fused_meta",
                    "grid": [1, 1, 1],
                    "block": [512, 1, 1],
                    "pdl": True,
                    "when": {"var": rv, "min": 3, "max": 64},
                    "params": ["in buffer<i32>", "out buffer<i32>", "out buffer<i32>", "out buffer<i32>", "out buffer<i32>", "out buffer<i32>", "i32"],
                    "args": [{"param": 2}, {"param": 4}, {"param": 6}, {"param": 7}, {"param": 8}, {"param": 9}, {"param": 10}],
                },
                {
                    "module": "moe_mxfp4",
                    "entry": "moe_route_noaux_tc_v2",
                    "grid": [rv, 1, 1],
                    "block": [256, 1, 1],
                    "pdl": True,
                    "when": {"var": rv, "min": 65},
                    "params": ["in buffer<f32>", "in buffer<f32>", "out buffer<i32>", "out buffer<f32>", "i32"],
                    "args": [{"param": 0}, {"param": 1}, {"param": 2}, {"param": 3}, {"param": 10}],
                },
                {
                    "module": "moe_mxfp4",
                    "entry": "moe_bucket_scan_v2_meta",
                    "grid": [1, 1, 1],
                    "block": [512, 1, 1],
                    "pdl": True,
                    "when": {"var": rv, "min": 65},
                    "params": ["in buffer<i32>", "out buffer<i32>", "out buffer<i32>", "out buffer<i32>", "out buffer<i32>", "i32"],
                    "args": [{"param": 2}, {"param": 4}, {"param": 5}, {"param": 6}, {"param": 9}, {"param": 10}],
                },
                {
                    "module": "moe_mxfp4",
                    "entry": "moe_bucket_scatter_v2",
                    "grid": [_ceil_div(_mul(rv, top_k), 256), 1, 1],
                    "block": [256, 1, 1],
                    "pdl": True,
                    "when": {"var": rv, "min": 65},
                    "params": ["in buffer<i32>", "inout buffer<i32>", "out buffer<i32>", "out buffer<i32>", "i32"],
                    "args": [{"param": 2}, {"param": 5}, {"param": 7}, {"param": 8}, {"param": 10}],
                },
            ],
        )
        gu_launches: list[dict[str, Any]] = [
            {"module": "moe_mxfp4_tc", "entry": "moe_rep_gu_k5_m1", "grid": [(2 * moe_inter) // 32, grid_y, 1], "block": [160, 1, 1], "pdl": True, "when": {"var": rv, "max": 1}},
            {"module": "moe_mxfp4_tc", "entry": "moe_rep_gu_k4_m2", "grid": [(2 * moe_inter) // 32, grid_y, 1], "block": [128, 1, 1], "pdl": True, "when": {"var": rv, "min": 2, "max": 2}},
            {"module": "moe_mxfp4_tc", "entry": "moe_rep_gu_sm_bm8_bn128", "grid": [192, 1, 1], "block": [128, 1, 1], "pdl": True, "when": {"var": rv, "min": 3, "max": 8}},
            {"module": "moe_mxfp4_tc", "entry": "moe_rep_gu_sm_bm16_bn128", "grid": [144, 1, 1], "block": [128, 1, 1], "pdl": True, "when": {"var": rv, "min": 9, "max": 16}},
            {"module": "moe_mxfp4_tc", "entry": "moe_rep_gu_sm_bm32_bn128", "grid": [144, 1, 1], "block": [128, 1, 1], "pdl": True, "when": {"var": rv, "min": 17, "max": 64}},
        ]
        if rv == "tokens":
            gu_launches.extend([
                {
                    "module": "moe_mxfp4_tc", "entry": "moe_rep_gu_tma_bm32_bn256_s4_ev",
                    "grid": [96, 1, 1], "block": [256, 1, 1], "shared_mem": 48640, "pdl": True,
                    "when": {"var": rv, "min": 65, "max": 2047},
                    "params": gu_tma_params, "args": gu_tma_args,
                },
                {
                    "module": "moe_mxfp4_tc", "entry": "moe_rep_gu_tma_bm32_bn256_s4",
                    "grid": [96, 1, 1], "block": [256, 1, 1], "shared_mem": 48640, "pdl": True,
                    "when": {"var": rv, "min": 2048},
                    "params": gu_tma_params, "args": gu_tma_args,
                },
            ])
        mb.op(
            f"moe_gate_up_swiglu_{rv}",
            ["in buffer<bf16>", "in buffer<u32>", "in buffer<fp8e8m0>", "in buffer<i32>", "in buffer<i32>", "in buffer<i32>", "out buffer<bf16>", "f32", "inout buffer<i32>"],
            gu_launches,
        )
        dn_launches: list[dict[str, Any]] = [
            {"module": "moe_mxfp4_tc", "entry": "moe_rep_dn_k8_m1", "grid": [H // 32, grid_y, 1], "block": [256, 1, 1], "pdl": True, "when": {"var": rv, "max": 1}},
            {"module": "moe_mxfp4_tc", "entry": "moe_rep_dn_k8_allreg_direct", "grid": [H // 32, grid_y, 1], "block": [256, 1, 1], "pdl": True, "when": {"var": rv, "min": 2, "max": 2}},
            {"module": "moe_mxfp4_tc", "entry": "moe_rep_dn_k8_allreg_persist", "grid": [192, 1, 1], "block": [256, 1, 1], "pdl": True, "when": {"var": rv, "min": 3, "max": 8}},
            {"module": "moe_mxfp4_tc", "entry": "moe_rep_dn_sm_bm16_bn128", "grid": [144, 1, 1], "block": [128, 1, 1], "pdl": True, "when": {"var": rv, "min": 9, "max": 16}},
            {"module": "moe_mxfp4_tc", "entry": "moe_rep_dn_sm_bm32_bn128", "grid": [144, 1, 1], "block": [128, 1, 1], "pdl": True, "when": {"var": rv, "min": 17, "max": 64}},
        ]
        if rv == "tokens":
            dn_launches.append({
                "module": "moe_mxfp4_tc", "entry": "moe_rep_dn_tma_bm32_bn256_ev",
                "grid": [96, 1, 1], "block": [256, 1, 1], "shared_mem": 43008, "pdl": True,
                "when": {"var": rv, "min": 65},
                "params": dn_tma_params, "args": _dn_tma_args(32),
            })
        mb.op(
            f"moe_down_{rv}",
            ["in buffer<bf16>", "in buffer<u32>", "in buffer<fp8e8m0>", "in buffer<i32>", "in buffer<i32>", "in buffer<i32>", "out buffer<bf16>", "inout buffer<i32>"],
            dn_launches,
        )
        mb.op(
            f"moe_combine_rms_norm_bf16_{rv}",
            ["inout buffer<bf16>", "in buffer<bf16>", "in buffer<f32>", "in buffer<bf16>", "in buffer<bf16>", "out buffer<bf16>", "i32", "f32"],
            [{"module": "moe_mxfp4", "entry": "moe_combine_rms_norm_bf16", "grid": [rv, 1, 1], "block": [320, 1, 1], "pdl": True}],
        )
        if rv == "tokens":
            mb.op(
                "moe_combine_rms_norm_fp8_tokens",
                [
                    "inout buffer<bf16>", "in buffer<bf16>", "in buffer<f32>", "in buffer<bf16>",
                    "in buffer<bf16>", "out buffer<bf16>", "out buffer<fp8e4m3>", "out buffer<f32>",
                    "i32", "f32",
                ],
                [
                    {
                        "module": "moe_mxfp4", "entry": "moe_combine_rms_norm_bf16",
                        "grid": ["tokens", 1, 1], "block": [320, 1, 1], "pdl": True,
                        "when": {"var": "tokens", "max": 511},
                        "params": ["inout buffer<bf16>", "in buffer<bf16>", "in buffer<f32>", "in buffer<bf16>", "in buffer<bf16>", "out buffer<bf16>", "i32", "f32"],
                        "args": [{"param": 0}, {"param": 1}, {"param": 2}, {"param": 3}, {"param": 4}, {"param": 5}, {"param": 8}, {"param": 9}],
                    },
                    {
                        "module": "moe_mxfp4", "entry": "moe_combine_rms_norm_bf16_fp8",
                        "grid": ["tokens", 1, 1], "block": [320, 1, 1], "pdl": True,
                        "when": {"var": "tokens", "min": 512},
                    },
                ],
            )

    # Sampling ops
    for rv in ("seqs", "tokens"):
        mb.op(
            f"sample_{rv}",
            ["in buffer<f32>", "in buffer<f32>", "in buffer<i32>", "in buffer<f32>", "in buffer<f32>", "in buffer<i64>", "in buffer<i32>", "out buffer<i64>", "i32", "i32"],
            [{"module": "sampling", "entry": "sample_f32", "grid": [rv, 1, 1], "block": [512, 1, 1]}],
        )

    # MTP glue ops
    mb.op(
        "mtp_prefill_build",
        ["in buffer<i64>", "in buffer<i64>", "in buffer<i64>", "in buffer<i32>", "in buffer<bf16>", "in state", "in buffer<i32>", "out buffer<i64>", "out buffer<i64>", "out buffer<i64>", "out buffer<bf16>", "i32"],
        [{"module": "spec_mtp", "entry": "mtp_prefill_build_inputs", "grid": ["tokens", 1, 1], "block": [256, 1, 1]}],
    )
    mb.op(
        "mtp_prefill_save_carry",
        ["in buffer<bf16>", "inout state", "in buffer<i32>", "i32"],
        [{"module": "spec_mtp", "entry": "mtp_prefill_save_carry", "grid": [1, 1, 1], "block": [256, 1, 1]}],
    )
    mb.op(
        "mtp_decode_prep",
        ["in buffer<i64>", "in buffer<i64>", "in buffer<i32>", "in state", "in buffer<i32>", "out buffer<i64>", "out buffer<i64>", "out buffer<i64>", "out buffer<bf16>", "i32", "i32"],
        [{"module": "spec_mtp", "entry": "mtp_decode_prep", "grid": ["seqs", 1, 1], "block": [256, 1, 1]}],
    )
    mb.op(
        "mtp_decode_save_carry",
        ["in buffer<bf16>", "inout state", "in buffer<i32>", "i32"],
        [{"module": "spec_mtp", "entry": "mtp_decode_save_carry", "grid": ["seqs", 1, 1], "block": [256, 1, 1]}],
    )
    mb.op(
        "mtp_round_draft_prep",
        ["in buffer<i64>", "in buffer<i64>", "in buffer<i32>", "in state", "in buffer<i32>", "out buffer<i64>", "out buffer<i64>", "out buffer<i64>", "out buffer<bf16>", "i32", "i32", "i32"],
        [{"module": "spec_mtp", "entry": "mtp_round_draft_prep", "grid": ["seqs", 1, 1], "block": [256, 1, 1]}],
    )
    mb.op(
        "mtp_splice_verify_k1",
        ["in buffer<i64>", "in buffer<i64>", "out buffer<i64>", "out buffer<i64>", "i32", "i32"],
        [{"module": "spec_mtp", "entry": "mtp_splice_verify", "grid": ["seqs", 1, 1], "block": [32, 1, 1]}],
    )
    mb.op(
        "mtp_expand_sampling",
        ["in buffer<f32>", "in buffer<i32>", "in buffer<f32>", "in buffer<f32>", "in buffer<i64>", "in buffer<i32>", "out buffer<f32>", "out buffer<i32>", "out buffer<f32>", "out buffer<f32>", "out buffer<i64>", "out buffer<i32>", "i32", "i32"],
        [{"module": "spec_mtp", "entry": "mtp_expand_sampling", "grid": ["seqs", 1, 1], "block": [32, 1, 1]}],
    )
    mb.op(
        "mtp_spec_count_and_commit",
        ["in buffer<i64>", "in buffer<i64>", "in buffer<i64>", "in buffer<i64>", "in buffer<bf16>", "inout state", "in buffer<i32>", "out buffer<i32>", "out buffer<i64>", "out buffer<i64>", "out buffer<i64>", "out buffer<bf16>", "i32", "i32", "i32"],
        [{"module": "spec_mtp", "entry": "mtp_spec_count_and_commit", "grid": ["seqs", 1, 1], "block": [256, 1, 1]}],
    )
    mb.op(
        "mtp_tree4_stage0_next",
        [
            "in buffer<i64>", "in buffer<f32>", "in buffer<bf16>", "in buffer<i64>", "in buffer<i64>",
            "out buffer<bf16>", "out buffer<i64>", "out buffer<f32>",
            "out buffer<i64>", "out buffer<i64>", "out buffer<i64>", "out buffer<bf16>", "i32",
        ],
        [{"module": "spec_mtp", "entry": "mtp_tree4_stage0_next", "grid": ["seqs", 1, 1], "block": [256, 1, 1]}],
    )
    mb.op(
        "mtp_tree4_stage1_next",
        [
            "in buffer<i64>", "in buffer<f32>", "in buffer<bf16>", "in buffer<bf16>", "in buffer<i64>", "in buffer<i64>",
            "inout buffer<i64>", "inout buffer<f32>", "out buffer<i32>",
            "out buffer<i64>", "out buffer<i64>", "out buffer<i64>", "out buffer<bf16>", "i32",
        ],
        [{"module": "spec_mtp", "entry": "mtp_tree4_stage1_next", "grid": ["seqs", 1, 1], "block": [256, 1, 1]}],
    )
    mb.op(
        "mtp_tree4_stage2_finalize",
        [
            "in buffer<i64>", "in buffer<i64>", "in buffer<i64>", "in buffer<f32>",
            "in buffer<i64>", "in buffer<f32>", "in buffer<i32>",
            "out buffer<i64>", "out buffer<i64>", "out buffer<u32>", "i32",
        ],
        [{"module": "spec_mtp", "entry": "mtp_tree4_stage2_finalize", "grid": ["seqs", 1, 1], "block": [32, 1, 1]}],
    )
    mb.op(
        "mtp_expand_sampling_tree4",
        [
            "in buffer<f32>", "in buffer<i32>", "in buffer<f32>", "in buffer<f32>", "in buffer<i64>", "in buffer<i32>",
            "in buffer<u32>",
            "out buffer<f32>", "out buffer<i32>", "out buffer<f32>", "out buffer<f32>", "out buffer<i64>", "out buffer<i32>",
            "i32", "i32",
        ],
        [{"module": "spec_mtp", "entry": "mtp_expand_sampling_tree4", "grid": ["seqs", 1, 1], "block": [32, 1, 1]}],
    )
    mb.op(
        "mtp_tree4_count_and_commit",
        [
            "in buffer<i64>", "in buffer<u32>", "in buffer<i64>", "in buffer<i64>", "in buffer<i64>",
            "in buffer<bf16>", "inout state", "in buffer<i32>",
            "out buffer<i64>", "out buffer<i32>", "out buffer<u32>",
            "out buffer<i64>", "out buffer<i64>", "out buffer<i64>", "out buffer<bf16>", "i32",
        ],
        [{"module": "spec_mtp", "entry": "mtp_tree4_count_and_commit", "grid": ["seqs", 1, 1], "block": [256, 1, 1]}],
    )

    # ------------------------------------------------------------------------
    # 7. Helper call emitters for main backbone (42 layers) & MTP layer (42)
    # ------------------------------------------------------------------------
    def call(
        calls: list[dict[str, Any]],
        label: str,
        op: str,
        args: list[dict[str, Any]],
        *,
        lane: int = 0,
        after: list[int] | None = None,
    ) -> None:
        entry: dict[str, Any] = {"label": label, "op": op, "args": args}
        if lane:
            entry["lane"] = lane
        if after:
            entry["after"] = after
        calls.append(entry)

    def emit_fp8_mm(
        calls: list[dict[str, Any]],
        label: str,
        rv: str,
        a_buf: str,
        w_buf: str,
        s_buf: str,
        c_buf: str,
        N_out: int,
        K_in: int,
        op_suffix: str = "",
        *,
        lane: int = 0,
        after: list[int] | None = None,
    ) -> None:
        if rv == "tokens":
            call(
                calls,
                label,
                f"fp8_mm_{N_out}x{K_in}{op_suffix}_tokens",
                [_b(a_buf), _b(w_buf), _b(s_buf), _b(c_buf), _b("fp8_aq"), _b("fp8_sa"), _v("tokens"), _i32(N_out), _i32(K_in)],
                lane=lane,
                after=after,
            )
        else:
            call(
                calls,
                label,
                f"fp8_mm_{N_out}x{K_in}_seqs",
                [_b(a_buf), _b(w_buf), _b(s_buf), _b(c_buf), _v("seqs"), _i32(N_out), _i32(K_in)],
                lane=lane,
                after=after,
            )

    def emit_moe_block(
        calls: list[dict[str, Any]],
        prefix: str,
        L: int,
        rv: str,
        res_buf: str,
        norm_buf: str,
        next_norm_w: str,
        next_norm_out: str,
        emit_fp8: bool = False,
    ) -> None:
        exp_lim = float(expert_swiglu_limits[L]) if L < len(expert_swiglu_limits) else 0.0
        sh_lim = float(share_swiglu_limits[L]) if L < len(share_swiglu_limits) else 0.0

        # Run router_mm uncontested on lane 0 (full DRAM BW), then fork:
        #   - lane 1 (emitted first so 4-CTA route is never SM-starved behind 192-CTA sh_gu_act):
        #       route -> mxfp4_gu -> mxfp4_down
        #   - lane 0:
        #       sh_gu_act (hides route's zero-DRAM bubble) -> sh_down (fills mxfp4_gu prologue/tail bubbles)
        #   - lane 0 join (after=[1]): combine_norm (loads shared_out & topk_weights strictly after PDL wait)
        call(calls, f"{prefix}.router_mm", f"gemm_bf16_f32_{rv}",
             [_b(norm_buf), _b(f"l{L}.moe.gate_w"), _b("router_scores"), _v(rv), _i32(num_experts), _i32(H)])
        call(calls, f"{prefix}.route", f"moe_route_{rv}",
             [_b("router_scores"), _b(f"l{L}.moe.gate_bias"), _b("topk_ids"), _b("topk_weights"),
              _b("expert_offsets"), _b("expert_write_pos"), _b("active_experts"),
              _b("sorted_tok_idx"), _b("sorted_orig_slot"), _b("moe_meta"), _v(rv)],
             lane=1, after=[0])

        if rv == "tokens":
            call(
                calls,
                f"{prefix}.sh_gu_act",
                "fp8_sh_gu_swiglu_tokens",
                [
                    _b(norm_buf), _b(f"l{L}.moe.sh_gu_w"), _b(f"l{L}.moe.sh_gu_s"),
                    _b("shared_gu"), _b("shared_act"), _b("fp8_aq"), _b("fp8_sa"),
                    _v("tokens"), _i32(shared_inter), _i32(H), _f32(sh_lim),
                ],
            )
        else:
            call(
                calls,
                f"{prefix}.sh_gu_act",
                "fp8_sh_gu_swiglu_seqs",
                [
                    _b(norm_buf), _b(f"l{L}.moe.sh_gu_w"), _b(f"l{L}.moe.sh_gu_s"),
                    _b("shared_act"), _v("seqs"), _i32(shared_inter), _i32(H), _f32(sh_lim),
                ],
            )
        emit_fp8_mm(calls, f"{prefix}.sh_down", rv, "shared_act", f"l{L}.moe.sh_down_w", f"l{L}.moe.sh_down_s", "mlp_out", H, shared_inter)

        # Routed MXFP4 experts on lane 1 (GEMM1+SwiGLU -> GEMM2)
        call(calls, f"{prefix}.mxfp4_gu", f"moe_gate_up_swiglu_{rv}",
             [_b(norm_buf), _b(f"l{L}.moe.w13"), _b(f"l{L}.moe.s13"), _b("active_experts"),
              _b("expert_offsets"), _b("sorted_tok_idx"), _b("moe_inter"), _f32(exp_lim), _b("moe_meta")],
             lane=1)
        call(calls, f"{prefix}.mxfp4_down", f"moe_down_{rv}",
             [_b("moe_inter"), _b(f"l{L}.moe.w2"), _b(f"l{L}.moe.s2"), _b("active_experts"),
              _b("expert_offsets"), _b("sorted_orig_slot"), _b("moe_expert_out"), _b("moe_meta")],
             lane=1)

        # Deterministic combine + shared + residual add fused with next-layer / final RMSNorm (+ FP8 quant at T>=512)
        if emit_fp8:
            call(calls, f"{prefix}.combine_norm", "moe_combine_rms_norm_fp8_tokens",
                 [_b(res_buf), _b("moe_expert_out"), _b("topk_weights"), _b("mlp_out"),
                  _b(next_norm_w), _b(next_norm_out), _b("fp8_aq"), _b("fp8_sa"), _v("tokens"), _f32(eps)],
                 after=[1])
        else:
            call(calls, f"{prefix}.combine_norm", f"moe_combine_rms_norm_bf16_{rv}",
                 [_b(res_buf), _b("moe_expert_out"), _b("topk_weights"), _b("mlp_out"),
                  _b(next_norm_w), _b(next_norm_out), _v(rv), _f32(eps)],
                 after=[1])

    def emit_target_backbone(calls: list[dict[str, Any]], mode: str, ids_buf: str, verify_rows: int = 2) -> None:
        """Emit all 42 main layers + final norm for mode in ('prefill', 'decode', 'verify', 'verify_tree4')."""
        call(calls, "embed", "embed_tokens", [_b(ids_buf), _b("word_embeddings"), _b("hidden"), _v("tokens"), _i32(H)])

        for L in range(num_layers):
            lp = f"l{L}"
            # L = 3..41 in_norm (+ FP8 quant at T>=512) is fused into previous layer's moe.combine_norm!
            if L <= first_k_dense:
                call(calls, f"{lp}.in_norm", "rms_norm_fp8_tokens",
                     [_b("hidden"), _b(f"{lp}.in_norm"), _b("h_norm"), _b("fp8_aq"), _b("fp8_sa"), _v("tokens"), _i32(H), _f32(eps)])

            is_mla = (L + 1) % layer_group_size == 0
            if not is_mla:
                lk = kda_idx_map[L]
                emit_fp8_mm(calls, f"{lp}.kda.qkvfg", "tokens", "h_norm", f"{lp}.kda.qkvfg_w", f"{lp}.kda.qkvfg_s", "kda_qkvfg", 20480, H)

                if mode == "prefill":
                    call(calls, f"{lp}.kda.b", "gemm_bf16_32x2560_tokens",
                         [_b("h_norm"), _b(f"{lp}.kda.b_w"), _b("kda_b"), _v("tokens"), _i32(32), _i32(H)])
                    call(calls, f"{lp}.kda.core", "kda_recurrent_prefill",
                         [_b("kda_qkvfg"), _b(f"{lp}.kda.conv_w"), _b("kda_b"), _b(f"{lp}.kda.A_log"), _b(f"{lp}.kda.dt_bias"),
                          _b(f"{lp}.kda.o_norm_w"), _s("kda"), _b("kda_lines"), _b("positions"), _b("kda_o_normed"),
                          _v("tokens"), _i32(lk), _i32(max_seqs), _f32(eps), _b("kda_qkv_conv"), _b("fp8_aq"), _b("fp8_sa")])
                elif mode == "decode":
                    call(calls, f"{lp}.kda.core", "kda_decode_step",
                         [_b("kda_qkvfg"), _b(f"{lp}.kda.conv_w"), _b("h_norm"), _b(f"{lp}.kda.b_w"), _b(f"{lp}.kda.A_log"), _b(f"{lp}.kda.dt_bias"),
                          _b(f"{lp}.kda.o_norm_w"), _s("kda"), _b("kda_lines"), _b("kda_o_normed"),
                          _v("seqs"), _i32(lk), _i32(max_seqs), _f32(eps)])
                elif mode == "verify_tree4":
                    call(calls, f"{lp}.kda.core", "kda_verify_step_tree4",
                         [_b("kda_qkvfg"), _b(f"{lp}.kda.conv_w"), _b("h_norm"), _b(f"{lp}.kda.b_w"), _b(f"{lp}.kda.A_log"), _b(f"{lp}.kda.dt_bias"),
                          _b(f"{lp}.kda.o_norm_w"), _s("kda"), _b("kda_lines"), _b("tree_topo"), _b("kda_conv_raw_step"), _b("kda_replay_kvdb"),
                          _b("kda_o_normed"), _v("seqs"), _i32(lk), _i32(max_seqs), _f32(eps)])
                else:  # verify (rows = verify_rows per seq)
                    call(calls, f"{lp}.kda.core", "kda_verify_step",
                         [_b("kda_qkvfg"), _b(f"{lp}.kda.conv_w"), _b("h_norm"), _b(f"{lp}.kda.b_w"), _b(f"{lp}.kda.A_log"), _b(f"{lp}.kda.dt_bias"),
                          _b(f"{lp}.kda.o_norm_w"), _s("kda"), _b("kda_lines"), _b("kda_conv_raw_step"), _b("kda_replay_kvdb"),
                          _b("kda_o_normed"), _v("seqs"), _i32(verify_rows), _i32(lk), _i32(max_seqs), _f32(eps)])

                emit_fp8_mm(
                    calls, f"{lp}.kda.o_proj", "tokens", "kda_o_normed",
                    f"{lp}.kda.o_w", f"{lp}.kda.o_s", "attn_out", H, 4096,
                    op_suffix="_kda" if mode == "prefill" else "",
                )
            else:
                lm = mla_idx_map[L]
                rope_pos_buf = "tree_positions" if mode == "verify_tree4" else "positions"
                # Parallel MLA prologue: smaller KV+gate branch on lane 1 overlaps q_proj -> q_abs_rope on lane 0
                call(calls, f"{lp}.mla.kv_a", "gemm_bf16",
                     [_b("h_norm"), _b(f"{lp}.mla.kv_a_w"), _b("mla_kv_a"), _v("tokens"), _i32(576), _i32(H)],
                     lane=1, after=[0])
                call(calls, f"{lp}.mla.kv_cache", "mla_kv_cache_tokens",
                     [_b("mla_kv_a"), _b(f"{lp}.mla.kv_norm_w"), _b(rope_pos_buf), _b("slot_mapping"), _s("kv"),
                      _v("tokens"), _i32(lm), _f32(eps)],
                     lane=1)
                call(calls, f"{lp}.mla.g_proj", "gemm_bf16_32x2560_tokens",
                     [_b("h_norm"), _b(f"{lp}.mla.g_w"), _b("mla_g_raw"), _v("tokens"), _i32(32), _i32(H)],
                     lane=1)
                emit_fp8_mm(calls, f"{lp}.mla.q_proj", "tokens", "h_norm", f"{lp}.mla.q_w", f"{lp}.mla.q_s", "mla_q_proj", 6144, H)
                call(calls, f"{lp}.mla.q_abs_rope", "mla_q_absorb_rope_tokens",
                     [_b("mla_q_proj"), _b(f"{lp}.mla.kv_b_w"), _b(rope_pos_buf), _b("mla_q_abs"), _v("tokens")])

                if mode == "prefill":
                    call(calls, f"{lp}.mla.attn", "mla_attn_prefill",
                         [_b("mla_q_abs"), _s("kv"), _b("block_table"), _b("positions"), _b("mla_o_lat"),
                          _v("tokens"), _i32(lm), _i32(max_blocks)],
                         after=[1])
                elif mode == "verify_tree4":
                    call(calls, f"{lp}.mla.attn_sp", "mla_attn_split_r4_tree4",
                         [_b("mla_q_abs"), _s("kv"), _b("block_table"), _b("positions"), _b("tree_topo"),
                          _b("mla_partial_o"), _b("mla_partial_m"), _b("mla_partial_l"),
                          _v("seqs"), _i32(4), _i32(lm), _i32(max_blocks), _i32(MLA_SPLITS)],
                         after=[1])
                    call(calls, f"{lp}.mla.attn_red", "mla_attn_reduce_r4",
                         [_b("mla_partial_o"), _b("mla_partial_m"), _b("mla_partial_l"), _b("mla_o_lat"),
                          _v("tokens"), _i32(MLA_SPLITS)])
                else:
                    rps = 1 if mode == "decode" else verify_rows
                    sp_op = (
                        "mla_attn_split_tokens" if rps == 1
                        else "mla_attn_split_r2" if rps == 2
                        else "mla_attn_split_r4"
                    )
                    call(calls, f"{lp}.mla.attn_sp", sp_op,
                         [_b("mla_q_abs"), _s("kv"), _b("block_table"), _b("positions"),
                          _b("mla_partial_o"), _b("mla_partial_m"), _b("mla_partial_l"),
                          _v("seqs"), _i32(rps), _i32(lm), _i32(max_blocks), _i32(MLA_SPLITS)],
                         after=[1])
                    red_op = (
                        "mla_attn_reduce_tokens" if rps == 1
                        else "mla_attn_reduce_r2" if rps == 2
                        else "mla_attn_reduce_r4"
                    )
                    call(calls, f"{lp}.mla.attn_red", red_op,
                         [_b("mla_partial_o"), _b("mla_partial_m"), _b("mla_partial_l"), _b("mla_o_lat"),
                          _v("tokens"), _i32(MLA_SPLITS)])

                call(calls, f"{lp}.mla.v_up_gate", "mla_v_up_gate_tokens",
                     [_b("mla_o_lat"), _b(f"{lp}.mla.kv_b_w"), _b("mla_g_raw"), _b("mla_attn_h"), _v("tokens")])
                if mode == "prefill":
                    kv_chunk_args = [
                        {"expr": _clamp("ctx", c * MLA_KV_CHUNK, MLA_KV_CHUNK)}
                        for c in range(num_kv_chunks)
                    ]
                    call(calls, f"{lp}.mla.prefill_unabs", "mla_prefill_unabs",
                         [_b("mla_q_proj"), _s("kv"), _b("block_table"), _b("positions"),
                          _b(f"{lp}.mla.kv_b_w"), _b("mla_g_raw"), _b("mla_attn_h"),
                          _v("tokens"), _v("ctx"), _i32(lm), _i32(max_blocks)] + kv_chunk_args)
                emit_fp8_mm(calls, f"{lp}.mla.dense", "tokens", "mla_attn_h", f"{lp}.mla.o_w", f"{lp}.mla.o_s", "attn_out", H, 4096)

            # Residual add + post_attention_layernorm (dual BF16 + FP8-SM120 output at tokens >= 512)
            call(calls, f"{lp}.post_norm", "add_rms_norm_fp8_tokens",
                 [_b("hidden"), _b("attn_out"), _b(f"{lp}.post_norm"), _b("h_norm"), _b("fp8_aq"), _b("fp8_sa"), _v("tokens"), _i32(H), _f32(eps)])

            # Dense MLP (L < 2) or MoE (L >= 2)
            if L < first_k_dense:
                emit_fp8_mm(calls, f"{lp}.mlp.gu", "tokens", "h_norm", f"{lp}.mlp.gu_w", f"{lp}.mlp.gu_s", "dense_gu", 2 * dense_inter, H)
                call(calls, f"{lp}.mlp.act", "silu_mul_dense_fp8_tokens",
                     [_b("dense_gu"), _b("dense_act"), _b("fp8_aq"), _b("fp8_sa"), _v("tokens"), _i32(dense_inter), _f32(0.0)])
                emit_fp8_mm(calls, f"{lp}.mlp.down", "tokens", "dense_act", f"{lp}.mlp.down_w", f"{lp}.mlp.down_s", "mlp_out", H, dense_inter)
                call(calls, f"{lp}.mlp.res", "add_h_tokens", [_b("hidden"), _b("mlp_out"), _v("tokens"), _i32(H)])
            else:
                if L + 1 < num_layers:
                    emit_moe_block(calls, f"{lp}.moe", L, "tokens", "hidden", "h_norm", f"l{L + 1}.in_norm", "h_norm", emit_fp8=True)
                else:
                    emit_moe_block(calls, f"{lp}.moe", L, "tokens", "hidden", "h_norm", "model_norm", "h_final", emit_fp8=False)

    def emit_mtp_kv_only(
        calls: list[dict[str, Any]],
        label_prefix: str,
        rv: str,
        *,
        kv_cache_after: list[int] | None = None,
    ) -> None:
        """Populate MTP layer 42's FP8 MLA KV cache (mla_idx = 7) from (mtp_tok, mtp_h_in, mtp_pos, mtp_slot)."""
        lm = mla_idx_map[num_layers]
        call(calls, f"{label_prefix}.emb", f"embed_{rv}", [_b("mtp_tok"), _b("word_embeddings"), _b("mtp_emb"), _v(rv), _i32(H)])
        call(calls, f"{label_prefix}.eh_cat", f"eh_cat_norm_{rv}",
             [_b("mtp_emb"), _b("mtp_h_in"), _b("l42.enorm"), _b("l42.hnorm"), _b("mtp_eh_cat"), _v(rv), _i32(H), _f32(eps)])
        emit_fp8_mm(calls, f"{label_prefix}.eh_proj", rv, "mtp_eh_cat", "l42.eh_w", "l42.eh_s", "mtp_hidden", H, 2 * H)
        call(calls, f"{label_prefix}.in_norm", f"rms_norm_{rv}",
             [_b("mtp_hidden"), _b("l42.in_norm"), _b("mtp_h_norm"), _v(rv), _i32(H), _f32(eps)])
        call(calls, f"{label_prefix}.kv_a", "gemm_bf16",
             [_b("mtp_h_norm"), _b("l42.mla.kv_a_w"), _b("mla_kv_a"), _v(rv), _i32(576), _i32(H)])
        call(calls, f"{label_prefix}.kv_cache", f"mla_kv_cache_{rv}",
             [_b("mla_kv_a"), _b("l42.mla.kv_norm_w"), _b("mtp_pos"), _b("mtp_slot"), _s("kv"),
              _v(rv), _i32(lm), _f32(eps)],
             after=kv_cache_after)

    def emit_mtp_full_draft(calls: list[dict[str, Any]], pfx: str = "mtp.draft", *, top4: bool = False) -> None:
        """Full MTP layer 42 forward over `seqs` rows -> mtp_final [seqs, H] and draft argmax or top-4 probs."""
        L = num_layers
        lm = mla_idx_map[L]
        call(calls, f"{pfx}.emb", "embed_seqs", [_b("mtp_tok"), _b("word_embeddings"), _b("mtp_emb"), _v("seqs"), _i32(H)])
        call(calls, f"{pfx}.eh_cat", "eh_cat_norm_seqs",
             [_b("mtp_emb"), _b("mtp_h_in"), _b("l42.enorm"), _b("l42.hnorm"), _b("mtp_eh_cat"), _v("seqs"), _i32(H), _f32(eps)])
        emit_fp8_mm(calls, f"{pfx}.eh_proj", "seqs", "mtp_eh_cat", "l42.eh_w", "l42.eh_s", "mtp_hidden", H, 2 * H)
        call(calls, f"{pfx}.in_norm", "rms_norm_seqs",
             [_b("mtp_hidden"), _b("l42.in_norm"), _b("mtp_h_norm"), _v("seqs"), _i32(H), _f32(eps)])

        # Gated MLA (mla_idx = 7, rows_per_seq = 1): KV+gate on lane 1 parallel to Q path on lane 0
        call(calls, f"{pfx}.kv_a", "gemm_bf16",
             [_b("mtp_h_norm"), _b("l42.mla.kv_a_w"), _b("mla_kv_a"), _v("seqs"), _i32(576), _i32(H)],
             lane=1, after=[0])
        call(calls, f"{pfx}.kv_cache", "mla_kv_cache_seqs",
             [_b("mla_kv_a"), _b("l42.mla.kv_norm_w"), _b("mtp_pos"), _b("mtp_slot"), _s("kv"),
              _v("seqs"), _i32(lm), _f32(eps)],
             lane=1)
        call(calls, f"{pfx}.g_proj", "gemm_bf16_32x2560_seqs",
             [_b("mtp_h_norm"), _b("l42.mla.g_w"), _b("mla_g_raw"), _v("seqs"), _i32(32), _i32(H)],
             lane=1)
        emit_fp8_mm(calls, f"{pfx}.q_proj", "seqs", "mtp_h_norm", "l42.mla.q_w", "l42.mla.q_s", "mla_q_proj", 6144, H)
        call(calls, f"{pfx}.q_abs_rope", "mla_q_absorb_rope_seqs",
             [_b("mla_q_proj"), _b("l42.mla.kv_b_w"), _b("mtp_pos"), _b("mla_q_abs"), _v("seqs")])
        call(calls, f"{pfx}.attn_sp", "mla_attn_split_seqs",
             [_b("mla_q_abs"), _s("kv"), _b("block_table"), _b("mtp_pos"),
              _b("mla_partial_o"), _b("mla_partial_m"), _b("mla_partial_l"),
              _v("seqs"), _i32(1), _i32(lm), _i32(max_blocks), _i32(MLA_SPLITS)],
             after=[1])
        call(calls, f"{pfx}.attn_red", "mla_attn_reduce_seqs",
             [_b("mla_partial_o"), _b("mla_partial_m"), _b("mla_partial_l"), _b("mla_o_lat"),
              _v("seqs"), _i32(MLA_SPLITS)])
        call(calls, f"{pfx}.v_up_gate", "mla_v_up_gate_seqs",
             [_b("mla_o_lat"), _b("l42.mla.kv_b_w"), _b("mla_g_raw"), _b("mla_attn_h"), _v("seqs")])
        emit_fp8_mm(calls, f"{pfx}.dense", "seqs", "mla_attn_h", "l42.mla.o_w", "l42.mla.o_s", "attn_out", H, 4096)

        # Residual + post_norm + MoE (layer 42, no swiglu clamp; combine fused with l42.final_norm -> mtp_final)
        call(calls, f"{pfx}.post_norm", "add_rms_norm_seqs",
             [_b("mtp_hidden"), _b("attn_out"), _b("l42.post_norm"), _b("mtp_h_norm"), _v("seqs"), _i32(H), _f32(eps)])
        emit_moe_block(calls, f"{pfx}.moe", L, "seqs", "mtp_hidden", "mtp_h_norm", "l42.final_norm", "mtp_final", emit_fp8=False)

        # Group-128 INT4 draft lm_head fused with greedy argmax (round) or Top-4 + Online Softmax (round_k3 tree4)
        if top4:
            call(calls, f"{pfx}.lm_head", "lm_head_int4_top4_seqs",
                 [_b("mtp_final"), _b("lm_head_int4"), _b("lm_head_int4_scale"),
                  _b("mtp_top4_ids"), _b("mtp_top4_probs"), _v("seqs"), _i32(V), _i32(H)])
        else:
            call(calls, f"{pfx}.lm_head", "lm_head_int4_argmax_seqs",
                 [_b("mtp_final"), _b("lm_head_int4"), _b("lm_head_int4_scale"), _b("mtp_draft_tok"), _v("seqs"), _i32(V), _i32(H)])

    # ------------------------------------------------------------------------
    # 8. Programs: derive, prefill, decode, round, round_k3
    # ------------------------------------------------------------------------
    derive_calls: list[dict[str, Any]] = [
        {
            "label": "derive.lm_head_int8",
            "op": "lm_head_quant_int8",
            "args": [_b("lm_head"), _b("lm_head_int8"), _b("lm_head_scale"), _i32(V), _i32(H)],
        },
        {
            "label": "derive.lm_head_int4",
            "op": "lm_head_quant_int4_g128",
            "args": [_b("lm_head"), _b("lm_head_int4"), _b("lm_head_int4_scale"), _i32(V), _i32(H)],
        },
    ]
    for L in range(first_k_dense, num_layers + num_mtp):
        derive_calls.extend([
            {"label": f"derive.l{L}.moe.w13", "op": "moe_repack_w13", "args": [_b(f"l{L}.moe.w13_src"), _b(f"l{L}.moe.w13")]},
            {"label": f"derive.l{L}.moe.s13", "op": "moe_repack_s13", "args": [_b(f"l{L}.moe.s13_src"), _b(f"l{L}.moe.s13")]},
            {"label": f"derive.l{L}.moe.w2",  "op": "moe_repack_w2",  "args": [_b(f"l{L}.moe.w2_src"),  _b(f"l{L}.moe.w2")]},
            {"label": f"derive.l{L}.moe.s2",  "op": "moe_repack_s2",  "args": [_b(f"l{L}.moe.s2_src"),  _b(f"l{L}.moe.s2")]},
        ])
    mb.program("derive", derive_calls, derive=True)

    # Program 1: prefill (groups = 1, rows = tokens)
    prefill_calls: list[dict[str, Any]] = []
    emit_target_backbone(prefill_calls, "prefill", "token_ids")
    call(prefill_calls, "last_row", "copy_last_row", [_b("h_final"), _b("last_h"), _v("tokens"), _i32(H)])
    call(prefill_calls, "lm_head", "lm_head_int8_seqs", [_b("last_h"), _b("lm_head_int8"), _b("lm_head_scale"), _b("logits"), _v("seqs"), _i32(V), _i32(H)])
    call(prefill_calls, "sample", "sample_seqs",
         [_b("logits"), _b("temperature"), _b("top_k"), _b("top_p"), _b("min_p"), _b("seed"), _b("seq_lens"),
          _b("next_token"), _v("seqs"), _i32(V)])
    # Populate MTP KV cache for positions [0..T-2] (or [start-1..start+T-2]) and save carry h_{end-1}
    call(prefill_calls, "mtp.pre_build", "mtp_prefill_build",
         [_b("token_ids"), _b("positions"), _b("slot_mapping"), _b("block_table"), _b("h_final"),
          _s("mtp_carry"), _b("mtp_lines"), _b("mtp_tok"), _b("mtp_pos"), _b("mtp_slot"), _b("mtp_h_in"), _v("tokens")])
    call(prefill_calls, "mtp.pre_save", "mtp_prefill_save_carry",
         [_b("h_final"), _s("mtp_carry"), _b("mtp_lines"), _v("tokens")])
    emit_mtp_kv_only(prefill_calls, "mtp.pre_kv", "tokens")
    mb.program("prefill", prefill_calls, batch={"groups": 1, "rows": "tokens", "context": "ctx"})

    # Program 2: decode (groups = max_seqs, rows = 1, CUDA Graph)
    decode_calls: list[dict[str, Any]] = []
    emit_target_backbone(decode_calls, "decode", "token_ids")
    call(decode_calls, "lm_head", "lm_head_int8_seqs", [_b("h_final"), _b("lm_head_int8"), _b("lm_head_scale"), _b("logits"), _v("seqs"), _i32(V), _i32(H)])
    # Overlap zero-DRAM sample on lane 1 with MTP KV/carry maintenance on lane 0, joining at final kv_cache
    call(decode_calls, "sample", "sample_seqs",
         [_b("logits"), _b("temperature"), _b("top_k"), _b("top_p"), _b("min_p"), _b("seed"), _b("seq_lens"),
          _b("next_token"), _v("seqs"), _i32(V)],
         lane=1, after=[0])
    # Maintain MTP KV + carry even across plain decode steps
    call(decode_calls, "mtp.dec_prep", "mtp_decode_prep",
         [_b("token_ids"), _b("positions"), _b("block_table"), _s("mtp_carry"), _b("mtp_lines"),
          _b("mtp_tok"), _b("mtp_pos"), _b("mtp_slot"), _b("mtp_h_in"), _v("seqs"), _i32(max_blocks)])
    call(decode_calls, "mtp.dec_save", "mtp_decode_save_carry",
         [_b("h_final"), _s("mtp_carry"), _b("mtp_lines"), _v("seqs")])
    emit_mtp_kv_only(decode_calls, "mtp.dec_kv", "seqs", kv_cache_after=[1])
    mb.program("decode", decode_calls, batch={"groups": max_seqs, "rows": 1}, graph=True)

    def emit_round_program(prog_name: str, spec_rows: int, tok_out_buf: str, count_out_buf: str) -> None:
        k = spec_rows - 1
        rc: list[dict[str, Any]] = []
        # Step A: k autoregressive MTP draft steps (step 0 at P-1, step j at P+j-1)
        call(rc, "mtp.draft_prep", "mtp_round_draft_prep",
             [_b("token_ids"), _b("positions"), _b("block_table"), _s("mtp_carry"), _b("mtp_lines"),
              _b("mtp_tok"), _b("mtp_pos"), _b("mtp_slot"), _b("mtp_h_in"),
              _v("seqs"), _i32(spec_rows), _i32(max_blocks)])
        emit_mtp_full_draft(rc, "mtp.draft" if k == 1 else "mtp.draft0")
        for step in range(1, k):
            call(rc, f"mtp.draft{step}_next", "mtp_round_draft_next",
                 [_b("mtp_draft_tok"), _b("mtp_final"), _b("positions"), _b("slot_mapping"),
                  _b("mtp_draft_toks"), _b("mtp_tok"), _b("mtp_pos"), _b("mtp_slot"), _b("mtp_h_in"),
                  _v("seqs"), _i32(spec_rows), _i32(step)])
            emit_mtp_full_draft(rc, f"mtp.draft{step}")

        # Step B: Splice verify_ids = [anchor, draft_0, ..., draft_{k-1}] and run 42-layer target verify
        splice_op = "mtp_splice_verify_k1" if k == 1 else "mtp_splice_verify"
        call(rc, "mtp.splice", splice_op,
             [_b("token_ids"), _b("mtp_draft_tok"), _b("mtp_draft_toks"), _b("verify_ids"),
              _v("seqs"), _i32(spec_rows)])
        emit_target_backbone(rc, "verify", "verify_ids", verify_rows=spec_rows)

        # Step C: Exact target sampling on all spec_rows * seqs verify rows -> tok_out_buf [seqs, spec_rows]
        # Overlap sampling param expansion on lane 1 with lm_head on lane 0
        call(rc, "verify.expand_samp", "mtp_expand_sampling",
             [_b("temperature"), _b("top_k"), _b("top_p"), _b("min_p"), _b("seed"), _b("seq_lens"),
              _b("row_temperature"), _b("row_top_k"), _b("row_top_p"), _b("row_min_p"), _b("row_seed"), _b("row_seq_lens"),
              _v("seqs"), _i32(spec_rows)],
             lane=1, after=[0])
        call(rc, "verify.lm_head", "lm_head_int8_tokens",
             [_b("h_final"), _b("lm_head_int8"), _b("lm_head_scale"), _b("verify_scores"), _v("tokens"), _i32(V), _i32(H)])
        call(rc, "verify.sample", "sample_tokens",
             [_b("verify_scores"), _b("row_temperature"), _b("row_top_k"), _b("row_top_p"), _b("row_min_p"),
              _b("row_seed"), _b("row_seq_lens"), _b(tok_out_buf), _v("tokens"), _i32(V)],
             after=[1])

        # Step D: Accept count + KDA/conv/MTP state commit + exact MTP KV catch-up for [P .. P+nacc-2]
        # Overlap KDA state/conv commits on lane 1 with MTP KV catch-up on lane 0, joining at final kv_cache
        catchup_stride = 1 if spec_rows == 2 else spec_rows
        catchup_rv = "seqs" if catchup_stride == 1 else "tokens"
        call(rc, "mtp.count_commit", "mtp_spec_count_and_commit",
             [_b("mtp_draft_toks"), _b(tok_out_buf), _b("positions"), _b("slot_mapping"), _b("h_final"),
              _s("mtp_carry"), _b("mtp_lines"), _b(count_out_buf),
              _b("mtp_tok"), _b("mtp_pos"), _b("mtp_slot"), _b("mtp_h_in"),
              _v("seqs"), _i32(spec_rows), _i32(catchup_stride)])
        call(rc, "kda.conv_commit", "kda_conv1d_commit",
             [_b("kda_conv_raw_step"), _s("kda"), _b("kda_lines"), _b(count_out_buf),
              _v("seqs"), _i32(spec_rows), _i32(max_seqs)],
             lane=1, after=[0])
        call(rc, "kda.state_commit", "kda_state_commit",
             [_b("kda_replay_kvdb"), _s("kda"), _b("kda_lines"), _b(count_out_buf),
              _v("seqs"), _i32(spec_rows), _i32(max_seqs)],
             lane=1)
        emit_mtp_kv_only(rc, "mtp.catchup_kv", catchup_rv, kv_cache_after=[1])

        mb.program(prog_name, rc, batch={"groups": max_seqs, "rows": spec_rows}, graph=True)

    def emit_round_tree4_program(prog_name: str, tok_out_buf: str, count_out_buf: str) -> None:
        """Emit M = 4 Same-Budget Dynamic Speculative Tree round (3-stage static single-graph)."""
        rc: list[dict[str, Any]] = []
        # Step A: 3-stage adaptive M = 4 tree draft (exact same 3 MTP steps as linear k = 3)
        call(rc, "mtp.draft_prep", "mtp_round_draft_prep",
             [_b("token_ids"), _b("positions"), _b("block_table"), _s("mtp_carry"), _b("mtp_lines"),
              _b("mtp_tok"), _b("mtp_pos"), _b("mtp_slot"), _b("mtp_h_in"),
              _v("seqs"), _i32(4), _i32(max_blocks)])
        emit_mtp_full_draft(rc, "mtp.draft0", top4=True)
        call(rc, "mtp.tree4_s0_next", "mtp_tree4_stage0_next",
             [_b("mtp_top4_ids"), _b("mtp_top4_probs"), _b("mtp_final"), _b("positions"), _b("slot_mapping"),
              _b("mtp_h_stage0"), _b("tree_cand_ids"), _b("tree_cand_probs"),
              _b("mtp_tok"), _b("mtp_pos"), _b("mtp_slot"), _b("mtp_h_in"), _v("seqs")])
        emit_mtp_full_draft(rc, "mtp.draft1", top4=True)
        call(rc, "mtp.tree4_s1_next", "mtp_tree4_stage1_next",
             [_b("mtp_top4_ids"), _b("mtp_top4_probs"), _b("mtp_final"), _b("mtp_h_stage0"),
              _b("positions"), _b("slot_mapping"), _b("tree_cand_ids"), _b("tree_cand_probs"),
              _b("tree_branch"), _b("mtp_tok"), _b("mtp_pos"), _b("mtp_slot"), _b("mtp_h_in"), _v("seqs")])
        emit_mtp_full_draft(rc, "mtp.draft2", top4=True)
        call(rc, "mtp.tree4_finalize", "mtp_tree4_stage2_finalize",
             [_b("token_ids"), _b("positions"), _b("mtp_top4_ids"), _b("mtp_top4_probs"),
              _b("tree_cand_ids"), _b("tree_cand_probs"), _b("tree_branch"),
              _b("verify_ids"), _b("tree_positions"), _b("tree_topo"), _v("seqs")])

        # Step B: 42-layer target tree verification (tree-masked KDA + decoupled-RoPE/masked MLA)
        emit_target_backbone(rc, "verify_tree4", "verify_ids", verify_rows=4)

        # Step C: Exact target sampling on all 4 * seqs tree nodes -> verify_sampled_toks (zero aliasing)
        # Overlap tree-depth sampling param expansion on lane 1 with lm_head on lane 0
        call(rc, "verify.expand_samp", "mtp_expand_sampling_tree4",
             [_b("temperature"), _b("top_k"), _b("top_p"), _b("min_p"), _b("seed"), _b("seq_lens"), _b("tree_topo"),
              _b("row_temperature"), _b("row_top_k"), _b("row_top_p"), _b("row_min_p"), _b("row_seed"), _b("row_seq_lens"),
              _v("seqs"), _i32(4)],
             lane=1, after=[0])
        call(rc, "verify.lm_head", "lm_head_int8_tokens",
             [_b("h_final"), _b("lm_head_int8"), _b("lm_head_scale"), _b("verify_scores"), _v("tokens"), _i32(V), _i32(H)])
        call(rc, "verify.sample", "sample_tokens",
             [_b("verify_scores"), _b("row_temperature"), _b("row_top_k"), _b("row_top_p"), _b("row_min_p"),
              _b("row_seed"), _b("row_seq_lens"), _b("verify_sampled_toks"), _v("tokens"), _i32(V)],
             after=[1])

        # Step D: Exact-Match tree walk + MLA KV compaction + KDA conv/state replay + MTP KV catch-up
        # Overlap KDA state/conv commits on lane 1 with MLA KV compaction + MTP KV catch-up on lane 0, joining at final kv_cache
        call(rc, "mtp.count_commit", "mtp_tree4_count_and_commit",
             [_b("verify_ids"), _b("tree_topo"), _b("verify_sampled_toks"), _b("positions"), _b("slot_mapping"),
              _b("h_final"), _s("mtp_carry"), _b("mtp_lines"),
              _b(tok_out_buf), _b(count_out_buf), _b("tree_win_path"),
              _b("mtp_tok"), _b("mtp_pos"), _b("mtp_slot"), _b("mtp_h_in"), _v("seqs")])
        call(rc, "kda.conv_commit", "kda_conv1d_commit_tree4",
             [_b("kda_conv_raw_step"), _s("kda"), _b("kda_lines"), _b(count_out_buf), _b("tree_win_path"),
              _v("seqs"), _i32(max_seqs)],
             lane=1, after=[0])
        call(rc, "kda.state_commit", "kda_state_commit_tree4",
             [_b("kda_replay_kvdb"), _s("kda"), _b("kda_lines"), _b(count_out_buf), _b("tree_win_path"),
              _v("seqs"), _i32(max_seqs)],
             lane=1)
        call(rc, "mla.kv_compact", "mla_kv_compact_tree4",
             [_s("kv"), _b("slot_mapping"), _b(count_out_buf), _b("tree_win_path"), _v("seqs")])
        emit_mtp_kv_only(rc, "mtp.catchup_kv", "tokens", kv_cache_after=[1])

        mb.program(prog_name, rc, batch={"groups": max_seqs, "rows": 4}, graph=True)

    # Program 3: round (MTP k=1 speculative round: groups = max_seqs, rows = 2, CUDA Graph)
    emit_round_program("round", 2, "round_tokens", "round_count")
    # Program 4: round_k3 (M = 4 dynamic speculative tree round: groups = max_seqs, rows = 4, CUDA Graph)
    emit_round_tree4_program("round_k3", "round_tokens_k3", "round_count")

    return mb.to_dict()


def write_kern_toml(
    manifest_rel: str,
    kernels_rel: str,
    checkpoint: str | None,
    profile: str,
    capacity: int = 524288,
) -> None:
    lines = [
        "gpu = 0",
        f"capacity = {capacity}",
        "",
        f"[targets.{profile}]",
        f"manifest = {json.dumps(manifest_rel)}",
        f"kernels = {json.dumps(kernels_rel)}",
    ]
    if checkpoint:
        lines.append(f"weights = [{json.dumps(checkpoint)}]")
        tok = Path(checkpoint) / "tokenizer.json"
        if tok.is_file():
            lines.append(f"tokenizer = {json.dumps(str(tok))}")
    (ROOT / "kern.toml").write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arch", default="", help="Target SM arch (default from model.toml)")
    ap.add_argument("--profile", default="serve", help="Profile key under [profiles.*] in model.toml")
    ap.add_argument("--checkpoint", default="", help="Optional path to HuggingFace checkpoint dir")
    ap.add_argument("--out", default="", help="Override output manifest path")
    ap.add_argument("--write-kern-toml", action="store_true", help="Write local kern.toml for this target")
    ap.add_argument("--no-verify", action="store_true", help="Skip `kern verify` check")
    ap.add_argument("--kern-bin", default=os.environ.get("KERN_BIN", "kern"))
    args = ap.parse_args()

    model_cfg = tomllib.loads((ROOT / "model.toml").read_text())
    precision_cfg = tomllib.loads((ROOT / "precision.toml").read_text())
    arch = args.arch or model_cfg["targets"]["default_arch"]

    index_path = ROOT / "build" / arch / "build_index.json"
    if not index_path.is_file():
        raise SystemExit(f"missing {index_path.relative_to(ROOT)}; run scripts/build.py --arch {arch} first")
    build_index = json.loads(index_path.read_text())

    ckpt_path = args.checkpoint or model_cfg["model"].get("checkpoint", "")
    checkpoint_cfg = None
    if ckpt_path:
        cfg_file = Path(ckpt_path) / "config.json"
        if cfg_file.is_file():
            checkpoint_cfg = json.loads(cfg_file.read_text())

    manifest = build_manifest(model_cfg, precision_cfg, build_index, args.profile, checkpoint_cfg)

    out_path = (
        Path(args.out)
        if args.out
        else ROOT / "artifacts" / "manifests" / arch / f"{args.profile}.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")

    if args.write_kern_toml:
        rel_manifest = os.path.relpath(out_path, ROOT)
        rel_kernels = os.path.relpath(ROOT / "artifacts" / "kernels" / arch, ROOT)
        prof_cfg = model_cfg["profiles"][args.profile]
        default_capacity = max(65536, int(prof_cfg.get("max_context", 32768)) * 4)
        local_ckpt = args.checkpoint or (ckpt_path if ckpt_path and Path(ckpt_path).is_dir() else "")
        local_ckpt = local_ckpt or os.environ.get("KERN_WEIGHTS", "")
        write_kern_toml(rel_manifest, rel_kernels, local_ckpt or None, args.profile, capacity=default_capacity)

    if not args.no_verify:
        if shutil.which(args.kern_bin):
            subprocess.run([args.kern_bin, "verify", str(out_path)], check=True)
        else:
            print(f"note: `{args.kern_bin}` not on PATH; skipped `kern verify`")


if __name__ == "__main__":
    main()
