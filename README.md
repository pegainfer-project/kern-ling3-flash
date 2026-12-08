# kern-ling3-flash

[`kern`](https://github.com/pegainfer-project/kern) zero-JIT schema v7 model package for **Ling-3.0-flash-fp4** ([`inclusionAI/Ling-3.0-flash-fp4`](https://huggingface.co/inclusionAI/Ling-3.0-flash-fp4), `BailingMoeV3ForCausalLM`, `model_type = "bailing_hybrid"`), tuned for single-GPU **NVIDIA DGX Spark (GB10, `sm_121a`)**.

## Performance Highlights (NVIDIA GB10, `sm_121a`)

Detailed roofline calibration, workload sizing, CUPTI/`nsys` kernel breakdowns, system comparisons, and exploration reports are documented in:
- **[GB10 Hardware Roofline, Workstation Workload Design & Operator SOL Analysis](docs/gb10_roofline.md)**
- **[Performance Comparison: `kern-ling3-flash` vs. SGLang on NVIDIA GB10](docs/sglang_comparison.md)**
- **[Small-Batch Weight Compression Exploration on NVIDIA GB10](docs/explore/weight_compression.md)**
- **[Advanced Speculative Decoding Exploration on NVIDIA GB10](docs/explore/speculative_decoding.md)**
- **[Long-Context Quantization Evaluation on `Ling-3.0-flash-fp4` (GraphWalks, Up to 180K Tokens)](docs/long_context_eval.md)**

### Integrated Low-Bit Compression + `M = 4` Dynamic Speculative Tree + 2-Lane Overlap (Default)

This branch stacks both orthogonal optimizations inside the existing single unified CUDA Graph ABI with zero `kern` runtime modifications:
- **Small-Batch Weight Compression (`hybrid_pareto`, `M <= 32`)**: Startup derivation compresses `75.1%` of main-layer FP8 linear weights to `INT4_MSE_ASYM_G64`, protects the `24.9%` residual-stream writers in `FP6_E2M3_G128`, compresses Target `lm_head` to Group-128 `INT6`, and keeps all `M >= 33` prefill compute on original FP8 Tensor Cores (`+1.45 GiB` net steady-state VRAM; disable with `--compression-recipe none` for `0.000000` KL delta).
- **`M = 4` Dynamic Speculative Tree + Schema v7 2-Lane Overlap (`round_k3`)**: Replaces the linear MTP-3 chain with a 3-stage same-budget dynamic tree (fused Top-4 + online safe-softmax INT4 draft `lm_head`, Exact-Match tree verification, decoupled MLA RoPE/KV compaction, register-resident KDA tree recurrence) paired with bubble-targeted native 2-lane CUDA Graph overlap (`-1.04%` p50 / `-1.30%` p10 on top of low-bit compression alone, `24/24` faster).

| Workload / Temperature Regime (BS=1, GB10 `sm_121a`) | FP8 Linear Baseline (`master`) | **Integrated (`hybrid_pareto` + Tree4 + 2-Lane)** | Delta |
|---|---:|---:|---:|
| **32K/2K Plain Decode** (`--rows 1`, `T = 0.0`) | `49.20 tok/s` (`20.33 ms`, TTFT `5.00 s`) | **`63.90 tok/s`** (`15.65 ms`, TTFT `4.97 s`) | **`+29.9%`** |
| **32K/2K Long-Context Greedy** (`--rows 4`, `T = 0.0`, 3 runs) | `86.11 tok/s` (`11.61 ms`, `34.44 ms/round`) | **`101.01 tok/s`** (peak **`107.1`**, `9.90 ms`, `29.60 ms/round`) | **`+17.3%`** |
| **5-Shot GSM8K CoT `Q0–Q49`** (`T = 0.6`, `top_p=0.95`, `top_k=29`) | `82.35 tok/s` (`AL=2.723`, `33.06 ms/round`, `98.0%`) | **`97.62 tok/s`** (`AL=2.771`, `28.38 ms/round`, **`98.0%`**, P50 `-13.7%`) | **`+18.5%`** *(50/50 faster)* |
| **Open Generation** (`T = 0.8`, `top_p=0.95`, `top_k=50`, 10 prompts) | `72.27 tok/s` (`67.04` prose, `AL=2.296`) | **`88.95 tok/s`** (**`86.23` prose**, `AL=2.406`, `27.05 ms/round`) | **`+23.1%`** *(**`+28.6%`** prose, 10/10)* |
| **High-Entropy Full-Vocab Open** (`T = 1.0`, `top_p=0.95`, 10 prompts) | `65.20 tok/s` (`62.35` prose, `AL=2.215`) | **`78.10 tok/s`** (**`75.45` prose**, `AL=2.300`, `29.45 ms/round`) | **`+19.8%`** *(10/10 faster)* |
| **Workstation ABBA (`serve.toml` / `guard.toml`)** | `11,262.7 ms` / `1,740.8 ms` | **`10,073.9 ms`** (`p10: 9,894.8 ms`) / **`1,718.2 ms`** | **`-10.56%`** *(24/24)* / **`-1.30%`** |

*Same-node GB10 comparison against `master@7ec781b` (`prefill` chunks `c64/c1024/c4096` change `-1.56%` to `+0.06%`, zero regression); the table below reproduces the prior FP8 linear baseline vs. SGLang from `docs/sglang_comparison.md`.*

### FP8 Linear Baseline vs. SGLang (Head-to-Head, `docs/sglang_comparison.md`)

| Workload / Metric (BS=1) | `kern-ling3-flash` *(FP8 linear baseline)* | Full SGLang *(Humming + FP8 LM Head + MTP-3)* | Margin |
|---|---:|---:|---:|
| **32K Fresh Prefill TTFT** (32K/2K, greedy) | **`4.99–5.01 s`** (`6,540–6,562 tok/s`) | `8.44 s` | **`1.68×` faster** |
| **32K/2K Plain Decode** (`--rows 1`) | **`49.20 tok/s`** (`20.33 ms` TPOT) | `44.24 tok/s` (`22.61 ms`) | **`+11.2%`** |
| **32K/2K MTP-3 Decode** (`--rows 4`) | **`86.04 tok/s`** (`11.62 ms`, `34.5 ms/round`) | `65.65 tok/s` (`15.23 ms`, `43.9 ms/round`) | **`+31.1%`** (`-21.4%` round) |
| **5-Shot GSM8K CoT** (matched `Q0–Q49`) | **`82.31 tok/s`** (`12.15 ms`, `98.0%` acc) | `66.81 tok/s` (`14.97 ms`, `98.0%` acc) | **`+23.2%`** |
| **Cold Start / Resident GPU Memory** | **`16.3–16.7 s`** / **`68.15 GiB`** | `206–228 s` / `77.1 GiB` | **`12.6–13.7×` faster / `-9.0 GiB`** |

## Model & Precision Summary

- **Architecture**: 124B total / 5.1B active parameters, 42 main layers (`35` KDA linear-attention + `7` Gated MLA layers at indices `5, 11, 17, 23, 29, 35, 41`) + `1` NEXTN MTP layer (layer `42`, Gated MLA + MoE).
- **MLP / MoE**: Layers `0–1` dense FP8 SwiGLU (`I=6144`); layers `2–42` MoE with `512` MXFP4 routed experts (`I=768`, top-8 `noaux_tc` routing with `n_group=8, topk_group=4`, sigmoid + FP32 `expert_bias`, `routed_scaling_factor=2.5`) + `1` FP8 shared expert (`I=768`), including Bailing V3 clamped SwiGLU limits (`4.0` routed layers `35–41`; `5.0` shared layers `34–39`; `7.0` shared layers `40–41`).
- **Precision & Load-Time Derivation** ([precision.toml](precision.toml)):
  - **Weights**: Disk checkpoint precision is preserved untouched (FP8 E4M3 `128×128` blockwise with `F8_E8M0` scales; MXFP4 E2M1 group-32 routed experts; BF16 embeddings/norms/gates). At startup, a one-shot `derive` program: (1) repacks MXFP4 expert slabs in-place (`+0%` steady VRAM); (2) derives small-batch (`M <= 32`) `INT4_MSE_ASYM_G64` (`kda.qkvfg`, `mla.q`, `dense_mlp`) and `FP6_E2M3_G128` (`kda.o`, `shared_experts`, `mla.dense`) copies while keeping `mtp.eh_proj` and all `M >= 33` prefill weights in original FP8; and (3) derives Target Group-128 `INT6` (`293.8 MiB`) + Draft Group-128 `INT4` (`197.9 MiB`, fused greedy `argmax` for `round` and fused Top-4 + online safe-softmax for `round_k3`) `lm_head` before freeing raw BF16 `lm_head` (`767.5 MiB`) and unused MTP `l42` FP8 sources (`30.6 MiB`). Total retained weights are **`66.80 GiB`** (**`+1.45 GiB`** net vs. the `65.34 GiB` pure-FP8 baseline, selectable via `--compression-recipe none`).
  - **MLA KV Cache**: FP8 E4M3 paged cache (`672 B/tok/layer`, `5,376 B/tok` across 8 MLA layers including MTP).
  - **KDA Recurrent State**: FP32 (`72.46 MiB/slot` across 35 KDA layers) with safe diagonal gate (`-5.0 * sigmoid(exp(A_log) * (f + dt_bias))`) and `W=4` SiLU depthwise conv1d.
- **Serving Profile (`model.toml` `[profiles.serve]`)**: `max_seqs=8`, `max_chunk=4096` (within GB10's 24 MiB L2 cache sweet spot), `max_context=262144` (native 256K context), with `derive`, `prefill`, `decode` (`rows=1`, CUDA Graph), `round` (`k=1` MTP, `rows=2`, CUDA Graph), and `round_k3` (`M=4` dynamic speculative tree with Exact-Match verification & schema v7 2-lane overlap, `rows=4`, single unified CUDA Graph).

## Quickstart: Build, Generate & Serve

```bash
# 0. Initialize submodules and Python environment
git submodule update --init --recursive
uv sync --all-extras
source .venv/bin/activate

# 1. Build and verify pinned sm_121a cubins (12 CUDA + 5 Triton AOT modules)
python scripts/build.py --arch sm_121a --verify-sha

# 2. Emit & statically verify schema v7 manifest (default: hybrid_pareto + M=4 dynamic tree + 2-lane overlap)
#    Optional: --compression-recipe {hybrid_pareto,w6_uniform,w4_max,none}
python scripts/gen.py \
  --arch sm_121a \
  --profile serve \
  --checkpoint /path/to/Ling-3.0-flash-fp4 \
  --write-kern-toml

# 3. Run repository integrity and `kern verify` checks
python scripts/check.py

# 4. Serve OpenAI-compatible HTTP endpoint (recommended GB10 workstation flags; ~74.1 GiB resident)
kern-serve \
  --manifest artifacts/manifests/sm_121a/serve.json \
  --kernels artifacts/kernels/sm_121a \
  --weights /path/to/Ling-3.0-flash-fp4 \
  --max-seqs 4 \
  --seq-slots 24 \
  --capacity 524288 \
  --rows 4 \
  --port 8000
```

## Verification Gates (`sm_121a`, NVIDIA GB10)

| Gate | Command / Suite | Result |
| --- | --- | --- |
| **Static check & SHA pin** | `python scripts/build.py --arch sm_121a --verify-sha` + `python scripts/check.py` | **PASS** (17 pinned cubin modules, schema v7 manifest & 2-lane schedules verified, net VRAM `+1.45 GiB`) |
| **Level 0 (Operator)** | `pytest -v tests/unit/test_ops.py` & `compute-sanitizer --tool memcheck/synccheck` | **127/127 passed** (all 187 low-bit entries + all 6 `M=4` tree topologies & page-crossing KV compaction), **0 sanitizer errors** |
| **Level 1 (Invariants)** | `pytest -v tests/invariants/test_invariants.py` | **5/5 passed** (greedy coherence, chunk-size invariance, prefill-vs-decode KV, eager-vs-graph `rows=1/2/4`, multi-sequence batching) |
| **Anti-drift (`e2e-logits`)** | `kern test e2e-logits` (17 prompts / 46,449 positions vs. BF16-`lm_head` reference) | **`hybrid_pareto`: `mean KL = 6.92e-3`** (`median 4.18e-5`, `r>=2 = 2`); **`--compression-recipe none`: `1.97e-3`** (`r>=2 = 0`) — zero integration drift |
| **Level 2 (Multi-Temp E2E)** | 32K/2K (`rows=1/4`), 5-shot GSM8K (`T=0.6`, `Q0–Q49`), Open (`T=0.8 / 1.0`) | **`63.9 tok/s`** (`rows=1`) / **`101.0 tok/s`** (`32K rows=4`) / **`97.6 tok/s @ 98.0%`** (GSM8K) / **`89.0 tok/s`** (`T=0.8`) / **`78.1 tok/s`** (`T=1.0`) |
| **Long-Context (GraphWalks 256K)** | Paired `none` vs. `hybrid_pareto` (`N=120`, `1.3K–180K` tok, `240` runs, [report](docs/long_context_eval.md)) | **Zero measurable loss**: `BOTH finish=stop` (`N=101`) `F1 0.8963 → 0.8995` (`+0.0032`, `p=0.84`), `>=90K` (`N=48`) `ΔF1=-0.0032` (`p=0.94`), `AL 2.493 vs. 2.491` (`-0.08%`), BS=1 `180K` **`+9.5%–10.5%`** (`68–69 tok/s`) |
| **Workstation `kern bench`** | `workloads/serve.toml` (24 pts) & `workloads/guard.toml` (8 pts), ABBA | `serve`: **`10,073.9 ms`** (`-10.56%` p50 / `-10.80%` p10, **24/24 faster**; `decode-g1-r1-kv1024`: **`15.28 ms`**, `round_k3-g1-r4-kv1024`: **`27.78 ms` p10**); `guard`: **`1,718.2 ms`** (`-1.30%`) |

## Repository Layout

- `model.toml`, `precision.toml`, `kernels.toml` — declarative model profile, precision policy, and pinned AOT kernel build specs.
- `source/` — 12 CUDA kernel modules (`ops_basic.cu`, `bf16_gemm.cu`, `fp8_gemv.cu`, `lowbit_gemv.cu`, `fp8_gemm_sm120.cu`, `lm_head_int8.cu`, `kda_ops.cu`, `mla_ops.cu`, `moe_mxfp4.cu`, `moe_mxfp4_tc.cu`, `sampling.cu`, `spec_mtp.cu`) and 1 Triton AOT module (`fp8_gemm.py`).
- `scripts/build.py`, `scripts/gen.py`, `scripts/check.py`, `scripts/emit_op_specs.py` — reproducible cubin builder, self-contained schema v7 manifest generator, static verifier, and `gpu-roofline` analytical op-specs emitter.
- `docs/` — GB10 roofline & SOL analysis ([gb10_roofline.md](docs/gb10_roofline.md)), SGLang comparison ([sglang_comparison.md](docs/sglang_comparison.md)), small-batch weight compression exploration ([explore/weight_compression.md](docs/explore/weight_compression.md)), advanced speculative decoding exploration ([explore/speculative_decoding.md](docs/explore/speculative_decoding.md)), and long-context quantization evaluation ([long_context_eval.md](docs/long_context_eval.md)).
- `third_party/cutlass`, `third_party/humming` — pinned upstream CUDA kernel submodules.
- `tests/unit/test_ops.py`, `tests/invariants/test_invariants.py`, `tests/e2e/run_eval.py` — Level 0, Level 1, and Level 2 verification suites.
- `workloads/serve.toml`, `workloads/guard.toml`, `results/` — benchmark workloads and bringup verification summaries.
