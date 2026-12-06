# kern-ling3-flash

[`kern`](https://github.com/pegainfer-project/kern) zero-JIT schema v7 model package for **Ling-3.0-flash-fp4** ([`inclusionAI/Ling-3.0-flash-fp4`](https://huggingface.co/inclusionAI/Ling-3.0-flash-fp4), `BailingMoeV3ForCausalLM`, `model_type = "bailing_hybrid"`), tuned for single-GPU **NVIDIA DGX Spark (GB10, `sm_121a`)**.

## Performance Highlights (NVIDIA GB10, `sm_121a`)

Detailed roofline calibration, workload sizing, CUPTI/`nsys` kernel breakdowns, system comparisons, and small-batch weight compression results are documented in:
- **[GB10 Hardware Roofline, Workstation Workload Design & Operator SOL Analysis](docs/gb10_roofline.md)**
- **[Performance Comparison: `kern-ling3-flash` vs. SGLang on NVIDIA GB10](docs/sglang_comparison.md)**
- **[Small-Batch Weight Compression Exploration on NVIDIA GB10](docs/explore/weight_compression.md)**

### Small-Batch Weight Compression (`hybrid_pareto`, Default)

Building on the SOL-converged FP8 baseline, startup `hybrid_pareto` derivation compresses `75.1%` of main-layer FP8 linear weights to `INT4_MSE_ASYM_G64`, protects the `24.9%` residual-stream writers in `FP6_E2M3_G128` for small-batch `M <= 32`, compresses Target `lm_head` to Group-128 `INT6`, and leaves all `M >= 33` prefill weights on original FP8 Tensor Cores (`+1.45 GiB` net steady-state VRAM):

| Workload / Metric (NVIDIA GB10, `sm_121a`) | FP8 Baseline (`--compression-recipe none`) | **`hybrid_pareto` (Default, `M <= 32`)** | Delta |
|---|---:|---:|---:|
| **`workloads/serve.toml`** (24 pts, 3-pair ABBA) | `11,297.2 ms` | **`10,223.6 ms`** | **`-9.50%`** *(24/24 improved)* |
| **`decode-g1-r1-kv1024`** (`kern bench` p50) | `19.77 ms` (`50.6 tok/s`) | **`15.68 ms` (`63.8 tok/s`)** | **`-20.7%`** |
| **35K/2K Plain Decode** (`kern-serve --rows 1`, BS=1)* | `49.06 tok/s` | **`61.44 tok/s`** | **`+25.2%`** |
| **35K/2K MTP-3 Decode** (`kern-serve --rows 4`, BS=1)* | `76.40` med / `81.38` mean (`accept_len=2.62`) | **`101.26` med / `94.33` mean** (peak `106.4`, `accept_len=2.66`) | **`+32.5%` med / `+15.9%` mean** |
| **5-Shot GSM8K CoT** (BS=1, `Q0–Q49`) | `82.31 tok/s` (`32.97 ms/round`, `98.0%`) | **`93.0 tok/s` decode** (`29.06 ms/round`, **`100.0%`**) | **`+13.0%`** (`-3.91 ms/round`) |
| **Large-Batch Prefill (`c4096-kv0` / 35K TTFT)** | `593.7 ms` / `5,298.7 ms` | **`592.7 ms` / `5,300.9 ms`** | **`-0.18%` / `+0.04%`** *(zero regression)* |

*\*Matched 35,302-token input / 2,048-token output (`ignore_eos=True`, 3 runs) evaluated identically on both configs; 5-shot GSM8K effective decode rate matches `accept_len / step_ms` (`2.701 / 29.06 ms = 93.0 tok/s`, `89.2 tok/s` incl. prefill). The SGLang table below reproduces the 32,768-token protocol from `docs/sglang_comparison.md`.*

### FP8 Baseline vs. SGLang (Head-to-Head, `docs/sglang_comparison.md`)

| Workload / Metric (BS=1) | `kern-ling3-flash` *(FP8 Baseline)* | Full SGLang *(Humming + FP8 LM Head + MTP-3)* | Margin |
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
  - **Weights**: Disk checkpoint precision is preserved untouched (FP8 E4M3 `128×128` blockwise with `F8_E8M0` scales; MXFP4 E2M1 group-32 routed experts; BF16 embeddings/norms/gates). At startup, a one-shot `derive` program: (1) repacks MXFP4 expert slabs in-place (`+0%` steady VRAM); (2) derives small-batch (`M <= 32`) `INT4_MSE_ASYM_G64` (`kda.qkvfg`, `mla.q`, `dense_mlp`) and `FP6_E2M3_G128` (`kda.o`, `shared_experts`, `mla.dense`) copies while keeping `mtp.eh_proj` and all `M >= 33` prefill weights in original FP8; and (3) derives Target Group-128 `INT6` (`293.8 MiB`) + Draft Group-128 `INT4` (`197.9 MiB`, fused greedy `argmax`) `lm_head` before freeing raw BF16 `lm_head` (`767.5 MiB`) and unused MTP `l42` FP8 sources (`30.6 MiB`). Total retained weights are **`66.80 GiB`** (**`+1.45 GiB`** net vs. the `65.34 GiB` pure-FP8 baseline, selectable via `--compression-recipe none`).
  - **MLA KV Cache**: FP8 E4M3 paged cache (`672 B/tok/layer`, `5,376 B/tok` across 8 MLA layers including MTP).
  - **KDA Recurrent State**: FP32 (`72.46 MiB/slot` across 35 KDA layers) with safe diagonal gate (`-5.0 * sigmoid(exp(A_log) * (f + dt_bias))`) and `W=4` SiLU depthwise conv1d.
- **Serving Profile (`model.toml` `[profiles.serve]`)**: `max_seqs=8`, `max_chunk=4096` (within GB10's 24 MiB L2 cache sweet spot), `max_context=131072`, with `derive`, `prefill`, `decode` (`rows=1`, CUDA Graph), `round` (`k=1` MTP, `rows=2`, CUDA Graph), and `round_k3` (`k=3` MTP, `rows=4`, single unified CUDA Graph).

## Quickstart: Build, Generate & Serve

```bash
# 0. Initialize submodules and Python environment
git submodule update --init --recursive
uv sync --all-extras
source .venv/bin/activate

# 1. Build and verify pinned sm_121a cubins (12 CUDA + 5 Triton AOT modules)
python scripts/build.py --arch sm_121a --verify-sha

# 2. Emit & statically verify schema v7 manifest (default: hybrid_pareto, --lowbit-max-m 32)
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
| **Static check & SHA pin** | `python scripts/build.py --arch sm_121a --verify-sha` + `python scripts/check.py` | **PASS** (17 pinned cubin modules, schema v7 manifest verified, net VRAM `+1.45 GiB`) |
| **Level 0 (Operator)** | `pytest -v tests/unit/test_ops.py` & `compute-sanitizer --tool memcheck` | **122/122 passed** (covering all 187 low-bit entries), **0 sanitizer errors** |
| **Level 1 (Invariants)** | `pytest -v tests/invariants/test_invariants.py` | **5/5 passed** (greedy coherence, chunk-size invariance, prefill-vs-decode KV, eager-vs-graph `rows=1/2/4`, multi-sequence batching) |
| **Anti-drift (`e2e-logits`)** | `kern test e2e-logits` (17 prompts / 46,449 positions vs. BF16-`lm_head` reference) | **`mean KL = 6.92e-3`** (`median KL = 4.18e-5`, `regret >= 2.0 = 2`, `maxR = 2.463`; `--compression-recipe none`: `1.97e-3`) |
| **Level 2 (GSM8K)** | `tests/e2e/run_eval.py --limit 200` (0-shot thinking, `max_gen_toks=8192`) & 5-shot CoT (`Q0–Q49`) | **93.5% ± 1.75%** (0-shot, 200 q, within `0.4σ` of baseline, `-18.3%` wall time) / **100.0%** (`50/50`, 5-shot, BS=1 `93.0 tok/s` decode) |
| **Workstation `kern bench`** | `workloads/serve.toml` (24 pts, 3-pair ABBA) & `workloads/guard.toml` (8 pts, 2-pair ABBA) | `serve`: **`10,223.6 ms`** (`-9.50%`; `decode-g1-r1-kv1024`: **`15.68 ms`**, `round_k3-g1-r4-kv1024`: **`29.35 ms`**, `prefill-g1-c4096-kv0`: **`592.7 ms`**); `guard`: **`1,729.3 ms`** (`-0.87%`) |

## Repository Layout

- `model.toml`, `precision.toml`, `kernels.toml` — declarative model profile, precision policy, and pinned AOT kernel build specs.
- `source/` — 12 CUDA kernel modules (`ops_basic.cu`, `bf16_gemm.cu`, `fp8_gemv.cu`, `lowbit_gemv.cu`, `fp8_gemm_sm120.cu`, `lm_head_int8.cu`, `kda_ops.cu`, `mla_ops.cu`, `moe_mxfp4.cu`, `moe_mxfp4_tc.cu`, `sampling.cu`, `spec_mtp.cu`) and 1 Triton AOT module (`fp8_gemm.py`).
- `scripts/build.py`, `scripts/gen.py`, `scripts/check.py`, `scripts/emit_op_specs.py` — reproducible cubin builder, self-contained schema v7 manifest generator, static verifier, and `gpu-roofline` analytical op-specs emitter.
- `docs/` — GB10 roofline & SOL analysis ([gb10_roofline.md](docs/gb10_roofline.md)), SGLang comparison ([sglang_comparison.md](docs/sglang_comparison.md)), and small-batch weight compression exploration ([explore/weight_compression.md](docs/explore/weight_compression.md)).
- `third_party/cutlass`, `third_party/humming` — pinned upstream CUDA kernel submodules.
- `tests/unit/test_ops.py`, `tests/invariants/test_invariants.py`, `tests/e2e/run_eval.py` — Level 0, Level 1, and Level 2 verification suites.
- `workloads/serve.toml`, `workloads/guard.toml`, `results/` — benchmark workloads and bringup verification summaries.
