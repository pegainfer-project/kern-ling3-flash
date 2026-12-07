# kern-ling3-flash

[`kern`](https://github.com/pegainfer-project/kern) zero-JIT schema v7 model package for **Ling-3.0-flash-fp4** ([`inclusionAI/Ling-3.0-flash-fp4`](https://huggingface.co/inclusionAI/Ling-3.0-flash-fp4), `BailingMoeV3ForCausalLM`, `model_type = "bailing_hybrid"`), tuned for single-GPU **NVIDIA DGX Spark (GB10, `sm_121a`)**.

## Performance Highlights (NVIDIA GB10, `sm_121a`)

Detailed roofline calibration, workload sizing, CUPTI/`nsys` kernel breakdowns, system comparisons, and advanced speculative decoding results are documented in:
- **[GB10 Hardware Roofline, Workstation Workload Design & Operator SOL Analysis](docs/gb10_roofline.md)**
- **[Performance Comparison: `kern-ling3-flash` vs. SGLang on NVIDIA GB10](docs/sglang_comparison.md)**
- **[Advanced Speculative Decoding Exploration on NVIDIA GB10](docs/explore/speculative_decoding.md)**

### `M = 4` Dynamic Speculative Tree + Multi-Stream Overlap (`round_k3`, Zero Weight Loss)

`round_k3` upgrades linear MTP-3 to a 3-stage same-budget `M = 4` dynamic speculative tree (fused Top-4 + online safe-softmax INT4 draft `lm_head`, Exact-Match tree verification, decoupled MLA RoPE/KV compaction, register-resident KDA recurrence) paired with native `kern 0.5.0` schema v7 2-lane CUDA Graph overlap. It preserves zero weight-precision loss (`0.000000` KL delta across 46,449 positions) and 100% transparent `round_k3` (`rows = 4`) ABI compatibility:

| Workload / Temperature Regime (BS=1, GB10 `sm_121a`) | Linear MTP-3 Baseline (`master`) | **Dynamic Tree + Multi-Stream (`round_k3`)** | Delta |
|---|---:|---:|---:|
| **32K/2K Long-Context Greedy** (`T = 0.0`, 3 runs) | `86.11 tok/s` (`AL=2.966`, `34.44 ms/round`) | **`91.71 tok/s`** (`AL=3.140`, `34.24 ms/round`) | **`+6.50%`** |
| **5-Shot GSM8K CoT `Q0–Q49`** (`T = 0.6`, `top_p=0.95`, `top_k=29`) | `82.35 tok/s` (`AL=2.723`, `33.06 ms/round`) | **`84.77 tok/s`** (`AL=2.758`, `32.54 ms/round`, P50 lat `-4.6%`) | **`+2.94%`** *(`+3.73%` on `<1.5K`-tok CoT)* |
| **Open Generation** (`T = 0.8`, `top_p=0.95`, `top_k=50`, 10 prompts) | `72.27 tok/s` (`67.04` prose, `AL=2.296`) | **`76.91 tok/s`** (**`73.61` prose**, `AL=2.392`) | **`+6.42%`** *(**`+9.80%`** open prose)* |
| **High-Entropy Full-Vocab Open** (`T = 1.0`, `top_p=0.95`, full vocab, 10 prompts) | `65.20 tok/s` (`AL=2.215`) | **`69.24 tok/s`** (`AL=2.347`, `10/10` faster) | **`+6.20%`** |
| **Workstation ABBA (`serve.toml` / `guard.toml`)** | `11,299.7 ms` / `1,742.5 ms` | **`11,249.5 ms`** / **`1,738.5 ms`** | **`-0.44%` p50 (`-0.61%` p10)** / **`-0.23%`** |

*Same-session head-to-head comparison (`master@7ec781b` vs. `round_k3` dynamic tree + 2-lane overlap) on an idle GB10 node; the table below reproduces the prior linear baseline vs. SGLang from `docs/sglang_comparison.md`.*

### Linear Baseline vs. SGLang (Head-to-Head, `docs/sglang_comparison.md`)

| Workload / Metric (BS=1) | `kern-ling3-flash` *(linear baseline)* | Full SGLang *(Humming + FP8 LM Head + MTP-3)* | Margin |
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
  - **Weights**: Checkpoint precision is preserved (FP8 E4M3 `128×128` blockwise with `F8_E8M0` scales for linear layers; MXFP4 E2M1 group-32 with `F8_E8M0` scales for routed experts; BF16 embeddings/norms/gates). A one-shot startup `derive` program repacks MXFP4 expert slabs in-place (`+0%` steady VRAM) and derives Target per-row INT8 (`384.4 MiB`) + Draft group-128 INT4 (`197.9 MiB`, fused greedy `argmax` for `round` and fused Top-4 + online safe-softmax for `round_k3`) `lm_head` before freeing raw BF16 `lm_head` (`767.5 MiB`), retaining **`65.34 GiB`** total weights (**`-185.3 MiB`** net vs. disk).
  - **MLA KV Cache**: FP8 E4M3 paged cache (`672 B/tok/layer`, `5,376 B/tok` across 8 MLA layers including MTP).
  - **KDA Recurrent State**: FP32 (`72.46 MiB/slot` across 35 KDA layers) with safe diagonal gate (`-5.0 * sigmoid(exp(A_log) * (f + dt_bias))`) and `W=4` SiLU depthwise conv1d.
- **Serving Profile (`model.toml` `[profiles.serve]`)**: `max_seqs=8`, `max_chunk=4096` (within GB10's 24 MiB L2 cache sweet spot), `max_context=131072`, with `derive`, `prefill`, `decode` (`rows=1`, CUDA Graph), `round` (`k=1` MTP, `rows=2`, CUDA Graph), and `round_k3` (`M=4` dynamic speculative tree with Exact-Match verification & schema v7 2-lane overlap, `rows=4`, single unified CUDA Graph).

## Quickstart: Build, Generate & Serve

```bash
# 0. Initialize submodules and Python environment
git submodule update --init --recursive
uv sync --all-extras
source .venv/bin/activate

# 1. Build and verify pinned sm_121a cubins (11 CUDA + 5 Triton AOT modules)
python scripts/build.py --arch sm_121a --verify-sha

# 2. Emit & statically verify schema v7 manifest (and write local gitignored kern.toml)
python scripts/gen.py \
  --arch sm_121a \
  --profile serve \
  --checkpoint /path/to/Ling-3.0-flash-fp4 \
  --write-kern-toml

# 3. Run repository integrity and `kern verify` checks
python scripts/check.py

# 4. Serve OpenAI-compatible HTTP endpoint (recommended GB10 workstation flags; ~72.6 GiB resident)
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
| **Static check & SHA pin** | `python scripts/build.py --arch sm_121a --verify-sha` + `python scripts/check.py` | **PASS** (16 pinned cubin modules, schema v7 manifest & 2-lane schedules verified) |
| **Level 0 (Operator)** | `pytest -v tests/unit/test_ops.py` & `compute-sanitizer --tool memcheck/synccheck` | **66/66 passed** (incl. all 6 `M=4` tree topologies & page-crossing KV compaction, 0 bit diffs), **0 sanitizer errors** |
| **Level 1 (Invariants)** | `pytest -v tests/invariants/test_invariants.py` | **5/5 passed** (greedy coherence, chunk-size invariance, prefill-vs-decode KV, eager-vs-graph `rows=1/2/4`, multi-sequence batching) |
| **Anti-drift (`e2e-logits`)** | `kern test e2e-logits --kl 2e-3` (17 prompts / 46,449 positions) | **PASS** (`mean KL = 1.97e-3`, `median KL = 1.08e-5`, `regret >= 2.0 = 0`, `0.000000` delta vs. `master`) |
| **Level 2 (Multi-Temp E2E)** | 32K/2K Greedy (`T=0.0`), 5-shot GSM8K (`T=0.6`, `Q0–Q49`), Open (`T=0.8 / 1.0`) | **`91.71 tok/s`** (`+6.50%` 32K) / **`84.77 tok/s`** (`+2.94%` GSM8K) / **`76.91 tok/s`** (`+6.42%` `T=0.8`, `+9.80%` prose) / **`69.24 tok/s`** (`+6.20%` `T=1.0`) |
| **Workstation `kern bench`** | `workloads/serve.toml` (24 pts) & `workloads/guard.toml` (8 pts), ABBA | `serve`: **`11,249.5 ms`** (`-0.44%` p50 / `-0.61%` p10; `decode-g1-r1-kv1024`: **`19.29 ms` p50**, `round_k3-g1-r4-kv1024`: **`32.03 ms` p10**); `guard`: **`1,738.5 ms`** (`-0.23%`, `8/8` faster) |

## Repository Layout

- `model.toml`, `precision.toml`, `kernels.toml` — declarative model profile, precision policy, and pinned AOT kernel build specs.
- `source/` — 11 CUDA kernel modules (`ops_basic.cu`, `bf16_gemm.cu`, `fp8_gemv.cu`, `fp8_gemm_sm120.cu`, `lm_head_int8.cu`, `kda_ops.cu`, `mla_ops.cu`, `moe_mxfp4.cu`, `moe_mxfp4_tc.cu`, `sampling.cu`, `spec_mtp.cu`) and 1 Triton AOT module (`fp8_gemm.py`).
- `scripts/build.py`, `scripts/gen.py`, `scripts/check.py`, `scripts/emit_op_specs.py` — reproducible cubin builder, self-contained schema v7 manifest generator, static verifier, and `gpu-roofline` analytical op-specs emitter.
- `docs/` — GB10 roofline & SOL analysis ([gb10_roofline.md](docs/gb10_roofline.md)), SGLang comparison ([sglang_comparison.md](docs/sglang_comparison.md)), and advanced speculative decoding exploration ([explore/speculative_decoding.md](docs/explore/speculative_decoding.md)).
- `third_party/cutlass`, `third_party/humming` — pinned upstream CUDA kernel submodules.
- `tests/unit/test_ops.py`, `tests/invariants/test_invariants.py`, `tests/e2e/run_eval.py` — Level 0, Level 1, and Level 2 verification suites.
- `workloads/serve.toml`, `workloads/guard.toml`, `results/` — benchmark workloads and bringup verification summaries.
