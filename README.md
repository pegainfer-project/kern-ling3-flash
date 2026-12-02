# kern-ling3-flash

[`kern`](https://github.com/pegainfer-project/kern) schema v7 model package for **Ling-3.0-flash-fp4** (`inclusionAI/Ling-3.0-flash-fp4`, `BailingMoeV3ForCausalLM`, `model_type = "bailing_hybrid"`) targeting single-GPU **NVIDIA GB10 (`sm_121a`, `tp=1, ep=1`)**.

## Model & Precision Summary

- **Architecture**: 124B total / 5.1B active parameters, 42 main layers (`35` KDA linear-attention + `7` Gated MLA layers at indices `5, 11, 17, 23, 29, 35, 41`) + `1` MTP next-token prediction layer (layer `42`, Gated MLA + MoE).
- **MLP / MoE**: Layers `0–1` dense SwiGLU (`I=6144`); layers `2–42` MoE with `512` MXFP4 routed experts (`I=768`, top-8 `noaux_tc` routing with `n_group=8, topk_group=4`, sigmoid + FP32 `expert_bias`, `routed_scaling_factor=2.5`) + `1` FP8 shared expert (`I=768`), including Bailing V3 clamped SwiGLU limits (`4.0` routed layers `35–41`; `5.0` shared layers `34–39`; `7.0` shared layers `40–41`).
- **Precision Policy** ([precision.toml](precision.toml)):
  - **Weights**: Preserved directly from checkpoint with zero runtime derivation (`65.5 GiB` across `891` bound buffers): BF16 embeddings/norms/gates/MLA-absorb/head, FP8 E4M3 `128×128` blockwise (`F8_E8M0` scales) linear projections, MXFP4 E2M1 group-32 (`F8_E8M0` scales) routed experts.
  - **MLA KV Cache**: FP8 E4M3 paged cache (`672 B/tok/layer` across 8 MLA layers including MTP).
  - **KDA Recurrent State**: FP32 (`72.5 MiB/seq` across 35 KDA layers) with safe diagonal gate (`-5.0 * sigmoid(exp(A_log) * (f + dt_bias))`) and `W=4` SiLU depthwise conv1d.
- **Serving Profile (`serve`)**: `max_seqs=16`, `max_chunk=2048`, `max_context=32768`, with `prefill`, `decode` (`rows=1`, CUDA Graph), `round` (`k=1` MTP, `rows=2`, CUDA Graph), and `round_k3` (`k=3` MTP, `rows=4`, CUDA Graph).

## Build, Generate & Serve

```bash
# 1. Build and verify pinned sm_121a cubins (7 NVCC + 2 Triton AOT modules)
.venv/bin/python scripts/build.py --arch sm_121a --verify-sha

# 2. Emit & statically verify schema v7 manifest (+ local kern.toml)
.venv/bin/python scripts/gen.py \
  --arch sm_121a \
  --profile serve \
  --checkpoint /home/lucas/data/models/Ling-3.0-flash-fp4 \
  --write-kern-toml

# 3. Run repository integrity, provenance, and `kern verify` checks
.venv/bin/python scripts/check.py

# 4. Serve OpenAI-compatible HTTP endpoint (defaults to MTP rows=4; pass --rows 2 for k=1)
kern-serve \
  --manifest artifacts/manifests/sm_121a/serve.json \
  --kernels artifacts/kernels/sm_121a \
  --weights /home/lucas/data/models/Ling-3.0-flash-fp4 \
  --max-seqs 16 \
  --port 8000
```

## Verification Results (`sm_121a`, NVIDIA GB10)

| Gate | Command / Suite | Result |
| --- | --- | --- |
| **Static check** | `.venv/bin/python scripts/check.py` + `scripts/build.py --arch sm_121a --verify-sha` | `check.py: OK` (9 pinned modules, schema v7 verified) |
| **Level 0 (Operator)** | `.venv/bin/pytest -v tests/unit/test_ops.py` & `compute-sanitizer --tool memcheck` | **13/13 passed**, **0 memcheck errors** |
| **Level 1 (Invariants)** | `.venv/bin/pytest -v tests/invariants/test_invariants.py` | **5/5 passed** (greedy + MTP rows=1/2 match, chunk 16/64/512 `KL=3.84e-3`, prefill-vs-decode `KL=4.87e-5` W8A16, eager-vs-graph exact, `bs=1` vs `bs=8` exact) |
| **Level 2 (GSM8K, `--limit 200`)** | `tests/e2e/run_eval.py` (offline local parquet, `enable_thinking=True`, `max_gen_toks=8192`, `T=0.6, top_p=0.95, top_k=20`, strip `</think>`) | **94.00%** `strict-match` / **94.00%** `flexible-extract` (`±1.68%`, [results/gsm8k-limit200-sm121a.json](results/gsm8k-limit200-sm121a.json)) |
| **Level 2 (GSM8K, full 1319)** | `tests/e2e/run_eval.py --limit 0` (same settings, 65m34s, `concurrent=16`) | **94.31%** `strict-match` (1244/1319 `±0.64%`, **96.74%** numeric equiv) / **94.24%** `flexible-extract` ([results/gsm8k-full-sm121a.json](results/gsm8k-full-sm121a.json)) |
| **`e2e-logits` Baseline** | `kern test e2e-logits record` on `smoke.parquet` (`max_new=8192, T=0.6, top_k=20, top_p=0.95, seed=42`) | **17 rows / 46,449 scored positions**, batching noise floor **`mean KL = 5.03e-12`** (`.kern/bringup/smoke_reference.parquet`) |
| **Baseline `kern bench`** | `kern bench serve --workload workloads/serve.toml --out results/bench-serve-sm121a.json` | 30/30 scenarios (`decode-g1-r1-kv1024`: **27.71 ms**, `round-g1-r2-kv1024`: **38.62 ms**, `round_k3-g1-r4-kv1024`: **57.67 ms**, `decode-g16-r1-kv1024`: **108.66 ms**, `round-g16-r2-kv1024`: **180.90 ms**, `prefill-g1-c2048-kv0`: **4595.5 ms**) |

## Repository Layout

- `model.toml`, `precision.toml`, `kernels.toml`, `upstreams.json` — model, precision, pinned AOT build specs, and provenance.
- `source/` — 7 CUDA kernel modules (`ops_basic.cu`, `fp8_gemv.cu`, `kda_ops.cu`, `mla_ops.cu`, `moe_mxfp4.cu`, `sampling.cu`, `spec_mtp.cu`) + 1 Triton AOT module (`fp8_gemm.py`).
- `scripts/build.py`, `scripts/gen.py`, `scripts/check.py`, `scripts/emit_op_specs.py` — reproducible cubin builder, self-contained schema v7 manifest generator, static integrity verifier, and `gpu-roofline` analytical op-specs emitter.
- `third_party/cutlass`, `third_party/humming` — pinned upstream CUDA kernel submodules for `sm_121a` optimization.
- `tests/unit/test_ops.py`, `tests/invariants/test_invariants.py`, `tests/e2e/run_eval.py` — Level 0, Level 1, and Level 2 verification suites.
- `workloads/serve.toml`, `workloads/guard.toml`, `results/` — benchmark workloads and committed bringup verification summaries.
