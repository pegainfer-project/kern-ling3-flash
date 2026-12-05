# Performance Comparison: `kern-ling3-flash` vs. SGLang on NVIDIA GB10

This document benchmarks **`kern-ling3-flash`** (`master@026d0d1`, `kern 0.5.0`) against full-strength **SGLang** (`inclusionAI/sglang@079d404` with Humming MXFP4 MoE, Online FP8 LM Head, FlashInfer MLA, and MTP-3 NEXTN) on the exact same **NVIDIA DGX Spark (GB10, `sm_121a`)** machine and `Ling-3.0-flash-fp4` checkpoint, covering end-to-end workloads, node-level CUPTI/`nsys` per-operator breakdowns, and system-level architectural trade-offs. For GB10 hardware roofline calibration and per-operator Speed-of-Light (SOL) analysis, see [gb10_roofline.md](gb10_roofline.md).

**At a Glance**
- **32K/2K Long-Context**: `kern-ling3-flash` is **`1.68×` faster on 32K fresh prefill TTFT** (`4.99–5.01 s` vs. `8.44 s`), **`+11.2%` faster on plain decode** (`49.20` vs. `44.24 tok/s`), and **`+31.1%` faster on MTP-3 decode** (`86.04` vs. `65.65 tok/s`; `34.5` vs. `43.9 ms/round`).
- **5-Shot GSM8K (BS=1)**: `kern-ling3-flash` sustains **`+23.2%` higher decode throughput** (`82.31` vs. `66.81 tok/s` on matched `Q0–Q49`; `32.97` vs. `40.56 ms/round` in `nsys`) with parity accuracy (`98.0%`), while SGLang leads shared-prefix 5-shot TTFT (`211–229 ms` vs. `357 ms`) via its 256-token Mamba Radix Cache (uncached SGLang is `372 ms`).
- **System Footprint**: `kern-ling3-flash` executes an entire MTP-3 round in **1 unified CUDA Graph** (`635` kernels, `0` eager, `0.56%` GPU idle), starts **`12.6–13.7×` faster** (`16.3–16.7 s` vs. `206–228 s`), and uses **`9.0 GiB` less resident GPU memory** (`68.15` vs. `77.1 GiB`).

---

## 1. Upstream SGLang References & Aligned Test Protocol

### 1.1 Upstream SGLang Traceability
All SGLang configurations and evaluation protocols reproduce the official DGX Spark references:
- **NVIDIA Developer Blog**: [*3 Ways to Boost MoE Inference on NVIDIA DGX Spark*](https://developer.nvidia.com/blog/3-ways-to-boost-moe-inference-on-nvidia-dgx-spark/) (Tables 1–4: Humming MXFP4 MoE, Online FP8 LM Head, and MTP-3 NEXTN on `Ling-3.0-flash-fp4`).
- **inclusionAI `ling-cookbook`**: [`dgx-spark-sglang-ling-3-flash-mxfp4-humming.ipynb`](https://github.com/inclusionAI/ling-cookbook/blob/main/guide/local-deploy/ling-3.0-flash/dgx-spark-sglang-ling-3-flash-mxfp4-humming.ipynb) (exact SGLang server flags, YaRN 256K override, Humming/FlashInfer backend settings).

### 1.2 Environment & Local Fair-Baseline Fixes for SGLang
- **Hardware & System**: Single NVIDIA GB10 (`sm_121a`, 48 SMs, 24 MiB L2, `128 GiB` installed / `121.7 GiB` usable unified LPDDR5X, 20-core Grace ARM), Driver `620.70.06`, CUDA `13.5`. All timed runs executed exclusively on an idle GPU after warmup.
- **Model Weights**: Identical `Ling-3.0-flash-fp4` checkpoint (124B total / 5.1B active, 35 KDA + 7 MLA layers, 512 MXFP4 routed experts + 1 FP8 shared expert, BF16 LM Head, 1 NEXTN MTP layer).
- **SGLang Environment**: `inclusionAI/sglang` (`ling_v3_support_mxfp4_humming` @ `079d404`), PyTorch `2.13.0+cu130`, `humming-kernels 0.1.12`, `flashinfer-python 0.6.17`, using the cookbook flags (`--mem-fraction-static 0.68 --chunked-prefill-size 8192 --max-prefill-tokens 16384 --page-size 64 --cuda-graph-backend-decode full --cuda-graph-bs-decode 1 --attention-backend flashinfer --fp8-gemm-backend cutlass --disable-shared-experts-fusion`).
  - *Two fixes applied to SGLang `079d404` ([inclusionAI/sglang#4](https://github.com/inclusionAI/sglang/pull/4)) to ensure a full-strength baseline*: (1) detaching `mmap`-backed safetensors slices on `sm_121` into anonymous CPU RAM before H2D copy (`weight_utils.py` + `--weight-loader-drop-cache-after-load`), resolving a CUDA 13.5/GB10 unpaged-`mmap` stall (`600 s/shard -> 70 s` total); and (2) adding `lm_head_quantized` `ParallelLMHead` support to `Fp8Config` (`fp8.py` + `bailing_moe_v3.py`), fixing a silent fallback to BF16 when `SGLANG_ENABLE_FP8_LM_HEAD=1` was set. With these fixes, local SGLang reproduces NVIDIA Blog Tables 1–2 within `0.6–1.6%` and exceeds the blog's published GSM8K decode throughput by **`+25.3%`** (`67.50` vs. `53.89 tok/s`).
- **`kern-ling3-flash` Environment**: `kern 0.5.0`, zero-JIT schema v7 manifest `artifacts/manifests/sm_121a/serve.json` (`max_chunk=4096`, `max_context=131072`, 16 SHA-256-pinned `.cubin` modules), launched with `kern-serve --max-seqs 1 --capacity 49152 --rows {1,4}` to match SGLang's BS=1 setup.
- **Measurement Definitions**: Streaming OpenAI SSE harness (`bench_harness.py`). `TTFT = t_first_nonempty_token - t_request`; `TPOT = sum(t_end - t_first) / sum(output_tokens - 1)`; `Decode TPS = 1000 / TPOT`.

---

## 2. End-to-End Benchmark Results

### 2.1 Synthetic Long-Context Workload (32,768 Input / 2,048 Output, BS=1, Greedy)

Each of the 3 runs injects a unique header salt so prefix/radix caches cannot bypass fresh 32K prefill (`temperature=0.0`, `ignore_eos=True`).

| Configuration | Source | Cold Start | 32K TTFT (med) | TPOT | Decode TPS | Accept Len | Eff. Round Time |
|---|---|---:|---:|---:|---:|---:|---:|
| SGLang Baseline (`flashinfer_mxfp4` + FP32 LM Head) | Local repro *(Blog: `27.71 ms`)* | `186.0 s` | `8.16 s` | `27.26 ms` | `36.69 tok/s` | — | — |
| SGLang + Humming MoE | Local repro *(Blog: `25.35 ms`)* | `154.0 s` | `8.15 s` | `25.19 ms` | `39.70 tok/s` | — | — |
| SGLang + Humming + Online FP8 LM Head *(fixed)* | Local repro *(Blog: `22.76 ms`)* | `154.0 s` | `8.26 s` | `22.61 ms` | `44.24 tok/s` | — | — |
| **`kern-ling3-flash` Plain (`--rows 1`)** | **Local measured** | **`16.7 s`** | **`4.99 s`** | **`20.33 ms`** | **`49.20 tok/s`** | — | — |
| SGLang Full (Humming + FP8 LM Head + MTP-3) | Local repro *(fixed `079d404`)* | `228.1 s` | `8.44 s` | `15.23 ms` | `65.65 tok/s` | `2.88` | `43.9 ms` (`1.94×`) |
| **`kern-ling3-flash` MTP-3 (`--rows 4`)** | **Local measured** | **`16.6 s`** | **`5.01 s`** | **`11.62 ms`** | **`86.04 tok/s`** | **`2.97`** | **`34.5 ms` (`1.70×`)** |

*Key observations on 32K/2K*:
- **Fresh 32K Prefill TTFT**: `kern-ling3-flash` achieves **`4.99–5.01 s` (`6,540–6,562 tok/s`)** — **`1.68×` faster (`-3.43 s`)** than SGLang Full (`8.44 s`).
- **Plain Decode (`--rows 1`)**: **`49.20 tok/s`** (`20.33 ms`), **`+11.2%`** ahead of SGLang + Humming + FP8 (`44.24 tok/s`).
- **MTP-3 Decode (`--rows 4`)**: **`86.04 tok/s`** (`11.62 ms` TPOT, **`+31.1%`** over SGLang's `65.65 tok/s`), with an effective per-round cost of **`34.5 ms`** (`1.70×` plain decode) vs. SGLang's **`43.9 ms`** (`1.94×`) — **`21.4%` lower round latency** independent of acceptance-length variance. *(Note: NVIDIA Blog Table 3 reported `9.72 ms / 102.88 tok/s` on a highly repetitive prompt with `accept_len = 3.90` and `37.9 ms/round`; both engines here run the exact same non-degenerate 32K prompt where `accept_len ≈ 2.88–2.97`.)*

### 2.2 End-to-End 5-Shot GSM8K CoT (BS=1, `T=0.6`, `top_p=0.95`, `top_k=29`, `max_tokens=32768`)

Both engines receive byte-identical 5-shot chat prompts (`input_tokens` mean `774.7`, zero mismatch). Local SGLang was evaluated across the full 1,319-question test split (`276.3 min`), and `kern-ling3-flash` was evaluated on the matched first 50 questions (`Q0–Q49`, `36,145` generated tokens, `7.6 min`) alongside SGLang's exact same `Q0–Q49` slice.

| Metric | NVIDIA Blog SGLang Opt *(1,319 q)* | Local Full SGLang *(1,319 q)* | Local Full SGLang *(Q0–Q49)* | **`kern-ling3-flash` *(Q0–Q49)*** | `kern` vs. Local SGLang *(Q0–Q49)* |
|---|---:|---:|---:|---:|---:|
| **Decode TPS** | `53.89 tok/s` | `67.50 tok/s` | `66.81 tok/s` | **`82.31 tok/s`** | **`+23.2%`** *(vs. Blog Opt `+52.7%`)* |
| **TPOT** | `18.56 ms` | `14.81 ms` | `14.97 ms` | **`12.15 ms`** | **`-18.8%`** |
| **Accept Length / Eff. Round** | `2.68` / `49.7 ms` | `2.784` / `41.2 ms` | — *(nsys: `40.56 ms`)* | **`2.723` / `33.1 ms`** *(nsys: `32.97 ms`)* | **`-18.7%`** round time (`nsys`) |
| **Accuracy (Flex / Strict)** | `96.82%` / — | `96.74%` / `96.29%` | `98.0%` / `98.0%` | **`98.0%` / `98.0%`** (`49/50`) | Parity (`0` errors, `0` truncations) |
| **P50 / Mean Latency** | `6.11 / 11.49 s` | `6.26 / 12.57 s` | `6.59 / 8.49 s` | **`5.03`** / `9.13 s`\* | **`-23.7%` P50** |
| **Mean TTFT** | `0.214 s` | **`0.211 s`** | **`0.229 s`** | `0.357 s` | `+0.128 s` *(uncached SGLang: `0.372 s`)* |
| **Cold Start / Resident VRAM** | `~342 s` / — | `206.1 s` / `77.1 GiB` | `206.1 s` / `77.1 GiB` | **`16.3 s`** (`18.0 s` poll) / **`68.15 GiB`** | **`12.6×` faster / `-9.0 GiB`** |

*\*Note on `Q0–Q49` latency & accuracy validation*: Median output length matches closely (`390` vs. `428` tok on SGLang), giving **`-23.7%` P50 latency** (`5.03` vs. `6.59 s`), while stochastic `T=0.6` sampling produced two longer thinking traces that lifted the 50-question mean (`722.9` mean output tokens). Independently, `kern-ling3-flash` passed the Level-2 200-question **0-shot** thinking GSM8K evaluation (`max_tokens=8192`) at **`94.5% ± 1.62%`** and `e2e-logits` anti-drift (`mean KL = 1.97e-3 <= 2.00e-3` across 46,449 positions).

---

## 3. CUPTI / `nsys` Per-Operator Breakdown

All kernel timings below were captured with **NVIDIA `nsys 2026.5.2` (`--trace=cuda,nvtx,osrt --cuda-graph-trace=node`)**, which hooks the **CUPTI Activity API** identically for both engines and expands every CUDA Graph node into individual GPU kernel timestamps, memcpy/memset ops, and idle gaps.

### 3.1 32K Fresh Prefill Breakdown (`32,768` Tokens, Zero Prefix Cache)

| Operator Category | SGLang Full (`chunk=8192`) | **`kern-ling3-flash` (`chunk=4096`)** | **`kern` vs. SGLang** |
|---|---:|---:|---:|
| **1. MLA Attention Core** | `1,215.5 ms` (`14.7%`) | **`728.8 ms` (`14.8%`)** | **`-486.7 ms` (`1.67×` faster than FlashInfer)** |
| **2. MoE Routed (MXFP4) + SwiGLU + Combine** | `2,440.7 ms` (`29.4%`)\* | **`2,447.3 ms` (`49.7%`)\*** | **`+6.6 ms` gross (`-90 ms` GEMM+SwiGLU; Combine fuses Norm+FP8)**\* |
| **3. KDA Linear Attn Core + Conv1d** | `1,689.2 ms` (`20.4%`) | **`334.8 ms` (`6.8%`)** | **`-1,354.4 ms` (`5.05×` faster than FLA)** |
| **4. FP8 / BF16 Linear GEMM + Act Quant** | `2,225.1 ms` (`26.8%`) | **`1,237.6 ms` (`25.1%`)** | **`-987.5 ms` (`1.80×` faster)** |
| **5. Norm / Shared Act / LM Head / Other** | `719.7 ms` (`8.7%`)\* | **`173.6 ms` (`3.5%`)** | **`-546.1 ms` (`4.15×` faster)** |
| **Total GPU Kernel Sum** | `8,290.2 ms` | **`4,922.0 ms`** | **`-3,368.2 ms` (`1.68×` faster)** |
| **GPU Active Union / Idle Gap** | `8,277 / 12.8 ms` (`0.2%`) | **`4,902.2 / 3.3 ms` (`0.07%`)** | Both near-zero GPU idle |
| **Client Measured 32K TTFT (in trace)** | `8,358.5 ms` | **`4,951.0 ms`** | **`-3,407.5 ms` (`1.69×` faster)** |

*\*Exact kernel-level MoE accounting*: SGLang's Routed MoE row sums `humming` (`1,968.3 ms`), routed-expert `act_and_mul_kernel` (`grid=(65536,1,1)`, `202.3 ms`; the remaining `30.0 ms` of shared/dense `act_and_mul` stays in Row 5), `moe_fused_mul_sum_kernel` (`263.5 ms`), and router/align (`6.6 ms`) = **`2,440.7 ms`** (pure Routed GEMM + SwiGLU = **`2,170.6 ms`**). `kern-ling3-flash`'s Routed MoE row sums `moe_rep_gu_tma_bm32_bn256_s4` (`1,283.0 ms`, register-fused SwiGLU), `moe_rep_dn_tma_bm32_bn256_ev` (`797.9 ms`), router/sort (`28.8 ms`), and `moe_combine_rms_norm_bf16_fp8` (`337.6 ms`) = **`2,447.3 ms`** — where pure Routed GEMM + SwiGLU is **`2,080.8 ms` (`-89.8 ms` faster than Humming + SwiGLU)**, and `moe_combine_rms_norm_bf16_fp8` additionally absorbs the next-layer RMSNorm and FP8 activation quantization (`~150 ms` of separate work in SGLang's Rows 4–5).

**Why `kern-ling3-flash` leads across every major 32K prefill subsystem**:
- **MLA Attention (`728.8` vs. `1,215.5 ms`, `1.67×` faster than FlashInfer)**: Fused BF16 `kv_b` projection with on-the-fly INT8 K/V quantization (`mla_kv_b_quant_int8`, `112.5 ms`) feeds a chunked INT8/BF16 causal FlashAttention kernel (`mla_mha_prefill_int8_chunk`, `597.7 ms`).
- **MXFP4 Routed MoE (pure GEMM+SwiGLU `2,080.8` vs. `2,170.6 ms`)**: Load-time slab-repacked TMA W4A16 kernels with register-fused SwiGLU run at `chunk=4096` inside GB10's 24 MiB L2 cache while fusing post-MoE combine, RMSNorm, and FP8 activation quantization into one memory pass.
- **KDA Linear Attention (`334.8` vs. `1,689.2 ms`, `5.05×` faster than FLA)**: A single double-buffered BF16 Tensor Core chunk-64 WY kernel (`kda_wy_prefill_bf16_tc_fp8`) fuses conv1d, gated RMSNorm, and bit-exact FP8 epilogue quantization, eliminating SGLang's multi-kernel FLA + standalone conv1d pipeline.

### 3.2 MTP-3 Decode `round_k3` Breakdown (1 Full Speculative Round: Target Verify `M=4` + 3× Draft `M=1`)

Averaged over consecutive steady-state rounds (`kern`: `70` GSM8K / `19` 32K rounds; SGLang: `69` GSM8K / `21` 32K rounds).

| Operator Category / Execution Component | **`kern-ling3-flash` (GSM8K / 32K)** | SGLang Full (GSM8K / 32K) | Delta (`kern - SGLang`) | Key Implementation Difference |
|---|---:|---:|---:|---|
| **FP8 / BF16 Linear GEMV** *(excl. LM Head)* | **`12.30 / 12.28 ms`** | `16.45 / 16.60 ms` | **`-4.15 / -4.32 ms`** | `fp8_block128_gemv_m4_bf16` + fused `fp8_sh_gu_swiglu` vs. CUTLASS + 168 quant kernels |
| **MoE Routed (MXFP4) + Router + Combine** | **`14.02 / 14.43 ms`** | `16.70 / 17.94 ms` | **`-2.68 / -3.51 ms`** | Repacked `moe_rep_gu/dn` (fused SwiGLU) vs. Humming + `act_and_mul` + `align` |
| **LM Head** *(Target `M=4` + 3× Draft `M=1`)* | **`4.43 / 4.45 ms`** | `7.06 / 7.09 ms` | **`-2.63 / -2.64 ms`** | Target INT8 (`1.75–1.78 ms`) + 3× Draft INT4+Argmax (`2.67–2.68 ms`) vs. 4× Online FP8 |
| **KDA Linear Attn** *(35× Verify + Commit)* | **`1.30 / 1.33 ms`** | `1.72 / 1.70 ms` | **`-0.42 / -0.37 ms`** | `kda_verify_fused_b` (`0.67 ms`) + `commit_replay` (`0.61 ms`) vs. Triton + eager Mamba scatter |
| **MLA Attention** *(7× Target + 3× Draft)* | **`0.70 / 1.81 ms`** | `~1.65 / ~4.10 ms` | **`-0.95 / -2.29 ms`** | 32K split-KV core **`1.31 ms`** (`0.94 + 0.36`) vs. FlashInfer **`2.89 ms`** (**`2.21×` faster**) |
| **Norm / Sampling / Tree / Other** | **`0.40 / 0.26 ms`** | `1.78 / 1.81 ms` | **`-1.38 / -1.55 ms`** | Fused norms + static manifest vs. Python KV-index / tree-prep small kernels |
| **Total GPU Kernel Sum (Graph + Eager)** | **`33.15 / 34.56 ms`** | `45.36 / 49.24 ms` | **`-12.21 / -14.68 ms`** | **`kern`: `635` graph (`0` eager)**; SGLang: `1,231` graph + `139` eager (`3.68 / 3.90 ms` incl. above) |
| **Concurrent Stream / PDL Overlap** | `-0.36 / -0.36 ms` | **`-5.28 / -5.33 ms`** | `+4.92 / +4.97 ms` | SGLang overlaps Shared + Routed MoE on 3 CUDA streams inside Target Graph |
| **GPU Idle / Host Gap** *(incl. Memcpy)* | **`+0.18 / +0.19 ms`** (`0.56%`) | `+0.48 / +0.25 ms` (`1.2 / 0.6%`) | **`-0.30 / -0.06 ms`** | `kern`: `14` memops (`0.012 ms`); SGLang: `71` memcpys (`0.19 ms`) |
| **Actual Wall Cycle per MTP-3 Round** | **`32.97 / 34.40 ms`** | `40.56 / 44.16 ms` | **`-7.58 / -9.76 ms` (`-18.7% / -22.1%`)** | Net round speedup **`1.23×`** (GSM8K) / **`1.28×`** (32K) |

---

## 4. Architectural & System Advantages Beyond Individual Kernels

### 4.1 `kern` Unified Single CUDA Graph vs. SGLang Multi-Graph + 139 Eager Kernels
- **`kern-ling3-flash` captures an entire MTP-3 speculative round as 1 CUDA Graph**: `scripts/gen.py` statically unrolls the 42-layer target verification, token sampling/acceptance, KDA/MTP state commit, and all 3 autoregressive MTP draft steps into `584` manifest ops (`635` GPU kernels). At runtime, `kern-serve` launches **1 graph per round**, with **`0` out-of-graph eager kernels**, only `14` tiny memops (`0.012 ms`), and **`0.18–0.19 ms` (`0.56%`)** of GPU idle time across a 33–34 ms cycle.
- **SGLang splits each round across Python orchestration and two graphs**: Target Verify runs in Graph 1 (`1,118` kernels, `31.97–35.20 ms`), Draft steps 2–3 run in Graph 2 (`113` kernels, `4.50–4.89 ms`), while Draft step 1, verification/tree indexing, and Mamba state scattering execute as **`126–139` host-submitted eager kernels (`3.68–3.90 ms`)** plus **`71` memcpys (`0.19 ms`)**.
- **Where SGLang's runtime helps**: Inside its Target Verify Graph, SGLang uses **3 parallel CUDA streams** to overlap the FP8 shared expert with MXFP4 routed experts, reclaiming **`5.28 ms/round`** (`37.20 ms` kernel sum compressed to `31.97 ms` wall time). Adding manifest-level multi-stream concurrency to `kern` would further widen `kern`'s single-round decode lead.

### 4.2 Prefix Caching: SGLang Mamba Radix Cache vs. `kern` Hybrid KDA Checkpointing
This is the **sole workload axis where SGLang holds an advantage** (5-shot GSM8K Mean TTFT: **`211–229 ms`** vs. `kern` **`357 ms`**):
- **SGLang Mamba Radix Cache (`mamba_track_interval = 256`)**: Periodically snapshots the 35-layer KDA recurrent states every 256 tokens in a prefix radix tree. On 5-shot GSM8K (~640 shared few-shot tokens + ~135 varying question tokens), SGLang hits ~85% of the prompt and computes only the tail (`156.2 ms` GPU active / `211.1 ms` TTFT). Disabling radix cache (`--disable-radix-cache`) raises SGLang's GSM8K TTFT to **`372.4 ms`** (`334.8 ms` GPU active) — *slower* than `kern-ling3-flash` (`311–319 ms` GPU active / `356.7 ms` TTFT).
- **`kern-serve` Hybrid KDA Checkpointing (`checkpoints="at history end and request end"`)**: To keep recurrent memory bounded (`72.46 MiB/slot`), `kern-serve` takes one page-aligned snapshot at the end of chat history / request rather than every 256 tokens.
  - **Immediate reuse on multi-turn and repeated prompts when `--seq-slots >= 4`**: With `--seq-slots 16`, repeated 777-token chat prompts hit `768` cached tokens, computing only the 9-token tail in **`39.8 ms`** GPU prefill (`80.5 ms` client TTFT).
  - **Two runtime caveats under `--max-seqs 1` defaults**: (1) `kern-serve` reserves internal `slot 0` and `slot 1`, so the default `seq_slots = 3` leaves `0` free prefix slots (`prompt_skips` every request) unless `--seq-slots` is passed explicitly; and (2) `/v1/chat/completions` splits prompts at the `history_end` 16-token boundary (e.g., `720 + 20` or `768 + 9`) before checking slot availability, incurring an extra 42-layer weight pass (`+39–58 ms`) on skipped checkpoints. Skipping the split when no slot is free and adding optional periodic KDA checkpointing (`--recurrent-checkpoint-interval 256`) are clean upstream `kern` runtime improvements.

### 4.3 Load-Time Derived Hybrid-Precision `lm_head` (Verify INT8 + Draft INT4 Fused Argmax)
In MTP-3 speculative decoding, `lm_head` (`[157,184, 2,560]`) executes **4 times per round** (1× Target Verify `M=4` + 3× Draft `M=1`). Under GB10's `230 GB/s` DRAM ceiling, `kern-ling3-flash` saves **`2.64 ms/round`** over SGLang's 4× Online FP8 `lm_head` (`4.43–4.45 ms` vs. `7.06–7.09 ms`) with **zero disk bloat, lower VRAM, and zero quality loss**:
- **Zero Disk Overhead & Net `-185.3 MiB` VRAM**: Only the original BF16 `lm_head` (`767.5 MiB`) lives on disk. During startup (`derive` program), the GPU derives **Target Per-Row INT8 (`384.4 MiB`: `383.8 MiB` weights + `0.6 MiB` FP32 scales)** and **Draft Group-128 INT4 (`197.9 MiB`: `191.9 MiB` packed weights + `6.0 MiB` BF16 scales)** in ~11 ms and immediately frees the BF16 source buffer, saving **`185.3 MiB`** of resident memory.
- **Target Verify uses Per-Row INT8 instead of FP8**: At the exact same `1 B/weight` DRAM cost (`1.75–1.78 ms`, `100%` read SOL), per-row INT8 preserves **7 bits of mantissa precision** vs. FP8 E4M3's 3 bits (`~8.7×` lower quantization MSE) and consumes BF16 activations directly without online activation quantization, keeping full user sampling (`temperature`, `top_p`, `top_k`) faithful.
- **Draft uses Group-128 INT4 with Fused Greedy `argmax`**: Because speculative verification strictly preserves the target distribution regardless of the draft proposal mechanism, the 3 autoregressive draft steps always pick the top-1 token greedily. Quantizing Draft `lm_head` to group-128 INT4 halves weight bandwidth (`0.90 ms/call`, `100.4%` read SOL), and **fusing `argmax` directly inside the INT4 GEMV epilogue** completely eliminates writing/reading `157,184 × 4 B` (`614 KiB`) FP32 logits and launching a separate sampling kernel. Measured GSM8K acceptance length (`2.723` vs. SGLang `2.784`), accuracy (`98.0%` matched `Q0–Q49`; `94.5% ± 1.62%` on 200-question thinking gate), and `e2e-logits` anti-drift (`mean KL = 1.97e-3 <= 2.00e-3`) confirm zero quality degradation.

### 4.4 Zero-JIT Cold Start & Resident Memory Footprint

| Operational Metric | SGLang Full (`079d404`, fixed) | **`kern-ling3-flash`** | Advantage |
|---|---:|---:|---|
| **Cold Start Time (Ready to Serve)** | `206.1 s` (GSM8K) / `228.1 s` (32K) | **`16.3–16.7 s`** *(server ready; `18.0 s` via 2 s client poll)* | **`12.6–13.7×` faster** |
| ├─ Weight Loading & Repacking | `69.5 s` (Target) + `72.6 s` (Draft) = `142.1 s` | **`14.5–15.0 s`** single-pass load + in-place `derive` | Loads checkpoint once, no Python/Humming repack stall |
| └─ CUDA Graph Capture & JIT | `46.9 s` capture + NVRTC/FlashInfer warmup | **`~0.01 s`** capture, **0 JIT** (AOT `.cubin`) | Pure Rust + CUDA Driver API |
| **Resident GPU Memory (BS=1 Bench)** | `77.1 GiB` (`nvidia-smi`) | **`68.15 GiB`** (`69,785 MiB`) | **`-9.0 GiB` lower** (no duplicate draft/allocator bloat) |

---

## 5. Summary Scorecard on GB10

| Dimension | Winner | Quantified Margin (`kern-ling3-flash` vs. Full Local SGLang) |
|---|---|---|
| **32K Fresh Prefill TTFT** | **`kern-ling3-flash`** | **`4.99–5.01 s`** vs. `8.44 s` (**`1.68×` faster**; beats SGLang across every major subsystem) |
| **32K/2K Decode (Plain / MTP-3)** | **`kern-ling3-flash`** | **`49.20`** vs. `44.24 tok/s` (**`+11.2%`**) / **`86.04`** vs. `65.65 tok/s` (**`+31.1%`**) |
| **GSM8K Decode & Round Latency** | **`kern-ling3-flash`** | **`82.31`** vs. `66.81 tok/s` (**`+23.2%`**, `Q0–Q49`); **`32.97`** vs. `40.56 ms/round` (`nsys`) |
| **5-Shot Shared-Prefix TTFT** | **SGLang** | `211–229 ms` vs. `357 ms` (via 256-tok Mamba Radix Cache; uncached SGLang is `372 ms`) |
| **Cold Start & Resident Memory** | **`kern-ling3-flash`** | **`16.3–16.7 s`** vs. `206–228 s` (**`12.6–13.7×` faster**); **`68.15`** vs. `77.1 GiB` (**`-9.0 GiB`**) |
