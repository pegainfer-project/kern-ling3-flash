# Small-Batch Weight Compression on NVIDIA GB10 (`Ling-3.0-flash-fp4`)

This report documents our first-principles exploration of small-batch weight compression for **`Ling-3.0-flash-fp4`** on **NVIDIA DGX Spark (GB10, `sm_121a`)**. Starting from our Speed-of-Light (SOL) converged FP8 baseline (`master@9c2b63b`), we break down small-batch execution latency and the complete checkpoint weight inventory, show why neither remaining BF16 weights nor lossless compression can deliver meaningful gains, walk through three engineering tracks (113-run quantization sensitivity scanning, 187 zero-spill `sm_121a` CUDA kernels, and four end-to-end compression tiers), and justify selecting **`hybrid_pareto` (`lowbit_max_m=32`)** as the default serving recipe.

**At a Glance**
- **Selected Recipe (`hybrid_pareto`, `lowbit_max_m=32`)**: Applies mixed-bitwidth lossy quantization to main-layer FP8 linear projections based on measured sensitivity — compressing **75.1%** of bytes (all five KDA `qkvfg` projections, `mla.q`, and `dense_mlp`) to **4-bit asymmetric quantization** (`INT4_MSE_ASYM_G64`), protecting the **24.9%** residual-stream output writers (`kda.o`, `shared_experts`, `mla.dense`) in **6-bit floating point** (`FP6_E2M3_G128`), keeping `mtp.eh_proj` in FP8, and compressing Target `lm_head` from INT8 to **6-bit integer** (`INT6_SYM64_G128`).
- **Measured Speedup**: Reduces weighted `workloads/serve.toml` latency by **`-9.50%`** (`11,297.2 → 10,223.6 ms`, all 3 ABBA pairs improving, **24/24 scenarios faster**). Lifts 35K-context plain decode from **`49.06 → 61.44 tok/s` (`+25.2%`)** (`63.8 tok/s` at 1K), raises 35K MTP-3 decode to **`101.26 tok/s` median** (`94.33` mean, `106.36` peak), and increases BS=1 5-shot GSM8K decode throughput from **`82.3 → 93.0 tok/s`** (`32.97 → 29.06 ms/round`, **`-3.91 ms/round`**).
- **Zero Prefill Regression, High Fidelity, Low Memory Overhead**: All 8 prefill scenarios across `serve.toml` and `guard.toml` stay within **`-0.47%` to `+0.17%`** (35K TTFT `+0.04%`; all `M >= 33` prefill ops remain untouched FP8 Tensor Core). Achieves `mean KL = 6.92e-3` (`r>=2 = 2` across 46,449 positions), is the **only recipe passing `5/5` unmodified Level 1 invariants**, scores **`100.0%` (50/50)** on 5-shot GSM8K and **`93.5% ± 1.75%`** (`-18.3%` wall time) on 200-question 0-shot GSM8K, and adds only **`+1.452 GiB`** net steady-state VRAM (`<= 3.0 GiB` budget) with zero checkpoint edits and zero runtime JIT.

---

## 1. First-Principles Motivation: Why Weight Compression?

On `master@9c2b63b`, single-operator micro-optimization for `Ling-3.0-flash-fp4` on GB10 has reached hardware physics ceilings (see [gb10_roofline.md](../gb10_roofline.md)):

- **GB10 Hardware Ceilings**: 48 SMs, 24 MiB L2, **`229.98 GB/s`** calibrated cold unified LPDDR5X read bandwidth (`84.2%` of the `273 GB/s` datasheet peak), and TDP-sustained compute ceilings of **`92.10 TFLOPS`** BF16 and **`195.42 TFLOPS`** FP8 — putting roofline ridge points at **`400 FLOP/B` (BF16)** and **`850 FLOP/B` (FP8)**.
- **Small-Batch Decode Is Strictly Memory-Bandwidth-Bound**: For interactive decode and light concurrency (`M = 1..32`), linear projections and MoE layers run at `2–64 FLOP/B` — more than an order of magnitude below the BF16 ridge. Compute units spend nearly all their time waiting on DRAM weight fetches, so operator latency scales directly with bytes moved:

$$T_{\text{gemv}} \approx \frac{\text{Weight Bytes}}{\text{BW}_{\text{SOL}}}$$

- **Top-10 Operators Are Already Saturated**: On `master`, the Top-10 operators (`83.6%` of `workloads/serve.toml`) already sustain **`92%–108%` of calibrated cold read bandwidth** (values above 100% reflect partial L2 cache hits), including KDA `qkvfg` (`249 GB/s`), Attn `o_proj` (`224 GB/s`), MXFP4 MoE `down` (`228 GB/s`), and Target `lm_head` (`230 GB/s`).

Once DRAM utilization is saturated, instruction-level tuning offers minimal headroom. Breaking the small-batch latency wall leaves one physical lever: **reducing the number of weight bytes fetched per step**.

To fit `kern`'s architecture cleanly, any compression design must satisfy three constraints:
1. **Immutable checkpoint, zero runtime JIT**: On-disk weights stay untouched; all low-bit copies are derived once at startup via the schema v7 `derive` program using AOT-compiled `.cubin` kernels.
2. **Shape-dispatched execution for zero prefill regression**: Small-batch bandwidth-bound calls dispatch to low-bit kernels; large-batch compute-bound prefill (`AI > 1,700 FLOP/B`) continues reading original FP8 weights on `195 TFLOPS` FP8 Tensor Cores.
3. **Bounded memory overhead**: GB10 provides `121.7 GiB` usable unified memory, with our recommended serving configuration consuming `~72.6 GiB` (`~49 GiB` headroom). Trading `<= 3.0 GiB` of extra resident copies for a broad decode speedup is highly worthwhile.

---

## 2. Baseline Profile: Latency Ledger, Weight Inventory, and Target Selection

Before compressing anything, we audit **where small-batch time goes on `master`** and **how checkpoint bytes break down by data type**.

### 2.1 `master` Small-Batch Latency Breakdown

All timings below come from 3-pair ABBA `in_program` kernel medians on `master@9c2b63b` (`BS=1, kv=1024`), where rows sum exactly to total GPU kernel time:

| Operator Category | Plain Decode `g1-r1` (`19.80 ms`) | Share | MTP-3 `round_k3` (`32.64 ms`) | Share | `round_k3` Components |
|---|---:|---:|---:|---:|---|
| **FP8 Linear Projections** | **`11.41 ms`** | **`57.6%`** | **`12.00 ms`** | **`36.8%`** | Target `11.35 ms` + Draft 3× `0.65 ms`; 35-layer KDA `qkvfg` alone is **`7.38 ms`** |
| **MXFP4 Routed MoE** | `4.67 ms` | `23.6%` | **`13.44 ms`** | **`41.2%`** | Target 40 layers `13.10 ms` + Draft 3× `0.34 ms` |
| **`lm_head`** | `1.74 ms` | `8.8%` | `4.48 ms` | `13.7%` | Target INT8 `1.77 ms` + Draft INT4 3× `2.71 ms` |
| **BF16 Linear Projections** | `0.88 ms` | `4.4%` | `1.23 ms` | `3.8%` | MoE Router `0.51 ms` + MLA `kv_b` `0.43 ms` + `kv_a` `0.16 ms` + `b/g_proj` `0.13 ms` |
| **KDA / MLA Core & Misc.** | `1.10 ms` | `5.6%` | `1.49 ms` | `4.6%` | Recurrent state I/O, paged KV reads, norms, sampling |

In plain decode, **FP8 linear layers dominate at 57.6%**. In MTP-3 `round_k3`, memory traffic is concentrated in **MXFP4 MoE (`41.2%`)**, **FP8 linear layers (`36.8%`)**, and **`lm_head` (`13.7%`)**.

### 2.2 Complete Checkpoint Weight Inventory (`65.53 GiB`)

On disk, `Ling-3.0-flash-fp4` totals **`65.53 GiB`** (`65.34 GiB` steady-state on `master` after deriving INT8/INT4 `lm_head` and freeing raw BF16 `lm_head`):

| Data Type | Tensors | Total Size | Share | Modules |
|---|---:|---:|---:|---|
| `I8` (packed MXFP4) | 62,976 | `59,040.0 MiB` | `87.99%` | 40 Target MoE layers + 1 MTP MoE layer (512 experts/layer) |
| `F8_E8M0` (block scales) | 63,332 | `3,690.2 MiB` | `5.50%` | MXFP4 group-32 and FP8 `128×128` scales |
| **`F8_E4M3` (FP8 linear)** | **356** | **`2,633.1 MiB`** | **`3.92%`** | KDA / MLA / Shared Experts / Dense MLP / MTP `eh_proj` |
| `BF16` | 340 | `1,734.5 MiB` | `2.58%` | `lm_head`, `word_embeddings`, MoE Router, MLA `kv_a/kv_b`, etc. |
| `F32` | 111 | `0.63 MiB` | `0.00%` | `dt_bias`, norms, `expert_bias`, `A_log` (1D vectors) |

### 2.3 Why Remaining BF16 and Lossless Compression Were Ruled Out

#### 1) Remaining BF16 Weights Are Too Small to Justify the Risk

Breaking down all `1,734.5 MiB` of BF16 (plus `0.63 MiB` F32) shows how little remains in GEMV-scanned matrices:

| BF16 / F32 Tensor Family | Count | Shape | Total Size | `round_k3` Cost & Assessment |
|---|---:|---|---:|---|
| `lm_head.weight` | 1 | `(157184, 2560)` | `767.5 MiB` | **Already compressed**: `master` derives Target INT8 (`384.4 MiB`, `1.77 ms`) + Draft INT4 (`197.9 MiB`, `2.71 ms`) and frees raw BF16 |
| `word_embeddings.weight` | 1 | `(157184, 2560)` | `767.5 MiB` | `O(1)` token-ID row lookup (`~2 µs`), never scanned; zero bandwidth gain |
| `mlp.gate.weight` (Router) | 41 | `(512, 2560)` | `102.5 MiB` | `0.51 ms` (`1.6%`); highly sensitive to perturbations that flip Top-8 routing |
| MLA `kv_b_proj` / `kv_a_proj` | 8 + 8 | `(8192, 512)` / `(576, 2560)` | `86.5 MiB` | `0.59 ms` (`1.8%`); MLA latent absorption and decompression matrices |
| KDA `b_proj` / `conv1d` / MLA `g_proj` | 148 | small / 1D conv | `10.0 MiB` | `~0.13 ms`, mostly fused into KDA kernels |
| Norms / `dt_bias` / `expert_bias` / `A_log` | 212 | 1D vectors | `1.1 MiB` | Negligible size; must remain high precision |

Excluding `lm_head` and `word_embeddings`, all remaining GEMV-scanned BF16 weights total only **`195.7 MiB`** (`199.0 MiB` incl. `conv1d`) and **`1.23 ms` (`3.8%` of `round_k3`)**. Even a 25%–50% cut saves at most `0.3–0.6 ms` while jeopardizing MoE routing and MLA latent fidelity.

#### 2) Lossless Compression Hits an Information-Theoretic Ceiling

It helps to distinguish two fundamentally different approaches:
- **Lossless compression** preserves 100% of original weight bits (bit-exact reconstruction, zero accuracy impact) via variable-length entropy coding (Huffman / ANS, packing weights close to Shannon entropy at the cost of irregular bit widths and table-driven GPU decoding) or fixed-width exponent truncation with out-of-range fallback reads.
- **Lossy low-bit quantization** reduces numeric precision (e.g., FP8 → 4-bit / 6-bit), trading tiny, controllable logit drift for **regular coalesced layouts** and a direct **23%–48% memory traffic cut**.

Before writing any kernels, we measured the Shannon entropy of sampled weights from both major weight classes:

| Weight Family | Precision | Size | Measured Entropy | Lossless Ceiling | Why Lossless Was Rejected |
|---|---|---:|---:|---:|---|
| Routed MoE | MXFP4 (`4 bit`) | `59,040 MiB` | **`3.787 bit/wt`** | **`5.3%`** | 4-bit codewords are nearly uniform; almost no lossless headroom remains. |
| FP8 Linear Layers | FP8 E4M3 (`8 bit`) | `2,633 MiB` | **`6.50–6.67 bit/wt`** | **`16.7%–18.7%`** | 4-bit exponents are already compact. Variable-length entropy coding adds heavy decode complexity for at most `~1.8 ms` savings; truncating to fixed 7-bit + fallback still leaves a **`2.7%–3.4%` escape rate**, whose random fallback gathers hit GB10's `14.6 GB/s` uncoalesced gather bottleneck and negate the 12.5% read reduction. |

We therefore skipped lossless compression entirely and focused on **lossy low-bit quantization**.

### 2.4 Locking the High-ROI Target: `2,633 MiB` FP8 Linear Layers + Target `lm_head` INT6

| Target Module | Size | Layer Breakdown | `round_k3` Baseline (Target + Draft) |
|---|---:|---|---:|
| KDA `q/k/v/f/g_proj` (fused `[20480, 2560]`) | `1,750.0 MiB` | 35 main layers | **`7.38 ms`** |
| KDA `o_proj` + MLA `dense` (`[2560, 4096]`) | `430.0 MiB` | 35 KDA + 7 main MLA + 1 MTP (`10.0 MiB`) | `2.13 ms` |
| Shared Experts (`gate/up/down`) | `230.6 MiB` | 40 main (`225.0 MiB`) + 1 MTP (`5.6 MiB`) | `1.22 ms` |
| MLA `q_proj` (`[6144, 2560]`) | `120.0 MiB` | 7 main (`105.0 MiB`) + 1 MTP (`15.0 MiB`) | `0.65 ms` |
| Dense MLP (`gate/up/down`) | `90.0 MiB` | 2 main layers | `0.38 ms` |
| MTP `eh_proj` (`[2560, 5120]`) | `12.5 MiB` | 1 MTP layer (Target 1× + Draft 3×) | `0.24 ms` |
| **Total FP8 Linear** | **`2,633.1 MiB`** | `2,590.0` main + `30.6` MTP regular + `12.5` `eh_proj` | **`12.00 ms`** |
| Target `lm_head` (current INT8) | `384.4 MiB` | `[157184, 2560]` | `1.77 ms` |

---

## 3. Primer: Quantization Formats, Layouts, and Metrics

Before diving into experiments, this section defines the formats, memory layout, and evaluation metrics used throughout the rest of the report.

### 3.1 Low-Bit Formats Tested

All formats quantize **group-wise along the input dimension `K`** (`G64` = one set of BF16 scale parameters per 64 weights; `G128` = per 128 weights) and dequantize in registers before multiplying with BF16/FP32 activations:

| Format Name | Effective Width (incl. scales) | Representation & Dequantization | Key Characteristics |
|---|---:|---|---|
| **`I4 Sym16 G128`** (`w4_g128s`) | `4.125 bit/wt` | 16 symmetric odd levels `q ∈ {0..15}`, `w ≈ (2q - 15) · s` | Most compact (1 BF16 `scale` per 128 weights), but lacks an exact zero and enforces symmetric bounds |
| **`I4 Asym G64`** (`w4_g64a`) | `4.50 bit/wt` | 16 asymmetric levels `q ∈ {0..15}`, `w ≈ q · s + z` | Interleaved `bf16x2(scale, zero)` per 64 weights; fits positive and negative endpoints independently |
| **`I4 MSE-Asym G64`** (`w4_g64a, clip_mse=1`) | `4.50 bit/wt` | Same as above, plus **16-point MSE clipping search** at startup | Instead of taking raw group `min/max`, picks the `[lo, hi]` clip minimizing reconstruction MSE so a single outlier does not stretch all 16 levels. **Computed once during startup `derive`; zero inference overhead** |
| **`I6 Sym64 G128`** (`w6_int6_g128`) | `6.125 bit/wt` | 64 symmetric odd levels `q ∈ {0..63}`, `w ≈ (2q - 63) · s` | Uniform 64-level quantization, near-FP8 fidelity, pure integer bit-trick unpack |
| **`FP6 E2M3 G128`** (`w6_fp6_e2m3_g128`) | `6.125 bit/wt` | OCP 6-bit float (1s/2e/3m, range `[-7.5, +7.5]`), `w ≈ fp6(q) · s` | Non-uniform floating-point grid with fine resolution near zero and wide tail coverage — ideal for heavy-tailed weights like `shared_experts`; 64 levels need no MSE clipping (`clip_mse=0`) |
| `FP6 E3M2` / `MXFP4` | `6.125` / `4.25–4.50` | 3e/2m 6-bit float / 4-bit float (E2M1) | Included as controls; consistently outperformed by the winners above |

> **How the 6-Bit `lo4 + hi2` Split Bit-Planar Layout Works**
> Because 6 bits is not a power of two, packing 6-bit values consecutively splits codewords across byte boundaries. Instead, `lo4 + hi2` splits every 6-bit weight along a row into two contiguous sub-planes — its **low 4 bits (`lo4`)** and **high 2 bits (`hi2`)**:
> - Reading 16 weights fetches `8 B` from `lo4` and `4 B` from `hi2`.
> - Across a full 32-thread warp, every iteration coalesces **`256 B` (`lo4`) + `128 B` (`hi2`) = exactly 3 × 128 B cache lines**, with zero misalignment and one unified layout shared by GEMV, MMA, and mixed-bitwidth kernels.

### 3.2 Accuracy & Speculative Decoding Metrics

- **`e2e-logits` (`mean KL`, `Δmean_KL`, `regret >= 2.0`, `maxR`)**: Measures per-token KL divergence against a full BF16-`lm_head` reference under teacher forcing (feeding identical prefix tokens and comparing next-token vocabulary distributions). Because `master`'s INT8 `lm_head` already sits at `mean KL = 1.97e-3`, we rank changes by **incremental `Δmean_KL` over `master`**. **`regret`** measures the reference log-probability gap whenever the quantized model's top-1 token flips; **`regret >= 2.0`** counts severe tail flips where a high-confidence token is replaced by a low-probability one.
- **`accept_len` (Mean Acceptance Length)**: Each MTP-3 round verifies 1 base token plus 3 drafted tokens (max 4 tokens/round). Higher `accept_len` translates directly into higher real serving speed via `tok/s = accept_len / step_ms`.

---

## 4. Three Exploration Tracks & Key Findings

To avoid guessing formats before writing production CUDA code, we ran three coordinated tracks: **(1) full-model sensitivity scanning** to establish accuracy boundaries, **(2) GB10 low-bit kernel engineering** to measure hardware speed parity, and **(3) end-to-end recipe integration** across accuracy tiers and batch cutoffs.

### 4.1 Track 1: Full-Model Quantization Sensitivity Scan (113 GPU Runs)

#### Methodology: Fake-Quantization Probe + Two-Stage Screening
1. **Fake-Quantization Probe & Bit-Exact `mode=0` Verification**: Hand-writing fast packed kernels for every candidate format (Sym/Asym, G64/G128, MSE clipping, FP6 E2M3/E3M2, MXFP4, AWQ) up front would be prohibitively slow. Instead, we built a **fake-quantization probe kernel** that reads original FP8 weights and injects exact quantize-dequantize rounding error on the fly, covering all 13 candidate modes via a single runtime mode ID. Before sweeping, we verified passthrough **`mode=0`** (no quantization) end-to-end against `master` and confirmed **`|Δmean_KL| = 0.000e+00`** (bit-identical), proving the probe harness introduces zero bias of its own.
2. **Two-Stage Screening (3,052-pos Screen → 46,449-pos Full Validation)**: The full `e2e-logits` benchmark spans 17 prompts and **46,449 positions** — including **8,192-step** decode sequences specifically designed to catch KDA recurrent-state drift — taking ~6.5 minutes per run. Systematically covering **10 projection families × multiple quantization formats, AWQ ablations, `lm_head` variants, and composite candidates (113 GPU evaluations in total)** directly on all 46,449 positions would take over 12 hours. We therefore ran **108 screening evaluations** on a representative 8-prompt subset covering code, math, reasoning, and long prose (**3,052 positions**, ~25 s/run), and validated the top composite candidates plus baseline (**5 full runs**) on all **46,449 positions** to confirm zero long-horizon KDA drift.

#### Finding 1: Residual-Stream Writers Dominate 4-Bit Sensitivity (24.9% of Bytes Cause 62.5%–65.6% of Error)

Splitting `kda.qkvfg` into individual `q/k/v/f/g` projections and quantizing each of the 10 main-layer FP8 families in isolation produces the following `Δmean_KL` ranking (`×1e-3` over `master`, 3,052 positions). The **per-MiB sensitivity** column is computed specifically for our winning 4-bit format, **`I4 MSE-Asym G64`**:

| Rank | Projection | Main Size | `I4 Sym16 G128` | `I4 MSE-Asym G64` | **`I4 MSE-Asym G64` `ΔKL / MiB`** (`×1e-6/MiB`) | `I6 Sym64 G128` | `FP6 E2M3 G128` | Role / Tier |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| **1** | **`mla.dense`** | `70 MiB` | `+2.43` | `+1.48` | **`21.1`** | **`+0.20`** | `+0.39` | **Residual writer → 6-bit** |
| **2** | **`shared_experts`** | `225 MiB` | `+3.35` | `+2.33` | **`10.4`** | `+0.49` | **`+0.13`** | **Residual writer → 6-bit** |
| **3** | **`kda.o`** | `350 MiB` | `+3.71` | `+2.13` | **`6.1`** | `+0.55` | **`+0.52`** | **Residual writer → 6-bit** |
| 4 | `mla.q` | `105 MiB` | `+0.76` | **`+0.50`** | `4.8` | `+0.16` | `+0.13` | 4-bit |
| 5 | `dense_mlp` | `90 MiB` | `+0.39` | **`+0.38`** | `4.2` | `+0.26` | `+0.34` | 4-bit |
| 6 | `kda.v` | `350 MiB` | `+1.71` | **`+1.02`** | `2.9` | `+0.21` | `+0.18` | 4-bit |
| 7 | `kda.g` | `350 MiB` | `+0.74` | `+0.69` | `2.0` | `+0.04` | `+0.14` | 4-bit |
| 8 | `kda.q` | `350 MiB` | `+0.69` | **`+0.47`** | `1.3` | `+0.20` | `+0.11` | 4-bit |
| 9 | `kda.k` | `350 MiB` | `+0.40` | `+0.37` | `1.1` | `+0.03` | `+0.07` | 4-bit |
| **10** | **`kda.f`** | `350 MiB` | **`+0.28`** | **`+0.13`** | **`0.4`** | `+0.14` | `+0.20` | **Least sensitive → 4-bit** |
| — | **Sum (all 10)** | **`2,590 MiB`** | **`+14.46`** | **`+9.50`** | — | **`+2.28`** | **`+2.21`** | — |

This ranking overturned our initial intuition:
- **Direct residual-stream writers dominate 4-bit error**: The top three by per-MiB cost — `mla.dense` (`21.1`), `shared_experts` (`10.4`), and `kda.o` (`6.1`) — all add directly into the residual stream (`hidden += out`) with no downstream normalization or gating to absorb weight noise (compounded by heavy tails in `shared_down`, peaking at `kurt = 127.4` on `L41` and `64.0` on `L2`). Together they are only **24.9% (`645 / 2,590 MiB`)** of main-layer FP8 bytes yet account for **62.5%–65.6%** of all 4-bit KL (`5.94 / 9.50` under `I4 MSE-Asym G64`; `9.49 / 14.46` under `I4 Sym16`).
- **`kda.f` (forget gate) is the *least* sensitive projection**: Downstream `softplus` + decay clamping damps `kda.f` perturbations; L2 normalization damps `kda.q`/`kda.k`, and `sigmoid` damps `kda.g`. This unlocks a major kernel simplification: **`kda.qkvfg` (`1,750 MiB / 7.38 ms`)** can run **100% uniform 4-bit** with zero mixed-row branching.

#### Finding 2: Format Winners, Two Pitfalls Avoided, and `lm_head` INT6

1. **4-Bit Winner — `INT4_MSE_ASYM_G64` (`4.50 bit/wt`)**: Achieves the lowest 10-projection sum (`+9.50e-3`), beating unclipped `INT4_ASYM_G64` (`+10.38`), `INT4_ASYM_G128` (`+11.80`), same-width `MXFP4_BF16_G32`, `INT4_SYM16_G128` (`+14.46`), and `MXFP4_UE8M0_G32` (worst due to coarse power-of-2 scales). Notably, **MSE clipping hurts symmetric INT4** (`+15.88` vs. `+14.46`) because symmetric clipping shaves both tails simultaneously, whereas asymmetric G64 fits positive and negative bounds independently.
2. **6-Bit Winner — `FP6_E2M3_G128` (`6.125 bit/wt`, unclipped)**: Outperforms `FP6_E3M2` by **`+5.5–6.2 dB` SQNR** (`1.9×–5.7×` lower KL) and cuts heavy-tailed `shared_experts` KL by **`3.8×`** vs. `INT6_SYM64_G128` (`+0.13` vs. `+0.49`), achieving **`r>=2 = 0`** across all 46,449 positions in uniform 6-bit mode (vs. `3` for `INT6`).
3. **Pitfall 1 Avoided — Keep `mtp.eh_proj` (`12.5 MiB`) in FP8**: Offline weight statistics uncovered an **`84×` residual identity diagonal** in the `h_in` half of `layers.42.eh_proj.weight` (`diag mean = 2.00`, `max = 3.50`, `off-diag RMS = 0.0238`, `kurt = 1422.0`). Symmetric 16-level INT4 (which has no exact zero) collapses its SQNR to **`6.35 dB`** (`48.2%` rel. L2 error). At only `12.5 MiB` (`0.24 ms`), leaving it in FP8 costs practically nothing.
4. **Pitfall 2 Avoided — AWQ Rejected**: Collecting 168 per-layer real prefill+decode activation RMS tensors revealed severe channel outliers (`kda_o` input `max/med = 141.4×`, `post_norm = 56.7×`, `attn_in = 37.3×`). Applying AWQ (`α = 0.5`) expanded weight group ranges and degraded `I4 Sym16` on `shared_experts` by **`4.5×`** (`+3.35 → +15.01e-3`); even paired with `MSE-Asym-G64`, AWQ trailed zero-calibration 6-bit by `3.5×–14.7×`.
5. **Bonus Win — Target `lm_head` INT8 → Group-128 `INT6_SYM64`**: Nearly lossless (`Δmean_KL = +3e-5`, `r>=1 = 0`, flips `35` vs. `38`), **frees `90.5 MiB` VRAM**, and trims `lm_head` bandwidth by `23.6%`.

### 4.2 Track 2: GB10 Low-Bit GEMV & MMA Kernel Engineering

In [`source/lowbit_gemv.cu`](../../source/lowbit_gemv.cu), we implemented load-time derivation and small-batch GEMV/MMA kernels spanning 7 uniform modes, 7 mixed `kda.qkvfg` suites, fused `sh_gu_swiglu`, and `lm_head` INT6 — **`187 / 187` `sm_121a` kernels with zero warnings, `STACK:0 LOCAL:0` (zero register spills), zero SASS `LDL`/`STL`, and zero inner-loop `I2F`**.

#### Unpack & Compute Dispatch by Batch Size `M`
Kernels automatically choose the hardware compute unit best matched to `M`:
- **Linear layers & `sh_gu_swiglu`, `M = 1, 2, 4` → FP32 CUDA Core `fmaf`**: Feeding `M <= 4` into `m16` Tensor Cores wastes 75%–94% of matrix rows. Instead, weights unpack directly in registers to `bf16x2` (single-instruction zero-`I2F` `sub.rn.bf16x2` bit trick for INT4/INT6; branchless `fma.rn.bf16x2` for `FP6_E2M3`), bitcast at zero cost to two FP32 values (`p << 16` / `p & 0xFFFF0000u`), and accumulate via FP32 `fmaf` against FP32 activations, applying `scale` (plus `sum(act) * zero` for asymmetric W4) once per 64- or 128-element group.
- **Linear layers & `sh_gu_swiglu`, `M = 8, 16, 32` → BF16 Tensor Core MMA**: Register-unpacked `bf16x2` weights feed directly with BF16 activations into `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` (FP32 accumulation), followed by per-group scaling outside MMA. Switching at `M = 8` (rather than staying scalar) was driven by NCU profiling showing scalar `M = 8` saturating L1TEX at `72%`; `BN=16, M_LE_8` MMA cut `kda.qkvfg M=8` by `17–29 µs`.
- **Target `lm_head_int6_g128` (`M = 1..64`) → Persistent SMEM MMA Across All `M`**: With `N = 157,184`, our persistent SMEM-buffered `M_LE_8` MMA (`grid=96`) reached **`1,284.6 µs` (`240.3 GB/s`, `104.5%` SOL)** even at `M = 1` — beating the scalar `v8` kernel (`1,357–1,389 µs`) by `82 µs` and saving **`443–462 µs/round`** vs. INT8.

#### Three Key Kernel Findings & Optimizations
1. **`lo4 + hi2` Beats `soa3` and `v8.b32`**: Upgrading GEMV to full-warp 32 lanes/row (`block=256`, `K_STEP=512`, 0 SMEM barriers) coalesces 3 exact 128 B cache lines per warp iteration (`155.7–160.0 µs` on `kda.qkvfg`, `1–5 µs` faster than warp-striped `3×u32 SOA`) while sharing one layout across GEMV, MMA, and mixed kernels.
2. **Free Accuracy Upgrades Under GB10's Bandwidth Wall**: At `230 GB/s`, branchless FTZ-immune `FP6_E2M3` unpack ALU is completely hidden behind DRAM latency (**`<= 1.5%` delta vs. `INT6`**). Likewise, **`w4_g64a` (`4.50 b/wt`) runs at parity with `w4_g128s` (`4.125 b/wt`)** because its compact interleaved `bf16x2(scale, zero)` metadata stays largely L2-resident (`104.5–111.8 µs` vs. `105.5–112.7 µs` on `kda.qkvfg`). Higher-accuracy formats incur virtually no speed penalty on GB10.
3. **Small-Shape Occupancy & `M=32` Wave-Tail Fixes**: Increasing fused `sh_gu_swiglu` (`inter=768`) occupancy `4×` (`M=1..4`) and `2×` (`M=8..32`) saved `8–10 µs` at `M=8`; trimming `FP6 mma_m32` registers from `159 → 128` (`4 CTAs/SM`) eliminated the `N=2560` wave tail (`attn.o M=32` `-8.4 µs`).

Cold-DRAM microbenchmark timings (`96 MiB` rotating pool = `4×` L2, `µs`, `% SOL` vs. `229.98 GB/s`):

| Shape | FP8 / INT8 Base (`M=1 / 4 / 8`) | `w4_g64a` (`M=1 / 4 / 8`) | `w6_fp6_e2m3_g128` (`M=1 / 4 / 8`) | `lm_head_int6_g128` (`M=1 / 4 / 8`) | Speedup |
|---|---:|---:|---:|---:|---:|
| `kda.qkvfg [20480, 2560]` | `211.9 / 210.9 / 212.2` | **`104.5 / 106.5 / 111.8`** (`116–123%`) | `157.6 / 160.0 / 178.4` (`99–111%`) | — | **`1.90–2.03×`** (W4) |
| `attn.o [2560, 4096]` | `49.4 / 45.2 / 50.4` | `25.6 / 25.9 / 29.6` (`88–100%`) | **`36.0 / 37.1 / 40.1`** (`88–97%`) | — | **`1.22–1.37×`** (FP6) |
| `mla.q [6144, 2560]` | `65.8 / 66.5 / 67.8` | **`35.1 / 36.0 / 38.1`** (`103–110%`) | `50.3 / 51.2 / 58.3` (`91–104%`) | — | **`1.78–1.90×`** (W4) |
| `sh_gu_swiglu (768, 2560)` | `19.7 / 19.7 / 21.5` | `12.5 / 13.5 / 13.7` (`72–77%`*) | **`15.7 / 17.6 / 17.6`** (`75–84%`*) | — | **`1.12–1.25×`** (FP6) |
| `lm_head [157184, 2560]` | `1727.6 / 1742.8 / 1732.2` | — | — | **`1284.6 / 1285.3 / 1285.2`** (`104.5–106.0%`) | **`1.35–1.36×`** (`-450 µs`) |

*\*Sub-3 MiB kernels include a `~3 µs` eager launch/ramp floor (even FP8 reaches only `81–87%` SOL), which CUDA Graph + PDL hides in serving.*

### 4.3 Track 3: End-to-End Recipes & `lowbit_max_m` Cutoff (`8` vs. `32`)

In [`scripts/gen.py`](../../scripts/gen.py), we wired declarative recipes (`--compression-recipe`) across **four precision tiers** and **two small-batch cutoffs (`lowbit_max_m ∈ {8, 32}`)** — testing whether extending low-bit MMA to `M = 16/32` (covering 4- and 8-way concurrent MTP-3 `rows=4`) speeds up concurrent serving without affecting large-batch prefill (`M >= 64`). MTP layer `l42` follows the same per-projection policy (`mla.q` in 4-bit, `mla.dense` and `shared_experts` in 6-bit, `eh_proj` in FP8), and because `l42` never runs in prefill, its `30.6 MiB` FP8 source weights are freed immediately after `derive`.

| Candidate Recipe | Target FP8 Policy (`mtp.eh_proj` stays FP8) | Target `lm_head` | Net VRAM Δ | Role |
|---|---|---|---:|---|
| **`w6_uniform`** | 100% `FP6_E2M3_G128` (`clip_mse=0`) | `INT6_SYM64_G128` | `+1.841 GiB` | Ultra-conservative fidelity tier |
| **`hybrid_pareto`** | 75.1% `INT4_MSE_ASYM_G64` (`clip_mse=1`) + 24.9% residual writers `FP6_E2M3_G128` | `INT6_SYM64_G128` | **`+1.452 GiB`** | Balanced high-ROI tier |
| `hybrid_pareto_int6` | Same split, with residual writers in `INT6_SYM64_G128` | `INT6_SYM64_G128` | `+1.452 GiB` | End-to-end 6-bit format control |
| **`w4_max`** | 100% `INT4_MSE_ASYM_G64` (`clip_mse=1`) | `INT6_SYM64_G128` | `+1.321 GiB` | Aggressive W4 ceiling probe |

---

## 5. End-to-End Pareto Comparison

All candidates were benchmarked on the identical GB10 machine using v3 `lowbit_gemv.cubin` across 46,449-position `e2e-logits`, Level 1 invariants, thermal-prewarmed ABBA (`2-pair` exploratory; `3-pair` final confirmation on the winner), GSM8K (0-shot 200 & 5-shot CoT 50), and matched `kern-serve` 35K/2K runs (`35,302` input / `2,048` output tokens, `ignore_eos=True`, 3 runs).

### 5.1 Accuracy, Invariants & Speculative `accept_len`

| Recipe | Net VRAM Δ | 46K `e2e-logits` `mean KL` (`ΔKL`) | `med KL` / `p99` | `r>=1` / `r>=2` / `maxR` | L1 Invariants | GSM8K 0-Shot (200, `T=0.6`) | GSM8K 5-Shot (50, `T=0.6`) | `accept_len` (35K / 0-shot / 5-shot) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`master` baseline** | `0.00 GiB` | `1.97e-3` (`0`) | `1.08e-5` / `0.032` | `4 / 0 / 1.42` | `5/5` | `94.5% ± 1.62%` (`492.0 s`) | `98.0%` (`49/50`) | `2.619 / 2.781 / 2.723` |
| **`w6_uniform` (`m32`)** | `+1.841 GiB` | **`3.79e-3`** (`+1.82e-3`) | `2.15e-5` / `0.055` | `13 / 1 / 2.19` | `4/5`* | **`95.0% ± 1.54%`** (`420.9 s`) | `98.0%` (`49/50`) | `2.646 / 2.807 / 2.680` |
| **`hybrid_pareto` (`m32`)** | **`+1.452 GiB`** | **`6.92e-3`** (`+4.95e-3`) | **`4.18e-5`** / `0.096` | **`34 / 2 / 2.46`** | **`5/5 PASS`** | **`93.5% ± 1.75%`** (**`402.1 s`**) | **`100.0%`** (`50/50`) | **`2.660` / `2.785` / `2.701`** |
| `hybrid_pareto_int6` (`m8`) | `+1.452 GiB` | `6.98e-3` (`+5.01e-3`) | `4.57e-5` / `0.100` | `39 / 3 / 2.46` | — | *(trails `FP6` at equal speed; skipped downstream)* | — | — |
| **`w4_max` (`m32`)** | `+1.321 GiB` | `13.40e-3` (`+11.43e-3`) | `1.07e-4` / `0.185` | `110 / 14 / 3.34` | `4/5`* | **`95.0% ± 1.54%`** (`403.3 s`) | `96.0%` (`48/50`) | `2.606 / 2.784 / 2.699` |

*\*`w6_uniform` and `w4_max` passed all 4 structural invariants and all 4 factual prompts, hitting only a 1-token open-continuation tie-break at char 54 in `test_greedy_coherence_sanity`; `hybrid_pareto` (`m8` & `m32`) passed `5/5` unmodified. `w6_uniform`/`w4_max` `e2e-logits` were run at `m8`, which is mathematically equivalent to `m32` on decode (`M<=8`), confirmed by `hybrid_pareto` `m8` (`6.88e-3`) vs. `m32` (`6.92e-3`).*

### 5.2 Throughput, Weighted Serving Latency & Zero Prefill Regression

| Recipe | `serve.toml` ABBA (Δ%) | `guard.toml` ABBA (Δ%) | `decode` `g1-r1-kv1k` (ms / tok/s) | `round_k3` `g1-r4` `1k / 8k / 32k` (ms) | `round_k3` `g4-r4-kv1k` | `prefill` `c4096-kv0` Δ% | 35K `kern-serve` `r1` (tok/s) | 35K `kern-serve` `r4` med / mean (peak) | 35K TTFT (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`master` baseline** | `11,297.2 ms` (`0%`) | `1,744.5 ms` (`0%`) | `19.77 ms` (`50.6`) | `32.35 / 31.78 / 34.12` | `59.28 ms` | `0.00%` (`593.7 ms`) | `49.06` | `76.40 / 81.38` (`98.1`) | `5,298.7` |
| `w6_uniform` (`m8`, 2p) | `10,776.5 ms` (`-4.43%`) | `-0.62%` | `17.72 ms` (`56.4`) | `31.16 / 30.04 / 32.31` | `58.47 ms` | `-0.18%` | — | — | — |
| `w6_uniform` (`m32`, 2p) | `10,721.8 ms` (`-5.02%`) | `-0.60%` | `17.32 ms` (`57.7`) | `31.06 / 30.13 / 32.32` | `55.32 ms` | `-0.26%` | `56.73` (`+15.6%`) | `84.61 / 85.27` (`89.0`) | `5,294.8` |
| `hybrid_pareto` (`m8`, 2p) | `10,321.5 ms` (`-8.70%`) | `-0.67%` | `15.86 ms` (`63.0`) | `29.53 / 28.36 / 30.61` | `57.88 ms` | `-0.12%` | — | — | — |
| **`hybrid_pareto` (`m32`, 3p FINAL)** | **`10,223.6 ms` (`-9.50%`)** | **`-0.87%`** | **`15.68 ms` (`63.8`)** | **`29.35 / 28.25 / 30.62`** | **`53.41 ms` (`-9.9%`)** | **`-0.18%`** (`592.7 ms`) | **`61.44` (`+25.2%`)** | **`101.26 / 94.33` (`106.4`)** | **`5,300.9` (`+0.04%`)** |
| `w4_max` (`m8`, 2p) | `10,194.9 ms` (`-9.97%`) | `-0.94%` | `14.75 ms` (`67.8`) | `28.26 / 27.99 / 29.81` | `58.94 ms` | `+0.14%` | — | — | — |
| `w4_max` (`m32`, 2p) | `10,092.0 ms` (`-10.91%`) | `-1.26%` | `14.98 ms` (`66.7`) | `28.31 / 27.82 / 29.87` | `53.09 ms` | `+0.16%` | `64.95` (`+32.4%`) | `91.24 / 90.43` (`92.5`) | `5,309.6` |

### 5.3 Per-Operator Latency Ledger for `hybrid_pareto (m32)` (3-Pair Final ABBA)

Across the final 3-pair `workloads/serve.toml` ABBA, all three pairs clustered tightly (**`-9.64%` / `-9.46%` / `-9.20%`**) with **24/24 scenarios improving** (all 4 prefill scenarios at `-0.29%` to `-0.05%`); `workloads/guard.toml` improved **`-0.87%`** (4 prefill scenarios at `-0.47%` to `+0.17%`). Combining all Target and Draft calls (`in_program` medians):

| Operator Group (Target + Draft) | `decode-g1-r1-kv1024` (`master → hybrid`) | `round_k3-g1-r4-kv1024` (`master → hybrid`) | Policy |
|---|---:|---:|---|
| `kda.qkvfg [20480, 2560]` (35L) | `7.386 → 4.324 ms` (**`-3.062 ms`**, `1.71×`) | `7.383 → 4.381 ms` (**`-3.002 ms`**, `1.69×`) | Uniform `w4_g64a` (`clip_mse=1`) |
| `kda.o + mla.dense [2560, 4096]` | `2.017 → 1.658 ms` (**`-0.359 ms`**, `1.22×`) | `2.134 → 1.824 ms` (**`-0.310 ms`**, `1.17×`) | `w6_fp6_e2m3_g128` (`lo4+hi2`) |
| `shared_experts` (`gu_swiglu + down`) | `1.103 → 0.907 ms` (**`-0.196 ms`**, `1.22×`) | `1.219 → 1.105 ms` (**`-0.114 ms`**, `1.10×`) | `w6_fp6_e2m3_g128` |
| `mla.q [6144, 2560]` | `0.456 → 0.265 ms` (**`-0.191 ms`**, `1.72×`) | `0.645 → 0.383 ms` (**`-0.262 ms`**, `1.68×`) | `w4_g64a` |
| `dense_mlp` (`gu + down`, 2L) | `0.388 → 0.243 ms` (**`-0.145 ms`**, `1.60×`) | `0.382 → 0.235 ms` (**`-0.147 ms`**, `1.63×`) | `w4_g64a` |
| `mtp.eh_proj [2560, 5120]` | `0.055 → 0.057 ms` (`+0.002 ms`) | `0.237 → 0.233 ms` (`-0.004 ms`) | Kept FP8 |
| **FP8 Linear Subtotal** | **`11.405 → 7.454 ms` (`-3.951 ms / -34.6%`)** | **`12.000 → 8.161 ms` (`-3.839 ms / -32.0%`)** | — |
| Target `lm_head [157184, 2560]` | `1.743 → 1.331 ms` (**`-0.412 ms`**, `1.31×`) | `1.767 → 1.361 ms` (**`-0.406 ms`**, `1.30×`) | `lm_head_int6_g128` (MMA) |
| Draft `lm_head` + MXFP4 MoE (untouched) | `4.672 → 4.641 ms` (`-0.031 ms`) | `16.149 → 16.141 ms` (`-0.008 ms`) | MoE is now **`50.4%`** of `serve.toml` |
| Other (BF16 linear, KDA/MLA core, norms) | `1.977 → 1.941 ms` (`-0.036 ms`) | `2.720 → 2.751 ms` (`+0.031 ms`) | Untouched |
| **Total GPU `in_program` Sum** | **`19.797 → 15.367 ms` (`-4.430 ms / -22.4%`)** | **`32.636 → 28.414 ms` (`-4.222 ms / -12.9%`)** | `65.1 tok/s` pure GPU decode |
| **Full CUDA Graph `p50`** | **`19.769 → 15.677 ms` (`-4.092 ms / -20.7%`)** | **`32.354 → 29.345 ms` (`-3.009 ms / -9.3%`)** | `kv8192`: `31.78 → 28.25 ms` (`-11.1%`) |

On live BS=1 5-shot GSM8K (`Q0–Q49`, `70,935` generated tokens), `hybrid_pareto (m32)` holds **`29.06 ms/round`** (vs. `32.97 ms` on `master`, **`-3.91 ms/round`**), delivering **`93.0 tok/s` effective decode throughput** (`accept_len 2.701 / 29.06 ms = 92.96 tok/s`, server median `93.0`, peak `104.0`; `89.2 tok/s` end-to-end including all 50 prefills and HTTP overhead, vs. `82.3 tok/s` on `master`). At `BS=8`, 200-question 0-shot GSM8K wall time drops from `492.0 s` to **`402.1 s` (`-18.3%`)**, sustaining **`204.5–222.0 tok/s`** aggregate throughput.

---

## 6. Final Selection & Rationale

Among the three production-viable tiers (`w6_uniform`, `hybrid_pareto`, `w4_max`), we select **`hybrid_pareto` (`lowbit_max_m=32`)** as the default configuration for five reasons:

1. **Outperforms `w4_max` in Real Speculative Serving with Far Higher Fidelity**:
   Although `w4_max` is `~0.85 ms/round` faster in static microbenchmarks, `hybrid_pareto` beats it in live 35K/2K MTP-3 serving (**`101.26` med / `94.33` mean tok/s** vs. `91.24 / 90.43 tok/s`). Protecting the three residual-stream writers in `FP6_E2M3` lowers 46K `ΔKL` by **`2.3×`** and `r>=2` flips by **`7×` (`2` vs. `14`)**, keeping Target and Draft distributions aligned: first-draft-token acceptance stays at **`94.1%`** (vs. `84.7%` for `w4_max`) and `accept_len` hits a campaign-high **`2.660`** (vs. `2.606`). `hybrid_pareto` is also slightly faster on 200-question GSM8K (`402.1 s` vs. `403.3 s`) while scoring **`100.0%` (50/50)** on 5-shot CoT (vs. `96.0%`).
2. **Nearly Double `w6_uniform`'s Speedup with Less VRAM**:
   `hybrid_pareto` achieves **`1.9×`** the weighted `serve.toml` speedup (`-9.50%` vs. `-5.02%`), `+4.7 tok/s` faster 35K plain decode, and `+16.7 tok/s` faster 35K median MTP-3, while using **`398 MiB` less extra VRAM** (`+1.452` vs. `+1.841 GiB`) because 75.1% of target weights are 4-bit.
3. **Only Recipe Passing All Five Hard Verification Gates Unmodified**:
   Verified end-to-end on GB10: `scripts/build.py --arch sm_121a --verify-sha` + `scripts/check.py: OK`, **`122/122` unit tests PASS** + **`compute-sanitizer --tool memcheck` 0 errors**, **`5/5` unmodified Level 1 invariants PASS**, GSM8K + `e2e-logits` accuracy verified, and 3-pair `serve.toml` / 2-pair `guard.toml` ABBA confirmed with zero prefill regression.
4. **`lowbit_max_m=32` Wins on Both Concurrency and Consistency**:
   Concurrent 4- and 8-sequence MTP-3 executes at `M = 16` and `M = 32`. Raising the cutoff to `32` cuts `round_k3-g4-r4-kv1024` by **`-5.87 ms (-9.9%)`** and `round_k3-g8-r4-kv1024` by **`-3.54 ms (-4.6%)`** at zero VRAM cost. As a bonus, short prefill prompts (`M <= 32`) now share the exact same weights as decode, tightening `test_prefill_vs_decode_kv_consistency` (`short_w8a16`) KL by **`22×`** (`2.24e-3 → 1.03e-4`) while keeping all real prefill chunks (`c64/c1024/c4096`) on untouched FP8 Tensor Cores.
5. **One-Flag Switching & Bit-Exact Baseline Rollback**:
   [`scripts/gen.py`](../../scripts/gen.py) preserves full recipe switchability — `--compression-recipe w6_uniform` selects the ultra-conservative 6-bit tier, while `--compression-recipe none` emits a manifest **100% JSON-identical to `master`**:
   ```bash
   # Default Pareto champion (hybrid_pareto, lowbit_max_m=32, lm_head_int6=1)
   python scripts/gen.py --arch sm_121a --profile serve --checkpoint /path/to/Ling-3.0-flash-fp4 --write-kern-toml

   # Ultra-conservative 6-bit tier or exact pure-FP8 baseline rollback
   python scripts/gen.py --arch sm_121a --profile serve --checkpoint /path/to/Ling-3.0-flash-fp4 --compression-recipe w6_uniform
   python scripts/gen.py --arch sm_121a --profile serve --checkpoint /path/to/Ling-3.0-flash-fp4 --compression-recipe none
   ```

---

## 7. Next Bottleneck After Weight Compression

With FP8 linear layers cut by `32%–35%` and Target `lm_head` cut by `30%`, **MXFP4 routed MoE now accounts for `50.4%` of weighted `workloads/serve.toml`** (`13.43 ms / 47.3%` of `round_k3`), followed by Draft `lm_head_int4_argmax` (`9.5%`, `2.71 ms`). Because MXFP4 experts already carry `3.787 bit/wt` of entropy, static weight compression has largely exhausted its bandwidth leverage on GB10. Further MTP-3 decode gains will need to come from algorithmic and speculative-decoding techniques — such as draft-side expert pruning, cross-step MoE weight reuse across draft tokens, or wider speculative trees — rather than pushing static weights below 4 bits.
