# GB10 Hardware Roofline, Workstation Workload Design, and Operator SOL Analysis

This document establishes the physical performance ceilings of **NVIDIA DGX Spark (GB10, `sm_121a`)** for `Ling-3.0-flash-fp4`, explains how the serving profile (`model.toml`) and benchmark sweeps (`workloads/serve.toml`, `workloads/guard.toml`) are structured around those ceilings, and evaluates each operator family in `kern-ling3-flash` against locally calibrated Speed-of-Light (SOL) limits.

**At a Glance**
- **Hardware Reality**: GB10 sustains `229.98 GB/s` cold DRAM read (`84.2%` of its `273 GB/s` datasheet peak), `92.10 TFLOPS` BF16, and `195.42 TFLOPS` FP8 at `2,450 MHz` TDP (`0.816×` boost), creating a steep `400–850 FLOP/B` roofline ridge and a sharp `24 MiB` L2 cache cliff.
- **Workstation Profile**: `model.toml` (`max_seqs=8`, `max_chunk=4096`, `max_context=131072`) keeps prefill activations (`20.0 MiB`) inside the `24 MiB` L2 cache while supporting 4 concurrent 128K-context sessions (`512K` KV pool) plus 19 persistent KDA prefix snapshots in `~72.6 GiB` (leaving `~49 GiB` free on `121.7 GiB` usable unified memory).
- **SOL Convergence**: All Top-10 operators (`83.6%` of `workloads/serve.toml`) operate at `92–108%+` of calibrated GB10 DRAM bandwidth in decode/verify and `82.5–100%+` of practical SOL in `c4096` prefill.

---

## 1. NVIDIA GB10 Hardware Ceilings: Datasheet vs. Calibrated Practical Limits

All practical measurements were captured on the target DGX Spark node (NVIDIA GB10, Compute Capability `12.1` / `sm_121a`, Driver `620.70.06`, CUDA `13.5`, 20-core Grace ARM CPU, `128 GiB` installed / `121.7 GiB` usable unified LPDDR5X memory) after thermal pre-warming.

### 1.1 Architecture & Sustained Thermal Clock

| Parameter | Datasheet / Architecture | Locally Calibrated Value | Optimization Implication |
|---|---:|---:|---|
| Streaming Multiprocessors | 48 SMs (6,144 CUDA cores) | 48 SMs | Small SM count; grids $< 48$ CTAs under-occupy the GPU |
| Tensor Core ISA | 5th-gen Blackwell (`sm_121a`) | Warp-level `mma.sync` only | No SM100 `tcgen05`, TMEM, or 2-SM cooperative CTAs |
| Max Shared Memory / CTA | 99 KiB (`101 KB`) | 99 KiB (`101 KB`) | Caps multistage MMA tile depth |
| L2 Cache Capacity | 24 MiB (`25,165,824 B`) | 24 MiB | Sharp bandwidth cliff once working set exceeds ~24 MiB |
| Unified Memory Capacity | 128 GiB LPDDR5X-8533 (256-bit) | 121.7 GiB usable (`124,608 MiB`) | Fits 124B MXFP4 weights on one node; budget must leave OS headroom |
| SM Clock (Boost / Idle / TDP) | — | `3,003` / `2,411` / **`2,450.0 MHz`** | Sustained `cublasLt` burn throttles to **`0.816×`** boost (`75.2 W`, `73.3 °C`) |
| Launch Overhead (Eager / Graph) | — | **`1.774 µs`** / **`0.437 µs`** | CUDA Graph cuts per-op dispatch overhead by `4.06×` |
| Indirect Gather (L2 / DRAM) | — | `34.61 Gops/s` / `3.64 Gops/s` (`14.6 GB/s`) | Uncoalesced DRAM gathers collapse to `6.3%` of read bandwidth |

### 1.2 Memory Hierarchy Bandwidth

| Level / Access Pattern | Datasheet Peak | Calibrated Practical Ceiling (`p50`) | Relative to Datasheet / Notes |
|---|---:|---:|---|
| Unified LPDDR5X — Cold Read (`100R / 0W`) | `273 GB/s` | **`229.98 GB/s`** (`p90: 231.97`) | `84.2%` |
| Unified LPDDR5X — Copy (`50R / 50W`) | `273 GB/s` | **`215.52 GB/s`** | `78.9%` |
| Unified LPDDR5X — Read-Heavy (`80R / 20W`) | `273 GB/s` | **`210.03 GB/s`** | `76.9%` |
| Unified LPDDR5X — Write (`0R / 100W` memset / store) | `273 GB/s` | **`198.84`** / `196.09 GB/s` | `72.8%` |
| L2 Cache Warm Read (`1` / `4` / `16 MiB`) | — | **`1,927` / `1,893` / `1,891 GB/s`** | `8.2×` cold DRAM |
| L2 Spillover (`64` / `256` / `512 MiB` warm read) | — | `924.9` / `242.8` / `240.1 GB/s` | Drops to DRAM past 24 MiB |
| Host-Device Copy Engine (`nvbandwidth` H2D / D2H) | — | `58.89` / `58.73 GB/s` | Unified memory still pays CE overhead |

### 1.3 Compute Throughput & Arithmetic Intensity Ridge Points

On consumer/workstation Blackwell (`sm_120`/`sm_121`), dense Tensor Core rates per SM per cycle are `1,024 FLOP` for BF16/FP16 with FP32 accumulation, `2,048 OP` for FP8 (FP32 acc) and INT8 (INT32 acc), and `4,096 FLOP` for dense FP4 (`8,192` with 2:4 sparsity).

| Precision | Architectural Peak @ Boost (`3.003 GHz`) | Architectural Peak @ TDP (`2.450 GHz`) | Locally Calibrated GEMM Ceiling | Ridge Point vs. `229.98 GB/s` |
|---|---:|---:|---:|---:|
| **FP32 CUDA** | `36.9 TFLOPS` | `30.1 TFLOPS` *(datasheet: `31`)* | — | — |
| **BF16 (FP32 acc, dense)** | `147.6 TFLOPS` | `120.4 TFLOPS` | **`92.10 TFLOPS`** (`cutlass`, `8192×4096×4096`) | **`400 FLOP/B`** |
| **FP16 (FP32 acc, dense)** | `147.6 TFLOPS` | `120.4 TFLOPS` | **`92.64 TFLOPS`** (`cublasLt`, `8192×4096×4096`) | **`403 FLOP/B`** |
| **FP8 (FP32 acc, dense)** | `295.2 TFLOPS` | `240.8 TFLOPS` | **`195.42 TFLOPS`** (`cublasLt`, `8192×4096×4096`) | **`850 FLOP/B`** |
| **INT8 (`s8×s8`/`u8×s8`, dense)** | `295.2 TOPS` | `240.8 TOPS` | **`242.6 TOPS`** raw boost (`~198 TOPS` sustained TDP) | **`~861 OP/B`** |
| **FP4 (dense / 2:4 sparse)** | `590.4 TFLOPS` *(dense)* | `481.7 TFLOPS` *(datasheet: `~500` / `1,000` sparse)* | — | **`~2,095 FLOP/B`** *(dense)* |

**Small-$M$ GEMM Scaling (`N = K = 4096`, locally calibrated)**:

| $M$ | `16` | `32` | `64` | `128` | `256` | `512` | `2048` | `8192` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **BF16 (`cutlass`, TFLOPS)** | `2.85` | `5.06` | `10.73` | `18.75` | `35.50` | `57.86` | `83.66` | **`92.10`** |
| **FP8 (`cublasLt`, TFLOPS)** | `3.81` | `7.28` | `14.10` | `27.83` | `55.28` | `103.11` | `168.73` | **`195.42`** |

### 1.4 Roofline Diagnosis for `Ling-3.0-flash-fp4` on GB10

`Ling-3.0-flash-fp4` is a 124B-total / 5.1B-active hybrid MoE (`42` layers: `35` KDA linear-attention + `7` MLA layers; `512` MXFP4 routed experts with `top_k = 8` + `1` FP8 shared expert; `1` NEXTN MTP layer; `hidden = 2560`, `vocab = 157,184`). Computing the exact arithmetic intensity (`AI = FLOPs / DRAM Bytes`) of each operator family partitions the model cleanly across GB10's `400–850 FLOP/B` ridges:

1. **DRAM-Bandwidth-Bound Regime (`AI < 400 FLOP/B`)**:
   - **All decode and MTP-3 verification steps (`M = 1..32`)**: `AI = 2–64 FLOP/B`, more than `6×` below the BF16 ridge. Performance is determined strictly by weight/state volume and proximity to `230 GB/s` DRAM read (`215.5 GB/s` 50R/50W).
   - **All MXFP4 routed MoE layers — including `M = 4096` prefill (`AI = 171–200 FLOP/B`)**: At `M = 4096` with `top_k = 8` across `512` experts, each expert averages only `M_eff = 4096 × 8 / 512 = 64` tokens. With MXFP4 weights costing `17/32 = 0.53125 B/elem`:
     - `gate_up` (`N=1536, K=2560`): `2 × 64 × 1536 × 2560 = 503.3 MFLOP` over `2.089 MB W + 0.328 MB X + 0.098 MB Y = 2.515 MB` → **`AI = 200 FLOP/B`** (`241 FLOP/B` weight-only).
     - `down` (`N=2560, K=768`): `2 × 64 × 2560 × 768 = 251.7 MFLOP` over `1.044 MB W + 0.098 MB X + 0.328 MB Y = 1.470 MB` → **`AI = 171 FLOP/B`** (`241 FLOP/B` weight-only).
     - **Why W4A16 (and not W4A4 `FP4 × FP4`)**: First, `Ling-3.0-flash-fp4` is a weight-only MXFP4 checkpoint whose activations remain BF16 (or dynamic FP8 in W4A8 backends such as SGLang/Humming); quantizing SwiGLU/MoE activations down to 4-bit FP4 (1 mantissa bit) without QAT causes severe accuracy degradation. Second, on GB10, `171–200 FLOP/B` is already well below the **`400 FLOP/B` BF16 W4A16 ridge** (and far below FP8's `850 FLOP/B` and dense FP4's `2,095 FLOP/B` ridges). Because MoE is strictly DRAM-bandwidth-bound across `M = 1..4096`, W4A8 or W4A4 Tensor Cores cannot beat W4A16's `230 GB/s` memory wall — while W4A16 avoids activation quantization error and extra quantization kernels.
   - **KDA WY Chunk-64 Prefill (`kda_recurrent_prefill` at `T = 4096`, `AI = 125 FLOP/B`)**: Across `64` chunks (`BT = 64`) and `H = 32` heads (`D = 128`), the 8 BF16 Tensor Core GEMMs per chunk (`A_kk`, `A_qk`, `W`, `U`, `W@S`, `Q@S`, `A_qk@V`, `V^T@K`) perform `23.62 GFLOP/layer` over `189.5 MB/layer` of DRAM I/O (`167.8 MB` `qkvfg` + `2.3 MB` `b`/state read + `19.4 MB` state/FP8 output write, ~90R/10W) → **`AI = 125 FLOP/B`**. Because the recurrent state `S[128, 128]` marches sequentially across chunks per head, the kernel launches `grid = [32, 1, 1]` (**`32/48 = 66.7%` of GB10 SMs**), making it **DRAM-bandwidth and 32-head occupancy bound**.

2. **Compute-Bound Regime at Large Prefill Chunks (`M = 1024..4096`)**:
   - **Dense FP8 projections (`AI = 1,762–1,859 FLOP/B` at `M = 4096`)**: For KDA `qkvfg` (`fp8_mm_20480x2560`), `2 × 4096 × 20480 × 2560 = 429.50 GFLOP` over `52.43 MB` FP8 weight + `10.81 MB` FP8 activation + `167.77 MB` BF16 output = `231.02 MB` → **`AI = 1,859 FLOP/B`** (`2.2×` above the `850 FLOP/B` FP8 ridge). Similarly, `fp8_mm_2560x4096_kda` executes `85.90 GFLOP / 48.76 MB` → **`AI = 1,762 FLOP/B`**.
   - **Long-context causal MLA prefill (`mla_prefill_unabs` at `Q = 4096`, `AI = 3,800–4,365 OP/B`)**: At `KV_past = 16,384` / `32,768`, each MLA layer computes `75.5M` / `142.6M` causal `(Q, K)` pairs across `H = 32` heads (`D_k = 192`, `D_v = 128`) plus the fused `kv_b` decompression projection (`[KV_tot, 512] × [512, 8192]`), totaling **`1.72 TOP`** / **`3.23 TOP` per layer**. Even counting both the write and read of the materialized INT8 K/V scratch (`452 MB` / `740 MB` total DRAM traffic per layer; `106–117 MB` ideal external I/O), arithmetic intensity reaches **`3,800–4,365 OP/B`** (`16,200–27,600 OP/B` ideal) — more than **`4.4×` above GB10's `~861 OP/B` sustained INT8 ridge**.

---

## 2. GB10 Workstation Profile & Workload Design

### 2.1 Serving Profile (`model.toml` `[profiles.serve]`)

`model.toml` defines the static manifest bounds compiled into `serve.json` (which determine static workspace size and legal runtime shapes), while `kern-serve` CLI flags choose runtime concurrency and cache pool sizes within those bounds without regenerating the manifest.

Targeting **single-node personal workstation and local Coding Agent workflows** (one primary interactive session, 2–4 occasional concurrent subagents, repository/reasoning contexts up to 128K, and multi-session prefix reuse), the serving profile is configured as:

| Parameter | Value (`model.toml`) | Physical Rationale |
|---|---:|---|
| `max_seqs` | **`8`** | Covers 1 primary session + up to 7 concurrent subagents within GB10's `230 GB/s` interactive bandwidth envelope without allocating extra high-batch CUDA Graph buckets or idle sequence buffers. |
| `max_chunk` | **`4096`** | Sits inside GB10's **24 MiB L2 sweet spot** (`h_norm [4096, 2560] = 20.0 MiB <= 24 MiB`): amortizes 40-layer MXFP4 MoE weight scans over 4K tokens while staying clear of the **`8192` L2 thrashing cliff**. |
| `max_context` | **`131072`** | Matches `Ling-3.0-flash`'s native 128K context window without YaRN, covering full repository prompts and long chain-of-thought generations. All MLA/MTP `max_blocks` are dynamic. |

**Why `max_chunk = 4096` (and not `2048` or `8192`) on GB10**:
- At `chunk = 2048`, a 32K prompt requires `16` passes through the 40 MXFP4 MoE layers instead of `8`, doubling DRAM weight-read traffic.
- At `chunk = 8192`, `h_norm [8192, 2560]` grows to **`40.0 MiB > 24 MiB` L2** and `moe_inter [8192, 8, 768]` reaches **`96.0 MiB`**. CUPTI profiling on the identical final 8,192 tokens (`KV 24,576 -> 32,768`) of a 32K prompt confirms that `chunk = 8192` causes activation scatter/gather traffic in MoE (`+117.4 ms / 8K`) and CUTLASS FP8 GEMMs (`+138.1 ms / 8K`) to thrash L2 and spill to LPDDR5X, adding `+289 ms` per 8K tokens (`+1.13 s` over 32K tokens) relative to `chunk = 4096`.

### 2.2 Recommended Runtime Flags & Exact Memory Ledger

Recommended workstation launch configuration:
```bash
kern-serve --manifest artifacts/manifests/sm_121a/serve.json \
  --kernels artifacts/kernels/sm_121a --weights <path/to/Ling-3.0-flash-fp4> \
  --max-seqs 4 --seq-slots 24 --capacity 524288 --rows 4
```

At admission, `kern-serve` reserves worst-case `prompt + max_tokens` KV pages per active sequence. Because local agent clients frequently omit an explicit `max_tokens` cap (defaulting to `max_context = 128K`), setting `--capacity 524288` (`4 × 128K`) ensures 4 concurrent 128K-context sessions always admit simultaneously without queueing, at a cost of only `2.63 GiB` thanks to FP8 MLA KV compression (`5,376 B/tok` across 7 target + 1 MTP layers).

| Memory Component (Exact Audit from `serve.json`) | Size | Notes |
|---|---:|---|
| Retained weights (`carry` `61.828 GiB` + `weight` `3.516 GiB`) | **`65.34 GiB`** | Load-time `derive` repacks MXFP4 MoE in-place (`+0%` VRAM) and derives INT8 + INT4 `lm_head` (`582.2 MiB`) before freeing raw `source` (`62.01 GiB`), yielding a **net `-185.3 MiB` reduction** vs. disk checkpoint |
| Static workspace (`max_chunk=4096, max_seqs=8, max_context=128K`) | **`1.34 GiB`** | Compact chunked scratch; no dense BF16 `kv_decomp` buffer needed with fused INT8 MLA prefill |
| KDA recurrent state slots (`--seq-slots 24` -> `25` physical slots) | **`1.77 GiB`** | `72.46 MiB/slot`; after 2 internal reserved slots + 4 active slots, retains **19 persistent prefix snapshots** |
| FP8 MLA KV cache pool (`--capacity 524288`) | **`2.63 GiB`** | `524,288 × 5,376 B/tok` (`672 B/tok/layer × 8` MLA layers) |
| CUDA Context, CUDA Graph & runtime overhead | **`~1.50 GiB`** | Single unified graph per bucket, no PyTorch caching allocator fragmentation |
| **Total Resident Unified Memory** | **`~72.6 GiB`** | Leaves **`~49 GiB`** free on `121.7 GiB` usable DGX Spark memory for OS, IDE, compiler, and local tools |

### 2.3 Workload Design (`workloads/serve.toml` & `workloads/guard.toml`)

Because `kern bench` aggregates scenario medians via an **arithmetic weighted sum** ($\sum w_i t_i$), raw latencies span a `30–60×` range (`~20 ms` single-user decode vs. `~650 ms` long-context prefill). Assigning uniform weights would allow prefill to drown interactive decode. Weights are therefore calibrated inversely to latency scale across **24 primary points** (`workloads/serve.toml`) plus **8 boundary guard points** (`workloads/guard.toml`):

| Workload Bucket (`workloads/serve.toml`) | Shape Grid (Points) | Weight | Weighted Latency | Share of Total |
|---|---|---:|---:|---:|
| **Interactive Decode & MTP-3** | `g ∈ {1,2}`, `r ∈ {1,4}`, `kv ∈ {1K,8K,32K}` (12 pts) | `18` | `6,642.7 ms` | **`58.9%`** |
| **Multi-Subagent Concurrency** | `g ∈ {4,8}`, `r ∈ {1,4}`, `kv ∈ {1K,8K}` (8 pts) | `7` | `2,876.8 ms` | **`25.5%`** |
| **Short & Long-Context Prefill** | `g = 1`, `chunk ∈ {1024,4096}`, `kv ∈ {0,16K}` (4 pts) | `1` | `1,764.2 ms` | **`15.6%`** |
| **Total `workloads/serve.toml`** | **24 primary scenarios** | — | **`11,283.6 ms`** | **`100.0%`** |
| **Total `workloads/guard.toml`** | **8 guard scenarios** (`r=2`, `kv=64K`, `g=8`, `c=64`, `c=4096@32K`) | `1` | **`1,741.9 ms`** | — |

This balance keeps single/dual-session interactive responsiveness as the dominant objective (`58.9%`) while maintaining direct visibility into light multi-subagent concurrency (`25.5%`) and long-context prefill (`15.6%`), with `workloads/guard.toml` covering boundary shapes (`rows=2`, `64K` decode, `64`-token prefix-hit tails, and `4096`-token chunks at `32K` KV).

---

## 3. Operator SOL Evaluation

All operator timings below are measured on `master@026d0d1` (`serve.json` verified under `kern verify`, 61/61 unit tests, `compute-sanitizer memcheck/synccheck`, 5/5 invariants, and `e2e-logits` `mean KL = 1.97e-3 <= 2.00e-3`) and scored directly against the locally calibrated GB10 ceilings from Section 1 (`229.98 GB/s` cold read, `215.52 GB/s` 50R/50W, `210.03 GB/s` 80R/20W, `92.10 TFLOPS` BF16, `195.42 TFLOPS` FP8, `~198 TOPS` sustained INT8).

### 3.1 Operator-by-Operator SOL Table Against Calibrated GB10 Ceilings

| Operator Family | Scenario (`M` / `KV`, calls) | Measured Time | Bound Regime | Effective Rate | Calibrated Ceiling | **% Practical SOL** | Status |
|---|---|---:|---|---:|---:|---:|---|
| **FP8 Linear (`20480×2560`, KDA)** | `decode g1 r1` (`M=1`, 35×) | `7.40 ms` | DRAM Read | `248.4 GB/s` | `230.0 GB/s` | **`108.0%`** *(L2-warm)* | **At SOL** |
| **FP8 Linear (`20480×2560`, KDA)** | `round_k3 g1 r4` (`M=4`, 35×) | `7.39 ms` | DRAM Read | `249.3 GB/s` | `230.0 GB/s` | **`108.4%`** *(L2-warm)* | **At SOL** |
| **FP8 Linear (`20480×2560`, KDA)** | `prefill c4096` (`M=4096`, 35×) | `93.28 ms` | FP8 Compute | `161.2 TF` | `195.4 TF` | **`82.5%`** *(block-128)* | **At SOL** |
| **FP8 Linear (`2560×4096`, Attn O)** | `round_k3 g1 r4` (`M=4`, 42×) | `1.98 ms` | DRAM Read | `224.2 GB/s` | `230.0 GB/s` | **`97.5%`** | **At SOL** |
| **FP8 Linear (`2560×4096`, KDA O)** | `prefill c4096` (`M=4096`, 35×) | `18.36 ms` | FP8 Compute | `163.8 TF` | `195.4 TF` | **`83.8%`** *(block-128)* | **At SOL** |
| **MXFP4 MoE Gate/Up+SwiGLU** | `decode g1 r1` (`M=1`, 40×) | `3.17 ms` | DRAM Read | `212.1 GB/s` | `230.0 GB/s` | **`92.2%`** | **At SOL** |
| **MXFP4 MoE Down** | `decode g1 r1` (`M=1`, 40×) | `1.48 ms` | DRAM Read | `228.0 GB/s` | `230.0 GB/s` | **`99.1%`** | **At SOL** |
| **MXFP4 MoE Gate/Up+SwiGLU** | `prefill c4096 kv0` (`M=4096`, 40×) | `187.51 ms` | DRAM Read | `229–243 GB/s`\* | `230.0 GB/s` | **`~100%`** | **At SOL** |
| **MXFP4 MoE Down** | `prefill c4096 kv0` (`M=4096`, 40×) | `116.13 ms` | DRAM Read | `225–259 GB/s`\* | `230.0 GB/s` | **`~98–105%`** | **At SOL** |
| **Target LM Head (Per-row INT8)** | `decode` (`M=1`) / `round_k3` (`M=4`) | `1.74 / 1.77 ms` | DRAM Read | `232.2 / 229.7 GB/s` | `230.0 GB/s` | **`101.0 / 99.9%`** | **At SOL** |
| **Draft LM Head (G128 INT4+Argmax)** | `round_k3 g1 r4` (`M=1`, 3×) | `2.70 ms` (`0.90/call`) | DRAM Read | `230.9 GB/s` | `230.0 GB/s` | **`100.4%`** | **At SOL** |
| **KDA Recurrent Decode / Verify** | `g1 r1` / `g1 r4` / `g8 r4` (35×) | `0.52 / 0.67 / 5.15 ms` | DRAM 50R/50W | `281 / 220 / 228 GB/s` | `215.5 GB/s` | **`102–130%`** *(g1 L2; g8 `106%`)* | **At SOL** |
| **KDA WY Prefill (Fused FP8 Out)** | `prefill c4096` (`M=4096`, 35×) | `42.49 ms` | DRAM + 32-CTA | `156.1 GB/s` (`19.5 TF`) | `~220 GB/s` (48 SM) | **`~71%`** full-GPU *(`66.7%` SMs)* | **32-head cap** |
| **Fused MoE Combine + RMSNorm + FP8** | `prefill c4096` (`M=4096`, 39×) | `41.13 ms` | DRAM 80R/20W | `248.9 GB/s` | `210.0 GB/s` | **`118.5%`** *(L2-warm)* | **At SOL** |
| **Fused Residual Add + RMSNorm + FP8** | `prefill c4096` (`M=4096`, 42×) | `16.44 ms` | DRAM 50R/50W | `242.2 GB/s` | `215.5 GB/s` | **`112.4%`** *(L2-warm)* | **At SOL** |
| **MLA Prefill Unabsorbed (INT8/BF16)** | `c4096 kv16K` / `kv32K` (7×) | `103.9 / 196.0 ms` | Mixed INT8+BF16 TC | **`104.3 TOPS`** attn (`115.2` incl. `kv_b`) | `~170 ms` floor @ 32K | **`~87%`** | **Near SOL** |
| **MLA Split-KV Decode (Paged FP8)** | `round_k3` `kv=32K` / `64K` (7×) | `0.94 / 1.75 ms` | Paged DRAM Read | `163.6 / 176.2 GB/s` | `230.0 GB/s` | **`71.2 / 76.6%`** | **Paged-limited** |

*\*Note on MXFP4 MoE bandwidth: In `kern bench`, real router weights produce mild expert clustering across tokens, pushing apparent bandwidth above `230 GB/s` when assuming uniform routing; in isolated uniform-routing microbenchmarks, the slab-repacked TMA W4A16 MXFP4 kernels sustain **`225–242 GB/s` (`98–105%` DRAM read SOL)** across `M = 1..4096`.*

### 3.2 Convergence Assessment & Remaining Physical Headroom

1. **Every Top-10 operator in `workloads/serve.toml` is at practical GB10 SOL**:
   - The top 10 ops account for **`83.6%`** of total weighted latency (`moe_gate_up_swiglu` `29.8%`, `fp8_mm_20480x2560` `20.0%`, `moe_down` `15.7%`, `fp8_mm_2560x4096` `5.2%`, `lm_head_int4_argmax` `3.3%`, `lm_head_int8_tokens` `2.2%`, `lm_head_int8_seqs` `2.1%`, `fp8_sh_gu_swiglu` `2.0%`, `kda_verify_step` `1.8%`, `kda_decode_step` `1.6%`). Every one runs at **`92–108%+` of calibrated GB10 DRAM bandwidth** in decode/verify and **`82.5–100%+` of practical SOL** in `c4096` prefill.
   - Neither `mla_prefill_unabs` nor `kda_recurrent_prefill` appears in the Top-10 operators of `workloads/serve.toml`.
2. **Physical ceilings of the four sub-90% entries**:
   - **Block-128 FP8 GEMMs at `c4096` (`82.5–83.8%` of dense FP8 SOL)**: `195.42 TFLOPS` is cuBLASLt's tensor-wise FP8 ceiling without block-128 scale-factor accumulation; sustaining `161–164 TFLOPS` with per-128-K scaling matches the practical `sm_120`/`sm_121` block-scaled FP8 ceiling.
   - **`kda_recurrent_prefill` (`~71%` of full-GPU 90R/10W DRAM BW on `66.7%` of SMs)**: With `H = 32` independent heads and sequential inter-chunk state updates (`S[128, 128]`), `grid = [32, 1, 1]` occupies `32` of GB10's `48` SMs (`66.7%`). Achieving `156.1 GB/s` across `35` layers (`42.49 ms` vs. `30.2 ms` full-GPU 48-SM memcpy floor) while interleaving 8 BF16 MMA phases, FP32 triangular solves, conv1d, gated RMSNorm, and bit-exact FP8 epilogue quantization saturates all 32 active SMs.
   - **`mla_prefill_unabs` (`~87%` combined mixed-precision SOL)**: At `c4096-kv32768`, `196.0 ms` covers all 7 layers of `mla_q_rope_unabs`, `mla_kv_gather_dequant`, fused BF16 `kv_b` projection + INT8 quantization (`2.16 TFLOP` BF16 = `23.5 ms` floor), causal `QK_rope` (`4.09 TFLOP` BF16 = `44.4 ms` floor), causal INT8 `QK_nope + PV` (`16.36 TOP` INT8 = `~83.7 ms` floor @ sustained TDP), plus online softmax, `uint8` `P` quantization, and 2-chunk O-accumulator rescaling (`~18 ms`), leaving only `~13%` scheduling and epilogue overhead.
   - **`mla_attn_split_r4` (`71–77%` sequential read SOL, `0.94 ms` at 32K / `1.75 ms` at 64K)**: Paged FP8 KV entries are `672 B/tok` across 16-token blocks (`10.5 KiB/block`) with non-contiguous page-table indirection and split-KV reduction. At `< 3%` of `round_k3` latency at 32K, remaining headroom is `< 0.2 ms/round`.
3. **Architectural takeaway**: Single-kernel optimization on GB10 is **asymptotically converged**. Further end-to-end gains come primarily from **runtime-level capabilities** (periodic KDA prefix checkpointing and multi-stream graph overlap for Shared + Routed MoE), analyzed in [sglang_comparison.md](sglang_comparison.md).
