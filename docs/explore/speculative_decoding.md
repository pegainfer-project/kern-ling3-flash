# Advanced Speculative Decoding Exploration on NVIDIA GB10 (`Ling-3.0-flash-fp4`)

This report documents our first-principles exploration of advanced speculative decoding for `Ling-3.0-flash-fp4` on **NVIDIA DGX Spark (GB10, `sm_121a`)**. Starting from the bandwidth-saturated `master@7ec781b` baseline, we analyze the physical boundary imposed by 512-expert fine-grained MoE on speculative tree width, explain why we lock a same-budget `M = 4` dynamic tree with Exact-Match verification while ruling out wider trees and host-driven early-stop bucketing, detail four parallel engineering tracks, and present end-to-end multi-temperature benchmarks and full verification gate results.

> **At a Glance**
> - **Final Design**: **Same-budget `M = 4` Dynamic Speculative Tree** (pure `T = 1` path-probability $\prod p_i$ tree construction + Exact-Match tree verification) paired with **native `kern 0.5.0` schema v7 2-lane CUDA Graph overlap**. Encapsulated entirely inside the existing `round_k3` (`rows = 4`) single unified CUDA Graph with **zero weight-precision loss**, **100% mathematically lossless sampling across all temperatures**, and **zero `kern` runtime binary modifications**.
> - **Simultaneous Numerator (`AL`) and Denominator (`T_round`) Gains (Head-to-Head on GB10, BS=1)**:
>   - **32K/2K Long-Context Greedy (`T = 0.0`)**: `86.11 → 91.71 tok/s` (**`+6.50%`**, all 3 runs breaking `90–93.6 tok/s`; `AL 2.966 → 3.140`, `T_round 34.44 → 34.24 ms`).
>   - **5-Shot GSM8K CoT (`T = 0.6`, `Q0–Q49`)**: `82.35 → 84.77 tok/s` (**`+2.94%`** overall; **`+3.73%`** on regular `<1,500`-token CoT `42/50`; **`45/50` questions faster**; P50 request latency **`5.03 → 4.80 s` / `-4.6%`**; `AL 2.723 → 2.758`, `T_round 33.06 → 32.54 ms`).
>   - **Open Generation (`T = 0.8`, 10 diverse prompts)**: `72.27 → 76.91 tok/s` (**`+6.42%`**, `9/10` faster; **pure non-thinking open prose `+9.80%`**, `67.04 → 73.61 tok/s`, peaking at **`+16.34%`** on long-form Chinese essay; `T_round 31.77 → 31.10 ms`).
>   - **High-Entropy Full-Vocab Open Generation (`T = 1.0`, 10 diverse prompts)**: `65.20 → 69.24 tok/s` (**`+6.20%`**, **`10/10` prompts faster**; `AL 2.215 → 2.347`).
> - **Zero Quality Drift & Full Gate Pass**: Thermally-prewarmed ABBA `kern bench` *reduces* raw latency before counting any `AL` gain (`workloads/serve.toml` **`-0.44%` p50 / `-0.61%` p10**, `21/24` faster; `workloads/guard.toml` **`-0.23%`**, **`8/8` faster**). `46,449`-position `e2e-logits` **`mean KL = 1.97e-3`** (**`0.000000` KL delta vs. `master`**), **`66/66` unit tests** (0 bit diffs across all 6 tree topologies and 16-token page boundaries), `compute-sanitizer` `memcheck` & `synccheck` **0 errors**, **`5/5` Level 1 invariants**, and **100% Same-Seed Golden Equivalence** (`code` 468/468 chars exact on both `T = 0.0` and `T = 0.6`).

---

## 1. First-Principles Motivation: Breaking Past the Saturated Linear MTP-3 Ceiling

On `master@7ec781b`, single-operator kernels on GB10 (48 SMs, 24 MiB L2, **`229.98 GB/s`** calibrated cold unified LPDDR5X read) have already reached hardware Speed-of-Light (see [gb10_roofline.md](../gb10_roofline.md) and [sglang_comparison.md](../sglang_comparison.md)):
- **Model Skeleton & Hardware Ceiling**: `Ling-3.0-flash-fp4` uses a 42-layer hybrid backbone (`35` KDA linear-attention + `7` Gated MLA layers, with `40` routed MXFP4 MoE layers of `512` experts `TopK = 8` + `1` FP8 shared expert) plus `1` NEXTN MTP draft layer. All Top-10 operators (`83.6%` of the `workloads/serve.toml` serving benchmark) already run at **`92%–108%` SOL** (values above 100% come from L2 locality).
- **Linear MTP-3 `round_k3` Breakdown**: Each round verifies `M = 4` tokens (1 confirmed anchor + 3 linear draft tokens) inside **one unified CUDA Graph**. In 5-shot GSM8K (`T = 0.6`) `nsys` traces, a single **`32.97 ms`** round breaks down into three blocks:
  - **Draft (3 sequential MTP steps)**: **`3.94 ms` (`11.9%`)**, of which 3 fused INT4 draft `lm_head` calls take `2.71 ms`;
  - **Target 40-Layer MXFP4 Routed MoE**: **`13.08 ms` (`39.7%`)**, the single largest latency component;
  - **Target Non-MoE Verify (FP8/BF16 linears, INT8 `lm_head`, KDA/MLA, sampling)**: **`~15.95 ms` (`48.4%`)**.

End-to-end speculative decoding throughput is governed by a simple ratio:

$$\text{TPS} = \frac{\text{Mean Acceptance Length (AL)}}{T_{\text{round}} = T_{\text{draft}} + T_{\text{verify}}}$$

Without altering weight precision, linear MTP-3 hits two physical walls:

1. **Linear-Chain Fragility Under Stochastic Sampling**: Under greedy decoding (`T = 0.0`, 32K/2K), both draft and target pick argmax, sustaining `AL = 2.97` (`86.1 tok/s`). Once real sampling begins, even a perfectly calibrated draft model caps single-step linear acceptance at the Top-1 probability $p(x_1)$; a single miss at step 1 discards steps 2 and 3 entirely. Measured `AL` drops to **`2.723`** on GSM8K (`T = 0.6`, `82.3 tok/s`), **`2.296`** on `T = 0.8` open generation (`67.0 tok/s` on open prose, `57.0 tok/s` on Chinese essay), and **`2.215`** on `T = 1.0` full-vocab sampling (`65.2 tok/s`).
2. **The `E = 512` Fine-Grained MoE Expert-Union Wall**: Classical tree speculation (Medusa, EAGLE-2, Sequoia) boosts `AL` by scaling verification width to $M \in \{8, 16, 32, 64\}$, which is nearly free on dense models where weights are streamed once. On `Ling-3.0-flash-fp4` (`40` routed MoE layers, `512` experts, `TopK = 8`), each extra verified token activates fresh experts; **every additional unique active expert costs `125.34 MB` across 40 layers (`0.545 ms @ 230 GB/s`)**. Expanding $M$ causes $T_{\text{round}}$ to surge faster than `AL` can grow.

Our exploration therefore enforced three strict architectural constraints:
1. **Zero weight-precision loss and 100% lossless distribution across all temperatures**: exact target distribution preserved for any `(temperature, top_k, top_p, min_p)`.
2. **Zero `kern` runtime modifications and 100% transparent `round_k3` ABI**: all tree construction, verification, and commit logic stays inside the existing `round_k3` (`rows = 4`) contract.
3. **Single unified CUDA Graph, zero Host Sync, zero regressions on `prefill` / `decode` / `round`**.

---

## 2. Strategic Design Trade-Offs: Why We Rejected Three Common Paths

Before implementing production kernels, we used first-principles modeling and real-checkpoint telemetry to settle three architectural decisions decisively.

### 2.1 Why Lock `M = 4` Instead of Widening to `M = 5` or `M = 6`?

Using **3,390 real decode steps × 40-layer authentic MoE routing** (Section 3.1), we simulated round-by-round mean acceptance length `AL` and real unique active expert counts `E_active(M)` for `M = 4`, `M = 5` (including the aggressive 3-stage + batched-`M = 2` final-step draft reusing one `0.90 ms` `lm_head`, costing only `+0.16 ms` extra draft time), and `M = 6`:

| Regime | Config | Mean `AL` | 40-Layer `E_active` | Est. `T_round` (ms) | **Net TPS** | vs. `M=4` Dyn Tree |
|---|---|---:|---:|---:|---:|---:|
| **`T=0.6` GSM8K** | `M=4` Linear (baseline) | `2.639` | `23.41` | `32.97` | `80.05` | `-5.59%` |
| | **`M=4` Dynamic Tree (3-stage)** | **`2.772`** | **`22.90`** | **`32.69`** | **`84.79`** | **`Baseline`** |
| | `M=5` Dyn Tree (3-stage + final batch `M=2`) | `2.877` | `26.71` (`+3.81`) | `35.18` | `81.77` | **`-3.56%`** |
| | `M=5` Dyn Tree (4-stage serial depth 4) | `2.886` | `27.02` (`+4.12`) | `36.50` | `79.08` | **`-6.73%`** |
| | `M=6` Dyn Tree (4-stage + batch `M=2`) | `2.929` | `30.45` (`+7.55`) | `38.78` | `75.53` | **`-10.92%`** |
| **`T=0.8` Open** | **`M=4` Dynamic Tree (3-stage)** | **`2.544`** | **`21.33`** | **`31.84`** | **`79.91`** | **`Baseline`** |
| | `M=5` Dyn Tree (3-stage + final batch `M=2`) | `2.632` | `24.59` (`+3.26`) | `34.03` | `77.36` | **`-3.19%`** |
| **`T=1.0` Open** | **`M=4` Dynamic Tree (3-stage)** | **`2.408`** | **`21.37`** | **`31.86`** | **`75.58`** | **`Baseline`** |
| | `M=5` Dyn Tree (3-stage + final batch `M=2`) | `2.494` | `24.59` (`+3.22`) | `34.03` | `73.30` | **`-3.02%`** |
| **`T=0.0` Greedy** | **`M=4` Dynamic Tree (3-stage)** | **`2.868`** | **`22.02`** | **`32.21`** | **`89.05`** | **`Baseline`** |
| | `M=5` Dyn Tree (3-stage + final batch `M=2`) | `3.172` | `25.35` (`+3.33`) | `34.44` | `92.10` | `+3.43%` |

- **`M = 5 / 6` is a decisive NO-GO**: Adding slot 5 lifts stochastic `AL` by only `+0.086` to `+0.105` (`+3.5%–3.8%`), while activating **`+3.22` to `+3.81` extra unique experts/layer** (`+1.8–2.1 ms` MoE DRAM + draft/verify overhead = `+6.8%–7.6%` `T_round`), causing a **`-3.0%` to `-3.6%` net TPS loss** across all stochastic regimes.
- **Locking `M = 4` is the physical sweet spot**: High-confidence steps keep the full `[0]→[1]→[2]→[3]` deep chain, while uncertain steps reallocate high-risk tail slots to Top-2 / Top-3 sibling branches with **zero MoE expansion, zero extra draft steps, and zero graph-shape changes** — plus a free sibling MoE overlap bonus.

### 2.2 Why Exact-Match Tree Verification, and How Multi-Branch Draft → Target → Verify Works?

Comparing the two lossless tree-verification paradigms clarifies the choice:
- **Residual rejection sampling (SpecInfer / Medusa)**: Requires materializing the full draft distribution $q[V]$ to compute the residual $\max(0, p - q)$ upon rejection. Our fused INT4 draft `lm_head` never writes `logits[157184]` or `q[V]` to HBM, so introducing residual buffers would add avoidable $O(V)$ memory traffic.
- **Exact-Match tree verification**: Directly reuses Target `sample_tokens` with zero $q[V]$ or residual buffers.

Taking a **2+1 root fork** `[0] → {[1]=x_1 → [2]=x_2, [3]=x_3}` as a concrete example (`[0]` is the confirmed anchor at position `P`, `[1]` and `[3]` are sibling candidates at `P+1`, and `[2]` extends `[1]` at `P+2`), one round runs in three steps:

1. **How Draft grows multiple branches (from single-branch `argmax` to Top-4 tree building)**:
   - Previously, `lm_head_int4_argmax` emitted only the single Top-1 token per step, restricting Draft to a single chain `[0]→[1]→[2]→[3]`.
   - Upgrading to our **fused Top-4 + online safe-softmax draft `lm_head`** (zero extra weight bandwidth) exposes Top-4 candidates and calibrated probabilities at every stage. The 3-stage builder allocates the 3 draft slots by path probability $\prod p_i$: confident steps stay linear, while uncertain steps reallocate tail slots to sibling candidates under the same parent `[0]` (e.g., `[3] = x_3` alongside `[1] = x_1`, or up to a 3-way fan `[0] → {[1], [2], [3]}`).
2. **How Target generates all 4 slot samples $t_0, t_1, t_2, t_3$ in one forward pass**:
   - The 4 tree nodes are packed into a standard `rows = 4` batch and run once through the 42-layer target model; the only change is **strict ancestor-only visibility so siblings never contaminate each other**:
     - **MLA (7 layers)**: Nodes write to disjoint physical KV slots `P + 0..3`, apply RoPE using logical positions `P + depth[i]` (siblings `[1]` and `[3]` both use `P + 1`), and apply `tree_mask` on the tail `[P, P+3]` (so `[3]` attends to `0..P-1`, `[0]`, and itself, never to `[1]` or `[2]`).
     - **KDA (35 layers)**: Recurrent states step strictly from `parent[i]` (`[1]` and `[3]` both branch independently from `[0]`'s state).
     - **Target sampling**: After layer 41, Target `lm_head` + `sample_tokens` draws one exact target token $t_u \sim p(\cdot \mid \text{path}(u))$ for every node $u \in \{0, 1, 2, 3\}$ under the user's exact `(temperature, top_k, top_p, min_p)` and depth-aligned SplitMix64 RNG seed (`P + 1 + depth[i]`).
3. **How Verify runs Exact-Match on the tree and commits**:
   - Starting at root `cur = 0`, each iteration **emits Target's exact sample $t_{\text{cur}}$**, then scans whether $t_{\text{cur}}$ matches any draft child `v` of `cur` (`parent(v) == cur` and `draft_token[v] == t_cur`). On a match, advance `cur = v` and continue; otherwise stop.
   - Tracing `[0] → {[1]=x_1 → [2]=x_2, [3]=x_3}` gives three outcomes:
     - **Main-branch hit ($t_0 = x_1$)**: Emit $x_1$, move to `[1]`, and check $t_1$ against `[2]=x_2` — emitting `[x_1, x_2, t_2]` (**3 tokens**) if `[2]` hits, or `[x_1, t_1]` (**2 tokens**) otherwise.
     - **Sibling hit ($t_0 = x_3$)**: Top-1 draft $x_1$ missed, but sibling `[3]` matches $t_0$. Emit $x_3$ and jump to `[3]`; because Target already computed the exact next sample $t_3$ conditioned on path `[0]→[3]`, immediately emit $t_3$ as well — yielding **2 tokens `[x_3, t_3]`** where a linear chain would have stalled at 1 token.
     - **Full miss ($t_0 \notin \{x_1, x_3\}$)**: Emit $t_0$ and stop (**1 token**).
   - Finally, `win_path` (e.g., `[0, 3]` on a sibling hit) guides MLA KV compaction into contiguous slots and KDA commit replay, discarding all unselected branches.

**Losslessness and Greedy (`T = 0.0`) Gains**: Because the draft tree is fixed before target sampling, it is statistically independent of $t_u$; every emitted token is strictly Target's exact sample $t_u \sim p(\cdot \mid \text{path}(u))$, and matching a child merely reuses an already-computed next-step sample $t_v$. Under stochastic sampling, single-step hit probability rises from $p(x_1)$ to $\sum_{j=1}^m p(x_j)$ (e.g., `0.45 → 0.75 / 0.90` for 2/3 siblings). Even at `T = 0.0` Greedy, whenever Target's argmax disagrees with Draft's Top-1 and lands on Draft's Top-2 or Top-3 sibling, the tree still catches the step — lifting 32K Greedy `AL` from `2.966` to `3.140` in Section 4.1.

### 2.3 Why Reject Host-Driven Early-Stop Bucketing (`M = 4 → M = 2`)?

Auditing `kern-serve 0.5.0` confirmed that `rows` is fixed statically at server startup and uniform across active batch sequences. Splitting the CUDA Graph to early-stop low-confidence steps would require runtime changes, pay a `~0.15–0.20 ms` D2H sync on every round, collapse under multi-sequence concurrency ($f^B$), and directly conflict with our `M = 4` dynamic tree (which turns low-$p_0$ steps into high-hit shallow forks). We therefore marked host early-stop **NO-GO**.

---

## 3. Four Parallel Exploration Tracks & Engineering Implementation

To move both the numerator (`AL`) and denominator (`T_round`) simultaneously, we executed four complementary tracks across isolated git worktrees.

### 3.1 Track 1: Real-Checkpoint Telemetry, Sibling MoE Overlap & Scoring Calibration

Before writing production kernels, we built a lossless probe pipeline on the authentic `Ling-3.0-flash-fp4` checkpoint. By forcing `round_count = 1`, the model advanced along exact `rows = 1` trajectories; at every position `P`, we expanded a 15-node draft-tree superset of MTP Layer 42 predictions covering all optimal `M = 4/5/6` trees, and executed four authentic 40-layer tree-masked Target Verify passes (`linear`, `fork21`, `midfork`, `fan3`; `99.1%–99.6%` router authenticity). Across 15 prompts in 4 regimes, **3,390 real decode steps** yielded three decisive insights:

1. **Dynamic `M = 4` beats linear on 15/15 prompts and adapts topology smoothly with entropy**: Offline simulation showed net TPS gains of **`+5.41%` (`T=0.0`) / `+5.92%` (`T=0.6` GSM8K) / `+3.87%` (`T=0.8`) / `+2.93%` (`T=1.0`)**, whereas every *fixed* static tree topology (mid-fork, 2+1 fork, 3-way fan) trailed linear. As temperature rises, the dynamic tree automatically shifts from `69%` deep chains to `>51%` branched topologies, rescuing **`7.5%–14.3%`** of rounds via non-linear branches:

| Regime | Deep Chain `[0]→[1]→[2]→[3]` | Mid-Fork `[0]→[1]→{[2],[3]}` | 2+1 Root Fork (Br-A / Br-B) | 3-Way Fan `[0]→{[1],[2],[3]}` | Sibling Root Win Rate | Non-Linear Rescue Rounds |
|---|---:|---:|---:|---:|---:|---:|
| `T=0.0` Greedy | `69.0%` | `20.5%` | `9.7%` (`7.8% / 1.9%`) | `0.8%` | `4.3%` | **`14.3%`** |
| `T=0.6` GSM8K | `52.7%` | `29.9%` | `15.5%` (`7.1% / 8.4%`) | `1.9%` | `4.2%` | **`10.6%`** |
| `T=0.8` Open | `49.7%` | `23.2%` | `22.7%` (`12.7% / 10.0%`) | `4.4%` | **`6.8%`** | **`11.2%`** |
| `T=1.0` Open | `48.9%` | `25.1%` | `19.0%` (`9.8% / 9.2%`) | **`7.0%`** | **`5.3%`** | **`7.5%`** |

2. **Real Sibling MoE Overlap Bonus**: Denote the root's Top-1/2/3 draft candidates as `c0_0, c0_1, c0_2` and the step-2 Top-1/2 continuations from `c0_0` as `c1_0, c1_1`. Same-position sibling candidates share identical prefix context (often synonyms or interchangeable grammatical continuations) and route to **+3% to +9% more overlapping experts** across 40 layers than consecutive linear tokens, making every `M = 4` tree topology strictly cheaper in MoE DRAM traffic than linear `M = 4`:

| Regime | `M=4` Linear `E_active` | `M=4` 2+1 Fork | `M=4` Mid-Fork | `M=4` 3-Way Fan | **`M=4` Dyn Tree** | `ΔE` / `ΔT_round` (Dyn − Lin) | Sib `(c0_0,c0_1)` | Sib `(c0_1,c0_2)` | Seq `(c0_0,c1_0)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `T=0.0` Greedy | `22.14` | `21.96` | `21.73` | `21.28` | **`22.02`** | `-0.12` / `-0.07 ms` | `32.8%` | `39.7%` | `33.1%` |
| `T=0.6` GSM8K | `23.41` | `22.48` | `22.86` | `21.86` | **`22.90`** | **`-0.51` / `-0.28 ms`** | **`32.4%`** | **`35.8%`** | `29.4%` |
| `T=0.8` Open | `21.69` | `20.96` | `21.23` | `20.08` | **`21.33`** | **`-0.36` / `-0.20 ms`** | **`40.9%`** | **`44.0%`** | `34.6%` |
| `T=1.0` Open | `21.70` | `20.97` | `21.31` | `20.20` | **`21.37`** | **`-0.33` / `-0.18 ms`** | **`39.9%`** | **`43.9%`** | `34.2%` |

3. **Pure `T = 1` Path Probability $\prod p_i$ Outperforms Temperature-Scaled Softmax**: Pure `T = 1` $\prod p_i$ achieves **`99.83%` (`T=0.6`) / `99.81%` (`T=0.8`) / `99.49%` (`T=1.0`)** of the best tested scoring rule, whereas temperature sharpening (`T = 0.6 / 0.8`) drops to `97.2%–98.1%`. Because `Ling-3.0-flash`'s single NEXTN MTP layer is trained for 1-step prediction, Depth 1 probabilities are well-calibrated (`hit/p ≈ 0.99–1.02×`), while Depth 3–4 autoregressive rollouts grow overconfident (`0.68–0.92×`) and Depth 2 mid-fork `c1_1` hits `1.2–2.3×` more often than raw `p1_1` predicts. Avoiding temperature sharpening prevents overconfident deep chains from starving high-value sibling slots while keeping tree scoring completely temperature-agnostic.

### 3.2 Track 2: Fused Top-4 + Online Safe-Softmax Draft `lm_head` & 3-Stage Single-Graph Builder

Implemented in [`source/lm_head_int8.cu`](../../source/lm_head_int8.cu) and [`source/spec_mtp.cu`](../../source/spec_mtp.cu):

1. **Zero-Extra-Bandwidth Top-4 + Safe-Softmax Draft `lm_head`**:
   - Added `lm_head_int4_g128_{m1,m8,m16}_top4_part` + `lm_head_top4_finalize` (full `seqs = 1..16` batching support), streaming the exact same Group-128 16-level INT4 weights/scales (`0 B` extra weight read).
   - Keeping per-row Top-4 `(v[4], i[4])` and exact IEEE `expf` online safe-softmax `(sm_max, sm_sum)` state in shared memory outside the inner K-loop (only ~34 vocab rows per thread) held `m1_top4_part` at **`61` registers** (1 fewer than argmax's `62`) with **`0 B` spills**, measuring **`0.8822 ms`** vs. `0.8776 ms` argmax (**`+4.6 µs`**, **`235.20 GB/s`** SOL) at `M = 1` and `0.840–0.848 ms` (`245–247 GB/s`) at `M = 2/4/8`.
2. **3-Stage Fixed `M = 1` Static Single-Graph Tree Builder (`4.57 µs` combined)**:
   - To predict token `t + 1`, NEXTN MTP fuses `(emb(tok_t), h_{t-1})`, so MTP's own attention and KV slot lag by 1 position at `t - 1`. With confirmed anchor `[0]` at position `P` (`seq_lens = P + 1` before the round), Stage 0 runs at `P - 1` to predict `P + 1` Top-3 candidates. Because `[1] = c0_0` always has the highest global path probability, Stage 1 always expands `[1]` at `P`, and only at the end of Stage 1 does each sequence independently branch between deep expansion (Branch A) and root forking (Branch B):

```text
Stage 0: Expand anchor [0] (pos=P-1) ──▶ Top-3: c0_0(p0_0), c0_1(p0_1), c0_2(p0_2); backup 5 KB mtp_final
   │  Fix [1] = c0_0 (parent=0, depth=1)
   ▼
Stage 1: Expand [1]=c0_0 (pos=P, slot(P)) ──▶ Top-2: c1_0(p1_0), c1_1(p1_1)
   │
   ├── Branch A (confident: p0_0*p1_0 >= p0_1): pick [2]=c1_0 (depth=2), Stage 2 expands [2] (pos=P+1, slot(P+1))
   │      ├── 1. Deep Chain     [0]─[1]─[2]─[3=c2_0]       (best frontier = p0_0·p1_0·p2_0)
   │      ├── 2. Mid-Fork       [0]─[1]─┬─[2=c1_0]         (best frontier = p0_0·p1_1)
   │      │                             └─[3=c1_1]
   │      └── 3. 2+1 Fork (A)   [0]─┬─[1]─[2=c1_0]         (best frontier = p0_1)
   │                                └─[3=c0_1]
   │
   └── Branch B (uncertain: p0_1 > p0_0*p1_0): pick [2]=c0_1 (depth=1), Stage 2 reuses h0 at (pos=P, overwrite slot(P))
          ├── 4. 2+1 Fork (B-m) [0]─┬─[1]─[3=c1_0]         (best frontier = p0_0·p1_0)
          │                         └─[2=c0_1]
          ├── 5. 2+1 Fork (B-a) [0]─┬─[1=c0_0]             (best frontier = p0_1·p2_0)
          │                         └─[2]─[3=c2_0]
          └── 6. 3-Way Fan      [0]─┬─[1=c0_0]             (best frontier = p0_2)
                                    ├─[2=c0_1]
                                    └─[3=c0_2]
```

   - The static 3-step `M = 1` MTP graph structure remains completely unchanged; three tiny glue kernels (`mtp_tree4_stage0_next`, `stage1_next`, `stage2_finalize`, **`4.57 µs`** total) emit `verify_ids`, `tree_positions = P + depth[i]`, and pack the full topology into one **`uint32`** (`parent[0..3]` 8 b | `tree_mask[0..3]` 16 b | `depth[0..3]` 8 b).
   - **Critical Bug Caught Before Implementation (Branch B MTP KV Slot)**: Skipping KV write (`slot = -1`) in Branch B would cause Stage 2's `mla_attn_split_seqs` (attending `0..P`) to read `c0_0`'s stale speculative MTP KV written at `slot(P)` during Stage 1. Explicitly **overwriting `slot(P)`** gives `c0_1` exact self-attention over `0..P-1` plus itself, and is 100% safe because Stage 2 is the final draft step, Target Verify never reads MTP layer `mla_idx = 7`, and `slot(P)` is always overwritten by `mtp.catchup_kv` or the next round's Stage 0 before any future read.

### 3.3 Track 3: Zero-Inflation Target Tree Verification & Commit (>93% of Ops Untouched)

Over 93% of `round_k3` ops (all FP8/BF16 linear layers, MXFP4 Routed MoE, norms, Target `lm_head`, `sample_tokens`) operate row-independently and required **zero edits**. Only four lightweight sequence-dependent modules were updated:

| Module | Kernel Changes | Key Engineering Techniques | `ptxas` Regs / Spills / Latency |
|---|---|---|---|
| **1. MLA Verify (7 layers)** | Reuse unmodified `mla_q_absorb_rope_tc` & `mla_kv_norm_rope_cache_fp8_v2`; add `mla_attn_fp8_split_tc_m64_tree4` | **Zero-edit physical-slot / logical-RoPE decoupling**: feed `tree_positions` (`P + depth[i]`) for RoPE while keeping original disjoint `slot_mapping` (`P + 0..3`) so siblings never clobber each other. Split-KV attention keeps the full-speed unmasked path for all tiles `kv_tile_start + 32 <= P` and applies `(tree_mask >> (i*4 + j)) & 1` only on `[P, P+3]`. | `255` regs / `0 B` spills; `1K: 0.148 vs 0.147 ms`, `32K: 0.949 vs 0.94 ms` |
| **2. MLA Paged KV Compact (7 layers)** | Add `mla_kv_compact_tree4` | When `nacc ∈ {2, 3}` and `win_path` is non-contiguous (e.g., `[0, 2, 3]`), copies `672 B` compressed FP8 KV from `slots[win_path[d]]` to `slots[d]` in ascending order `d = 1..nacc-1` (natively crossing 16-token page boundaries; `<= 9.4 KB` total). | `28` regs / `0 B` spills; **`1.0 µs`** |
| **3. KDA Verify + Commit (35 layers)** | Add `kda_verify_fused_b_tree4`, `kda_conv1d_commit_tree4_vec`, `kda_state_commit_replay_tree4` | ShortConv1d traces 4 ancestor taps in shared memory branchlessly via `parent`; Delta-rule holds `st0_{0,1,2} / st1_{0,1,2}` in **explicit scalar `float4` registers** with ternary selection (`?:`, preventing NVCC dynamic-array local spills); commit replays along packed `win_path` with zero state compaction copies. | **`63` regs / `0 B` spills** (`<= 64` regs keeps full 4-block/SM occupancy); 8-seq (`g8 r4`): `5.157 vs 5.163 ms` |
| **4. Tree Sampling & Commit** | Add `mtp_expand_sampling_tree4`, `mtp_tree4_count_and_commit` | **RNG depth alignment**: before Verify, `kern` stages `seq_lens = P + 4`, so `row_seq_lens[seq*4 + i] = seq_lens[seq] - 3 + depth[i] = P + 1 + depth[i]`, matching plain `rows = 1` decode SplitMix64 streams on every sibling and winning path; writes `verify.sample` to a separate output buffer to avoid read/write aliasing; updates `mtp_carry` and `catchup_kv` along `win_path`. | `33 / 40` regs / `0 B` spills; all 5 tree glue ops total **`9.0 µs`** |

### 3.4 Track 4: Native `kern` Schema v7 Multi-Stream Overlap & the "CUPTI Overlap Illusion"

Auditing `kern 0.5.0` revealed that **schema v7 already natively supports multi-stream CUDA Graph execution** via `Call.lane: u8` and `Call.after: Vec<u8>`, statically race-checked by `kern verify` and captured into lane 0's single CUDA Graph via `cuEventRecord / cuStreamWaitEvent`.

Before scheduling streams, we proved from bandwidth conservation why SGLang's reported `5.28 ms` CUPTI overlap is largely a **"CUPTI Overlap Illusion"** on GB10:
- All 40 FP8 `shared_experts` total only `236 MB`, setting a hard DRAM floor of `236 MB / 230 GB/s = 1.026 ms` (`kern` already runs them in `1.113 ms` = `92.2%` SOL).
- Empirically, overlapping two DRAM-saturated kernels concurrently (such as FP8 Shared Experts and MXFP4 Routed MoE) forced them to contend for the same 230 GB/s memory bus and nearly doubled both kernels' individual CUPTI durations — inflating nominal overlap (`SUM_OPS - WALL`, the sum of individual CUPTI times minus wall time) to **`+4.89 ms`** while **regressing actual wall time by `+0.32 ms`**.

Targeting **true zero-DRAM scheduling bubbles** instead delivered clean wall-time gains:
1. **PDL-with-Lanes Safety Fix (`source/moe_mxfp4.cu`)**: Blackwell's **PDL** (Programmatic Dependent Launch) lets a dependent kernel pre-launch while its predecessor finishes to hide launch overhead. `moe_combine_rms_norm_impl` previously loaded `shared_out` and `topk_weights` *before* `griddepcontrol.wait;` — harmless on a single stream, but a cross-lane race at the MoE join boundary. Moving both loads strictly *after* `griddepcontrol.wait;` eliminated the race at zero register/spill cost.
2. **Bubble-Targeted 2-Lane Schedule**:
   - **MoE (40 layers)**: Run `router_mm` uncontested on `lane 0`, then fork the routed branch **`route → mxfp4_gu → mxfp4_down` emitted first on `lane 1`** (`after=[0]`, where `route` selects Top-8 of 512 experts with only 4 CTAs and zero large weight reads; launching it first prevents 192-CTA shared-expert `sh_gu_act` from blocking it on SMs and slashes `route` contention from `+327 µs` to `+7 µs`) against shared-expert `sh_gu_act → sh_down` on `lane 0`, joining at `combine_norm` (`after=[1]`). Hides `route` inside `sh_gu_act` (`-168 µs` net) and `sh_down` inside `mxfp4_gu` prologue/tail bubbles (`-191 µs` net).
   - **MLA (7 main + 3 draft stages)**: Fork after `in_norm` — `kv_a → kv_cache → g_proj` on `lane 1` (`after=[0]`) parallel to `q_proj → q_abs_rope` on `lane 0`, joining at `attn_sp` (`after=[1]`), eliminating `g_proj`'s `90 µs` PDL stall behind cuBLASLt `kv_a`.
   - **Epilogue**: Overlap `verify.expand_samp` vs. `verify.lm_head`, `kda.conv_commit + kda.state_commit` (`lane 1`, `state("kda")`) vs. `mla.kv_compact + mtp.catchup_kv` (`lane 0`, `state("kv")` kept serial for zero static state conflict), and `decode.sample` vs. `mtp.dec_*`.

Standalone ABBA improved **32/32 scenarios** (`serve.toml -1.02%`, breaking `32.0 ms` on `round_k3-g1-r4-kv1024` at `31.96 ms` p10 and `20.0 ms` on `decode-g1-r1-kv32K`) with **`0.000000` KL delta**.

---

## 4. End-to-End Evaluation & Complete Verification Scorecard

After integrating `draft-top4` (`6e74a4b`), `tree-m4` (`0795027`), and `round-overlap` (`56395bb`) onto `explore/speculative-decoding`, we ran head-to-head benchmarks against clean `master@7ec781b` on the same idle GB10 node.

### 4.1 Multi-Temperature End-to-End Serving (`kern-serve --rows 4`, BS=1)

Under `kern-serve` speculative streaming, each SSE chunk corresponds to one verification round, so **ITL p50 directly reflects single-round wall time**, while **TPOT = T_round / AL** measures mean per-token latency:

| Workload / Temperature | Config | Decode TPS | TPOT (ms) | Accept Len (`AL`) | Eff. `T_round` (ms) | ITL p50/p95 or Req P50 | Accuracy / Subgroup Highlights |
|---|---|---:|---:|---:|---:|---:|---|
| **32K/2K Long-Context Greedy** (`32K` in / `2K` out, `T=0.0`, 3 runs) | `master` | `86.11 tok/s` | `11.613` | `2.966` | `34.44` | — | Fresh 32K TTFT `5.02 s` |
| | **`explore`** | **`91.71 tok/s` (`+6.50%`)** | **`10.903`** | **`3.140`** (`+0.174`) | **`34.24`** (`-0.20`) | — | TTFT `5.03 s`; all 3 runs `91.3 / 90.4 / 93.6 tok/s` |
| **5-Shot GSM8K CoT `Q0–Q49`** (`T=0.6`, `top_p=0.95`, `top_k=29`) | `master` | `82.35 tok/s` | `12.14` | `2.723` | `33.06` | Req P50 `5.03 s` | `98.0%` (`49/50`), `36,145` tok |
| | **`explore`** | **`84.77 tok/s` (`+2.94%`)** | **`11.80`** | **`2.758`** (`+0.035`) | **`32.54`** (`-0.52`) | **Req P50 `4.80 s` (`-4.6%`)** | `96.0%` (`48/50`, `49/50` match `master`)\*; **`45/50` faster**; **`+3.73%`** on regular `<1,500`-tok CoT (`42/50`, `82.89 → 85.98`) |
| **Open Generation `T=0.8`** (`top_p=0.95`, `top_k=50`, 10 prompts) | `master` | `72.27 tok/s` | `13.836` | `2.296` | `31.77` | ITL `31.36 / 34.04 ms` | Open prose (6): `67.04` \| Code/Tech (4): `80.24` |
| | **`explore`** | **`76.91 tok/s` (`+6.42%`)** | **`13.002`** | **`2.392`** (`+0.096`) | **`31.10`** (`-0.67`) | **ITL `30.99 / 33.59 ms`** | **Open prose `+9.80%`** (`73.61`, max **`+16.34%`**); `9/10` faster |
| **High-Entropy Open `T=1.0`** (`top_p=0.95`, full vocab, 10 prompts) | `master` | `65.20 tok/s` | `15.337` | `2.215` | `33.97`† | ITL `34.02 / 36.92 ms` | Open prose: `62.35` \| Code/Tech: `69.23` |
| | **`explore`** | **`69.24 tok/s` (`+6.20%`)** | **`14.443`** | **`2.347`** (`+0.132`) | **`33.90`** (`-0.07`)† | **ITL `33.66 / 36.66 ms`** | **`10/10` prompts faster**; prose `+5.32%`, code/tech `+7.08%` |

**Reconciling Offline Simulation (Section 3.1) vs. Live End-to-End Results**:
1. **Why live 32K Greedy (`+6.50%`), `T = 0.8` (`+6.42%`), and `T = 1.0` (`+6.20%`) outperform offline `tree-m4` projections (`+5.41% / +3.87% / +2.93%`)**: Offline simulation modeled only `tree-m4` (`AL` + sibling MoE bonus), whereas live `explore@56395bb` additionally stacks Track 4 multi-stream overlap (`-0.3` to `-0.7 ms/round`).
2. **Why live GSM8K `Q0–Q49` averaged `+2.94%` (`+3.73%` on regular `<1,500`-tok CoT) vs. offline `+5.92%`**: Phase 1 sampled 4 questions × 220 steps (`880` steps, `top_k = 20`), whereas live `Q0–Q49` ran unconstrained `max_tokens = 32768` (`36,212` tokens, `top_k = 29`). Eight long `1,500–4,800`-token `<think>` self-verification traces accounted for **`57.2%`** of all tokens — repetitive boilerplate where linear chains already sustain high `AL`. On length-matched regular CoT questions like `Q00` (`188` tokens exact), live speedup reached **`+6.13%`** (`82.48 → 87.54 tok/s`), closely matching simulation.

*\*Note on GSM8K `Q40`*: `49/50` questions match `master`'s exact numeric answer (`16/50` match exact `output_tokens`). The sole difference (`Q40`) is a high-variance `2–3.8K`-token CoT ("two times older than" phrasing ambiguity where even `master rows=4` diverges from `rows=1` from `3,861` to `2,052` tok); `explore rows=4` solves `Q40` cleanly with `seed=42` (`1,038` tok), `48/50 = 96.0%` is within `0.45σ` of `master`'s full-1,319 GSM8K score (`96.9%`), and 46,449-pos `e2e-logits` confirms **`0.000000` KL delta**.  
*†Note on `T = 1.0` `T_round`*: Full-vocab `top_p` (`top_k = 157184`) runs `source/sampling.cu`'s 4-pass radix path (`~2.2 ms` vs. the `top_k <= 64` fast path) identically on both `master` and `explore`.

### 4.2 Thermally-Prewarmed ABBA (`workloads/serve.toml` + `workloads/guard.toml`)

Using thermally-prewarmed `A0 → B0 → B1 → A1` ABBA runs, we report both the official weighted gate (**`p50`**) and GB10's clean-mode latency (**`p10`**, filtering ~30% intermittent LPDDR5X/SoC jitter). Even in raw per-round latency *before* counting dynamic-tree `AL` gains, integrated `explore@56395bb` outperforms `master@7ec781b` across both benchmark suites:

| Suite | `master@7ec781b` | **`explore@56395bb`** | Delta | Faster Scenarios |
|---|---:|---:|---:|---:|
| **`workloads/serve.toml`** (24 serving pts, weighted `p50`) | `11,299.68 ms` | **`11,249.53 ms`** | **`-50.15 ms` (`-0.44%`)** | `19/24` (`p10`: **`-0.61%`, `21/24`**) |
| **`workloads/guard.toml`** (8 boundary guard pts, weighted `p50`) | `1,742.54 ms` | **`1,738.47 ms`** | **`-4.07 ms` (`-0.23%`)** | **`8/8` improved** |

Key `p10` highlights (`gN` = concurrent sequences, `rM` = verified rows/round, `kvL` = KV length, `cK` = prefill chunk size):
- `decode-g1-r1-kv1K/8K/32K`: **`-0.40 ms` (`-2.0%`)**, `32K` breaks `20 ms` (`20.30 → 19.90 ms`); `round-g1-r2-kv1K`: **`-0.85 ms` (`-3.42%`, `23.98 ms`)**;
- `round_k3-g1-r4-kv1K/8K/32K/64K`: **`-0.28 / -0.45 / -0.26 / -0.37 ms`**; `g2-r4-kv8K/32K`: **`-0.56 / -0.46 ms`**; `g4-r4-kv8K` `p50`: **`-1.31 ms` (`-2.38%`)**; `g8-r4-kv4K`: **`-1.08 ms` (`-1.38%`)** *(on `serve`'s synthetic `g8-r4-kv1K` point, `kda_state_commit_tree4` spent `2.74 vs 1.36 ms` because `tree4` rescued more sequences from `nacc=1` early-exit to useful `nacc>=2` replay; `kda_verify_step_tree4` itself matched linear at `5.157 vs 5.163 ms`)*;
- `prefill` (`c64 / c1024 / c4096`): **`-0.78%` to `+0.08%`** (zero regression).

### 4.3 Hard Verification Gate Summary

| Gate | Command / Scope | Result |
|---|---|---|
| **Reproducible Build & SHA Pin** | `scripts/build.py --arch sm_121a --verify-sha`, `scripts/gen.py`, `scripts/check.py` | **PASS** (16 pinned cubins; `kern verify` 0 lane races, identical ABI) |
| **`ptxas -v` Register/Spill Audit** | All 11 new/modified CUDA kernels | **PASS** (`0 B` stack, `0 B` spills across every kernel) |
| **Level 0 Unit Tests** | `pytest -v tests/unit/test_ops.py` | **66/66 PASS** (all 6 tree topologies, page boundaries `P=0/14/15/30/31/63`, 0 bit diffs in MLA & KDA) |
| **Compute Sanitizer** | `memcheck` & `synccheck` on `tree4 or top4 or moe_combine` | **PASS (`0 errors` / `0 errors`)** |
| **Level 1 Invariants** | `pytest -v tests/invariants/test_invariants.py` | **5/5 PASS** (including `rows=1/2/4` graph vs. eager and `bs=8` batching) |
| **Same-Seed Golden Equivalence** | `kern run` `explore rows=4` vs. `rows=1` (`T=0.0` & `T=0.6, seed=42`, 96 steps) | **PASS** (`code` 100.0% 468/468 chars exact on both `T=0.0` & `T=0.6` at `100.3–103.7 tok/s`) |
| **Anti-Drift (`e2e-logits`)** | 17 prompts / 46,449 positions vs. BF16-`lm_head` reference (`smoke_reference.parquet`) | **PASS: `mean KL = 1.97e-3 <= 2.00e-3`** (`median 1.08e-5`, `497` Top-1 flips, `0` severe `r>=2` drifts — identical to `master`) |

---

## 5. Summary & Future Speculation Levers

Under `E = 512` fine-grained MoE and GB10's `230 GB/s` unified memory ceiling, locking verification width at `M = 4` inside a single unified CUDA Graph and pairing a dynamic tree (pure `T = 1` path probability + Exact-Match verification, capturing both higher `AL` and sibling MoE overlap) with bubble-targeted schema v7 2-lane overlap delivers **`+2.9%` to `+9.8%` lossless end-to-end throughput gains** (peaking at `+16.3%` on high-entropy prose) across `T ∈ [0.0, 1.0]` without modifying any model weights.

Two speculation-focused levers remain open for future work:

1. **Accelerating Full-Vocab `top_p` in `source/sampling.cu`**: Replacing the 4-pass radix scan on the general `top_k = 0 / > 64` path (`~2.2 ms` at `M = 4`, or `6.5%` of `T = 1.0` round time) with a single-pass coarse bucket filter would reclaim another `~1.5–2.0 ms/round` (`~5%–6%` TPS) specifically for unconstrained `T = 1.0` sampling.
2. **Multi-Step-Calibrated Draft Head (Long-Term)**: Telemetry revealed that single-step NEXTN MTP is well-calibrated at Depth 1 (`~1.0×`) but overconfident at Depth 3–4 (`0.68–0.92×`); fine-tuning a lightweight multi-step draft head (EAGLE-3 / DFlash style) would lift dynamic-tree acceptance length further without increasing the `M = 4` MoE budget.
