// SPDX-License-Identifier: Apache-2.0
// Routed MXFP4 MoE kernels for Ling-3.0-flash-fp4:
//   - E = 512 experts, top_k = 8, n_group = 8, topk_group = 4 (noaux_tc sigmoid + expert_bias)
//   - routed_scaling_factor = 2.5, norm_topk_prob = true
//   - H = 2560, I = 768, group_size = 32 (UE8M0 scales, packed E2M1 nibbles: lo=even, hi=odd)
//   - Optional Bailing V3 SwiGLU-step clamp (limit = 4.0 on layers 35..41, 0.0 elsewhere)
//   - Uses SM121 native __nv_cvt_fp4x2_to_halfraw2 hardware E2M1->FP16x2 conversion
//   - Deterministic weighted reduce (no atomicAdd across experts)
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

using bf16 = __nv_bfloat16;

static constexpr int MOE_E = 512;
static constexpr int MOE_TOPK = 8;
static constexpr int MOE_NGROUP = 8;
static constexpr int MOE_TOPK_GROUP = 4;
static constexpr int MOE_GSIZE = MOE_E / MOE_NGROUP; // 64
static constexpr int MOE_H = 2560;
static constexpr int MOE_I = 768;
static constexpr float MOE_ROUTE_SCALE = 2.5f;

__device__ __forceinline__ float decode_ue8m0(uint8_t s) {
  return __uint_as_float(static_cast<uint32_t>(s) << 23);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
  return v;
}

struct ValIdx {
  float v;
  int i;
};

__device__ __forceinline__ ValIdx better(ValIdx a, ValIdx b) {
  return (b.v > a.v || (b.v == a.v && b.i < a.i)) ? b : a;
}

__device__ __forceinline__ ValIdx warp_max_idx(ValIdx x) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    float ov = __shfl_down_sync(0xffffffffu, x.v, o);
    int oi = __shfl_down_sync(0xffffffffu, x.i, o);
    x = better(x, {ov, oi});
  }
  return x;
}

// ----------------------------------------------------------------------------
// 1. Group-limited sigmoid top-k router (noaux_tc): E=512, 8 groups of 64, top-4 groups, top-8
// Grid: [T, 1, 1], Block: [256, 1, 1] (8 warps = 1 warp per group of 64 experts)
// ----------------------------------------------------------------------------
extern "C" __global__ void moe_route_noaux_tc(
    const float* __restrict__ logits,      // [T, 512] f32
    const float* __restrict__ expert_bias, // [512] f32
    int* __restrict__ topk_ids,            // [T, 8] i32
    float* __restrict__ topk_weights,      // [T, 8] f32
    int T) {
  const int t = blockIdx.x;
  if (t >= T) return;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int grp = tid >> 5; // 0..7

  __shared__ float s_scores[MOE_E];
  __shared__ float s_biased[MOE_E];
  __shared__ float s_grp_score[MOE_NGROUP];
  __shared__ int s_grp_mask[MOE_NGROUP];
  __shared__ float s_wmax_v[8];
  __shared__ int s_wmax_i[8];

  const float* row = logits + (long long)t * MOE_E;
  const int e0 = grp * MOE_GSIZE + lane;
  const int e1 = e0 + 32;

  const float sc0 = 1.0f / (1.0f + expf(-row[e0]));
  const float sc1 = 1.0f / (1.0f + expf(-row[e1]));
  const float b0 = sc0 + expert_bias[e0];
  const float b1 = sc1 + expert_bias[e1];

  s_scores[e0] = sc0;
  s_scores[e1] = sc1;
  s_biased[e0] = b0;
  s_biased[e1] = b1;

  // Group top-2 sum within warp (64 elements: 2 per lane)
  ValIdx best1 = warp_max_idx(better({b0, e0}, {b1, e1}));
  float top1_v = __shfl_sync(0xffffffffu, best1.v, 0);
  int top1_i = __shfl_sync(0xffffffffu, best1.i, 0);

  ValIdx cand0 = (e0 == top1_i) ? ValIdx{-__builtin_inff(), MOE_E} : ValIdx{b0, e0};
  ValIdx cand1 = (e1 == top1_i) ? ValIdx{-__builtin_inff(), MOE_E} : ValIdx{b1, e1};
  ValIdx best2 = warp_max_idx(better(cand0, cand1));
  if (lane == 0) {
    s_grp_score[grp] = top1_v + best2.v;
    s_grp_mask[grp] = 0;
  }
  __syncthreads();

  // Thread 0 picks top-4 of 8 groups
  if (tid == 0) {
    float gs[MOE_NGROUP];
#pragma unroll
    for (int g = 0; g < MOE_NGROUP; ++g) gs[g] = s_grp_score[g];
#pragma unroll
    for (int k = 0; k < MOE_TOPK_GROUP; ++k) {
      int best_g = 0;
      float best_v = -__builtin_inff();
      for (int g = 0; g < MOE_NGROUP; ++g) {
        if (gs[g] > best_v) {
          best_v = gs[g];
          best_g = g;
        }
      }
      s_grp_mask[best_g] = 1;
      gs[best_g] = -__builtin_inff();
    }
  }
  __syncthreads();

  // Mask out experts from unselected groups
  const bool keep = (s_grp_mask[grp] != 0);
  float v0 = keep ? b0 : -__builtin_inff();
  float v1 = keep ? b1 : -__builtin_inff();

  int picked_id[MOE_TOPK];
  float picked_sc[MOE_TOPK];

  for (int k = 0; k < MOE_TOPK; ++k) {
    ValIdx wm = warp_max_idx(better({v0, e0}, {v1, e1}));
    if (lane == 0) {
      s_wmax_v[grp] = wm.v;
      s_wmax_i[grp] = wm.i;
    }
    __syncthreads();
    if (grp == 0) {
      ValIdx x = (lane < 8) ? ValIdx{s_wmax_v[lane], s_wmax_i[lane]} : ValIdx{-__builtin_inff(), MOE_E};
      x = warp_max_idx(x);
      if (lane == 0) {
        s_wmax_v[0] = x.v;
        s_wmax_i[0] = x.i;
      }
    }
    __syncthreads();
    const int win_e = s_wmax_i[0];
    if (e0 == win_e) v0 = -__builtin_inff();
    if (e1 == win_e) v1 = -__builtin_inff();
    if (tid == 0) {
      picked_id[k] = win_e;
      picked_sc[k] = s_scores[win_e];
    }
    __syncthreads();
  }

  if (tid == 0) {
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < MOE_TOPK; ++k) sum += picked_sc[k];
    const float inv = MOE_ROUTE_SCALE / (sum + 1e-20f);
    int* out_i = topk_ids + (long long)t * MOE_TOPK;
    float* out_w = topk_weights + (long long)t * MOE_TOPK;
#pragma unroll
    for (int k = 0; k < MOE_TOPK; ++k) {
      out_i[k] = picked_id[k];
      out_w[k] = picked_sc[k] * inv;
    }
  }
}

// ----------------------------------------------------------------------------
// 2. Bucket histogram, exclusive prefix sum, active expert compaction, and scatter
// ----------------------------------------------------------------------------
// Kernel A: Grid: [1, 1, 1], Block: [512, 1, 1]
extern "C" __global__ void moe_bucket_scan(
    const int* __restrict__ topk_ids,    // [T * 8]
    int* __restrict__ expert_offsets,    // [513]
    int* __restrict__ expert_write_pos,  // [512]
    int* __restrict__ active_experts,    // [512] compacted active expert IDs, -1 padded
    int T) {
  const int tid = threadIdx.x; // 0..511
  __shared__ int s_cnt[MOE_E];
  __shared__ int s_off[MOE_E];
  __shared__ int s_act_flag[MOE_E];

  s_cnt[tid] = 0;
  __syncthreads();

  const int total = T * MOE_TOPK;
  for (int i = tid; i < total; i += MOE_E) {
    atomicAdd(&s_cnt[topk_ids[i]], 1);
  }
  __syncthreads();

  const int c = s_cnt[tid];
  s_off[tid] = c;
  s_act_flag[tid] = (c > 0) ? 1 : 0;
  __syncthreads();

  // Hillis-Steele inclusive scan on 512 elements (9 steps) -> exclusive scan by subtracting c
  for (int step = 1; step < MOE_E; step <<= 1) {
    int v_off = (tid >= step) ? s_off[tid - step] : 0;
    int v_act = (tid >= step) ? s_act_flag[tid - step] : 0;
    __syncthreads();
    s_off[tid] += v_off;
    s_act_flag[tid] += v_act;
    __syncthreads();
  }

  const int exc_off = s_off[tid] - c;
  expert_offsets[tid] = exc_off;
  expert_write_pos[tid] = exc_off;
  if (tid == MOE_E - 1) {
    expert_offsets[MOE_E] = s_off[MOE_E - 1];
  }

  // Initialize active_experts to -1, then scatter active expert IDs compactly
  active_experts[tid] = -1;
  __syncthreads();
  if (c > 0) {
    const int act_idx = s_act_flag[tid] - 1;
    active_experts[act_idx] = tid;
  }
}

// Kernel B: Scatter token indices and original slot indices into expert-sorted order.
// Grid: [ceil(T * 8 / 256), 1, 1], Block: [256, 1, 1]
extern "C" __global__ void moe_bucket_scatter(
    const int* __restrict__ topk_ids,    // [T * 8]
    int* __restrict__ expert_write_pos,  // [512]
    int* __restrict__ sorted_tok_idx,    // [T * 8]
    int* __restrict__ sorted_orig_slot,  // [T * 8]
    int T) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = T * MOE_TOPK;
  if (idx >= total) return;
  const int e = topk_ids[idx];
  const int dst = atomicAdd(&expert_write_pos[e], 1);
  sorted_tok_idx[dst] = idx >> 3;
  sorted_orig_slot[dst] = idx;
}

// Helper: dot 32 MXFP4 weights (16 bytes packed uint4, 1 UE8M0 scale) with 32 bf16 activations
__device__ __forceinline__ float dot32_mxfp4_bf16(
    const uint4 w_packed,
    const float sc,
    const bf16* __restrict__ x32) {
  const uint32_t wwords[4] = {w_packed.x, w_packed.y, w_packed.z, w_packed.w};
  float dot = 0.0f;
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const uint4 xq = *reinterpret_cast<const uint4*>(x32 + q * 8);
    const bf16* xp = reinterpret_cast<const bf16*>(&xq);
    const uint32_t ww = wwords[q];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint8_t wb = static_cast<uint8_t>((ww >> (j * 8)) & 0xFFu);
      const __half2_raw h2raw = __nv_cvt_fp4x2_to_halfraw2(
          static_cast<__nv_fp4x2_storage_t>(wb), __NV_E2M1);
      const half2 hv = *reinterpret_cast<const half2*>(&h2raw);
      dot = fmaf(__half2float(hv.x), __bfloat162float(xp[j * 2 + 0]), dot);
      dot = fmaf(__half2float(hv.y), __bfloat162float(xp[j * 2 + 1]), dot);
    }
  }
  return dot * sc;
}

// ----------------------------------------------------------------------------
// 3. Fused MXFP4 Gate + Up GEMM1 + Clamped SwiGLU
//    w13: [512, 1536, 1280] i8 (rows 0..767 = gate, 768..1535 = up)
//    s13: [512, 1536, 80]   u8 (UE8M0 scales, 1 per 32 K elems; K = 2560 = 80 * 32)
//    inter: [T * 8, 768] bf16 (written in sorted slot order!)
// Grid: [96 (= 768/8), grid_y (<= 512), 1], Block: [256, 1, 1] (8 warps = 8 channels n)
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 2) void moe_mxfp4_gate_up_swiglu(
    const bf16* __restrict__ x,               // [T, 2560]
    const int8_t* __restrict__ w13,           // [512, 1536, 1280]
    const uint8_t* __restrict__ s13,          // [512, 1536, 80]
    const int* __restrict__ active_experts,   // [512]
    const int* __restrict__ expert_offsets,   // [513]
    const int* __restrict__ sorted_tok_idx,   // [T * 8]
    bf16* __restrict__ inter,                 // [T * 8, 768]
    float limit) {
  const int act_idx = blockIdx.y;
  if (act_idx >= MOE_E) return;
  const int e = active_experts[act_idx];
  if (e < 0) return;

  const int start = expert_offsets[e];
  const int cnt = expert_offsets[e + 1] - start;
  if (cnt <= 0) return;

  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5; // 0..7
  const int n = blockIdx.x * 8 + wid;
  if (n >= MOE_I) return;

  const long long row_g = (long long)e * (2 * MOE_I) + n;
  const long long row_u = row_g + MOE_I;
  const uint8_t* wg_row = reinterpret_cast<const uint8_t*>(w13) + row_g * (MOE_H / 2);
  const uint8_t* wu_row = reinterpret_cast<const uint8_t*>(w13) + row_u * (MOE_H / 2);
  const uint8_t* sg_row = s13 + row_g * (MOE_H / 32);
  const uint8_t* su_row = s13 + row_u * (MOE_H / 32);

  // K = 2560 = 80 blocks of 32: lanes 0..31 cover b0=lane, b1=lane+32, and lanes 0..15 cover b2=lane+64
  const uint4 wg0 = __ldcs(reinterpret_cast<const uint4*>(wg_row + lane * 16));
  const float sg0 = decode_ue8m0(sg_row[lane]);
  const uint4 wu0 = __ldcs(reinterpret_cast<const uint4*>(wu_row + lane * 16));
  const float su0 = decode_ue8m0(su_row[lane]);

  const uint4 wg1 = __ldcs(reinterpret_cast<const uint4*>(wg_row + (lane + 32) * 16));
  const float sg1 = decode_ue8m0(sg_row[lane + 32]);
  const uint4 wu1 = __ldcs(reinterpret_cast<const uint4*>(wu_row + (lane + 32) * 16));
  const float su1 = decode_ue8m0(su_row[lane + 32]);

  uint4 wg2 = make_uint4(0, 0, 0, 0), wu2 = make_uint4(0, 0, 0, 0);
  float sg2 = 0.0f, su2 = 0.0f;
  if (lane < 16) {
    wg2 = __ldcs(reinterpret_cast<const uint4*>(wg_row + (lane + 64) * 16));
    sg2 = decode_ue8m0(sg_row[lane + 64]);
    wu2 = __ldcs(reinterpret_cast<const uint4*>(wu_row + (lane + 64) * 16));
    su2 = decode_ue8m0(su_row[lane + 64]);
  }

  // Weights sit in registers across ALL tokens assigned to this expert! (Infinite weight reuse!)
  for (int m = 0; m < cnt; ++m) {
    const int slot = start + m;
    const int tok = sorted_tok_idx[slot];
    const bf16* xr = x + (long long)tok * MOE_H;

    float g_acc = dot32_mxfp4_bf16(wg0, sg0, xr + lane * 32)
                + dot32_mxfp4_bf16(wg1, sg1, xr + (lane + 32) * 32);
    float u_acc = dot32_mxfp4_bf16(wu0, su0, xr + lane * 32)
                + dot32_mxfp4_bf16(wu1, su1, xr + (lane + 32) * 32);
    if (lane < 16) {
      g_acc += dot32_mxfp4_bf16(wg2, sg2, xr + (lane + 64) * 32);
      u_acc += dot32_mxfp4_bf16(wu2, su2, xr + (lane + 64) * 32);
    }

    g_acc = warp_sum(g_acc);
    u_acc = warp_sum(u_acc);
    if (lane == 0) {
      float g = g_acc / (1.0f + expf(-g_acc));
      float u = u_acc;
      if (limit > 0.0f) {
        g = fminf(g, limit);
        u = fmaxf(-limit, fminf(u, limit));
      }
      inter[(long long)slot * MOE_I + n] = __float2bfloat16_rn(g * u);
    }
  }
}

// ----------------------------------------------------------------------------
// 4. MXFP4 Down GEMM2 (reads sorted inter[slot], writes expert_out[orig_slot])
//    w2: [512, 2560, 384] i8 (K = 768 = 24 blocks of 32 -> lanes 0..23 hold 1 block each!)
//    s2: [512, 2560, 24]  u8
// Grid: [320 (= 2560/8), grid_y (<= 512), 1], Block: [256, 1, 1]
// ----------------------------------------------------------------------------
extern "C" __global__ void moe_mxfp4_down(
    const bf16* __restrict__ inter,           // [T * 8, 768] (sorted order)
    const int8_t* __restrict__ w2,            // [512, 2560, 384]
    const uint8_t* __restrict__ s2,           // [512, 2560, 24]
    const int* __restrict__ active_experts,   // [512]
    const int* __restrict__ expert_offsets,   // [513]
    const int* __restrict__ sorted_orig_slot, // [T * 8]
    bf16* __restrict__ expert_out) {          // [T * 8, 2560]
  const int act_idx = blockIdx.y;
  if (act_idx >= MOE_E) return;
  const int e = active_experts[act_idx];
  if (e < 0) return;

  const int start = expert_offsets[e];
  const int cnt = expert_offsets[e + 1] - start;
  if (cnt <= 0) return;

  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int n = blockIdx.x * 8 + wid;
  if (n >= MOE_H) return;

  const long long row = (long long)e * MOE_H + n;
  uint4 w_blk = make_uint4(0, 0, 0, 0);
  float sc = 0.0f;
  if (lane < 24) {
    const uint8_t* w_row = reinterpret_cast<const uint8_t*>(w2) + row * (MOE_I / 2);
    w_blk = __ldcs(reinterpret_cast<const uint4*>(w_row + lane * 16));
    sc = decode_ue8m0(s2[row * (MOE_I / 32) + lane]);
  }

  // Weight block stays in registers across ALL tokens assigned to expert e!
  for (int m = 0; m < cnt; ++m) {
    const int slot = start + m;
    float acc = 0.0f;
    if (lane < 24) {
      acc = dot32_mxfp4_bf16(w_blk, sc, inter + (long long)slot * MOE_I + lane * 32);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
      const int orig_slot = sorted_orig_slot[slot];
      expert_out[(long long)orig_slot * MOE_H + n] = __float2bfloat16_rn(acc);
    }
  }
}

// ----------------------------------------------------------------------------
// 5. Deterministic weighted combine + shared expert + residual add:
//    residual[t, d] += sum_{k=0..7}(topk_weights[t, k] * expert_out[t*8 + k, d]) + shared_out[t, d]
// Grid: [T, 10 (= 2560/256), 1], Block: [256, 1, 1]
// ----------------------------------------------------------------------------
extern "C" __global__ void moe_combine_add_residual(
    bf16* __restrict__ residual,            // [T, 2560] inout
    const bf16* __restrict__ expert_out,    // [T * 8, 2560]
    const float* __restrict__ topk_weights, // [T, 8]
    const bf16* __restrict__ shared_out,    // [T, 2560]
    int T) {
  const int t = blockIdx.x;
  const int d = blockIdx.y * blockDim.x + threadIdx.x;
  if (t >= T || d >= MOE_H) return;

  const float* w = topk_weights + (long long)t * MOE_TOPK;
  const bf16* eo = expert_out + (long long)t * MOE_TOPK * MOE_H + d;
  float sum = 0.0f;
#pragma unroll
  for (int k = 0; k < MOE_TOPK; ++k) {
    sum = fmaf(w[k], __bfloat162float(eo[(long long)k * MOE_H]), sum);
  }
  const long long idx = (long long)t * MOE_H + d;
  const float total = __bfloat162float(residual[idx]) + sum + __bfloat162float(shared_out[idx]);
  residual[idx] = __float2bfloat16_rn(total);
}
