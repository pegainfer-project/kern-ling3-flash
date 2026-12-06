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
  if (idx < total) {
    const int e = topk_ids[idx];
    const int dst = atomicAdd(&expert_write_pos[e], 1);
    sorted_tok_idx[dst] = idx >> 3;
    sorted_orig_slot[dst] = idx;
  }
#if (__CUDA_ARCH__ >= 900)
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

struct alignas(32) u32x8 {
  uint32_t w[8];
};

__device__ __forceinline__ u32x8 ld_w_256(const void* ptr) {
  u32x8 v;
  asm volatile(
      "ld.global.nc.L1::no_allocate.L2::256B.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
      : "=r"(v.w[0]), "=r"(v.w[1]), "=r"(v.w[2]), "=r"(v.w[3]),
        "=r"(v.w[4]), "=r"(v.w[5]), "=r"(v.w[6]), "=r"(v.w[7])
      : "l"(ptr));
  return v;
}

__device__ __forceinline__ uint4 ld_w_128(const void* ptr) {
  uint4 v;
  asm volatile(
      "ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(ptr));
  return v;
}

__device__ __forceinline__ float reduce8_sum(float v) {
  v += __shfl_down_sync(0xffffffffu, v, 4);
  v += __shfl_down_sync(0xffffffffu, v, 2);
  v += __shfl_down_sync(0xffffffffu, v, 1);
  return v;
}

__device__ __forceinline__ void dequant8_e2m1(uint32_t ww, float (&out)[8]) {
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint8_t wb = static_cast<uint8_t>((ww >> (j * 8)) & 0xFFu);
    const __half2_raw h2raw = __nv_cvt_fp4x2_to_halfraw2(
        static_cast<__nv_fp4x2_storage_t>(wb), __NV_E2M1);
    const half2 hv = *reinterpret_cast<const half2*>(&h2raw);
    out[j * 2 + 0] = __half2float(hv.x);
    out[j * 2 + 1] = __half2float(hv.y);
  }
}

__device__ __forceinline__ float dot8_e2m1_bf16u4(uint32_t ww, uint4 xq, float acc) {
  const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xq.x));
  const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xq.y));
  const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xq.z));
  const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xq.w));
  const float xs[8] = {x0.x, x0.y, x1.x, x1.y, x2.x, x2.y, x3.x, x3.y};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint8_t wb = static_cast<uint8_t>((ww >> (j * 8)) & 0xFFu);
    const __half2_raw h2raw = __nv_cvt_fp4x2_to_halfraw2(
        static_cast<__nv_fp4x2_storage_t>(wb), __NV_E2M1);
    const half2 hv = *reinterpret_cast<const half2*>(&h2raw);
    acc = fmaf(__half2float(hv.x), xs[j * 2 + 0], acc);
    acc = fmaf(__half2float(hv.y), xs[j * 2 + 1], acc);
  }
  return acc;
}

__device__ __forceinline__ float dot8_wf_bf16u4(const float (&wf)[8], uint4 xq, float acc) {
  const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xq.x));
  const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xq.y));
  const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xq.z));
  const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xq.w));
  acc = fmaf(wf[0], x0.x, acc);
  acc = fmaf(wf[1], x0.y, acc);
  acc = fmaf(wf[2], x1.x, acc);
  acc = fmaf(wf[3], x1.y, acc);
  acc = fmaf(wf[4], x2.x, acc);
  acc = fmaf(wf[5], x2.y, acc);
  acc = fmaf(wf[6], x3.x, acc);
  acc = fmaf(wf[7], x3.y, acc);
  return acc;
}

// ----------------------------------------------------------------------------
// 3b. Zero-spill streaming MXFP4 Gate+Up GEMM1 + Clamped SwiGLU (bit-exact to baseline)
//     - 8 lanes per output channel (4 channels/warp, 16 channels/CTA -> 100% lane util)
//     - Coalesced 128-byte streaming weight loads (ld.global.nc.L1::no_allocate.L2::256B.v4.u32)
//     - Zero-padding XOR-swizzled SMEM staging of x (0 bank conflicts, <= 12.6 KB SMEM)
//     - Preserves exact baseline logical-lane reduction tree ((L0+L2)+(L1+L3)) -> reduce8_sum
//     - Dedicated cnt==1 fast path + BM=8 token-tiled K-streaming path (0 register spills)
//     - Coalesced 16B uint4 output stores + PDL overlap
// Grid: [48 (= 768/16), grid_y (<= 512), 1], Block: [128, 1, 1]
// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128, 6) moe_mxfp4_gate_up_swiglu_v2(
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

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;       // 0..3
  const int lane_g = lane & 7;    // 0..7 (8 lanes per output channel)
  const int sub = lane >> 3;      // 0..3 (4 channels per warp)
  const int row_in_cta = wid * 4 + sub;  // 0..15
  const int n = blockIdx.x * 16 + row_in_cta;

  const long long row_g = (long long)e * (2 * MOE_I) + n;
  const long long row_u = row_g + MOE_I;
  const uint8_t* wg_row = reinterpret_cast<const uint8_t*>(w13) + row_g * (MOE_H / 2);
  const uint8_t* wu_row = reinterpret_cast<const uint8_t*>(w13) + row_u * (MOE_H / 2);
  const uint8_t* sg_row = s13 + row_g * (MOE_H / 32);
  const uint8_t* su_row = s13 + row_u * (MOE_H / 32);

  union Smem {
    // cnt == 1: full K=2560 (320 uint4 = 5120 B), XOR-swizzled for 0-conflict LDS.128
    uint4 x_full[320];
    struct {
      // cnt > 1: 8 tokens * 256 elems (32 uint4/tok = 4096 B), XOR-swizzled
      uint4 x_tile[8][32];
      // Partial sums (L0 + L2) per thread (8192 B), 0-conflict indexed by tid
      float p02[2][8][128];
    } multi;
  };
  __shared__ Smem smem;
  __shared__ int s_tok[8];
  __shared__ __align__(16) bf16 s_out[8][16];

  if (cnt == 1) {
    // Prefetch first 256B K-chunk (blocks 0..15) while waiting for moe_bucket_scatter (PDL)
    uint4 wgA = ld_w_128(wg_row + (0 + lane_g) * 16);
    uint4 wuA = ld_w_128(wu_row + (0 + lane_g) * 16);
    uint4 wgB = ld_w_128(wg_row + (8 + lane_g) * 16);
    uint4 wuB = ld_w_128(wu_row + (8 + lane_g) * 16);
    uint8_t sgA = __ldg(sg_row + 0 + lane_g);
    uint8_t suA = __ldg(su_row + 0 + lane_g);
    uint8_t sgB = __ldg(sg_row + 8 + lane_g);
    uint8_t suB = __ldg(su_row + 8 + lane_g);

#if (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
    const int tok = sorted_tok_idx[start];
    const uint4* xr_u4 = reinterpret_cast<const uint4*>(x + (long long)tok * MOE_H);
#pragma unroll
    for (int i = tid; i < 320; i += 128) {
      smem.x_full[i ^ ((i >> 3) & 3)] = xr_u4[i];
    }
    __syncthreads();

    const int lane_sx = (lane_g >> 1) & 3;
    auto dot_blk_pair = [&](uint4 wg, uint4 wu, int blk, float& dg, float& du) {
      const uint32_t wgw[4] = {wg.x, wg.y, wg.z, wg.w};
      const uint32_t wuw[4] = {wu.x, wu.y, wu.z, wu.w};
      const int base_i = blk * 4;
      float g_d = 0.0f, u_d = 0.0f;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const uint4 xq = smem.x_full[base_i + (q ^ lane_sx)];
        g_d = dot8_e2m1_bf16u4(wgw[q], xq, g_d);
        u_d = dot8_e2m1_bf16u4(wuw[q], xq, u_d);
      }
      dg = g_d;
      du = u_d;
    };

    float g_v0 = 0.0f, u_v0 = 0.0f;
    float g_v1 = 0.0f, u_v1 = 0.0f;
    float g_v2 = 0.0f, u_v2 = 0.0f;
    float g_v3 = 0.0f, u_v3 = 0.0f;
    float dg, du;

    // Step 0: blocks 0+lane_g (L0), 8+lane_g (L1); prefetch step 1 (blocks 16, 24)
    {
      uint4 wgA_n = ld_w_128(wg_row + (16 + lane_g) * 16);
      uint4 wuA_n = ld_w_128(wu_row + (16 + lane_g) * 16);
      uint4 wgB_n = ld_w_128(wg_row + (24 + lane_g) * 16);
      uint4 wuB_n = ld_w_128(wu_row + (24 + lane_g) * 16);
      uint8_t sgA_n = __ldg(sg_row + 16 + lane_g);
      uint8_t suA_n = __ldg(su_row + 16 + lane_g);
      uint8_t sgB_n = __ldg(sg_row + 24 + lane_g);
      uint8_t suB_n = __ldg(su_row + 24 + lane_g);

      dot_blk_pair(wgA, wuA, 0 + lane_g, dg, du);
      g_v0 = __fmul_rn(dg, decode_ue8m0(sgA));
      u_v0 = __fmul_rn(du, decode_ue8m0(suA));
      dot_blk_pair(wgB, wuB, 8 + lane_g, dg, du);
      g_v1 = __fmul_rn(dg, decode_ue8m0(sgB));
      u_v1 = __fmul_rn(du, decode_ue8m0(suB));

      wgA = wgA_n; wuA = wuA_n; wgB = wgB_n; wuB = wuB_n;
      sgA = sgA_n; suA = suA_n; sgB = sgB_n; suB = suB_n;
    }
    // Step 1: blocks 16+lane_g (L2), 24+lane_g (L3); prefetch step 2 (blocks 32, 40)
    {
      uint4 wgA_n = ld_w_128(wg_row + (32 + lane_g) * 16);
      uint4 wuA_n = ld_w_128(wu_row + (32 + lane_g) * 16);
      uint4 wgB_n = ld_w_128(wg_row + (40 + lane_g) * 16);
      uint4 wuB_n = ld_w_128(wu_row + (40 + lane_g) * 16);
      uint8_t sgA_n = __ldg(sg_row + 32 + lane_g);
      uint8_t suA_n = __ldg(su_row + 32 + lane_g);
      uint8_t sgB_n = __ldg(sg_row + 40 + lane_g);
      uint8_t suB_n = __ldg(su_row + 40 + lane_g);

      dot_blk_pair(wgA, wuA, 16 + lane_g, dg, du);
      g_v2 = __fmul_rn(dg, decode_ue8m0(sgA));
      u_v2 = __fmul_rn(du, decode_ue8m0(suA));
      dot_blk_pair(wgB, wuB, 24 + lane_g, dg, du);
      g_v3 = __fmul_rn(dg, decode_ue8m0(sgB));
      u_v3 = __fmul_rn(du, decode_ue8m0(suB));

      wgA = wgA_n; wuA = wuA_n; wgB = wgB_n; wuB = wuB_n;
      sgA = sgA_n; suA = suA_n; sgB = sgB_n; suB = suB_n;
    }
    // Step 2: blocks 32+lane_g (L0), 40+lane_g (L1); prefetch step 3 (blocks 48, 56)
    {
      uint4 wgA_n = ld_w_128(wg_row + (48 + lane_g) * 16);
      uint4 wuA_n = ld_w_128(wu_row + (48 + lane_g) * 16);
      uint4 wgB_n = ld_w_128(wg_row + (56 + lane_g) * 16);
      uint4 wuB_n = ld_w_128(wu_row + (56 + lane_g) * 16);
      uint8_t sgA_n = __ldg(sg_row + 48 + lane_g);
      uint8_t suA_n = __ldg(su_row + 48 + lane_g);
      uint8_t sgB_n = __ldg(sg_row + 56 + lane_g);
      uint8_t suB_n = __ldg(su_row + 56 + lane_g);

      dot_blk_pair(wgA, wuA, 32 + lane_g, dg, du);
      g_v0 = fmaf(dg, decode_ue8m0(sgA), g_v0);
      u_v0 = fmaf(du, decode_ue8m0(suA), u_v0);
      dot_blk_pair(wgB, wuB, 40 + lane_g, dg, du);
      g_v1 = fmaf(dg, decode_ue8m0(sgB), g_v1);
      u_v1 = fmaf(du, decode_ue8m0(suB), u_v1);

      wgA = wgA_n; wuA = wuA_n; wgB = wgB_n; wuB = wuB_n;
      sgA = sgA_n; suA = suA_n; sgB = sgB_n; suB = suB_n;
    }
    // Step 3: blocks 48+lane_g (L2), 56+lane_g (L3); prefetch step 4 (blocks 64, 72)
    {
      uint4 wgA_n = ld_w_128(wg_row + (64 + lane_g) * 16);
      uint4 wuA_n = ld_w_128(wu_row + (64 + lane_g) * 16);
      uint4 wgB_n = ld_w_128(wg_row + (72 + lane_g) * 16);
      uint4 wuB_n = ld_w_128(wu_row + (72 + lane_g) * 16);
      uint8_t sgA_n = __ldg(sg_row + 64 + lane_g);
      uint8_t suA_n = __ldg(su_row + 64 + lane_g);
      uint8_t sgB_n = __ldg(sg_row + 72 + lane_g);
      uint8_t suB_n = __ldg(su_row + 72 + lane_g);

      dot_blk_pair(wgA, wuA, 48 + lane_g, dg, du);
      g_v2 = fmaf(dg, decode_ue8m0(sgA), g_v2);
      u_v2 = fmaf(du, decode_ue8m0(suA), u_v2);
      dot_blk_pair(wgB, wuB, 56 + lane_g, dg, du);
      g_v3 = fmaf(dg, decode_ue8m0(sgB), g_v3);
      u_v3 = fmaf(du, decode_ue8m0(suB), u_v3);

      wgA = wgA_n; wuA = wuA_n; wgB = wgB_n; wuB = wuB_n;
      sgA = sgA_n; suA = suA_n; sgB = sgB_n; suB = suB_n;
    }
    // Step 4: blocks 64+lane_g (L0), 72+lane_g (L1)
    {
      dot_blk_pair(wgA, wuA, 64 + lane_g, dg, du);
      g_v0 = fmaf(dg, decode_ue8m0(sgA), g_v0);
      u_v0 = fmaf(du, decode_ue8m0(suA), u_v0);
      dot_blk_pair(wgB, wuB, 72 + lane_g, dg, du);
      g_v1 = fmaf(dg, decode_ue8m0(sgB), g_v1);
      u_v1 = fmaf(du, decode_ue8m0(suB), u_v1);
    }

    float g_acc = __fadd_rn(__fadd_rn(g_v0, g_v2), __fadd_rn(g_v1, g_v3));
    float u_acc = __fadd_rn(__fadd_rn(u_v0, u_v2), __fadd_rn(u_v1, u_v3));
    g_acc = reduce8_sum(g_acc);
    u_acc = reduce8_sum(u_acc);
    if (lane_g == 0) {
      float g = g_acc / (1.0f + expf(-g_acc));
      float u = u_acc;
      if (limit > 0.0f) {
        g = fminf(g, limit);
        u = fmaxf(-limit, fminf(u, limit));
      }
      s_out[0][row_in_cta] = __float2bfloat16_rn(g * u);
    }
    __syncthreads();
    if (tid < 2) {
      *reinterpret_cast<uint4*>(inter + (long long)start * MOE_I + blockIdx.x * 16 + tid * 8) =
          *reinterpret_cast<const uint4*>(&s_out[0][tid * 8]);
    }
  } else {
#if (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
    const int lane_base = lane_g * 4;
    const int lane_sx = (lane_g >> 1) & 3;

    for (int m_base = 0; m_base < cnt; m_base += 8) {
      const int bm = min(8, cnt - m_base);
      if (tid < bm) {
        s_tok[tid] = sorted_tok_idx[start + m_base + tid];
      }
      __syncthreads();

      auto run_step = [&](int blk_base, bool is_first, float (&ga)[8], float (&ua)[8]) {
        const int total_u4 = bm * 32;
        const int k_off = blk_base * 32;
        for (int idx = tid; idx < total_u4; idx += 128) {
          const int m = idx >> 5;
          const int i = idx & 31;
          smem.multi.x_tile[m][i ^ ((i >> 3) & 3)] =
              reinterpret_cast<const uint4*>(x + (long long)s_tok[m] * MOE_H + k_off)[i];
        }
        const int blk = blk_base + lane_g;
        const uint4 wg = ld_w_128(wg_row + blk * 16);
        const uint4 wu = ld_w_128(wu_row + blk * 16);
        const float sg = decode_ue8m0(__ldg(sg_row + blk));
        const float su = decode_ue8m0(__ldg(su_row + blk));
        __syncthreads();

        const uint32_t wgw[4] = {wg.x, wg.y, wg.z, wg.w};
        const uint32_t wuw[4] = {wu.x, wu.y, wu.z, wu.w};

        float bd[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          float wf[8];
          dequant8_e2m1(wgw[q], wf);
          const int x_off = lane_base + (q ^ lane_sx);
#pragma unroll
          for (int m = 0; m < 8; ++m) {
            if (m < bm) bd[m] = dot8_wf_bf16u4(wf, smem.multi.x_tile[m][x_off], bd[m]);
          }
        }
#pragma unroll
        for (int m = 0; m < 8; ++m) {
          if (m < bm) ga[m] = is_first ? __fmul_rn(bd[m], sg) : fmaf(bd[m], sg, ga[m]);
        }

#pragma unroll
        for (int m = 0; m < 8; ++m) bd[m] = 0.f;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          float wf[8];
          dequant8_e2m1(wuw[q], wf);
          const int x_off = lane_base + (q ^ lane_sx);
#pragma unroll
          for (int m = 0; m < 8; ++m) {
            if (m < bm) bd[m] = dot8_wf_bf16u4(wf, smem.multi.x_tile[m][x_off], bd[m]);
          }
        }
#pragma unroll
        for (int m = 0; m < 8; ++m) {
          if (m < bm) ua[m] = is_first ? __fmul_rn(bd[m], su) : fmaf(bd[m], su, ua[m]);
        }
        __syncthreads();
      };

      float ga[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float ua[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

      // Phase 1 (L0): blocks 0, 32, 64
#pragma unroll 1
      for (int s = 0; s < 3; ++s) run_step(0 + s * 32, s == 0, ga, ua);
#pragma unroll
      for (int m = 0; m < 8; ++m) {
        if (m < bm) {
          smem.multi.p02[0][m][tid] = ga[m];
          smem.multi.p02[1][m][tid] = ua[m];
        }
      }

      // Phase 2 (L2): blocks 16, 48 -> combine L0 + L2 into p02
#pragma unroll 1
      for (int s = 0; s < 2; ++s) run_step(16 + s * 32, s == 0, ga, ua);
#pragma unroll
      for (int m = 0; m < 8; ++m) {
        if (m < bm) {
          smem.multi.p02[0][m][tid] = __fadd_rn(smem.multi.p02[0][m][tid], ga[m]);
          smem.multi.p02[1][m][tid] = __fadd_rn(smem.multi.p02[1][m][tid], ua[m]);
        }
      }

      // Phase 3 (L1): blocks 8, 40, 72
#pragma unroll 1
      for (int s = 0; s < 3; ++s) run_step(8 + s * 32, s == 0, ga, ua);

      // Phase 4 (L3): blocks 24, 56
      float gb[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float ub[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
      for (int s = 0; s < 2; ++s) run_step(24 + s * 32, s == 0, gb, ub);

#pragma unroll
      for (int m = 0; m < 8; ++m) {
        if (m < bm) {
          const float g_tot = __fadd_rn(smem.multi.p02[0][m][tid], __fadd_rn(ga[m], gb[m]));
          const float u_tot = __fadd_rn(smem.multi.p02[1][m][tid], __fadd_rn(ua[m], ub[m]));
          const float gv = reduce8_sum(g_tot);
          const float uv = reduce8_sum(u_tot);
          if (lane_g == 0) {
            float g = gv / (1.0f + expf(-gv));
            float u = uv;
            if (limit > 0.0f) {
              g = fminf(g, limit);
              u = fmaxf(-limit, fminf(u, limit));
            }
            s_out[m][row_in_cta] = __float2bfloat16_rn(g * u);
          }
        }
      }
      __syncthreads();

      if (tid < bm * 2) {
        const int m = tid >> 1;
        const int half = tid & 1;
        const int slot = start + m_base + m;
        *reinterpret_cast<uint4*>(inter + (long long)slot * MOE_I + blockIdx.x * 16 + half * 8) =
            *reinterpret_cast<const uint4*>(&s_out[m][half * 8]);
      }
      __syncthreads();
    }
  }

#if (__CUDA_ARCH__ >= 900)
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// ----------------------------------------------------------------------------
// 4b. Full-warp MXFP4 Down GEMM2 (bit-exact to baseline)
//     - 8 lanes per output channel (4 channels/warp, 16 channels/CTA -> 32/32 lanes active!)
//     - All 3 weight blocks (3x16B + 3 scales = 15 regs) held in regs across arbitrary cnt!
//     - Exact baseline reduction tree: ((b0*sc0 + b2*sc2) + (b1*sc1 + 0.0f)) -> reduce8_sum
//     - Bank-conflict-free SMEM staging of inter (BM=4 -> 7.5 KB SMEM -> high occupancy)
//     - Coalesced 16B uint4 output stores + PDL overlap
// Grid: [160 (= 2560/16), grid_y (<= 512), 1], Block: [128, 1, 1]
// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128, 6) moe_mxfp4_down_v2(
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

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int lane_g = lane & 7;
  const int sub = lane >> 3;
  const int row_in_cta = wid * 4 + sub;
  const int n = blockIdx.x * 16 + row_in_cta;

  const long long row = (long long)e * MOE_H + n;
  const uint8_t* w_row = reinterpret_cast<const uint8_t*>(w2) + row * (MOE_I / 2);
  const uint8_t* s_row = s2 + row * (MOE_I / 32);

  // K = 768 = 24 blocks of 32 -> 3 blocks per lane (100% lane util, overlapped with gate_up via PDL!)
  const uint4 w0 = ld_w_128(w_row + (lane_g + 0) * 16);
  const uint4 w1 = ld_w_128(w_row + (lane_g + 8) * 16);
  const uint4 w2b = ld_w_128(w_row + (lane_g + 16) * 16);
  const float sc0 = decode_ue8m0(s_row[lane_g + 0]);
  const float sc1 = decode_ue8m0(s_row[lane_g + 8]);
  const float sc2 = decode_ue8m0(s_row[lane_g + 16]);

#if (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

  // 4 tokens * 24 blocks * 5 uint4 = 480 uint4 (7680 B), 0-conflict LDS.128.
  __shared__ uint4 s_inter[480];
  __shared__ int s_orig[4];
  __shared__ __align__(16) bf16 s_out[4][16];

  if (cnt == 1) {
    const uint4* src = reinterpret_cast<const uint4*>(inter + (long long)start * MOE_I);
    if (tid < 96) {
      s_inter[tid + (tid >> 2)] = src[tid];
    }
    const int orig_slot = sorted_orig_slot[start];
    __syncthreads();

    const uint32_t ww0[4] = {w0.x, w0.y, w0.z, w0.w};
    const uint32_t ww1[4] = {w1.x, w1.y, w1.z, w1.w};
    const uint32_t ww2[4] = {w2b.x, w2b.y, w2b.z, w2b.w};

    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      b0 = dot8_e2m1_bf16u4(ww0[q], s_inter[(lane_g + 0) * 5 + q], b0);
      b1 = dot8_e2m1_bf16u4(ww1[q], s_inter[(lane_g + 8) * 5 + q], b1);
      b2 = dot8_e2m1_bf16u4(ww2[q], s_inter[(lane_g + 16) * 5 + q], b2);
    }
    const float t0 = __fmul_rn(b0, sc0);
    const float t1 = __fmul_rn(b1, sc1);
    const float t2 = __fmul_rn(b2, sc2);
    float acc = __fadd_rn(__fadd_rn(t0, t2), __fadd_rn(t1, 0.0f));
    acc = reduce8_sum(acc);
    if (lane_g == 0) {
      s_out[0][row_in_cta] = __float2bfloat16_rn(acc);
    }
    __syncthreads();
    if (tid < 2) {
      *reinterpret_cast<uint4*>(expert_out + (long long)orig_slot * MOE_H + blockIdx.x * 16 + tid * 8) =
          *reinterpret_cast<const uint4*>(&s_out[0][tid * 8]);
    }
  } else {
    for (int m_base = 0; m_base < cnt; m_base += 4) {
      const int bm = min(4, cnt - m_base);
      if (tid < bm) {
        s_orig[tid] = sorted_orig_slot[start + m_base + tid];
      }
      for (int m = 0; m < bm; ++m) {
        const uint4* src = reinterpret_cast<const uint4*>(inter + (long long)(start + m_base + m) * MOE_I);
        if (tid < 96) {
          s_inter[m * 120 + tid + (tid >> 2)] = src[tid];
        }
      }
      __syncthreads();

      float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
      auto run_blk = [&](uint4 wv, float scv, int blk_idx, int mode) {
        const int blk_off = blk_idx * 5;
        const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
        float b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          float wf[8];
          dequant8_e2m1(ww[q], wf);
          const int s_off = blk_off + q;
          b0 = dot8_wf_bf16u4(wf, s_inter[0 * 120 + s_off], b0);
          if (bm > 1) b1 = dot8_wf_bf16u4(wf, s_inter[1 * 120 + s_off], b1);
          if (bm > 2) b2 = dot8_wf_bf16u4(wf, s_inter[2 * 120 + s_off], b2);
          if (bm > 3) b3 = dot8_wf_bf16u4(wf, s_inter[3 * 120 + s_off], b3);
        }
        const float p0 = __fmul_rn(b0, scv);
        const float p1 = __fmul_rn(b1, scv);
        const float p2 = __fmul_rn(b2, scv);
        const float p3 = __fmul_rn(b3, scv);
        if (mode == 0) {
          acc0 = p0;
          if (bm > 1) acc1 = p1;
          if (bm > 2) acc2 = p2;
          if (bm > 3) acc3 = p3;
        } else if (mode == 1) {
          acc0 = __fadd_rn(acc0, p0);
          if (bm > 1) acc1 = __fadd_rn(acc1, p1);
          if (bm > 2) acc2 = __fadd_rn(acc2, p2);
          if (bm > 3) acc3 = __fadd_rn(acc3, p3);
        } else {
          acc0 = __fadd_rn(acc0, __fadd_rn(p0, 0.0f));
          if (bm > 1) acc1 = __fadd_rn(acc1, __fadd_rn(p1, 0.0f));
          if (bm > 2) acc2 = __fadd_rn(acc2, __fadd_rn(p2, 0.0f));
          if (bm > 3) acc3 = __fadd_rn(acc3, __fadd_rn(p3, 0.0f));
        }
      };
      run_blk(w0, sc0, lane_g + 0, 0);
      run_blk(w2b, sc2, lane_g + 16, 1);
      run_blk(w1, sc1, lane_g + 8, 2);

      {
        const float v0 = reduce8_sum(acc0);
        if (lane_g == 0) s_out[0][row_in_cta] = __float2bfloat16_rn(v0);
        if (bm > 1) {
          const float v1 = reduce8_sum(acc1);
          if (lane_g == 0) s_out[1][row_in_cta] = __float2bfloat16_rn(v1);
        }
        if (bm > 2) {
          const float v2 = reduce8_sum(acc2);
          if (lane_g == 0) s_out[2][row_in_cta] = __float2bfloat16_rn(v2);
        }
        if (bm > 3) {
          const float v3 = reduce8_sum(acc3);
          if (lane_g == 0) s_out[3][row_in_cta] = __float2bfloat16_rn(v3);
        }
      }
      __syncthreads();

      if (tid < bm * 2) {
        const int m = tid >> 1;
        const int half = tid & 1;
        const int orig_slot = s_orig[m];
        *reinterpret_cast<uint4*>(expert_out + (long long)orig_slot * MOE_H + blockIdx.x * 16 + half * 8) =
            *reinterpret_cast<const uint4*>(&s_out[m][half * 8]);
      }
      __syncthreads();
    }
  }

#if (__CUDA_ARCH__ >= 900)
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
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

// ============================================================================
// 6. Bit-exact zero-spill high-throughput batched-expert v3 kernels (M >= 8)
//    - Preserves exact baseline 32-lane K-reduction & warp_sum order (bit_diffs == 0)
//    - Zero-mask SM121 PTX E2M1->FP16x2 dequantization + interleaved 2x4 FFMAs
//    - Software-pipelined activation prefetch + bank-conflict-free XOR-swizzled FP32 SMEM
//    - Vectorized warp shuffle reduction (reduce8_sum_vec) + PDL overlap
// ============================================================================

__device__ __forceinline__ void bf16u4_to_f32x2(uint4 u, float4& f0, float4& f1) {
  const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
  const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
  const float2 c = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
  const float2 d = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
  f0 = make_float4(a.x, a.y, b.x, b.y);
  f1 = make_float4(c.x, c.y, d.x, d.y);
}

__device__ __forceinline__ void dequant4_e2m1_lo_ptx(uint32_t ww, float (&out)[4]) {
  uint32_t h0, h1;
  asm("{\n\t"
      ".reg .b8 b0, b1, b2, b3;\n\t"
      "mov.b32 {b0, b1, b2, b3}, %2;\n\t"
      "cvt.rn.f16x2.e2m1x2 %0, b0;\n\t"
      "cvt.rn.f16x2.e2m1x2 %1, b1;\n\t"
      "}"
      : "=r"(h0), "=r"(h1)
      : "r"(ww));
  const half2 v0 = *reinterpret_cast<const half2*>(&h0);
  const half2 v1 = *reinterpret_cast<const half2*>(&h1);
  out[0] = __half2float(v0.x);
  out[1] = __half2float(v0.y);
  out[2] = __half2float(v1.x);
  out[3] = __half2float(v1.y);
}

__device__ __forceinline__ void dequant4_e2m1_hi_ptx(uint32_t ww, float (&out)[4]) {
  uint32_t h0, h1;
  asm("{\n\t"
      ".reg .b8 b0, b1, b2, b3;\n\t"
      "mov.b32 {b0, b1, b2, b3}, %2;\n\t"
      "cvt.rn.f16x2.e2m1x2 %0, b2;\n\t"
      "cvt.rn.f16x2.e2m1x2 %1, b3;\n\t"
      "}"
      : "=r"(h0), "=r"(h1)
      : "r"(ww));
  const half2 v0 = *reinterpret_cast<const half2*>(&h0);
  const half2 v1 = *reinterpret_cast<const half2*>(&h1);
  out[0] = __half2float(v0.x);
  out[1] = __half2float(v0.y);
  out[2] = __half2float(v1.x);
  out[3] = __half2float(v1.y);
}

__device__ __forceinline__ void fma2x4_interleaved(
    const float (&wf0)[4], const float (&wf1)[4],
    float4 x0, float4 x1, float4 x2, float4 x3,
    float& b00, float& b10, float& b01, float& b11,
    float& b02, float& b12, float& b03, float& b13) {
  b00 = fmaf(wf0[0], x0.x, b00); b10 = fmaf(wf1[0], x0.x, b10);
  b01 = fmaf(wf0[0], x1.x, b01); b11 = fmaf(wf1[0], x1.x, b11);
  b02 = fmaf(wf0[0], x2.x, b02); b12 = fmaf(wf1[0], x2.x, b12);
  b03 = fmaf(wf0[0], x3.x, b03); b13 = fmaf(wf1[0], x3.x, b13);

  b00 = fmaf(wf0[1], x0.y, b00); b10 = fmaf(wf1[1], x0.y, b10);
  b01 = fmaf(wf0[1], x1.y, b01); b11 = fmaf(wf1[1], x1.y, b11);
  b02 = fmaf(wf0[1], x2.y, b02); b12 = fmaf(wf1[1], x2.y, b12);
  b03 = fmaf(wf0[1], x3.y, b03); b13 = fmaf(wf1[1], x3.y, b13);

  b00 = fmaf(wf0[2], x0.z, b00); b10 = fmaf(wf1[2], x0.z, b10);
  b01 = fmaf(wf0[2], x1.z, b01); b11 = fmaf(wf1[2], x1.z, b11);
  b02 = fmaf(wf0[2], x2.z, b02); b12 = fmaf(wf1[2], x2.z, b12);
  b03 = fmaf(wf0[2], x3.z, b03); b13 = fmaf(wf1[2], x3.z, b13);

  b00 = fmaf(wf0[3], x0.w, b00); b10 = fmaf(wf1[3], x0.w, b10);
  b01 = fmaf(wf0[3], x1.w, b01); b11 = fmaf(wf1[3], x1.w, b11);
  b02 = fmaf(wf0[3], x2.w, b02); b12 = fmaf(wf1[3], x2.w, b12);
  b03 = fmaf(wf0[3], x3.w, b03); b13 = fmaf(wf1[3], x3.w, b13);
}

template <int N>
__device__ __forceinline__ void reduce8_sum_vec(float (&v)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) v[i] += __shfl_down_sync(0xffffffffu, v[i], 4);
#pragma unroll
  for (int i = 0; i < N; ++i) v[i] += __shfl_down_sync(0xffffffffu, v[i], 2);
#pragma unroll
  for (int i = 0; i < N; ++i) v[i] += __shfl_down_sync(0xffffffffu, v[i], 1);
}

// ----------------------------------------------------------------------------
// 6a. Register-resident Half-K Fused Gate+Up+SwiGLU v3 (M >= 8)
//     - 128t, BN=16, NR=2 (gate+up), BM=4, M_CHUNK=20, 24 KB SMEM -> 4 CTAs/SM = 16 warps/SM
//     - Half 0 holds 5 wg + 5 wu blocks (40 regs) -> computes p02 (L0+L2) for 20 tokens into s_p02
//     - Half 1 holds 5 wg + 5 wu blocks (40 regs) -> fuses p02 + (L1+L3) -> clamped SwiGLU -> inter
//     - Fully unrolled q=0..3, fma2x4_interleaved, SW-pipelined x prefetch, 0 spills, 0 bit diffs
// Grid: [48 (= 768/16), grid_y (<= 512), 1], Block: [128, 1, 1]
// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128, 4) moe_mxfp4_gate_up_swiglu_v3(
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

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int lane_g = lane & 7;
  const int sub = lane >> 3;
  const int ch = wid * 4 + sub;       // 0..15
  const int n_base = blockIdx.x * 16;

  const long long row_g = (long long)e * (2 * MOE_I) + n_base + ch;
  const long long row_u = row_g + MOE_I;
  const uint8_t* wg_row = reinterpret_cast<const uint8_t*>(w13) + row_g * (MOE_H / 2);
  const uint8_t* wu_row = reinterpret_cast<const uint8_t*>(w13) + row_u * (MOE_H / 2);
  const uint8_t* sg_row = s13 + row_g * (MOE_H / 32);
  const uint8_t* su_row = s13 + row_u * (MOE_H / 32);

  // 24,576 B total SMEM -> 4 CTAs/SM = 16 warps/SM on GB10
  union XOutUnion4 {
    float4 x_f32[4][8][8];            // 4,096 B
    __align__(16) bf16 out[4][16];    // 128 B
  };
  __shared__ XOutUnion4 su;
  __shared__ float s_p02[2][20][128]; // 20,480 B (gate & up p02 for 20 tokens)

  const int ld_m0 = tid >> 5;         // 0..3
  const int ld_u  = tid & 31;         // 0..31
  const int ld_b  = ld_u >> 2;        // 0..7
  const int ld_q0 = (ld_u & 3) * 2;   // 0, 2, 4, 6
  const int ld_c0 = ld_b ^ ld_q0;
  const int ld_c1 = ld_b ^ (ld_q0 + 1);

  static constexpr int HALF_SLABS[5] = {0, 4, 8, 2, 6};

  for (int m_chunk = 0; m_chunk < cnt; m_chunk += 20) {
    const int mc = min(20, cnt - m_chunk);

#pragma unroll 1
    for (int half = 0; half < 2; ++half) {
      const int blk_off = half * 8 + lane_g;
      const uint4 wg0 = __ldg(reinterpret_cast<const uint4*>(wg_row + (0 + blk_off) * 16));
      const uint4 wg1 = __ldg(reinterpret_cast<const uint4*>(wg_row + (32 + blk_off) * 16));
      const uint4 wg2 = __ldg(reinterpret_cast<const uint4*>(wg_row + (64 + blk_off) * 16));
      const uint4 wg3 = __ldg(reinterpret_cast<const uint4*>(wg_row + (16 + blk_off) * 16));
      const uint4 wg4 = __ldg(reinterpret_cast<const uint4*>(wg_row + (48 + blk_off) * 16));
      const uint4 wu0 = __ldg(reinterpret_cast<const uint4*>(wu_row + (0 + blk_off) * 16));
      const uint4 wu1 = __ldg(reinterpret_cast<const uint4*>(wu_row + (32 + blk_off) * 16));
      const uint4 wu2 = __ldg(reinterpret_cast<const uint4*>(wu_row + (64 + blk_off) * 16));
      const uint4 wu3 = __ldg(reinterpret_cast<const uint4*>(wu_row + (16 + blk_off) * 16));
      const uint4 wu4 = __ldg(reinterpret_cast<const uint4*>(wu_row + (48 + blk_off) * 16));
      const uint32_t sgp0 = static_cast<uint32_t>(__ldg(sg_row + 0 + blk_off)) |
                            (static_cast<uint32_t>(__ldg(sg_row + 32 + blk_off)) << 8) |
                            (static_cast<uint32_t>(__ldg(sg_row + 64 + blk_off)) << 16) |
                            (static_cast<uint32_t>(__ldg(sg_row + 16 + blk_off)) << 24);
      const uint32_t sgp1 = static_cast<uint32_t>(__ldg(sg_row + 48 + blk_off));
      const uint32_t sup0 = static_cast<uint32_t>(__ldg(su_row + 0 + blk_off)) |
                            (static_cast<uint32_t>(__ldg(su_row + 32 + blk_off)) << 8) |
                            (static_cast<uint32_t>(__ldg(su_row + 64 + blk_off)) << 16) |
                            (static_cast<uint32_t>(__ldg(su_row + 16 + blk_off)) << 24);
      const uint32_t sup1 = static_cast<uint32_t>(__ldg(su_row + 48 + blk_off));

      if (half == 0 && m_chunk == 0) {
#if (__CUDA_ARCH__ >= 900)
        asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
      }

      for (int m_sub = 0; m_sub < mc; m_sub += 4) {
        const int bm = min(4, mc - m_sub);
        const int abs_m = m_chunk + m_sub;
        const int tok0 = (ld_m0 < bm) ? __ldg(sorted_tok_idx + start + abs_m + ld_m0) : -1;
        uint4 xq0 = (tok0 >= 0) ? __ldg(reinterpret_cast<const uint4*>(x + (long long)tok0 * MOE_H + half * 256) + ld_u)
                                : make_uint4(0, 0, 0, 0);

        float g_acc[4] = {0.f, 0.f, 0.f, 0.f};
        float u_acc[4] = {0.f, 0.f, 0.f, 0.f};
        float g_l2[4]  = {0.f, 0.f, 0.f, 0.f};
        float u_l2[4]  = {0.f, 0.f, 0.f, 0.f};

#pragma unroll 1
        for (int step = 0; step < 5; ++step) {
          if (tok0 >= 0) {
            float4 f0, f1;
            bf16u4_to_f32x2(xq0, f0, f1);
            su.x_f32[ld_m0][ld_q0][ld_c0] = f0;
            su.x_f32[ld_m0][ld_q0 + 1][ld_c1] = f1;
          }
          __syncthreads();

          if (step < 4 && tok0 >= 0) {
            const int next_k = (HALF_SLABS[step + 1] + half) * 256;
            xq0 = __ldg(reinterpret_cast<const uint4*>(x + (long long)tok0 * MOE_H + next_k) + ld_u);
          }

          uint4 wgv, wuv;
          switch (step) {
            case 0: wgv = wg0; wuv = wu0; break;
            case 1: wgv = wg1; wuv = wu1; break;
            case 2: wgv = wg2; wuv = wu2; break;
            case 3: wgv = wg3; wuv = wu3; break;
            default: wgv = wg4; wuv = wu4; break;
          }

          float bgd[4] = {0.f, 0.f, 0.f, 0.f};
          float bud[4] = {0.f, 0.f, 0.f, 0.f};
          if (bm == 4) {
            auto do_q4 = [&](uint32_t wgw, uint32_t wuw, int q) {
              float wfg[4], wfu[4];
              {
                const int qf = q * 2;
                const int col = lane_g ^ qf;
                const float4 x0 = su.x_f32[0][qf][col];
                const float4 x1 = su.x_f32[1][qf][col];
                dequant4_e2m1_lo_ptx(wgw, wfg);
                dequant4_e2m1_lo_ptx(wuw, wfu);
                const float4 x2 = su.x_f32[2][qf][col];
                const float4 x3 = su.x_f32[3][qf][col];
                fma2x4_interleaved(wfg, wfu, x0, x1, x2, x3,
                                   bgd[0], bud[0], bgd[1], bud[1], bgd[2], bud[2], bgd[3], bud[3]);
              }
              {
                const int qf = q * 2 + 1;
                const int col = lane_g ^ qf;
                const float4 x0 = su.x_f32[0][qf][col];
                const float4 x1 = su.x_f32[1][qf][col];
                dequant4_e2m1_hi_ptx(wgw, wfg);
                dequant4_e2m1_hi_ptx(wuw, wfu);
                const float4 x2 = su.x_f32[2][qf][col];
                const float4 x3 = su.x_f32[3][qf][col];
                fma2x4_interleaved(wfg, wfu, x0, x1, x2, x3,
                                   bgd[0], bud[0], bgd[1], bud[1], bgd[2], bud[2], bgd[3], bud[3]);
              }
            };
            do_q4(wgv.x, wuv.x, 0);
            do_q4(wgv.y, wuv.y, 1);
            do_q4(wgv.z, wuv.z, 2);
            do_q4(wgv.w, wuv.w, 3);
          } else {
            auto do_qt = [&](uint32_t wgw, uint32_t wuw, int q) {
              float wfg[4], wfu[4];
              {
                const int qf = q * 2;
                const int col = lane_g ^ qf;
                dequant4_e2m1_lo_ptx(wgw, wfg);
                dequant4_e2m1_lo_ptx(wuw, wfu);
#pragma unroll
                for (int m = 0; m < 4; ++m) if (m < bm) {
                  const float4 xv = su.x_f32[m][qf][col];
                  bgd[m] = fmaf(wfg[0], xv.x, bgd[m]); bud[m] = fmaf(wfu[0], xv.x, bud[m]);
                  bgd[m] = fmaf(wfg[1], xv.y, bgd[m]); bud[m] = fmaf(wfu[1], xv.y, bud[m]);
                  bgd[m] = fmaf(wfg[2], xv.z, bgd[m]); bud[m] = fmaf(wfu[2], xv.z, bud[m]);
                  bgd[m] = fmaf(wfg[3], xv.w, bgd[m]); bud[m] = fmaf(wfu[3], xv.w, bud[m]);
                }
              }
              {
                const int qf = q * 2 + 1;
                const int col = lane_g ^ qf;
                dequant4_e2m1_hi_ptx(wgw, wfg);
                dequant4_e2m1_hi_ptx(wuw, wfu);
#pragma unroll
                for (int m = 0; m < 4; ++m) if (m < bm) {
                  const float4 xv = su.x_f32[m][qf][col];
                  bgd[m] = fmaf(wfg[0], xv.x, bgd[m]); bud[m] = fmaf(wfu[0], xv.x, bud[m]);
                  bgd[m] = fmaf(wfg[1], xv.y, bgd[m]); bud[m] = fmaf(wfu[1], xv.y, bud[m]);
                  bgd[m] = fmaf(wfg[2], xv.z, bgd[m]); bud[m] = fmaf(wfu[2], xv.z, bud[m]);
                  bgd[m] = fmaf(wfg[3], xv.w, bgd[m]); bud[m] = fmaf(wfu[3], xv.w, bud[m]);
                }
              }
            };
            do_qt(wgv.x, wuv.x, 0);
            do_qt(wgv.y, wuv.y, 1);
            do_qt(wgv.z, wuv.z, 2);
            do_qt(wgv.w, wuv.w, 3);
          }

          const float sgv = decode_ue8m0(static_cast<uint8_t>((step < 4) ? ((sgp0 >> (step * 8)) & 0xFFu) : (sgp1 & 0xFFu)));
          const float suv = decode_ue8m0(static_cast<uint8_t>((step < 4) ? ((sup0 >> (step * 8)) & 0xFFu) : (sup1 & 0xFFu)));
          if (step == 0) {
#pragma unroll
            for (int m = 0; m < 4; ++m) { g_acc[m] = __fmul_rn(bgd[m], sgv); u_acc[m] = __fmul_rn(bud[m], suv); }
          } else if (step <= 2) {
#pragma unroll
            for (int m = 0; m < 4; ++m) {
              g_acc[m] = __fadd_rn(g_acc[m], __fmul_rn(bgd[m], sgv));
              u_acc[m] = __fadd_rn(u_acc[m], __fmul_rn(bud[m], suv));
            }
          } else if (step == 3) {
#pragma unroll
            for (int m = 0; m < 4; ++m) { g_l2[m] = __fmul_rn(bgd[m], sgv); u_l2[m] = __fmul_rn(bud[m], suv); }
          } else if (half == 0) {
#pragma unroll
            for (int m = 0; m < 4; ++m) {
              if (m < bm) {
                s_p02[0][m_sub + m][tid] = __fadd_rn(g_acc[m], __fadd_rn(g_l2[m], __fmul_rn(bgd[m], sgv)));
                s_p02[1][m_sub + m][tid] = __fadd_rn(u_acc[m], __fadd_rn(u_l2[m], __fmul_rn(bud[m], suv)));
              }
            }
          } else {
#pragma unroll
            for (int m = 0; m < 4; ++m) {
              if (m < bm) {
                g_acc[m] = __fadd_rn(s_p02[0][m_sub + m][tid], __fadd_rn(g_acc[m], __fadd_rn(g_l2[m], __fmul_rn(bgd[m], sgv))));
                u_acc[m] = __fadd_rn(s_p02[1][m_sub + m][tid], __fadd_rn(u_acc[m], __fadd_rn(u_l2[m], __fmul_rn(bud[m], suv))));
              }
            }
          }
          __syncthreads();
        }

        if (half == 1) {
          reduce8_sum_vec<4>(g_acc);
          reduce8_sum_vec<4>(u_acc);
          if (lane_g == 0) {
#pragma unroll
            for (int m = 0; m < 4; ++m) if (m < bm) {
              float g = g_acc[m] / (1.0f + expf(-g_acc[m]));
              float u = u_acc[m];
              if (limit > 0.0f) {
                g = fminf(g, limit);
                u = fmaxf(-limit, fminf(u, limit));
              }
              su.out[m][ch] = __float2bfloat16_rn(g * u);
            }
          }
          __syncthreads();

          if (tid < bm * 2) {
            const int m = tid >> 1;
            const int h = tid & 1;
            const int slot = start + abs_m + m;
            *reinterpret_cast<uint4*>(inter + (long long)slot * MOE_I + n_base + h * 8) =
                *reinterpret_cast<const uint4*>(&su.out[m][h * 8]);
          }
          __syncthreads();
        }
      }
    }
  }

#if (__CUDA_ARCH__ >= 900)
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// ----------------------------------------------------------------------------
// 6b. High-occupancy SW-pipelined Down GEMM2 v3_nr2 (8 <= M <= 64)
//     - 128t, BN=32, NR=2, BM=4, 12 KB SMEM, <=96 regs -> 5 CTAs/SM = 20 warps/SM
//     - All 3 blocks of 2 rows stay in registers across arbitrary cnt (1.0x HBM weight read)
//     - All 128 threads load 3 parallel LDG.128s overlapped with compute, 0 spills, 0 bit diffs
// Grid: [80 (= 2560/32), grid_y (<= 512), 1], Block: [128, 1, 1]
// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128, 5) moe_mxfp4_down_v3_nr2(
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

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int lane_g = lane & 7;
  const int sub = lane >> 3;
  const int ch_pair = wid * 4 + sub;
  const int ch0 = ch_pair * 2;
  const int ch1 = ch0 + 1;
  const int n_base = blockIdx.x * 32;

  const long long row0 = (long long)e * MOE_H + n_base + ch0;
  const long long row1 = row0 + 1;
  const uint8_t* w_r0 = reinterpret_cast<const uint8_t*>(w2) + row0 * (MOE_I / 2);
  const uint8_t* w_r1 = reinterpret_cast<const uint8_t*>(w2) + row1 * (MOE_I / 2);
  const uint8_t* s_r0 = s2 + row0 * (MOE_I / 32);
  const uint8_t* s_r1 = s2 + row1 * (MOE_I / 32);

  const uint4 w0_0 = ld_w_128(w_r0 + (lane_g + 0) * 16);
  const uint4 w0_1 = ld_w_128(w_r0 + (lane_g + 8) * 16);
  const uint4 w0_2 = ld_w_128(w_r0 + (lane_g + 16) * 16);
  const uint4 w1_0 = ld_w_128(w_r1 + (lane_g + 0) * 16);
  const uint4 w1_1 = ld_w_128(w_r1 + (lane_g + 8) * 16);
  const uint4 w1_2 = ld_w_128(w_r1 + (lane_g + 16) * 16);
  const uint32_t sc0_p = static_cast<uint32_t>(__ldg(s_r0 + lane_g + 0)) |
                         (static_cast<uint32_t>(__ldg(s_r0 + lane_g + 8)) << 8) |
                         (static_cast<uint32_t>(__ldg(s_r0 + lane_g + 16)) << 16);
  const uint32_t sc1_p = static_cast<uint32_t>(__ldg(s_r1 + lane_g + 0)) |
                         (static_cast<uint32_t>(__ldg(s_r1 + lane_g + 8)) << 8) |
                         (static_cast<uint32_t>(__ldg(s_r1 + lane_g + 16)) << 16);

#if (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

  union InterUnion {
    float4 inter[4][3][8][8];         // 12,288 B
    __align__(16) bf16 out[4][32];    // 256 B
  };
  __shared__ InterUnion su;

  const int m0 = (tid < 96) ? 0 : 1;
  const int u0 = (tid < 96) ? tid : (tid - 96);
  const int m1 = (tid < 64) ? 1 : 2;
  const int u1 = (tid < 64) ? (tid + 32) : (tid - 64);
  const int m2 = (tid < 32) ? 2 : 3;
  const int u2 = (tid < 32) ? (tid + 64) : (tid - 32);

  auto store_u4 = [&](int m, int u, uint4 xq) {
    const int bg = u >> 5;
    const int b  = (u >> 2) & 7;
    const int q0 = (u & 3) * 2;
    float4 f0, f1;
    bf16u4_to_f32x2(xq, f0, f1);
    su.inter[m][bg][q0][b ^ q0] = f0;
    su.inter[m][bg][q0 + 1][b ^ (q0 + 1)] = f1;
  };

  const uint4* inter_u4 = reinterpret_cast<const uint4*>(inter);
  int bm_cur = min(4, cnt);
  uint4 xq0 = (m0 < bm_cur) ? __ldg(inter_u4 + (long long)(start + m0) * 96 + u0) : make_uint4(0, 0, 0, 0);
  uint4 xq1 = (m1 < bm_cur) ? __ldg(inter_u4 + (long long)(start + m1) * 96 + u1) : make_uint4(0, 0, 0, 0);
  uint4 xq2 = (m2 < bm_cur) ? __ldg(inter_u4 + (long long)(start + m2) * 96 + u2) : make_uint4(0, 0, 0, 0);

  for (int m_base = 0; m_base < cnt; m_base += 4) {
    const int bm = min(4, cnt - m_base);
    if (m0 < bm) store_u4(m0, u0, xq0);
    if (m1 < bm) store_u4(m1, u1, xq1);
    if (m2 < bm) store_u4(m2, u2, xq2);
    __syncthreads();

    if (m_base + 4 < cnt) {
      const int bm_n = min(4, cnt - (m_base + 4));
      const int base_n = start + m_base + 4;
      if (m0 < bm_n) xq0 = __ldg(inter_u4 + (long long)(base_n + m0) * 96 + u0);
      if (m1 < bm_n) xq1 = __ldg(inter_u4 + (long long)(base_n + m1) * 96 + u1);
      if (m2 < bm_n) xq2 = __ldg(inter_u4 + (long long)(base_n + m2) * 96 + u2);
    }

    float a00 = 0.f, a10 = 0.f, a01 = 0.f, a11 = 0.f;
    float a02 = 0.f, a12 = 0.f, a03 = 0.f, a13 = 0.f;

#pragma unroll 1
    for (int step = 0; step < 3; ++step) {
      const int bg = (step == 0) ? 0 : ((step == 1) ? 2 : 1);
      const uint4 wv0 = (step == 0) ? w0_0 : ((step == 1) ? w0_2 : w0_1);
      const uint4 wv1 = (step == 0) ? w1_0 : ((step == 1) ? w1_2 : w1_1);
      float b00 = 0.f, b10 = 0.f, b01 = 0.f, b11 = 0.f;
      float b02 = 0.f, b12 = 0.f, b03 = 0.f, b13 = 0.f;

      if (bm == 4) {
        auto do_q = [&](uint32_t ww0, uint32_t ww1, int q) {
          float wf0[4], wf1[4];
          {
            const int qf = q * 2;
            const int col = lane_g ^ qf;
            const float4 x0 = su.inter[0][bg][qf][col];
            const float4 x1 = su.inter[1][bg][qf][col];
            dequant4_e2m1_lo_ptx(ww0, wf0);
            dequant4_e2m1_lo_ptx(ww1, wf1);
            const float4 x2 = su.inter[2][bg][qf][col];
            const float4 x3 = su.inter[3][bg][qf][col];
            fma2x4_interleaved(wf0, wf1, x0, x1, x2, x3, b00, b10, b01, b11, b02, b12, b03, b13);
          }
          {
            const int qf = q * 2 + 1;
            const int col = lane_g ^ qf;
            const float4 x0 = su.inter[0][bg][qf][col];
            const float4 x1 = su.inter[1][bg][qf][col];
            dequant4_e2m1_hi_ptx(ww0, wf0);
            dequant4_e2m1_hi_ptx(ww1, wf1);
            const float4 x2 = su.inter[2][bg][qf][col];
            const float4 x3 = su.inter[3][bg][qf][col];
            fma2x4_interleaved(wf0, wf1, x0, x1, x2, x3, b00, b10, b01, b11, b02, b12, b03, b13);
          }
        };
        do_q(wv0.x, wv1.x, 0);
        do_q(wv0.y, wv1.y, 1);
        do_q(wv0.z, wv1.z, 2);
        do_q(wv0.w, wv1.w, 3);
      } else {
        auto do_qt = [&](uint32_t ww0, uint32_t ww1, int q) {
          float wf0[4], wf1[4];
          {
            const int qf = q * 2;
            const int col = lane_g ^ qf;
            dequant4_e2m1_lo_ptx(ww0, wf0);
            dequant4_e2m1_lo_ptx(ww1, wf1);
            const float4 x0 = su.inter[0][bg][qf][col];
            b00 = fmaf(wf0[0], x0.x, b00); b10 = fmaf(wf1[0], x0.x, b10);
            b00 = fmaf(wf0[1], x0.y, b00); b10 = fmaf(wf1[1], x0.y, b10);
            b00 = fmaf(wf0[2], x0.z, b00); b10 = fmaf(wf1[2], x0.z, b10);
            b00 = fmaf(wf0[3], x0.w, b00); b10 = fmaf(wf1[3], x0.w, b10);
            if (bm > 1) {
              const float4 x1 = su.inter[1][bg][qf][col];
              b01 = fmaf(wf0[0], x1.x, b01); b11 = fmaf(wf1[0], x1.x, b11);
              b01 = fmaf(wf0[1], x1.y, b01); b11 = fmaf(wf1[1], x1.y, b11);
              b01 = fmaf(wf0[2], x1.z, b01); b11 = fmaf(wf1[2], x1.z, b11);
              b01 = fmaf(wf0[3], x1.w, b01); b11 = fmaf(wf1[3], x1.w, b11);
            }
            if (bm > 2) {
              const float4 x2 = su.inter[2][bg][qf][col];
              b02 = fmaf(wf0[0], x2.x, b02); b12 = fmaf(wf1[0], x2.x, b12);
              b02 = fmaf(wf0[1], x2.y, b02); b12 = fmaf(wf1[1], x2.y, b12);
              b02 = fmaf(wf0[2], x2.z, b02); b12 = fmaf(wf1[2], x2.z, b12);
              b02 = fmaf(wf0[3], x2.w, b02); b12 = fmaf(wf1[3], x2.w, b12);
            }
          }
          {
            const int qf = q * 2 + 1;
            const int col = lane_g ^ qf;
            dequant4_e2m1_hi_ptx(ww0, wf0);
            dequant4_e2m1_hi_ptx(ww1, wf1);
            const float4 x0 = su.inter[0][bg][qf][col];
            b00 = fmaf(wf0[0], x0.x, b00); b10 = fmaf(wf1[0], x0.x, b10);
            b00 = fmaf(wf0[1], x0.y, b00); b10 = fmaf(wf1[1], x0.y, b10);
            b00 = fmaf(wf0[2], x0.z, b00); b10 = fmaf(wf1[2], x0.z, b10);
            b00 = fmaf(wf0[3], x0.w, b00); b10 = fmaf(wf1[3], x0.w, b10);
            if (bm > 1) {
              const float4 x1 = su.inter[1][bg][qf][col];
              b01 = fmaf(wf0[0], x1.x, b01); b11 = fmaf(wf1[0], x1.x, b11);
              b01 = fmaf(wf0[1], x1.y, b01); b11 = fmaf(wf1[1], x1.y, b11);
              b01 = fmaf(wf0[2], x1.z, b01); b11 = fmaf(wf1[2], x1.z, b11);
              b01 = fmaf(wf0[3], x1.w, b01); b11 = fmaf(wf1[3], x1.w, b11);
            }
            if (bm > 2) {
              const float4 x2 = su.inter[2][bg][qf][col];
              b02 = fmaf(wf0[0], x2.x, b02); b12 = fmaf(wf1[0], x2.x, b12);
              b02 = fmaf(wf0[1], x2.y, b02); b12 = fmaf(wf1[1], x2.y, b12);
              b02 = fmaf(wf0[2], x2.z, b02); b12 = fmaf(wf1[2], x2.z, b12);
              b02 = fmaf(wf0[3], x2.w, b02); b12 = fmaf(wf1[3], x2.w, b12);
            }
          }
        };
        do_qt(wv0.x, wv1.x, 0);
        do_qt(wv0.y, wv1.y, 1);
        do_qt(wv0.z, wv1.z, 2);
        do_qt(wv0.w, wv1.w, 3);
      }

      const float s0 = decode_ue8m0(static_cast<uint8_t>((sc0_p >> (bg * 8)) & 0xFFu));
      const float s1 = decode_ue8m0(static_cast<uint8_t>((sc1_p >> (bg * 8)) & 0xFFu));
      const float p00 = __fmul_rn(b00, s0), p10 = __fmul_rn(b10, s1);
      const float p01 = __fmul_rn(b01, s0), p11 = __fmul_rn(b11, s1);
      const float p02 = __fmul_rn(b02, s0), p12 = __fmul_rn(b12, s1);
      const float p03 = __fmul_rn(b03, s0), p13 = __fmul_rn(b13, s1);
      if (step == 0) {
        a00 = p00; a10 = p10; a01 = p01; a11 = p11;
        a02 = p02; a12 = p12; a03 = p03; a13 = p13;
      } else if (step == 1) {
        a00 = __fadd_rn(a00, p00); a10 = __fadd_rn(a10, p10);
        a01 = __fadd_rn(a01, p01); a11 = __fadd_rn(a11, p11);
        a02 = __fadd_rn(a02, p02); a12 = __fadd_rn(a12, p12);
        a03 = __fadd_rn(a03, p03); a13 = __fadd_rn(a13, p13);
      } else {
        a00 = __fadd_rn(a00, __fadd_rn(p00, 0.0f)); a10 = __fadd_rn(a10, __fadd_rn(p10, 0.0f));
        a01 = __fadd_rn(a01, __fadd_rn(p01, 0.0f)); a11 = __fadd_rn(a11, __fadd_rn(p11, 0.0f));
        a02 = __fadd_rn(a02, __fadd_rn(p02, 0.0f)); a12 = __fadd_rn(a12, __fadd_rn(p12, 0.0f));
        a03 = __fadd_rn(a03, __fadd_rn(p03, 0.0f)); a13 = __fadd_rn(a13, __fadd_rn(p13, 0.0f));
      }
    }

    __syncthreads();
    {
      float v0[4] = {a00, a01, a02, a03};
      float v1[4] = {a10, a11, a12, a13};
      reduce8_sum_vec<4>(v0);
      reduce8_sum_vec<4>(v1);
      if (lane_g == 0) {
#pragma unroll
        for (int m = 0; m < 4; ++m) if (m < bm) {
          su.out[m][ch0] = __float2bfloat16_rn(v0[m]);
          su.out[m][ch1] = __float2bfloat16_rn(v1[m]);
        }
      }
    }
    __syncthreads();

    if (tid < bm * 4) {
      const int m = tid >> 2;
      const int q = tid & 3;
      const int orig_slot = __ldg(sorted_orig_slot + start + m_base + m);
      *reinterpret_cast<uint4*>(expert_out + (long long)orig_slot * MOE_H + n_base + q * 8) =
          *reinterpret_cast<const uint4*>(&su.out[m][q * 8]);
    }
    __syncthreads();
  }

#if (__CUDA_ARCH__ >= 900)
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// ----------------------------------------------------------------------------
// 6c. Zero-spill 4-row FP32-SMEM Down GEMM2 v3_nr4 (M >= 65 / prefill)
//     - 128t, BN=64, NR=4, BM=4, 20 KB SMEM (12 KB inter + 8 KB s_acc) -> 4 CTAs/SM = 16 warps/SM
//     - 16 FFMAs per LDS.128 (2x less LSU pressure than nr2!), grid.x=40 (2x less inter L2 reads)
//     - SW-pipelined 3x parallel LDG.128, unrolled q, fma2x4, vec reduce8, 0 spills, 0 bit diffs
// Grid: [40 (= 2560/64), grid_y (<= 512), 1], Block: [128, 1, 1]
// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128, 4) moe_mxfp4_down_v3_nr4(
    const bf16* __restrict__ inter,
    const int8_t* __restrict__ w2,
    const uint8_t* __restrict__ s2,
    const int* __restrict__ active_experts,
    const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_orig_slot,
    bf16* __restrict__ expert_out) {
  const int act_idx = blockIdx.y;
  if (act_idx >= MOE_E) return;
  const int e = active_experts[act_idx];
  if (e < 0) return;

  const int start = expert_offsets[e];
  const int cnt = expert_offsets[e + 1] - start;
  if (cnt <= 0) return;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int lane_g = lane & 7;
  const int sub = lane >> 3;
  const int ch_base = (wid * 4 + sub) * 4;
  const int n_base = blockIdx.x * 64;

  const long long row0 = (long long)e * MOE_H + n_base + ch_base;
  auto ld_row = [&](int r, uint4& a, uint4& b, uint4& c, uint32_t& sp) {
    const uint8_t* wr = reinterpret_cast<const uint8_t*>(w2) + (row0 + r) * (MOE_I / 2);
    const uint8_t* sr = s2 + (row0 + r) * (MOE_I / 32);
    a = ld_w_128(wr + (lane_g + 0) * 16);
    b = ld_w_128(wr + (lane_g + 8) * 16);
    c = ld_w_128(wr + (lane_g + 16) * 16);
    sp = static_cast<uint32_t>(__ldg(sr + lane_g + 0)) |
         (static_cast<uint32_t>(__ldg(sr + lane_g + 8)) << 8) |
         (static_cast<uint32_t>(__ldg(sr + lane_g + 16)) << 16);
  };
  uint4 w00, w01, w02, w10, w11, w12, w20, w21, w22, w30, w31, w32;
  uint32_t sc0, sc1, sc2, sc3;
  ld_row(0, w00, w01, w02, sc0);
  ld_row(1, w10, w11, w12, sc1);
  ld_row(2, w20, w21, w22, sc2);
  ld_row(3, w30, w31, w32, sc3);

#if (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

  union DownF32Union4 {
    float4 x_f32[4][3][8][8];         // 12,288 B
    __align__(16) bf16 out[4][64];    // 512 B
  };
  __shared__ DownF32Union4 su;
  __shared__ float s_acc[4][4][128];  // 8,192 B (20,480 B total -> 4 CTAs/SM, 0 spills!)

  const int m0 = (tid < 96) ? 0 : 1;
  const int u0 = (tid < 96) ? tid : (tid - 96);
  const int m1 = (tid < 64) ? 1 : 2;
  const int u1 = (tid < 64) ? (tid + 32) : (tid - 64);
  const int m2 = (tid < 32) ? 2 : 3;
  const int u2 = (tid < 32) ? (tid + 64) : (tid - 32);

  auto store_u4 = [&](int m, int u, uint4 xq) {
    const int bg = u >> 5;
    const int b  = (u >> 2) & 7;
    const int q0 = (u & 3) * 2;
    float4 f0, f1;
    bf16u4_to_f32x2(xq, f0, f1);
    su.x_f32[m][bg][q0][b ^ q0] = f0;
    su.x_f32[m][bg][q0 + 1][b ^ (q0 + 1)] = f1;
  };

  const uint4* inter_u4 = reinterpret_cast<const uint4*>(inter);
  int bm0 = min(4, cnt);
  uint4 xq0 = (m0 < bm0) ? __ldg(inter_u4 + (long long)(start + m0) * 96 + u0) : make_uint4(0, 0, 0, 0);
  uint4 xq1 = (m1 < bm0) ? __ldg(inter_u4 + (long long)(start + m1) * 96 + u1) : make_uint4(0, 0, 0, 0);
  uint4 xq2 = (m2 < bm0) ? __ldg(inter_u4 + (long long)(start + m2) * 96 + u2) : make_uint4(0, 0, 0, 0);

  for (int m_base = 0; m_base < cnt; m_base += 4) {
    const int bm = min(4, cnt - m_base);
    const int bs = start + m_base;
    if (m0 < bm) store_u4(m0, u0, xq0);
    if (m1 < bm) store_u4(m1, u1, xq1);
    if (m2 < bm) store_u4(m2, u2, xq2);
    __syncthreads();

    if (m_base + 4 < cnt) {
      const int bm_n = min(4, cnt - (m_base + 4));
      const int bs_n = bs + 4;
      if (m0 < bm_n) xq0 = __ldg(inter_u4 + (long long)(bs_n + m0) * 96 + u0);
      if (m1 < bm_n) xq1 = __ldg(inter_u4 + (long long)(bs_n + m1) * 96 + u1);
      if (m2 < bm_n) xq2 = __ldg(inter_u4 + (long long)(bs_n + m2) * 96 + u2);
    }

#pragma unroll 1
    for (int step = 0; step < 3; ++step) {
      const int bg = (step == 0) ? 0 : ((step == 1) ? 2 : 1);
      const uint4 wv0 = (step == 0) ? w00 : ((step == 1) ? w02 : w01);
      const uint4 wv1 = (step == 0) ? w10 : ((step == 1) ? w12 : w11);
      const uint4 wv2 = (step == 0) ? w20 : ((step == 1) ? w22 : w21);
      const uint4 wv3 = (step == 0) ? w30 : ((step == 1) ? w32 : w31);
      float bd[4][4] = {{0}};

      if (bm == 4) {
        auto run_qf = [&](uint32_t rw0, uint32_t rw1, uint32_t rw2, uint32_t rw3, int qf, bool hi) {
          const int col = lane_g ^ qf;
          const float4 x0 = su.x_f32[0][bg][qf][col];
          const float4 x1 = su.x_f32[1][bg][qf][col];
          const float4 x2 = su.x_f32[2][bg][qf][col];
          const float4 x3 = su.x_f32[3][bg][qf][col];
          float wf0[4], wf1[4];
          if (hi) { dequant4_e2m1_hi_ptx(rw0, wf0); dequant4_e2m1_hi_ptx(rw1, wf1); }
          else    { dequant4_e2m1_lo_ptx(rw0, wf0); dequant4_e2m1_lo_ptx(rw1, wf1); }
          fma2x4_interleaved(wf0, wf1, x0, x1, x2, x3,
                             bd[0][0], bd[1][0], bd[0][1], bd[1][1], bd[0][2], bd[1][2], bd[0][3], bd[1][3]);
          if (hi) { dequant4_e2m1_hi_ptx(rw2, wf0); dequant4_e2m1_hi_ptx(rw3, wf1); }
          else    { dequant4_e2m1_lo_ptx(rw2, wf0); dequant4_e2m1_lo_ptx(rw3, wf1); }
          fma2x4_interleaved(wf0, wf1, x0, x1, x2, x3,
                             bd[2][0], bd[3][0], bd[2][1], bd[3][1], bd[2][2], bd[3][2], bd[2][3], bd[3][3]);
        };
        run_qf(wv0.x, wv1.x, wv2.x, wv3.x, 0, false);
        run_qf(wv0.x, wv1.x, wv2.x, wv3.x, 1, true);
        run_qf(wv0.y, wv1.y, wv2.y, wv3.y, 2, false);
        run_qf(wv0.y, wv1.y, wv2.y, wv3.y, 3, true);
        run_qf(wv0.z, wv1.z, wv2.z, wv3.z, 4, false);
        run_qf(wv0.z, wv1.z, wv2.z, wv3.z, 5, true);
        run_qf(wv0.w, wv1.w, wv2.w, wv3.w, 6, false);
        run_qf(wv0.w, wv1.w, wv2.w, wv3.w, 7, true);
      } else {
        auto run_qft = [&](uint32_t rw0, uint32_t rw1, uint32_t rw2, uint32_t rw3, int qf, bool hi) {
          const int col = lane_g ^ qf;
          float wf0[4], wf1[4];
          if (hi) { dequant4_e2m1_hi_ptx(rw0, wf0); dequant4_e2m1_hi_ptx(rw1, wf1); }
          else    { dequant4_e2m1_lo_ptx(rw0, wf0); dequant4_e2m1_lo_ptx(rw1, wf1); }
#pragma unroll
          for (int m = 0; m < 4; ++m) if (m < bm) {
            const float4 xv = su.x_f32[m][bg][qf][col];
            bd[0][m] = fmaf(wf0[0], xv.x, bd[0][m]); bd[1][m] = fmaf(wf1[0], xv.x, bd[1][m]);
            bd[0][m] = fmaf(wf0[1], xv.y, bd[0][m]); bd[1][m] = fmaf(wf1[1], xv.y, bd[1][m]);
            bd[0][m] = fmaf(wf0[2], xv.z, bd[0][m]); bd[1][m] = fmaf(wf1[2], xv.z, bd[1][m]);
            bd[0][m] = fmaf(wf0[3], xv.w, bd[0][m]); bd[1][m] = fmaf(wf1[3], xv.w, bd[1][m]);
          }
          if (hi) { dequant4_e2m1_hi_ptx(rw2, wf0); dequant4_e2m1_hi_ptx(rw3, wf1); }
          else    { dequant4_e2m1_lo_ptx(rw2, wf0); dequant4_e2m1_lo_ptx(rw3, wf1); }
#pragma unroll
          for (int m = 0; m < 4; ++m) if (m < bm) {
            const float4 xv = su.x_f32[m][bg][qf][col];
            bd[2][m] = fmaf(wf0[0], xv.x, bd[2][m]); bd[3][m] = fmaf(wf1[0], xv.x, bd[3][m]);
            bd[2][m] = fmaf(wf0[1], xv.y, bd[2][m]); bd[3][m] = fmaf(wf1[1], xv.y, bd[3][m]);
            bd[2][m] = fmaf(wf0[2], xv.z, bd[2][m]); bd[3][m] = fmaf(wf1[2], xv.z, bd[3][m]);
            bd[2][m] = fmaf(wf0[3], xv.w, bd[2][m]); bd[3][m] = fmaf(wf1[3], xv.w, bd[3][m]);
          }
        };
        run_qft(wv0.x, wv1.x, wv2.x, wv3.x, 0, false);
        run_qft(wv0.x, wv1.x, wv2.x, wv3.x, 1, true);
        run_qft(wv0.y, wv1.y, wv2.y, wv3.y, 2, false);
        run_qft(wv0.y, wv1.y, wv2.y, wv3.y, 3, true);
        run_qft(wv0.z, wv1.z, wv2.z, wv3.z, 4, false);
        run_qft(wv0.z, wv1.z, wv2.z, wv3.z, 5, true);
        run_qft(wv0.w, wv1.w, wv2.w, wv3.w, 6, false);
        run_qft(wv0.w, wv1.w, wv2.w, wv3.w, 7, true);
      }

      const float s_v[4] = {
          decode_ue8m0(static_cast<uint8_t>((sc0 >> (bg * 8)) & 0xFFu)),
          decode_ue8m0(static_cast<uint8_t>((sc1 >> (bg * 8)) & 0xFFu)),
          decode_ue8m0(static_cast<uint8_t>((sc2 >> (bg * 8)) & 0xFFu)),
          decode_ue8m0(static_cast<uint8_t>((sc3 >> (bg * 8)) & 0xFFu))};
#pragma unroll
      for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          const float p = __fmul_rn(bd[r][m], s_v[r]);
          if (step == 0) s_acc[r][m][tid] = p;
          else if (step == 1) s_acc[r][m][tid] = __fadd_rn(s_acc[r][m][tid], p);
          else s_acc[r][m][tid] = __fadd_rn(s_acc[r][m][tid], __fadd_rn(p, 0.0f));
        }
      }
    }

    __syncthreads();
    float a0[4], a1[4], a2[4], a3[4];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      a0[m] = s_acc[0][m][tid]; a1[m] = s_acc[1][m][tid];
      a2[m] = s_acc[2][m][tid]; a3[m] = s_acc[3][m][tid];
    }
    reduce8_sum_vec<4>(a0);
    reduce8_sum_vec<4>(a1);
    reduce8_sum_vec<4>(a2);
    reduce8_sum_vec<4>(a3);
    if (lane_g == 0) {
#pragma unroll
      for (int m = 0; m < 4; ++m) if (m < bm) {
        su.out[m][ch_base + 0] = __float2bfloat16_rn(a0[m]);
        su.out[m][ch_base + 1] = __float2bfloat16_rn(a1[m]);
        su.out[m][ch_base + 2] = __float2bfloat16_rn(a2[m]);
        su.out[m][ch_base + 3] = __float2bfloat16_rn(a3[m]);
      }
    }
    __syncthreads();

    if (tid < bm * 8) {
      const int m = tid >> 3;
      const int q = tid & 7;
      const int orig_slot = __ldg(sorted_orig_slot + bs + m);
      *reinterpret_cast<uint4*>(expert_out + (long long)orig_slot * MOE_H + n_base + q * 8) =
          *reinterpret_cast<const uint4*>(&su.out[m][q * 8]);
    }
    __syncthreads();
  }

#if (__CUDA_ARCH__ >= 900)
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// ============================================================================
// 7. Bit-exact zero-spill high-throughput v4 kernels (prefill: M >= 64 / M >= 513)
//    - gate_up_swiglu_v4_nr2_bm6: BN=32 (grid.x=24), NR=2 (4 rows/t = 16 FFMAs/LDS.128),
//      BM=6 (25% dequant overhead), 30 KB SMEM, 168 regs, 0 spills -> 3 CTAs/SM (12 warps/SM)
//    - down_v4_nr4_bm8: BN=64 (grid.x=40), NR=4 (16 FFMAs/LDS.128), BM=8 (18.75% dequant),
//      all 12 weight blocks resident in regs (1.0x HBM reads), 24 KB SMEM, 168 regs, 0 spills
// ============================================================================

extern "C" __global__ void __launch_bounds__(128, 3) moe_mxfp4_gate_up_swiglu_v4_nr2_bm6(
    const bf16* __restrict__ x,
    const int8_t* __restrict__ w13,
    const uint8_t* __restrict__ s13,
    const int* __restrict__ active_experts,
    const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_tok_idx,
    bf16* __restrict__ inter,
    float limit) {
#if (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
  const int act_idx = blockIdx.y;
  if (act_idx >= MOE_E) return;
  const int e = active_experts[act_idx];
  if (e < 0) return;

  const int start = expert_offsets[e];
  const int cnt = expert_offsets[e + 1] - start;
  if (cnt <= 0) return;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int lane_g = lane & 7;
  const int sub = lane >> 3;
  const int ch_pair = wid * 4 + sub;
  const int ch0 = ch_pair * 2;
  const int ch1 = ch0 + 1;
  const int n_base = blockIdx.x * 32;

  const long long row_g0 = (long long)e * (2 * MOE_I) + n_base + ch0;
  const long long row_g1 = row_g0 + 1;
  const long long row_u0 = row_g0 + MOE_I;
  const long long row_u1 = row_u0 + 1;

  const uint8_t* wg0_r = reinterpret_cast<const uint8_t*>(w13) + row_g0 * (MOE_H / 2);
  const uint8_t* wg1_r = reinterpret_cast<const uint8_t*>(w13) + row_g1 * (MOE_H / 2);
  const uint8_t* wu0_r = reinterpret_cast<const uint8_t*>(w13) + row_u0 * (MOE_H / 2);
  const uint8_t* wu1_r = reinterpret_cast<const uint8_t*>(w13) + row_u1 * (MOE_H / 2);
  const uint8_t* sg0_r = s13 + row_g0 * (MOE_H / 32);
  const uint8_t* sg1_r = s13 + row_g1 * (MOE_H / 32);
  const uint8_t* su0_r = s13 + row_u0 * (MOE_H / 32);
  const uint8_t* su1_r = s13 + row_u1 * (MOE_H / 32);

  union XOutU6 {
    float4 x_f32[6][8][8];          // 6,144 B
    __align__(16) bf16 out[6][32];  // 384 B
  };
  __shared__ XOutU6 su;
  __shared__ float s_p02[4][6][128]; // 12,288 B
  __shared__ float s_l1[4][6][128];  // 12,288 B (30,720 B total -> 3 CTAs/SM = 12 warps/SM)

  const int ld_m0 = tid >> 5;
  const int ld_m1 = ld_m0 + 4;
  const int ld_u  = tid & 31;
  const int ld_b  = ld_u >> 2;
  const int ld_q0 = (ld_u & 3) * 2;
  const int ld_c0 = ld_b ^ ld_q0;
  const int ld_c1 = ld_b ^ (ld_q0 + 1);

  static constexpr int SLABS[10] = {0, 4, 8, 2, 6, 1, 5, 9, 3, 7};

  for (int m_base = 0; m_base < cnt; m_base += 6) {
    const int bm = min(6, cnt - m_base);
    const int tok0 = (ld_m0 < bm) ? sorted_tok_idx[start + m_base + ld_m0] : -1;
    const int tok1 = (ld_m1 < bm) ? sorted_tok_idx[start + m_base + ld_m1] : -1;
    uint4 xq0 = (tok0 >= 0) ? __ldg(reinterpret_cast<const uint4*>(x + (long long)tok0 * MOE_H) + ld_u)
                            : make_uint4(0, 0, 0, 0);
    uint4 xq1 = (tok1 >= 0) ? __ldg(reinterpret_cast<const uint4*>(x + (long long)tok1 * MOE_H) + ld_u)
                            : make_uint4(0, 0, 0, 0);

    float l3[4][6];

#pragma unroll 1
    for (int step = 0; step < 10; ++step) {
      if (tok0 >= 0) {
        float4 f0, f1;
        bf16u4_to_f32x2(xq0, f0, f1);
        su.x_f32[ld_m0][ld_q0][ld_c0] = f0;
        su.x_f32[ld_m0][ld_q0 + 1][ld_c1] = f1;
      }
      if (tok1 >= 0) {
        float4 f0, f1;
        bf16u4_to_f32x2(xq1, f0, f1);
        su.x_f32[ld_m1][ld_q0][ld_c0] = f0;
        su.x_f32[ld_m1][ld_q0 + 1][ld_c1] = f1;
      }
      const int blk = SLABS[step] * 8 + lane_g;
      const uint4 wg0 = __ldg(reinterpret_cast<const uint4*>(wg0_r + blk * 16));
      const uint4 wg1 = __ldg(reinterpret_cast<const uint4*>(wg1_r + blk * 16));
      const uint4 wu0 = __ldg(reinterpret_cast<const uint4*>(wu0_r + blk * 16));
      const uint4 wu1 = __ldg(reinterpret_cast<const uint4*>(wu1_r + blk * 16));
      const uint32_t sp = static_cast<uint32_t>(__ldg(sg0_r + blk)) |
                          (static_cast<uint32_t>(__ldg(sg1_r + blk)) << 8) |
                          (static_cast<uint32_t>(__ldg(su0_r + blk)) << 16) |
                          (static_cast<uint32_t>(__ldg(su1_r + blk)) << 24);
      __syncthreads();

      if (step < 9) {
        const int nsl = SLABS[step + 1];
        if (tok0 >= 0) xq0 = __ldg(reinterpret_cast<const uint4*>(x + (long long)tok0 * MOE_H + nsl * 256) + ld_u);
        if (tok1 >= 0) xq1 = __ldg(reinterpret_cast<const uint4*>(x + (long long)tok1 * MOE_H + nsl * 256) + ld_u);
      }

      float bd[4][6] = {{0}};
      if (bm == 6) {
        auto run_qf = [&](uint32_t rw0, uint32_t rw1, uint32_t rw2, uint32_t rw3, int qf, bool hi) {
          const int col = lane_g ^ qf;
          float wf0[4], wf1[4], wf2[4], wf3[4];
          if (hi) {
            dequant4_e2m1_hi_ptx(rw0, wf0); dequant4_e2m1_hi_ptx(rw1, wf1);
            dequant4_e2m1_hi_ptx(rw2, wf2); dequant4_e2m1_hi_ptx(rw3, wf3);
          } else {
            dequant4_e2m1_lo_ptx(rw0, wf0); dequant4_e2m1_lo_ptx(rw1, wf1);
            dequant4_e2m1_lo_ptx(rw2, wf2); dequant4_e2m1_lo_ptx(rw3, wf3);
          }
          {
            const float4 x0 = su.x_f32[0][qf][col];
            const float4 x1 = su.x_f32[1][qf][col];
            const float4 x2 = su.x_f32[2][qf][col];
            const float4 x3 = su.x_f32[3][qf][col];
            fma2x4_interleaved(wf0, wf1, x0, x1, x2, x3,
                               bd[0][0], bd[1][0], bd[0][1], bd[1][1], bd[0][2], bd[1][2], bd[0][3], bd[1][3]);
            fma2x4_interleaved(wf2, wf3, x0, x1, x2, x3,
                               bd[2][0], bd[3][0], bd[2][1], bd[3][1], bd[2][2], bd[3][2], bd[2][3], bd[3][3]);
          }
          {
            const float4 x4 = su.x_f32[4][qf][col];
            const float4 x5 = su.x_f32[5][qf][col];
            bd[0][4] = fmaf(wf0[0], x4.x, bd[0][4]); bd[1][4] = fmaf(wf1[0], x4.x, bd[1][4]);
            bd[2][4] = fmaf(wf2[0], x4.x, bd[2][4]); bd[3][4] = fmaf(wf3[0], x4.x, bd[3][4]);
            bd[0][5] = fmaf(wf0[0], x5.x, bd[0][5]); bd[1][5] = fmaf(wf1[0], x5.x, bd[1][5]);
            bd[2][5] = fmaf(wf2[0], x5.x, bd[2][5]); bd[3][5] = fmaf(wf3[0], x5.x, bd[3][5]);

            bd[0][4] = fmaf(wf0[1], x4.y, bd[0][4]); bd[1][4] = fmaf(wf1[1], x4.y, bd[1][4]);
            bd[2][4] = fmaf(wf2[1], x4.y, bd[2][4]); bd[3][4] = fmaf(wf3[1], x4.y, bd[3][4]);
            bd[0][5] = fmaf(wf0[1], x5.y, bd[0][5]); bd[1][5] = fmaf(wf1[1], x5.y, bd[1][5]);
            bd[2][5] = fmaf(wf2[1], x5.y, bd[2][5]); bd[3][5] = fmaf(wf3[1], x5.y, bd[3][5]);

            bd[0][4] = fmaf(wf0[2], x4.z, bd[0][4]); bd[1][4] = fmaf(wf1[2], x4.z, bd[1][4]);
            bd[2][4] = fmaf(wf2[2], x4.z, bd[2][4]); bd[3][4] = fmaf(wf3[2], x4.z, bd[3][4]);
            bd[0][5] = fmaf(wf0[2], x5.z, bd[0][5]); bd[1][5] = fmaf(wf1[2], x5.z, bd[1][5]);
            bd[2][5] = fmaf(wf2[2], x5.z, bd[2][5]); bd[3][5] = fmaf(wf3[2], x5.z, bd[3][5]);

            bd[0][4] = fmaf(wf0[3], x4.w, bd[0][4]); bd[1][4] = fmaf(wf1[3], x4.w, bd[1][4]);
            bd[2][4] = fmaf(wf2[3], x4.w, bd[2][4]); bd[3][4] = fmaf(wf3[3], x4.w, bd[3][4]);
            bd[0][5] = fmaf(wf0[3], x5.w, bd[0][5]); bd[1][5] = fmaf(wf1[3], x5.w, bd[1][5]);
            bd[2][5] = fmaf(wf2[3], x5.w, bd[2][5]); bd[3][5] = fmaf(wf3[3], x5.w, bd[3][5]);
          }
        };
        run_qf(wg0.x, wg1.x, wu0.x, wu1.x, 0, false);
        run_qf(wg0.x, wg1.x, wu0.x, wu1.x, 1, true);
        run_qf(wg0.y, wg1.y, wu0.y, wu1.y, 2, false);
        run_qf(wg0.y, wg1.y, wu0.y, wu1.y, 3, true);
        run_qf(wg0.z, wg1.z, wu0.z, wu1.z, 4, false);
        run_qf(wg0.z, wg1.z, wu0.z, wu1.z, 5, true);
        run_qf(wg0.w, wg1.w, wu0.w, wu1.w, 6, false);
        run_qf(wg0.w, wg1.w, wu0.w, wu1.w, 7, true);
      } else {
        auto run_qft = [&](uint32_t rw0, uint32_t rw1, uint32_t rw2, uint32_t rw3, int qf, bool hi) {
          const int col = lane_g ^ qf;
          float wf0[4], wf1[4], wf2[4], wf3[4];
          if (hi) {
            dequant4_e2m1_hi_ptx(rw0, wf0); dequant4_e2m1_hi_ptx(rw1, wf1);
            dequant4_e2m1_hi_ptx(rw2, wf2); dequant4_e2m1_hi_ptx(rw3, wf3);
          } else {
            dequant4_e2m1_lo_ptx(rw0, wf0); dequant4_e2m1_lo_ptx(rw1, wf1);
            dequant4_e2m1_lo_ptx(rw2, wf2); dequant4_e2m1_lo_ptx(rw3, wf3);
          }
#pragma unroll
          for (int m = 0; m < 6; ++m) if (m < bm) {
            const float4 xv = su.x_f32[m][qf][col];
            bd[0][m] = fmaf(wf0[0], xv.x, bd[0][m]); bd[1][m] = fmaf(wf1[0], xv.x, bd[1][m]);
            bd[2][m] = fmaf(wf2[0], xv.x, bd[2][m]); bd[3][m] = fmaf(wf3[0], xv.x, bd[3][m]);
            bd[0][m] = fmaf(wf0[1], xv.y, bd[0][m]); bd[1][m] = fmaf(wf1[1], xv.y, bd[1][m]);
            bd[2][m] = fmaf(wf2[1], xv.y, bd[2][m]); bd[3][m] = fmaf(wf3[1], xv.y, bd[3][m]);
            bd[0][m] = fmaf(wf0[2], xv.z, bd[0][m]); bd[1][m] = fmaf(wf1[2], xv.z, bd[1][m]);
            bd[2][m] = fmaf(wf2[2], xv.z, bd[2][m]); bd[3][m] = fmaf(wf3[2], xv.z, bd[3][m]);
            bd[0][m] = fmaf(wf0[3], xv.w, bd[0][m]); bd[1][m] = fmaf(wf1[3], xv.w, bd[1][m]);
            bd[2][m] = fmaf(wf2[3], xv.w, bd[2][m]); bd[3][m] = fmaf(wf3[3], xv.w, bd[3][m]);
          }
        };
        run_qft(wg0.x, wg1.x, wu0.x, wu1.x, 0, false);
        run_qft(wg0.x, wg1.x, wu0.x, wu1.x, 1, true);
        run_qft(wg0.y, wg1.y, wu0.y, wu1.y, 2, false);
        run_qft(wg0.y, wg1.y, wu0.y, wu1.y, 3, true);
        run_qft(wg0.z, wg1.z, wu0.z, wu1.z, 4, false);
        run_qft(wg0.z, wg1.z, wu0.z, wu1.z, 5, true);
        run_qft(wg0.w, wg1.w, wu0.w, wu1.w, 6, false);
        run_qft(wg0.w, wg1.w, wu0.w, wu1.w, 7, true);
      }

      const float sc[4] = {
          decode_ue8m0(static_cast<uint8_t>(sp & 0xFFu)),
          decode_ue8m0(static_cast<uint8_t>((sp >> 8) & 0xFFu)),
          decode_ue8m0(static_cast<uint8_t>((sp >> 16) & 0xFFu)),
          decode_ue8m0(static_cast<uint8_t>((sp >> 24) & 0xFFu))};
      if (step == 0) {
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
          for (int m = 0; m < 6; ++m) s_p02[r][m][tid] = __fmul_rn(bd[r][m], sc[r]);
      } else if (step == 1 || step == 2) {
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
          for (int m = 0; m < 6; ++m) s_p02[r][m][tid] = __fadd_rn(s_p02[r][m][tid], __fmul_rn(bd[r][m], sc[r]));
      } else if (step == 3 || step == 5) {
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
          for (int m = 0; m < 6; ++m) s_l1[r][m][tid] = __fmul_rn(bd[r][m], sc[r]);
      } else if (step == 4) {
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
          for (int m = 0; m < 6; ++m)
            s_p02[r][m][tid] = __fadd_rn(s_p02[r][m][tid], __fadd_rn(s_l1[r][m][tid], __fmul_rn(bd[r][m], sc[r])));
      } else if (step == 6 || step == 7) {
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
          for (int m = 0; m < 6; ++m) s_l1[r][m][tid] = __fadd_rn(s_l1[r][m][tid], __fmul_rn(bd[r][m], sc[r]));
      } else if (step == 8) {
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
          for (int m = 0; m < 6; ++m) l3[r][m] = __fmul_rn(bd[r][m], sc[r]);
      } else {
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
          for (int m = 0; m < 6; ++m)
            l3[r][m] = __fadd_rn(s_p02[r][m][tid], __fadd_rn(s_l1[r][m][tid], __fadd_rn(l3[r][m], __fmul_rn(bd[r][m], sc[r]))));
      }
      __syncthreads();
    }

    reduce8_sum_vec<6>(l3[0]);
    reduce8_sum_vec<6>(l3[1]);
    reduce8_sum_vec<6>(l3[2]);
    reduce8_sum_vec<6>(l3[3]);
    if (lane_g == 0) {
#pragma unroll
      for (int m = 0; m < 6; ++m) if (m < bm) {
        float g0 = l3[0][m] / (1.0f + expf(-l3[0][m]));
        float u0 = l3[2][m];
        float g1 = l3[1][m] / (1.0f + expf(-l3[1][m]));
        float u1 = l3[3][m];
        if (limit > 0.0f) {
          g0 = fminf(g0, limit); u0 = fmaxf(-limit, fminf(u0, limit));
          g1 = fminf(g1, limit); u1 = fmaxf(-limit, fminf(u1, limit));
        }
        su.out[m][ch0] = __float2bfloat16_rn(g0 * u0);
        su.out[m][ch1] = __float2bfloat16_rn(g1 * u1);
      }
    }
    __syncthreads();

    if (tid < bm * 4) {
      const int m = tid >> 2;
      const int q = tid & 3;
      const int slot = start + m_base + m;
      *reinterpret_cast<uint4*>(inter + (long long)slot * MOE_I + (int)blockIdx.x * 32 + q * 8) =
          *reinterpret_cast<const uint4*>(&su.out[m][q * 8]);
    }
    __syncthreads();
  }

#if (__CUDA_ARCH__ >= 900)
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

extern "C" __global__ void __launch_bounds__(128, 3) moe_mxfp4_down_v4_nr4_bm8(
    const bf16* __restrict__ inter,
    const int8_t* __restrict__ w2,
    const uint8_t* __restrict__ s2,
    const int* __restrict__ active_experts,
    const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_orig_slot,
    bf16* __restrict__ expert_out) {
  const int act_idx = blockIdx.y;
  if (act_idx >= MOE_E) return;
  const int e = active_experts[act_idx];
  if (e < 0) return;

  const int start = expert_offsets[e];
  const int cnt = expert_offsets[e + 1] - start;
  if (cnt <= 0) return;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int lane_g = lane & 7;
  const int sub = lane >> 3;
  const int ch_base = (wid * 4 + sub) * 4;
  const int n_base = blockIdx.x * 64;

  const long long row0 = (long long)e * MOE_H + n_base + ch_base;
  auto ld_row = [&](int r, uint4& a, uint4& b, uint4& c, uint32_t& sp) {
    const uint8_t* wr = reinterpret_cast<const uint8_t*>(w2) + (row0 + r) * (MOE_I / 2);
    const uint8_t* sr = s2 + (row0 + r) * (MOE_I / 32);
    a = ld_w_128(wr + (lane_g + 0) * 16);
    b = ld_w_128(wr + (lane_g + 8) * 16);
    c = ld_w_128(wr + (lane_g + 16) * 16);
    sp = static_cast<uint32_t>(__ldg(sr + lane_g + 0)) |
         (static_cast<uint32_t>(__ldg(sr + lane_g + 8)) << 8) |
         (static_cast<uint32_t>(__ldg(sr + lane_g + 16)) << 16);
  };
  uint4 w00, w01, w02, w10, w11, w12, w20, w21, w22, w30, w31, w32;
  uint32_t sc0, sc1, sc2, sc3;
  ld_row(0, w00, w01, w02, sc0);
  ld_row(1, w10, w11, w12, sc1);
  ld_row(2, w20, w21, w22, sc2);
  ld_row(3, w30, w31, w32, sc3);

#if (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

  union DownU8 {
    float4 x_f32[8][8][8];          // 8,192 B
    __align__(16) bf16 out[8][64];  // 1,024 B
  };
  __shared__ DownU8 su;
  __shared__ float s_acc[4][8][128]; // 16,384 B (24,576 B total -> 3 CTAs/SM, 168 regs, 0 spills)

  const int ld_m0 = tid >> 5;
  const int ld_m1 = ld_m0 + 4;
  const int ld_u  = tid & 31;
  const int ld_b  = ld_u >> 2;
  const int ld_q0 = (ld_u & 3) * 2;
  const int ld_c0 = ld_b ^ ld_q0;
  const int ld_c1 = ld_b ^ (ld_q0 + 1);

  const uint4* inter_u4 = reinterpret_cast<const uint4*>(inter);
  static constexpr int BGS[3] = {0, 2, 1};

  for (int m_base = 0; m_base < cnt; m_base += 8) {
    const int bm = min(8, cnt - m_base);
    const int bs = start + m_base;
    uint4 xq0 = (ld_m0 < bm) ? inter_u4[(long long)(bs + ld_m0) * 96 + ld_u] : make_uint4(0, 0, 0, 0);
    uint4 xq1 = (ld_m1 < bm) ? inter_u4[(long long)(bs + ld_m1) * 96 + ld_u] : make_uint4(0, 0, 0, 0);

#pragma unroll 1
    for (int step = 0; step < 3; ++step) {
      if (ld_m0 < bm) {
        float4 f0, f1;
        bf16u4_to_f32x2(xq0, f0, f1);
        su.x_f32[ld_m0][ld_q0][ld_c0] = f0;
        su.x_f32[ld_m0][ld_q0 + 1][ld_c1] = f1;
      }
      if (ld_m1 < bm) {
        float4 f0, f1;
        bf16u4_to_f32x2(xq1, f0, f1);
        su.x_f32[ld_m1][ld_q0][ld_c0] = f0;
        su.x_f32[ld_m1][ld_q0 + 1][ld_c1] = f1;
      }
      __syncthreads();

      if (step < 2) {
        const int nbg = BGS[step + 1];
        if (ld_m0 < bm) xq0 = inter_u4[(long long)(bs + ld_m0) * 96 + nbg * 32 + ld_u];
        if (ld_m1 < bm) xq1 = inter_u4[(long long)(bs + ld_m1) * 96 + nbg * 32 + ld_u];
      }

      const int bg = BGS[step];
      const uint4 wv0 = (step == 0) ? w00 : ((step == 1) ? w02 : w01);
      const uint4 wv1 = (step == 0) ? w10 : ((step == 1) ? w12 : w11);
      const uint4 wv2 = (step == 0) ? w20 : ((step == 1) ? w22 : w21);
      const uint4 wv3 = (step == 0) ? w30 : ((step == 1) ? w32 : w31);

      float bd[4][8] = {{0}};
      if (bm == 8) {
        auto run_qf = [&](uint32_t rw0, uint32_t rw1, uint32_t rw2, uint32_t rw3, int qf, bool hi) {
          const int col = lane_g ^ qf;
          float wf0[4], wf1[4], wf2[4], wf3[4];
          if (hi) {
            dequant4_e2m1_hi_ptx(rw0, wf0); dequant4_e2m1_hi_ptx(rw1, wf1);
            dequant4_e2m1_hi_ptx(rw2, wf2); dequant4_e2m1_hi_ptx(rw3, wf3);
          } else {
            dequant4_e2m1_lo_ptx(rw0, wf0); dequant4_e2m1_lo_ptx(rw1, wf1);
            dequant4_e2m1_lo_ptx(rw2, wf2); dequant4_e2m1_lo_ptx(rw3, wf3);
          }
          {
            const float4 x0 = su.x_f32[0][qf][col];
            const float4 x1 = su.x_f32[1][qf][col];
            const float4 x2 = su.x_f32[2][qf][col];
            const float4 x3 = su.x_f32[3][qf][col];
            fma2x4_interleaved(wf0, wf1, x0, x1, x2, x3,
                               bd[0][0], bd[1][0], bd[0][1], bd[1][1], bd[0][2], bd[1][2], bd[0][3], bd[1][3]);
            fma2x4_interleaved(wf2, wf3, x0, x1, x2, x3,
                               bd[2][0], bd[3][0], bd[2][1], bd[3][1], bd[2][2], bd[3][2], bd[2][3], bd[3][3]);
          }
          {
            const float4 x4 = su.x_f32[4][qf][col];
            const float4 x5 = su.x_f32[5][qf][col];
            const float4 x6 = su.x_f32[6][qf][col];
            const float4 x7 = su.x_f32[7][qf][col];
            fma2x4_interleaved(wf0, wf1, x4, x5, x6, x7,
                               bd[0][4], bd[1][4], bd[0][5], bd[1][5], bd[0][6], bd[1][6], bd[0][7], bd[1][7]);
            fma2x4_interleaved(wf2, wf3, x4, x5, x6, x7,
                               bd[2][4], bd[3][4], bd[2][5], bd[3][5], bd[2][6], bd[3][6], bd[2][7], bd[3][7]);
          }
        };
        run_qf(wv0.x, wv1.x, wv2.x, wv3.x, 0, false);
        run_qf(wv0.x, wv1.x, wv2.x, wv3.x, 1, true);
        run_qf(wv0.y, wv1.y, wv2.y, wv3.y, 2, false);
        run_qf(wv0.y, wv1.y, wv2.y, wv3.y, 3, true);
        run_qf(wv0.z, wv1.z, wv2.z, wv3.z, 4, false);
        run_qf(wv0.z, wv1.z, wv2.z, wv3.z, 5, true);
        run_qf(wv0.w, wv1.w, wv2.w, wv3.w, 6, false);
        run_qf(wv0.w, wv1.w, wv2.w, wv3.w, 7, true);
      } else {
        auto run_qft = [&](uint32_t rw0, uint32_t rw1, uint32_t rw2, uint32_t rw3, int qf, bool hi) {
          const int col = lane_g ^ qf;
          float wf0[4], wf1[4], wf2[4], wf3[4];
          if (hi) {
            dequant4_e2m1_hi_ptx(rw0, wf0); dequant4_e2m1_hi_ptx(rw1, wf1);
            dequant4_e2m1_hi_ptx(rw2, wf2); dequant4_e2m1_hi_ptx(rw3, wf3);
          } else {
            dequant4_e2m1_lo_ptx(rw0, wf0); dequant4_e2m1_lo_ptx(rw1, wf1);
            dequant4_e2m1_lo_ptx(rw2, wf2); dequant4_e2m1_lo_ptx(rw3, wf3);
          }
#pragma unroll
          for (int m = 0; m < 8; ++m) if (m < bm) {
            const float4 xv = su.x_f32[m][qf][col];
            bd[0][m] = fmaf(wf0[0], xv.x, bd[0][m]); bd[1][m] = fmaf(wf1[0], xv.x, bd[1][m]);
            bd[2][m] = fmaf(wf2[0], xv.x, bd[2][m]); bd[3][m] = fmaf(wf3[0], xv.x, bd[3][m]);
            bd[0][m] = fmaf(wf0[1], xv.y, bd[0][m]); bd[1][m] = fmaf(wf1[1], xv.y, bd[1][m]);
            bd[2][m] = fmaf(wf2[1], xv.y, bd[2][m]); bd[3][m] = fmaf(wf3[1], xv.y, bd[3][m]);
            bd[0][m] = fmaf(wf0[2], xv.z, bd[0][m]); bd[1][m] = fmaf(wf1[2], xv.z, bd[1][m]);
            bd[2][m] = fmaf(wf2[2], xv.z, bd[2][m]); bd[3][m] = fmaf(wf3[2], xv.z, bd[3][m]);
            bd[0][m] = fmaf(wf0[3], xv.w, bd[0][m]); bd[1][m] = fmaf(wf1[3], xv.w, bd[1][m]);
            bd[2][m] = fmaf(wf2[3], xv.w, bd[2][m]); bd[3][m] = fmaf(wf3[3], xv.w, bd[3][m]);
          }
        };
        run_qft(wv0.x, wv1.x, wv2.x, wv3.x, 0, false);
        run_qft(wv0.x, wv1.x, wv2.x, wv3.x, 1, true);
        run_qft(wv0.y, wv1.y, wv2.y, wv3.y, 2, false);
        run_qft(wv0.y, wv1.y, wv2.y, wv3.y, 3, true);
        run_qft(wv0.z, wv1.z, wv2.z, wv3.z, 4, false);
        run_qft(wv0.z, wv1.z, wv2.z, wv3.z, 5, true);
        run_qft(wv0.w, wv1.w, wv2.w, wv3.w, 6, false);
        run_qft(wv0.w, wv1.w, wv2.w, wv3.w, 7, true);
      }

      const float s_v[4] = {
          decode_ue8m0(static_cast<uint8_t>((sc0 >> (bg * 8)) & 0xFFu)),
          decode_ue8m0(static_cast<uint8_t>((sc1 >> (bg * 8)) & 0xFFu)),
          decode_ue8m0(static_cast<uint8_t>((sc2 >> (bg * 8)) & 0xFFu)),
          decode_ue8m0(static_cast<uint8_t>((sc3 >> (bg * 8)) & 0xFFu))};
#pragma unroll
      for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int m = 0; m < 8; ++m) {
          const float p = __fmul_rn(bd[r][m], s_v[r]);
          if (step == 0) s_acc[r][m][tid] = p;
          else if (step == 1) s_acc[r][m][tid] = __fadd_rn(s_acc[r][m][tid], p);
          else s_acc[r][m][tid] = __fadd_rn(s_acc[r][m][tid], __fadd_rn(p, 0.0f));
        }
      }
      __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < 4; ++r) {
      float a[8];
#pragma unroll
      for (int m = 0; m < 8; ++m) a[m] = s_acc[r][m][tid];
      reduce8_sum_vec<8>(a);
      if (lane_g == 0) {
#pragma unroll
        for (int m = 0; m < 8; ++m) if (m < bm) {
          su.out[m][ch_base + r] = __float2bfloat16_rn(a[m]);
        }
      }
    }
    __syncthreads();

    if (tid < bm * 8) {
      const int m = tid >> 3;
      const int q = tid & 7;
      const int orig_slot = __ldg(sorted_orig_slot + bs + m);
      *reinterpret_cast<uint4*>(expert_out + (long long)orig_slot * MOE_H + n_base + q * 8) =
          *reinterpret_cast<const uint4*>(&su.out[m][q * 8]);
    }
    __syncthreads();
  }

#if (__CUDA_ARCH__ >= 900)
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// ============================================================================
// 8. Bit-exact fused route/bucket/combine kernels with full PDL overlap
//    - moe_route_bucket_m1: fuses route + scan + scatter for T==1 (0 atomics!)
//    - moe_route_noaux_tc_v2: 2-barrier warp-top8 router + PDL (T >= 2)
//    - moe_bucket_scan_scatter_fused: 1-CTA fused scan+scatter for 2 <= T <= 64
//    - moe_bucket_scan_v2 + moe_bucket_scatter_v2: 3-barrier warp scan + PDL (T >= 65)
//    - moe_combine_add_residual_pdl (T <= 32) + moe_combine_add_residual_v2 (uint4, T >= 33)
// ============================================================================

extern "C" __global__ void __launch_bounds__(256, 4) moe_route_bucket_m1(
    const float* __restrict__ logits,
    const float* __restrict__ expert_bias,
    int* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int* __restrict__ expert_offsets,
    int* __restrict__ active_experts,
    int* __restrict__ sorted_tok_idx,
    int* __restrict__ sorted_orig_slot,
    int T) {
  if (T <= 0) return;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int grp = tid >> 5;

  __shared__ float s_grp_score[MOE_NGROUP];
  __shared__ float s_cand_v[32];
  __shared__ int   s_cand_i[32];
  __shared__ float s_cand_sc[32];
  __shared__ int   s_picked[8];

  const float2* row2 = reinterpret_cast<const float2*>(logits);
  const float2* bias2 = reinterpret_cast<const float2*>(expert_bias);
  const int pair_idx = grp * 32 + lane;
  const int e0 = pair_idx * 2;
  const int e1 = e0 + 1;

  const float2 lg = __ldg(row2 + pair_idx);
  const float2 eb = __ldg(bias2 + pair_idx);
  const float sc0 = 1.0f / (1.0f + expf(-lg.x));
  const float sc1 = 1.0f / (1.0f + expf(-lg.y));
  const float b0 = sc0 + eb.x;
  const float b1 = sc1 + eb.y;

  ValIdx best1 = warp_max_idx(better({b0, e0}, {b1, e1}));
  const float top1_v = __shfl_sync(0xffffffffu, best1.v, 0);
  const int   top1_i = __shfl_sync(0xffffffffu, best1.i, 0);

  float v0 = (e0 == top1_i) ? -__builtin_inff() : b0;
  float v1 = (e1 == top1_i) ? -__builtin_inff() : b1;
  ValIdx best2 = warp_max_idx(better({v0, e0}, {v1, e1}));
  const float top2_v = __shfl_sync(0xffffffffu, best2.v, 0);
  const int   top2_i = __shfl_sync(0xffffffffu, best2.i, 0);

  if (lane == 0) {
    s_grp_score[grp] = top1_v + top2_v;
  }
  __syncthreads();

  int my_rank = -1;
  if (lane == 0) {
    float gs[MOE_NGROUP];
#pragma unroll
    for (int g = 0; g < MOE_NGROUP; ++g) gs[g] = s_grp_score[g];
#pragma unroll
    for (int k = 0; k < MOE_TOPK_GROUP; ++k) {
      int best_g = 0;
      float best_v = -__builtin_inff();
#pragma unroll
      for (int g = 0; g < MOE_NGROUP; ++g) {
        if (gs[g] > best_v) { best_v = gs[g]; best_g = g; }
      }
      if (best_g == grp) my_rank = k;
      gs[best_g] = -__builtin_inff();
    }
  }
  my_rank = __shfl_sync(0xffffffffu, my_rank, 0);

  if (my_rank >= 0) {
    const int base = my_rank * 8;
    auto fetch_sc = [&](int eid) -> float {
      const int wl = (eid & 63) >> 1;
      const float s0 = __shfl_sync(0xffffffffu, sc0, wl);
      const float s1 = __shfl_sync(0xffffffffu, sc1, wl);
      return (eid & 1) ? s1 : s0;
    };
    const float sc_top1 = fetch_sc(top1_i);
    const float sc_top2 = fetch_sc(top2_i);
    if (lane == 0) {
      s_cand_v[base + 0] = top1_v; s_cand_i[base + 0] = top1_i; s_cand_sc[base + 0] = sc_top1;
      s_cand_v[base + 1] = top2_v; s_cand_i[base + 1] = top2_i; s_cand_sc[base + 1] = sc_top2;
    }
    if (e0 == top2_i) v0 = -__builtin_inff();
    if (e1 == top2_i) v1 = -__builtin_inff();

#pragma unroll
    for (int k = 2; k < 8; ++k) {
      ValIdx wm = warp_max_idx(better({v0, e0}, {v1, e1}));
      const float wv = __shfl_sync(0xffffffffu, wm.v, 0);
      const int   wi = __shfl_sync(0xffffffffu, wm.i, 0);
      const float ws = fetch_sc(wi);
      if (e0 == wi) v0 = -__builtin_inff();
      if (e1 == wi) v1 = -__builtin_inff();
      if (lane == 0) {
        s_cand_v[base + k] = wv;
        s_cand_i[base + k] = wi;
        s_cand_sc[base + k] = ws;
      }
    }
  }
  __syncthreads();

  if (grp == 0) {
    ValIdx x = {s_cand_v[lane], s_cand_i[lane]};
    const float x_sc = s_cand_sc[lane];
    int picked_id[8];
    float picked_sc[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      ValIdx wm = warp_max_idx(x);
      const int wi = __shfl_sync(0xffffffffu, wm.i, 0);
      const unsigned mask = __ballot_sync(0xffffffffu, x.i == wi);
      const int wl = __ffs(mask) - 1;
      const float ws = __shfl_sync(0xffffffffu, x_sc, wl);
      if (lane == wl) x.v = -__builtin_inff();
      if (lane == 0) {
        picked_id[k] = wi;
        picked_sc[k] = ws;
      }
    }
    if (lane == 0) {
      float sum = 0.0f;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        sum += picked_sc[k];
        s_picked[k] = picked_id[k];
      }
      const float inv = MOE_ROUTE_SCALE / (sum + 1e-20f);
      *reinterpret_cast<int4*>(topk_ids + 0) = make_int4(picked_id[0], picked_id[1], picked_id[2], picked_id[3]);
      *reinterpret_cast<int4*>(topk_ids + 4) = make_int4(picked_id[4], picked_id[5], picked_id[6], picked_id[7]);
      *reinterpret_cast<float4*>(topk_weights + 0) = make_float4(picked_sc[0]*inv, picked_sc[1]*inv, picked_sc[2]*inv, picked_sc[3]*inv);
      *reinterpret_cast<float4*>(topk_weights + 4) = make_float4(picked_sc[4]*inv, picked_sc[5]*inv, picked_sc[6]*inv, picked_sc[7]*inv);
    }
  }
  __syncthreads();

  // Direct zero-atomic bucket offsets + active_experts + sorted_tok_idx/orig_slot for T==1
  const int id0 = tid;
  const int id1 = tid + 256;
  int c0 = 0, c1 = 0;
  int m0 = -1, m1 = -1;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int pe = s_picked[k];
    if (pe < id0) ++c0;
    else if (pe == id0) m0 = k;
    if (pe < id1) ++c1;
    else if (pe == id1) m1 = k;
  }
  expert_offsets[id0] = c0;
  expert_offsets[id1] = c1;
  if (tid == 0) expert_offsets[MOE_E] = MOE_TOPK;

  if (m0 >= 0) {
    active_experts[c0] = id0;
    sorted_tok_idx[c0] = 0;
    sorted_orig_slot[c0] = m0;
  }
  if (m1 >= 0) {
    active_experts[c1] = id1;
    sorted_tok_idx[c1] = 0;
    sorted_orig_slot[c1] = m1;
  }
  if (id0 >= MOE_TOPK) active_experts[id0] = -1;
  active_experts[id1] = -1;
}

extern "C" __global__ void __launch_bounds__(256, 4) moe_route_bucket_m1_meta(
    const float* __restrict__ logits,
    const float* __restrict__ expert_bias,
    int* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int* __restrict__ expert_offsets,
    int* __restrict__ active_experts,
    int* __restrict__ sorted_tok_idx,
    int* __restrict__ sorted_orig_slot,
    int* __restrict__ moe_meta,
    int T) {
  if (T <= 0) return;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int grp = tid >> 5;

  __shared__ float s_grp_score[MOE_NGROUP];
  __shared__ float s_cand_v[32];
  __shared__ int   s_cand_i[32];
  __shared__ float s_cand_sc[32];
  __shared__ int   s_picked[8];

  const float2* row2 = reinterpret_cast<const float2*>(logits);
  const float2* bias2 = reinterpret_cast<const float2*>(expert_bias);
  const int pair_idx = grp * 32 + lane;
  const int e0 = pair_idx * 2;
  const int e1 = e0 + 1;

  const float2 lg = __ldg(row2 + pair_idx);
  const float2 eb = __ldg(bias2 + pair_idx);
  const float sc0 = 1.0f / (1.0f + expf(-lg.x));
  const float sc1 = 1.0f / (1.0f + expf(-lg.y));
  const float b0 = sc0 + eb.x;
  const float b1 = sc1 + eb.y;

  ValIdx best1 = warp_max_idx(better({b0, e0}, {b1, e1}));
  const float top1_v = __shfl_sync(0xffffffffu, best1.v, 0);
  const int   top1_i = __shfl_sync(0xffffffffu, best1.i, 0);

  float v0 = (e0 == top1_i) ? -__builtin_inff() : b0;
  float v1 = (e1 == top1_i) ? -__builtin_inff() : b1;
  ValIdx best2 = warp_max_idx(better({v0, e0}, {v1, e1}));
  const float top2_v = __shfl_sync(0xffffffffu, best2.v, 0);
  const int   top2_i = __shfl_sync(0xffffffffu, best2.i, 0);

  if (lane == 0) s_grp_score[grp] = top1_v + top2_v;
  __syncthreads();

  int my_rank = -1;
  if (lane == 0) {
    float gs[MOE_NGROUP];
#pragma unroll
    for (int g = 0; g < MOE_NGROUP; ++g) gs[g] = s_grp_score[g];
#pragma unroll
    for (int k = 0; k < MOE_TOPK_GROUP; ++k) {
      int best_g = 0;
      float best_v = -__builtin_inff();
#pragma unroll
      for (int g = 0; g < MOE_NGROUP; ++g) {
        if (gs[g] > best_v) { best_v = gs[g]; best_g = g; }
      }
      if (best_g == grp) my_rank = k;
      gs[best_g] = -__builtin_inff();
    }
  }
  my_rank = __shfl_sync(0xffffffffu, my_rank, 0);

  if (my_rank >= 0) {
    const int base = my_rank * 8;
    auto fetch_sc = [&](int eid) -> float {
      const int wl = (eid & 63) >> 1;
      const float s0 = __shfl_sync(0xffffffffu, sc0, wl);
      const float s1 = __shfl_sync(0xffffffffu, sc1, wl);
      return (eid & 1) ? s1 : s0;
    };
    const float sc_top1 = fetch_sc(top1_i);
    const float sc_top2 = fetch_sc(top2_i);
    if (lane == 0) {
      s_cand_v[base + 0] = top1_v; s_cand_i[base + 0] = top1_i; s_cand_sc[base + 0] = sc_top1;
      s_cand_v[base + 1] = top2_v; s_cand_i[base + 1] = top2_i; s_cand_sc[base + 1] = sc_top2;
    }
    if (e0 == top2_i) v0 = -__builtin_inff();
    if (e1 == top2_i) v1 = -__builtin_inff();
#pragma unroll
    for (int k = 2; k < 8; ++k) {
      ValIdx wm = warp_max_idx(better({v0, e0}, {v1, e1}));
      const float wv = __shfl_sync(0xffffffffu, wm.v, 0);
      const int   wi = __shfl_sync(0xffffffffu, wm.i, 0);
      const float ws = fetch_sc(wi);
      if (e0 == wi) v0 = -__builtin_inff();
      if (e1 == wi) v1 = -__builtin_inff();
      if (lane == 0) {
        s_cand_v[base + k] = wv;
        s_cand_i[base + k] = wi;
        s_cand_sc[base + k] = ws;
      }
    }
  }
  __syncthreads();

  if (grp == 0) {
    ValIdx x = {s_cand_v[lane], s_cand_i[lane]};
    const float x_sc = s_cand_sc[lane];
    int picked_id[8];
    float picked_sc[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      ValIdx wm = warp_max_idx(x);
      const int wi = __shfl_sync(0xffffffffu, wm.i, 0);
      const unsigned mask = __ballot_sync(0xffffffffu, x.i == wi);
      const int wl = __ffs(mask) - 1;
      const float ws = __shfl_sync(0xffffffffu, x_sc, wl);
      if (lane == wl) x.v = -__builtin_inff();
      if (lane == 0) { picked_id[k] = wi; picked_sc[k] = ws; }
    }
    if (lane == 0) {
      float sum = 0.0f;
#pragma unroll
      for (int k = 0; k < 8; ++k) { sum += picked_sc[k]; s_picked[k] = picked_id[k]; }
      const float inv = MOE_ROUTE_SCALE / (sum + 1e-20f);
      *reinterpret_cast<int4*>(topk_ids + 0) = make_int4(picked_id[0], picked_id[1], picked_id[2], picked_id[3]);
      *reinterpret_cast<int4*>(topk_ids + 4) = make_int4(picked_id[4], picked_id[5], picked_id[6], picked_id[7]);
      *reinterpret_cast<float4*>(topk_weights + 0) = make_float4(picked_sc[0]*inv, picked_sc[1]*inv, picked_sc[2]*inv, picked_sc[3]*inv);
      *reinterpret_cast<float4*>(topk_weights + 4) = make_float4(picked_sc[4]*inv, picked_sc[5]*inv, picked_sc[6]*inv, picked_sc[7]*inv);
    }
  }
  __syncthreads();

  const int id0 = tid;
  const int id1 = tid + 256;
  int c0 = 0, c1 = 0;
  int m0 = -1, m1 = -1;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int pe = s_picked[k];
    if (pe < id0) ++c0;
    else if (pe == id0) m0 = k;
    if (pe < id1) ++c1;
    else if (pe == id1) m1 = k;
  }
  expert_offsets[id0] = c0;
  expert_offsets[id1] = c1;
  if (tid == 0) {
    expert_offsets[MOE_E] = MOE_TOPK;
    moe_meta[0] = MOE_TOPK;
    moe_meta[1] = 0;
    moe_meta[2] = 0;
    moe_meta[3] = 0;
  }
  if (m0 >= 0) {
    active_experts[c0] = id0;
    sorted_tok_idx[c0] = 0;
    sorted_orig_slot[c0] = m0;
  }
  if (m1 >= 0) {
    active_experts[c1] = id1;
    sorted_tok_idx[c1] = 0;
    sorted_orig_slot[c1] = m1;
  }
  if (id0 >= MOE_TOPK) active_experts[id0] = -1;
  active_experts[id1] = -1;
#if (__CUDA_ARCH__ >= 900)
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

extern "C" __global__ void __launch_bounds__(256, 4) moe_route_noaux_tc_v2(
    const float* __restrict__ logits,
    const float* __restrict__ expert_bias,
    int* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int T) {
  const int t = blockIdx.x;
  if (t >= T) return;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int grp = tid >> 5;

  __shared__ float s_grp_score[MOE_NGROUP];
  __shared__ float s_cand_v[32];
  __shared__ int   s_cand_i[32];
  __shared__ float s_cand_sc[32];

  const float2* row2 = reinterpret_cast<const float2*>(logits + (long long)t * MOE_E);
  const float2* bias2 = reinterpret_cast<const float2*>(expert_bias);
  const int pair_idx = grp * 32 + lane;
  const int e0 = pair_idx * 2;
  const int e1 = e0 + 1;

  const float2 eb = __ldg(bias2 + pair_idx);
#if (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
  const float2 lg = row2[pair_idx];
  const float sc0 = 1.0f / (1.0f + expf(-lg.x));
  const float sc1 = 1.0f / (1.0f + expf(-lg.y));
  const float b0 = sc0 + eb.x;
  const float b1 = sc1 + eb.y;

  ValIdx best1 = warp_max_idx(better({b0, e0}, {b1, e1}));
  const float top1_v = __shfl_sync(0xffffffffu, best1.v, 0);
  const int   top1_i = __shfl_sync(0xffffffffu, best1.i, 0);

  float v0 = (e0 == top1_i) ? -__builtin_inff() : b0;
  float v1 = (e1 == top1_i) ? -__builtin_inff() : b1;
  ValIdx best2 = warp_max_idx(better({v0, e0}, {v1, e1}));
  const float top2_v = __shfl_sync(0xffffffffu, best2.v, 0);
  const int   top2_i = __shfl_sync(0xffffffffu, best2.i, 0);

  if (lane == 0) {
    s_grp_score[grp] = top1_v + top2_v;
  }
  __syncthreads();

  int my_rank = -1;
  if (lane == 0) {
    float gs[MOE_NGROUP];
#pragma unroll
    for (int g = 0; g < MOE_NGROUP; ++g) gs[g] = s_grp_score[g];
#pragma unroll
    for (int k = 0; k < MOE_TOPK_GROUP; ++k) {
      int best_g = 0;
      float best_v = -__builtin_inff();
#pragma unroll
      for (int g = 0; g < MOE_NGROUP; ++g) {
        if (gs[g] > best_v) { best_v = gs[g]; best_g = g; }
      }
      if (best_g == grp) my_rank = k;
      gs[best_g] = -__builtin_inff();
    }
  }
  my_rank = __shfl_sync(0xffffffffu, my_rank, 0);

  if (my_rank >= 0) {
    const int base = my_rank * 8;
    auto fetch_sc = [&](int eid) -> float {
      const int wl = (eid & 63) >> 1;
      const float s0 = __shfl_sync(0xffffffffu, sc0, wl);
      const float s1 = __shfl_sync(0xffffffffu, sc1, wl);
      return (eid & 1) ? s1 : s0;
    };
    const float sc_top1 = fetch_sc(top1_i);
    const float sc_top2 = fetch_sc(top2_i);
    if (lane == 0) {
      s_cand_v[base + 0] = top1_v; s_cand_i[base + 0] = top1_i; s_cand_sc[base + 0] = sc_top1;
      s_cand_v[base + 1] = top2_v; s_cand_i[base + 1] = top2_i; s_cand_sc[base + 1] = sc_top2;
    }
    if (e0 == top2_i) v0 = -__builtin_inff();
    if (e1 == top2_i) v1 = -__builtin_inff();

#pragma unroll
    for (int k = 2; k < 8; ++k) {
      ValIdx wm = warp_max_idx(better({v0, e0}, {v1, e1}));
      const float wv = __shfl_sync(0xffffffffu, wm.v, 0);
      const int   wi = __shfl_sync(0xffffffffu, wm.i, 0);
      const float ws = fetch_sc(wi);
      if (e0 == wi) v0 = -__builtin_inff();
      if (e1 == wi) v1 = -__builtin_inff();
      if (lane == 0) {
        s_cand_v[base + k] = wv;
        s_cand_i[base + k] = wi;
        s_cand_sc[base + k] = ws;
      }
    }
  }
  __syncthreads();

  if (grp == 0) {
    ValIdx x = {s_cand_v[lane], s_cand_i[lane]};
    const float x_sc = s_cand_sc[lane];
    int picked_id[8];
    float picked_sc[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      ValIdx wm = warp_max_idx(x);
      const int wi = __shfl_sync(0xffffffffu, wm.i, 0);
      const unsigned mask = __ballot_sync(0xffffffffu, x.i == wi);
      const int wl = __ffs(mask) - 1;
      const float ws = __shfl_sync(0xffffffffu, x_sc, wl);
      if (lane == wl) x.v = -__builtin_inff();
      if (lane == 0) {
        picked_id[k] = wi;
        picked_sc[k] = ws;
      }
    }
    if (lane == 0) {
      float sum = 0.0f;
#pragma unroll
      for (int k = 0; k < 8; ++k) sum += picked_sc[k];
      const float inv = MOE_ROUTE_SCALE / (sum + 1e-20f);
      int* out_i = topk_ids + (long long)t * MOE_TOPK;
      float* out_w = topk_weights + (long long)t * MOE_TOPK;
      *reinterpret_cast<int4*>(out_i + 0) = make_int4(picked_id[0], picked_id[1], picked_id[2], picked_id[3]);
      *reinterpret_cast<int4*>(out_i + 4) = make_int4(picked_id[4], picked_id[5], picked_id[6], picked_id[7]);
      *reinterpret_cast<float4*>(out_w + 0) = make_float4(picked_sc[0]*inv, picked_sc[1]*inv, picked_sc[2]*inv, picked_sc[3]*inv);
      *reinterpret_cast<float4*>(out_w + 4) = make_float4(picked_sc[4]*inv, picked_sc[5]*inv, picked_sc[6]*inv, picked_sc[7]*inv);
    }
  }
#if (__CUDA_ARCH__ >= 900)
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

extern "C" __global__ void __launch_bounds__(512, 1) moe_bucket_scan_scatter_fused(
    const int* __restrict__ topk_ids,
    int* __restrict__ expert_offsets,
    int* __restrict__ active_experts,
    int* __restrict__ sorted_tok_idx,
    int* __restrict__ sorted_orig_slot,
    int T) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;

  __shared__ int s_cnt[MOE_E];
  __shared__ int s_warp_off[16];
  __shared__ int s_warp_act[16];
  __shared__ int s_total_act;

  s_cnt[tid] = 0;
  __syncthreads();

#if (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

  const int total = T * MOE_TOPK;
  const int my_e = (tid < total) ? topk_ids[tid] : -1;
  const int local_rank = (my_e >= 0) ? atomicAdd(&s_cnt[my_e], 1) : 0;
  __syncthreads();

  const int c = s_cnt[tid];
  int off = c;
  int act = (c > 0) ? 1 : 0;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int vo = __shfl_up_sync(0xffffffffu, off, d);
    const int va = __shfl_up_sync(0xffffffffu, act, d);
    if (lane >= d) { off += vo; act += va; }
  }
  if (lane == 31) {
    s_warp_off[wid] = off;
    s_warp_act[wid] = act;
  }
  __syncthreads();

  if (wid == 0) {
    int wo = (lane < 16) ? s_warp_off[lane] : 0;
    int wa = (lane < 16) ? s_warp_act[lane] : 0;
    const int own_o = wo;
    const int own_a = wa;
#pragma unroll
    for (int d = 1; d < 16; d <<= 1) {
      const int vo = __shfl_up_sync(0xffffffffu, wo, d);
      const int va = __shfl_up_sync(0xffffffffu, wa, d);
      if (lane >= d) { wo += vo; wa += va; }
    }
    if (lane < 16) {
      s_warp_off[lane] = wo - own_o;
      s_warp_act[lane] = wa - own_a;
    }
    if (lane == 15) s_total_act = wa;
  }
  __syncthreads();

  const int exc_off = (off - c) + s_warp_off[wid];
  s_cnt[tid] = exc_off;
  expert_offsets[tid] = exc_off;
  if (tid == MOE_E - 1) expert_offsets[MOE_E] = total;
  if (c > 0) active_experts[(act - 1) + s_warp_act[wid]] = tid;
  if (tid >= s_total_act) active_experts[tid] = -1;
  __syncthreads();

  if (my_e >= 0) {
    const int dst = s_cnt[my_e] + local_rank;
    sorted_tok_idx[dst] = tid >> 3;
    sorted_orig_slot[dst] = tid;
  }
}

extern "C" __global__ void __launch_bounds__(512, 1) moe_bucket_scan_scatter_fused_meta(
    const int* __restrict__ topk_ids,
    int* __restrict__ expert_offsets,
    int* __restrict__ active_experts,
    int* __restrict__ sorted_tok_idx,
    int* __restrict__ sorted_orig_slot,
    int* __restrict__ moe_meta,
    int T) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;

  __shared__ int s_cnt[MOE_E];
  __shared__ int s_warp_off[16];
  __shared__ int s_warp_act[16];
  __shared__ int s_total_act;

  s_cnt[tid] = 0;
  __syncthreads();

#if (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

  const int total = T * MOE_TOPK;
  const int my_e = (tid < total) ? topk_ids[tid] : -1;
  const int local_rank = (my_e >= 0) ? atomicAdd(&s_cnt[my_e], 1) : 0;
  __syncthreads();

  const int c = s_cnt[tid];
  int off = c;
  int act = (c > 0) ? 1 : 0;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int vo = __shfl_up_sync(0xffffffffu, off, d);
    const int va = __shfl_up_sync(0xffffffffu, act, d);
    if (lane >= d) { off += vo; act += va; }
  }
  if (lane == 31) {
    s_warp_off[wid] = off;
    s_warp_act[wid] = act;
  }
  __syncthreads();

  if (wid == 0) {
    int wo = (lane < 16) ? s_warp_off[lane] : 0;
    int wa = (lane < 16) ? s_warp_act[lane] : 0;
    const int own_o = wo;
    const int own_a = wa;
#pragma unroll
    for (int d = 1; d < 16; d <<= 1) {
      const int vo = __shfl_up_sync(0xffffffffu, wo, d);
      const int va = __shfl_up_sync(0xffffffffu, wa, d);
      if (lane >= d) { wo += vo; wa += va; }
    }
    if (lane < 16) {
      s_warp_off[lane] = wo - own_o;
      s_warp_act[lane] = wa - own_a;
    }
    if (lane == 15) {
      s_total_act = wa;
      moe_meta[0] = wa;
      moe_meta[1] = 0;
      moe_meta[2] = 0;
      moe_meta[3] = 0;
    }
  }
  __syncthreads();

  const int exc_off = (off - c) + s_warp_off[wid];
  s_cnt[tid] = exc_off;
  expert_offsets[tid] = exc_off;
  if (tid == MOE_E - 1) expert_offsets[MOE_E] = total;
  if (c > 0) active_experts[(act - 1) + s_warp_act[wid]] = tid;
  if (tid >= s_total_act) active_experts[tid] = -1;
  __syncthreads();

  if (my_e >= 0) {
    const int dst = s_cnt[my_e] + local_rank;
    sorted_tok_idx[dst] = tid >> 3;
    sorted_orig_slot[dst] = tid;
  }
#if (__CUDA_ARCH__ >= 900)
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

extern "C" __global__ void __launch_bounds__(512, 1) moe_bucket_scan_v2(
    const int* __restrict__ topk_ids,
    int* __restrict__ expert_offsets,
    int* __restrict__ expert_write_pos,
    int* __restrict__ active_experts,
    int T) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;

  __shared__ int s_cnt[MOE_E];
  __shared__ int s_warp_off[16];
  __shared__ int s_warp_act[16];
  __shared__ int s_total_act;

  s_cnt[tid] = 0;
  __syncthreads();

#if (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

  const int total_v4 = T * 2;
  const int4* topk_v4 = reinterpret_cast<const int4*>(topk_ids);
  for (int i = tid; i < total_v4; i += MOE_E) {
    const int4 v = topk_v4[i];
    atomicAdd(&s_cnt[v.x], 1);
    atomicAdd(&s_cnt[v.y], 1);
    atomicAdd(&s_cnt[v.z], 1);
    atomicAdd(&s_cnt[v.w], 1);
  }
  __syncthreads();

  const int c = s_cnt[tid];
  int off = c;
  int act = (c > 0) ? 1 : 0;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int vo = __shfl_up_sync(0xffffffffu, off, d);
    const int va = __shfl_up_sync(0xffffffffu, act, d);
    if (lane >= d) { off += vo; act += va; }
  }
  if (lane == 31) {
    s_warp_off[wid] = off;
    s_warp_act[wid] = act;
  }
  __syncthreads();

  if (wid == 0) {
    int wo = (lane < 16) ? s_warp_off[lane] : 0;
    int wa = (lane < 16) ? s_warp_act[lane] : 0;
    const int own_o = wo;
    const int own_a = wa;
#pragma unroll
    for (int d = 1; d < 16; d <<= 1) {
      const int vo = __shfl_up_sync(0xffffffffu, wo, d);
      const int va = __shfl_up_sync(0xffffffffu, wa, d);
      if (lane >= d) { wo += vo; wa += va; }
    }
    if (lane < 16) {
      s_warp_off[lane] = wo - own_o;
      s_warp_act[lane] = wa - own_a;
    }
    if (lane == 15) s_total_act = wa;
  }
  __syncthreads();

  const int exc_off = (off - c) + s_warp_off[wid];
  expert_offsets[tid] = exc_off;
  expert_write_pos[tid] = exc_off;
  if (tid == MOE_E - 1) expert_offsets[MOE_E] = off + s_warp_off[wid];
  if (c > 0) active_experts[(act - 1) + s_warp_act[wid]] = tid;
  if (tid >= s_total_act) active_experts[tid] = -1;

#if (__CUDA_ARCH__ >= 900)
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

extern "C" __global__ void __launch_bounds__(512, 1) moe_bucket_scan_v2_meta(
    const int* __restrict__ topk_ids,
    int* __restrict__ expert_offsets,
    int* __restrict__ expert_write_pos,
    int* __restrict__ active_experts,
    int* __restrict__ moe_meta,
    int T) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;

  __shared__ int s_cnt[MOE_E];
  __shared__ int s_warp_off[16];
  __shared__ int s_warp_act[16];
  __shared__ int s_total_act;

  s_cnt[tid] = 0;
  __syncthreads();

#if (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

  const int total_v4 = T * 2;
  const int4* topk_v4 = reinterpret_cast<const int4*>(topk_ids);
  for (int i = tid; i < total_v4; i += MOE_E) {
    const int4 v = topk_v4[i];
    atomicAdd(&s_cnt[v.x], 1);
    atomicAdd(&s_cnt[v.y], 1);
    atomicAdd(&s_cnt[v.z], 1);
    atomicAdd(&s_cnt[v.w], 1);
  }
  __syncthreads();

  const int c = s_cnt[tid];
  int off = c;
  int act = (c > 0) ? 1 : 0;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int vo = __shfl_up_sync(0xffffffffu, off, d);
    const int va = __shfl_up_sync(0xffffffffu, act, d);
    if (lane >= d) { off += vo; act += va; }
  }
  if (lane == 31) {
    s_warp_off[wid] = off;
    s_warp_act[wid] = act;
  }
  __syncthreads();

  if (wid == 0) {
    int wo = (lane < 16) ? s_warp_off[lane] : 0;
    int wa = (lane < 16) ? s_warp_act[lane] : 0;
    const int own_o = wo;
    const int own_a = wa;
#pragma unroll
    for (int d = 1; d < 16; d <<= 1) {
      const int vo = __shfl_up_sync(0xffffffffu, wo, d);
      const int va = __shfl_up_sync(0xffffffffu, wa, d);
      if (lane >= d) { wo += vo; wa += va; }
    }
    if (lane < 16) {
      s_warp_off[lane] = wo - own_o;
      s_warp_act[lane] = wa - own_a;
    }
    if (lane == 15) {
      s_total_act = wa;
      moe_meta[0] = wa;
      moe_meta[1] = 0;
      moe_meta[2] = 0;
      moe_meta[3] = 0;
    }
  }
  __syncthreads();

  const int exc_off = (off - c) + s_warp_off[wid];
  expert_offsets[tid] = exc_off;
  expert_write_pos[tid] = exc_off;
  if (tid == MOE_E - 1) expert_offsets[MOE_E] = off + s_warp_off[wid];
  if (c > 0) active_experts[(act - 1) + s_warp_act[wid]] = tid;
  if (tid >= s_total_act) active_experts[tid] = -1;

#if (__CUDA_ARCH__ >= 900)
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

extern "C" __global__ void moe_bucket_scatter_v2(
    const int* __restrict__ topk_ids,
    int* __restrict__ expert_write_pos,
    int* __restrict__ sorted_tok_idx,
    int* __restrict__ sorted_orig_slot,
    int T) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = T * MOE_TOPK;
  const int e = (idx < total) ? topk_ids[idx] : -1;
#if (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
  if (e >= 0) {
    const int dst = atomicAdd(&expert_write_pos[e], 1);
    sorted_tok_idx[dst] = idx >> 3;
    sorted_orig_slot[dst] = idx;
  }
#if (__CUDA_ARCH__ >= 900)
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

extern "C" __global__ void moe_combine_add_residual_pdl(
    bf16* __restrict__ residual,
    const bf16* __restrict__ expert_out,
    const float* __restrict__ topk_weights,
    const bf16* __restrict__ shared_out,
    int T) {
  const int t = blockIdx.x;
  const int d = blockIdx.y * blockDim.x + threadIdx.x;
  if (t >= T || d >= MOE_H) return;

  const float* w = topk_weights + (long long)t * MOE_TOPK;
  const bf16* eo = expert_out + (long long)t * MOE_TOPK * MOE_H + d;
  float sum = 0.0f;
#pragma unroll
  for (int k = 0; k < MOE_TOPK; ++k) {
    sum = fmaf(__ldg(w + k), __bfloat162float(__ldg(eo + (long long)k * MOE_H)), sum);
  }
  const long long idx = (long long)t * MOE_H + d;
  const float res_v = __bfloat162float(residual[idx]);
#if (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
  const float total = (res_v + sum) + __bfloat162float(shared_out[idx]);
  residual[idx] = __float2bfloat16_rn(total);
}

extern "C" __global__ void moe_combine_add_residual_v2(
    bf16* __restrict__ residual,
    const bf16* __restrict__ expert_out,
    const float* __restrict__ topk_weights,
    const bf16* __restrict__ shared_out,
    int T) {
  const int t = blockIdx.x;
  const int d4 = blockIdx.y * blockDim.x + threadIdx.x;
  if (t >= T || d4 >= (MOE_H / 8)) return;

  const float4* w4 = reinterpret_cast<const float4*>(topk_weights + (long long)t * MOE_TOPK);
  const float4 wA = __ldg(w4 + 0);
  const float4 wB = __ldg(w4 + 1);
  const float ws[8] = {wA.x, wA.y, wA.z, wA.w, wB.x, wB.y, wB.z, wB.w};

  const uint4* eo4 = reinterpret_cast<const uint4*>(expert_out) + (long long)t * MOE_TOPK * 320 + d4;
  float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f, s4 = 0.f, s5 = 0.f, s6 = 0.f, s7 = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const uint4 u = __ldg(eo4 + (long long)k * 320);
    float4 a, b;
    bf16u4_to_f32x2(u, a, b);
    const float wk = ws[k];
    s0 = fmaf(wk, a.x, s0); s1 = fmaf(wk, a.y, s1);
    s2 = fmaf(wk, a.z, s2); s3 = fmaf(wk, a.w, s3);
    s4 = fmaf(wk, b.x, s4); s5 = fmaf(wk, b.y, s5);
    s6 = fmaf(wk, b.z, s6); s7 = fmaf(wk, b.w, s7);
  }

  const long long idx4 = (long long)t * 320 + d4;
  const uint4 r_u = reinterpret_cast<const uint4*>(residual)[idx4];
  float4 ra, rb;
  bf16u4_to_f32x2(r_u, ra, rb);

#if (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
  const uint4 sh_u = reinterpret_cast<const uint4*>(shared_out)[idx4];
  float4 sha, shb;
  bf16u4_to_f32x2(sh_u, sha, shb);

  __nv_bfloat162 o0 = __floats2bfloat162_rn((ra.x + s0) + sha.x, (ra.y + s1) + sha.y);
  __nv_bfloat162 o1 = __floats2bfloat162_rn((ra.z + s2) + sha.z, (ra.w + s3) + sha.w);
  __nv_bfloat162 o2 = __floats2bfloat162_rn((rb.x + s4) + shb.x, (rb.y + s5) + shb.y);
  __nv_bfloat162 o3 = __floats2bfloat162_rn((rb.z + s6) + shb.z, (rb.w + s7) + shb.w);
  uint4 out_u;
  out_u.x = *reinterpret_cast<const uint32_t*>(&o0);
  out_u.y = *reinterpret_cast<const uint32_t*>(&o1);
  out_u.z = *reinterpret_cast<const uint32_t*>(&o2);
  out_u.w = *reinterpret_cast<const uint32_t*>(&o3);
  reinterpret_cast<uint4*>(residual)[idx4] = out_u;
}

// ============================================================================
// 9. Commit 3 Bit-Exact Zero-Spill v5 Kernels (Small-M + High-IPC Prefill)
//    - moe_mxfp4_gate_up_swiglu_v5_smallm: T=1..63, coalesced s13 overlapped
//      with w13+x DRAM burst (0 extra barriers), fast sequential cnt==1 path,
//      branchless fma2x4, 128 regs (4 CTAs/SM), 0 spills, race-free PDL.
//    - moe_mxfp4_gate_up_swiglu_v5_bm6: T>=64, NR=2, BM=6, 3 CTAs/SM (168 regs),
//      fully unrolled q=0..3, L1-cached ld_nc_128 pipelined weights, inline
//      bit-packed slab schedule, coalesced s13 + s_sc_pack, 0 spills, PDL.
//    - moe_mxfp4_down_v5_bn16: T=3..7, BN=16, 6 CTAs/SM (<=70 regs), coalesced
//      s2 overlapped with w2 via PDL, SM121 PTX E2M1 dequant, 0 spills.
//    - moe_mxfp4_down_v5_nr4_bm12: T>=513, BN=64, NR=4, BM=12, 0 s_acc SMEM
//      (all 48 accumulators in registers!), coalesced s2 + s_sc_pack, unrolled
//      q=0..3, 255 regs (2 CTAs/SM), 0 spills, PDL.
// ============================================================================

__device__ __forceinline__ uint4 ld_nc_128(const void* ptr) {
  uint4 v;
  asm volatile(
      "ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(ptr));
  return v;
}

__device__ __forceinline__ uint4 ld_ca_128(const void* ptr) {
  uint4 v;
  asm volatile(
      "ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(ptr));
  return v;
}

__device__ __forceinline__ void prefetch_l1(const void* ptr) {
  asm volatile("prefetch.global.L1 [%0];" :: "l"(ptr));
}

template <int N>
__device__ __forceinline__ void reduce8_sum_xor_vec(float (&v)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) v[i] += __shfl_xor_sync(0xffffffffu, v[i], 4);
#pragma unroll
  for (int i = 0; i < N; ++i) v[i] += __shfl_xor_sync(0xffffffffu, v[i], 2);
#pragma unroll
  for (int i = 0; i < N; ++i) v[i] += __shfl_xor_sync(0xffffffffu, v[i], 1);
}

template <int BM>
__device__ __forceinline__ void reduce8_sum_4x(float (&acc)[4][BM]) {
#pragma unroll
  for (int m = 0; m < BM; ++m) {
    acc[0][m] += __shfl_down_sync(0xffffffffu, acc[0][m], 4);
    acc[1][m] += __shfl_down_sync(0xffffffffu, acc[1][m], 4);
    acc[2][m] += __shfl_down_sync(0xffffffffu, acc[2][m], 4);
    acc[3][m] += __shfl_down_sync(0xffffffffu, acc[3][m], 4);
  }
#pragma unroll
  for (int m = 0; m < BM; ++m) {
    acc[0][m] += __shfl_down_sync(0xffffffffu, acc[0][m], 2);
    acc[1][m] += __shfl_down_sync(0xffffffffu, acc[1][m], 2);
    acc[2][m] += __shfl_down_sync(0xffffffffu, acc[2][m], 2);
    acc[3][m] += __shfl_down_sync(0xffffffffu, acc[3][m], 2);
  }
#pragma unroll
  for (int m = 0; m < BM; ++m) {
    acc[0][m] += __shfl_down_sync(0xffffffffu, acc[0][m], 1);
    acc[1][m] += __shfl_down_sync(0xffffffffu, acc[1][m], 1);
    acc[2][m] += __shfl_down_sync(0xffffffffu, acc[2][m], 1);
    acc[3][m] += __shfl_down_sync(0xffffffffu, acc[3][m], 1);
  }
}

__device__ __forceinline__ void fma2x2_interleaved(
    const float (&wf0)[4], const float (&wf1)[4],
    float4 x0, float4 x1,
    float& b00, float& b10, float& b01, float& b11) {
  b00 = fmaf(wf0[0], x0.x, b00); b10 = fmaf(wf1[0], x0.x, b10);
  b01 = fmaf(wf0[0], x1.x, b01); b11 = fmaf(wf1[0], x1.x, b11);
  b00 = fmaf(wf0[1], x0.y, b00); b10 = fmaf(wf1[1], x0.y, b10);
  b01 = fmaf(wf0[1], x1.y, b01); b11 = fmaf(wf1[1], x1.y, b11);
  b00 = fmaf(wf0[2], x0.z, b00); b10 = fmaf(wf1[2], x0.z, b10);
  b01 = fmaf(wf0[2], x1.z, b01); b11 = fmaf(wf1[2], x1.z, b11);
  b00 = fmaf(wf0[3], x0.w, b00); b10 = fmaf(wf1[3], x0.w, b10);
  b01 = fmaf(wf0[3], x1.w, b01); b11 = fmaf(wf1[3], x1.w, b11);
}

// Inline bit-packed slab schedule: {0, 4, 8, 2, 6, 1, 5, 9, 3, 7} -> zero gmem load!
__device__ __forceinline__ int v5_slab_of(int step) {
  return static_cast<int>((0x7395162840ULL >> (step * 4)) & 0xFULL);
}

// ----------------------------------------------------------------------------
// 9a. moe_mxfp4_gate_up_swiglu_v5_smallm (T = 1..7, PDL) & _nopdl (T = 8..63)
// Grid: [48 (= 768/16), grid_y (<= 512), 1], Block: [128, 1, 1]
// ----------------------------------------------------------------------------
template <bool LAUNCH_DEP>
__device__ __forceinline__ void gate_up_v5_smallm_impl(
    const bf16* __restrict__ x,
    const int8_t* __restrict__ w13,
    const uint8_t* __restrict__ s13,
    const int* __restrict__ active_experts,
    const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_tok_idx,
    bf16* __restrict__ inter,
    float limit) {
#if (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
  const int act_idx = blockIdx.y;
  if (act_idx >= MOE_E) return;
  const int e = active_experts[act_idx];
  if (e < 0) return;

  const int start = expert_offsets[e];
  const int cnt = expert_offsets[e + 1] - start;
  if (cnt <= 0) return;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int lane_g = lane & 7;
  const int sub = lane >> 3;
  const int ch = wid * 4 + sub;
  const int n_base = blockIdx.x * 16;

  const long long row_g = (long long)e * (2 * MOE_I) + n_base + ch;
  const uint8_t* wg_row = reinterpret_cast<const uint8_t*>(w13) + row_g * (MOE_H / 2);
  const uint8_t* wu_row = wg_row + (long long)MOE_I * (MOE_H / 2);

  union SmemU {
    struct { uint4 x_full[320]; } c1;
    struct { float4 x_f32[4][8][8]; float s_p02[2][16][128]; } multi;
    __align__(16) bf16 out[4][16];
  };
  __shared__ SmemU su;
  __shared__ uint8_t s_sc[2][16][80];

  if (tid < 80) {
    const uint4* sg_u4 = reinterpret_cast<const uint4*>(s13 + ((long long)e * (2 * MOE_I) + n_base) * 80);
    const uint4* su_u4 = reinterpret_cast<const uint4*>(s13 + ((long long)e * (2 * MOE_I) + MOE_I + n_base) * 80);
    reinterpret_cast<uint4*>(&s_sc[0][0][0])[tid] = __ldg(sg_u4 + tid);
    reinterpret_cast<uint4*>(&s_sc[1][0][0])[tid] = __ldg(su_u4 + tid);
  }

  if (cnt == 1) {
    const int tok = sorted_tok_idx[start];
    const uint4* xr_u4 = reinterpret_cast<const uint4*>(x + (long long)tok * MOE_H);
#pragma unroll
    for (int i = tid; i < 320; i += 128) {
      su.c1.x_full[i ^ ((i >> 3) & 3)] = __ldg(xr_u4 + i);
    }
    uint4 wgA = ld_w_128(wg_row + (0 + lane_g) * 16);
    uint4 wuA = ld_w_128(wu_row + (0 + lane_g) * 16);
    uint4 wgB = ld_w_128(wg_row + (8 + lane_g) * 16);
    uint4 wuB = ld_w_128(wu_row + (8 + lane_g) * 16);
    __syncthreads();

    const int lane_sx = (lane_g >> 1) & 3;
    auto dot_blk = [&](uint4 wg, uint4 wu, int blk, float& dg, float& du) {
      const uint32_t wgw[4] = {wg.x, wg.y, wg.z, wg.w};
      const uint32_t wuw[4] = {wu.x, wu.y, wu.z, wu.w};
      const int base_i = blk * 4;
      float gd = 0.0f, ud = 0.0f;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const uint4 xq = su.c1.x_full[base_i + (q ^ lane_sx)];
        float4 f0, f1;
        bf16u4_to_f32x2(xq, f0, f1);
        float wfg[4], wfu[4];
        dequant4_e2m1_lo_ptx(wgw[q], wfg);
        dequant4_e2m1_lo_ptx(wuw[q], wfu);
        gd = fmaf(wfg[0], f0.x, gd); ud = fmaf(wfu[0], f0.x, ud);
        gd = fmaf(wfg[1], f0.y, gd); ud = fmaf(wfu[1], f0.y, ud);
        gd = fmaf(wfg[2], f0.z, gd); ud = fmaf(wfu[2], f0.z, ud);
        gd = fmaf(wfg[3], f0.w, gd); ud = fmaf(wfu[3], f0.w, ud);
        dequant4_e2m1_hi_ptx(wgw[q], wfg);
        dequant4_e2m1_hi_ptx(wuw[q], wfu);
        gd = fmaf(wfg[0], f1.x, gd); ud = fmaf(wfu[0], f1.x, ud);
        gd = fmaf(wfg[1], f1.y, gd); ud = fmaf(wfu[1], f1.y, ud);
        gd = fmaf(wfg[2], f1.z, gd); ud = fmaf(wfu[2], f1.z, ud);
        gd = fmaf(wfg[3], f1.w, gd); ud = fmaf(wfu[3], f1.w, ud);
      }
      dg = gd; du = ud;
    };

    float g_v0 = 0.f, u_v0 = 0.f, g_v1 = 0.f, u_v1 = 0.f, g_v2 = 0.f, u_v2 = 0.f, g_v3 = 0.f, u_v3 = 0.f;
    float dg, du;
#pragma unroll
    for (int pair = 0; pair < 5; ++pair) {
      uint4 wgA_n, wuA_n, wgB_n, wuB_n;
      if (pair < 4) {
        const int nb = (pair + 1) * 16 + lane_g;
        wgA_n = ld_w_128(wg_row + (nb + 0) * 16);
        wuA_n = ld_w_128(wu_row + (nb + 0) * 16);
        wgB_n = ld_w_128(wg_row + (nb + 8) * 16);
        wuB_n = ld_w_128(wu_row + (nb + 8) * 16);
      }
      const int bA = pair * 16 + lane_g;
      const int bB = bA + 8;
      dot_blk(wgA, wuA, bA, dg, du);
      const float pgA = __fmul_rn(dg, decode_ue8m0(s_sc[0][ch][bA]));
      const float puA = __fmul_rn(du, decode_ue8m0(s_sc[1][ch][bA]));
      dot_blk(wgB, wuB, bB, dg, du);
      const float pgB = __fmul_rn(dg, decode_ue8m0(s_sc[0][ch][bB]));
      const float puB = __fmul_rn(du, decode_ue8m0(s_sc[1][ch][bB]));
      if (pair == 0) { g_v0 = pgA; u_v0 = puA; g_v1 = pgB; u_v1 = puB; }
      else if (pair == 1) { g_v2 = pgA; u_v2 = puA; g_v3 = pgB; u_v3 = puB; }
      else if (pair == 2 || pair == 4) {
        g_v0 = __fadd_rn(g_v0, pgA); u_v0 = __fadd_rn(u_v0, puA);
        g_v1 = __fadd_rn(g_v1, pgB); u_v1 = __fadd_rn(u_v1, puB);
      } else {
        g_v2 = __fadd_rn(g_v2, pgA); u_v2 = __fadd_rn(u_v2, puA);
        g_v3 = __fadd_rn(g_v3, pgB); u_v3 = __fadd_rn(u_v3, puB);
      }
      if (pair < 4) { wgA = wgA_n; wuA = wuA_n; wgB = wgB_n; wuB = wuB_n; }
    }
    float ga = reduce8_sum(__fadd_rn(__fadd_rn(g_v0, g_v2), __fadd_rn(g_v1, g_v3)));
    float ua = reduce8_sum(__fadd_rn(__fadd_rn(u_v0, u_v2), __fadd_rn(u_v1, u_v3)));
    __syncthreads();
    if (lane_g == 0) {
      float g = ga / (1.0f + expf(-ga));
      float u = ua;
      if (limit > 0.0f) { g = fminf(g, limit); u = fmaxf(-limit, fminf(u, limit)); }
      su.out[0][ch] = __float2bfloat16_rn(g * u);
    }
    __syncthreads();
    if (tid < 2) {
      *reinterpret_cast<uint4*>(inter + (long long)start * MOE_I + n_base + tid * 8) =
          *reinterpret_cast<const uint4*>(&su.out[0][tid * 8]);
    }
    if constexpr (LAUNCH_DEP) {
#if (__CUDA_ARCH__ >= 900)
      __syncthreads();
      asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
    }
    return;
  }

  // Overlap s_sc loads with first half's 10 w13 + xq0 DRAM burst (no extra barrier!)
  const int ld_m0 = tid >> 5;
  const int ld_u  = tid & 31;
  const int ld_b  = ld_u >> 2;
  const int ld_q0 = (ld_u & 3) * 2;
  const int ld_u4 = ld_u;
  const int ld_c0 = ld_b ^ ld_q0;
  const int ld_c1 = ld_b ^ (ld_q0 + 1);
  static constexpr int HALF_SLABS[5] = {0, 4, 8, 2, 6};

  for (int m_chunk = 0; m_chunk < cnt; m_chunk += 16) {
    const int mc = min(16, cnt - m_chunk);
#pragma unroll 1
    for (int half = 0; half < 2; ++half) {
      const int blk_off = half * 8 + lane_g;
      const uint4 wg0 = ld_w_128(wg_row + (0 + blk_off) * 16);
      const uint4 wg1 = ld_w_128(wg_row + (32 + blk_off) * 16);
      const uint4 wg2 = ld_w_128(wg_row + (64 + blk_off) * 16);
      const uint4 wg3 = ld_w_128(wg_row + (16 + blk_off) * 16);
      const uint4 wg4 = ld_w_128(wg_row + (48 + blk_off) * 16);
      const uint4 wu0 = ld_w_128(wu_row + (0 + blk_off) * 16);
      const uint4 wu1 = ld_w_128(wu_row + (32 + blk_off) * 16);
      const uint4 wu2 = ld_w_128(wu_row + (64 + blk_off) * 16);
      const uint4 wu3 = ld_w_128(wu_row + (16 + blk_off) * 16);
      const uint4 wu4 = ld_w_128(wu_row + (48 + blk_off) * 16);

      for (int m_sub = 0; m_sub < mc; m_sub += 4) {
        const int bm = min(4, mc - m_sub);
        const int abs_m = m_chunk + m_sub;
        const int tok0 = (ld_m0 < bm) ? sorted_tok_idx[start + abs_m + ld_m0] : -1;
        uint4 xq0 = (tok0 >= 0) ? __ldg(reinterpret_cast<const uint4*>(x + (long long)tok0 * MOE_H + half * 256) + ld_u4)
                                : make_uint4(0, 0, 0, 0);

        float g_acc[4] = {0.f, 0.f, 0.f, 0.f};
        float u_acc[4] = {0.f, 0.f, 0.f, 0.f};
        float g_l2[4]  = {0.f, 0.f, 0.f, 0.f};
        float u_l2[4]  = {0.f, 0.f, 0.f, 0.f};

#pragma unroll 1
        for (int step = 0; step < 5; ++step) {
          {
            float4 f0, f1;
            bf16u4_to_f32x2(xq0, f0, f1);
            su.multi.x_f32[ld_m0][ld_q0][ld_c0] = f0;
            su.multi.x_f32[ld_m0][ld_q0 + 1][ld_c1] = f1;
          }
          __syncthreads();

          if (step < 4 && tok0 >= 0) {
            const int next_k = (HALF_SLABS[step + 1] + half) * 256;
            xq0 = __ldg(reinterpret_cast<const uint4*>(x + (long long)tok0 * MOE_H + next_k) + ld_u4);
          }

          uint4 wgv, wuv;
          switch (step) {
            case 0: wgv = wg0; wuv = wu0; break;
            case 1: wgv = wg1; wuv = wu1; break;
            case 2: wgv = wg2; wuv = wu2; break;
            case 3: wgv = wg3; wuv = wu3; break;
            default: wgv = wg4; wuv = wu4; break;
          }

          float bgd[4] = {0.f, 0.f, 0.f, 0.f};
          float bud[4] = {0.f, 0.f, 0.f, 0.f};
          auto do_q4 = [&](uint32_t wgw, uint32_t wuw, int q) {
            float wfg[4], wfu[4];
            {
              const int qf = q * 2;
              const int col = lane_g ^ qf;
              const float4 x0 = su.multi.x_f32[0][qf][col];
              const float4 x1 = su.multi.x_f32[1][qf][col];
              dequant4_e2m1_lo_ptx(wgw, wfg);
              dequant4_e2m1_lo_ptx(wuw, wfu);
              const float4 x2 = su.multi.x_f32[2][qf][col];
              const float4 x3 = su.multi.x_f32[3][qf][col];
              fma2x4_interleaved(wfg, wfu, x0, x1, x2, x3,
                                 bgd[0], bud[0], bgd[1], bud[1], bgd[2], bud[2], bgd[3], bud[3]);
            }
            {
              const int qf = q * 2 + 1;
              const int col = lane_g ^ qf;
              const float4 x0 = su.multi.x_f32[0][qf][col];
              const float4 x1 = su.multi.x_f32[1][qf][col];
              dequant4_e2m1_hi_ptx(wgw, wfg);
              dequant4_e2m1_hi_ptx(wuw, wfu);
              const float4 x2 = su.multi.x_f32[2][qf][col];
              const float4 x3 = su.multi.x_f32[3][qf][col];
              fma2x4_interleaved(wfg, wfu, x0, x1, x2, x3,
                                 bgd[0], bud[0], bgd[1], bud[1], bgd[2], bud[2], bgd[3], bud[3]);
            }
          };
          do_q4(wgv.x, wuv.x, 0);
          do_q4(wgv.y, wuv.y, 1);
          do_q4(wgv.z, wuv.z, 2);
          do_q4(wgv.w, wuv.w, 3);

          const int sc_blk = HALF_SLABS[step] * 8 + blk_off;
          const float sgv = decode_ue8m0(s_sc[0][ch][sc_blk]);
          const float suv = decode_ue8m0(s_sc[1][ch][sc_blk]);
          if (step == 0) {
#pragma unroll
            for (int m = 0; m < 4; ++m) { g_acc[m] = __fmul_rn(bgd[m], sgv); u_acc[m] = __fmul_rn(bud[m], suv); }
          } else if (step <= 2) {
#pragma unroll
            for (int m = 0; m < 4; ++m) {
              g_acc[m] = __fadd_rn(g_acc[m], __fmul_rn(bgd[m], sgv));
              u_acc[m] = __fadd_rn(u_acc[m], __fmul_rn(bud[m], suv));
            }
          } else if (step == 3) {
#pragma unroll
            for (int m = 0; m < 4; ++m) { g_l2[m] = __fmul_rn(bgd[m], sgv); u_l2[m] = __fmul_rn(bud[m], suv); }
          } else if (half == 0) {
#pragma unroll
            for (int m = 0; m < 4; ++m) if (m < bm) {
              su.multi.s_p02[0][m_sub + m][tid] = __fadd_rn(g_acc[m], __fadd_rn(g_l2[m], __fmul_rn(bgd[m], sgv)));
              su.multi.s_p02[1][m_sub + m][tid] = __fadd_rn(u_acc[m], __fadd_rn(u_l2[m], __fmul_rn(bud[m], suv)));
            }
          } else {
#pragma unroll
            for (int m = 0; m < 4; ++m) if (m < bm) {
              g_acc[m] = __fadd_rn(su.multi.s_p02[0][m_sub + m][tid], __fadd_rn(g_acc[m], __fadd_rn(g_l2[m], __fmul_rn(bgd[m], sgv))));
              u_acc[m] = __fadd_rn(su.multi.s_p02[1][m_sub + m][tid], __fadd_rn(u_acc[m], __fadd_rn(u_l2[m], __fmul_rn(bud[m], suv))));
            }
          }
          __syncthreads();
        }

        if (half == 1) {
          reduce8_sum_vec<4>(g_acc);
          reduce8_sum_vec<4>(u_acc);
          if (lane_g == 0) {
#pragma unroll
            for (int m = 0; m < 4; ++m) if (m < bm) {
              float g = g_acc[m] / (1.0f + expf(-g_acc[m]));
              float u = u_acc[m];
              if (limit > 0.0f) { g = fminf(g, limit); u = fmaxf(-limit, fminf(u, limit)); }
              su.out[m][ch] = __float2bfloat16_rn(g * u);
            }
          }
          __syncthreads();
          if (tid < bm * 2) {
            const int m = tid >> 1;
            const int h = tid & 1;
            const int slot = start + abs_m + m;
            *reinterpret_cast<uint4*>(inter + (long long)slot * MOE_I + n_base + h * 8) =
                *reinterpret_cast<const uint4*>(&su.out[m][h * 8]);
          }
          __syncthreads();
        }
      }
    }
  }

  if constexpr (LAUNCH_DEP) {
#if (__CUDA_ARCH__ >= 900)
    __syncthreads();
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
  }
}

extern "C" __global__ void __launch_bounds__(128, 4) moe_mxfp4_gate_up_swiglu_v5_smallm(
    const bf16* __restrict__ x,
    const int8_t* __restrict__ w13,
    const uint8_t* __restrict__ s13,
    const int* __restrict__ active_experts,
    const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_tok_idx,
    bf16* __restrict__ inter,
    float limit) {
  gate_up_v5_smallm_impl<true>(x, w13, s13, active_experts, expert_offsets, sorted_tok_idx, inter, limit);
}

extern "C" __global__ void __launch_bounds__(128, 4) moe_mxfp4_gate_up_swiglu_v5_smallm_nopdl(
    const bf16* __restrict__ x,
    const int8_t* __restrict__ w13,
    const uint8_t* __restrict__ s13,
    const int* __restrict__ active_experts,
    const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_tok_idx,
    bf16* __restrict__ inter,
    float limit) {
  gate_up_v5_smallm_impl<false>(x, w13, s13, active_experts, expert_offsets, sorted_tok_idx, inter, limit);
}

// ----------------------------------------------------------------------------
// 9b. moe_mxfp4_gate_up_swiglu_v5_bm6 (T >= 64)
//     - 128t, BN=32 (NR=2), BM=6, 168 regs (3 CTAs/SM), 23.6 KB SMEM, 0 spills
//     - Eliminates s_l1 SMEM (12 KB), coalesced s13 + s_sc_pack, inline slab_of,
//       L1-cached ld_nc_128 pipelined weights, unrolled q=0..3, race-free PDL.
// Grid: [24 (= 768/32), grid_y (<= 512), 1], Block: [128, 1, 1]
// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128, 3) moe_mxfp4_gate_up_swiglu_v5_bm6(
    const bf16* __restrict__ x,
    const int8_t* __restrict__ w13,
    const uint8_t* __restrict__ s13,
    const int* __restrict__ active_experts,
    const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_tok_idx,
    bf16* __restrict__ inter,
    float limit) {
  constexpr int BM = 6;
#if (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
  const int act_idx = blockIdx.y;
  if (act_idx >= MOE_E) return;
  const int e = active_experts[act_idx];
  if (e < 0) return;

  const int start = expert_offsets[e];
  const int cnt = expert_offsets[e + 1] - start;
  if (cnt <= 0) return;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int lane_g = lane & 7;
  const int sub = lane >> 3;
  const int ch0 = (wid * 4 + sub) * 2;
  const int ch1 = ch0 + 1;
  const int n_base = blockIdx.x * 32;

  const long long row_g0 = (long long)e * (2 * MOE_I) + n_base + ch0;
  const uint8_t* w_base = reinterpret_cast<const uint8_t*>(w13) + row_g0 * (MOE_H / 2);
  constexpr size_t RS = MOE_H / 2;
  constexpr size_t US = (size_t)MOE_I * RS;

  union XOutU {
    float4 x_f32[BM][8][8];          // 6,144 B
    uint8_t s_sc[2][32][80];         // 5,120 B
    __align__(16) bf16 out[BM][32];  // 384 B
  };
  __shared__ XOutU su;
  __shared__ float s_p02[4][BM][128];     // 12,288 B
  __shared__ uint32_t s_sc_pack[10][128]; // 5,120 B
  __shared__ int s_tok[BM];               // 24 B (total 23,576 B -> 3 CTAs/SM!)

  {
    const uint4* sg_u4 = reinterpret_cast<const uint4*>(s13 + ((long long)e * (2 * MOE_I) + n_base) * 80);
    const uint4* su_u4 = reinterpret_cast<const uint4*>(s13 + ((long long)e * (2 * MOE_I) + MOE_I + n_base) * 80);
    uint4* dst_g = reinterpret_cast<uint4*>(&su.s_sc[0][0][0]);
    uint4* dst_u = reinterpret_cast<uint4*>(&su.s_sc[1][0][0]);
    for (int i = tid; i < 160; i += 128) {
      dst_g[i] = __ldg(sg_u4 + i);
      dst_u[i] = __ldg(su_u4 + i);
    }
  }
  __syncthreads();

#pragma unroll
  for (int s = 0; s < 10; ++s) {
    const int blk = v5_slab_of(s) * 8 + lane_g;
    s_sc_pack[s][tid] = static_cast<uint32_t>(su.s_sc[0][ch0][blk]) |
                        (static_cast<uint32_t>(su.s_sc[0][ch1][blk]) << 8) |
                        (static_cast<uint32_t>(su.s_sc[1][ch0][blk]) << 16) |
                        (static_cast<uint32_t>(su.s_sc[1][ch1][blk]) << 24);
  }
  __syncthreads();

  const int ld_u  = tid & 31;
  const int ld_b  = ((ld_u >> 2) & 3) * 2 + (ld_u >> 4);
  const int ld_q0 = (ld_u & 3) * 2;
  const int ld_u4 = ld_b * 4 + (ld_u & 3);
  const int ld_c0 = ld_b ^ ld_q0;
  const int ld_c1 = ld_b ^ (ld_q0 + 1);
  constexpr int N_LD = 2;

  for (int m_base = 0; m_base < cnt; m_base += BM) {
    const int bm = min(BM, cnt - m_base);
    if (tid < BM) {
      s_tok[tid] = (tid < bm) ? sorted_tok_idx[start + m_base + tid] : -1;
    }
    __syncthreads();
    uint4 xq[N_LD];
#pragma unroll
    for (int k = 0; k < N_LD; ++k) {
      const int lm = (tid >> 5) + k * 4;
      const int tk = (lm < BM) ? s_tok[lm] : -1;
      xq[k] = (tk >= 0) ? __ldg(reinterpret_cast<const uint4*>(x + (long long)tk * MOE_H) + ld_u4)
                        : make_uint4(0, 0, 0, 0);
    }

    uint4 wg0_c = ld_nc_128(w_base + lane_g * 16);
    uint4 wg1_c = ld_nc_128(w_base + RS + lane_g * 16);
    uint4 wu0_c = ld_nc_128(w_base + US + lane_g * 16);
    uint4 wu1_c = ld_nc_128(w_base + US + RS + lane_g * 16);

    float accA[4][BM];
    float accB[4][BM];

#pragma unroll 1
    for (int step = 0; step < 10; ++step) {
#pragma unroll
      for (int k = 0; k < N_LD; ++k) {
        const int lm = (tid >> 5) + k * 4;
        if (lm < BM) {
          float4 f0, f1;
          bf16u4_to_f32x2(xq[k], f0, f1);
          su.x_f32[lm][ld_q0][ld_c0] = f0;
          su.x_f32[lm][ld_q0 + 1][ld_c1] = f1;
        }
      }
      __syncthreads();

      uint4 wg0_n, wg1_n, wu0_n, wu1_n;
      if (step < 9) {
        const int nsl = v5_slab_of(step + 1);
#pragma unroll
        for (int k = 0; k < N_LD; ++k) {
          const int lm = (tid >> 5) + k * 4;
          const int tk = (lm < BM) ? s_tok[lm] : -1;
          if (tk >= 0) {
            xq[k] = __ldg(reinterpret_cast<const uint4*>(x + (long long)tk * MOE_H + nsl * 256) + ld_u4);
          }
        }
        const size_t noff = (size_t)(nsl * 8 + lane_g) * 16;
        wg0_n = ld_nc_128(w_base + noff);
        wg1_n = ld_nc_128(w_base + RS + noff);
        wu0_n = ld_nc_128(w_base + US + noff);
        wu1_n = ld_nc_128(w_base + US + RS + noff);
      }

      float bd[4][BM] = {{0}};
      auto run_qf = [&](uint32_t rw0, uint32_t rw1, uint32_t rw2, uint32_t rw3, int qf, bool hi) {
        const int col = lane_g ^ qf;
        float wf0[4], wf1[4], wf2[4], wf3[4];
        if (hi) {
          dequant4_e2m1_hi_ptx(rw0, wf0); dequant4_e2m1_hi_ptx(rw1, wf1);
          dequant4_e2m1_hi_ptx(rw2, wf2); dequant4_e2m1_hi_ptx(rw3, wf3);
        } else {
          dequant4_e2m1_lo_ptx(rw0, wf0); dequant4_e2m1_lo_ptx(rw1, wf1);
          dequant4_e2m1_lo_ptx(rw2, wf2); dequant4_e2m1_lo_ptx(rw3, wf3);
        }
        {
          const float4 x0 = su.x_f32[0][qf][col];
          const float4 x1 = su.x_f32[1][qf][col];
          const float4 x2 = su.x_f32[2][qf][col];
          const float4 x3 = su.x_f32[3][qf][col];
          fma2x4_interleaved(wf0, wf1, x0, x1, x2, x3,
                             bd[0][0], bd[1][0], bd[0][1], bd[1][1],
                             bd[0][2], bd[1][2], bd[0][3], bd[1][3]);
          fma2x4_interleaved(wf2, wf3, x0, x1, x2, x3,
                             bd[2][0], bd[3][0], bd[2][1], bd[3][1],
                             bd[2][2], bd[3][2], bd[2][3], bd[3][3]);
        }
        {
          const float4 x4 = su.x_f32[4][qf][col];
          const float4 x5 = su.x_f32[5][qf][col];
          fma2x2_interleaved(wf0, wf1, x4, x5, bd[0][4], bd[1][4], bd[0][5], bd[1][5]);
          fma2x2_interleaved(wf2, wf3, x4, x5, bd[2][4], bd[3][4], bd[2][5], bd[3][5]);
        }
      };

      run_qf(wg0_c.x, wg1_c.x, wu0_c.x, wu1_c.x, 0, false);
      run_qf(wg0_c.x, wg1_c.x, wu0_c.x, wu1_c.x, 1, true);
      run_qf(wg0_c.y, wg1_c.y, wu0_c.y, wu1_c.y, 2, false);
      run_qf(wg0_c.y, wg1_c.y, wu0_c.y, wu1_c.y, 3, true);
      run_qf(wg0_c.z, wg1_c.z, wu0_c.z, wu1_c.z, 4, false);
      run_qf(wg0_c.z, wg1_c.z, wu0_c.z, wu1_c.z, 5, true);
      run_qf(wg0_c.w, wg1_c.w, wu0_c.w, wu1_c.w, 6, false);
      run_qf(wg0_c.w, wg1_c.w, wu0_c.w, wu1_c.w, 7, true);

      if (step < 9) { wg0_c = wg0_n; wg1_c = wg1_n; wu0_c = wu0_n; wu1_c = wu1_n; }

      const uint32_t sp = s_sc_pack[step][tid];
      const float sc[4] = {
          decode_ue8m0(static_cast<uint8_t>(sp & 0xFFu)),
          decode_ue8m0(static_cast<uint8_t>((sp >> 8) & 0xFFu)),
          decode_ue8m0(static_cast<uint8_t>((sp >> 16) & 0xFFu)),
          decode_ue8m0(static_cast<uint8_t>((sp >> 24) & 0xFFu))};

      if (step == 0 || step == 5) {
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
          for (int m = 0; m < BM; ++m) accA[r][m] = __fmul_rn(bd[r][m], sc[r]);
      } else if (step == 1 || step == 2 || step == 6 || step == 7) {
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
          for (int m = 0; m < BM; ++m) accA[r][m] = __fadd_rn(accA[r][m], __fmul_rn(bd[r][m], sc[r]));
      } else if (step == 3 || step == 8) {
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
          for (int m = 0; m < BM; ++m) accB[r][m] = __fmul_rn(bd[r][m], sc[r]);
      } else if (step == 4) {
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
          for (int m = 0; m < BM; ++m)
            s_p02[r][m][tid] = __fadd_rn(accA[r][m], __fadd_rn(accB[r][m], __fmul_rn(bd[r][m], sc[r])));
      } else {
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
          for (int m = 0; m < BM; ++m)
            accA[r][m] = __fadd_rn(s_p02[r][m][tid], __fadd_rn(accA[r][m], __fadd_rn(accB[r][m], __fmul_rn(bd[r][m], sc[r]))));
      }
      __syncthreads();
    }

    reduce8_sum_vec<BM>(accA[0]);
    reduce8_sum_vec<BM>(accA[1]);
    reduce8_sum_vec<BM>(accA[2]);
    reduce8_sum_vec<BM>(accA[3]);
    if (lane_g == 0) {
#pragma unroll
      for (int m = 0; m < BM; ++m) if (m < bm) {
        float g0 = accA[0][m] / (1.0f + expf(-accA[0][m]));
        float u0 = accA[2][m];
        float g1 = accA[1][m] / (1.0f + expf(-accA[1][m]));
        float u1 = accA[3][m];
        if (limit > 0.0f) {
          g0 = fminf(g0, limit); u0 = fmaxf(-limit, fminf(u0, limit));
          g1 = fminf(g1, limit); u1 = fmaxf(-limit, fminf(u1, limit));
        }
        *reinterpret_cast<__nv_bfloat162*>(&su.out[m][ch0]) = __floats2bfloat162_rn(g0 * u0, g1 * u1);
      }
    }
    __syncthreads();

    if (tid < bm * 4) {
      const int m = tid >> 2;
      const int q = tid & 3;
      const int slot = start + m_base + m;
      *reinterpret_cast<uint4*>(inter + (long long)slot * MOE_I + (int)blockIdx.x * 32 + q * 8) =
          *reinterpret_cast<const uint4*>(&su.out[m][q * 8]);
    }
    __syncthreads();
  }

#if (__CUDA_ARCH__ >= 900)
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// ----------------------------------------------------------------------------
// 9c. moe_mxfp4_down_v5_bn16 (T = 3..7)
//     - 128t, BN=16, 6 CTAs/SM (<=70 regs), coalesced s2 overlapped with w2 via
//       PDL, SM121 PTX E2M1 dequant, 0 extra barriers, 0 spills.
// Grid: [160 (= 2560/16), grid_y (<= 512), 1], Block: [128, 1, 1]
// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128, 6) moe_mxfp4_down_v5_bn16(
    const bf16* __restrict__ inter,
    const int8_t* __restrict__ w2,
    const uint8_t* __restrict__ s2,
    const int* __restrict__ active_experts,
    const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_orig_slot,
    bf16* __restrict__ expert_out) {
  const int act_idx = blockIdx.y;
  if (act_idx >= MOE_E) return;
  const int e = active_experts[act_idx];
  if (e < 0) return;
  const int start = expert_offsets[e];
  const int cnt = expert_offsets[e + 1] - start;
  if (cnt <= 0) return;

  const int tid = threadIdx.x;
  const int lane_g = tid & 7;
  const int row_in_cta = tid >> 3;
  const int n_base = blockIdx.x * 16;

  const long long row = (long long)e * MOE_H + n_base + row_in_cta;
  const uint8_t* w_row = reinterpret_cast<const uint8_t*>(w2) + row * (MOE_I / 2);
  const uint4 w0 = ld_w_128(w_row + (lane_g + 0) * 16);
  const uint4 w1 = ld_w_128(w_row + (lane_g + 8) * 16);
  const uint4 w2b = ld_w_128(w_row + (lane_g + 16) * 16);

  __shared__ uint4 s_inter[4][96];
  __shared__ uint8_t s_sc[16][24];
  __shared__ int s_orig[4];
  __shared__ __align__(16) bf16 s_out[4][16];

  if (tid < 24) {
    const uint4* s2_u4 = reinterpret_cast<const uint4*>(s2 + ((long long)e * MOE_H + n_base) * 24);
    reinterpret_cast<uint4*>(&s_sc[0][0])[tid] = __ldg(s2_u4 + tid);
  }

#if (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

  const int lane_sx = (lane_g >> 1) & 3;
  const uint4* inter_u4 = reinterpret_cast<const uint4*>(inter);
  if (cnt == 1) {
    if (tid < 96) {
      s_inter[0][tid ^ ((tid >> 3) & 3)] = inter_u4[(long long)start * 96 + tid];
    }
    const int orig_slot = sorted_orig_slot[start];
    __syncthreads();
    auto dot_blk = [&](uint4 wv, int blk) -> float {
      const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
      const int base_i = blk * 4;
      float d = 0.0f;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const uint4 xq = s_inter[0][base_i + (q ^ lane_sx)];
        float4 f0, f1;
        bf16u4_to_f32x2(xq, f0, f1);
        float wf[4];
        dequant4_e2m1_lo_ptx(ww[q], wf);
        d = fmaf(wf[0], f0.x, d); d = fmaf(wf[1], f0.y, d);
        d = fmaf(wf[2], f0.z, d); d = fmaf(wf[3], f0.w, d);
        dequant4_e2m1_hi_ptx(ww[q], wf);
        d = fmaf(wf[0], f1.x, d); d = fmaf(wf[1], f1.y, d);
        d = fmaf(wf[2], f1.z, d); d = fmaf(wf[3], f1.w, d);
      }
      return d;
    };
    const float p0 = __fmul_rn(dot_blk(w0, lane_g + 0), decode_ue8m0(s_sc[row_in_cta][lane_g + 0]));
    const float p2 = __fmul_rn(dot_blk(w2b, lane_g + 16), decode_ue8m0(s_sc[row_in_cta][lane_g + 16]));
    const float p1 = __fmul_rn(dot_blk(w1, lane_g + 8), decode_ue8m0(s_sc[row_in_cta][lane_g + 8]));
    const float acc = reduce8_sum(__fadd_rn(__fadd_rn(p0, p2), __fadd_rn(p1, 0.0f)));
    if (lane_g == 0) s_out[0][row_in_cta] = __float2bfloat16_rn(acc);
    __syncthreads();
    if (tid < 2) {
      *reinterpret_cast<uint4*>(expert_out + (long long)orig_slot * MOE_H + n_base + tid * 8) =
          *reinterpret_cast<const uint4*>(&s_out[0][tid * 8]);
    }
#if (__CUDA_ARCH__ >= 900)
    __syncthreads();
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
    return;
  }

  for (int m_base = 0; m_base < cnt; m_base += 4) {
    const int bm = min(4, cnt - m_base);
    if (tid < bm) s_orig[tid] = sorted_orig_slot[start + m_base + tid];
    for (int m = 0; m < bm; ++m) {
      if (tid < 96) {
        s_inter[m][tid ^ ((tid >> 3) & 3)] = inter_u4[(long long)(start + m_base + m) * 96 + tid];
      }
    }
    __syncthreads();
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    auto run_blk = [&](uint4 wv, int blk, int mode) {
      const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
      const int base_i = blk * 4;
      float b[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int off = base_i + (q ^ lane_sx);
        float wf_lo[4], wf_hi[4];
        dequant4_e2m1_lo_ptx(ww[q], wf_lo);
        dequant4_e2m1_hi_ptx(ww[q], wf_hi);
#pragma unroll
        for (int m = 0; m < 4; ++m) if (m < bm) {
          float4 f0, f1;
          bf16u4_to_f32x2(s_inter[m][off], f0, f1);
          b[m] = fmaf(wf_lo[0], f0.x, b[m]); b[m] = fmaf(wf_lo[1], f0.y, b[m]);
          b[m] = fmaf(wf_lo[2], f0.z, b[m]); b[m] = fmaf(wf_lo[3], f0.w, b[m]);
          b[m] = fmaf(wf_hi[0], f1.x, b[m]); b[m] = fmaf(wf_hi[1], f1.y, b[m]);
          b[m] = fmaf(wf_hi[2], f1.z, b[m]); b[m] = fmaf(wf_hi[3], f1.w, b[m]);
        }
      }
      const float scv = decode_ue8m0(s_sc[row_in_cta][blk]);
#pragma unroll
      for (int m = 0; m < 4; ++m) if (m < bm) {
        const float p = __fmul_rn(b[m], scv);
        if (mode == 0) acc[m] = p;
        else if (mode == 1) acc[m] = __fadd_rn(acc[m], p);
        else acc[m] = __fadd_rn(acc[m], __fadd_rn(p, 0.0f));
      }
    };
    run_blk(w0, lane_g + 0, 0);
    run_blk(w2b, lane_g + 16, 1);
    run_blk(w1, lane_g + 8, 2);
    reduce8_sum_vec<4>(acc);
    if (lane_g == 0) {
#pragma unroll
      for (int m = 0; m < 4; ++m) if (m < bm) s_out[m][row_in_cta] = __float2bfloat16_rn(acc[m]);
    }
    __syncthreads();
    if (tid < bm * 2) {
      const int m = tid >> 1;
      const int h = tid & 1;
      *reinterpret_cast<uint4*>(expert_out + (long long)s_orig[m] * MOE_H + n_base + h * 8) =
          *reinterpret_cast<const uint4*>(&s_out[m][h * 8]);
    }
    __syncthreads();
  }

#if (__CUDA_ARCH__ >= 900)
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// ----------------------------------------------------------------------------
// 9d. moe_mxfp4_down_v5_nr4_bm12 (T >= 513)
//     - 128t, BN=64 (NR=4), BM=12, 255 regs (2 CTAs/SM), 14.8 KB SMEM, 0 spills
//     - Eliminates s_acc SMEM completely (48 acc regs), coalesced s2 + s_sc_pack
//       overlapped with gate_up via PDL, unrolled q=0..3, packed bf162 epilogue.
// Grid: [40 (= 2560/64), grid_y (<= 512), 1], Block: [128, 1, 1]
// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128, 2) moe_mxfp4_down_v5_nr4_bm12(
    const bf16* __restrict__ inter,
    const int8_t* __restrict__ w2,
    const uint8_t* __restrict__ s2,
    const int* __restrict__ active_experts,
    const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_orig_slot,
    bf16* __restrict__ expert_out) {
  constexpr int BM = 12;
  const int act_idx = blockIdx.y;
  if (act_idx >= MOE_E) return;
  const int e = active_experts[act_idx];
  if (e < 0) return;

  const int start = expert_offsets[e];
  const int cnt = expert_offsets[e + 1] - start;
  if (cnt <= 0) return;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int lane_g = lane & 7;
  const int sub = lane >> 3;
  const int ch_base = (wid * 4 + sub) * 4;
  const int n_base = blockIdx.x * 64;

  union DownU {
    float4 x_f32[BM][8][8];          // 12 KB
    uint8_t s_sc[64][24];            // 1,536 B
    __align__(16) bf16 out[BM][64];  // 1,536 B
  };
  __shared__ DownU su;
  __shared__ uint32_t s_sc_pack[3][128]; // 1,536 B
  __shared__ int s_orig[BM];             // 48 B

  uint4 s2_reg;
  if (tid < 96) {
    const uint4* s2_u4 = reinterpret_cast<const uint4*>(s2 + ((long long)e * MOE_H + n_base) * 24);
    s2_reg = __ldg(s2_u4 + tid);
  }

  const long long row0 = (long long)e * MOE_H + n_base + ch_base;
  auto ld_row = [&](int r, uint4& a, uint4& b, uint4& c) {
    const uint8_t* wr = reinterpret_cast<const uint8_t*>(w2) + (row0 + r) * (MOE_I / 2);
    a = ld_w_128(wr + (lane_g + 0) * 16);
    b = ld_w_128(wr + (lane_g + 8) * 16);
    c = ld_w_128(wr + (lane_g + 16) * 16);
  };
  uint4 w00, w01, w02, w10, w11, w12, w20, w21, w22, w30, w31, w32;
  ld_row(0, w00, w01, w02);
  ld_row(1, w10, w11, w12);
  ld_row(2, w20, w21, w22);
  ld_row(3, w30, w31, w32);

  if (tid < 96) reinterpret_cast<uint4*>(&su.s_sc[0][0])[tid] = s2_reg;
  __syncthreads();

#pragma unroll
  for (int st = 0; st < 3; ++st) {
    const int bg = (st == 0) ? 0 : ((st == 1) ? 2 : 1);
    const int blk = bg * 8 + lane_g;
    s_sc_pack[st][tid] = static_cast<uint32_t>(su.s_sc[ch_base + 0][blk]) |
                         (static_cast<uint32_t>(su.s_sc[ch_base + 1][blk]) << 8) |
                         (static_cast<uint32_t>(su.s_sc[ch_base + 2][blk]) << 16) |
                         (static_cast<uint32_t>(su.s_sc[ch_base + 3][blk]) << 24);
  }
  __syncthreads();

#if (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

  const int ld_u  = tid & 31;
  const int ld_b  = ld_u >> 2;
  const int ld_q0 = (ld_u & 3) * 2;
  const int ld_u4 = ld_u;
  const int ld_c0 = ld_b ^ ld_q0;
  const int ld_c1 = ld_b ^ (ld_q0 + 1);
  constexpr int N_LD = BM / 4;

  const uint4* inter_u4 = reinterpret_cast<const uint4*>(inter);
  uint4 xq[N_LD];
  {
    const int bm0 = min(BM, cnt);
#pragma unroll
    for (int k = 0; k < N_LD; ++k) {
      const int lm = (tid >> 5) + k * 4;
      xq[k] = (lm < bm0) ? inter_u4[(long long)(start + lm) * 96 + ld_u4] : make_uint4(0, 0, 0, 0);
    }
  }

  for (int m_base = 0; m_base < cnt; m_base += BM) {
    const int bm = min(BM, cnt - m_base);
    const int bs = start + m_base;
    if (tid < BM) s_orig[tid] = (tid < bm) ? __ldg(sorted_orig_slot + bs + tid) : 0;
    float acc[4][BM];

#pragma unroll 1
    for (int step = 0; step < 3; ++step) {
#pragma unroll
      for (int k = 0; k < N_LD; ++k) {
        const int lm = (tid >> 5) + k * 4;
        float4 f0, f1;
        bf16u4_to_f32x2(xq[k], f0, f1);
        su.x_f32[lm][ld_q0][ld_c0] = f0;
        su.x_f32[lm][ld_q0 + 1][ld_c1] = f1;
      }
      __syncthreads();

      if (step < 2) {
        const int nbg = (step == 0) ? 2 : 1;
#pragma unroll
        for (int k = 0; k < N_LD; ++k) {
          const int lm = (tid >> 5) + k * 4;
          if (lm < bm) xq[k] = inter_u4[(long long)(bs + lm) * 96 + nbg * 32 + ld_u4];
        }
      }

      const uint4 wv0 = (step == 0) ? w00 : ((step == 1) ? w02 : w01);
      const uint4 wv1 = (step == 0) ? w10 : ((step == 1) ? w12 : w11);
      const uint4 wv2 = (step == 0) ? w20 : ((step == 1) ? w22 : w21);
      const uint4 wv3 = (step == 0) ? w30 : ((step == 1) ? w32 : w31);

      float bd[4][BM] = {{0}};
      auto run_qf = [&](uint32_t rw0, uint32_t rw1, uint32_t rw2, uint32_t rw3, int qf, bool hi) {
        const int col = lane_g ^ qf;
        float wf0[4], wf1[4], wf2[4], wf3[4];
        const float4 x0 = su.x_f32[0][qf][col];
        const float4 x1 = su.x_f32[1][qf][col];
        const float4 x2 = su.x_f32[2][qf][col];
        const float4 x3 = su.x_f32[3][qf][col];
        if (hi) {
          dequant4_e2m1_hi_ptx(rw0, wf0); dequant4_e2m1_hi_ptx(rw1, wf1);
          dequant4_e2m1_hi_ptx(rw2, wf2); dequant4_e2m1_hi_ptx(rw3, wf3);
        } else {
          dequant4_e2m1_lo_ptx(rw0, wf0); dequant4_e2m1_lo_ptx(rw1, wf1);
          dequant4_e2m1_lo_ptx(rw2, wf2); dequant4_e2m1_lo_ptx(rw3, wf3);
        }
        fma2x4_interleaved(wf0, wf1, x0, x1, x2, x3,
                           bd[0][0], bd[1][0], bd[0][1], bd[1][1],
                           bd[0][2], bd[1][2], bd[0][3], bd[1][3]);
        fma2x4_interleaved(wf2, wf3, x0, x1, x2, x3,
                           bd[2][0], bd[3][0], bd[2][1], bd[3][1],
                           bd[2][2], bd[3][2], bd[2][3], bd[3][3]);
#pragma unroll
        for (int g = 4; g < BM; g += 4) {
          const float4 y0 = su.x_f32[g + 0][qf][col];
          const float4 y1 = su.x_f32[g + 1][qf][col];
          const float4 y2 = su.x_f32[g + 2][qf][col];
          const float4 y3 = su.x_f32[g + 3][qf][col];
          fma2x4_interleaved(wf0, wf1, y0, y1, y2, y3,
                             bd[0][g+0], bd[1][g+0], bd[0][g+1], bd[1][g+1],
                             bd[0][g+2], bd[1][g+2], bd[0][g+3], bd[1][g+3]);
          fma2x4_interleaved(wf2, wf3, y0, y1, y2, y3,
                             bd[2][g+0], bd[3][g+0], bd[2][g+1], bd[3][g+1],
                             bd[2][g+2], bd[3][g+2], bd[2][g+3], bd[3][g+3]);
        }
      };

      run_qf(wv0.x, wv1.x, wv2.x, wv3.x, 0, false);
      run_qf(wv0.x, wv1.x, wv2.x, wv3.x, 1, true);
      run_qf(wv0.y, wv1.y, wv2.y, wv3.y, 2, false);
      run_qf(wv0.y, wv1.y, wv2.y, wv3.y, 3, true);
      run_qf(wv0.z, wv1.z, wv2.z, wv3.z, 4, false);
      run_qf(wv0.z, wv1.z, wv2.z, wv3.z, 5, true);
      run_qf(wv0.w, wv1.w, wv2.w, wv3.w, 6, false);
      run_qf(wv0.w, wv1.w, wv2.w, wv3.w, 7, true);

      const uint32_t sp = s_sc_pack[step][tid];
      const float s_v[4] = {
          decode_ue8m0(static_cast<uint8_t>(sp & 0xFFu)),
          decode_ue8m0(static_cast<uint8_t>((sp >> 8) & 0xFFu)),
          decode_ue8m0(static_cast<uint8_t>((sp >> 16) & 0xFFu)),
          decode_ue8m0(static_cast<uint8_t>((sp >> 24) & 0xFFu))};
#pragma unroll
      for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int m = 0; m < BM; ++m) {
          const float p = __fmul_rn(bd[r][m], s_v[r]);
          if (step == 0) acc[r][m] = p;
          else if (step == 1) acc[r][m] = __fadd_rn(acc[r][m], p);
          else acc[r][m] = __fadd_rn(acc[r][m], __fadd_rn(p, 0.0f));
        }
      }
      __syncthreads();
    }

    if (m_base + BM < cnt) {
      const int nbm = min(BM, cnt - (m_base + BM));
      const int nbs = start + m_base + BM;
#pragma unroll
      for (int k = 0; k < N_LD; ++k) {
        const int lm = (tid >> 5) + k * 4;
        xq[k] = (lm < nbm) ? inter_u4[(long long)(nbs + lm) * 96 + ld_u4] : make_uint4(0, 0, 0, 0);
      }
    }

    reduce8_sum_4x<BM>(acc);
    if (lane_g == 0) {
#pragma unroll
      for (int m = 0; m < BM; ++m) if (m < bm) {
        __nv_bfloat162 p0 = __floats2bfloat162_rn(acc[0][m], acc[1][m]);
        __nv_bfloat162 p1 = __floats2bfloat162_rn(acc[2][m], acc[3][m]);
        uint2 u2;
        u2.x = *reinterpret_cast<const uint32_t*>(&p0);
        u2.y = *reinterpret_cast<const uint32_t*>(&p1);
        *reinterpret_cast<uint2*>(&su.out[m][ch_base]) = u2;
      }
    }
    __syncthreads();

    for (int idx = tid; idx < bm * 8; idx += 128) {
      const int m = idx >> 3;
      const int q = idx & 7;
      const int orig_slot = s_orig[m];
      *reinterpret_cast<uint4*>(expert_out + (long long)orig_slot * MOE_H + n_base + q * 8) =
          *reinterpret_cast<const uint4*>(&su.out[m][q * 8]);
    }
    __syncthreads();
  }

#if (__CUDA_ARCH__ >= 900)
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}


// ============================================================================
// 10. Commit 4 Bit-Exact Zero-Spill v6 Kernels & Multi-Warp Fused Routing
//     - moe_route_bucket_fused_w8/w4/w2 (T = 2..8): 1-CTA fused route + bucket
//       scan + scatter (block=512 = 16 warps, WPT=8/4/2), 0B stack frame, PDL.
//     - moe_mxfp4_gate_up_swiglu_v6_bm8 (T >= 64): BN=32, BM=8, 3 CTAs/SM
//       (168 regs, 29.7 KB SMEM, 0 spills), deferred L1-cached weight loads.
//     - moe_mxfp4_down_v6_smallm_nr2 (T = 8..64): BN=32, NR=2, 5 CTAs/SM
//       (96 regs, 13.1 KB SMEM, 0 spills), coalesced s2 + conflict-free
//       cnt==1 and cnt==2 fast paths.
//     - moe_mxfp4_down_v6_nr4_bm8 (T = 65..512): BN=64, NR=4, BM=8, 4 CTAs/SM
//       (128 regs, 17.9 KB SMEM, 0 spills), double-buffered x_f32 (3 barriers).
//     - moe_mxfp4_down_v6_nr4_bm12 (T >= 513): BN=64, NR=4, BM=12, 3 CTAs/SM
//       (168 regs, 26.1 KB SMEM, 0 spills), double-buffered x_f32 (3 barriers).
// ============================================================================

// ----------------------------------------------------------------------------
// 10a. Multi-warp-per-token fused 1-CTA route + bucket scan + scatter (T=2..8)
// Grid: [1, 1, 1], Block: [512, 1, 1], PDL enabled
// ----------------------------------------------------------------------------
template <int WPT, bool WRITE_META = false>
__device__ __forceinline__ void moe_route_bucket_fused_impl(
    const float* __restrict__ logits,
    const float* __restrict__ expert_bias,
    int* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int* __restrict__ expert_offsets,
    int* __restrict__ active_experts,
    int* __restrict__ sorted_tok_idx,
    int* __restrict__ sorted_orig_slot,
    int* __restrict__ moe_meta,
    int T) {
  static constexpr int MAX_T = 16 / WPT;
  static constexpr int GPW = 8 / WPT;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int tok = wid / WPT;
  const int tw  = wid % WPT;

  __shared__ int s_ids[MAX_T * 8];
  __shared__ int s_cnt[MOE_E];
  __shared__ int s_warp_off[16];
  __shared__ int s_warp_act[16];
  __shared__ int s_total_act;
  __shared__ float s_grp_score[MAX_T][8];
  __shared__ float s_cv[MAX_T][32];
  __shared__ int   s_ci[MAX_T][32];
  __shared__ float s_cs[MAX_T][32];

  s_cnt[tid] = 0;

  // Preload expert_bias before PDL wait (overlaps with router GEMV)
  float2 eb[GPW];
  if (tok < T) {
    const float2* b2 = reinterpret_cast<const float2*>(expert_bias);
#pragma unroll
    for (int ig = 0; ig < GPW; ++ig) {
      const int g = tw * GPW + ig;
      eb[ig] = __ldg(b2 + g * 32 + lane);
    }
  }
#if (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

  float sc0[GPW], sc1[GPW], b0[GPW], b1[GPW];
  float t1v[GPW], t2v[GPW];
  int   t1i[GPW], t2i[GPW];

  if (tok < T) {
    const float2* r2 = reinterpret_cast<const float2*>(logits + (long long)tok * MOE_E);
#pragma unroll
    for (int ig = 0; ig < GPW; ++ig) {
      const int g = tw * GPW + ig;
      const int e0 = (g * 32 + lane) * 2;
      const int e1 = e0 + 1;
      const float2 lg = r2[g * 32 + lane];
      sc0[ig] = 1.0f / (1.0f + expf(-lg.x));
      sc1[ig] = 1.0f / (1.0f + expf(-lg.y));
      b0[ig] = sc0[ig] + eb[ig].x;
      b1[ig] = sc1[ig] + eb[ig].y;
      ValIdx best1 = warp_max_idx(better({b0[ig], e0}, {b1[ig], e1}));
      t1v[ig] = __shfl_sync(0xffffffffu, best1.v, 0);
      t1i[ig] = __shfl_sync(0xffffffffu, best1.i, 0);
      float v0 = (e0 == t1i[ig]) ? -__builtin_inff() : b0[ig];
      float v1 = (e1 == t1i[ig]) ? -__builtin_inff() : b1[ig];
      ValIdx best2 = warp_max_idx(better({v0, e0}, {v1, e1}));
      t2v[ig] = __shfl_sync(0xffffffffu, best2.v, 0);
      t2i[ig] = __shfl_sync(0xffffffffu, best2.i, 0);
      if (lane == 0) s_grp_score[tok][g] = t1v[ig] + t2v[ig];
    }
  }
  __syncthreads();

  if (tok < T) {
    uint32_t top4_mask = 0u;
    if (lane == 0) {
      float gs[8];
#pragma unroll
      for (int g = 0; g < 8; ++g) gs[g] = s_grp_score[tok][g];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        int bg = 0;
        float bv = -__builtin_inff();
#pragma unroll
        for (int g = 0; g < 8; ++g) {
          if (!((top4_mask >> g) & 1u) && gs[g] > bv) { bv = gs[g]; bg = g; }
        }
        top4_mask |= (1u << bg);
      }
    }
    top4_mask = __shfl_sync(0xffffffffu, top4_mask, 0);

#pragma unroll
    for (int ig = 0; ig < GPW; ++ig) {
      const int g = tw * GPW + ig;
      if ((top4_mask >> g) & 1u) {
        const int rank = __popc(top4_mask & ((1u << g) - 1u));
        const int base = rank * 8;
        const int e0 = (g * 32 + lane) * 2;
        const int e1 = e0 + 1;
        auto fetch_sc = [&](int eid) -> float {
          const int wl = (eid & 63) >> 1;
          const float s0 = __shfl_sync(0xffffffffu, sc0[ig], wl);
          const float s1 = __shfl_sync(0xffffffffu, sc1[ig], wl);
          return (eid & 1) ? s1 : s0;
        };
        const float s_t1 = fetch_sc(t1i[ig]);
        const float s_t2 = fetch_sc(t2i[ig]);
        if (lane == 0) {
          s_cv[tok][base + 0] = t1v[ig]; s_ci[tok][base + 0] = t1i[ig]; s_cs[tok][base + 0] = s_t1;
          s_cv[tok][base + 1] = t2v[ig]; s_ci[tok][base + 1] = t2i[ig]; s_cs[tok][base + 1] = s_t2;
        }
        float v0 = (e0 == t1i[ig] || e0 == t2i[ig]) ? -__builtin_inff() : b0[ig];
        float v1 = (e1 == t1i[ig] || e1 == t2i[ig]) ? -__builtin_inff() : b1[ig];
#pragma unroll
        for (int k = 2; k < 8; ++k) {
          ValIdx wm = warp_max_idx(better({v0, e0}, {v1, e1}));
          const float wv = __shfl_sync(0xffffffffu, wm.v, 0);
          const int   wi = __shfl_sync(0xffffffffu, wm.i, 0);
          const float ws = fetch_sc(wi);
          if (e0 == wi) v0 = -__builtin_inff();
          if (e1 == wi) v1 = -__builtin_inff();
          if (lane == 0) {
            s_cv[tok][base + k] = wv; s_ci[tok][base + k] = wi; s_cs[tok][base + k] = ws;
          }
        }
      }
    }
  }
  __syncthreads();

  if (tok < T && tw == 0) {
    ValIdx cand = {s_cv[tok][lane], s_ci[tok][lane]};
    const float cand_sc = s_cs[tok][lane];
    int picked_id[8];
    float picked_sc[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      ValIdx wm = warp_max_idx(cand);
      const int wi = __shfl_sync(0xffffffffu, wm.i, 0);
      const unsigned mask = __ballot_sync(0xffffffffu, cand.i == wi);
      const int wl = __ffs(mask) - 1;
      const float ws = __shfl_sync(0xffffffffu, cand_sc, wl);
      if (lane == wl) cand.v = -__builtin_inff();
      if (lane == 0) { picked_id[k] = wi; picked_sc[k] = ws; }
    }
    if (lane == 0) {
      float sum = 0.0f;
#pragma unroll
      for (int k = 0; k < 8; ++k) { sum += picked_sc[k]; s_ids[tok * 8 + k] = picked_id[k]; }
      const float inv = MOE_ROUTE_SCALE / (sum + 1e-20f);
      int* out_i = topk_ids + (long long)tok * MOE_TOPK;
      float* out_w = topk_weights + (long long)tok * MOE_TOPK;
      *reinterpret_cast<int4*>(out_i + 0) = make_int4(picked_id[0], picked_id[1], picked_id[2], picked_id[3]);
      *reinterpret_cast<int4*>(out_i + 4) = make_int4(picked_id[4], picked_id[5], picked_id[6], picked_id[7]);
      *reinterpret_cast<float4*>(out_w + 0) = make_float4(picked_sc[0]*inv, picked_sc[1]*inv, picked_sc[2]*inv, picked_sc[3]*inv);
      *reinterpret_cast<float4*>(out_w + 4) = make_float4(picked_sc[4]*inv, picked_sc[5]*inv, picked_sc[6]*inv, picked_sc[7]*inv);
    }
  }
  __syncthreads();

  const int total = T * MOE_TOPK;
  const int my_e = (tid < total) ? s_ids[tid] : -1;
  const int local_rank = (my_e >= 0) ? atomicAdd(&s_cnt[my_e], 1) : 0;
  __syncthreads();

  const int c = s_cnt[tid];
  int off = c;
  int act = (c > 0) ? 1 : 0;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int vo = __shfl_up_sync(0xffffffffu, off, d);
    const int va = __shfl_up_sync(0xffffffffu, act, d);
    if (lane >= d) { off += vo; act += va; }
  }
  if (lane == 31) { s_warp_off[wid] = off; s_warp_act[wid] = act; }
  __syncthreads();

  if (wid == 0) {
    int wo = (lane < 16) ? s_warp_off[lane] : 0;
    int wa = (lane < 16) ? s_warp_act[lane] : 0;
    const int own_o = wo, own_a = wa;
#pragma unroll
    for (int d = 1; d < 16; d <<= 1) {
      const int vo = __shfl_up_sync(0xffffffffu, wo, d);
      const int va = __shfl_up_sync(0xffffffffu, wa, d);
      if (lane >= d) { wo += vo; wa += va; }
    }
    if (lane < 16) { s_warp_off[lane] = wo - own_o; s_warp_act[lane] = wa - own_a; }
    if (lane == 15) {
      expert_offsets[MOE_E] = wo;
      s_total_act = wa;
      if constexpr (WRITE_META) {
        moe_meta[0] = wa;
        moe_meta[1] = 0;
        moe_meta[2] = 0;
        moe_meta[3] = 0;
      }
    }
  }
  __syncthreads();

  const int excl_off = s_warp_off[wid] + off - c;
  const int excl_act = s_warp_act[wid] + act - ((c > 0) ? 1 : 0);
  expert_offsets[tid] = excl_off;
  s_cnt[tid] = excl_off;
  if (c > 0) active_experts[excl_act] = tid;
  if (tid >= s_total_act) active_experts[tid] = -1;
  __syncthreads();

  if (my_e >= 0) {
    const int dst = s_cnt[my_e] + local_rank;
    sorted_tok_idx[dst] = tid / MOE_TOPK;
    sorted_orig_slot[dst] = tid;
  }
#if (__CUDA_ARCH__ >= 900)
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

extern "C" __global__ void __launch_bounds__(512, 1) moe_route_bucket_fused_w8(
    const float* logits, const float* expert_bias, int* topk_ids, float* topk_weights,
    int* expert_offsets, int* active_experts, int* sorted_tok_idx, int* sorted_orig_slot, int T) {
  moe_route_bucket_fused_impl<8, false>(logits, expert_bias, topk_ids, topk_weights,
                                        expert_offsets, active_experts, sorted_tok_idx, sorted_orig_slot, nullptr, T);
}

extern "C" __global__ void __launch_bounds__(512, 1) moe_route_bucket_fused_w8_meta(
    const float* logits, const float* expert_bias, int* topk_ids, float* topk_weights,
    int* expert_offsets, int* active_experts, int* sorted_tok_idx, int* sorted_orig_slot,
    int* moe_meta, int T) {
  moe_route_bucket_fused_impl<8, true>(logits, expert_bias, topk_ids, topk_weights,
                                       expert_offsets, active_experts, sorted_tok_idx, sorted_orig_slot, moe_meta, T);
}

// ----------------------------------------------------------------------------
// 10b. moe_mxfp4_gate_up_swiglu_v6_bm8 (T >= 64)
//      - 128t, BN=32 (NR=2), BM=8, 168 regs (3 CTAs/SM), 29.7 KB SMEM, 0 spills
//      - Deferred L1-cached weight loads keep BM=8 at 3 CTAs/SM with 0 spills
// Grid: [24 (= 768/32), grid_y (<= 512), 1], Block: [128, 1, 1]
// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128, 3) moe_mxfp4_gate_up_swiglu_v6_bm8(
    const bf16* __restrict__ x,
    const int8_t* __restrict__ w13,
    const uint8_t* __restrict__ s13,
    const int* __restrict__ active_experts,
    const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_tok_idx,
    bf16* __restrict__ inter,
    float limit) {
  constexpr int BM = 8;
#if (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
  const int act_idx = blockIdx.y;
  if (act_idx >= MOE_E) return;
  const int e = active_experts[act_idx];
  if (e < 0) return;
  const int start = expert_offsets[e];
  const int cnt = expert_offsets[e + 1] - start;
  if (cnt <= 0) return;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int lane_g = lane & 7;
  const int sub = lane >> 3;
  const int ch0 = (wid * 4 + sub) * 2;
  const int ch1 = ch0 + 1;
  const int n_base = blockIdx.x * 32;

  const long long row_g0 = (long long)e * (2 * MOE_I) + n_base + ch0;
  const uint8_t* w_base = reinterpret_cast<const uint8_t*>(w13) + row_g0 * (MOE_H / 2);
  constexpr size_t RS = MOE_H / 2;
  constexpr size_t US = (size_t)MOE_I * RS;

  union XOutU {
    float4 x_f32[BM][8][8];          // 8,192 B
    uint8_t s_sc[2][32][80];         // 5,120 B
    __align__(16) bf16 out[BM][40];  // 640 B (stride 80B = 20 banks -> 0 conflicts!)
  };
  __shared__ XOutU su;
  __shared__ float s_p02[4][BM][128];     // 16,384 B
  __shared__ uint32_t s_sc_pack[10][128]; // 5,120 B
  __shared__ int s_tok[BM];               // 32 B (total 29,728 B -> 3 CTAs/SM!)

  {
    const uint4* sg_u4 = reinterpret_cast<const uint4*>(s13 + ((long long)e * (2 * MOE_I) + n_base) * 80);
    const uint4* su_u4 = reinterpret_cast<const uint4*>(s13 + ((long long)e * (2 * MOE_I) + MOE_I + n_base) * 80);
    uint4* dst_g = reinterpret_cast<uint4*>(&su.s_sc[0][0][0]);
    uint4* dst_u = reinterpret_cast<uint4*>(&su.s_sc[1][0][0]);
    for (int i = tid; i < 160; i += 128) {
      dst_g[i] = __ldg(sg_u4 + i);
      dst_u[i] = __ldg(su_u4 + i);
    }
  }
  __syncthreads();

#pragma unroll
  for (int s = 0; s < 10; ++s) {
    const int blk = v5_slab_of(s) * 8 + lane_g;
    s_sc_pack[s][tid] = static_cast<uint32_t>(su.s_sc[0][ch0][blk]) |
                        (static_cast<uint32_t>(su.s_sc[0][ch1][blk]) << 8) |
                        (static_cast<uint32_t>(su.s_sc[1][ch0][blk]) << 16) |
                        (static_cast<uint32_t>(su.s_sc[1][ch1][blk]) << 24);
  }
  __syncthreads();

  {
    const size_t coff0 = (size_t)lane_g * 16;
    prefetch_l1(w_base + coff0);
    prefetch_l1(w_base + RS + coff0);
    prefetch_l1(w_base + US + coff0);
    prefetch_l1(w_base + US + RS + coff0);
  }

  const int ld_u  = tid & 31;
  const int ld_b  = ld_u >> 2;
  const int ld_q0 = (ld_u & 3) * 2;
  const int ld_u4 = ld_u;
  const int ld_c0 = ld_b ^ ld_q0;
  const int ld_c1 = ld_b ^ (ld_q0 + 1);
  constexpr int N_LD = 2;

  for (int m_base = 0; m_base < cnt; m_base += BM) {
    const int bm = min(BM, cnt - m_base);
    if (tid < BM) s_tok[tid] = (tid < bm) ? sorted_tok_idx[start + m_base + tid] : -1;
    __syncthreads();
    uint4 xq[N_LD];
#pragma unroll
    for (int k = 0; k < N_LD; ++k) {
      const int lm = wid + k * 4;
      const int tk = s_tok[lm];
      xq[k] = (tk >= 0) ? __ldg(reinterpret_cast<const uint4*>(x + (long long)tk * MOE_H) + ld_u4)
                        : make_uint4(0, 0, 0, 0);
    }

    float accA[4][BM];
    float accB[4][BM];

#pragma unroll 1
    for (int step = 0; step < 10; ++step) {
      const size_t coff = (size_t)(v5_slab_of(step) * 8 + lane_g) * 16;
      const uint4 wg0_c = ld_ca_128(w_base + coff);
      const uint4 wg1_c = ld_ca_128(w_base + RS + coff);
      const uint4 wu0_c = ld_ca_128(w_base + US + coff);
      const uint4 wu1_c = ld_ca_128(w_base + US + RS + coff);
#pragma unroll
      for (int k = 0; k < N_LD; ++k) {
        const int lm = wid + k * 4;
        float4 f0, f1;
        bf16u4_to_f32x2(xq[k], f0, f1);
        su.x_f32[lm][ld_q0][ld_c0] = f0;
        su.x_f32[lm][ld_q0 + 1][ld_c1] = f1;
      }
      __syncthreads();

      if (step < 9) {
        const int nsl = v5_slab_of(step + 1);
        const size_t noff = (size_t)(nsl * 8 + lane_g) * 16;
        prefetch_l1(w_base + noff);
        prefetch_l1(w_base + RS + noff);
        prefetch_l1(w_base + US + noff);
        prefetch_l1(w_base + US + RS + noff);
#pragma unroll
        for (int k = 0; k < N_LD; ++k) {
          const int lm = wid + k * 4;
          const int tk = s_tok[lm];
          if (tk >= 0) {
            xq[k] = __ldg(reinterpret_cast<const uint4*>(x + (long long)tk * MOE_H + nsl * 256) + ld_u4);
          }
        }
      } else if (m_base + BM < cnt) {
        const size_t noff = (size_t)lane_g * 16;
        prefetch_l1(w_base + noff);
        prefetch_l1(w_base + RS + noff);
        prefetch_l1(w_base + US + noff);
        prefetch_l1(w_base + US + RS + noff);
      }

      float bd[4][BM] = {{0}};
      auto run_qf = [&](uint32_t rw0, uint32_t rw1, uint32_t rw2, uint32_t rw3, int qf, bool hi) {
        const int col = lane_g ^ qf;
        float wf0[4], wf1[4], wf2[4], wf3[4];
        const float4 x0 = su.x_f32[0][qf][col];
        const float4 x1 = su.x_f32[1][qf][col];
        const float4 x2 = su.x_f32[2][qf][col];
        const float4 x3 = su.x_f32[3][qf][col];
        if (hi) {
          dequant4_e2m1_hi_ptx(rw0, wf0); dequant4_e2m1_hi_ptx(rw1, wf1);
          dequant4_e2m1_hi_ptx(rw2, wf2); dequant4_e2m1_hi_ptx(rw3, wf3);
        } else {
          dequant4_e2m1_lo_ptx(rw0, wf0); dequant4_e2m1_lo_ptx(rw1, wf1);
          dequant4_e2m1_lo_ptx(rw2, wf2); dequant4_e2m1_lo_ptx(rw3, wf3);
        }
        fma2x4_interleaved(wf0, wf1, x0, x1, x2, x3,
                           bd[0][0], bd[1][0], bd[0][1], bd[1][1],
                           bd[0][2], bd[1][2], bd[0][3], bd[1][3]);
        fma2x4_interleaved(wf2, wf3, x0, x1, x2, x3,
                           bd[2][0], bd[3][0], bd[2][1], bd[3][1],
                           bd[2][2], bd[3][2], bd[2][3], bd[3][3]);
        const float4 x4 = su.x_f32[4][qf][col];
        const float4 x5 = su.x_f32[5][qf][col];
        const float4 x6 = su.x_f32[6][qf][col];
        const float4 x7 = su.x_f32[7][qf][col];
        fma2x4_interleaved(wf0, wf1, x4, x5, x6, x7,
                           bd[0][4], bd[1][4], bd[0][5], bd[1][5],
                           bd[0][6], bd[1][6], bd[0][7], bd[1][7]);
        fma2x4_interleaved(wf2, wf3, x4, x5, x6, x7,
                           bd[2][4], bd[3][4], bd[2][5], bd[3][5],
                           bd[2][6], bd[3][6], bd[2][7], bd[3][7]);
      };

      run_qf(wg0_c.x, wg1_c.x, wu0_c.x, wu1_c.x, 0, false);
      run_qf(wg0_c.x, wg1_c.x, wu0_c.x, wu1_c.x, 1, true);
      run_qf(wg0_c.y, wg1_c.y, wu0_c.y, wu1_c.y, 2, false);
      run_qf(wg0_c.y, wg1_c.y, wu0_c.y, wu1_c.y, 3, true);
      run_qf(wg0_c.z, wg1_c.z, wu0_c.z, wu1_c.z, 4, false);
      run_qf(wg0_c.z, wg1_c.z, wu0_c.z, wu1_c.z, 5, true);
      run_qf(wg0_c.w, wg1_c.w, wu0_c.w, wu1_c.w, 6, false);
      run_qf(wg0_c.w, wg1_c.w, wu0_c.w, wu1_c.w, 7, true);

      const uint32_t sp = s_sc_pack[step][tid];
      const float sc[4] = {
          decode_ue8m0(static_cast<uint8_t>(sp & 0xFFu)),
          decode_ue8m0(static_cast<uint8_t>((sp >> 8) & 0xFFu)),
          decode_ue8m0(static_cast<uint8_t>((sp >> 16) & 0xFFu)),
          decode_ue8m0(static_cast<uint8_t>((sp >> 24) & 0xFFu))};

      if (step == 0 || step == 5) {
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
          for (int m = 0; m < BM; ++m) accA[r][m] = __fmul_rn(bd[r][m], sc[r]);
      } else if (step == 1 || step == 2 || step == 6 || step == 7) {
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
          for (int m = 0; m < BM; ++m) accA[r][m] = __fadd_rn(accA[r][m], __fmul_rn(bd[r][m], sc[r]));
      } else if (step == 3 || step == 8) {
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
          for (int m = 0; m < BM; ++m) accB[r][m] = __fmul_rn(bd[r][m], sc[r]);
      } else if (step == 4) {
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
          for (int m = 0; m < BM; ++m)
            s_p02[r][m][tid] = __fadd_rn(accA[r][m], __fadd_rn(accB[r][m], __fmul_rn(bd[r][m], sc[r])));
      } else {
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
          for (int m = 0; m < BM; ++m)
            accA[r][m] = __fadd_rn(s_p02[r][m][tid], __fadd_rn(accA[r][m], __fadd_rn(accB[r][m], __fmul_rn(bd[r][m], sc[r]))));
      }
      __syncthreads();
    }

    reduce8_sum_xor_vec<BM>(accA[0]);
    reduce8_sum_xor_vec<BM>(accA[1]);
    reduce8_sum_xor_vec<BM>(accA[2]);
    reduce8_sum_xor_vec<BM>(accA[3]);
    float g0_v = accA[0][0], g1_v = accA[1][0], u0_v = accA[2][0], u1_v = accA[3][0];
#pragma unroll
    for (int m = 1; m < BM; ++m) {
      if (lane_g == m) {
        g0_v = accA[0][m]; g1_v = accA[1][m]; u0_v = accA[2][m]; u1_v = accA[3][m];
      }
    }
    if (lane_g < bm) {
      float g0 = g0_v / (1.0f + expf(-g0_v));
      float u0 = u0_v;
      float g1 = g1_v / (1.0f + expf(-g1_v));
      float u1 = u1_v;
      if (limit > 0.0f) {
        g0 = fminf(g0, limit); u0 = fmaxf(-limit, fminf(u0, limit));
        g1 = fminf(g1, limit); u1 = fmaxf(-limit, fminf(u1, limit));
      }
      *reinterpret_cast<__nv_bfloat162*>(&su.out[lane_g][ch0]) = __floats2bfloat162_rn(g0 * u0, g1 * u1);
    }
    __syncthreads();

    if (tid < bm * 4) {
      const int m = tid >> 2;
      const int q = tid & 3;
      const int slot = start + m_base + m;
      *reinterpret_cast<uint4*>(inter + (long long)slot * MOE_I + (int)blockIdx.x * 32 + q * 8) =
          *reinterpret_cast<const uint4*>(&su.out[m][q * 8]);
    }
    __syncthreads();
  }
}

// ----------------------------------------------------------------------------
// 10c. moe_mxfp4_down_v6_smallm_nr2 (T = 8..64)
//      - 128t, BN=32 (NR=2), 96 regs (5 CTAs/SM), 13.1 KB SMEM, 0 spills
//      - Coalesced s2 + conflict-free cnt==1 & cnt==2 fast paths, no early PDL
// Grid: [80 (= 2560/32), grid_y (<= 512), 1], Block: [128, 1, 1]
// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128, 5) moe_mxfp4_down_v6_smallm_nr2(
    const bf16* __restrict__ inter,
    const int8_t* __restrict__ w2,
    const uint8_t* __restrict__ s2,
    const int* __restrict__ active_experts,
    const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_orig_slot,
    bf16* __restrict__ expert_out) {
  const int act_idx = blockIdx.y;
  if (act_idx >= MOE_E) return;
  const int e = active_experts[act_idx];
  if (e < 0) return;
  const int start = expert_offsets[e];
  const int cnt = expert_offsets[e + 1] - start;
  if (cnt <= 0) return;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int lane_g = lane & 7;
  const int sub = lane >> 3;
  const int ch0 = (wid * 4 + sub) * 2;
  const int ch1 = ch0 + 1;
  const int n_base = blockIdx.x * 32;

  const long long row0 = (long long)e * MOE_H + n_base + ch0;
  const uint8_t* w_r0 = reinterpret_cast<const uint8_t*>(w2) + row0 * (MOE_I / 2);
  const uint8_t* w_r1 = w_r0 + (MOE_I / 2);

  const uint4 w0_0 = ld_w_128(w_r0 + (lane_g + 0) * 16);
  const uint4 w0_1 = ld_w_128(w_r0 + (lane_g + 8) * 16);
  const uint4 w0_2 = ld_w_128(w_r0 + (lane_g + 16) * 16);
  const uint4 w1_0 = ld_w_128(w_r1 + (lane_g + 0) * 16);
  const uint4 w1_1 = ld_w_128(w_r1 + (lane_g + 8) * 16);
  const uint4 w1_2 = ld_w_128(w_r1 + (lane_g + 16) * 16);

  union InterU {
    uint4 c12[2][3][4][8];            // 3,072 B (conflict-free swizzled!)
    float4 multi[4][3][8][8];         // 12,288 B
    __align__(16) bf16 out[4][32];    // 256 B
  };
  __shared__ InterU su;
  __shared__ uint8_t s_sc[32][24];    // 768 B

  if (tid < 48) {
    const uint4* s2_u4 = reinterpret_cast<const uint4*>(s2 + ((long long)e * MOE_H + n_base) * 24);
    reinterpret_cast<uint4*>(&s_sc[0][0])[tid] = __ldg(s2_u4 + tid);
  }

  const uint4* inter_u4 = reinterpret_cast<const uint4*>(inter);
  if (cnt == 1) {
    if (tid < 96) {
      const int bg = tid >> 5, b = (tid >> 2) & 7, q = tid & 3;
      su.c12[0][bg][q][b ^ (q << 1)] = inter_u4[(long long)start * 96 + tid];
    }
    const int orig_slot = sorted_orig_slot[start];
    __syncthreads();

    auto dot_bg1 = [&](uint4 wa, uint4 wb, int bg, float& d0, float& d1) {
      const uint32_t wwa[4] = {wa.x, wa.y, wa.z, wa.w};
      const uint32_t wwb[4] = {wb.x, wb.y, wb.z, wb.w};
      float a0 = 0.f, a1 = 0.f;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const uint4 xq = su.c12[0][bg][q][lane_g ^ (q << 1)];
        float4 f0, f1;
        bf16u4_to_f32x2(xq, f0, f1);
        float wfa[4], wfb[4];
        dequant4_e2m1_lo_ptx(wwa[q], wfa); dequant4_e2m1_lo_ptx(wwb[q], wfb);
        a0 = fmaf(wfa[0], f0.x, a0); a1 = fmaf(wfb[0], f0.x, a1);
        a0 = fmaf(wfa[1], f0.y, a0); a1 = fmaf(wfb[1], f0.y, a1);
        a0 = fmaf(wfa[2], f0.z, a0); a1 = fmaf(wfb[2], f0.z, a1);
        a0 = fmaf(wfa[3], f0.w, a0); a1 = fmaf(wfb[3], f0.w, a1);
        dequant4_e2m1_hi_ptx(wwa[q], wfa); dequant4_e2m1_hi_ptx(wwb[q], wfb);
        a0 = fmaf(wfa[0], f1.x, a0); a1 = fmaf(wfb[0], f1.x, a1);
        a0 = fmaf(wfa[1], f1.y, a0); a1 = fmaf(wfb[1], f1.y, a1);
        a0 = fmaf(wfa[2], f1.z, a0); a1 = fmaf(wfb[2], f1.z, a1);
        a0 = fmaf(wfa[3], f1.w, a0); a1 = fmaf(wfb[3], f1.w, a1);
      }
      d0 = a0; d1 = a1;
    };
    float d00, d10, d02, d12, d01, d11;
    dot_bg1(w0_0, w1_0, 0, d00, d10);
    dot_bg1(w0_2, w1_2, 2, d02, d12);
    dot_bg1(w0_1, w1_1, 1, d01, d11);
    const float p00 = __fmul_rn(d00, decode_ue8m0(s_sc[ch0][lane_g + 0]));
    const float p02 = __fmul_rn(d02, decode_ue8m0(s_sc[ch0][lane_g + 16]));
    const float p01 = __fmul_rn(d01, decode_ue8m0(s_sc[ch0][lane_g + 8]));
    const float p10 = __fmul_rn(d10, decode_ue8m0(s_sc[ch1][lane_g + 0]));
    const float p12 = __fmul_rn(d12, decode_ue8m0(s_sc[ch1][lane_g + 16]));
    const float p11 = __fmul_rn(d11, decode_ue8m0(s_sc[ch1][lane_g + 8]));
    float a0 = reduce8_sum(__fadd_rn(__fadd_rn(p00, p02), __fadd_rn(p01, 0.0f)));
    float a1 = reduce8_sum(__fadd_rn(__fadd_rn(p10, p12), __fadd_rn(p11, 0.0f)));
    __syncthreads();
    if (lane_g == 0) *reinterpret_cast<__nv_bfloat162*>(&su.out[0][ch0]) = __floats2bfloat162_rn(a0, a1);
    __syncthreads();
    if (tid < 4) {
      *reinterpret_cast<uint4*>(expert_out + (long long)orig_slot * MOE_H + n_base + tid * 8) =
          *reinterpret_cast<const uint4*>(&su.out[0][tid * 8]);
    }
    return;
  }

  if (cnt == 2) {
    if (tid < 96) {
      const int bg = tid >> 5, b = (tid >> 2) & 7, q = tid & 3, c = b ^ (q << 1);
      su.c12[0][bg][q][c] = inter_u4[(long long)(start + 0) * 96 + tid];
      su.c12[1][bg][q][c] = inter_u4[(long long)(start + 1) * 96 + tid];
    }
    const int orig0 = sorted_orig_slot[start];
    const int orig1 = sorted_orig_slot[start + 1];
    __syncthreads();

    auto dot_bg2 = [&](uint4 wa, uint4 wb, int bg, float& d00, float& d10, float& d01, float& d11) {
      const uint32_t wwa[4] = {wa.x, wa.y, wa.z, wa.w};
      const uint32_t wwb[4] = {wb.x, wb.y, wb.z, wb.w};
      float r00 = 0.f, r10 = 0.f, r01 = 0.f, r11 = 0.f;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int c = lane_g ^ (q << 1);
        float4 a0, a1, b0, b1;
        bf16u4_to_f32x2(su.c12[0][bg][q][c], a0, a1);
        bf16u4_to_f32x2(su.c12[1][bg][q][c], b0, b1);
        float wfa[4], wfb[4];
        dequant4_e2m1_lo_ptx(wwa[q], wfa); dequant4_e2m1_lo_ptx(wwb[q], wfb);
        fma2x2_interleaved(wfa, wfb, a0, b0, r00, r10, r01, r11);
        dequant4_e2m1_hi_ptx(wwa[q], wfa); dequant4_e2m1_hi_ptx(wwb[q], wfb);
        fma2x2_interleaved(wfa, wfb, a1, b1, r00, r10, r01, r11);
      }
      d00 = r00; d10 = r10; d01 = r01; d11 = r11;
    };
    float a0[2], a1[2];
    float t00, t10, t01, t11;
    dot_bg2(w0_0, w1_0, 0, t00, t10, t01, t11);
    float s0 = decode_ue8m0(s_sc[ch0][lane_g + 0]), s1 = decode_ue8m0(s_sc[ch1][lane_g + 0]);
    a0[0] = __fmul_rn(t00, s0); a1[0] = __fmul_rn(t10, s1);
    a0[1] = __fmul_rn(t01, s0); a1[1] = __fmul_rn(t11, s1);

    dot_bg2(w0_2, w1_2, 2, t00, t10, t01, t11);
    s0 = decode_ue8m0(s_sc[ch0][lane_g + 16]); s1 = decode_ue8m0(s_sc[ch1][lane_g + 16]);
    a0[0] = __fadd_rn(a0[0], __fmul_rn(t00, s0)); a1[0] = __fadd_rn(a1[0], __fmul_rn(t10, s1));
    a0[1] = __fadd_rn(a0[1], __fmul_rn(t01, s0)); a1[1] = __fadd_rn(a1[1], __fmul_rn(t11, s1));

    dot_bg2(w0_1, w1_1, 1, t00, t10, t01, t11);
    s0 = decode_ue8m0(s_sc[ch0][lane_g + 8]); s1 = decode_ue8m0(s_sc[ch1][lane_g + 8]);
    a0[0] = __fadd_rn(a0[0], __fadd_rn(__fmul_rn(t00, s0), 0.0f));
    a1[0] = __fadd_rn(a1[0], __fadd_rn(__fmul_rn(t10, s1), 0.0f));
    a0[1] = __fadd_rn(a0[1], __fadd_rn(__fmul_rn(t01, s0), 0.0f));
    a1[1] = __fadd_rn(a1[1], __fadd_rn(__fmul_rn(t11, s1), 0.0f));

    reduce8_sum_vec<2>(a0); reduce8_sum_vec<2>(a1);
    __syncthreads();
    if (lane_g == 0) {
      *reinterpret_cast<__nv_bfloat162*>(&su.out[0][ch0]) = __floats2bfloat162_rn(a0[0], a1[0]);
      *reinterpret_cast<__nv_bfloat162*>(&su.out[1][ch0]) = __floats2bfloat162_rn(a0[1], a1[1]);
    }
    __syncthreads();
    if (tid < 8) {
      const int m = tid >> 2, q = tid & 3;
      const int orig = (m == 0) ? orig0 : orig1;
      *reinterpret_cast<uint4*>(expert_out + (long long)orig * MOE_H + n_base + q * 8) =
          *reinterpret_cast<const uint4*>(&su.out[m][q * 8]);
    }
    return;
  }

  // cnt >= 3: BM=4 path with coalesced s_sc
  const int m0 = (tid < 96) ? 0 : 1, u0 = (tid < 96) ? tid : (tid - 96);
  const int m1 = (tid < 64) ? 1 : 2, u1 = (tid < 64) ? (tid + 32) : (tid - 64);
  const int m2 = (tid < 32) ? 2 : 3, u2 = (tid < 32) ? (tid + 64) : (tid - 32);

  auto store_u4 = [&](int m, int u, uint4 xq) {
    const int bg = u >> 5, b = (u >> 2) & 7, q0 = (u & 3) * 2;
    float4 f0, f1;
    bf16u4_to_f32x2(xq, f0, f1);
    su.multi[m][bg][q0][b ^ q0] = f0;
    su.multi[m][bg][q0 + 1][b ^ (q0 + 1)] = f1;
  };

  uint4 p0 = inter_u4[(long long)(start + m0) * 96 + u0];
  uint4 p1 = inter_u4[(long long)(start + m1) * 96 + u1];
  uint4 p2 = (m2 < cnt) ? inter_u4[(long long)(start + m2) * 96 + u2] : make_uint4(0, 0, 0, 0);

  for (int m_base = 0; m_base < cnt; m_base += 4) {
    const int bm = min(4, cnt - m_base);
    store_u4(m0, u0, p0); store_u4(m1, u1, p1); store_u4(m2, u2, p2);
    __syncthreads();

    if (m_base + 4 < cnt) {
      const int nbm = min(4, cnt - (m_base + 4)), ns = start + m_base + 4;
      p0 = (m0 < nbm) ? inter_u4[(long long)(ns + m0) * 96 + u0] : make_uint4(0, 0, 0, 0);
      p1 = (m1 < nbm) ? inter_u4[(long long)(ns + m1) * 96 + u1] : make_uint4(0, 0, 0, 0);
      p2 = (m2 < nbm) ? inter_u4[(long long)(ns + m2) * 96 + u2] : make_uint4(0, 0, 0, 0);
    }

    float acc0[4] = {0, 0, 0, 0}, acc1[4] = {0, 0, 0, 0};
    auto run_bg = [&](uint4 wa, uint4 wb, int bg, int mode) {
      const uint32_t wwa[4] = {wa.x, wa.y, wa.z, wa.w};
      const uint32_t wwb[4] = {wb.x, wb.y, wb.z, wb.w};
      float b0[4] = {0, 0, 0, 0}, b1[4] = {0, 0, 0, 0};
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        float wfa[4], wfb[4];
        {
          const int qf = q * 2, col = lane_g ^ qf;
          const float4 x0 = su.multi[0][bg][qf][col], x1 = su.multi[1][bg][qf][col];
          dequant4_e2m1_lo_ptx(wwa[q], wfa); dequant4_e2m1_lo_ptx(wwb[q], wfb);
          const float4 x2 = su.multi[2][bg][qf][col], x3 = su.multi[3][bg][qf][col];
          fma2x4_interleaved(wfa, wfb, x0, x1, x2, x3, b0[0], b1[0], b0[1], b1[1], b0[2], b1[2], b0[3], b1[3]);
        }
        {
          const int qf = q * 2 + 1, col = lane_g ^ qf;
          const float4 x0 = su.multi[0][bg][qf][col], x1 = su.multi[1][bg][qf][col];
          dequant4_e2m1_hi_ptx(wwa[q], wfa); dequant4_e2m1_hi_ptx(wwb[q], wfb);
          const float4 x2 = su.multi[2][bg][qf][col], x3 = su.multi[3][bg][qf][col];
          fma2x4_interleaved(wfa, wfb, x0, x1, x2, x3, b0[0], b1[0], b0[1], b1[1], b0[2], b1[2], b0[3], b1[3]);
        }
      }
      const float sv0 = decode_ue8m0(s_sc[ch0][bg * 8 + lane_g]);
      const float sv1 = decode_ue8m0(s_sc[ch1][bg * 8 + lane_g]);
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        const float q0 = __fmul_rn(b0[m], sv0), q1 = __fmul_rn(b1[m], sv1);
        if (mode == 0) { acc0[m] = q0; acc1[m] = q1; }
        else if (mode == 1) { acc0[m] = __fadd_rn(acc0[m], q0); acc1[m] = __fadd_rn(acc1[m], q1); }
        else { acc0[m] = __fadd_rn(acc0[m], __fadd_rn(q0, 0.0f)); acc1[m] = __fadd_rn(acc1[m], __fadd_rn(q1, 0.0f)); }
      }
    };
    run_bg(w0_0, w1_0, 0, 0);
    run_bg(w0_2, w1_2, 2, 1);
    run_bg(w0_1, w1_1, 1, 2);

    reduce8_sum_vec<4>(acc0); reduce8_sum_vec<4>(acc1);
    __syncthreads();
    if (lane_g == 0) {
#pragma unroll
      for (int m = 0; m < 4; ++m) if (m < bm)
        *reinterpret_cast<__nv_bfloat162*>(&su.out[m][ch0]) = __floats2bfloat162_rn(acc0[m], acc1[m]);
    }
    __syncthreads();
    if (tid < bm * 4) {
      const int m = tid >> 2, q = tid & 3;
      const int orig = sorted_orig_slot[start + m_base + m];
      *reinterpret_cast<uint4*>(expert_out + (long long)orig * MOE_H + n_base + q * 8) =
          *reinterpret_cast<const uint4*>(&su.out[m][q * 8]);
    }
    __syncthreads();
  }
}

// ----------------------------------------------------------------------------
// 10d. moe_mxfp4_down_v6_nr4_bm8 (T = 65..512, 4 CTAs/SM, 128 regs, 17.9 KB)
//      moe_mxfp4_down_v6_nr4_bm12 (T >= 513,   3 CTAs/SM, 168 regs, 26.1 KB)
//      - Double-buffered x_f32 (3 barriers/tile), per-step L1-cached ld_nc_128,
//        coalesced s2 + s_sc_pack, 0 spills, 100% bit-exact.
// Grid: [40 (= 2560/64), grid_y (<= 512), 1], Block: [128, 1, 1]
// ----------------------------------------------------------------------------
template <int BM>
__device__ __forceinline__ void down_v6_nr4_dbuf_impl(
    const bf16* __restrict__ inter,
    const int8_t* __restrict__ w2,
    const uint8_t* __restrict__ s2,
    const int* __restrict__ active_experts,
    const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_orig_slot,
    bf16* __restrict__ expert_out) {
  const int act_idx = blockIdx.y;
  if (act_idx >= MOE_E) return;
  const int e = active_experts[act_idx];
  if (e < 0) return;
  const int start = expert_offsets[e];
  const int cnt = expert_offsets[e + 1] - start;
  if (cnt <= 0) return;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int lane_g = lane & 7;
  const int sub = lane >> 3;
  const int ch_base = (wid * 4 + sub) * 4;
  const int n_base = blockIdx.x * 64;

  const long long row0 = (long long)e * MOE_H + n_base + ch_base;
  const uint8_t* w_base = reinterpret_cast<const uint8_t*>(w2) + row0 * (MOE_I / 2);
  constexpr size_t RS = MOE_I / 2;

  {
    const size_t off0 = (size_t)lane_g * 16;
    prefetch_l1(w_base + 0 * RS + off0);
    prefetch_l1(w_base + 1 * RS + off0);
    prefetch_l1(w_base + 2 * RS + off0);
    prefetch_l1(w_base + 3 * RS + off0);
  }

  union DownU {
    float4 x_f32[2][BM][8][8];       // BM=8: 16 KB
    uint8_t s_sc[64][24];            // 1,536 B
    __align__(16) bf16 out[BM][72];  // 1,152 B (stride 144B = 36 banks -> 0 conflicts!)
  };
  __shared__ DownU su;
  __shared__ uint32_t s_sc_pack[3][128]; // 1,536 B
  __shared__ int s_orig[BM];             // 32 B

  if (tid < 96) {
    const uint4* s2_u4 = reinterpret_cast<const uint4*>(s2 + ((long long)e * MOE_H + n_base) * 24);
    reinterpret_cast<uint4*>(&su.s_sc[0][0])[tid] = __ldg(s2_u4 + tid);
  }
  __syncthreads();
#pragma unroll
  for (int st = 0; st < 3; ++st) {
    const int bg = (st == 0) ? 0 : ((st == 1) ? 2 : 1);
    const int blk = bg * 8 + lane_g;
    s_sc_pack[st][tid] = static_cast<uint32_t>(su.s_sc[ch_base + 0][blk]) |
                         (static_cast<uint32_t>(su.s_sc[ch_base + 1][blk]) << 8) |
                         (static_cast<uint32_t>(su.s_sc[ch_base + 2][blk]) << 16) |
                         (static_cast<uint32_t>(su.s_sc[ch_base + 3][blk]) << 24);
  }
  __syncthreads();

  const int ld_u  = tid & 31;
  const int ld_b  = ld_u >> 2;
  const int ld_q0 = (ld_u & 3) * 2;
  const int ld_u4 = ld_u;
  const int ld_c0 = ld_b ^ ld_q0;
  const int ld_c1 = ld_b ^ (ld_q0 + 1);
  constexpr int N_LD = BM / 4;

  const uint4* inter_u4 = reinterpret_cast<const uint4*>(inter);
  uint4 xq[N_LD];
  {
    const int bm0 = min(BM, cnt);
#pragma unroll
    for (int k = 0; k < N_LD; ++k) {
      const int lm = (tid >> 5) + k * 4;
      xq[k] = (lm < bm0) ? inter_u4[(long long)(start + lm) * 96 + ld_u4] : make_uint4(0, 0, 0, 0);
    }
  }

  for (int m_base = 0; m_base < cnt; m_base += BM) {
    const int bm = min(BM, cnt - m_base);
    const int bs = start + m_base;
    if (tid < BM) s_orig[tid] = (tid < bm) ? __ldg(sorted_orig_slot + bs + tid) : 0;
    float acc[4][BM];

#pragma unroll 1
    for (int step = 0; step < 3; ++step) {
      const int cur_b = step & 1;
      const int bg = (step == 0) ? 0 : ((step == 1) ? 2 : 1);
      const size_t off = (size_t)(bg * 8 + lane_g) * 16;
#pragma unroll
      for (int k = 0; k < N_LD; ++k) {
        const int lm = (tid >> 5) + k * 4;
        float4 f0, f1;
        bf16u4_to_f32x2(xq[k], f0, f1);
        su.x_f32[cur_b][lm][ld_q0][ld_c0] = f0;
        su.x_f32[cur_b][lm][ld_q0 + 1][ld_c1] = f1;
      }
      const uint4 wv0 = ld_ca_128(w_base + 0 * RS + off);
      const uint4 wv1 = ld_ca_128(w_base + 1 * RS + off);
      const uint4 wv2 = ld_ca_128(w_base + 2 * RS + off);
      const uint4 wv3 = ld_ca_128(w_base + 3 * RS + off);
      __syncthreads();

      if (step < 2) {
        const int nbg = (step == 0) ? 2 : 1;
#pragma unroll
        for (int k = 0; k < N_LD; ++k) {
          const int lm = (tid >> 5) + k * 4;
          if (lm < bm) xq[k] = inter_u4[(long long)(bs + lm) * 96 + nbg * 32 + ld_u4];
        }
      }

      float bd[4][BM] = {{0}};
      auto run_qf = [&](uint32_t rw0, uint32_t rw1, uint32_t rw2, uint32_t rw3, int qf, bool hi) {
        const int col = lane_g ^ qf;
        float wf0[4], wf1[4], wf2[4], wf3[4];
        if (hi) {
          dequant4_e2m1_hi_ptx(rw0, wf0); dequant4_e2m1_hi_ptx(rw1, wf1);
          dequant4_e2m1_hi_ptx(rw2, wf2); dequant4_e2m1_hi_ptx(rw3, wf3);
        } else {
          dequant4_e2m1_lo_ptx(rw0, wf0); dequant4_e2m1_lo_ptx(rw1, wf1);
          dequant4_e2m1_lo_ptx(rw2, wf2); dequant4_e2m1_lo_ptx(rw3, wf3);
        }
#pragma unroll
        for (int g = 0; g < BM; g += 4) {
          const float4 x0 = su.x_f32[cur_b][g + 0][qf][col];
          const float4 x1 = su.x_f32[cur_b][g + 1][qf][col];
          const float4 x2 = su.x_f32[cur_b][g + 2][qf][col];
          const float4 x3 = su.x_f32[cur_b][g + 3][qf][col];
          fma2x4_interleaved(wf0, wf1, x0, x1, x2, x3,
                             bd[0][g+0], bd[1][g+0], bd[0][g+1], bd[1][g+1],
                             bd[0][g+2], bd[1][g+2], bd[0][g+3], bd[1][g+3]);
          fma2x4_interleaved(wf2, wf3, x0, x1, x2, x3,
                             bd[2][g+0], bd[3][g+0], bd[2][g+1], bd[3][g+1],
                             bd[2][g+2], bd[3][g+2], bd[2][g+3], bd[3][g+3]);
        }
      };

      run_qf(wv0.x, wv1.x, wv2.x, wv3.x, 0, false);
      run_qf(wv0.x, wv1.x, wv2.x, wv3.x, 1, true);
      run_qf(wv0.y, wv1.y, wv2.y, wv3.y, 2, false);
      run_qf(wv0.y, wv1.y, wv2.y, wv3.y, 3, true);
      if (step < 2) {
        const int nbg = (step == 0) ? 2 : 1;
        const size_t noff = (size_t)(nbg * 8 + lane_g) * 16;
        prefetch_l1(w_base + 0 * RS + noff);
        prefetch_l1(w_base + 1 * RS + noff);
        prefetch_l1(w_base + 2 * RS + noff);
        prefetch_l1(w_base + 3 * RS + noff);
      } else if (m_base + BM < cnt) {
        const size_t noff = (size_t)lane_g * 16;
        prefetch_l1(w_base + 0 * RS + noff);
        prefetch_l1(w_base + 1 * RS + noff);
        prefetch_l1(w_base + 2 * RS + noff);
        prefetch_l1(w_base + 3 * RS + noff);
      }
      run_qf(wv0.z, wv1.z, wv2.z, wv3.z, 4, false);
      run_qf(wv0.z, wv1.z, wv2.z, wv3.z, 5, true);
      run_qf(wv0.w, wv1.w, wv2.w, wv3.w, 6, false);
      run_qf(wv0.w, wv1.w, wv2.w, wv3.w, 7, true);

      const uint32_t sp = s_sc_pack[step][tid];
      const float s_v[4] = {
          decode_ue8m0(static_cast<uint8_t>(sp & 0xFFu)),
          decode_ue8m0(static_cast<uint8_t>((sp >> 8) & 0xFFu)),
          decode_ue8m0(static_cast<uint8_t>((sp >> 16) & 0xFFu)),
          decode_ue8m0(static_cast<uint8_t>((sp >> 24) & 0xFFu))};
#pragma unroll
      for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int m = 0; m < BM; ++m) {
          const float p = __fmul_rn(bd[r][m], s_v[r]);
          if (step == 0) acc[r][m] = p;
          else if (step == 1) acc[r][m] = __fadd_rn(acc[r][m], p);
          else acc[r][m] = __fadd_rn(acc[r][m], __fadd_rn(p, 0.0f));
        }
      }
    }
    __syncthreads();

    if (m_base + BM < cnt) {
      const int nbm = min(BM, cnt - (m_base + BM));
      const int nbs = start + m_base + BM;
#pragma unroll
      for (int k = 0; k < N_LD; ++k) {
        const int lm = (tid >> 5) + k * 4;
        xq[k] = (lm < nbm) ? inter_u4[(long long)(nbs + lm) * 96 + ld_u4] : make_uint4(0, 0, 0, 0);
      }
    }

    if constexpr (BM == 8) {
      reduce8_sum_xor_vec<BM>(acc[0]);
      reduce8_sum_xor_vec<BM>(acc[1]);
      reduce8_sum_xor_vec<BM>(acc[2]);
      reduce8_sum_xor_vec<BM>(acc[3]);
      float a0 = acc[0][0], a1 = acc[1][0], a2 = acc[2][0], a3 = acc[3][0];
#pragma unroll
      for (int m = 1; m < BM; ++m) {
        if (lane_g == m) { a0 = acc[0][m]; a1 = acc[1][m]; a2 = acc[2][m]; a3 = acc[3][m]; }
      }
      if (lane_g < bm) {
        __nv_bfloat162 p0 = __floats2bfloat162_rn(a0, a1);
        __nv_bfloat162 p1 = __floats2bfloat162_rn(a2, a3);
        uint2 u2;
        u2.x = *reinterpret_cast<const uint32_t*>(&p0);
        u2.y = *reinterpret_cast<const uint32_t*>(&p1);
        *reinterpret_cast<uint2*>(&su.out[lane_g][ch_base]) = u2;
      }
    } else {
      reduce8_sum_4x<BM>(acc);
      if (lane_g == 0) {
#pragma unroll
        for (int m = 0; m < BM; ++m) if (m < bm) {
          __nv_bfloat162 p0 = __floats2bfloat162_rn(acc[0][m], acc[1][m]);
          __nv_bfloat162 p1 = __floats2bfloat162_rn(acc[2][m], acc[3][m]);
          uint2 u2;
          u2.x = *reinterpret_cast<const uint32_t*>(&p0);
          u2.y = *reinterpret_cast<const uint32_t*>(&p1);
          *reinterpret_cast<uint2*>(&su.out[m][ch_base]) = u2;
        }
      }
    }
    __syncthreads();

    for (int idx = tid; idx < bm * 8; idx += 128) {
      const int m = idx >> 3;
      const int q = idx & 7;
      const int orig_slot = s_orig[m];
      *reinterpret_cast<uint4*>(expert_out + (long long)orig_slot * MOE_H + n_base + q * 8) =
          *reinterpret_cast<const uint4*>(&su.out[m][q * 8]);
    }
    __syncthreads();
  }
}

extern "C" __global__ void __launch_bounds__(128, 4) moe_mxfp4_down_v6_nr4_bm8(
    const bf16* inter, const int8_t* w2, const uint8_t* s2,
    const int* active_experts, const int* expert_offsets, const int* sorted_orig_slot,
    bf16* expert_out) {
  down_v6_nr4_dbuf_impl<8>(inter, w2, s2, active_experts, expert_offsets, sorted_orig_slot, expert_out);
}

// ============================================================================
// 11. Bit-Exact Fused MoE Combine + Residual Add + RMSNorm (+ SM120 FP8 Quant)
//     Grid: [T, 1, 1], Block: [320, 1, 1] (10 warps = 20 half-warps = 320 uint4!)
//     - 100% parallel single-pass combine + single-pass 20-group FP8 quant!
//     - L2::evict_first on streaming expert_out/shared_out/residual/h_norm at T>=512
//       keeps fp8_aq (10.5 MB) + fp8_sa (0.3 MB) 100% hot in GB10's 24 MiB L2!
//     - 0 bit diffs vs moe_combine_add_residual_v2 + rms_norm_bf16{_fp8}_v2.
// ============================================================================

__device__ __forceinline__ uint64_t moe_l2_evict_first() {
  uint64_t p = 0;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
#endif
  return p;
}

__device__ __forceinline__ uint4 moe_ld_u4_evict(const uint4* ptr, uint64_t policy) {
  uint4 v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr), "l"(policy));
#else
  v = __ldg(ptr);
#endif
  return v;
}

__device__ __forceinline__ uint4 moe_ld_rw_u4_evict(const uint4* ptr, uint64_t policy) {
  uint4 v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr), "l"(policy));
#else
  v = *ptr;
#endif
  return v;
}

__device__ __forceinline__ void moe_st_u4_evict(uint4* ptr, uint4 v, uint64_t policy) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
               :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(policy)
               : "memory");
#else
  *ptr = v;
#endif
}

__device__ __forceinline__ void moe_unpack_bf16x8_to_f32(uint4 v, float out[8]) {
  const uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    out[2 * i + 0] = __uint_as_float(words[i] << 16);
    out[2 * i + 1] = __uint_as_float(words[i] & 0xFFFF0000u);
  }
}

__device__ __forceinline__ uint4 moe_pack_f32x8_to_bf16x8(const float in[8]) {
  uint4 out;
  __nv_bfloat162 b0 = __floats2bfloat162_rn(in[0], in[1]);
  __nv_bfloat162 b1 = __floats2bfloat162_rn(in[2], in[3]);
  __nv_bfloat162 b2 = __floats2bfloat162_rn(in[4], in[5]);
  __nv_bfloat162 b3 = __floats2bfloat162_rn(in[6], in[7]);
  out.x = *reinterpret_cast<const uint32_t*>(&b0);
  out.y = *reinterpret_cast<const uint32_t*>(&b1);
  out.z = *reinterpret_cast<const uint32_t*>(&b2);
  out.w = *reinterpret_cast<const uint32_t*>(&b3);
  return out;
}

__device__ __forceinline__ void moe_quant_bf16x8_halfwarp_sm120(
    uint4 bv,
    int kb,
    int row,
    int rows,
    int vec_idx,
    uint8_t* __restrict__ aq_out,
    float* __restrict__ sa_out) {
  const int lane16 = threadIdx.x & 15;
  const uint32_t hw_mask = ((threadIdx.x >> 4) & 1) ? 0xFFFF0000u : 0x0000FFFFu;
  float q[8];
  moe_unpack_bf16x8_to_f32(bv, q);
  float amax = fmaxf(fmaxf(fabsf(q[0]), fabsf(q[1])), fmaxf(fabsf(q[2]), fabsf(q[3])));
  amax = fmaxf(amax, fmaxf(fmaxf(fabsf(q[4]), fabsf(q[5])), fmaxf(fabsf(q[6]), fabsf(q[7]))));
#pragma unroll
  for (int off = 8; off > 0; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, off, 16));
  }
  const float scale = fmaxf(amax, 1e-12f) * (1.0f / 448.0f);
  if (lane16 == 0) {
    sa_out[static_cast<int64_t>(kb) * rows + row] = scale;
  }
  uint16_t e4[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;"
        : "=h"(e4[i])
        : "f"(__fdiv_rn(q[2 * i], scale)), "f"(__fdiv_rn(q[2 * i + 1], scale)));
  }
  reinterpret_cast<uint2*>(aq_out + static_cast<int64_t>(row) * MOE_H)[vec_idx] =
      *reinterpret_cast<const uint2*>(e4);
}

// Grid: [T, 1, 1], Block: [320, 1, 1], PDL.
template <bool USE_FP8>
__device__ __forceinline__ void moe_combine_rms_norm_impl(
    bf16* __restrict__ residual,
    const bf16* __restrict__ expert_out,
    const float* __restrict__ topk_weights,
    const bf16* __restrict__ shared_out,
    const bf16* __restrict__ norm_weight,
    bf16* __restrict__ norm_out,
    uint8_t* __restrict__ aq_out,
    float* __restrict__ sa_out,
    int T,
    float eps) {
  const int row = blockIdx.x;
  if (row >= T) return;
  const int tid = threadIdx.x; // 0..319 (10 warps = 20 half-warps = 320 uint4 = 2560 bf16!)

  __shared__ float s_x[MOE_H]; // 10,240 B
  __shared__ float s_red[8];   // 32 B
  __shared__ float s_inv_rms;  // 4 B

  const uint64_t policy_ev = moe_l2_evict_first();

  // Preload read-only norm_weight and pre-fork residual BEFORE PDL wait!
  const uint4 wv = __ldg(reinterpret_cast<const uint4*>(norm_weight) + tid);
  uint4* r4 = reinterpret_cast<uint4*>(residual + (long long)row * MOE_H);
  const uint4* sh4 = reinterpret_cast<const uint4*>(shared_out + (long long)row * MOE_H);
  const uint4 r_in = USE_FP8 ? moe_ld_rw_u4_evict(r4 + tid, policy_ev) : r4[tid];

#if (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

  // Load shared_out and topk_weights strictly AFTER PDL wait so parallel-lane
  // sh_down (or mxfp4_down/route) cannot race under programmatic dependent launch.
  const uint4 sh_in = USE_FP8 ? moe_ld_u4_evict(sh4 + tid, policy_ev) : __ldg(sh4 + tid);
  const float4* w4 = reinterpret_cast<const float4*>(topk_weights + (long long)row * MOE_TOPK);
  const float4 wA = __ldg(w4 + 0);
  const float4 wB = __ldg(w4 + 1);
  const float ws[8] = {wA.x, wA.y, wA.z, wA.w, wB.x, wB.y, wB.z, wB.w};

  // 100% parallel single-pass 8-expert combine across all 320 threads!
  const uint4* eo4 = reinterpret_cast<const uint4*>(expert_out) + (long long)row * MOE_TOPK * 320 + tid;
  float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f, s4 = 0.f, s5 = 0.f, s6 = 0.f, s7 = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const uint4 u = USE_FP8 ? moe_ld_u4_evict(eo4 + (long long)k * 320, policy_ev) : __ldg(eo4 + (long long)k * 320);
    float4 a, b;
    bf16u4_to_f32x2(u, a, b);
    const float wk = ws[k];
    s0 = fmaf(wk, a.x, s0); s1 = fmaf(wk, a.y, s1);
    s2 = fmaf(wk, a.z, s2); s3 = fmaf(wk, a.w, s3);
    s4 = fmaf(wk, b.x, s4); s5 = fmaf(wk, b.y, s5);
    s6 = fmaf(wk, b.z, s6); s7 = fmaf(wk, b.w, s7);
  }
  float4 ra, rb, sha, shb;
  bf16u4_to_f32x2(r_in, ra, rb);
  bf16u4_to_f32x2(sh_in, sha, shb);
  float tot[8] = {
    (ra.x + s0) + sha.x, (ra.y + s1) + sha.y, (ra.z + s2) + sha.z, (ra.w + s3) + sha.w,
    (rb.x + s4) + shb.x, (rb.y + s5) + shb.y, (rb.z + s6) + shb.z, (rb.w + s7) + shb.w,
  };
  const uint4 rv_new = moe_pack_f32x8_to_bf16x8(tot);
  if constexpr (USE_FP8) {
    moe_st_u4_evict(r4 + tid, rv_new, policy_ev);
  } else {
    r4[tid] = rv_new;
  }

  float f0[8];
  moe_unpack_bf16x8_to_f32(rv_new, f0);
  float4* sx4 = reinterpret_cast<float4*>(s_x);
  sx4[tid * 2 + 0] = make_float4(f0[0], f0[1], f0[2], f0[3]);
  sx4[tid * 2 + 1] = make_float4(f0[4], f0[5], f0[6], f0[7]);
  __syncthreads();

  // Exact bit-for-bit rms_norm_bf16_v2 reduction order (warps 0..7 = tid 0..255)
  if (tid < 256) {
    float sq = 0.0f;
#pragma unroll
    for (int k = 0; k < 10; ++k) {
      const float v = s_x[k * 256 + tid];
      sq = fmaf(v, v, sq);
    }
    sq = warp_sum(sq);
    if ((tid & 31) == 0) s_red[tid >> 5] = sq;
  }
  __syncthreads();

  if (tid < 32) {
    float out = (tid < 8) ? s_red[tid] : 0.0f;
    out = warp_sum(out);
    if (tid == 0) s_inv_rms = rsqrtf(out / 2560.0f + eps);
  }
  __syncthreads();

  const float inv_rms = s_inv_rms;

  // 100% parallel normalize + store norm_out + 20-group SM120 FP8 quant across all 320 threads!
  uint4* y4 = reinterpret_cast<uint4*>(norm_out + (long long)row * MOE_H);
  float wf[8], outv[8];
  moe_unpack_bf16x8_to_f32(wv, wf);
#pragma unroll
  for (int u = 0; u < 8; ++u) {
    const float v = f0[u] * inv_rms;
    outv[u] = v * wf[u];
  }
  const uint4 yv = moe_pack_f32x8_to_bf16x8(outv);
  if constexpr (USE_FP8) {
    // Evict h_norm first at T>=512 so fp8_aq (10.5 MB) + fp8_sa stay 100% L2-hot for qkvfg/q_proj!
    moe_st_u4_evict(y4 + tid, yv, policy_ev);
    moe_quant_bf16x8_halfwarp_sm120(yv, tid >> 4, row, T, tid, aq_out, sa_out);
  } else {
    y4[tid] = yv;
  }

#if (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

extern "C" __global__ void __launch_bounds__(320, 4) moe_combine_rms_norm_bf16(
    bf16* __restrict__ residual,
    const bf16* __restrict__ expert_out,
    const float* __restrict__ topk_weights,
    const bf16* __restrict__ shared_out,
    const bf16* __restrict__ norm_weight,
    bf16* __restrict__ norm_out,
    int T,
    float eps) {
  moe_combine_rms_norm_impl<false>(
      residual, expert_out, topk_weights, shared_out, norm_weight, norm_out, nullptr, nullptr, T, eps);
}

extern "C" __global__ void __launch_bounds__(320, 4) moe_combine_rms_norm_bf16_fp8(
    bf16* __restrict__ residual,
    const bf16* __restrict__ expert_out,
    const float* __restrict__ topk_weights,
    const bf16* __restrict__ shared_out,
    const bf16* __restrict__ norm_weight,
    bf16* __restrict__ norm_out,
    uint8_t* __restrict__ aq_out,
    float* __restrict__ sa_out,
    int T,
    float eps) {
  moe_combine_rms_norm_impl<true>(
      residual, expert_out, topk_weights, shared_out, norm_weight, norm_out, aq_out, sa_out, T, eps);
}


