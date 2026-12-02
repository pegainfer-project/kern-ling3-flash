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
