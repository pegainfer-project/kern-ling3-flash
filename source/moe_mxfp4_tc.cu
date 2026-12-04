// SPDX-License-Identifier: Apache-2.0
// SM121 W4A16 Tensor Core Grouped MoE kernels for Ling-3.0-flash-fp4:
//   - Raw MXFP4 (E2M1 + UE8M0 block-32) weights with zero repacking
//   - Native Blackwell `cvt.rn.bf16x2.e2m1x2` + exact UE8M0 power-of-2 BF16 scaling
//   - Native `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` (FP32 accum)
//   - Exact BF16 activations (zero activation quantization error)
//   - Preserves Bailing V3 clamped SwiGLU semantics (limit = 4.0 on L35..41, 0.0 elsewhere)
//   - Coalesced 16B scale preload into SMEM + branchless full-tile MMA path
//   - L2-grouped (e, n_tile, local_m) tile ordering so sibling M-tiles share weights in L2
//   - Bank-conflict-free swizzled `cp.async.ca` SMEM staging + race-free PDL
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

using bf16 = __nv_bfloat16;

static constexpr int MOE_E = 512;
static constexpr int MOE_H = 2560;
static constexpr int MOE_I = 768;

__device__ __forceinline__ uint4 ld_w_128(const void* ptr) {
  uint4 v;
  asm volatile(
      "ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(ptr));
  return v;
}

__device__ __forceinline__ void cp_async_16_ca(void* smem_ptr, const void* gmem_ptr) {
  uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
               :: "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void transpose_4x4_u32(
    uint4 v, int t, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  const int odd = t & 1;
  const uint32_t p0 = __shfl_xor_sync(0xFFFFFFFFu, odd ? v.x : v.y, 1);
  const uint32_t p1 = __shfl_xor_sync(0xFFFFFFFFu, odd ? v.z : v.w, 1);
  const uint32_t u0 = odd ? p0 : v.x;
  const uint32_t u1 = odd ? v.y : p0;
  const uint32_t u2 = odd ? p1 : v.z;
  const uint32_t u3 = odd ? v.w : p1;
  const int hi = (t >> 1) & 1;
  const uint32_t q0 = __shfl_xor_sync(0xFFFFFFFFu, hi ? u0 : u2, 2);
  const uint32_t q1 = __shfl_xor_sync(0xFFFFFFFFu, hi ? u1 : u3, 2);
  r0 = hi ? q0 : u0;
  r1 = hi ? q1 : u1;
  r2 = hi ? u2 : q0;
  r3 = hi ? u3 : q1;
}

__device__ __forceinline__ uint32_t ue8m0_to_bf16x2(uint32_t s) {
  const uint32_t h = s << 7;
  return h | (h << 16);
}

__device__ __forceinline__ void dequant_u32_e2m1_bf16x2_scaled(
    uint32_t packed, uint32_t sc_bf16x2,
    uint32_t& o0, uint32_t& o1, uint32_t& o2, uint32_t& o3) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  asm volatile(
      "{ .reg .b8 b0, b1, b2, b3; "
      "  mov.b32 {b0, b1, b2, b3}, %4; "
      "  cvt.rn.bf16x2.e2m1x2 %0, b0; "
      "  cvt.rn.bf16x2.e2m1x2 %1, b1; "
      "  cvt.rn.bf16x2.e2m1x2 %2, b2; "
      "  cvt.rn.bf16x2.e2m1x2 %3, b3; "
      "  mul.rn.bf16x2 %0, %0, %5; "
      "  mul.rn.bf16x2 %1, %1, %5; "
      "  mul.rn.bf16x2 %2, %2, %5; "
      "  mul.rn.bf16x2 %3, %3, %5; }\n"
      : "=r"(o0), "=r"(o1), "=r"(o2), "=r"(o3)
      : "r"(packed), "r"(sc_bf16x2));
#endif
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// ============================================================================
// 1. SM121 W4A16 Tensor Core Gate+Up + Clamped SwiGLU
//    BN = 64 (8 warps = 256 threads, 4 gate + 4 up, 12 N-tiles)
// ============================================================================
template <int BM, int STAGES>
__device__ __forceinline__ void moe_tc_gate_up_swiglu_impl(
    const bf16* __restrict__ x,
    const int8_t* __restrict__ w13,
    const uint8_t* __restrict__ s13,
    const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_tok_idx,
    bf16* __restrict__ inter,
    float limit) {
  static_assert(STAGES == 2 || STAGES == 3, "STAGES must be 2 or 3");
  constexpr int THREADS = 256;
  constexpr int BN = 64;
  constexpr int kN8 = BM / 8;
  constexpr int kNTiles = MOE_I / BN;  // 12
  constexpr int kKSteps = MOE_H / 128; // 20
  constexpr int kOutU4PerRow = BN / 8; // 8
  constexpr size_t W_ROW8 = 8 * (MOE_H / 2);

  __shared__ int s_offsets[MOE_E + 1];
  __shared__ int s_ntile_prefix[MOE_E + 1];
  __shared__ int s_tok[BM];
  __shared__ alignas(16) uint32_t s_sc[2][BN][kKSteps];
  union SmemBuf {
    uint4 x[STAGES][BM][16];
    struct {
      float gate[BM][BN + 1];
      __align__(16) bf16 out[BM][BN + 8];
    } epi;
  };
  __shared__ SmemBuf smem;
  static_assert(sizeof(smem.epi) <= sizeof(smem.x), "epilogue fits inside x smem");

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int is_up = warp >> 2;
  const int w_sub = warp & 3;
  const int c0 = w_sub * 16 + g;
  const int c1 = c0 + 8;

#if (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

  for (int i = tid; i <= MOE_E; i += THREADS) {
    s_offsets[i] = expert_offsets[i];
  }
  __syncthreads();

  if (warp == 0) {
    int run = 0;
#pragma unroll
    for (int grp = 0; grp < 16; ++grp) {
      const int e = grp * 32 + lane;
      const int cnt = s_offsets[e + 1] - s_offsets[e];
      const int nt = (cnt + BM - 1) / BM;
      int scan = nt;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xFFFFFFFFu, scan, o);
        if (lane >= o) scan += y;
      }
      s_ntile_prefix[e] = run + (scan - nt);
      run += __shfl_sync(0xFFFFFFFFu, scan, 31);
    }
    if (lane == 0) s_ntile_prefix[MOE_E] = run;
  }
  __syncthreads();

  const int total_tiles = s_ntile_prefix[MOE_E] * kNTiles;

  for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
    int e, n_tile, local_m;
    {
      const int mtile_raw = tile_id / kNTiles;
      int lo = 0, hi = MOE_E;
#pragma unroll
      for (int step = 0; step < 9; ++step) {
        const int mid = (lo + hi) >> 1;
        if (s_ntile_prefix[mid] <= mtile_raw) lo = mid;
        else hi = mid;
      }
      e = lo;
      const int e_base = s_ntile_prefix[e];
      const int nt = s_ntile_prefix[e + 1] - e_base;
      const int in_e = tile_id - e_base * kNTiles;
      n_tile = in_e / nt;
      local_m = in_e - n_tile * nt;
    }

    const int start = s_offsets[e];
    const int cnt = s_offsets[e + 1] - start;
    const int row_base = start + local_m * BM;
    const int bm = min(BM, cnt - local_m * BM);
    const int num_n8 = (bm + 7) >> 3;
    const int pad_rows = num_n8 * 8;

    for (int i = tid; i < bm; i += THREADS) {
      s_tok[i] = sorted_tok_idx[row_base + i];
    }
    {
      constexpr int kScU4 = BN * 5;
      const uint4* sg_u4 = reinterpret_cast<const uint4*>(s13 + ((long long)e * (2 * MOE_I) + n_tile * BN) * 80);
      const uint4* su_u4 = reinterpret_cast<const uint4*>(s13 + ((long long)e * (2 * MOE_I) + MOE_I + n_tile * BN) * 80);
      uint4* dst_g = reinterpret_cast<uint4*>(&s_sc[0][0][0]);
      uint4* dst_u = reinterpret_cast<uint4*>(&s_sc[1][0][0]);
      for (int i = tid; i < kScU4; i += THREADS) {
        dst_g[i] = __ldg(sg_u4 + i);
        dst_u[i] = __ldg(su_u4 + i);
      }
    }
    __syncthreads();

    const int n_row0 = is_up * MOE_I + n_tile * BN + c0;
    const long long base0 = (long long)e * (2 * MOE_I) + n_row0;
    const uint8_t* w0_ptr = reinterpret_cast<const uint8_t*>(w13) + base0 * (MOE_H / 2) + t * 16;

    auto load_x_stage = [&](int stage, int ks) {
      const int total_u4 = pad_rows * 16;
      const int k_off = ks * 128;
#pragma unroll 1
      for (int idx = tid; idx < total_u4; idx += THREADS) {
        const int m = idx >> 4;
        const int col = idx & 15;
        const int swiz = col ^ ((m & 1) << 2);
        if (m < bm) {
          const uint4* src = reinterpret_cast<const uint4*>(x + (long long)s_tok[m] * MOE_H + k_off);
          cp_async_16_ca(&smem.x[stage][m][swiz], src + col);
        } else {
          smem.x[stage][m][swiz] = make_uint4(0, 0, 0, 0);
        }
      }
      cp_async_commit();
    };

    float acc[kN8][4];
#pragma unroll
    for (int nb = 0; nb < kN8; ++nb) {
      acc[nb][0] = 0.f; acc[nb][1] = 0.f; acc[nb][2] = 0.f; acc[nb][3] = 0.f;
    }

    auto compute_kstep = [&](int stage, const uint4& w0_c, const uint4& w1_c, uint32_t s0_c, uint32_t s1_c) {
      uint32_t w0_b[4], w1_b[4];
      transpose_4x4_u32(w0_c, t, w0_b[0], w0_b[1], w0_b[2], w0_b[3]);
      transpose_4x4_u32(w1_c, t, w1_b[0], w1_b[1], w1_b[2], w1_b[3]);
#pragma unroll
      for (int blk = 0; blk < 4; ++blk) {
        const uint32_t sc0 = ue8m0_to_bf16x2((s0_c >> (blk * 8)) & 0xFFu);
        const uint32_t sc1 = ue8m0_to_bf16x2((s1_c >> (blk * 8)) & 0xFFu);
        uint32_t a0_0, a2_0, a0_1, a2_1, a1_0, a3_0, a1_1, a3_1;
        dequant_u32_e2m1_bf16x2_scaled(w0_b[blk], sc0, a0_0, a2_0, a0_1, a2_1);
        dequant_u32_e2m1_bf16x2_scaled(w1_b[blk], sc1, a1_0, a3_0, a1_1, a3_1);
        const int swiz = (blk * 4 + t) ^ ((g & 1) << 2);
        if (num_n8 == kN8) {
#pragma unroll
          for (int nb = 0; nb < kN8; ++nb) {
            const uint4 xq = smem.x[stage][nb * 8 + g][swiz];
            mma_m16n8k16_bf16(acc[nb][0], acc[nb][1], acc[nb][2], acc[nb][3], a0_0, a1_0, a2_0, a3_0, xq.x, xq.y);
            mma_m16n8k16_bf16(acc[nb][0], acc[nb][1], acc[nb][2], acc[nb][3], a0_1, a1_1, a2_1, a3_1, xq.z, xq.w);
          }
        } else {
#pragma unroll
          for (int nb = 0; nb < kN8; ++nb) {
            if (nb < num_n8) {
              const uint4 xq = smem.x[stage][nb * 8 + g][swiz];
              mma_m16n8k16_bf16(acc[nb][0], acc[nb][1], acc[nb][2], acc[nb][3], a0_0, a1_0, a2_0, a3_0, xq.x, xq.y);
              mma_m16n8k16_bf16(acc[nb][0], acc[nb][1], acc[nb][2], acc[nb][3], a0_1, a1_1, a2_1, a3_1, xq.z, xq.w);
            }
          }
        }
      }
    };

    if constexpr (STAGES == 3) {
      load_x_stage(0, 0);
      load_x_stage(1, 1);
      uint4 w0_cur = ld_w_128(w0_ptr);
      uint4 w1_cur = ld_w_128(w0_ptr + W_ROW8);
      uint32_t s0_cur = s_sc[is_up][c0][0];
      uint32_t s1_cur = s_sc[is_up][c1][0];

      int cur_stage = 0;
#pragma unroll 1
      for (int ks = 0; ks < kKSteps; ++ks) {
        if (ks + 1 < kKSteps) cp_async_wait<1>();
        else cp_async_wait<0>();
        __syncthreads();

        if (ks + 2 < kKSteps) {
          const int wr_stage = (cur_stage == 0) ? 2 : (cur_stage - 1);
          load_x_stage(wr_stage, ks + 2);
        }
        uint4 w0_next, w1_next;
        uint32_t s0_next = 0, s1_next = 0;
        if (ks + 1 < kKSteps) {
          w0_next = ld_w_128(w0_ptr + (ks + 1) * 64);
          w1_next = ld_w_128(w0_ptr + W_ROW8 + (ks + 1) * 64);
          s0_next = s_sc[is_up][c0][ks + 1];
          s1_next = s_sc[is_up][c1][ks + 1];
        }

        compute_kstep(cur_stage, w0_cur, w1_cur, s0_cur, s1_cur);

        if (ks + 1 < kKSteps) {
          w0_cur = w0_next; w1_cur = w1_next;
          s0_cur = s0_next; s1_cur = s1_next;
          cur_stage = (cur_stage == 2) ? 0 : (cur_stage + 1);
        }
      }
      __syncthreads();
    } else {
      load_x_stage(0, 0);
      uint4 w0_cur = ld_w_128(w0_ptr);
      uint4 w1_cur = ld_w_128(w0_ptr + W_ROW8);
      uint32_t s0_cur = s_sc[is_up][c0][0];
      uint32_t s1_cur = s_sc[is_up][c1][0];

      int cur_stage = 0;
#pragma unroll 1
      for (int ks = 0; ks < kKSteps; ++ks) {
        uint4 w0_next, w1_next;
        uint32_t s0_next = 0, s1_next = 0;
        if (ks + 1 < kKSteps) {
          load_x_stage(cur_stage ^ 1, ks + 1);
          w0_next = ld_w_128(w0_ptr + (ks + 1) * 64);
          w1_next = ld_w_128(w0_ptr + W_ROW8 + (ks + 1) * 64);
          s0_next = s_sc[is_up][c0][ks + 1];
          s1_next = s_sc[is_up][c1][ks + 1];
          cp_async_wait<1>();
        } else {
          cp_async_wait<0>();
        }
        __syncthreads();

        compute_kstep(cur_stage, w0_cur, w1_cur, s0_cur, s1_cur);

        if (ks + 1 < kKSteps) {
          w0_cur = w0_next; w1_cur = w1_next;
          s0_cur = s0_next; s1_cur = s1_next;
          cur_stage ^= 1;
        }
        __syncthreads();
      }
    }

    if (is_up == 0) {
#pragma unroll
      for (int nb = 0; nb < kN8; ++nb) {
        if (nb < num_n8) {
          const int m0 = nb * 8 + t * 2;
          const int m1 = m0 + 1;
          if (m0 < bm) { smem.epi.gate[m0][c0] = acc[nb][0]; smem.epi.gate[m0][c1] = acc[nb][2]; }
          if (m1 < bm) { smem.epi.gate[m1][c0] = acc[nb][1]; smem.epi.gate[m1][c1] = acc[nb][3]; }
        }
      }
    }
    __syncthreads();

    if (is_up == 1) {
      auto swiglu = [&](float gv, float uv) -> bf16 {
        float g_act = gv / (1.0f + __expf(-gv));
        float u_act = uv;
        if (limit > 0.0f) {
          g_act = fminf(g_act, limit);
          u_act = fmaxf(-limit, fminf(u_act, limit));
        }
        return __float2bfloat16_rn(g_act * u_act);
      };
#pragma unroll
      for (int nb = 0; nb < kN8; ++nb) {
        if (nb < num_n8) {
          const int m0 = nb * 8 + t * 2;
          const int m1 = m0 + 1;
          if (m0 < bm) {
            smem.epi.out[m0][c0] = swiglu(smem.epi.gate[m0][c0], acc[nb][0]);
            smem.epi.out[m0][c1] = swiglu(smem.epi.gate[m0][c1], acc[nb][2]);
          }
          if (m1 < bm) {
            smem.epi.out[m1][c0] = swiglu(smem.epi.gate[m1][c0], acc[nb][1]);
            smem.epi.out[m1][c1] = swiglu(smem.epi.gate[m1][c1], acc[nb][3]);
          }
        }
      }
    }
    __syncthreads();

    const int out_u4 = bm * kOutU4PerRow;
    for (int idx = tid; idx < out_u4; idx += THREADS) {
      const int m = idx >> 3;
      const int col8 = (idx & 7) * 8;
      const int slot = row_base + m;
      *reinterpret_cast<uint4*>(inter + (long long)slot * MOE_I + n_tile * BN + col8) =
          *reinterpret_cast<const uint4*>(&smem.epi.out[m][col8]);
    }
    __syncthreads();
  }

#if (__CUDA_ARCH__ >= 900)
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// ============================================================================
// 2. SM121 W4A16 Tensor Core Down Projection
//    BN = 128 (8 warps = 256 threads, 20 N-tiles)
// ============================================================================
template <int BM, int STAGES>
__device__ __forceinline__ void moe_tc_down_impl(
    const bf16* __restrict__ inter,
    const int8_t* __restrict__ w2,
    const uint8_t* __restrict__ s2,
    const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_orig_slot,
    bf16* __restrict__ expert_out) {
  static_assert(STAGES == 2 || STAGES == 3, "STAGES must be 2 or 3");
  constexpr int THREADS = 256;
  constexpr int BN = 128;
  constexpr int kN8 = BM / 8;
  constexpr int kNTiles = MOE_H / BN;  // 20
  constexpr int kKSteps = MOE_I / 128; // 6
  constexpr int kOutU4PerRow = BN / 8; // 16
  constexpr size_t W_ROW8 = 8 * (MOE_I / 2);

  __shared__ int s_offsets[MOE_E + 1];
  __shared__ int s_ntile_prefix[MOE_E + 1];
  __shared__ int s_orig[BM];
  __shared__ alignas(16) uint32_t s_sc[BN][kKSteps];
  union SmemBuf {
    uint4 x[STAGES][BM][16];
    __align__(16) bf16 out[BM][BN + 8];
  };
  __shared__ SmemBuf smem;
  static_assert(sizeof(smem.out) <= sizeof(smem.x), "out fits inside x smem");

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int c0 = warp * 16 + g;
  const int c1 = c0 + 8;

  for (int i = tid; i <= MOE_E; i += THREADS) {
    s_offsets[i] = expert_offsets[i];
  }
  __syncthreads();

  if (warp == 0) {
    int run = 0;
#pragma unroll
    for (int grp = 0; grp < 16; ++grp) {
      const int e = grp * 32 + lane;
      const int cnt = s_offsets[e + 1] - s_offsets[e];
      const int nt = (cnt + BM - 1) / BM;
      int scan = nt;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xFFFFFFFFu, scan, o);
        if (lane >= o) scan += y;
      }
      s_ntile_prefix[e] = run + (scan - nt);
      run += __shfl_sync(0xFFFFFFFFu, scan, 31);
    }
    if (lane == 0) s_ntile_prefix[MOE_E] = run;
  }
  __syncthreads();

  const int total_tiles = s_ntile_prefix[MOE_E] * kNTiles;

#if (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

  for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
    int e, n_tile, local_m;
    {
      const int mtile_raw = tile_id / kNTiles;
      int lo = 0, hi = MOE_E;
#pragma unroll
      for (int step = 0; step < 9; ++step) {
        const int mid = (lo + hi) >> 1;
        if (s_ntile_prefix[mid] <= mtile_raw) lo = mid;
        else hi = mid;
      }
      e = lo;
      const int e_base = s_ntile_prefix[e];
      const int nt = s_ntile_prefix[e + 1] - e_base;
      const int in_e = tile_id - e_base * kNTiles;
      n_tile = in_e / nt;
      local_m = in_e - n_tile * nt;
    }

    const int start = s_offsets[e];
    const int cnt = s_offsets[e + 1] - start;
    const int row_base = start + local_m * BM;
    const int bm = min(BM, cnt - local_m * BM);
    const int num_n8 = (bm + 7) >> 3;
    const int pad_rows = num_n8 * 8;

    for (int i = tid; i < bm; i += THREADS) {
      s_orig[i] = sorted_orig_slot[row_base + i];
    }
    {
      constexpr int kScU4 = (BN * 24) / 16; // 192
      const uint4* s2_u4 = reinterpret_cast<const uint4*>(s2 + ((long long)e * MOE_H + n_tile * BN) * 24);
      uint4* dst = reinterpret_cast<uint4*>(&s_sc[0][0]);
      if (tid < kScU4) {
        dst[tid] = __ldg(s2_u4 + tid);
      }
    }
    __syncthreads();

    const long long base0 = (long long)e * MOE_H + n_tile * BN + c0;
    const uint8_t* w0_ptr = reinterpret_cast<const uint8_t*>(w2) + base0 * (MOE_I / 2) + t * 16;

    auto load_x_stage = [&](int stage, int ks) {
      const int total_u4 = pad_rows * 16;
      const int k_off = ks * 128;
#pragma unroll 1
      for (int idx = tid; idx < total_u4; idx += THREADS) {
        const int m = idx >> 4;
        const int col = idx & 15;
        const int swiz = col ^ ((m & 1) << 2);
        if (m < bm) {
          const uint4* src = reinterpret_cast<const uint4*>(inter + (long long)(row_base + m) * MOE_I + k_off);
          cp_async_16_ca(&smem.x[stage][m][swiz], src + col);
        } else {
          smem.x[stage][m][swiz] = make_uint4(0, 0, 0, 0);
        }
      }
      cp_async_commit();
    };

    float acc[kN8][4];
#pragma unroll
    for (int nb = 0; nb < kN8; ++nb) {
      acc[nb][0] = 0.f; acc[nb][1] = 0.f; acc[nb][2] = 0.f; acc[nb][3] = 0.f;
    }

    auto compute_kstep = [&](int stage, const uint4& w0_c, const uint4& w1_c, uint32_t s0_c, uint32_t s1_c) {
      uint32_t w0_b[4], w1_b[4];
      transpose_4x4_u32(w0_c, t, w0_b[0], w0_b[1], w0_b[2], w0_b[3]);
      transpose_4x4_u32(w1_c, t, w1_b[0], w1_b[1], w1_b[2], w1_b[3]);
#pragma unroll
      for (int blk = 0; blk < 4; ++blk) {
        const uint32_t sc0 = ue8m0_to_bf16x2((s0_c >> (blk * 8)) & 0xFFu);
        const uint32_t sc1 = ue8m0_to_bf16x2((s1_c >> (blk * 8)) & 0xFFu);
        uint32_t a0_0, a2_0, a0_1, a2_1, a1_0, a3_0, a1_1, a3_1;
        dequant_u32_e2m1_bf16x2_scaled(w0_b[blk], sc0, a0_0, a2_0, a0_1, a2_1);
        dequant_u32_e2m1_bf16x2_scaled(w1_b[blk], sc1, a1_0, a3_0, a1_1, a3_1);
        const int swiz = (blk * 4 + t) ^ ((g & 1) << 2);
#pragma unroll
        for (int nb = 0; nb < kN8; ++nb) {
          if (nb < num_n8) {
            const uint4 xq = smem.x[stage][nb * 8 + g][swiz];
            mma_m16n8k16_bf16(acc[nb][0], acc[nb][1], acc[nb][2], acc[nb][3], a0_0, a1_0, a2_0, a3_0, xq.x, xq.y);
            mma_m16n8k16_bf16(acc[nb][0], acc[nb][1], acc[nb][2], acc[nb][3], a0_1, a1_1, a2_1, a3_1, xq.z, xq.w);
          }
        }
      }
    };

    if constexpr (STAGES == 3) {
      load_x_stage(0, 0);
      load_x_stage(1, 1);
      uint4 w0_cur = ld_w_128(w0_ptr);
      uint4 w1_cur = ld_w_128(w0_ptr + W_ROW8);
      uint32_t s0_cur = s_sc[c0][0];
      uint32_t s1_cur = s_sc[c1][0];

      int cur_stage = 0;
#pragma unroll 1
      for (int ks = 0; ks < kKSteps; ++ks) {
        if (ks + 1 < kKSteps) cp_async_wait<1>();
        else cp_async_wait<0>();
        __syncthreads();

        if (ks + 2 < kKSteps) {
          const int wr_stage = (cur_stage == 0) ? 2 : (cur_stage - 1);
          load_x_stage(wr_stage, ks + 2);
        }
        uint4 w0_next, w1_next;
        uint32_t s0_next = 0, s1_next = 0;
        if (ks + 1 < kKSteps) {
          w0_next = ld_w_128(w0_ptr + (ks + 1) * 64);
          w1_next = ld_w_128(w0_ptr + W_ROW8 + (ks + 1) * 64);
          s0_next = s_sc[c0][ks + 1];
          s1_next = s_sc[c1][ks + 1];
        }

        compute_kstep(cur_stage, w0_cur, w1_cur, s0_cur, s1_cur);

        if (ks + 1 < kKSteps) {
          w0_cur = w0_next; w1_cur = w1_next;
          s0_cur = s0_next; s1_cur = s1_next;
          cur_stage = (cur_stage == 2) ? 0 : (cur_stage + 1);
        }
      }
      __syncthreads();
    } else {
      load_x_stage(0, 0);
      uint4 w0_cur = ld_w_128(w0_ptr);
      uint4 w1_cur = ld_w_128(w0_ptr + W_ROW8);
      uint32_t s0_cur = s_sc[c0][0];
      uint32_t s1_cur = s_sc[c1][0];

      int cur_stage = 0;
#pragma unroll 1
      for (int ks = 0; ks < kKSteps; ++ks) {
        uint4 w0_next, w1_next;
        uint32_t s0_next = 0, s1_next = 0;
        if (ks + 1 < kKSteps) {
          load_x_stage(cur_stage ^ 1, ks + 1);
          w0_next = ld_w_128(w0_ptr + (ks + 1) * 64);
          w1_next = ld_w_128(w0_ptr + W_ROW8 + (ks + 1) * 64);
          s0_next = s_sc[c0][ks + 1];
          s1_next = s_sc[c1][ks + 1];
          cp_async_wait<1>();
        } else {
          cp_async_wait<0>();
        }
        __syncthreads();

        compute_kstep(cur_stage, w0_cur, w1_cur, s0_cur, s1_cur);

        if (ks + 1 < kKSteps) {
          w0_cur = w0_next; w1_cur = w1_next;
          s0_cur = s0_next; s1_cur = s1_next;
          cur_stage ^= 1;
        }
        __syncthreads();
      }
    }

#pragma unroll
    for (int nb = 0; nb < kN8; ++nb) {
      if (nb < num_n8) {
        const int m0 = nb * 8 + t * 2;
        const int m1 = m0 + 1;
        if (m0 < bm) {
          smem.out[m0][c0] = __float2bfloat16_rn(acc[nb][0]);
          smem.out[m0][c1] = __float2bfloat16_rn(acc[nb][2]);
        }
        if (m1 < bm) {
          smem.out[m1][c0] = __float2bfloat16_rn(acc[nb][1]);
          smem.out[m1][c1] = __float2bfloat16_rn(acc[nb][3]);
        }
      }
    }
    __syncthreads();

    const int out_u4 = bm * kOutU4PerRow;
    for (int idx = tid; idx < out_u4; idx += THREADS) {
      const int m = idx >> 4;
      const int col8 = (idx & 15) * 8;
      const int orig_slot = s_orig[m];
      *reinterpret_cast<uint4*>(expert_out + (long long)orig_slot * MOE_H + n_tile * BN + col8) =
          *reinterpret_cast<const uint4*>(&smem.out[m][col8]);
    }
    __syncthreads();
  }

#if (__CUDA_ARCH__ >= 900)
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

extern "C" __global__ void __launch_bounds__(256, 2) moe_tc_gu_bn64_bm32(
    const bf16* __restrict__ x, const int8_t* __restrict__ w13, const uint8_t* __restrict__ s13,
    const int* __restrict__, const int* __restrict__ expert_offsets, const int* __restrict__ sorted_tok_idx,
    bf16* __restrict__ inter, float limit) {
  moe_tc_gate_up_swiglu_impl<32, 3>(x, w13, s13, expert_offsets, sorted_tok_idx, inter, limit);
}

extern "C" __global__ void __launch_bounds__(256, 2) moe_tc_gu_bn64_bm64(
    const bf16* __restrict__ x, const int8_t* __restrict__ w13, const uint8_t* __restrict__ s13,
    const int* __restrict__, const int* __restrict__ expert_offsets, const int* __restrict__ sorted_tok_idx,
    bf16* __restrict__ inter, float limit) {
  moe_tc_gate_up_swiglu_impl<64, 2>(x, w13, s13, expert_offsets, sorted_tok_idx, inter, limit);
}

extern "C" __global__ void __launch_bounds__(256, 2) moe_tc_dn_bn128_bm32(
    const bf16* __restrict__ inter, const int8_t* __restrict__ w2, const uint8_t* __restrict__ s2,
    const int* __restrict__, const int* __restrict__ expert_offsets, const int* __restrict__ sorted_orig_slot,
    bf16* __restrict__ expert_out) {
  moe_tc_down_impl<32, 3>(inter, w2, s2, expert_offsets, sorted_orig_slot, expert_out);
}

extern "C" __global__ void __launch_bounds__(256, 2) moe_tc_dn_bn128_bm64(
    const bf16* __restrict__ inter, const int8_t* __restrict__ w2, const uint8_t* __restrict__ s2,
    const int* __restrict__, const int* __restrict__ expert_offsets, const int* __restrict__ sorted_orig_slot,
    bf16* __restrict__ expert_out) {
  moe_tc_down_impl<64, 2>(inter, w2, s2, expert_offsets, sorted_orig_slot, expert_out);
}

// ============================================================================
// 3. Repacked SM121 W4A16 BF16 MoE Architecture
//    Unified zero-padding slab-contiguous MMA-tile layout (+0.0% steady-state VRAM):
//      w13: [E=512, N/256=6,  K/16=160, 8, 32 lanes] of uint2  (320 KB contiguous/slab; q.x=gate, q.y=up)
//      s13: [E=512, N/256=6,  K/32=80,  8, 8 (g=0..7)] of u32  (20 KB contiguous/slab)
//      w2 : [E=512, N/256=10, K/16=48,  8, 32 lanes] of uint2  (96 KB contiguous/slab; q.x=n0..15, q.y=n16..31)
//      s2 : [E=512, N/256=10, K/32=24,  8, 8 (g=0..7)] of u32  (6 KB contiguous/slab)
//    Every BK=64 BN=256 TMA load is ONE 8 KB contiguous 3D burst; small-M strides cut 6x-10x!
//    Transposed mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32:
//      A = weight [16 N-rows x 16 K], B = activation [8 M-rows x 16 K]
// ============================================================================

__device__ __forceinline__ uint64_t l2_policy_evict_first() {
  uint64_t p = 0;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
#endif
  return p;
}

__device__ __forceinline__ uint64_t l2_policy_evict_normal() {
  uint64_t p = 0;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(p));
#endif
  return p;
}

__device__ __forceinline__ uint2 ld_w_64_nc(const void* ptr) {
  uint2 v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v2.u32 {%0, %1}, [%2];\n"
               : "=r"(v.x), "=r"(v.y) : "l"(ptr));
  return v;
}

__device__ __forceinline__ uint2 ld_w_64_nc_evict(const void* ptr, uint64_t policy) {
  uint2 v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v2.u32 {%0, %1}, [%2], %3;\n"
               : "=r"(v.x), "=r"(v.y) : "l"(ptr), "l"(policy));
#else
  v = ld_w_64_nc(ptr);
#endif
  return v;
}

__device__ __forceinline__ void cp_async_16_cg_evict(void* smem_ptr, const void* gmem_ptr, uint64_t policy) {
  uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("cp.async.cg.shared.global.L2::cache_hint.L2::256B [%0], [%1], 16, %2;\n"
               :: "r"(smem_addr), "l"(gmem_ptr), "l"(policy));
#else
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
#endif
}

__device__ __forceinline__ void mbar_init(uint64_t* mbar, uint32_t count) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(addr), "r"(count));
}

__device__ __forceinline__ void mbar_expect_tx(uint64_t* mbar, uint32_t tx_bytes) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
  asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;\n"
               :: "r"(addr), "r"(tx_bytes) : "memory");
}

__device__ __forceinline__ void mbar_wait(uint64_t* mbar, uint32_t phase) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
  asm volatile(
      "{\n"
      ".reg .pred P1;\n"
      "LAB_WAIT_%=:\n"
      "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P1, [%0], %1, 0x989680;\n"
      "@!P1 bra LAB_WAIT_%=;\n"
      "}\n"
      :: "r"(addr), "r"(phase) : "memory");
}

__device__ __forceinline__ void tma_load_2d(
    void* smem_ptr, const CUtensorMap* desc, uint64_t* mbar, int32_t c0, int32_t c1) {
  uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  uint32_t mbar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%3, %4}], [%2];\n"
      :: "r"(smem_addr), "l"(desc), "r"(mbar_addr), "r"(c0), "r"(c1)
      : "memory");
}

__device__ __forceinline__ void tma_load_3d_hint(
    void* smem_ptr, const CUtensorMap* desc, uint64_t* mbar,
    int32_t c0, int32_t c1, int32_t c2, uint64_t policy) {
  uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  uint32_t mbar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1, {%3, %4, %5}], [%2], %6;\n"
      :: "r"(smem_addr), "l"(desc), "r"(mbar_addr), "r"(c0), "r"(c1), "r"(c2), "l"(policy)
      : "memory");
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared::cta.b16 {%0, %1}, [%2];\n"
               : "=r"(r0), "=r"(r1) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared::cta.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ uint32_t unpack_ue8m0_byte_bf16x2(uint32_t sc_pack, uint32_t prmt_sel) {
  uint32_t out;
  asm("prmt.b32 %0, %1, 0, %2;\n"
      "shl.b32 %0, %0, 7;\n"
      : "=r"(out) : "r"(sc_pack), "r"(prmt_sel));
  return out;
}

__device__ __forceinline__ void dequant_rep_u32(
    uint32_t packed, uint32_t sc0_bf16x2, uint32_t sc1_bf16x2,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  asm volatile(
      "{ .reg .b8 b0, b1, b2, b3; "
      "  mov.b32 {b0, b1, b2, b3}, %4; "
      "  cvt.rn.bf16x2.e2m1x2 %0, b0; "
      "  cvt.rn.bf16x2.e2m1x2 %1, b1; "
      "  cvt.rn.bf16x2.e2m1x2 %2, b2; "
      "  cvt.rn.bf16x2.e2m1x2 %3, b3; "
      "  mul.rn.bf16x2 %0, %0, %5; "
      "  mul.rn.bf16x2 %1, %1, %6; "
      "  mul.rn.bf16x2 %2, %2, %5; "
      "  mul.rn.bf16x2 %3, %3, %6; }\n"
      : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
      : "r"(packed), "r"(sc0_bf16x2), "r"(sc1_bf16x2));
#endif
}

__device__ __forceinline__ bf16 swiglu_clamped_bf16(float gv, float uv, float limit) {
  float g_act = gv / (1.0f + __expf(-gv));
  float u_act = uv;
  if (limit > 0.0f) {
    g_act = fminf(g_act, limit);
    u_act = fmaxf(-limit, fminf(u_act, limit));
  }
  return __float2bfloat16_rn(g_act * u_act);
}

// ----------------------------------------------------------------------------
// 3A. Load-time `derive` repack kernels (zero-padding, coalesced writes)
// ----------------------------------------------------------------------------
// Grid: [48, 512, 1], Block: [256, 1, 1]
extern "C" __global__ void __launch_bounds__(256, 4) moe_repack_w13_mxfp4(
    const uint8_t* __restrict__ src,
    uint32_t* __restrict__ dst) {
  constexpr int kSlabs = (2 * MOE_I) / 256; // 6
  constexpr int kK16 = MOE_H / 16;          // 160
  constexpr int kRowBytes = MOE_H / 2;      // 1280
  const int b32 = blockIdx.x;
  const int slab = b32 >> 3;
  const int sub = b32 & 7;
  const int e = blockIdx.y;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  const uint8_t* e_src = src + (size_t)e * (2 * MOE_I) * kRowBytes;
  const uint8_t* g0_row = e_src + (size_t)(b32 * 16 + g) * kRowBytes;
  const uint8_t* g1_row = e_src + (size_t)(b32 * 16 + g + 8) * kRowBytes;
  const uint8_t* u0_row = e_src + (size_t)(MOE_I + b32 * 16 + g) * kRowBytes;
  const uint8_t* u1_row = e_src + (size_t)(MOE_I + b32 * 16 + g + 8) * kRowBytes;

  uint2* dst2 = reinterpret_cast<uint2*>(dst) + ((((size_t)e * kSlabs + slab) * kK16 * 8) + sub) * 32 + lane;
  for (int k16 = warp; k16 < kK16; k16 += 8) {
    const int off = k16 * 8 + t;
    const uint32_t gx = (uint32_t)g0_row[off] | ((uint32_t)g1_row[off] << 8) |
                        ((uint32_t)g0_row[off + 4] << 16) | ((uint32_t)g1_row[off + 4] << 24);
    const uint32_t uy = (uint32_t)u0_row[off] | ((uint32_t)u1_row[off] << 8) |
                        ((uint32_t)u0_row[off + 4] << 16) | ((uint32_t)u1_row[off + 4] << 24);
    dst2[(size_t)k16 * 8 * 32] = make_uint2(gx, uy);
  }
}

// Grid: [48, 512, 1], Block: [256, 1, 1]
extern "C" __global__ void __launch_bounds__(256, 4) moe_repack_s13_mxfp4(
    const uint8_t* __restrict__ src,
    uint32_t* __restrict__ dst) {
  constexpr int kSlabs = (2 * MOE_I) / 256; // 6
  constexpr int kK32 = MOE_H / 32;          // 80
  const int b32 = blockIdx.x;
  const int slab = b32 >> 3;
  const int sub = b32 & 7;
  const int e = blockIdx.y;
  const uint8_t* e_src = src + (size_t)e * (2 * MOE_I) * kK32;
  uint32_t* s_dst = dst + ((size_t)e * kSlabs + slab) * kK32 * 8 * 8;
  for (int idx = threadIdx.x; idx < kK32 * 8; idx += blockDim.x) {
    const int k32 = idx >> 3;
    const int g = idx & 7;
    const uint32_t b0 = e_src[(b32 * 16 + g) * kK32 + k32];
    const uint32_t b1 = e_src[(b32 * 16 + g + 8) * kK32 + k32];
    const uint32_t b2 = e_src[(MOE_I + b32 * 16 + g) * kK32 + k32];
    const uint32_t b3 = e_src[(MOE_I + b32 * 16 + g + 8) * kK32 + k32];
    s_dst[(k32 * 8 + sub) * 8 + g] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
  }
}

// Grid: [80, 512, 1], Block: [256, 1, 1]
extern "C" __global__ void __launch_bounds__(256, 4) moe_repack_w2_mxfp4(
    const uint8_t* __restrict__ src,
    uint32_t* __restrict__ dst) {
  constexpr int kSlabs = MOE_H / 256;       // 10
  constexpr int kK16 = MOE_I / 16;          // 48
  constexpr int kRowBytes = MOE_I / 2;      // 384
  const int b32 = blockIdx.x;
  const int slab = b32 >> 3;
  const int sub = b32 & 7;
  const int e = blockIdx.y;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  const uint8_t* e_src = src + (size_t)e * MOE_H * kRowBytes;
  const uint8_t* r0_row = e_src + (size_t)(b32 * 32 + g) * kRowBytes;
  const uint8_t* r1_row = e_src + (size_t)(b32 * 32 + g + 8) * kRowBytes;
  const uint8_t* r2_row = e_src + (size_t)(b32 * 32 + 16 + g) * kRowBytes;
  const uint8_t* r3_row = e_src + (size_t)(b32 * 32 + 16 + g + 8) * kRowBytes;

  uint2* dst2 = reinterpret_cast<uint2*>(dst) + ((((size_t)e * kSlabs + slab) * kK16 * 8) + sub) * 32 + lane;
  for (int k16 = warp; k16 < kK16; k16 += 8) {
    const int off = k16 * 8 + t;
    const uint32_t qx = (uint32_t)r0_row[off] | ((uint32_t)r1_row[off] << 8) |
                        ((uint32_t)r0_row[off + 4] << 16) | ((uint32_t)r1_row[off + 4] << 24);
    const uint32_t qy = (uint32_t)r2_row[off] | ((uint32_t)r3_row[off] << 8) |
                        ((uint32_t)r2_row[off + 4] << 16) | ((uint32_t)r3_row[off + 4] << 24);
    dst2[(size_t)k16 * 8 * 32] = make_uint2(qx, qy);
  }
}

// Grid: [80, 512, 1], Block: [256, 1, 1]
extern "C" __global__ void __launch_bounds__(256, 4) moe_repack_s2_mxfp4(
    const uint8_t* __restrict__ src,
    uint32_t* __restrict__ dst) {
  constexpr int kSlabs = MOE_H / 256;       // 10
  constexpr int kK32 = MOE_I / 32;          // 24
  const int b32 = blockIdx.x;
  const int slab = b32 >> 3;
  const int sub = b32 & 7;
  const int e = blockIdx.y;
  const uint8_t* e_src = src + (size_t)e * MOE_H * kK32;
  uint32_t* s_dst = dst + ((size_t)e * kSlabs + slab) * kK32 * 8 * 8;
  for (int idx = threadIdx.x; idx < kK32 * 8; idx += blockDim.x) {
    const int k32 = idx >> 3;
    const int g = idx & 7;
    const uint32_t b0 = e_src[(b32 * 32 + g) * kK32 + k32];
    const uint32_t b1 = e_src[(b32 * 32 + g + 8) * kK32 + k32];
    const uint32_t b2 = e_src[(b32 * 32 + 16 + g) * kK32 + k32];
    const uint32_t b3 = e_src[(b32 * 32 + 16 + g + 8) * kK32 + k32];
    s_dst[(k32 * 8 + sub) * 8 + g] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
  }
}

// ----------------------------------------------------------------------------
// 3B0. Ultra-Fast M=1 / M=2 Specialized Kernels (1.000 wave GU, 2.5KB SMEM allreg DN)
// ----------------------------------------------------------------------------
// Grid: [48, 16, 1], Block: [128, 1, 1] -> 8 CTAs/SM (384 CTAs/wave = 2.000 waves), 0 L1TEX x stalls
extern "C" __global__ void __launch_bounds__(128, 8) moe_rep_gu_k4_m2(
    const bf16* __restrict__ x,
    const uint32_t* __restrict__ w13,
    const uint32_t* __restrict__ s13,
    const int* __restrict__ active_experts,
    const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_tok_idx,
    bf16* __restrict__ inter,
    float limit,
    int* __restrict__ moe_meta) {
  constexpr int MAX_R = 2;
  constexpr int kSlabs = 6;
  constexpr int kK16 = MOE_H / 16;   // 160
  constexpr int kK32 = MOE_H / 32;   // 80
  constexpr int kSteps = kK32 / 4;   // 20 per K-warp
  constexpr int kXStrideU4 = 321;    // +1 uint4 pad -> 0 bank conflicts for g=0,1

  const int tid = threadIdx.x;
  const int wk = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int b32 = blockIdx.x;
  const int act_idx = blockIdx.y;

  __shared__ alignas(16) uint4 s_x[MAX_R][kXStrideU4];
  __shared__ float s_red[3][MAX_R * 32];
  __shared__ alignas(16) bf16 s_out[MAX_R][16];

#if (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

  const int e = active_experts[act_idx];
  if (e < 0) return;
  const int start = expert_offsets[e];
  const int cnt = expert_offsets[e + 1] - start;
  const int slab = b32 >> 3;
  const int sub = b32 & 7;
  const uint2* w_base = reinterpret_cast<const uint2*>(w13) + ((((size_t)e * kSlabs + slab) * kK16 * 8) + sub) * 32 + lane;
  const uint32_t* s_base = s13 + ((((size_t)e * kSlabs + slab) * kK32 * 8) + sub) * 8 + g;
  const uint64_t policy_ev = l2_policy_evict_first();

  for (int m0 = 0; m0 < cnt; m0 += MAX_R) {
    const int bm = min(MAX_R, cnt - m0);
    const uint4* x_u4_0 = reinterpret_cast<const uint4*>(x + (size_t)sorted_tok_idx[start + m0] * MOE_H);
    s_x[0][tid] = __ldg(x_u4_0 + tid);
    s_x[0][tid + 128] = __ldg(x_u4_0 + tid + 128);
    if (tid < 64) s_x[0][tid + 256] = __ldg(x_u4_0 + tid + 256);
    if (bm > 1) {
      const uint4* x_u4_1 = reinterpret_cast<const uint4*>(x + (size_t)sorted_tok_idx[start + m0 + 1] * MOE_H);
      s_x[1][tid] = __ldg(x_u4_1 + tid);
      s_x[1][tid + 128] = __ldg(x_u4_1 + tid + 128);
      if (tid < 64) s_x[1][tid + 256] = __ldg(x_u4_1 + tid + 256);
    }

    uint2 q0_cur = ld_w_64_nc_evict(w_base + (size_t)(wk * 2) * 8 * 32, policy_ev);
    uint2 q1_cur = ld_w_64_nc_evict(w_base + (size_t)(wk * 2 + 1) * 8 * 32, policy_ev);
    uint32_t sc_cur = __ldg(s_base + (size_t)wk * 8 * 8);
    uint2 q0_p1 = ld_w_64_nc_evict(w_base + (size_t)((wk + 4) * 2) * 8 * 32, policy_ev);
    uint2 q1_p1 = ld_w_64_nc_evict(w_base + (size_t)((wk + 4) * 2 + 1) * 8 * 32, policy_ev);
    uint32_t sc_p1 = __ldg(s_base + (size_t)(wk + 4) * 8 * 8);

    __syncthreads();

    const uint32_t* sx_u32 = (g < bm) ? reinterpret_cast<const uint32_t*>(&s_x[g][0]) : nullptr;
    float acc_g[4] = {0.f, 0.f, 0.f, 0.f};
    float acc_u[4] = {0.f, 0.f, 0.f, 0.f};

#pragma unroll 1
    for (int step = 0; step < kSteps; ++step) {
      const int k32 = wk + step * 4;
      uint2 q0_next, q1_next;
      uint32_t sc_next = 0;
      if (step + 2 < kSteps) {
        const int nk32 = k32 + 8;
        q0_next = ld_w_64_nc_evict(w_base + (size_t)(nk32 * 2) * 8 * 32, policy_ev);
        q1_next = ld_w_64_nc_evict(w_base + (size_t)(nk32 * 2 + 1) * 8 * 32, policy_ev);
        sc_next = __ldg(s_base + (size_t)nk32 * 8 * 8);
      }

      const int kp = k32 * 16 + t;
      const uint32_t x0_0 = (sx_u32 != nullptr) ? sx_u32[kp] : 0u;
      const uint32_t x1_0 = (sx_u32 != nullptr) ? sx_u32[kp + 4] : 0u;
      const uint32_t x0_1 = (sx_u32 != nullptr) ? sx_u32[kp + 8] : 0u;
      const uint32_t x1_1 = (sx_u32 != nullptr) ? sx_u32[kp + 12] : 0u;

      const uint32_t sg0 = unpack_ue8m0_byte_bf16x2(sc_cur, 0x4040u);
      const uint32_t sg1 = unpack_ue8m0_byte_bf16x2(sc_cur, 0x4141u);
      const uint32_t su0 = unpack_ue8m0_byte_bf16x2(sc_cur, 0x4242u);
      const uint32_t su1 = unpack_ue8m0_byte_bf16x2(sc_cur, 0x4343u);

      uint32_t a0, a1, a2, a3;
      dequant_rep_u32(q0_cur.x, sg0, sg1, a0, a1, a2, a3);
      mma_m16n8k16_bf16(acc_g[0], acc_g[1], acc_g[2], acc_g[3], a0, a1, a2, a3, x0_0, x1_0);
      dequant_rep_u32(q0_cur.y, su0, su1, a0, a1, a2, a3);
      mma_m16n8k16_bf16(acc_u[0], acc_u[1], acc_u[2], acc_u[3], a0, a1, a2, a3, x0_0, x1_0);
      dequant_rep_u32(q1_cur.x, sg0, sg1, a0, a1, a2, a3);
      mma_m16n8k16_bf16(acc_g[0], acc_g[1], acc_g[2], acc_g[3], a0, a1, a2, a3, x0_1, x1_1);
      dequant_rep_u32(q1_cur.y, su0, su1, a0, a1, a2, a3);
      mma_m16n8k16_bf16(acc_u[0], acc_u[1], acc_u[2], acc_u[3], a0, a1, a2, a3, x0_1, x1_1);

      q0_cur = q0_p1; q1_cur = q1_p1; sc_cur = sc_p1;
      q0_p1 = q0_next; q1_p1 = q1_next; sc_p1 = sc_next;
    }

    if (wk > 0 && t == 0) {
      s_red[wk - 1][g]      = acc_g[0];
      s_red[wk - 1][g + 8]  = acc_g[2];
      s_red[wk - 1][g + 16] = acc_u[0];
      s_red[wk - 1][g + 24] = acc_u[2];
      if (bm > 1) {
        s_red[wk - 1][32 + g]      = acc_g[1];
        s_red[wk - 1][32 + g + 8]  = acc_g[3];
        s_red[wk - 1][32 + g + 16] = acc_u[1];
        s_red[wk - 1][32 + g + 24] = acc_u[3];
      }
    }
    __syncthreads();
    if (wk == 0) {
      if (t == 0) {
        const float g0 = acc_g[0] + s_red[0][g]      + s_red[1][g]      + s_red[2][g];
        const float u0 = acc_u[0] + s_red[0][g + 16] + s_red[1][g + 16] + s_red[2][g + 16];
        const float g1 = acc_g[2] + s_red[0][g + 8]  + s_red[1][g + 8]  + s_red[2][g + 8];
        const float u1 = acc_u[2] + s_red[0][g + 24] + s_red[1][g + 24] + s_red[2][g + 24];
        s_out[0][g]     = swiglu_clamped_bf16(g0, u0, limit);
        s_out[0][g + 8] = swiglu_clamped_bf16(g1, u1, limit);
        if (bm > 1) {
          const float g0b = acc_g[1] + s_red[0][32 + g]      + s_red[1][32 + g]      + s_red[2][32 + g];
          const float u0b = acc_u[1] + s_red[0][32 + g + 16] + s_red[1][32 + g + 16] + s_red[2][32 + g + 16];
          const float g1b = acc_g[3] + s_red[0][32 + g + 8]  + s_red[1][32 + g + 8]  + s_red[2][32 + g + 8];
          const float u1b = acc_u[3] + s_red[0][32 + g + 24] + s_red[1][32 + g + 24] + s_red[2][32 + g + 24];
          s_out[1][g]     = swiglu_clamped_bf16(g0b, u0b, limit);
          s_out[1][g + 8] = swiglu_clamped_bf16(g1b, u1b, limit);
        }
      }
      __syncwarp();
      if (lane < 2) {
        *reinterpret_cast<uint4*>(inter + (size_t)(start + m0) * MOE_I + b32 * 16 + lane * 8) =
            *reinterpret_cast<const uint4*>(&s_out[0][lane * 8]);
      } else if (bm > 1 && lane < 4) {
        *reinterpret_cast<uint4*>(inter + (size_t)(start + m0 + 1) * MOE_I + b32 * 16 + (lane - 2) * 8) =
            *reinterpret_cast<const uint4*>(&s_out[1][(lane - 2) * 8]);
      }
    }
    if (m0 + MAX_R < cnt) __syncthreads();
  }
}

// Grid: [80, 8, 1], Block: [256, 1, 1] -> 2.5 KB SMEM, 5 CTAs/SM, 100% w2 preloaded before PDL wait
extern "C" __global__ void __launch_bounds__(256, 5) moe_rep_dn_k8_m1(
    const bf16* __restrict__ inter,
    const uint32_t* __restrict__ w2,
    const uint32_t* __restrict__ s2,
    const int* __restrict__ active_experts,
    const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_orig_slot,
    bf16* __restrict__ expert_out,
    int* __restrict__ moe_meta) {
  constexpr int kSlabs = 10;
  constexpr int kK16 = MOE_I / 16;   // 48
  constexpr int kK32 = MOE_I / 32;   // 24

  const int tid = threadIdx.x;
  const int wk = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int b32 = blockIdx.x;
  const int act_idx = blockIdx.y;

  __shared__ alignas(16) uint4 s_inter[96]; // 1,536 B
  __shared__ float s_red[7][32];            // 896 B (all 32 out channels)
  __shared__ alignas(16) bf16 s_out[32];    // 64 B

  const int e = active_experts[act_idx];
  if (e < 0) {
#if (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;" ::: "memory");
    __syncthreads();
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
    return;
  }
  const int start = expert_offsets[e];
  const int orig = sorted_orig_slot[start];

  const int slab = b32 >> 3;
  const int sub = b32 & 7;
  const uint2* w_base = reinterpret_cast<const uint2*>(w2) + ((((size_t)e * kSlabs + slab) * kK16 * 8) + sub) * 32 + lane;
  const uint32_t* s_base = s2 + ((((size_t)e * kSlabs + slab) * kK32 * 8) + sub) * 8 + g;

  // Issue 100% of w2 + s2 with L2::evict_first BEFORE PDL wait!
  const uint64_t policy_ev = l2_policy_evict_first();
  const uint2 q0_0 = ld_w_64_nc_evict(w_base + (size_t)((wk + 0) * 2) * 8 * 32, policy_ev);
  const uint2 q1_0 = ld_w_64_nc_evict(w_base + (size_t)((wk + 0) * 2 + 1) * 8 * 32, policy_ev);
  const uint2 q0_1 = ld_w_64_nc_evict(w_base + (size_t)((wk + 8) * 2) * 8 * 32, policy_ev);
  const uint2 q1_1 = ld_w_64_nc_evict(w_base + (size_t)((wk + 8) * 2 + 1) * 8 * 32, policy_ev);
  const uint2 q0_2 = ld_w_64_nc_evict(w_base + (size_t)((wk + 16) * 2) * 8 * 32, policy_ev);
  const uint2 q1_2 = ld_w_64_nc_evict(w_base + (size_t)((wk + 16) * 2 + 1) * 8 * 32, policy_ev);
  const uint32_t sc_0 = __ldg(s_base + (size_t)(wk + 0) * 8 * 8);
  const uint32_t sc_1 = __ldg(s_base + (size_t)(wk + 8) * 8 * 8);
  const uint32_t sc_2 = __ldg(s_base + (size_t)(wk + 16) * 8 * 8);

#if (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

  if (tid < 96) {
    s_inter[tid] = reinterpret_cast<const uint4*>(inter + (size_t)start * MOE_I)[tid];
  }
  __syncthreads();

  const uint32_t* x_row = reinterpret_cast<const uint32_t*>(s_inter);
  float acc0[4] = {0.f, 0.f, 0.f, 0.f};
  float acc1[4] = {0.f, 0.f, 0.f, 0.f};

  auto run_k32 = [&](uint2 q0, uint2 q1, uint32_t sc, int k32) {
    const int kp = k32 * 16 + t;
    const uint32_t x0_0 = (g == 0) ? x_row[kp] : 0u;
    const uint32_t x1_0 = (g == 0) ? x_row[kp + 4] : 0u;
    const uint32_t x0_1 = (g == 0) ? x_row[kp + 8] : 0u;
    const uint32_t x1_1 = (g == 0) ? x_row[kp + 12] : 0u;
    const uint32_t s0_0 = unpack_ue8m0_byte_bf16x2(sc, 0x4040u);
    const uint32_t s0_1 = unpack_ue8m0_byte_bf16x2(sc, 0x4141u);
    const uint32_t s1_0 = unpack_ue8m0_byte_bf16x2(sc, 0x4242u);
    const uint32_t s1_1 = unpack_ue8m0_byte_bf16x2(sc, 0x4343u);
    uint32_t a0, a1, a2, a3;
    dequant_rep_u32(q0.x, s0_0, s0_1, a0, a1, a2, a3);
    mma_m16n8k16_bf16(acc0[0], acc0[1], acc0[2], acc0[3], a0, a1, a2, a3, x0_0, x1_0);
    dequant_rep_u32(q0.y, s1_0, s1_1, a0, a1, a2, a3);
    mma_m16n8k16_bf16(acc1[0], acc1[1], acc1[2], acc1[3], a0, a1, a2, a3, x0_0, x1_0);
    dequant_rep_u32(q1.x, s0_0, s0_1, a0, a1, a2, a3);
    mma_m16n8k16_bf16(acc0[0], acc0[1], acc0[2], acc0[3], a0, a1, a2, a3, x0_1, x1_1);
    dequant_rep_u32(q1.y, s1_0, s1_1, a0, a1, a2, a3);
    mma_m16n8k16_bf16(acc1[0], acc1[1], acc1[2], acc1[3], a0, a1, a2, a3, x0_1, x1_1);
  };

  run_k32(q0_0, q1_0, sc_0, wk + 0);
  run_k32(q0_1, q1_1, sc_1, wk + 8);
  run_k32(q0_2, q1_2, sc_2, wk + 16);

  if (wk > 0 && t == 0) {
    s_red[wk - 1][g]      = acc0[0];
    s_red[wk - 1][g + 8]  = acc0[2];
    s_red[wk - 1][g + 16] = acc1[0];
    s_red[wk - 1][g + 24] = acc1[2];
  }
  __syncthreads();
  if (wk == 0) {
    const int src_lane = (lane & 7) * 4;
    const int grp = lane >> 3;
    const float v0 = __shfl_sync(0xFFFFFFFFu, acc0[0], src_lane);
    const float v1 = __shfl_sync(0xFFFFFFFFu, acc0[2], src_lane);
    const float v2 = __shfl_sync(0xFFFFFFFFu, acc1[0], src_lane);
    const float v3 = __shfl_sync(0xFFFFFFFFu, acc1[2], src_lane);
    float v = (grp == 0) ? v0 : (grp == 1) ? v1 : (grp == 2) ? v2 : v3;
    v += s_red[0][lane] + s_red[1][lane] + s_red[2][lane] +
         s_red[3][lane] + s_red[4][lane] + s_red[5][lane] + s_red[6][lane];
    s_out[lane] = __float2bfloat16_rn(v);
    __syncwarp();
    if (lane < 4) {
      *reinterpret_cast<uint4*>(expert_out + (size_t)orig * MOE_H + b32 * 32 + lane * 8) =
          *reinterpret_cast<const uint4*>(&s_out[lane * 8]);
    }
  }

#if (__CUDA_ARCH__ >= 900)
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// Grid: [48, 8, 1] (= 384 CTAs = 8 CTAs/SM = 1.000 EXACT wave @ 40 warps/SM!), Block: [160, 1, 1]
extern "C" __global__ void __launch_bounds__(160, 8) moe_rep_gu_k5_m1(
    const bf16* __restrict__ x,
    const uint32_t* __restrict__ w13,
    const uint32_t* __restrict__ s13,
    const int* __restrict__ active_experts,
    const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_tok_idx,
    bf16* __restrict__ inter,
    float limit,
    int* __restrict__ moe_meta) {
  constexpr int kSlabs = 6;
  constexpr int kK16 = MOE_H / 16;   // 160
  constexpr int kK32 = MOE_H / 32;   // 80
  constexpr int kSteps = kK32 / 5;   // 16 exact steps per K-warp

  const int tid = threadIdx.x;
  const int wk = tid >> 5;           // 0..4
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int b32 = blockIdx.x;
  const int act_idx = blockIdx.y;

  __shared__ alignas(16) uint4 s_x[320]; // 5,120 B
  __shared__ float s_red[4][32];         // 512 B
  __shared__ alignas(16) bf16 s_out[16]; // 32 B

#if (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

  const int e = active_experts[act_idx];
  if (e < 0) {
#if (__CUDA_ARCH__ >= 900)
    __syncthreads();
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
    return;
  }
  const int start = expert_offsets[e];
  const uint4* x_u4 = reinterpret_cast<const uint4*>(x + (size_t)sorted_tok_idx[start] * MOE_H);
  // 160 threads x 2 loads = 320 uint4 = exact 5 KB with ZERO branch divergence!
  s_x[tid] = __ldg(x_u4 + tid);
  s_x[tid + 160] = __ldg(x_u4 + tid + 160);

  const int slab = b32 >> 3;
  const int sub = b32 & 7;
  const uint2* w_base = reinterpret_cast<const uint2*>(w13) + ((((size_t)e * kSlabs + slab) * kK16 * 8) + sub) * 32 + lane;
  const uint32_t* s_base = s13 + ((((size_t)e * kSlabs + slab) * kK32 * 8) + sub) * 8 + g;
  const uint64_t policy_ev = l2_policy_evict_first();

  uint2 q0_cur = ld_w_64_nc_evict(w_base + (size_t)(wk * 2) * 8 * 32, policy_ev);
  uint2 q1_cur = ld_w_64_nc_evict(w_base + (size_t)(wk * 2 + 1) * 8 * 32, policy_ev);
  uint32_t sc_cur = __ldg(s_base + (size_t)wk * 8 * 8);
  uint2 q0_p1 = ld_w_64_nc_evict(w_base + (size_t)((wk + 5) * 2) * 8 * 32, policy_ev);
  uint2 q1_p1 = ld_w_64_nc_evict(w_base + (size_t)((wk + 5) * 2 + 1) * 8 * 32, policy_ev);
  uint32_t sc_p1 = __ldg(s_base + (size_t)(wk + 5) * 8 * 8);

  __syncthreads();

  const uint32_t* sx_u32 = reinterpret_cast<const uint32_t*>(s_x);
  float acc_g[4] = {0.f, 0.f, 0.f, 0.f};
  float acc_u[4] = {0.f, 0.f, 0.f, 0.f};

#pragma unroll 1
  for (int step = 0; step < kSteps; ++step) {
    const int k32 = wk + step * 5;
    uint2 q0_next, q1_next;
    uint32_t sc_next = 0;
    if (step + 2 < kSteps) {
      const int nk32 = k32 + 10;
      q0_next = ld_w_64_nc_evict(w_base + (size_t)(nk32 * 2) * 8 * 32, policy_ev);
      q1_next = ld_w_64_nc_evict(w_base + (size_t)(nk32 * 2 + 1) * 8 * 32, policy_ev);
      sc_next = __ldg(s_base + (size_t)nk32 * 8 * 8);
    }

    const int kp = k32 * 16 + t;
    const uint32_t x0_0 = (g == 0) ? sx_u32[kp] : 0u;
    const uint32_t x1_0 = (g == 0) ? sx_u32[kp + 4] : 0u;
    const uint32_t x0_1 = (g == 0) ? sx_u32[kp + 8] : 0u;
    const uint32_t x1_1 = (g == 0) ? sx_u32[kp + 12] : 0u;

    const uint32_t sg0 = unpack_ue8m0_byte_bf16x2(sc_cur, 0x4040u);
    const uint32_t sg1 = unpack_ue8m0_byte_bf16x2(sc_cur, 0x4141u);
    const uint32_t su0 = unpack_ue8m0_byte_bf16x2(sc_cur, 0x4242u);
    const uint32_t su1 = unpack_ue8m0_byte_bf16x2(sc_cur, 0x4343u);

    uint32_t a0, a1, a2, a3;
    dequant_rep_u32(q0_cur.x, sg0, sg1, a0, a1, a2, a3);
    mma_m16n8k16_bf16(acc_g[0], acc_g[1], acc_g[2], acc_g[3], a0, a1, a2, a3, x0_0, x1_0);
    dequant_rep_u32(q0_cur.y, su0, su1, a0, a1, a2, a3);
    mma_m16n8k16_bf16(acc_u[0], acc_u[1], acc_u[2], acc_u[3], a0, a1, a2, a3, x0_0, x1_0);
    dequant_rep_u32(q1_cur.x, sg0, sg1, a0, a1, a2, a3);
    mma_m16n8k16_bf16(acc_g[0], acc_g[1], acc_g[2], acc_g[3], a0, a1, a2, a3, x0_1, x1_1);
    dequant_rep_u32(q1_cur.y, su0, su1, a0, a1, a2, a3);
    mma_m16n8k16_bf16(acc_u[0], acc_u[1], acc_u[2], acc_u[3], a0, a1, a2, a3, x0_1, x1_1);

    q0_cur = q0_p1; q1_cur = q1_p1; sc_cur = sc_p1;
    q0_p1 = q0_next; q1_p1 = q1_next; sc_p1 = sc_next;
  }

  if (wk > 0 && t == 0) {
    s_red[wk - 1][g]      = acc_g[0];
    s_red[wk - 1][g + 8]  = acc_g[2];
    s_red[wk - 1][g + 16] = acc_u[0];
    s_red[wk - 1][g + 24] = acc_u[2];
  }
  __syncthreads();
  if (wk == 0) {
    if (t == 0) {
      const float g0 = acc_g[0] + s_red[0][g]      + s_red[1][g]      + s_red[2][g]      + s_red[3][g];
      const float u0 = acc_u[0] + s_red[0][g + 16] + s_red[1][g + 16] + s_red[2][g + 16] + s_red[3][g + 16];
      const float g1 = acc_g[2] + s_red[0][g + 8]  + s_red[1][g + 8]  + s_red[2][g + 8]  + s_red[3][g + 8];
      const float u1 = acc_u[2] + s_red[0][g + 24] + s_red[1][g + 24] + s_red[2][g + 24] + s_red[3][g + 24];
      s_out[g]     = swiglu_clamped_bf16(g0, u0, limit);
      s_out[g + 8] = swiglu_clamped_bf16(g1, u1, limit);
    }
    __syncwarp();
    if (lane < 2) {
      *reinterpret_cast<uint4*>(inter + (size_t)start * MOE_I + b32 * 16 + lane * 8) =
          *reinterpret_cast<const uint4*>(&s_out[lane * 8]);
    }
  }
#if (__CUDA_ARCH__ >= 900)
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// ----------------------------------------------------------------------------
// 3B3. All-Weights-In-Registers Down Kernel (BN=32, 8 K-warps = 256 threads)
//      100% of w2 + s2 held in 15 regs/thread across arbitrary cnt (1.0x HBM),
//      ALL 9 loads issued in parallel BEFORE griddepcontrol.wait (max PDL + MLP),
//      0-conflict bank-padded SMEM for inter & reduction, 4 CTAs/SM (32 warps/SM)
// ----------------------------------------------------------------------------
template <bool PERSIST>
__device__ __forceinline__ void moe_rep_dn_k8_allreg_impl(
    const bf16* __restrict__ inter,
    const uint32_t* __restrict__ w2,
    const uint32_t* __restrict__ s2,
    const int* __restrict__ active_experts,
    const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_orig_slot,
    bf16* __restrict__ expert_out,
    int* __restrict__ moe_meta) {
  constexpr int kB32 = 80;
  constexpr int kK16 = MOE_I / 16;   // 48
  constexpr int kK32 = MOE_I / 32;   // 24
  constexpr int kSteps = 3;          // 24 / 8 K-warps = 3 k32 blocks/warp!

  const int tid = threadIdx.x;
  const int wk = tid >> 5;           // 0..7
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  __shared__ alignas(16) uint4 s_inter[8][97]; // 97*16 = 1552B = 388 u32 (stride +4 banks -> 0 conflicts!)
  __shared__ float s_red0[7][4][32];
  __shared__ float s_red1[7][4][32];
  __shared__ alignas(16) bf16 s_out[8][32];
  __shared__ int s_orig[8];
  __shared__ int s_tile_id;

  const uint2* w_u2 = reinterpret_cast<const uint2*>(w2);
  bool pdl_waited = false;
  int total_tiles = 0;
  if constexpr (PERSIST) {
    total_tiles = moe_meta[0] * kB32;
  }

  for (int iter = 0; ; ++iter) {
    int act_idx, b32;
    if constexpr (PERSIST) {
      if (tid == 0) s_tile_id = atomicAdd(&moe_meta[2], 1);
      __syncthreads();
      const int tile_id = s_tile_id;
      if (tile_id >= total_tiles) break;
      act_idx = tile_id / kB32;
      b32 = tile_id - act_idx * kB32;
    } else {
      if (iter > 0) break;
      b32 = blockIdx.x;
      act_idx = blockIdx.y;
    }

    const int e = active_experts[act_idx];
    if (e < 0) {
      if constexpr (!PERSIST) break;
      else continue;
    }
    const int start = expert_offsets[e];
    const int cnt = expert_offsets[e + 1] - start;
    if (cnt <= 0) {
      if constexpr (!PERSIST) break;
      else continue;
    }

    const int slab = b32 >> 3;
    const int sub = b32 & 7;
    const uint2* w_base = w_u2 + ((((size_t)e * (kB32 / 8) + slab) * kK16 * 8) + sub) * 32 + lane;
    const uint32_t* s_base = s2 + ((((size_t)e * (kB32 / 8) + slab) * kK32 * 8) + sub) * 8 + g;

    // Issue 100% of w2 + s2 (ALL 3 k32 blocks = 6 uint2 + 3 u32) with L2::evict_first BEFORE PDL wait!
    const uint64_t policy_ev = l2_policy_evict_first();
    const uint2 q0_0 = ld_w_64_nc_evict(w_base + (size_t)((wk + 0) * 2) * 8 * 32, policy_ev);
    const uint2 q1_0 = ld_w_64_nc_evict(w_base + (size_t)((wk + 0) * 2 + 1) * 8 * 32, policy_ev);
    const uint2 q0_1 = ld_w_64_nc_evict(w_base + (size_t)((wk + 8) * 2) * 8 * 32, policy_ev);
    const uint2 q1_1 = ld_w_64_nc_evict(w_base + (size_t)((wk + 8) * 2 + 1) * 8 * 32, policy_ev);
    const uint2 q0_2 = ld_w_64_nc_evict(w_base + (size_t)((wk + 16) * 2) * 8 * 32, policy_ev);
    const uint2 q1_2 = ld_w_64_nc_evict(w_base + (size_t)((wk + 16) * 2 + 1) * 8 * 32, policy_ev);
    const uint32_t sc_0 = __ldg(s_base + (size_t)(wk + 0) * 8 * 8);
    const uint32_t sc_1 = __ldg(s_base + (size_t)(wk + 8) * 8 * 8);
    const uint32_t sc_2 = __ldg(s_base + (size_t)(wk + 16) * 8 * 8);

    if (!pdl_waited) {
#if (__CUDA_ARCH__ >= 900)
      asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
      pdl_waited = true;
    }

    const uint4* inter_u4 = reinterpret_cast<const uint4*>(inter);
    for (int m0 = 0; m0 < cnt; m0 += 8) {
      const int bm = min(8, cnt - m0);
      if (tid < bm) s_orig[tid] = sorted_orig_slot[start + m0 + tid];
      if (bm == 1) {
        if (tid < 96) s_inter[0][tid] = inter_u4[(size_t)(start + m0) * 96 + tid];
      } else {
        const int r_sub = (tid < 96) ? 0 : 1;
        const int c_sub = (tid < 96) ? tid : (tid - 96);
        if (tid < 192) {
          for (int r = r_sub; r < bm; r += 2) {
            s_inter[r][c_sub] = inter_u4[(size_t)(start + m0 + r) * 96 + c_sub];
          }
        }
      }
      __syncthreads();

      const uint32_t* x_row = (g < bm) ? reinterpret_cast<const uint32_t*>(&s_inter[g][0]) : nullptr;
      float acc0[4] = {0.f, 0.f, 0.f, 0.f};
      float acc1[4] = {0.f, 0.f, 0.f, 0.f};

      auto run_k32 = [&](uint2 q0, uint2 q1, uint32_t sc, int k32) {
        const int kp = k32 * 16 + t;
        const uint32_t x0_0 = (x_row != nullptr) ? x_row[kp] : 0u;
        const uint32_t x1_0 = (x_row != nullptr) ? x_row[kp + 4] : 0u;
        const uint32_t x0_1 = (x_row != nullptr) ? x_row[kp + 8] : 0u;
        const uint32_t x1_1 = (x_row != nullptr) ? x_row[kp + 12] : 0u;
        const uint32_t s0_0 = unpack_ue8m0_byte_bf16x2(sc, 0x4040u);
        const uint32_t s0_1 = unpack_ue8m0_byte_bf16x2(sc, 0x4141u);
        const uint32_t s1_0 = unpack_ue8m0_byte_bf16x2(sc, 0x4242u);
        const uint32_t s1_1 = unpack_ue8m0_byte_bf16x2(sc, 0x4343u);
        uint32_t a0, a1, a2, a3;
        dequant_rep_u32(q0.x, s0_0, s0_1, a0, a1, a2, a3);
        mma_m16n8k16_bf16(acc0[0], acc0[1], acc0[2], acc0[3], a0, a1, a2, a3, x0_0, x1_0);
        dequant_rep_u32(q0.y, s1_0, s1_1, a0, a1, a2, a3);
        mma_m16n8k16_bf16(acc1[0], acc1[1], acc1[2], acc1[3], a0, a1, a2, a3, x0_0, x1_0);
        dequant_rep_u32(q1.x, s0_0, s0_1, a0, a1, a2, a3);
        mma_m16n8k16_bf16(acc0[0], acc0[1], acc0[2], acc0[3], a0, a1, a2, a3, x0_1, x1_1);
        dequant_rep_u32(q1.y, s1_0, s1_1, a0, a1, a2, a3);
        mma_m16n8k16_bf16(acc1[0], acc1[1], acc1[2], acc1[3], a0, a1, a2, a3, x0_1, x1_1);
      };

      run_k32(q0_0, q1_0, sc_0, wk + 0);
      run_k32(q0_1, q1_1, sc_1, wk + 8);
      run_k32(q0_2, q1_2, sc_2, wk + 16);

      if (bm == 1) {
        // Fast single-token reduction: 1 barrier instead of 2, 4x less SMEM traffic!
        if (wk > 0 && t == 0) {
          s_red0[wk - 1][0][g]      = acc0[0];
          s_red0[wk - 1][0][g + 8]  = acc0[2];
          s_red0[wk - 1][0][g + 16] = acc1[0];
          s_red0[wk - 1][0][g + 24] = acc1[2];
        }
        __syncthreads();
        if (wk == 0) {
          const int src_lane = (lane & 7) * 4;
          const int grp = lane >> 3;
          const float v0 = __shfl_sync(0xFFFFFFFFu, acc0[0], src_lane);
          const float v1 = __shfl_sync(0xFFFFFFFFu, acc0[2], src_lane);
          const float v2 = __shfl_sync(0xFFFFFFFFu, acc1[0], src_lane);
          const float v3 = __shfl_sync(0xFFFFFFFFu, acc1[2], src_lane);
          float v = (grp == 0) ? v0 : (grp == 1) ? v1 : (grp == 2) ? v2 : v3;
          v += s_red0[0][0][lane] + s_red0[1][0][lane] + s_red0[2][0][lane] +
               s_red0[3][0][lane] + s_red0[4][0][lane] + s_red0[5][0][lane] + s_red0[6][0][lane];
          s_out[0][lane] = __float2bfloat16_rn(v);
          __syncwarp();
          if (lane < 4) {
            const int orig = s_orig[0];
            *reinterpret_cast<uint4*>(expert_out + (size_t)orig * MOE_H + b32 * 32 + lane * 8) =
                *reinterpret_cast<const uint4*>(&s_out[0][lane * 8]);
          }
        }
        if (m0 + 8 < cnt || PERSIST) __syncthreads();
        continue;
      }

      if (wk > 0) {
#pragma unroll
        for (int c = 0; c < 4; ++c) s_red0[wk - 1][c][lane] = acc0[c];
      }
      if (wk != 1) {
        const int sl = (wk == 0) ? 0 : (wk - 1);
#pragma unroll
        for (int c = 0; c < 4; ++c) s_red1[sl][c][lane] = acc1[c];
      }
      __syncthreads();

      if (wk == 0) {
        float v[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          v[c] = acc0[c] + s_red0[0][c][lane] + s_red0[1][c][lane] + s_red0[2][c][lane] +
                 s_red0[3][c][lane] + s_red0[4][c][lane] + s_red0[5][c][lane] + s_red0[6][c][lane];
        }
        const int r0 = t * 2, r1 = r0 + 1;
        if (r0 < bm) { s_out[r0][g] = __float2bfloat16_rn(v[0]); s_out[r0][g + 8] = __float2bfloat16_rn(v[2]); }
        if (r1 < bm) { s_out[r1][g] = __float2bfloat16_rn(v[1]); s_out[r1][g + 8] = __float2bfloat16_rn(v[3]); }
      } else if (wk == 1) {
        float v[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          v[c] = acc1[c] + s_red1[0][c][lane] + s_red1[1][c][lane] + s_red1[2][c][lane] +
                 s_red1[3][c][lane] + s_red1[4][c][lane] + s_red1[5][c][lane] + s_red1[6][c][lane];
        }
        const int r0 = t * 2, r1 = r0 + 1;
        if (r0 < bm) { s_out[r0][16 + g] = __float2bfloat16_rn(v[0]); s_out[r0][16 + g + 8] = __float2bfloat16_rn(v[2]); }
        if (r1 < bm) { s_out[r1][16 + g] = __float2bfloat16_rn(v[1]); s_out[r1][16 + g + 8] = __float2bfloat16_rn(v[3]); }
      }
      __syncthreads();

      if (tid < bm * 4) {
        const int r = tid >> 2;
        const int c8 = (tid & 3) * 8;
        const int orig = s_orig[r];
        *reinterpret_cast<uint4*>(expert_out + (size_t)orig * MOE_H + b32 * 32 + c8) =
            *reinterpret_cast<const uint4*>(&s_out[r][c8]);
      }
      if (m0 + 8 < cnt || PERSIST) __syncthreads();
    }
  }

#if (__CUDA_ARCH__ >= 900)
  if (!pdl_waited) asm volatile("griddepcontrol.wait;" ::: "memory");
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// ----------------------------------------------------------------------------
// 3C. Small/Mid-M Persistent cp.async TC Kernels (BN=128, BK=64, BM=8/16/32)
//     4 N-warps (128 threads), 1 barrier/stage, ldmatrix, fused reg SwiGLU
// ----------------------------------------------------------------------------
template <int BM, int STAGES, bool IS_GU>
__device__ __forceinline__ void moe_rep_sm_bn128_impl(
    const bf16* __restrict__ a_ptr,
    const uint32_t* __restrict__ w_ptr,
    const uint32_t* __restrict__ s_ptr,
    const int* __restrict__ active_experts,
    const int* __restrict__ expert_offsets,
    const int* __restrict__ tok_or_orig,
    bf16* __restrict__ out_ptr,
    float limit,
    int* __restrict__ moe_meta) {
  static_assert(BM == 8 || BM == 16 || BM == 32, "BM must be 8, 16, or 32");
  static_assert(STAGES == 3 || STAGES == 4, "STAGES must be 3 or 4");
  constexpr int THREADS = 128;
  constexpr int kB32Total = IS_GU ? 48 : 80;
  constexpr int kSlabs = kB32Total / 8;  // 6 / 10
  constexpr int kNTiles = kB32Total / 4; // 12 (gu) / 20 (dn)
  constexpr int kK = IS_GU ? MOE_H : MOE_I;
  constexpr int kK16 = kK / 16;          // 160 / 48
  constexpr int kK32 = kK / 32;          // 80 / 24
  constexpr int kKBlocks = kK / 64;      // 40 / 12
  constexpr int kN8 = BM / 8;            // 1 / 2 / 4
  constexpr int kOutCols = IS_GU ? 64 : 128;
  constexpr int kOutU4PerRow = kOutCols / 8; // 8 / 16
  constexpr int kOutStride = kOutCols + 8;

  union SmemUnion {
    struct {
      alignas(16) uint4 a[STAGES][BM][8];
      alignas(16) uint2 b[STAGES][4][4][32];
      alignas(16) uint32_t s[STAGES][2][4][8];
    } pipe;
    alignas(16) bf16 out[BM][kOutStride];
  };
  __shared__ SmemUnion smem;
  __shared__ int s_tok[BM];
  __shared__ int s_tile_id;
  static_assert(sizeof(smem.out) <= sizeof(smem.pipe), "out fits inside pipe");

  const int tid = threadIdx.x;
  const int w_n = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const uint64_t policy_ev = l2_policy_evict_first();

  bool pdl_waited = false;
  if constexpr (IS_GU) {
#if (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
    pdl_waited = true;
  }

  const int total_tiles = moe_meta[0] * kNTiles;

  for (;;) {
    if (tid == 0) s_tile_id = atomicAdd(&moe_meta[IS_GU ? 1 : 2], 1);
    __syncthreads();
    const int tile_id = s_tile_id;
    if (tile_id >= total_tiles) break;

    const int act_idx = tile_id / kNTiles;
    const int n_tile = tile_id - act_idx * kNTiles;
    const int e = active_experts[act_idx];
    if (e < 0) continue;

    const int start = expert_offsets[e];
    const int cnt = expert_offsets[e + 1] - start;
    const int slab = n_tile >> 1;
    const int h_sub = (n_tile & 1) * 4;
    const uint4* w_slab_u4 = reinterpret_cast<const uint4*>(w_ptr) + ((size_t)e * kSlabs + slab) * kK16 * 8 * 16;
    const uint4* s_slab_u4 = reinterpret_cast<const uint4*>(s_ptr) + ((size_t)e * kSlabs + slab) * kK32 * 8 * 2;

    for (int m0 = 0; m0 < cnt; m0 += BM) {
      const int row_base = start + m0;
      const int bm = min(BM, cnt - m0);
      const int num_n8 = (bm + 7) >> 3;

      if (tid < bm) s_tok[tid] = tok_or_orig[row_base + tid];
      __syncthreads();

      auto load_bs = [&](int stage, int ks) {
#pragma unroll
        for (int it = 0; it < 2; ++it) {
          const int idx = tid + it * THREADS;
          const int k16_sub = idx >> 6;
          const int b32_sub = (idx >> 4) & 3;
          const int col16 = idx & 15;
          const uint4* gptr = w_slab_u4 + ((size_t)(ks * 4 + k16_sub) * 8 + (h_sub + b32_sub)) * 16 + col16;
          uint4* sptr = reinterpret_cast<uint4*>(&smem.pipe.b[stage][k16_sub][b32_sub][0]) + col16;
          cp_async_16_cg_evict(sptr, gptr, policy_ev);
        }
        if (tid < 16) {
          const int k32_sub = tid >> 3;
          const int b32_sub = (tid >> 1) & 3;
          const int half = tid & 1;
          const uint4* gptr = s_slab_u4 + ((size_t)(ks * 2 + k32_sub) * 8 + (h_sub + b32_sub)) * 2 + half;
          uint4* sptr = reinterpret_cast<uint4*>(&smem.pipe.s[stage][k32_sub][b32_sub][0]) + half;
          cp_async_16_ca(sptr, gptr);
        }
      };

      auto load_a = [&](int stage, int ks) {
        const int total_u4 = bm * 8;
        for (int idx = tid; idx < total_u4; idx += THREADS) {
          const int r = idx >> 3;
          const int c = idx & 7;
          const int swiz = c ^ (r & 7);
          const int row = IS_GU ? s_tok[r] : (row_base + r);
          const uint4* src = reinterpret_cast<const uint4*>(a_ptr + (size_t)row * kK + ks * 64) + c;
          cp_async_16_ca(&smem.pipe.a[stage][r][swiz], src);
        }
      };

      if (!pdl_waited) {
#pragma unroll
        for (int p = 0; p < STAGES - 1; ++p) {
          load_bs(p, p);
        }
#if (__CUDA_ARCH__ >= 900)
        asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
        pdl_waited = true;
#pragma unroll
        for (int p = 0; p < STAGES - 1; ++p) {
          load_a(p, p);
          cp_async_commit();
        }
      } else {
#pragma unroll
        for (int p = 0; p < STAGES - 1; ++p) {
          load_bs(p, p);
          load_a(p, p);
          cp_async_commit();
        }
      }

      float acc0[kN8][4];
      float acc1[kN8][4];
#pragma unroll
      for (int nb = 0; nb < kN8; ++nb) {
        acc0[nb][0] = 0.f; acc0[nb][1] = 0.f; acc0[nb][2] = 0.f; acc0[nb][3] = 0.f;
        acc1[nb][0] = 0.f; acc1[nb][1] = 0.f; acc1[nb][2] = 0.f; acc1[nb][3] = 0.f;
      }

      int cur = 0;
#pragma unroll 1
      for (int ks = 0; ks < kKBlocks; ++ks) {
        const int pf_ks = ks + (STAGES - 1);
        const int pf_stage = (cur == 0) ? (STAGES - 1) : (cur - 1);
        cp_async_wait<STAGES - 2>();
        __syncthreads();

        if (pf_ks < kKBlocks) {
          load_bs(pf_stage, pf_ks);
          load_a(pf_stage, pf_ks);
        }
        cp_async_commit();

#pragma unroll
        for (int k32_sub = 0; k32_sub < 2; ++k32_sub) {
          const uint32_t sc_pack = smem.pipe.s[cur][k32_sub][w_n][g];
          const uint32_t s0_0 = unpack_ue8m0_byte_bf16x2(sc_pack, 0x4040u);
          const uint32_t s0_1 = unpack_ue8m0_byte_bf16x2(sc_pack, 0x4141u);
          const uint32_t s1_0 = unpack_ue8m0_byte_bf16x2(sc_pack, 0x4242u);
          const uint32_t s1_1 = unpack_ue8m0_byte_bf16x2(sc_pack, 0x4343u);
#pragma unroll
          for (int kh = 0; kh < 2; ++kh) {
            const int k16_sub = k32_sub * 2 + kh;
            const uint2 wq = smem.pipe.b[cur][k16_sub][w_n][lane];
            uint32_t a0, a1, a2, a3;
            if constexpr (BM == 8) {
              uint32_t x0, x1;
              const int lr = lane & 7;
              const int lc = k16_sub * 2 + ((lane >> 3) & 1);
              ldmatrix_x2(x0, x1, &smem.pipe.a[cur][lr][lc ^ lr]);
              dequant_rep_u32(wq.x, s0_0, s0_1, a0, a1, a2, a3);
              mma_m16n8k16_bf16(acc0[0][0], acc0[0][1], acc0[0][2], acc0[0][3], a0, a1, a2, a3, x0, x1);
              dequant_rep_u32(wq.y, s1_0, s1_1, a0, a1, a2, a3);
              mma_m16n8k16_bf16(acc1[0][0], acc1[0][1], acc1[0][2], acc1[0][3], a0, a1, a2, a3, x0, x1);
            } else if constexpr (BM == 16) {
              const int l_row = (lane & 7) + ((lane >> 4) << 3);
              const int l_col = k16_sub * 2 + ((lane >> 3) & 1);
              const int l_swiz = l_col ^ (lane & 7);
              uint32_t x0, x1, x2, x3;
              ldmatrix_x4(x0, x1, x2, x3, &smem.pipe.a[cur][l_row][l_swiz]);
              uint32_t b0, b1, b2, b3;
              dequant_rep_u32(wq.x, s0_0, s0_1, a0, a1, a2, a3);
              dequant_rep_u32(wq.y, s1_0, s1_1, b0, b1, b2, b3);
              mma_m16n8k16_bf16(acc0[0][0], acc0[0][1], acc0[0][2], acc0[0][3], a0, a1, a2, a3, x0, x1);
              mma_m16n8k16_bf16(acc1[0][0], acc1[0][1], acc1[0][2], acc1[0][3], b0, b1, b2, b3, x0, x1);
              if (bm > 8) {
                mma_m16n8k16_bf16(acc0[1][0], acc0[1][1], acc0[1][2], acc0[1][3], a0, a1, a2, a3, x2, x3);
                mma_m16n8k16_bf16(acc1[1][0], acc1[1][1], acc1[1][2], acc1[1][3], b0, b1, b2, b3, x2, x3);
              }
            } else {
              // BM == 32: handles cnt <= 32 in 1.0x HBM weight reads!
              const int l_row = (lane & 7) + ((lane >> 4) << 3);
              const int l_col = k16_sub * 2 + ((lane >> 3) & 1);
              const int l_swiz = l_col ^ (lane & 7);
              uint32_t x0, x1, x2, x3;
              ldmatrix_x4(x0, x1, x2, x3, &smem.pipe.a[cur][l_row][l_swiz]);
              uint32_t b0, b1, b2, b3;
              dequant_rep_u32(wq.x, s0_0, s0_1, a0, a1, a2, a3);
              dequant_rep_u32(wq.y, s1_0, s1_1, b0, b1, b2, b3);
              mma_m16n8k16_bf16(acc0[0][0], acc0[0][1], acc0[0][2], acc0[0][3], a0, a1, a2, a3, x0, x1);
              mma_m16n8k16_bf16(acc1[0][0], acc1[0][1], acc1[0][2], acc1[0][3], b0, b1, b2, b3, x0, x1);
              if (bm > 8) {
                mma_m16n8k16_bf16(acc0[1][0], acc0[1][1], acc0[1][2], acc0[1][3], a0, a1, a2, a3, x2, x3);
                mma_m16n8k16_bf16(acc1[1][0], acc1[1][1], acc1[1][2], acc1[1][3], b0, b1, b2, b3, x2, x3);
              }
              if (bm > 16) {
                uint32_t y0, y1, y2, y3;
                ldmatrix_x4(y0, y1, y2, y3, &smem.pipe.a[cur][16 + l_row][l_swiz]);
                mma_m16n8k16_bf16(acc0[2][0], acc0[2][1], acc0[2][2], acc0[2][3], a0, a1, a2, a3, y0, y1);
                mma_m16n8k16_bf16(acc1[2][0], acc1[2][1], acc1[2][2], acc1[2][3], b0, b1, b2, b3, y0, y1);
                if (bm > 24) {
                  mma_m16n8k16_bf16(acc0[3][0], acc0[3][1], acc0[3][2], acc0[3][3], a0, a1, a2, a3, y2, y3);
                  mma_m16n8k16_bf16(acc1[3][0], acc1[3][1], acc1[3][2], acc1[3][3], b0, b1, b2, b3, y2, y3);
                }
              }
            }
          }
        }
        cur = (cur + 1 == STAGES) ? 0 : (cur + 1);
      }

      cp_async_wait<0>();
      __syncthreads();

      // Epilogue: fused register SwiGLU (GU) or direct BF16 store (DN)
#pragma unroll
      for (int nb = 0; nb < kN8; ++nb) {
        if (nb < num_n8) {
          const int r0 = nb * 8 + t * 2;
          const int r1 = r0 + 1;
          if constexpr (IS_GU) {
            const int c0 = w_n * 16 + g;
            const int c1 = c0 + 8;
            if (r0 < bm) {
              smem.out[r0][c0] = swiglu_clamped_bf16(acc0[nb][0], acc1[nb][0], limit);
              smem.out[r0][c1] = swiglu_clamped_bf16(acc0[nb][2], acc1[nb][2], limit);
            }
            if (r1 < bm) {
              smem.out[r1][c0] = swiglu_clamped_bf16(acc0[nb][1], acc1[nb][1], limit);
              smem.out[r1][c1] = swiglu_clamped_bf16(acc0[nb][3], acc1[nb][3], limit);
            }
          } else {
            const int c0 = w_n * 32 + g;
            const int c1 = c0 + 8;
            const int c2 = c0 + 16;
            const int c3 = c0 + 24;
            if (r0 < bm) {
              smem.out[r0][c0] = __float2bfloat16_rn(acc0[nb][0]);
              smem.out[r0][c1] = __float2bfloat16_rn(acc0[nb][2]);
              smem.out[r0][c2] = __float2bfloat16_rn(acc1[nb][0]);
              smem.out[r0][c3] = __float2bfloat16_rn(acc1[nb][2]);
            }
            if (r1 < bm) {
              smem.out[r1][c0] = __float2bfloat16_rn(acc0[nb][1]);
              smem.out[r1][c1] = __float2bfloat16_rn(acc0[nb][3]);
              smem.out[r1][c2] = __float2bfloat16_rn(acc1[nb][1]);
              smem.out[r1][c3] = __float2bfloat16_rn(acc1[nb][3]);
            }
          }
        }
      }
      __syncthreads();

      const int out_u4 = bm * kOutU4PerRow;
      for (int idx = tid; idx < out_u4; idx += THREADS) {
        const int r = IS_GU ? (idx >> 3) : (idx >> 4);
        const int c8 = (IS_GU ? (idx & 7) : (idx & 15)) * 8;
        const int dst_row = IS_GU ? (row_base + r) : s_tok[r];
        constexpr int kOutRowWidth = IS_GU ? MOE_I : MOE_H;
        *reinterpret_cast<uint4*>(out_ptr + (size_t)dst_row * kOutRowWidth + n_tile * kOutCols + c8) =
            *reinterpret_cast<const uint4*>(&smem.out[r][c8]);
      }
      __syncthreads();
    }
  }

#if (__CUDA_ARCH__ >= 900)
  if (!pdl_waited) asm volatile("griddepcontrol.wait;" ::: "memory");
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// ----------------------------------------------------------------------------
// 3D. Prefill Persistent TMA BN=256 TC Kernels (BM=32/64, BK=64, STAGES=3/5)
//     8 N-warps (256 threads), ZERO static __shared__ so a_smem is 1024B aligned
// ----------------------------------------------------------------------------
template <int BM, int STAGES_A, int STAGES_B, bool EVICT_ALL>
__device__ __forceinline__ void moe_rep_gu_tma_bn256_impl(
    const bf16* __restrict__ x,
    const CUtensorMap* __restrict__ desc_w,
    const CUtensorMap* __restrict__ desc_s,
    const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_tok_idx,
    bf16* __restrict__ inter,
    float limit,
    int* __restrict__ moe_meta) {
  static_assert(BM == 32 || BM == 64, "BM must be 32 or 64");
  static_assert(STAGES_A >= 3 && STAGES_A <= 5 && STAGES_B >= 3 && STAGES_B <= 5, "STAGES must be 3..5");
  constexpr int THREADS = 256;
  constexpr int kNTiles = 6;        // 1536 / 256 = 6 (128 out channels/tile)
  constexpr int kKBlocks = MOE_H / 64; // 40
  constexpr int kN8 = BM / 8;       // 4 or 8
  constexpr int kOutCols = 128;
  constexpr int kOutStride = kOutCols + 8; // 136 bf16 (272 B, 16B aligned)
  constexpr uint32_t kTmaTxBytes = 8192u + 512u; // B (8192 B) + BS (512 B)

  // All SMEM in dynamic shared memory -> offset 0 is 1024B aligned for SWIZZLE_128B!
  extern __shared__ uint8_t dyn_smem[];
  constexpr size_t kASize = (size_t)STAGES_A * BM * 8 * sizeof(uint4);
  constexpr size_t kBSize = (size_t)STAGES_B * 4 * 8 * 32 * sizeof(uint2);
  constexpr size_t kSSize = (size_t)STAGES_B * 2 * 8 * 8 * sizeof(uint32_t);
  uint4*    a_base = reinterpret_cast<uint4*>(dyn_smem);
  uint2*    b_base = reinterpret_cast<uint2*>(dyn_smem + kASize);
  uint32_t* s_base = reinterpret_cast<uint32_t*>(dyn_smem + kASize + kBSize);
  uint64_t* mbar   = reinterpret_cast<uint64_t*>(dyn_smem + kASize + kBSize + kSSize);
  uint16_t* s_ntile_prefix = reinterpret_cast<uint16_t*>(mbar + ((STAGES_B + 1) & ~1)); // 514 u16 = 1028 B
  int* s_tok          = reinterpret_cast<int*>(s_ntile_prefix + 514);                   // BM ints
  int* s_tile_id      = s_tok + BM;                                                     // 1 int
  bf16* out_smem      = reinterpret_cast<bf16*>(dyn_smem);

  auto a_at = [&](int st, int r, int c) -> uint4* {
    return a_base + ((size_t)st * BM + r) * 8 + c;
  };
  auto b_at = [&](int st, int k16_sub, int b32_sub, int l) -> uint2* {
    return b_base + ((((size_t)st * 4 + k16_sub) * 8 + b32_sub) * 32) + l;
  };
  auto s_at = [&](int st, int k32_sub, int b32_sub, int g_) -> uint32_t* {
    return s_base + ((((size_t)st * 2 + k32_sub) * 8 + b32_sub) * 8) + g_;
  };

  const int tid = threadIdx.x;
  const int w_n = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int l_row_in_16 = (lane & 7) + ((lane >> 4) << 3);
  const uint64_t policy_ev = l2_policy_evict_first();
  const uint64_t policy_nm = l2_policy_evict_normal();

  if (tid < STAGES_B) mbar_init(&mbar[tid], 1);
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");

#if (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

  if (w_n == 0) {
    int run = 0;
#pragma unroll
    for (int grp = 0; grp < 16; ++grp) {
      const int e = grp * 32 + lane;
      const int cnt = __ldg(&expert_offsets[e + 1]) - __ldg(&expert_offsets[e]);
      const int nt = (cnt + BM - 1) / BM;
      int scan = nt;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xFFFFFFFFu, scan, o);
        if (lane >= o) scan += y;
      }
      s_ntile_prefix[e] = static_cast<uint16_t>(run + (scan - nt));
      run += __shfl_sync(0xFFFFFFFFu, scan, 31);
    }
    if (lane == 0) s_ntile_prefix[MOE_E] = static_cast<uint16_t>(run);
  }
  __syncthreads();

  const int total_tiles = (int)s_ntile_prefix[MOE_E] * kNTiles;
  uint32_t mbar_phase_mask = 0u;

  for (;;) {
    if (tid == 0) *s_tile_id = atomicAdd(&moe_meta[1], 1);
    __syncthreads();
    const int tile_id = *s_tile_id;
    if (tile_id >= total_tiles) break;

    int e, n_tile, local_m, nt;
    {
      const int mtile_raw = tile_id / kNTiles;
      int lo = 0, hi = MOE_E;
#pragma unroll
      for (int step = 0; step < 9; ++step) {
        const int mid = (lo + hi) >> 1;
        if ((int)s_ntile_prefix[mid] <= mtile_raw) lo = mid;
        else hi = mid;
      }
      e = lo;
      const int e_base = (int)s_ntile_prefix[e];
      nt = (int)s_ntile_prefix[e + 1] - e_base;
      const int in_e = tile_id - e_base * kNTiles;
      n_tile = in_e / nt;
      local_m = in_e - n_tile * nt;
    }

    const int start = __ldg(&expert_offsets[e]);
    const int cnt = __ldg(&expert_offsets[e + 1]) - start;
    const int row_base = start + local_m * BM;
    const int bm = min(BM, cnt - local_m * BM);
    const int num_n8 = (bm + 7) >> 3;
    const uint64_t b_policy = (EVICT_ALL || nt == 1) ? policy_ev : policy_nm;

    if (tid < bm) s_tok[tid] = sorted_tok_idx[row_base + tid];
    __syncthreads();

    auto load_a = [&](int stage, int ks) {
      const int total_u4 = bm * 8;
      const int k_off = ks * 64;
      for (int idx = tid; idx < total_u4; idx += THREADS) {
        const int r = idx >> 3;
        const int c = idx & 7;
        const int swiz = c ^ (r & 7);
        const uint4* src = reinterpret_cast<const uint4*>(x + (size_t)s_tok[r] * MOE_H + k_off) + c;
        cp_async_16_ca(a_at(stage, r, swiz), src);
      }
    };

    auto issue_tma_bs = [&](int stage, int ks) {
      if (tid == 0) {
        mbar_expect_tx(&mbar[stage], kTmaTxBytes);
        const int slab_id = e * kNTiles + n_tile;
        tma_load_3d_hint(b_at(stage, 0, 0, 0), desc_w, &mbar[stage], 0, ks * 4, slab_id, b_policy);
        tma_load_3d_hint(s_at(stage, 0, 0, 0), desc_s, &mbar[stage], 0, ks * 2, slab_id, b_policy);
      }
    };

    // Prologue: STAGES_B - 1 weight stages & STAGES_A - 1 activation stages in flight
#pragma unroll
    for (int p = 0; p < STAGES_B - 1; ++p) {
      issue_tma_bs(p, p);
    }
#pragma unroll
    for (int p = 0; p < STAGES_A - 1; ++p) {
      load_a(p, p);
      cp_async_commit();
    }

    float acc0[kN8][4];
    float acc1[kN8][4];
#pragma unroll
    for (int nb = 0; nb < kN8; ++nb) {
      acc0[nb][0] = 0.f; acc0[nb][1] = 0.f; acc0[nb][2] = 0.f; acc0[nb][3] = 0.f;
      acc1[nb][0] = 0.f; acc1[nb][1] = 0.f; acc1[nb][2] = 0.f; acc1[nb][3] = 0.f;
    }

    int cur_a = 0;
    int cur_b = 0;
#pragma unroll 1
    for (int ks = 0; ks < kKBlocks; ++ks) {
      const int pf_ks_b = ks + (STAGES_B - 1);
      const int pf_stage_b = (cur_b == 0) ? (STAGES_B - 1) : (cur_b - 1);
      const int pf_ks_a = ks + (STAGES_A - 1);
      const int pf_stage_a = (cur_a == 0) ? (STAGES_A - 1) : (cur_a - 1);

      mbar_wait(&mbar[cur_b], (mbar_phase_mask >> cur_b) & 1u);
      mbar_phase_mask ^= (1u << cur_b);
      cp_async_wait<STAGES_A - 2>();
      __syncthreads();

      if (pf_ks_b < kKBlocks) {
        issue_tma_bs(pf_stage_b, pf_ks_b);
      }
      if (pf_ks_a < kKBlocks) {
        load_a(pf_stage_a, pf_ks_a);
      }
      cp_async_commit();

#pragma unroll
      for (int k32_sub = 0; k32_sub < 2; ++k32_sub) {
        const uint32_t sc_pack = *s_at(cur_b, k32_sub, w_n, g);
        const uint32_t s0_0 = unpack_ue8m0_byte_bf16x2(sc_pack, 0x4040u);
        const uint32_t s0_1 = unpack_ue8m0_byte_bf16x2(sc_pack, 0x4141u);
        const uint32_t s1_0 = unpack_ue8m0_byte_bf16x2(sc_pack, 0x4242u);
        const uint32_t s1_1 = unpack_ue8m0_byte_bf16x2(sc_pack, 0x4343u);
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
          const int k16_sub = k32_sub * 2 + kh;
          const uint2 wq = *b_at(cur_b, k16_sub, w_n, lane);
          const int l_col = k16_sub * 2 + ((lane >> 3) & 1);
          const int l_swiz = l_col ^ (lane & 7);
          if (num_n8 == kN8) {
            if constexpr (BM == 32) {
              uint32_t x0, x1, x2, x3, y0, y1, y2, y3;
              ldmatrix_x4(x0, x1, x2, x3, a_at(cur_a, l_row_in_16, l_swiz));
              ldmatrix_x4(y0, y1, y2, y3, a_at(cur_a, 16 + l_row_in_16, l_swiz));
              uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
              dequant_rep_u32(wq.x, s0_0, s0_1, a0, a1, a2, a3);
              dequant_rep_u32(wq.y, s1_0, s1_1, b0, b1, b2, b3);
              mma_m16n8k16_bf16(acc0[0][0], acc0[0][1], acc0[0][2], acc0[0][3], a0, a1, a2, a3, x0, x1);
              mma_m16n8k16_bf16(acc1[0][0], acc1[0][1], acc1[0][2], acc1[0][3], b0, b1, b2, b3, x0, x1);
              mma_m16n8k16_bf16(acc0[1][0], acc0[1][1], acc0[1][2], acc0[1][3], a0, a1, a2, a3, x2, x3);
              mma_m16n8k16_bf16(acc1[1][0], acc1[1][1], acc1[1][2], acc1[1][3], b0, b1, b2, b3, x2, x3);
              mma_m16n8k16_bf16(acc0[2][0], acc0[2][1], acc0[2][2], acc0[2][3], a0, a1, a2, a3, y0, y1);
              mma_m16n8k16_bf16(acc1[2][0], acc1[2][1], acc1[2][2], acc1[2][3], b0, b1, b2, b3, y0, y1);
              mma_m16n8k16_bf16(acc0[3][0], acc0[3][1], acc0[3][2], acc0[3][3], a0, a1, a2, a3, y2, y3);
              mma_m16n8k16_bf16(acc1[3][0], acc1[3][1], acc1[3][2], acc1[3][3], b0, b1, b2, b3, y2, y3);
            } else {
              uint32_t x0, x1, x2, x3;
              ldmatrix_x4(x0, x1, x2, x3, a_at(cur_a, l_row_in_16, l_swiz));
              uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
              dequant_rep_u32(wq.x, s0_0, s0_1, a0, a1, a2, a3);
              dequant_rep_u32(wq.y, s1_0, s1_1, b0, b1, b2, b3);
#pragma unroll
              for (int pair = 0; pair < 4; ++pair) {
                uint32_t nx0 = 0, nx1 = 0, nx2 = 0, nx3 = 0;
                if (pair + 1 < 4) {
                  ldmatrix_x4(nx0, nx1, nx2, nx3, a_at(cur_a, (pair + 1) * 16 + l_row_in_16, l_swiz));
                }
                mma_m16n8k16_bf16(acc0[pair * 2][0], acc0[pair * 2][1], acc0[pair * 2][2], acc0[pair * 2][3], a0, a1, a2, a3, x0, x1);
                mma_m16n8k16_bf16(acc1[pair * 2][0], acc1[pair * 2][1], acc1[pair * 2][2], acc1[pair * 2][3], b0, b1, b2, b3, x0, x1);
                mma_m16n8k16_bf16(acc0[pair * 2 + 1][0], acc0[pair * 2 + 1][1], acc0[pair * 2 + 1][2], acc0[pair * 2 + 1][3], a0, a1, a2, a3, x2, x3);
                mma_m16n8k16_bf16(acc1[pair * 2 + 1][0], acc1[pair * 2 + 1][1], acc1[pair * 2 + 1][2], acc1[pair * 2 + 1][3], b0, b1, b2, b3, x2, x3);
                x0 = nx0; x1 = nx1; x2 = nx2; x3 = nx3;
              }
            }
          } else {
            uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
            dequant_rep_u32(wq.x, s0_0, s0_1, a0, a1, a2, a3);
            dequant_rep_u32(wq.y, s1_0, s1_1, b0, b1, b2, b3);
#pragma unroll
            for (int pair = 0; pair < kN8 / 2; ++pair) {
              if (pair * 2 < num_n8) {
                uint32_t x0, x1, x2, x3;
                ldmatrix_x4(x0, x1, x2, x3, a_at(cur_a, pair * 16 + l_row_in_16, l_swiz));
                mma_m16n8k16_bf16(acc0[pair * 2][0], acc0[pair * 2][1], acc0[pair * 2][2], acc0[pair * 2][3], a0, a1, a2, a3, x0, x1);
                mma_m16n8k16_bf16(acc1[pair * 2][0], acc1[pair * 2][1], acc1[pair * 2][2], acc1[pair * 2][3], b0, b1, b2, b3, x0, x1);
                if (pair * 2 + 1 < num_n8) {
                  mma_m16n8k16_bf16(acc0[pair * 2 + 1][0], acc0[pair * 2 + 1][1], acc0[pair * 2 + 1][2], acc0[pair * 2 + 1][3], a0, a1, a2, a3, x2, x3);
                  mma_m16n8k16_bf16(acc1[pair * 2 + 1][0], acc1[pair * 2 + 1][1], acc1[pair * 2 + 1][2], acc1[pair * 2 + 1][3], b0, b1, b2, b3, x2, x3);
                }
              }
            }
          }
        }
      }
      cur_a = (cur_a + 1 == STAGES_A) ? 0 : (cur_a + 1);
      cur_b = (cur_b + 1 == STAGES_B) ? 0 : (cur_b + 1);
    }

    cp_async_wait<0>();
    __syncthreads();

    // Register-fused clamped SwiGLU -> out_smem
    const int c0 = w_n * 16 + g;
    const int c1 = c0 + 8;
#pragma unroll
    for (int nb = 0; nb < kN8; ++nb) {
      if (nb < num_n8) {
        const int r0 = nb * 8 + t * 2;
        const int r1 = r0 + 1;
        if (r0 < bm) {
          out_smem[r0 * kOutStride + c0] = swiglu_clamped_bf16(acc0[nb][0], acc1[nb][0], limit);
          out_smem[r0 * kOutStride + c1] = swiglu_clamped_bf16(acc0[nb][2], acc1[nb][2], limit);
        }
        if (r1 < bm) {
          out_smem[r1 * kOutStride + c0] = swiglu_clamped_bf16(acc0[nb][1], acc1[nb][1], limit);
          out_smem[r1 * kOutStride + c1] = swiglu_clamped_bf16(acc0[nb][3], acc1[nb][3], limit);
        }
      }
    }
    __syncthreads();

    const int out_u4 = bm * (kOutCols / 8); // bm * 16
    for (int idx = tid; idx < out_u4; idx += THREADS) {
      const int r = idx >> 4;
      const int c8 = (idx & 15) * 8;
      *reinterpret_cast<uint4*>(inter + (size_t)(row_base + r) * MOE_I + n_tile * kOutCols + c8) =
          *reinterpret_cast<const uint4*>(out_smem + r * kOutStride + c8);
    }
    __syncthreads();
  }
}

template <int BM, int STAGES, bool EVICT_ALL>
__device__ __forceinline__ void moe_rep_dn_tma_bn256_impl(
    const CUtensorMap* __restrict__ desc_a,
    const CUtensorMap* __restrict__ desc_w,
    const CUtensorMap* __restrict__ desc_s,
    const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_orig_slot,
    bf16* __restrict__ expert_out,
    int* __restrict__ moe_meta) {
  static_assert(BM == 32 || BM == 64, "BM must be 32 or 64");
  static_assert(STAGES >= 3 && STAGES <= 5, "STAGES must be 3..5");
  constexpr int THREADS = 256;
  constexpr int kNTiles = 10;       // 2560 / 256 = 10
  constexpr int kKBlocks = MOE_I / 64; // 12
  constexpr int kN8 = BM / 8;       // 4 or 8
  constexpr int kOutCols = 256;
  constexpr int kOutStride = kOutCols + 8; // 264 bf16 (528 B, 16B aligned)
  constexpr uint32_t kTmaTxBytes = (uint32_t)(BM * 128) + 8192u + 512u;

  extern __shared__ uint8_t dyn_smem[];
  constexpr size_t kASize = (size_t)STAGES * BM * 8 * sizeof(uint4);
  constexpr size_t kBSize = (size_t)STAGES * 4 * 8 * 32 * sizeof(uint2);
  constexpr size_t kSSize = (size_t)STAGES * 2 * 8 * 8 * sizeof(uint32_t);
  uint4*    a_base = reinterpret_cast<uint4*>(dyn_smem);
  uint2*    b_base = reinterpret_cast<uint2*>(dyn_smem + kASize);
  uint32_t* s_base = reinterpret_cast<uint32_t*>(dyn_smem + kASize + kBSize);
  uint64_t* mbar   = reinterpret_cast<uint64_t*>(dyn_smem + kASize + kBSize + kSSize);
  int* s_offsets      = reinterpret_cast<int*>(mbar + ((STAGES + 1) & ~1));
  int* s_ntile_prefix = s_offsets + (MOE_E + 1);
  int* s_orig         = s_ntile_prefix + (MOE_E + 1);
  int* s_tile_id      = s_orig + BM;
  bf16* out_smem      = reinterpret_cast<bf16*>(dyn_smem);

  auto a_at = [&](int st, int r, int c) -> uint4* {
    return a_base + ((size_t)st * BM + r) * 8 + c;
  };
  auto b_at = [&](int st, int k16_sub, int b32_sub, int l) -> uint2* {
    return b_base + ((((size_t)st * 4 + k16_sub) * 8 + b32_sub) * 32) + l;
  };
  auto s_at = [&](int st, int k32_sub, int b32_sub, int g_) -> uint32_t* {
    return s_base + ((((size_t)st * 2 + k32_sub) * 8 + b32_sub) * 8) + g_;
  };

  const int tid = threadIdx.x;
  const int w_n = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int l_row_in_16 = (lane & 7) + ((lane >> 4) << 3);
  const uint64_t policy_ev = l2_policy_evict_first();
  const uint64_t policy_nm = l2_policy_evict_normal();

  if (tid < STAGES) mbar_init(&mbar[tid], 1);
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");

  // expert_offsets is ready from moe_route before gu launches dn
  for (int i = tid; i <= MOE_E; i += THREADS) {
    s_offsets[i] = expert_offsets[i];
  }
  __syncthreads();

  if (w_n == 0) {
    int run = 0;
#pragma unroll
    for (int grp = 0; grp < 16; ++grp) {
      const int e = grp * 32 + lane;
      const int cnt = s_offsets[e + 1] - s_offsets[e];
      const int nt = (cnt + BM - 1) / BM;
      int scan = nt;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xFFFFFFFFu, scan, o);
        if (lane >= o) scan += y;
      }
      s_ntile_prefix[e] = run + (scan - nt);
      run += __shfl_sync(0xFFFFFFFFu, scan, 31);
    }
    if (lane == 0) s_ntile_prefix[MOE_E] = run;
  }
  __syncthreads();

  const int total_tiles = s_ntile_prefix[MOE_E] * kNTiles;
  uint32_t mbar_phase_mask = 0u;

#if (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

  for (;;) {
    if (tid == 0) *s_tile_id = atomicAdd(&moe_meta[2], 1);
    __syncthreads();
    const int tile_id = *s_tile_id;
    if (tile_id >= total_tiles) break;

    int e, n_tile, local_m, nt;
    {
      const int mtile_raw = tile_id / kNTiles;
      int lo = 0, hi = MOE_E;
#pragma unroll
      for (int step = 0; step < 9; ++step) {
        const int mid = (lo + hi) >> 1;
        if (s_ntile_prefix[mid] <= mtile_raw) lo = mid;
        else hi = mid;
      }
      e = lo;
      const int e_base = s_ntile_prefix[e];
      nt = s_ntile_prefix[e + 1] - e_base;
      const int in_e = tile_id - e_base * kNTiles;
      n_tile = in_e / nt;
      local_m = in_e - n_tile * nt;
    }

    const int start = s_offsets[e];
    const int cnt = s_offsets[e + 1] - start;
    const int row_base = start + local_m * BM;
    const int bm = min(BM, cnt - local_m * BM);
    const int num_n8 = (bm + 7) >> 3;
    const uint64_t b_policy = (EVICT_ALL || nt == 1) ? policy_ev : policy_nm;

    if (tid < bm) s_orig[tid] = sorted_orig_slot[row_base + tid];

    auto issue_tma_all = [&](int stage, int ks) {
      if (tid == 0) {
        mbar_expect_tx(&mbar[stage], kTmaTxBytes);
        const int slab_id = e * kNTiles + n_tile;
        tma_load_2d(a_at(stage, 0, 0), desc_a, &mbar[stage], ks * 64, row_base);
        tma_load_3d_hint(b_at(stage, 0, 0, 0), desc_w, &mbar[stage], 0, ks * 4, slab_id, b_policy);
        tma_load_3d_hint(s_at(stage, 0, 0, 0), desc_s, &mbar[stage], 0, ks * 2, slab_id, b_policy);
      }
    };

    // Pure TMA: ALL STAGES (5 or 3) pipelined in flight simultaneously!
#pragma unroll
    for (int p = 0; p < STAGES; ++p) {
      issue_tma_all(p, p);
    }

    float acc0[kN8][4];
    float acc1[kN8][4];
#pragma unroll
    for (int nb = 0; nb < kN8; ++nb) {
      acc0[nb][0] = 0.f; acc0[nb][1] = 0.f; acc0[nb][2] = 0.f; acc0[nb][3] = 0.f;
      acc1[nb][0] = 0.f; acc1[nb][1] = 0.f; acc1[nb][2] = 0.f; acc1[nb][3] = 0.f;
    }

    int cur = 0;
#pragma unroll 1
    for (int ks = 0; ks < kKBlocks; ++ks) {
      mbar_wait(&mbar[cur], (mbar_phase_mask >> cur) & 1u);
      mbar_phase_mask ^= (1u << cur);

#pragma unroll
      for (int k32_sub = 0; k32_sub < 2; ++k32_sub) {
        const uint32_t sc_pack = *s_at(cur, k32_sub, w_n, g);
        const uint32_t s0_0 = unpack_ue8m0_byte_bf16x2(sc_pack, 0x4040u);
        const uint32_t s0_1 = unpack_ue8m0_byte_bf16x2(sc_pack, 0x4141u);
        const uint32_t s1_0 = unpack_ue8m0_byte_bf16x2(sc_pack, 0x4242u);
        const uint32_t s1_1 = unpack_ue8m0_byte_bf16x2(sc_pack, 0x4343u);
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
          const int k16_sub = k32_sub * 2 + kh;
          const uint2 wq = *b_at(cur, k16_sub, w_n, lane);
          const int l_col = k16_sub * 2 + ((lane >> 3) & 1);
          const int l_swiz = l_col ^ (lane & 7);
          if (num_n8 == kN8) {
            if constexpr (BM == 32) {
              uint32_t x0, x1, x2, x3, y0, y1, y2, y3;
              ldmatrix_x4(x0, x1, x2, x3, a_at(cur, l_row_in_16, l_swiz));
              ldmatrix_x4(y0, y1, y2, y3, a_at(cur, 16 + l_row_in_16, l_swiz));
              uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
              dequant_rep_u32(wq.x, s0_0, s0_1, a0, a1, a2, a3);
              dequant_rep_u32(wq.y, s1_0, s1_1, b0, b1, b2, b3);
              mma_m16n8k16_bf16(acc0[0][0], acc0[0][1], acc0[0][2], acc0[0][3], a0, a1, a2, a3, x0, x1);
              mma_m16n8k16_bf16(acc1[0][0], acc1[0][1], acc1[0][2], acc1[0][3], b0, b1, b2, b3, x0, x1);
              mma_m16n8k16_bf16(acc0[1][0], acc0[1][1], acc0[1][2], acc0[1][3], a0, a1, a2, a3, x2, x3);
              mma_m16n8k16_bf16(acc1[1][0], acc1[1][1], acc1[1][2], acc1[1][3], b0, b1, b2, b3, x2, x3);
              mma_m16n8k16_bf16(acc0[2][0], acc0[2][1], acc0[2][2], acc0[2][3], a0, a1, a2, a3, y0, y1);
              mma_m16n8k16_bf16(acc1[2][0], acc1[2][1], acc1[2][2], acc1[2][3], b0, b1, b2, b3, y0, y1);
              mma_m16n8k16_bf16(acc0[3][0], acc0[3][1], acc0[3][2], acc0[3][3], a0, a1, a2, a3, y2, y3);
              mma_m16n8k16_bf16(acc1[3][0], acc1[3][1], acc1[3][2], acc1[3][3], b0, b1, b2, b3, y2, y3);
            } else {
              uint32_t x0, x1, x2, x3;
              ldmatrix_x4(x0, x1, x2, x3, a_at(cur, l_row_in_16, l_swiz));
              uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
              dequant_rep_u32(wq.x, s0_0, s0_1, a0, a1, a2, a3);
              dequant_rep_u32(wq.y, s1_0, s1_1, b0, b1, b2, b3);
#pragma unroll
              for (int pair = 0; pair < 4; ++pair) {
                uint32_t nx0 = 0, nx1 = 0, nx2 = 0, nx3 = 0;
                if (pair + 1 < 4) {
                  ldmatrix_x4(nx0, nx1, nx2, nx3, a_at(cur, (pair + 1) * 16 + l_row_in_16, l_swiz));
                }
                mma_m16n8k16_bf16(acc0[pair * 2][0], acc0[pair * 2][1], acc0[pair * 2][2], acc0[pair * 2][3], a0, a1, a2, a3, x0, x1);
                mma_m16n8k16_bf16(acc1[pair * 2][0], acc1[pair * 2][1], acc1[pair * 2][2], acc1[pair * 2][3], b0, b1, b2, b3, x0, x1);
                mma_m16n8k16_bf16(acc0[pair * 2 + 1][0], acc0[pair * 2 + 1][1], acc0[pair * 2 + 1][2], acc0[pair * 2 + 1][3], a0, a1, a2, a3, x2, x3);
                mma_m16n8k16_bf16(acc1[pair * 2 + 1][0], acc1[pair * 2 + 1][1], acc1[pair * 2 + 1][2], acc1[pair * 2 + 1][3], b0, b1, b2, b3, x2, x3);
                x0 = nx0; x1 = nx1; x2 = nx2; x3 = nx3;
              }
            }
          } else {
            uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
            dequant_rep_u32(wq.x, s0_0, s0_1, a0, a1, a2, a3);
            dequant_rep_u32(wq.y, s1_0, s1_1, b0, b1, b2, b3);
#pragma unroll
            for (int pair = 0; pair < kN8 / 2; ++pair) {
              if (pair * 2 < num_n8) {
                uint32_t x0, x1, x2, x3;
                ldmatrix_x4(x0, x1, x2, x3, a_at(cur, pair * 16 + l_row_in_16, l_swiz));
                mma_m16n8k16_bf16(acc0[pair * 2][0], acc0[pair * 2][1], acc0[pair * 2][2], acc0[pair * 2][3], a0, a1, a2, a3, x0, x1);
                mma_m16n8k16_bf16(acc1[pair * 2][0], acc1[pair * 2][1], acc1[pair * 2][2], acc1[pair * 2][3], b0, b1, b2, b3, x0, x1);
                if (pair * 2 + 1 < num_n8) {
                  mma_m16n8k16_bf16(acc0[pair * 2 + 1][0], acc0[pair * 2 + 1][1], acc0[pair * 2 + 1][2], acc0[pair * 2 + 1][3], a0, a1, a2, a3, x2, x3);
                  mma_m16n8k16_bf16(acc1[pair * 2 + 1][0], acc1[pair * 2 + 1][1], acc1[pair * 2 + 1][2], acc1[pair * 2 + 1][3], b0, b1, b2, b3, x2, x3);
                }
              }
            }
          }
        }
      }

      __syncthreads();
      if (ks + STAGES < kKBlocks) {
        issue_tma_all(cur, ks + STAGES);
      }
      cur = (cur + 1 == STAGES) ? 0 : (cur + 1);
    }

    // All threads already passed __syncthreads() at the end of ks == kKBlocks - 1
    const int c0 = w_n * 32 + g;
    const int c1 = c0 + 8;
    const int c2 = c0 + 16;
    const int c3 = c0 + 24;
#pragma unroll
    for (int nb = 0; nb < kN8; ++nb) {
      if (nb < num_n8) {
        const int r0 = nb * 8 + t * 2;
        const int r1 = r0 + 1;
        if (r0 < bm) {
          out_smem[r0 * kOutStride + c0] = __float2bfloat16_rn(acc0[nb][0]);
          out_smem[r0 * kOutStride + c1] = __float2bfloat16_rn(acc0[nb][2]);
          out_smem[r0 * kOutStride + c2] = __float2bfloat16_rn(acc1[nb][0]);
          out_smem[r0 * kOutStride + c3] = __float2bfloat16_rn(acc1[nb][2]);
        }
        if (r1 < bm) {
          out_smem[r1 * kOutStride + c0] = __float2bfloat16_rn(acc0[nb][1]);
          out_smem[r1 * kOutStride + c1] = __float2bfloat16_rn(acc0[nb][3]);
          out_smem[r1 * kOutStride + c2] = __float2bfloat16_rn(acc1[nb][1]);
          out_smem[r1 * kOutStride + c3] = __float2bfloat16_rn(acc1[nb][3]);
        }
      }
    }
    __syncthreads();

    const int out_u4 = bm * (kOutCols / 8); // bm * 32
    for (int idx = tid; idx < out_u4; idx += THREADS) {
      const int r = idx >> 5;
      const int c8 = (idx & 31) * 8;
      const int orig = s_orig[r];
      *reinterpret_cast<uint4*>(expert_out + (size_t)orig * MOE_H + n_tile * kOutCols + c8) =
          *reinterpret_cast<const uint4*>(out_smem + r * kOutStride + c8);
    }
    __syncthreads();
  }

#if (__CUDA_ARCH__ >= 900)
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// ----------------------------------------------------------------------------
// 3E. Exported Repacked Kernel Entry Points
// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256, 4) moe_rep_dn_k8_allreg_direct(
    const bf16* __restrict__ inter, const uint32_t* __restrict__ w2, const uint32_t* __restrict__ s2,
    const int* __restrict__ active_experts, const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_orig_slot, bf16* __restrict__ expert_out,
    int* __restrict__ moe_meta) {
  moe_rep_dn_k8_allreg_impl<false>(inter, w2, s2, active_experts, expert_offsets, sorted_orig_slot, expert_out, moe_meta);
}

extern "C" __global__ void __launch_bounds__(256, 4) moe_rep_dn_k8_allreg_persist(
    const bf16* __restrict__ inter, const uint32_t* __restrict__ w2, const uint32_t* __restrict__ s2,
    const int* __restrict__ active_experts, const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_orig_slot, bf16* __restrict__ expert_out,
    int* __restrict__ moe_meta) {
  moe_rep_dn_k8_allreg_impl<true>(inter, w2, s2, active_experts, expert_offsets, sorted_orig_slot, expert_out, moe_meta);
}

extern "C" __global__ void __launch_bounds__(128, 4) moe_rep_gu_sm_bm8_bn128(
    const bf16* __restrict__ x, const uint32_t* __restrict__ w13, const uint32_t* __restrict__ s13,
    const int* __restrict__ active_experts, const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_tok_idx, bf16* __restrict__ inter, float limit,
    int* __restrict__ moe_meta) {
  moe_rep_sm_bn128_impl<8, 4, true>(x, w13, s13, active_experts, expert_offsets, sorted_tok_idx, inter, limit, moe_meta);
}

extern "C" __global__ void __launch_bounds__(128, 3) moe_rep_gu_sm_bm16_bn128(
    const bf16* __restrict__ x, const uint32_t* __restrict__ w13, const uint32_t* __restrict__ s13,
    const int* __restrict__ active_experts, const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_tok_idx, bf16* __restrict__ inter, float limit,
    int* __restrict__ moe_meta) {
  moe_rep_sm_bn128_impl<16, 4, true>(x, w13, s13, active_experts, expert_offsets, sorted_tok_idx, inter, limit, moe_meta);
}

extern "C" __global__ void __launch_bounds__(128, 3) moe_rep_dn_sm_bm16_bn128(
    const bf16* __restrict__ inter, const uint32_t* __restrict__ w2, const uint32_t* __restrict__ s2,
    const int* __restrict__ active_experts, const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_orig_slot, bf16* __restrict__ expert_out,
    int* __restrict__ moe_meta) {
  moe_rep_sm_bn128_impl<16, 4, false>(inter, w2, s2, active_experts, expert_offsets, sorted_orig_slot, expert_out, 0.0f, moe_meta);
}

extern "C" __global__ void __launch_bounds__(128, 3) moe_rep_gu_sm_bm32_bn128(
    const bf16* __restrict__ x, const uint32_t* __restrict__ w13, const uint32_t* __restrict__ s13,
    const int* __restrict__ active_experts, const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_tok_idx, bf16* __restrict__ inter, float limit,
    int* __restrict__ moe_meta) {
  moe_rep_sm_bn128_impl<32, 3, true>(x, w13, s13, active_experts, expert_offsets, sorted_tok_idx, inter, limit, moe_meta);
}

extern "C" __global__ void __launch_bounds__(128, 3) moe_rep_dn_sm_bm32_bn128(
    const bf16* __restrict__ inter, const uint32_t* __restrict__ w2, const uint32_t* __restrict__ s2,
    const int* __restrict__ active_experts, const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_orig_slot, bf16* __restrict__ expert_out,
    int* __restrict__ moe_meta) {
  moe_rep_sm_bn128_impl<32, 3, false>(inter, w2, s2, active_experts, expert_offsets, sorted_orig_slot, expert_out, 0.0f, moe_meta);
}

extern "C" __global__ void __launch_bounds__(256, 2) moe_rep_gu_tma_bm32_bn256_s4_ev(
    const bf16* __restrict__ x,
    const __grid_constant__ CUtensorMap desc_w,
    const __grid_constant__ CUtensorMap desc_s,
    const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_tok_idx,
    bf16* __restrict__ inter,
    float limit,
    int* __restrict__ moe_meta) {
  moe_rep_gu_tma_bn256_impl<32, 3, 4, true>(x, &desc_w, &desc_s, expert_offsets, sorted_tok_idx, inter, limit, moe_meta);
}

extern "C" __global__ void __launch_bounds__(256, 2) moe_rep_gu_tma_bm32_bn256_s4(
    const bf16* __restrict__ x,
    const __grid_constant__ CUtensorMap desc_w,
    const __grid_constant__ CUtensorMap desc_s,
    const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_tok_idx,
    bf16* __restrict__ inter,
    float limit,
    int* __restrict__ moe_meta) {
  moe_rep_gu_tma_bn256_impl<32, 3, 4, false>(x, &desc_w, &desc_s, expert_offsets, sorted_tok_idx, inter, limit, moe_meta);
}

extern "C" __global__ void __launch_bounds__(256, 2) moe_rep_dn_tma_bm32_bn256_ev(
    const __grid_constant__ CUtensorMap desc_a,
    const __grid_constant__ CUtensorMap desc_w,
    const __grid_constant__ CUtensorMap desc_s,
    const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_orig_slot,
    bf16* __restrict__ expert_out,
    int* __restrict__ moe_meta) {
  moe_rep_dn_tma_bn256_impl<32, 3, true>(&desc_a, &desc_w, &desc_s, expert_offsets, sorted_orig_slot, expert_out, moe_meta);
}
