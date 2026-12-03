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
