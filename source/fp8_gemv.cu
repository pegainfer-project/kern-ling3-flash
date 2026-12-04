// SPDX-License-Identifier: Apache-2.0
// Bit-exact SM120/SM121 (GB10) Small-M W8A16 GEMV for FP8 E4M3 weights with
// 128x128 UE8M0 block scales:
//   C[M, N] (bf16) = A[M, K] (bf16) @ (W[N, K] (fp8e4m3) * 2^(S[N/128, K/128] - 127))^T
//
// Guarantees 0 bit diffs vs legacy `fp8_block128_gemv_bf16` across all M = 1..32:
// - Identical lane-to-column partition (`col = lane * 16; col < K; col += 512`),
//   identical ascending `fmaf(wf[i], af[i], dot)` order (i = 0..15), identical
//   `__shfl_down_sync` (16, 8, 4, 2, 1) warp reduction, and exact FP8*UE8M0 unpack
//   (`cvt.rn.bf16x2.e4m3x2` + `mul.rn.bf16x2` verified 0 bit diffs across all finite
//   E4M3 x UE8M0 scales s in {0, 10..246}).
// - Eliminates 2x weight re-read at M=16 and 4x weight re-read at M=32 via single-pass
//   zero-spill kernels (`grid.y = 1`) with `N_PER_WARP = 2` activation reuse (M >= 8),
//   `ld.global.nc.L1::no_allocate.L2::256B` weight streaming, 256-bit `L1::evict_last`
//   activation loads, software-pipelined A/W prefetch, interleaved warp reductions,
//   SMEM-coalesced 16B stores, and Programmatic Dependent Launch (PDL).
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

using bf16 = __nv_bfloat16;
using fp8 = __nv_fp8_e4m3;

namespace {

struct alignas(32) u32x8 {
  uint32_t v[8];
};

__device__ __forceinline__ float decode_ue8m0(uint8_t s) {
  return __uint_as_float(static_cast<uint32_t>(s) << 23);
}

__device__ __forceinline__ uint32_t ue8m0_to_bf16x2(uint8_t s) {
  const uint32_t b = static_cast<uint32_t>(s) << 7;
  return b | (b << 16);
}

__device__ __forceinline__ void pdl_wait() {
#if (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_launch_dependents() {
#if (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ uint4 ld_w_nc256(const void* ptr) {
  uint4 v;
  asm volatile(
      "ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(ptr));
  return v;
}

__device__ __forceinline__ u32x8 ld_x_v8(const void* ptr) {
  u32x8 r;
  asm volatile(
      "ld.global.L1::evict_last.L2::evict_last.v8.b32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
      : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),
        "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
      : "l"(ptr));
  return r;
}

__device__ __forceinline__ uint32_t cvt_e4m3x2_to_bf16x2(uint16_t raw) {
  uint32_t res;
  asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(res) : "h"(raw));
  return res;
}

__device__ __forceinline__ uint32_t mul_bf16x2(uint32_t a, uint32_t b) {
  uint32_t res;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(res) : "r"(a), "r"(b));
  return res;
}

__device__ __forceinline__ void unpack_w_to_f32(
    const uint4& w, uint32_t s_bf2, float (&wf)[16]) {
  const uint32_t words[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint32_t p0 = mul_bf16x2(
        cvt_e4m3x2_to_bf16x2(static_cast<uint16_t>(words[j] & 0xFFFFu)), s_bf2);
    const uint32_t p1 = mul_bf16x2(
        cvt_e4m3x2_to_bf16x2(static_cast<uint16_t>(words[j] >> 16)), s_bf2);
    wf[4 * j + 0] = __uint_as_float(p0 << 16);
    wf[4 * j + 1] = __uint_as_float(p0 & 0xFFFF0000u);
    wf[4 * j + 2] = __uint_as_float(p1 << 16);
    wf[4 * j + 3] = __uint_as_float(p1 & 0xFFFF0000u);
  }
}

__device__ __forceinline__ u32x8 unpack_scale_fp8_v4_to_bf16_v8(
    const uint4& w, uint32_t s_bf2) {
  u32x8 out;
  out.v[0] = mul_bf16x2(cvt_e4m3x2_to_bf16x2(static_cast<uint16_t>(w.x & 0xFFFFu)), s_bf2);
  out.v[1] = mul_bf16x2(cvt_e4m3x2_to_bf16x2(static_cast<uint16_t>(w.x >> 16)), s_bf2);
  out.v[2] = mul_bf16x2(cvt_e4m3x2_to_bf16x2(static_cast<uint16_t>(w.y & 0xFFFFu)), s_bf2);
  out.v[3] = mul_bf16x2(cvt_e4m3x2_to_bf16x2(static_cast<uint16_t>(w.y >> 16)), s_bf2);
  out.v[4] = mul_bf16x2(cvt_e4m3x2_to_bf16x2(static_cast<uint16_t>(w.z & 0xFFFFu)), s_bf2);
  out.v[5] = mul_bf16x2(cvt_e4m3x2_to_bf16x2(static_cast<uint16_t>(w.z >> 16)), s_bf2);
  out.v[6] = mul_bf16x2(cvt_e4m3x2_to_bf16x2(static_cast<uint16_t>(w.w & 0xFFFFu)), s_bf2);
  out.v[7] = mul_bf16x2(cvt_e4m3x2_to_bf16x2(static_cast<uint16_t>(w.w >> 16)), s_bf2);
  return out;
}

__device__ __forceinline__ void mma_m16n8k16_acc(
    float (&d)[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_v8_step(
    float (&acc)[4], const u32x8& x0, const u32x8& x1, const u32x8& w) {
  mma_m16n8k16_acc(acc, x0.v[0], x1.v[0], x0.v[1], x1.v[1], w.v[0], w.v[1]);
  mma_m16n8k16_acc(acc, x0.v[2], x1.v[2], x0.v[3], x1.v[3], w.v[2], w.v[3]);
  mma_m16n8k16_acc(acc, x0.v[4], x1.v[4], x0.v[5], x1.v[5], w.v[4], w.v[5]);
  mma_m16n8k16_acc(acc, x0.v[6], x1.v[6], x0.v[7], x1.v[7], w.v[6], w.v[7]);
}

__device__ __forceinline__ bool is_fp8_mma_aligned(
    const bf16* A, const uint8_t* W, int K) {
  return ((K & 63) == 0)
      && ((reinterpret_cast<uintptr_t>(A) & 31u) == 0u)
      && ((reinterpret_cast<uintptr_t>(W) & 15u) == 0u);
}

__device__ __forceinline__ bool is_fast_aligned(
    const bf16* A, const uint8_t* W, int K) {
  return ((K & 15) == 0)
      && ((reinterpret_cast<uintptr_t>(A) & 31u) == 0u)
      && ((reinterpret_cast<uintptr_t>(W) & 15u) == 0u);
}

// Bit-exact fallback for arbitrary alignment / non-multiple-of-16 K.
// Preserves exact lane*16 + 512*iter order and warp reduction tree.
__device__ __noinline__ void fallback_bitexact_gemv_bf16(
    const bf16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ S,
    bf16* __restrict__ C,
    int M, int N, int K,
    int n_cta_stride) {
  pdl_wait();
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int warps = blockDim.x >> 5;
  const int k_blocks = (K + 127) >> 7;
  const int n_start = blockIdx.x * n_cta_stride + warp;

  for (int n = n_start; n < blockIdx.x * n_cta_stride + n_cta_stride; n += warps) {
    if (n >= N) break;
    const uint8_t* s_row = S + static_cast<int64_t>(n >> 7) * k_blocks;
    const fp8* w_row = reinterpret_cast<const fp8*>(W) + static_cast<int64_t>(n) * K;
    for (int b = 0; b < M; ++b) {
      float dot = 0.0f;
      const bf16* a_row = A + static_cast<int64_t>(b) * K;
      for (int col = lane * 16; col < K; col += 512) {
        const float sc = decode_ue8m0(s_row[col >> 7]);
        const int lim = min(16, K - col);
        for (int i = 0; i < lim; ++i) {
          dot = fmaf(float(w_row[col + i]) * sc, __bfloat162float(a_row[col + i]), dot);
        }
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        dot += __shfl_down_sync(0xffffffffu, dot, off);
      }
      if (lane == 0) {
        C[static_cast<int64_t>(b) * N + n] = __float2bfloat16_rn(dot);
      }
    }
  }
  pdl_launch_dependents();
}

// ---------------------------------------------------------------------------
// Exact M = 1, 2, 4: N_PER_WARP = 1, block = 256 (8 rows/CTA), 0 barriers, 0 spills.
// Grid: [ceil(N / 8), 1, 1], Block: [256, 1, 1].
// ---------------------------------------------------------------------------
template <int M_EXACT>
__device__ __forceinline__ void run_gemv_n1_exact_pdl(
    const bf16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ S,
    bf16* __restrict__ C,
    int M, int N, int K) {
  if (M <= 0 || N <= 0 || K <= 0) {
    pdl_wait();
    pdl_launch_dependents();
    return;
  }
  if (M != M_EXACT || !is_fast_aligned(A, W, K)) {
    fallback_bitexact_gemv_bf16(A, W, S, C, M, N, K, 8);
    return;
  }

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int n = blockIdx.x * 8 + warp;
  if (n >= N) {
    pdl_wait();
    pdl_launch_dependents();
    return;
  }

  const int k_blocks = K >> 7;
  const uint8_t* s_row = S + static_cast<int64_t>(n >> 7) * k_blocks;
  const uint8_t* w_row = W + static_cast<int64_t>(n) * K;
  const int col0 = lane * 16;

  // Prefetch first 512B warp burst of immutable W & S before PDL wait.
  uint4 w_cur = (col0 < K) ? ld_w_nc256(w_row + col0) : make_uint4(0u, 0u, 0u, 0u);
  uint8_t s_cur = (col0 < K) ? __ldg(&s_row[col0 >> 7]) : 0u;
  pdl_wait();

  float acc[M_EXACT];
#pragma unroll
  for (int b = 0; b < M_EXACT; ++b) acc[b] = 0.0f;

  for (int col = col0; col < K; col += 512) {
    u32x8 xv_cur = ld_x_v8(A + col);
    const uint32_t s_bf2 = ue8m0_to_bf16x2(s_cur);

    float wf[16];
    unpack_w_to_f32(w_cur, s_bf2, wf);

    const int col_next = col + 512;
    if (col_next < K) {
      w_cur = ld_w_nc256(w_row + col_next);
      s_cur = __ldg(&s_row[col_next >> 7]);
    }

#pragma unroll
    for (int b = 0; b < M_EXACT; ++b) {
      u32x8 xv_nxt;
      if constexpr (M_EXACT > 1) {
        if (b + 1 < M_EXACT) {
          xv_nxt = ld_x_v8(A + static_cast<int64_t>(b + 1) * K + col);
        }
      }
      float dot = acc[b];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        dot = fmaf(wf[2 * i + 0], __uint_as_float(xv_cur.v[i] << 16), dot);
        dot = fmaf(wf[2 * i + 1], __uint_as_float(xv_cur.v[i] & 0xFFFF0000u), dot);
      }
      acc[b] = dot;
      if constexpr (M_EXACT > 1) {
        if (b + 1 < M_EXACT) xv_cur = xv_nxt;
      }
    }
  }

  pdl_launch_dependents();

  // Interleaved warp reduction across M_EXACT rows.
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
    for (int b = 0; b < M_EXACT; ++b) {
      acc[b] += __shfl_down_sync(0xffffffffu, acc[b], off);
    }
  }
  if (lane == 0) {
#pragma unroll
    for (int b = 0; b < M_EXACT; ++b) {
      C[static_cast<int64_t>(b) * N + n] = __float2bfloat16_rn(acc[b]);
    }
  }
}

// ---------------------------------------------------------------------------
// Exact M = 8, 16, 32: N_PER_WARP = 2, block = 128 (4 warps = 8 rows/CTA),
// pipelined A & late W prefetch, interleaved reduction, SMEM-coalesced uint4 store.
// Grid: [ceil(N / 8), 1, 1], Block: [128, 1, 1].
// ---------------------------------------------------------------------------
template <int M_EXACT, int B_UNROLL, int W_PF_AT>
__device__ __forceinline__ void run_gemv_n2_exact_pdl(
    const bf16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ S,
    bf16* __restrict__ C,
    int M, int N, int K) {
  if (M <= 0 || N <= 0 || K <= 0) {
    pdl_wait();
    pdl_launch_dependents();
    return;
  }
  if (M != M_EXACT || !is_fast_aligned(A, W, K)) {
    fallback_bitexact_gemv_bf16(A, W, S, C, M, N, K, 8);
    return;
  }

  constexpr int THREADS = 128;
  constexpr int N_PER_WARP = 2;
  constexpr int N_CTA = 8;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int n_cta = blockIdx.x * N_CTA;
  const int n_base = n_cta + warp * N_PER_WARP;
  if (n_cta >= N) {
    pdl_wait();
    pdl_launch_dependents();
    return;
  }

  const int k_blocks = K >> 7;
  const uint8_t* s_row = S + static_cast<int64_t>(n_base >> 7) * k_blocks;
  const int col0 = lane * 16;

  // Prefetch first 512B warp bursts of immutable W & S before PDL wait.
  uint4 w_cur[N_PER_WARP];
  uint8_t s_cur = 0u;
  if (n_base < N && col0 < K) {
    s_cur = __ldg(&s_row[col0 >> 7]);
#pragma unroll
    for (int r = 0; r < N_PER_WARP; ++r) {
      const int nr = n_base + r;
      w_cur[r] = (nr < N) ? ld_w_nc256(W + static_cast<int64_t>(nr) * K + col0)
                          : make_uint4(0u, 0u, 0u, 0u);
    }
  }
  pdl_wait();

  float acc[N_PER_WARP][M_EXACT];
#pragma unroll
  for (int r = 0; r < N_PER_WARP; ++r) {
#pragma unroll
    for (int b = 0; b < M_EXACT; ++b) acc[r][b] = 0.0f;
  }

  if (n_base < N) {
    for (int col = col0; col < K; col += 512) {
      u32x8 xv_cur[B_UNROLL];
#pragma unroll
      for (int u = 0; u < B_UNROLL; ++u) {
        xv_cur[u] = ld_x_v8(A + static_cast<int64_t>(u) * K + col);
      }

      const uint32_t s_bf2 = ue8m0_to_bf16x2(s_cur);
      float wf[N_PER_WARP][16];
#pragma unroll
      for (int r = 0; r < N_PER_WARP; ++r) {
        unpack_w_to_f32(w_cur[r], s_bf2, wf[r]);
      }

      const int col_next = col + 512;
      const bool has_next = (col_next < K);

#pragma unroll
      for (int b = 0; b < M_EXACT; b += B_UNROLL) {
        if (b == W_PF_AT && has_next) {
          s_cur = __ldg(&s_row[col_next >> 7]);
#pragma unroll
          for (int r = 0; r < N_PER_WARP; ++r) {
            const int nr = n_base + r;
            if (nr < N) {
              w_cur[r] = ld_w_nc256(W + static_cast<int64_t>(nr) * K + col_next);
            }
          }
        }
        u32x8 xv_nxt[B_UNROLL];
        if (b + B_UNROLL < M_EXACT) {
#pragma unroll
          for (int u = 0; u < B_UNROLL; ++u) {
            xv_nxt[u] = ld_x_v8(A + static_cast<int64_t>(b + B_UNROLL + u) * K + col);
          }
        }

#pragma unroll
        for (int i = 0; i < 8; ++i) {
          float a0[B_UNROLL], a1[B_UNROLL];
#pragma unroll
          for (int u = 0; u < B_UNROLL; ++u) {
            a0[u] = __uint_as_float(xv_cur[u].v[i] << 16);
            a1[u] = __uint_as_float(xv_cur[u].v[i] & 0xFFFF0000u);
          }
#pragma unroll
          for (int r = 0; r < N_PER_WARP; ++r) {
#pragma unroll
            for (int u = 0; u < B_UNROLL; ++u) {
              acc[r][b + u] = fmaf(wf[r][2 * i + 0], a0[u], acc[r][b + u]);
            }
          }
#pragma unroll
          for (int r = 0; r < N_PER_WARP; ++r) {
#pragma unroll
            for (int u = 0; u < B_UNROLL; ++u) {
              acc[r][b + u] = fmaf(wf[r][2 * i + 1], a1[u], acc[r][b + u]);
            }
          }
        }

        if (b + B_UNROLL < M_EXACT) {
#pragma unroll
          for (int u = 0; u < B_UNROLL; ++u) xv_cur[u] = xv_nxt[u];
        }
      }
    }
  }

  pdl_launch_dependents();

  __shared__ __align__(16) bf16 s_out[M_EXACT][N_CTA];

  constexpr int B_STEP = 4;
#pragma unroll
  for (int b0 = 0; b0 < M_EXACT; b0 += B_STEP) {
    float v[B_STEP][N_PER_WARP];
#pragma unroll
    for (int u = 0; u < B_STEP; ++u) {
#pragma unroll
      for (int r = 0; r < N_PER_WARP; ++r) v[u][r] = acc[r][b0 + u];
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
      for (int u = 0; u < B_STEP; ++u) {
#pragma unroll
        for (int r = 0; r < N_PER_WARP; ++r) {
          v[u][r] += __shfl_down_sync(0xffffffffu, v[u][r], off);
        }
      }
    }
    if (lane == 0 && n_base < N) {
#pragma unroll
      for (int u = 0; u < B_STEP; ++u) {
#pragma unroll
        for (int r = 0; r < N_PER_WARP; ++r) {
          s_out[b0 + u][warp * N_PER_WARP + r] = __float2bfloat16_rn(v[u][r]);
        }
      }
    }
  }

  __syncthreads();

  const bool c_u4_ok = ((N & 7) == 0)
      && ((reinterpret_cast<uintptr_t>(C) & 15u) == 0u)
      && (n_cta + 8 <= N);
  if (c_u4_ok) {
    for (int b = tid; b < M_EXACT; b += THREADS) {
      *reinterpret_cast<uint4*>(C + static_cast<int64_t>(b) * N + n_cta) =
          *reinterpret_cast<const uint4*>(&s_out[b][0]);
    }
  } else {
    const int n_rem = min(N_CTA, N - n_cta);
    const int total = M_EXACT * n_rem;
    for (int idx = tid; idx < total; idx += THREADS) {
      const int b = idx / n_rem;
      const int c = idx - b * n_rem;
      C[static_cast<int64_t>(b) * N + n_cta + c] = s_out[b][c];
    }
  }
}

// ---------------------------------------------------------------------------
// Variable M in [M_FIXED+1 .. M_MAX]: single-pass N_PER_WARP=1, block=256.
// Unrolled fixed prefix [0..M_FIXED-1] + bounded tail [M_FIXED..M-1], 0 spills.
// Grid: [ceil(N / 8), 1, 1], Block: [256, 1, 1].
// ---------------------------------------------------------------------------
template <int M_FIXED, int M_MAX>
__device__ __forceinline__ void run_gemv_var_pdl(
    const bf16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ S,
    bf16* __restrict__ C,
    int M, int N, int K) {
  if (M <= 0 || N <= 0 || K <= 0) {
    pdl_wait();
    pdl_launch_dependents();
    return;
  }
  if (M > M_MAX || M < M_FIXED || !is_fast_aligned(A, W, K)) {
    fallback_bitexact_gemv_bf16(A, W, S, C, M, N, K, 8);
    return;
  }

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int n = blockIdx.x * 8 + warp;
  if (n >= N) {
    pdl_wait();
    pdl_launch_dependents();
    return;
  }

  const int k_blocks = K >> 7;
  const uint8_t* s_row = S + static_cast<int64_t>(n >> 7) * k_blocks;
  const uint8_t* w_row = W + static_cast<int64_t>(n) * K;
  const int col0 = lane * 16;

  uint4 w_cur = (col0 < K) ? ld_w_nc256(w_row + col0) : make_uint4(0u, 0u, 0u, 0u);
  uint8_t s_cur = (col0 < K) ? __ldg(&s_row[col0 >> 7]) : 0u;
  pdl_wait();

  float acc[M_MAX];
#pragma unroll
  for (int b = 0; b < M_MAX; ++b) acc[b] = 0.0f;

  for (int col = col0; col < K; col += 512) {
    const uint32_t s_bf2 = ue8m0_to_bf16x2(s_cur);
    float wf[16];
    unpack_w_to_f32(w_cur, s_bf2, wf);

    const int col_next = col + 512;
    if (col_next < K) {
      w_cur = ld_w_nc256(w_row + col_next);
      s_cur = __ldg(&s_row[col_next >> 7]);
    }

    if constexpr (M_FIXED > 0) {
#pragma unroll
      for (int b = 0; b < M_FIXED; ++b) {
        const u32x8 xv = ld_x_v8(A + static_cast<int64_t>(b) * K + col);
        float dot = acc[b];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          dot = fmaf(wf[2 * i + 0], __uint_as_float(xv.v[i] << 16), dot);
          dot = fmaf(wf[2 * i + 1], __uint_as_float(xv.v[i] & 0xFFFF0000u), dot);
        }
        acc[b] = dot;
      }
    }
#pragma unroll
    for (int b = M_FIXED; b < M_MAX; ++b) {
      if (b < M) {
        const u32x8 xv = ld_x_v8(A + static_cast<int64_t>(b) * K + col);
        float dot = acc[b];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          dot = fmaf(wf[2 * i + 0], __uint_as_float(xv.v[i] << 16), dot);
          dot = fmaf(wf[2 * i + 1], __uint_as_float(xv.v[i] & 0xFFFF0000u), dot);
        }
        acc[b] = dot;
      }
    }
  }

  pdl_launch_dependents();

#pragma unroll
  for (int b = 0; b < M_MAX; ++b) {
    if (b < M) {
      float v = acc[b];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
      }
      if (lane == 0) {
        C[static_cast<int64_t>(b) * N + n] = __float2bfloat16_rn(v);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Direct-register W8A16 FP8 block128 UE8M0 MMA kernels for M = 9..64 (PDL).
// WARPS_K = 4 (K_STEP = 256, exact divisor of all model K in 768..6144).
// ---------------------------------------------------------------------------
template <int M_TILES, int N_TILES>
__device__ __forceinline__ void run_fp8_block128_mma_bf16_pdl(
    const bf16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ S,
    bf16* __restrict__ C,
    int M, int N, int K) {
  constexpr int M_CAP = M_TILES * 16;
  constexpr int WARPS_K = 4;
  constexpr int K_STEP = 64 * WARPS_K;
  constexpr int BN = 8 * N_TILES;
  if (M <= 0 || N <= 0 || K <= 0) {
    pdl_wait();
    pdl_launch_dependents();
    return;
  }
  if (!is_fp8_mma_aligned(A, W, K)) {
    fallback_bitexact_gemv_bf16(A, W, S, C, M, N, K, BN);
    return;
  }

  const int num_tiles = (N + BN - 1) / BN;
  if (blockIdx.x >= num_tiles) {
    pdl_wait();
    pdl_launch_dependents();
    return;
  }

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  __shared__ float4 s_red[WARPS_K - 1][M_TILES][32];
  const int k0 = warp * 64;
  const int k_blocks = (K + 127) >> 7;
  const bool c_align4 = ((N & 1) == 0) && ((reinterpret_cast<uintptr_t>(C) & 3u) == 0u);
  bool did_wait = false;

  for (int m_base = 0; m_base < M; m_base += M_CAP) {
    const int m_rem = M - m_base;
    const bf16* a_base = A + static_cast<int64_t>(m_base) * K + t * 16;

    for (int tile = blockIdx.x; tile < num_tiles; tile += gridDim.x) {
      const int n_base = tile * BN;
      const uint8_t* s_row = S + static_cast<int64_t>(n_base >> 7) * k_blocks;
      const uint8_t* w_base[N_TILES];
      bool w_ok[N_TILES];
      uint4 w_cur[N_TILES];
#pragma unroll
      for (int nt = 0; nt < N_TILES; ++nt) {
        const int n_row = n_base + nt * 8 + g;
        w_ok[nt] = (n_row < N);
        w_base[nt] = W + static_cast<int64_t>(n_row) * K + t * 16;
        w_cur[nt] = (w_ok[nt] && k0 < K) ? ld_w_nc256(w_base[nt] + k0)
                                         : make_uint4(0u, 0u, 0u, 0u);
      }
      if (!did_wait) {
        pdl_wait();
        did_wait = true;
      }

      float acc[M_TILES][N_TILES][4];
#pragma unroll
      for (int mt = 0; mt < M_TILES; ++mt) {
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
          acc[mt][nt][0] = 0.0f;
          acc[mt][nt][1] = 0.0f;
          acc[mt][nt][2] = 0.0f;
          acc[mt][nt][3] = 0.0f;
        }
      }

      for (int k = k0; k < K; k += K_STEP) {
        const int k_next = k + K_STEP;
        uint4 w_nxt[N_TILES];
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
          w_nxt[nt] = (w_ok[nt] && k_next < K) ? ld_w_nc256(w_base[nt] + k_next)
                                               : make_uint4(0u, 0u, 0u, 0u);
        }

        const uint32_t s_bf2 = ue8m0_to_bf16x2(__ldg(&s_row[k >> 7]));

        if constexpr (N_TILES == 1) {
          const u32x8 w_bf16 = unpack_scale_fp8_v4_to_bf16_v8(w_cur[0], s_bf2);
#pragma unroll
          for (int mt = 0; mt < M_TILES; ++mt) {
            const int m0 = mt * 16 + g;
            const int m1 = m0 + 8;
            u32x8 x0 = (m0 < m_rem) ? ld_x_v8(a_base + static_cast<int64_t>(m0) * K + k) : u32x8{};
            u32x8 x1 = (m1 < m_rem) ? ld_x_v8(a_base + static_cast<int64_t>(m1) * K + k) : u32x8{};
            mma_v8_step(acc[mt][0], x0, x1, w_bf16);
          }
        } else {
          u32x8 w_bf16[N_TILES];
#pragma unroll
          for (int nt = 0; nt < N_TILES; ++nt) {
            w_bf16[nt] = unpack_scale_fp8_v4_to_bf16_v8(w_cur[nt], s_bf2);
          }
#pragma unroll
          for (int mt = 0; mt < M_TILES; ++mt) {
            const int m0 = mt * 16 + g;
            const int m1 = m0 + 8;
            u32x8 x0 = (m0 < m_rem) ? ld_x_v8(a_base + static_cast<int64_t>(m0) * K + k) : u32x8{};
            u32x8 x1 = (m1 < m_rem) ? ld_x_v8(a_base + static_cast<int64_t>(m1) * K + k) : u32x8{};
#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
              mma_v8_step(acc[mt][nt], x0, x1, w_bf16[nt]);
            }
          }
        }

#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
          w_cur[nt] = w_nxt[nt];
        }
      }

      const bool is_last = (m_base + M_CAP >= M) && (tile + gridDim.x >= num_tiles);

#pragma unroll
      for (int nt = 0; nt < N_TILES; ++nt) {
        if (warp > 0) {
#pragma unroll
          for (int mt = 0; mt < M_TILES; ++mt) {
            s_red[warp - 1][mt][lane] =
                make_float4(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3]);
          }
        }
        __syncthreads();

        if (nt == N_TILES - 1 && is_last) {
          pdl_launch_dependents();
        }

        if (warp == 0) {
          const int col0 = n_base + nt * 8 + 2 * t;
          const int col1 = col0 + 1;
          const bool c0_ok = (col0 < N);
          const bool c1_ok = (col1 < N);
          if (c0_ok) {
#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
#pragma unroll
              for (int w = 0; w < WARPS_K - 1; ++w) {
                const float4 v = s_red[w][mt][lane];
                acc[mt][nt][0] += v.x;
                acc[mt][nt][1] += v.y;
                acc[mt][nt][2] += v.z;
                acc[mt][nt][3] += v.w;
              }
              const int m0 = mt * 16 + g;
              if (m0 < m_rem) {
                bf16* dst = C + static_cast<int64_t>(m_base + m0) * N + col0;
                if (c1_ok && c_align4) {
                  *reinterpret_cast<__nv_bfloat162*>(dst) =
                      __floats2bfloat162_rn(acc[mt][nt][0], acc[mt][nt][1]);
                } else {
                  dst[0] = __float2bfloat16_rn(acc[mt][nt][0]);
                  if (c1_ok) dst[1] = __float2bfloat16_rn(acc[mt][nt][1]);
                }
              }
              const int m1 = m0 + 8;
              if (m1 < m_rem) {
                bf16* dst = C + static_cast<int64_t>(m_base + m1) * N + col0;
                if (c1_ok && c_align4) {
                  *reinterpret_cast<__nv_bfloat162*>(dst) =
                      __floats2bfloat162_rn(acc[mt][nt][2], acc[mt][nt][3]);
                } else {
                  dst[0] = __float2bfloat16_rn(acc[mt][nt][2]);
                  if (c1_ok) dst[1] = __float2bfloat16_rn(acc[mt][nt][3]);
                }
              }
            }
          }
        }
        if (nt + 1 < N_TILES || !is_last) {
          __syncthreads();
        }
      }
    }
  }
}

}  // namespace

// Legacy entry preserved for tests/unit/test_ops.py compatibility.
// Grid: [ceil(N / 8), ceil(M / 8), 1], Block: [256, 1, 1]
extern "C" __global__ void fp8_block128_gemv_bf16(
    const bf16* __restrict__ A,
    const fp8* __restrict__ W,
    const uint8_t* __restrict__ S,
    bf16* __restrict__ C,
    int M, int N, int K) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int n = blockIdx.x * 8 + warp;
  if (n >= N) return;

  const int m0 = blockIdx.y * 8;
  const int m_cnt = min(8, M - m0);
  if (m_cnt <= 0) return;

  const int k_blocks = K >> 7;
  const uint8_t* s_row = S + (long long)(n >> 7) * k_blocks;
  const fp8* w_row = W + (long long)n * K;

  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (int col = lane * 16; col < K; col += 512) {
    const uint4 w_packed = __ldcs(reinterpret_cast<const uint4*>(w_row + col));
    const fp8* w_ptr = reinterpret_cast<const fp8*>(&w_packed);
    const float sc = decode_ue8m0(s_row[col >> 7]);

    float wf[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      wf[i] = float(w_ptr[i]) * sc;
    }

    for (int b = 0; b < m_cnt; ++b) {
      const uint4 a0 = *reinterpret_cast<const uint4*>(A + (long long)(m0 + b) * K + col);
      const uint4 a1 = *reinterpret_cast<const uint4*>(A + (long long)(m0 + b) * K + col + 8);
      const bf16* ap0 = reinterpret_cast<const bf16*>(&a0);
      const bf16* ap1 = reinterpret_cast<const bf16*>(&a1);
      float dot = acc[b];
#pragma unroll
      for (int i = 0; i < 8; ++i) dot = fmaf(wf[i], __bfloat162float(ap0[i]), dot);
#pragma unroll
      for (int i = 0; i < 8; ++i) dot = fmaf(wf[8 + i], __bfloat162float(ap1[i]), dot);
      acc[b] = dot;
    }
  }

#pragma unroll
  for (int b = 0; b < 8; ++b) {
    if (b < m_cnt) {
      float v = acc[b];
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
      }
      if (lane == 0) {
        C[(long long)(m0 + b) * N + n] = __float2bfloat16_rn(v);
      }
    }
  }
}

// Optimized bit-exact SM120/SM121 entries (all single-pass, grid=[ceil(N/8),1,1], PDL):
extern "C" __global__ __launch_bounds__(256, 4) void fp8_block128_gemv_m1_bf16(
    const bf16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ S,
    bf16* __restrict__ C,
    int M, int N, int K) {
  run_gemv_n1_exact_pdl<1>(A, W, S, C, M, N, K);
}

extern "C" __global__ __launch_bounds__(256, 4) void fp8_block128_gemv_m2_bf16(
    const bf16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ S,
    bf16* __restrict__ C,
    int M, int N, int K) {
  run_gemv_n1_exact_pdl<2>(A, W, S, C, M, N, K);
}

extern "C" __global__ __launch_bounds__(256, 4) void fp8_block128_gemv_m4_bf16(
    const bf16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ S,
    bf16* __restrict__ C,
    int M, int N, int K) {
  run_gemv_n1_exact_pdl<4>(A, W, S, C, M, N, K);
}

extern "C" __global__ __launch_bounds__(128, 4) void fp8_block128_gemv_m8_bf16(
    const bf16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ S,
    bf16* __restrict__ C,
    int M, int N, int K) {
  run_gemv_n2_exact_pdl<8, 2, 0>(A, W, S, C, M, N, K);
}

extern "C" __global__ __launch_bounds__(128, 3) void fp8_block128_gemv_m16_bf16(
    const bf16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ S,
    bf16* __restrict__ C,
    int M, int N, int K) {
  run_gemv_n2_exact_pdl<16, 1, 8>(A, W, S, C, M, N, K);
}

extern "C" __global__ __launch_bounds__(128, 3) void fp8_block128_gemv_m32_bf16(
    const bf16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ S,
    bf16* __restrict__ C,
    int M, int N, int K) {
  run_gemv_n2_exact_pdl<32, 1, 24>(A, W, S, C, M, N, K);
}

extern "C" __global__ __launch_bounds__(256, 3) void fp8_block128_gemv_var8_bf16(
    const bf16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ S,
    bf16* __restrict__ C,
    int M, int N, int K) {
  run_gemv_var_pdl<0, 8>(A, W, S, C, M, N, K);
}

extern "C" __global__ __launch_bounds__(256, 3) void fp8_block128_gemv_var16_bf16(
    const bf16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ S,
    bf16* __restrict__ C,
    int M, int N, int K) {
  run_gemv_var_pdl<8, 16>(A, W, S, C, M, N, K);
}

extern "C" __global__ __launch_bounds__(256, 2) void fp8_block128_gemv_var32_bf16(
    const bf16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ S,
    bf16* __restrict__ C,
    int M, int N, int K) {
  run_gemv_var_pdl<16, 32>(A, W, S, C, M, N, K);
}

// Single-pass W8A16 FP8 block128 UE8M0 MMA entries for M = 9..32 (PDL):
extern "C" __global__ __launch_bounds__(128, 8) void fp8_block128_mma_m16_n8_bf16(
    const bf16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ S,
    bf16* __restrict__ C,
    int M, int N, int K) {
  run_fp8_block128_mma_bf16_pdl<1, 1>(A, W, S, C, M, N, K);
}

extern "C" __global__ __launch_bounds__(128, 6) void fp8_block128_mma_m16_n16_bf16(
    const bf16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ S,
    bf16* __restrict__ C,
    int M, int N, int K) {
  run_fp8_block128_mma_bf16_pdl<1, 2>(A, W, S, C, M, N, K);
}

extern "C" __global__ __launch_bounds__(128, 4) void fp8_block128_mma_m32_bf16(
    const bf16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ S,
    bf16* __restrict__ C,
    int M, int N, int K) {
  run_fp8_block128_mma_bf16_pdl<2, 2>(A, W, S, C, M, N, K);
}

extern "C" __global__ __launch_bounds__(128, 6) void fp8_block128_mma_m32_n8_bf16(
    const bf16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ S,
    bf16* __restrict__ C,
    int M, int N, int K) {
  run_fp8_block128_mma_bf16_pdl<2, 1>(A, W, S, C, M, N, K);
}

// ---------------------------------------------------------------------------
// Fused Shared-Expert FP8 Block128 Gate+Up + Optional Bailing V3 Clamped SwiGLU
// for M <= 32 (PDL):
//   W = [W_gate (inter x K); W_up (inter x K)], S = [S_gate; S_up]
//   C[M, inter] (bf16) = SwiGLU(A @ W_gate^T, A @ W_up^T, limit)
//
// Grid = [ceil(inter / 8), 1, 1] (96 CTAs = 2 exact waves on 48 SMs for inter=768).
// Each CTA handles 8 gate rows + 8 up rows (2x input activation reuse) and writes
// [M, inter] BF16 directly, eliminating `shared_gu` HBM traffic and `silu_mul_shared`.
// ---------------------------------------------------------------------------
namespace {

__device__ __forceinline__ bf16 apply_bailing_swiglu_bf16(
    float gate_f, float up_f, float limit) {
  float g = __bfloat162float(__float2bfloat16_rn(gate_f));
  float u = __bfloat162float(__float2bfloat16_rn(up_f));
  g = g / (1.0f + expf(-g));
  if (limit > 0.0f) {
    g = fminf(g, limit);
    u = fmaxf(-limit, fminf(u, limit));
  }
  return __float2bfloat16_rn(g * u);
}

__device__ __noinline__ void fallback_sh_gu_swiglu_bf16(
    const bf16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ S,
    bf16* __restrict__ C,
    int M, int inter, int K, float limit,
    int j_cta_stride) {
  pdl_wait();
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int warps = blockDim.x >> 5;
  const int k_blocks = (K + 127) >> 7;
  const int j_start = blockIdx.x * j_cta_stride + warp;

  for (int j = j_start; j < blockIdx.x * j_cta_stride + j_cta_stride; j += warps) {
    if (j >= inter) break;
    const uint8_t* sg_row = S + static_cast<int64_t>(j >> 7) * k_blocks;
    const uint8_t* su_row = S + static_cast<int64_t>((inter + j) >> 7) * k_blocks;
    const fp8* wg_row = reinterpret_cast<const fp8*>(W) + static_cast<int64_t>(j) * K;
    const fp8* wu_row = reinterpret_cast<const fp8*>(W) + static_cast<int64_t>(inter + j) * K;
    for (int b = 0; b < M; ++b) {
      float dot_g = 0.0f;
      float dot_u = 0.0f;
      const bf16* a_row = A + static_cast<int64_t>(b) * K;
      for (int col = lane * 16; col < K; col += 512) {
        const float sc_g = decode_ue8m0(sg_row[col >> 7]);
        const float sc_u = decode_ue8m0(su_row[col >> 7]);
        const int lim = min(16, K - col);
        for (int i = 0; i < lim; ++i) {
          const float av = __bfloat162float(a_row[col + i]);
          dot_g = fmaf(float(wg_row[col + i]) * sc_g, av, dot_g);
          dot_u = fmaf(float(wu_row[col + i]) * sc_u, av, dot_u);
        }
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        dot_g += __shfl_down_sync(0xffffffffu, dot_g, off);
        dot_u += __shfl_down_sync(0xffffffffu, dot_u, off);
      }
      if (lane == 0) {
        C[static_cast<int64_t>(b) * inter + j] = apply_bailing_swiglu_bf16(dot_g, dot_u, limit);
      }
    }
  }
  pdl_launch_dependents();
}

// Exact M = 1, 2, 4: 4 warps = 4 output cols/CTA (8 W rows/CTA = 2x A reuse, 192 CTAs = 4 waves), 0 spills.
// Grid: [ceil(inter / 4), 1, 1], Block: [128, 1, 1].
template <int M_EXACT>
__device__ __forceinline__ void run_sh_gu_swiglu_exact_pdl(
    const bf16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ S,
    bf16* __restrict__ C,
    int M, int inter, int K, float limit) {
  if (M <= 0 || inter <= 0 || K <= 0) {
    pdl_wait();
    pdl_launch_dependents();
    return;
  }
  if (M != M_EXACT || (inter & 127) != 0 || !is_fast_aligned(A, W, K)) {
    fallback_sh_gu_swiglu_bf16(A, W, S, C, M, inter, K, limit, 4);
    return;
  }

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int j = blockIdx.x * 4 + warp;
  if (j >= inter) {
    pdl_wait();
    pdl_launch_dependents();
    return;
  }

  const int k_blocks = K >> 7;
  const uint8_t* sg_row = S + static_cast<int64_t>(j >> 7) * k_blocks;
  const uint8_t* su_row = S + static_cast<int64_t>((inter + j) >> 7) * k_blocks;
  const uint8_t* wg_row = W + static_cast<int64_t>(j) * K;
  const uint8_t* wu_row = W + static_cast<int64_t>(inter + j) * K;
  const int col0 = lane * 16;

  uint4 wg_cur = (col0 < K) ? ld_w_nc256(wg_row + col0) : make_uint4(0u, 0u, 0u, 0u);
  uint4 wu_cur = (col0 < K) ? ld_w_nc256(wu_row + col0) : make_uint4(0u, 0u, 0u, 0u);
  uint8_t sg_cur = (col0 < K) ? __ldg(&sg_row[col0 >> 7]) : 0u;
  uint8_t su_cur = (col0 < K) ? __ldg(&su_row[col0 >> 7]) : 0u;
  pdl_wait();

  float acc_g[M_EXACT];
  float acc_u[M_EXACT];
#pragma unroll
  for (int b = 0; b < M_EXACT; ++b) {
    acc_g[b] = 0.0f;
    acc_u[b] = 0.0f;
  }

  for (int col = col0; col < K; col += 512) {
    u32x8 xv_cur = ld_x_v8(A + col);
    float wfg[16], wfu[16];
    unpack_w_to_f32(wg_cur, ue8m0_to_bf16x2(sg_cur), wfg);
    unpack_w_to_f32(wu_cur, ue8m0_to_bf16x2(su_cur), wfu);

    const int col_next = col + 512;
    if (col_next < K) {
      wg_cur = ld_w_nc256(wg_row + col_next);
      wu_cur = ld_w_nc256(wu_row + col_next);
      sg_cur = __ldg(&sg_row[col_next >> 7]);
      su_cur = __ldg(&su_row[col_next >> 7]);
    }

#pragma unroll
    for (int b = 0; b < M_EXACT; ++b) {
      u32x8 xv_nxt;
      if constexpr (M_EXACT > 1) {
        if (b + 1 < M_EXACT) {
          xv_nxt = ld_x_v8(A + static_cast<int64_t>(b + 1) * K + col);
        }
      }
      float dg = acc_g[b];
      float du = acc_u[b];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float a0 = __uint_as_float(xv_cur.v[i] << 16);
        const float a1 = __uint_as_float(xv_cur.v[i] & 0xFFFF0000u);
        dg = fmaf(wfg[2 * i + 0], a0, dg);
        du = fmaf(wfu[2 * i + 0], a0, du);
        dg = fmaf(wfg[2 * i + 1], a1, dg);
        du = fmaf(wfu[2 * i + 1], a1, du);
      }
      acc_g[b] = dg;
      acc_u[b] = du;
      if constexpr (M_EXACT > 1) {
        if (b + 1 < M_EXACT) xv_cur = xv_nxt;
      }
    }
  }

  pdl_launch_dependents();

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
    for (int b = 0; b < M_EXACT; ++b) {
      acc_g[b] += __shfl_down_sync(0xffffffffu, acc_g[b], off);
      acc_u[b] += __shfl_down_sync(0xffffffffu, acc_u[b], off);
    }
  }
  if (lane == 0) {
#pragma unroll
    for (int b = 0; b < M_EXACT; ++b) {
      C[static_cast<int64_t>(b) * inter + j] = apply_bailing_swiglu_bf16(acc_g[b], acc_u[b], limit);
    }
  }
}

// Variable M in [1..8] (covers M = 3, 5, 6, 7): 4 warps = 4 output cols/CTA (192 CTAs = 4 waves).
// Grid: [ceil(inter / 4), 1, 1], Block: [128, 1, 1].
__device__ __forceinline__ void run_sh_gu_swiglu_var8_pdl(
    const bf16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ S,
    bf16* __restrict__ C,
    int M, int inter, int K, float limit) {
  if (M <= 0 || inter <= 0 || K <= 0) {
    pdl_wait();
    pdl_launch_dependents();
    return;
  }
  if (M > 8 || (inter & 127) != 0 || !is_fast_aligned(A, W, K)) {
    fallback_sh_gu_swiglu_bf16(A, W, S, C, M, inter, K, limit, 4);
    return;
  }

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int j = blockIdx.x * 4 + warp;
  if (j >= inter) {
    pdl_wait();
    pdl_launch_dependents();
    return;
  }

  const int k_blocks = K >> 7;
  const uint8_t* sg_row = S + static_cast<int64_t>(j >> 7) * k_blocks;
  const uint8_t* su_row = S + static_cast<int64_t>((inter + j) >> 7) * k_blocks;
  const uint8_t* wg_row = W + static_cast<int64_t>(j) * K;
  const uint8_t* wu_row = W + static_cast<int64_t>(inter + j) * K;
  const int col0 = lane * 16;

  uint4 wg_cur = (col0 < K) ? ld_w_nc256(wg_row + col0) : make_uint4(0u, 0u, 0u, 0u);
  uint4 wu_cur = (col0 < K) ? ld_w_nc256(wu_row + col0) : make_uint4(0u, 0u, 0u, 0u);
  uint8_t sg_cur = (col0 < K) ? __ldg(&sg_row[col0 >> 7]) : 0u;
  uint8_t su_cur = (col0 < K) ? __ldg(&su_row[col0 >> 7]) : 0u;
  pdl_wait();

  float acc_g[8];
  float acc_u[8];
#pragma unroll
  for (int b = 0; b < 8; ++b) {
    acc_g[b] = 0.0f;
    acc_u[b] = 0.0f;
  }

  for (int col = col0; col < K; col += 512) {
    float wfg[16], wfu[16];
    unpack_w_to_f32(wg_cur, ue8m0_to_bf16x2(sg_cur), wfg);
    unpack_w_to_f32(wu_cur, ue8m0_to_bf16x2(su_cur), wfu);

    const int col_next = col + 512;
    if (col_next < K) {
      wg_cur = ld_w_nc256(wg_row + col_next);
      wu_cur = ld_w_nc256(wu_row + col_next);
      sg_cur = __ldg(&sg_row[col_next >> 7]);
      su_cur = __ldg(&su_row[col_next >> 7]);
    }

#pragma unroll
    for (int b = 0; b < 8; ++b) {
      if (b < M) {
        const u32x8 xv = ld_x_v8(A + static_cast<int64_t>(b) * K + col);
        float dg = acc_g[b];
        float du = acc_u[b];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float a0 = __uint_as_float(xv.v[i] << 16);
          const float a1 = __uint_as_float(xv.v[i] & 0xFFFF0000u);
          dg = fmaf(wfg[2 * i + 0], a0, dg);
          du = fmaf(wfu[2 * i + 0], a0, du);
          dg = fmaf(wfg[2 * i + 1], a1, dg);
          du = fmaf(wfu[2 * i + 1], a1, du);
        }
        acc_g[b] = dg;
        acc_u[b] = du;
      }
    }
  }

  pdl_launch_dependents();

#pragma unroll
  for (int b = 0; b < 8; ++b) {
    if (b < M) {
      float dg = acc_g[b];
      float du = acc_u[b];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        dg += __shfl_down_sync(0xffffffffu, dg, off);
        du += __shfl_down_sync(0xffffffffu, du, off);
      }
      if (lane == 0) {
        C[static_cast<int64_t>(b) * inter + j] = apply_bailing_swiglu_bf16(dg, du, limit);
      }
    }
  }
}

// W8A16 MMA fused shared-expert gate+up+SwiGLU for M = 9..16 (M_TILES=1) and M = 17..32 (M_TILES=2).
// Grid: [ceil(inter / 8), 1, 1] (96 CTAs for inter=768), Block: [128, 1, 1] (WARPS_K = 4).
template <int M_TILES>
__device__ __forceinline__ void run_sh_gu_swiglu_mma_pdl(
    const bf16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ S,
    bf16* __restrict__ C,
    int M, int inter, int K, float limit) {
  constexpr int M_CAP = M_TILES * 16;
  constexpr int WARPS_K = 4;
  constexpr int K_STEP = 64 * WARPS_K;
  constexpr int BN = 8;
  if (M <= 0 || inter <= 0 || K <= 0) {
    pdl_wait();
    pdl_launch_dependents();
    return;
  }
  if ((inter & 127) != 0 || !is_fp8_mma_aligned(A, W, K)) {
    fallback_sh_gu_swiglu_bf16(A, W, S, C, M, inter, K, limit, BN);
    return;
  }

  const int num_tiles = (inter + BN - 1) / BN;
  if (blockIdx.x >= num_tiles) {
    pdl_wait();
    pdl_launch_dependents();
    return;
  }

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  __shared__ float4 s_red[WARPS_K - 1][M_TILES][2][32];
  const int k0 = warp * 64;
  const int k_blocks = (K + 127) >> 7;
  const bool c_align4 = ((inter & 1) == 0) && ((reinterpret_cast<uintptr_t>(C) & 3u) == 0u);
  bool did_wait = false;

  for (int m_base = 0; m_base < M; m_base += M_CAP) {
    const int m_rem = M - m_base;
    const bf16* a_base = A + static_cast<int64_t>(m_base) * K + t * 16;

    for (int tile = blockIdx.x; tile < num_tiles; tile += gridDim.x) {
      const int j_base = tile * BN;
      const int j_row = j_base + g;
      const bool j_ok = (j_row < inter);
      const uint8_t* sg_row = S + static_cast<int64_t>(j_base >> 7) * k_blocks;
      const uint8_t* su_row = S + static_cast<int64_t>((inter + j_base) >> 7) * k_blocks;
      const uint8_t* wg_base = W + static_cast<int64_t>(j_row) * K + t * 16;
      const uint8_t* wu_base = W + static_cast<int64_t>(inter + j_row) * K + t * 16;

      uint4 wg_cur = (j_ok && k0 < K) ? ld_w_nc256(wg_base + k0) : make_uint4(0u, 0u, 0u, 0u);
      uint4 wu_cur = (j_ok && k0 < K) ? ld_w_nc256(wu_base + k0) : make_uint4(0u, 0u, 0u, 0u);
      if (!did_wait) {
        pdl_wait();
        did_wait = true;
      }

      float acc_g[M_TILES][4];
      float acc_u[M_TILES][4];
#pragma unroll
      for (int mt = 0; mt < M_TILES; ++mt) {
        acc_g[mt][0] = 0.0f; acc_g[mt][1] = 0.0f; acc_g[mt][2] = 0.0f; acc_g[mt][3] = 0.0f;
        acc_u[mt][0] = 0.0f; acc_u[mt][1] = 0.0f; acc_u[mt][2] = 0.0f; acc_u[mt][3] = 0.0f;
      }

      for (int k = k0; k < K; k += K_STEP) {
        const int k_next = k + K_STEP;
        const uint4 wg_nxt = (j_ok && k_next < K) ? ld_w_nc256(wg_base + k_next) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 wu_nxt = (j_ok && k_next < K) ? ld_w_nc256(wu_base + k_next) : make_uint4(0u, 0u, 0u, 0u);

        const uint32_t sg_bf2 = ue8m0_to_bf16x2(__ldg(&sg_row[k >> 7]));
        const uint32_t su_bf2 = ue8m0_to_bf16x2(__ldg(&su_row[k >> 7]));
        const u32x8 wg_bf16 = unpack_scale_fp8_v4_to_bf16_v8(wg_cur, sg_bf2);
        const u32x8 wu_bf16 = unpack_scale_fp8_v4_to_bf16_v8(wu_cur, su_bf2);

#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
          const int m0 = mt * 16 + g;
          const int m1 = m0 + 8;
          const u32x8 x0 = (m0 < m_rem) ? ld_x_v8(a_base + static_cast<int64_t>(m0) * K + k) : u32x8{};
          const u32x8 x1 = (m1 < m_rem) ? ld_x_v8(a_base + static_cast<int64_t>(m1) * K + k) : u32x8{};
          mma_v8_step(acc_g[mt], x0, x1, wg_bf16);
          mma_v8_step(acc_u[mt], x0, x1, wu_bf16);
        }

        wg_cur = wg_nxt;
        wu_cur = wu_nxt;
      }

      const bool is_last = (m_base + M_CAP >= M) && (tile + gridDim.x >= num_tiles);

      if (warp > 0) {
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
          s_red[warp - 1][mt][0][lane] =
              make_float4(acc_g[mt][0], acc_g[mt][1], acc_g[mt][2], acc_g[mt][3]);
          s_red[warp - 1][mt][1][lane] =
              make_float4(acc_u[mt][0], acc_u[mt][1], acc_u[mt][2], acc_u[mt][3]);
        }
      }
      __syncthreads();

      if (is_last) {
        pdl_launch_dependents();
      }

      if (warp == 0) {
        const int col0 = j_base + 2 * t;
        const int col1 = col0 + 1;
        const bool c0_ok = (col0 < inter);
        const bool c1_ok = (col1 < inter);
        if (c0_ok) {
#pragma unroll
          for (int mt = 0; mt < M_TILES; ++mt) {
#pragma unroll
            for (int w = 0; w < WARPS_K - 1; ++w) {
              const float4 vg = s_red[w][mt][0][lane];
              const float4 vu = s_red[w][mt][1][lane];
              acc_g[mt][0] += vg.x; acc_g[mt][1] += vg.y; acc_g[mt][2] += vg.z; acc_g[mt][3] += vg.w;
              acc_u[mt][0] += vu.x; acc_u[mt][1] += vu.y; acc_u[mt][2] += vu.z; acc_u[mt][3] += vu.w;
            }
            const int m0 = mt * 16 + g;
            if (m0 < m_rem) {
              bf16* dst = C + static_cast<int64_t>(m_base + m0) * inter + col0;
              const bf16 y0 = apply_bailing_swiglu_bf16(acc_g[mt][0], acc_u[mt][0], limit);
              if (c1_ok && c_align4) {
                const bf16 y1 = apply_bailing_swiglu_bf16(acc_g[mt][1], acc_u[mt][1], limit);
                *reinterpret_cast<__nv_bfloat162*>(dst) = __halves2bfloat162(y0, y1);
              } else {
                dst[0] = y0;
                if (c1_ok) dst[1] = apply_bailing_swiglu_bf16(acc_g[mt][1], acc_u[mt][1], limit);
              }
            }
            const int m1 = m0 + 8;
            if (m1 < m_rem) {
              bf16* dst = C + static_cast<int64_t>(m_base + m1) * inter + col0;
              const bf16 y2 = apply_bailing_swiglu_bf16(acc_g[mt][2], acc_u[mt][2], limit);
              if (c1_ok && c_align4) {
                const bf16 y3 = apply_bailing_swiglu_bf16(acc_g[mt][3], acc_u[mt][3], limit);
                *reinterpret_cast<__nv_bfloat162*>(dst) = __halves2bfloat162(y2, y3);
              } else {
                dst[0] = y2;
                if (c1_ok) dst[1] = apply_bailing_swiglu_bf16(acc_g[mt][3], acc_u[mt][3], limit);
              }
            }
          }
        }
      }
      if (!is_last) {
        __syncthreads();
      }
    }
  }
}

}  // namespace

extern "C" __global__ __launch_bounds__(128, 4) void fp8_sh_gu_swiglu_m1_bf16(
    const bf16* __restrict__ A, const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
    bf16* __restrict__ C, int M, int inter, int K, float limit) {
  run_sh_gu_swiglu_exact_pdl<1>(A, W, S, C, M, inter, K, limit);
}

extern "C" __global__ __launch_bounds__(128, 4) void fp8_sh_gu_swiglu_m2_bf16(
    const bf16* __restrict__ A, const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
    bf16* __restrict__ C, int M, int inter, int K, float limit) {
  run_sh_gu_swiglu_exact_pdl<2>(A, W, S, C, M, inter, K, limit);
}

extern "C" __global__ __launch_bounds__(128, 4) void fp8_sh_gu_swiglu_m4_bf16(
    const bf16* __restrict__ A, const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
    bf16* __restrict__ C, int M, int inter, int K, float limit) {
  run_sh_gu_swiglu_exact_pdl<4>(A, W, S, C, M, inter, K, limit);
}

extern "C" __global__ __launch_bounds__(128, 4) void fp8_sh_gu_swiglu_var8_bf16(
    const bf16* __restrict__ A, const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
    bf16* __restrict__ C, int M, int inter, int K, float limit) {
  run_sh_gu_swiglu_var8_pdl(A, W, S, C, M, inter, K, limit);
}

// Exact M = 8: 4 warps = 4 output cols/CTA (8 W rows/CTA, grid=[inter/4,1,1]=192 CTAs = 4 waves),
// B_UNROLL=2 activation pipelining + coalesced uint2 store, matching gemv_m8 HBM SOL.
__device__ __forceinline__ void run_sh_gu_swiglu_m8_b128_pdl(
    const bf16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ S,
    bf16* __restrict__ C,
    int M, int inter, int K, float limit) {
  if (M <= 0 || inter <= 0 || K <= 0) {
    pdl_wait();
    pdl_launch_dependents();
    return;
  }
  if (M != 8 || (inter & 127) != 0 || !is_fast_aligned(A, W, K)) {
    // Fallback expects 4 cols per block; delegate per-warp over [blockIdx.x*4 .. +3]
    pdl_wait();
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int j = blockIdx.x * 4 + warp;
    if (j < inter) {
      const int k_blocks = (K + 127) >> 7;
      const uint8_t* sg_row = S + static_cast<int64_t>(j >> 7) * k_blocks;
      const uint8_t* su_row = S + static_cast<int64_t>((inter + j) >> 7) * k_blocks;
      const fp8* wg_row = reinterpret_cast<const fp8*>(W) + static_cast<int64_t>(j) * K;
      const fp8* wu_row = reinterpret_cast<const fp8*>(W) + static_cast<int64_t>(inter + j) * K;
      for (int b = 0; b < M; ++b) {
        float dg = 0.0f, du = 0.0f;
        const bf16* a_row = A + static_cast<int64_t>(b) * K;
        for (int col = lane * 16; col < K; col += 512) {
          const float sc_g = decode_ue8m0(sg_row[col >> 7]);
          const float sc_u = decode_ue8m0(su_row[col >> 7]);
          const int lim = min(16, K - col);
          for (int i = 0; i < lim; ++i) {
            const float av = __bfloat162float(a_row[col + i]);
            dg = fmaf(float(wg_row[col + i]) * sc_g, av, dg);
            du = fmaf(float(wu_row[col + i]) * sc_u, av, du);
          }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          dg += __shfl_down_sync(0xffffffffu, dg, off);
          du += __shfl_down_sync(0xffffffffu, du, off);
        }
        if (lane == 0) C[static_cast<int64_t>(b) * inter + j] = apply_bailing_swiglu_bf16(dg, du, limit);
      }
    }
    pdl_launch_dependents();
    return;
  }

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int j_cta = blockIdx.x * 4;
  const int j = j_cta + warp;
  if (j_cta >= inter) {
    pdl_wait();
    pdl_launch_dependents();
    return;
  }

  const int k_blocks = K >> 7;
  const uint8_t* sg_row = S + static_cast<int64_t>(j >> 7) * k_blocks;
  const uint8_t* su_row = S + static_cast<int64_t>((inter + j) >> 7) * k_blocks;
  const uint8_t* wg_row = W + static_cast<int64_t>(j) * K;
  const uint8_t* wu_row = W + static_cast<int64_t>(inter + j) * K;
  const int col0 = lane * 16;

  uint4 wg_cur = (col0 < K) ? ld_w_nc256(wg_row + col0) : make_uint4(0u, 0u, 0u, 0u);
  uint4 wu_cur = (col0 < K) ? ld_w_nc256(wu_row + col0) : make_uint4(0u, 0u, 0u, 0u);
  uint8_t sg_cur = (col0 < K) ? __ldg(&sg_row[col0 >> 7]) : 0u;
  uint8_t su_cur = (col0 < K) ? __ldg(&su_row[col0 >> 7]) : 0u;
  pdl_wait();

  float acc_g[8], acc_u[8];
#pragma unroll
  for (int b = 0; b < 8; ++b) { acc_g[b] = 0.0f; acc_u[b] = 0.0f; }

  for (int col = col0; col < K; col += 512) {
    u32x8 xv_cur[2];
    xv_cur[0] = ld_x_v8(A + col);
    xv_cur[1] = ld_x_v8(A + static_cast<int64_t>(K) + col);

    float wfg[16], wfu[16];
    unpack_w_to_f32(wg_cur, ue8m0_to_bf16x2(sg_cur), wfg);
    unpack_w_to_f32(wu_cur, ue8m0_to_bf16x2(su_cur), wfu);

    const int col_next = col + 512;
    if (col_next < K) {
      wg_cur = ld_w_nc256(wg_row + col_next);
      wu_cur = ld_w_nc256(wu_row + col_next);
      sg_cur = __ldg(&sg_row[col_next >> 7]);
      su_cur = __ldg(&su_row[col_next >> 7]);
    }

#pragma unroll
    for (int b = 0; b < 8; b += 2) {
      u32x8 xv_nxt[2];
      if (b + 2 < 8) {
        xv_nxt[0] = ld_x_v8(A + static_cast<int64_t>(b + 2) * K + col);
        xv_nxt[1] = ld_x_v8(A + static_cast<int64_t>(b + 3) * K + col);
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float a00 = __uint_as_float(xv_cur[0].v[i] << 16);
        const float a01 = __uint_as_float(xv_cur[1].v[i] << 16);
        const float a10 = __uint_as_float(xv_cur[0].v[i] & 0xFFFF0000u);
        const float a11 = __uint_as_float(xv_cur[1].v[i] & 0xFFFF0000u);
        acc_g[b + 0] = fmaf(wfg[2 * i + 0], a00, acc_g[b + 0]);
        acc_g[b + 1] = fmaf(wfg[2 * i + 0], a01, acc_g[b + 1]);
        acc_u[b + 0] = fmaf(wfu[2 * i + 0], a00, acc_u[b + 0]);
        acc_u[b + 1] = fmaf(wfu[2 * i + 0], a01, acc_u[b + 1]);
        acc_g[b + 0] = fmaf(wfg[2 * i + 1], a10, acc_g[b + 0]);
        acc_g[b + 1] = fmaf(wfg[2 * i + 1], a11, acc_g[b + 1]);
        acc_u[b + 0] = fmaf(wfu[2 * i + 1], a10, acc_u[b + 0]);
        acc_u[b + 1] = fmaf(wfu[2 * i + 1], a11, acc_u[b + 1]);
      }
      if (b + 2 < 8) {
        xv_cur[0] = xv_nxt[0];
        xv_cur[1] = xv_nxt[1];
      }
    }
  }

  pdl_launch_dependents();

  __shared__ __align__(8) bf16 s_out[8][4];
#pragma unroll
  for (int b0 = 0; b0 < 8; b0 += 4) {
    float vg[4], vu[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) { vg[u] = acc_g[b0 + u]; vu[u] = acc_u[b0 + u]; }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        vg[u] += __shfl_down_sync(0xffffffffu, vg[u], off);
        vu[u] += __shfl_down_sync(0xffffffffu, vu[u], off);
      }
    }
    if (lane == 0) {
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        s_out[b0 + u][warp] = apply_bailing_swiglu_bf16(vg[u], vu[u], limit);
      }
    }
  }
  __syncthreads();
  if (tid < 8) {
    *reinterpret_cast<uint2*>(C + static_cast<int64_t>(tid) * inter + j_cta) =
        *reinterpret_cast<const uint2*>(&s_out[tid][0]);
  }
}

extern "C" __global__ __launch_bounds__(128, 4) void fp8_sh_gu_swiglu_m8_bf16(
    const bf16* __restrict__ A, const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
    bf16* __restrict__ C, int M, int inter, int K, float limit) {
  run_sh_gu_swiglu_m8_b128_pdl(A, W, S, C, M, inter, K, limit);
}

extern "C" __global__ __launch_bounds__(128, 6) void fp8_sh_gu_swiglu_mma_m16_bf16(
    const bf16* __restrict__ A, const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
    bf16* __restrict__ C, int M, int inter, int K, float limit) {
  run_sh_gu_swiglu_mma_pdl<1>(A, W, S, C, M, inter, K, limit);
}

extern "C" __global__ __launch_bounds__(128, 4) void fp8_sh_gu_swiglu_mma_m32_bf16(
    const bf16* __restrict__ A, const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
    bf16* __restrict__ C, int M, int inter, int K, float limit) {
  run_sh_gu_swiglu_mma_pdl<2>(A, W, S, C, M, inter, K, limit);
}
