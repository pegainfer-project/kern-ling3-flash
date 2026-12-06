// SPDX-License-Identifier: Apache-2.0
// SM120/SM121 (GB10) load-time per-row INT8 (i8) quantization and W8A16 INT8->F32
// GEMV/MMA kernels for lm_head (V=157184, K=2560):
//   C[M, N] (f32) = A[M, K] (bf16) @ (W[N, K] (i8) * S[N] (f32))^T
//
// Design:
// - Derive kernel (`lm_head_quant_int8_per_row`): per-row symmetric INT8 (amax / 127.0)
//   + FP32 scale. 7 mantissa bits gives ~8.7x lower MSE than FP8 E4M3 at identical
//   1 B/weight bandwidth (402.4 MB + 0.63 MB scales, net -0.7 GiB VRAM vs BF16).
// - M=1 (`lm_head_int8_m1_f32`): 16 half-warps/CTA (16 rows/tile), 256-bit `v8.b32`
//   streaming W loads (32 int8/lane -> 512B/half-warp -> exact 5 iters for K=2560),
//   cross-row software pipelining, bank-conflict-free padded FP32 `s_a` in SMEM, PDL.
// - M=2..64 (`lm_head_int8_m8/m16/m32/m64_f32`): direct-register W8A16 MMA
//   (`ld.global.nc.L1::no_allocate.L2::256B.v4.u32` + exact int8->bf16x2 unpack +
//   `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`), zero SMEM in K-loop,
//   single HBM pass over W for M<=64 (2-warp-group for M=33..64), float2 FP32 stores, PDL.

#include <cuda_bf16.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>

namespace {

using B = __nv_bfloat16;

struct alignas(32) u32x8 {
  uint32_t v[8];
};

__device__ __forceinline__ u32x8 ld_w_v8(const void* ptr) {
  u32x8 r;
  asm volatile(
      "ld.global.nc.L1::no_allocate.L2::256B.v8.b32 "
      "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
      : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),
        "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
      : "l"(ptr));
  return r;
}

__device__ __forceinline__ uint4 ld_w_i8_v4(const void* ptr) {
  uint4 r;
  asm volatile(
      "ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
      : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
      : "l"(ptr));
  return r;
}

// Coherent global load for mutable activation A (NO .nc).
__device__ __forceinline__ u32x8 ld_x_v8(const void* ptr) {
  u32x8 r;
  asm volatile(
      "ld.global.L1::evict_last.L2::evict_last.v8.b32 "
      "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
      : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),
        "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
      : "l"(ptr));
  return r;
}

__device__ __forceinline__ void pdl_wait() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
}

__device__ __forceinline__ void pdl_launch_dependents() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// Signed int8 [-127..127] is 100% exact in BF16 (7 mantissa bits + sign).
__device__ __forceinline__ uint32_t cvt_s8x2_to_bf16x2(int8_t lo, int8_t hi) {
  const __nv_bfloat162 pair = __floats2bfloat162_rn(
      static_cast<float>(lo), static_cast<float>(hi));
  return *reinterpret_cast<const uint32_t*>(&pair);
}

__device__ __forceinline__ void unpack_s8x4_to_bf16x4(
    uint32_t word, uint32_t& out_lo, uint32_t& out_hi) {
  const int32_t s = static_cast<int32_t>(word);
  out_lo = cvt_s8x2_to_bf16x2(static_cast<int8_t>(s), static_cast<int8_t>(s >> 8));
  out_hi = cvt_s8x2_to_bf16x2(static_cast<int8_t>(s >> 16), static_cast<int8_t>(s >> 24));
}

__device__ __forceinline__ u32x8 unpack_i8_v4_to_bf16_v8(const uint4& w) {
  u32x8 out;
  unpack_s8x4_to_bf16x4(w.x, out.v[0], out.v[1]);
  unpack_s8x4_to_bf16x4(w.y, out.v[2], out.v[3]);
  unpack_s8x4_to_bf16x4(w.z, out.v[4], out.v[5]);
  unpack_s8x4_to_bf16x4(w.w, out.v[6], out.v[7]);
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

__device__ __forceinline__ bool is_i8_v4_aligned(const B* A, const int8_t* W, int K) {
  return ((K & 63) == 0)
      && ((reinterpret_cast<uintptr_t>(A) & 31u) == 0u)
      && ((reinterpret_cast<uintptr_t>(W) & 15u) == 0u);
}

__device__ __noinline__ void fallback_gemm_w8a16_i8_f32(
    const B* __restrict__ A,
    const int8_t* __restrict__ W,
    const float* __restrict__ S,
    float* __restrict__ C,
    int M, int N, int K) {
  pdl_wait();
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  for (int n = tid; n < N; n += stride) {
    const int8_t* w_row = W + static_cast<int64_t>(n) * K;
    const float s = S[n];
    for (int m = 0; m < M; ++m) {
      const B* a_row = A + static_cast<int64_t>(m) * K;
      float acc = 0.0f;
      for (int k = 0; k < K; ++k) {
        acc = fmaf(__bfloat162float(a_row[k]), static_cast<float>(w_row[k]), acc);
      }
      C[static_cast<int64_t>(m) * N + n] = acc * s;
    }
  }
  pdl_launch_dependents();
}

// ---------------------------------------------------------------------------
// M = 1 specialized 256-bit W8A16 INT8 -> FP32 GEMV with bank-conflict-free
// SMEM activation cache + cross-row W software pipelining + PDL.
// 16 half-warps per CTA (16 rows/tile), 16 lanes/row * 32 int8/lane = 512/iter.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void fma_i8_word(float& acc, uint32_t word, const float4& av) {
  const int32_t s = static_cast<int32_t>(word);
  acc = fmaf(static_cast<float>(static_cast<int8_t>(s)), av.x, acc);
  acc = fmaf(static_cast<float>(static_cast<int8_t>(s >> 8)), av.y, acc);
  acc = fmaf(static_cast<float>(static_cast<int8_t>(s >> 16)), av.z, acc);
  acc = fmaf(static_cast<float>(static_cast<int8_t>(s >> 24)), av.w, acc);
}

__device__ __forceinline__ void run_w8a16_i8_gemv_m1_f32_pdl(
    const B* __restrict__ A,
    const int8_t* __restrict__ W,
    const float* __restrict__ S,
    float* __restrict__ C,
    int M, int N, int K) {
  constexpr int MAX_K = 3072;
  constexpr int MAX_CHUNKS = MAX_K / 32;  // 96 chunks of 32 floats
  constexpr int CHUNK_STRIDE = 36;        // 32 + 4 pad -> 0 bank conflicts on LDS.128

  if (M <= 0 || N <= 0 || K <= 0) {
    pdl_wait();
    pdl_launch_dependents();
    return;
  }
  const bool fast_ok = (M == 1)
      && (K <= MAX_K)
      && ((K & 511) == 0)
      && ((reinterpret_cast<uintptr_t>(A) & 15u) == 0u)
      && ((reinterpret_cast<uintptr_t>(W) & 31u) == 0u);
  if (!fast_ok) {
    fallback_gemm_w8a16_i8_f32(A, W, S, C, M, N, K);
    return;
  }

  const int tid = threadIdx.x;
  const int hw = tid >> 4;       // 0..15
  const int lane16 = tid & 15;   // 0..15
  const uint32_t hw_mask = (hw & 1) ? 0xFFFF0000u : 0x0000FFFFu;
  const int hw0 = blockIdx.x * 16 + hw;
  const int total_hw = gridDim.x * 16;
  const int k0 = lane16 * 32;
  const int k_iters = K >> 9;    // K / 512

  // Prefetch first immutable W chunk before waiting on predecessor!
  u32x8 w_cur = {};
  if (hw0 < N) {
    w_cur = ld_w_v8(W + static_cast<int64_t>(hw0) * K + k0);
  }

  pdl_wait();

  // Stage A[0..K-1] as FP32 into padded SMEM once per CTA (13.5 KiB).
  __shared__ alignas(16) float s_a[MAX_CHUNKS * CHUNK_STRIDE];
  const uint4* a4 = reinterpret_cast<const uint4*>(A);
  const int n_vec8 = K >> 3;
  for (int i = tid; i < n_vec8; i += 256) {
    const uint4 v = a4[i];
    const int elem = i << 3;
    const int chunk = elem >> 5;
    const int off = elem & 31;
    float* dst = &s_a[chunk * CHUNK_STRIDE + off];
    *reinterpret_cast<float4*>(dst) = make_float4(
        __uint_as_float(v.x << 16),
        __uint_as_float(v.x & 0xFFFF0000u),
        __uint_as_float(v.y << 16),
        __uint_as_float(v.y & 0xFFFF0000u));
    *reinterpret_cast<float4*>(dst + 4) = make_float4(
        __uint_as_float(v.z << 16),
        __uint_as_float(v.z & 0xFFFF0000u),
        __uint_as_float(v.w << 16),
        __uint_as_float(v.w & 0xFFFF0000u));
  }
  __syncthreads();

  if (hw0 >= N) {
    pdl_launch_dependents();
    return;
  }

  for (int row = hw0; row < N; row += total_hw) {
    const int8_t* w_row = W + static_cast<int64_t>(row) * K + k0;
    const int next_row = row + total_hw;
    const bool has_next_row = (next_row < N);
    float acc = 0.0f;

    for (int it = 0; it < k_iters; ++it) {
      const int k_next = (it + 1) << 9;
      u32x8 w_nxt = {};
      if (it + 1 < k_iters) {
        w_nxt = ld_w_v8(w_row + k_next);
      } else if (has_next_row) {
        w_nxt = ld_w_v8(W + static_cast<int64_t>(next_row) * K + k0);
      }

      const float4* sa_ptr = reinterpret_cast<const float4*>(
          &s_a[(it * 16 + lane16) * CHUNK_STRIDE]);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        fma_i8_word(acc, w_cur.v[i], sa_ptr[i]);
      }
      w_cur = w_nxt;
    }

    if (!has_next_row) {
      pdl_launch_dependents();
    }

#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
      acc += __shfl_xor_sync(hw_mask, acc, off, 16);
    }
    if (lane16 == 0) {
      C[row] = acc * __ldg(&S[row]);
    }
  }
}

// ---------------------------------------------------------------------------
// Direct-register W8A16 INT8 -> FP32 MMA kernel for M <= 32 (WARPS_K = 8).
// ---------------------------------------------------------------------------
template <int M_TILES, bool M_LE_8, int N_TILES, bool PREFETCH = true>
__device__ __forceinline__ void run_w8a16_i8_mma_f32_pdl(
    const B* __restrict__ A,
    const int8_t* __restrict__ W,
    const float* __restrict__ S,
    float* __restrict__ C,
    int M, int N, int K) {
  constexpr int M_CAP = M_LE_8 ? 8 : (M_TILES * 16);
  if (M <= 0 || N <= 0 || K <= 0) {
    pdl_wait();
    pdl_launch_dependents();
    return;
  }
  if (!is_i8_v4_aligned(A, W, K)) {
    fallback_gemm_w8a16_i8_f32(A, W, S, C, M, N, K);
    return;
  }

  constexpr int WARPS_K = 8;
  constexpr int K_STEP = 64 * WARPS_K;  // 512 elements/iter (2560 = 5 * 512 exact!)
  constexpr int BN = 8 * N_TILES;
  const int num_tiles = (N + BN - 1) / BN;
  if (blockIdx.x >= num_tiles) {
    pdl_wait();
    pdl_launch_dependents();
    return;
  }

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;  // 0..7
  const int t = lane & 3;   // 0..3

  __shared__ float4 s_red[WARPS_K - 1][M_TILES][32];
  const int k0 = warp * 64;
  const bool c_align8 = ((N & 1) == 0) && ((reinterpret_cast<uintptr_t>(C) & 7u) == 0u);
  bool did_wait = false;

  for (int m_base = 0; m_base < M; m_base += M_CAP) {
    const int m_rem = M - m_base;
    const B* a_base = A + static_cast<int64_t>(m_base) * K + t * 16;

    for (int tile = blockIdx.x; tile < num_tiles; tile += gridDim.x) {
      const int n_base = tile * BN;
      const int8_t* w_base[N_TILES];
      bool w_ok[N_TILES];
      uint4 w_cur[N_TILES];
#pragma unroll
      for (int nt = 0; nt < N_TILES; ++nt) {
        const int n_row = n_base + nt * 8 + g;
        w_ok[nt] = (n_row < N);
        w_base[nt] = W + static_cast<int64_t>(n_row) * K + t * 16;
        w_cur[nt] = (w_ok[nt] && k0 < K) ? ld_w_i8_v4(w_base[nt] + k0) : make_uint4(0u, 0u, 0u, 0u);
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
        uint4 w_nxt[N_TILES];
        if constexpr (PREFETCH) {
          const int k_next = k + K_STEP;
#pragma unroll
          for (int nt = 0; nt < N_TILES; ++nt) {
            w_nxt[nt] = (w_ok[nt] && k_next < K) ? ld_w_i8_v4(w_base[nt] + k_next) : make_uint4(0u, 0u, 0u, 0u);
          }
        } else if (k > k0) {
#pragma unroll
          for (int nt = 0; nt < N_TILES; ++nt) {
            w_cur[nt] = w_ok[nt] ? ld_w_i8_v4(w_base[nt] + k) : make_uint4(0u, 0u, 0u, 0u);
          }
        }

        if constexpr (N_TILES == 1) {
          const u32x8 w_bf16 = unpack_i8_v4_to_bf16_v8(w_cur[0]);
#pragma unroll
          for (int mt = 0; mt < M_TILES; ++mt) {
            const int m0 = mt * 16 + g;
            u32x8 x0 = (m0 < m_rem) ? ld_x_v8(a_base + static_cast<int64_t>(m0) * K + k) : u32x8{};
            u32x8 x1 = {};
            if constexpr (!M_LE_8) {
              const int m1 = m0 + 8;
              if (m1 < m_rem) x1 = ld_x_v8(a_base + static_cast<int64_t>(m1) * K + k);
            }
            mma_v8_step(acc[mt][0], x0, x1, w_bf16);
          }
        } else {
#pragma unroll
          for (int mt = 0; mt < M_TILES; ++mt) {
            const int m0 = mt * 16 + g;
            u32x8 x0 = (m0 < m_rem) ? ld_x_v8(a_base + static_cast<int64_t>(m0) * K + k) : u32x8{};
            u32x8 x1 = {};
            if constexpr (!M_LE_8) {
              const int m1 = m0 + 8;
              if (m1 < m_rem) x1 = ld_x_v8(a_base + static_cast<int64_t>(m1) * K + k);
            }
#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
              const u32x8 w_bf16 = unpack_i8_v4_to_bf16_v8(w_cur[nt]);
              mma_v8_step(acc[mt][nt], x0, x1, w_bf16);
            }
          }
        }

        if constexpr (PREFETCH) {
#pragma unroll
          for (int nt = 0; nt < N_TILES; ++nt) {
            w_cur[nt] = w_nxt[nt];
          }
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
            const float s0 = __ldg(&S[col0]);
            const float s1 = c1_ok ? __ldg(&S[col1]) : 0.0f;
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
                const float v0 = acc[mt][nt][0] * s0;
                const float v1 = acc[mt][nt][1] * s1;
                float* dst = C + static_cast<int64_t>(m_base + m0) * N + col0;
                if (c1_ok && c_align8) {
                  *reinterpret_cast<float2*>(dst) = make_float2(v0, v1);
                } else {
                  dst[0] = v0;
                  if (c1_ok) dst[1] = v1;
                }
              }
              if constexpr (!M_LE_8) {
                const int m1 = m0 + 8;
                if (m1 < m_rem) {
                  const float v2 = acc[mt][nt][2] * s0;
                  const float v3 = acc[mt][nt][3] * s1;
                  float* dst = C + static_cast<int64_t>(m_base + m1) * N + col0;
                  if (c1_ok && c_align8) {
                    *reinterpret_cast<float2*>(dst) = make_float2(v2, v3);
                  } else {
                    dst[0] = v2;
                    if (c1_ok) dst[1] = v3;
                  }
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

// ---------------------------------------------------------------------------
// 2-warp-group M <= 64 W8A16 INT8 -> FP32 MMA: warps 0..3 own m=[0..31],
// warps 4..7 own m=[32..63], WARPS_K=4 -> K_STEP=256 (2560 = 10 * 256 exact!).
// ---------------------------------------------------------------------------
template <int N_TILES>
__device__ __forceinline__ void run_w8a16_i8_mma_m64_2wg_f32_pdl(
    const B* __restrict__ A,
    const int8_t* __restrict__ W,
    const float* __restrict__ S,
    float* __restrict__ C,
    int M, int N, int K) {
  constexpr int M_CAP = 64;
  constexpr int M_TILES_WG = 2;
  if (M <= 0 || N <= 0 || K <= 0) {
    pdl_wait();
    pdl_launch_dependents();
    return;
  }
  if (!is_i8_v4_aligned(A, W, K)) {
    fallback_gemm_w8a16_i8_f32(A, W, S, C, M, N, K);
    return;
  }

  constexpr int WARPS_K = 4;
  constexpr int K_STEP = 64 * WARPS_K;  // 256 elements/iter
  constexpr int BN = 8 * N_TILES;
  const int num_tiles = (N + BN - 1) / BN;
  if (blockIdx.x >= num_tiles) {
    pdl_wait();
    pdl_launch_dependents();
    return;
  }

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int wg = warp >> 2;   // 0 or 1
  const int kw = warp & 3;    // 0..3
  const int lane = tid & 31;
  const int g = lane >> 2;    // 0..7
  const int t = lane & 3;     // 0..3

  __shared__ float4 s_red[2][WARPS_K - 1][M_TILES_WG][32];
  const int k0 = kw * 64;
  const bool c_align8 = ((N & 1) == 0) && ((reinterpret_cast<uintptr_t>(C) & 7u) == 0u);
  bool did_wait = false;

  for (int m_base = 0; m_base < M; m_base += M_CAP) {
    const int wg_m_base = m_base + wg * 32;
    const int m_rem = M - wg_m_base;
    const B* a_base = A + static_cast<int64_t>(wg_m_base) * K + t * 16;

    for (int tile = blockIdx.x; tile < num_tiles; tile += gridDim.x) {
      const int n_base = tile * BN;
      const int8_t* w_base[N_TILES];
      bool w_ok[N_TILES];
      uint4 w_cur[N_TILES];
#pragma unroll
      for (int nt = 0; nt < N_TILES; ++nt) {
        const int n_row = n_base + nt * 8 + g;
        w_ok[nt] = (n_row < N);
        w_base[nt] = W + static_cast<int64_t>(n_row) * K + t * 16;
        w_cur[nt] = (w_ok[nt] && k0 < K) ? ld_w_i8_v4(w_base[nt] + k0) : make_uint4(0u, 0u, 0u, 0u);
      }
      if (!did_wait) {
        pdl_wait();
        did_wait = true;
      }

      float acc[M_TILES_WG][N_TILES][4];
#pragma unroll
      for (int mt = 0; mt < M_TILES_WG; ++mt) {
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
          acc[mt][nt][0] = 0.0f;
          acc[mt][nt][1] = 0.0f;
          acc[mt][nt][2] = 0.0f;
          acc[mt][nt][3] = 0.0f;
        }
      }

      if (m_rem > 0) {
        for (int k = k0; k < K; k += K_STEP) {
          const int k_next = k + K_STEP;
          uint4 w_nxt[N_TILES];
#pragma unroll
          for (int nt = 0; nt < N_TILES; ++nt) {
            w_nxt[nt] = (w_ok[nt] && k_next < K) ? ld_w_i8_v4(w_base[nt] + k_next) : make_uint4(0u, 0u, 0u, 0u);
          }

#pragma unroll
          for (int mt = 0; mt < M_TILES_WG; ++mt) {
            const int m0 = mt * 16 + g;
            const int m1 = m0 + 8;
            u32x8 x0 = (m0 < m_rem) ? ld_x_v8(a_base + static_cast<int64_t>(m0) * K + k) : u32x8{};
            u32x8 x1 = (m1 < m_rem) ? ld_x_v8(a_base + static_cast<int64_t>(m1) * K + k) : u32x8{};
#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
              mma_v8_step(acc[mt][nt], x0, x1, unpack_i8_v4_to_bf16_v8(w_cur[nt]));
            }
          }
#pragma unroll
          for (int nt = 0; nt < N_TILES; ++nt) {
            w_cur[nt] = w_nxt[nt];
          }
        }
      }

      const bool is_last = (m_base + M_CAP >= M) && (tile + gridDim.x >= num_tiles);

#pragma unroll
      for (int nt = 0; nt < N_TILES; ++nt) {
        if (kw > 0) {
#pragma unroll
          for (int mt = 0; mt < M_TILES_WG; ++mt) {
            s_red[wg][kw - 1][mt][lane] =
                make_float4(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3]);
          }
        }
        __syncthreads();

        if (nt == N_TILES - 1 && is_last) {
          pdl_launch_dependents();
        }

        if (kw == 0 && m_rem > 0) {
          const int col0 = n_base + nt * 8 + 2 * t;
          const int col1 = col0 + 1;
          const bool c0_ok = (col0 < N);
          const bool c1_ok = (col1 < N);
          if (c0_ok) {
            const float s0 = __ldg(&S[col0]);
            const float s1 = c1_ok ? __ldg(&S[col1]) : 0.0f;
#pragma unroll
            for (int mt = 0; mt < M_TILES_WG; ++mt) {
#pragma unroll
              for (int w = 0; w < WARPS_K - 1; ++w) {
                const float4 v = s_red[wg][w][mt][lane];
                acc[mt][nt][0] += v.x;
                acc[mt][nt][1] += v.y;
                acc[mt][nt][2] += v.z;
                acc[mt][nt][3] += v.w;
              }
              const int m0 = mt * 16 + g;
              if (m0 < m_rem) {
                const float v0 = acc[mt][nt][0] * s0;
                const float v1 = acc[mt][nt][1] * s1;
                float* dst = C + static_cast<int64_t>(wg_m_base + m0) * N + col0;
                if (c1_ok && c_align8) {
                  *reinterpret_cast<float2*>(dst) = make_float2(v0, v1);
                } else {
                  dst[0] = v0;
                  if (c1_ok) dst[1] = v1;
                }
              }
              const int m1 = m0 + 8;
              if (m1 < m_rem) {
                const float v2 = acc[mt][nt][2] * s0;
                const float v3 = acc[mt][nt][3] * s1;
                float* dst = C + static_cast<int64_t>(wg_m_base + m1) * N + col0;
                if (c1_ok && c_align8) {
                  *reinterpret_cast<float2*>(dst) = make_float2(v2, v3);
                } else {
                  dst[0] = v2;
                  if (c1_ok) dst[1] = v3;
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

// Load-time derive kernel: per-row symmetric INT8 quantization of [V, H] BF16 ->
// out_i8 [V, H] int8 + out_scale [V] FP32.
// Grid: [min(ceil_div(V, 8), 1024), 1, 1], Block: [256, 1, 1] (1 warp/row).
extern "C" __global__ void lm_head_quant_int8_per_row(
    const __nv_bfloat16* __restrict__ lm_head,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scale,
    int V,
    int H) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int stride = gridDim.x * 8;

  for (int row = blockIdx.x * 8 + warp; row < V; row += stride) {
    const __nv_bfloat16* src = lm_head + static_cast<int64_t>(row) * H;
    int8_t* dst = out_i8 + static_cast<int64_t>(row) * H;

    float amax = 0.0f;
    for (int k = lane; k < H; k += 32) {
      const float v = fabsf(__bfloat162float(src[k]));
      if (v > amax) amax = v;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float other = __shfl_xor_sync(0xFFFFFFFFu, amax, off);
      if (other > amax) amax = other;
    }

    const float scale = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
    const float inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (lane == 0) {
      out_scale[row] = scale;
    }

    for (int k = lane; k < H; k += 32) {
      int q = __float2int_rn(__bfloat162float(src[k]) * inv_scale);
      if (q > 127) q = 127;
      if (q < -127) q = -127;
      dst[k] = static_cast<int8_t>(q);
    }
  }
}

extern "C" __global__ __launch_bounds__(256, 4) void lm_head_int8_m1_f32(
    const __nv_bfloat16* __restrict__ A,
    const int8_t* __restrict__ W,
    const float* __restrict__ S,
    float* __restrict__ C,
    int M, int N, int K) {
  run_w8a16_i8_gemv_m1_f32_pdl(A, W, S, C, M, N, K);
}

extern "C" __global__ __launch_bounds__(256, 4) void lm_head_int8_m8_f32(
    const __nv_bfloat16* __restrict__ A,
    const int8_t* __restrict__ W,
    const float* __restrict__ S,
    float* __restrict__ C,
    int M, int N, int K) {
  run_w8a16_i8_mma_f32_pdl<1, true, 2, true>(A, W, S, C, M, N, K);
}

extern "C" __global__ __launch_bounds__(256, 3) void lm_head_int8_m16_f32(
    const __nv_bfloat16* __restrict__ A,
    const int8_t* __restrict__ W,
    const float* __restrict__ S,
    float* __restrict__ C,
    int M, int N, int K) {
  run_w8a16_i8_mma_f32_pdl<1, false, 2, true>(A, W, S, C, M, N, K);
}

extern "C" __global__ __launch_bounds__(256, 2) void lm_head_int8_m32_f32(
    const __nv_bfloat16* __restrict__ A,
    const int8_t* __restrict__ W,
    const float* __restrict__ S,
    float* __restrict__ C,
    int M, int N, int K) {
  run_w8a16_i8_mma_f32_pdl<2, false, 2, true>(A, W, S, C, M, N, K);
}

extern "C" __global__ __launch_bounds__(256, 2) void lm_head_int8_m64_f32(
    const __nv_bfloat16* __restrict__ A,
    const int8_t* __restrict__ W,
    const float* __restrict__ S,
    float* __restrict__ C,
    int M, int N, int K) {
  run_w8a16_i8_mma_m64_2wg_f32_pdl<2>(A, W, S, C, M, N, K);
}

// ===========================================================================
// Group-32 symmetric INT4 ([-7..+7], biased u4 = q + 8, interleaved nibble
// layout) + BF16 scales for MTP draft lm_head (`mtp.draft*.lm_head`).
// 226.34 MB total (1.78x less HBM traffic than INT8) with ZERO target KL.
// ===========================================================================
namespace {

__device__ __forceinline__ uint32_t sub_bf16x2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("sub.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}

__device__ __forceinline__ uint32_t mul_bf16x2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}

// Unpack 8 interleaved biased-u4 weights from `word` into 4 bf16x2 pairs:
// bits [0..3, 16..19] -> (q0, q1), [4..7, 20..23] -> (q2, q3),
//      [8..11, 24..27] -> (q4, q5), [12..15, 28..31] -> (q6, q7).
__device__ __forceinline__ void unpack_i4_word_to_bf16x2x4(
    uint32_t word, uint32_t s_bf2,
    uint32_t& p0, uint32_t& p1, uint32_t& p2, uint32_t& p3) {
  constexpr uint32_t kMask = 0x000F000Fu;
  constexpr uint32_t kBase = 0x43004300u;  // bf16x2(128.0, 128.0)
  constexpr uint32_t kBias = 0x43084308u;  // bf16x2(136.0, 136.0)
  p0 = mul_bf16x2(sub_bf16x2((word & kMask) | kBase, kBias), s_bf2);
  p1 = mul_bf16x2(sub_bf16x2(((word >> 4) & kMask) | kBase, kBias), s_bf2);
  p2 = mul_bf16x2(sub_bf16x2(((word >> 8) & kMask) | kBase, kBias), s_bf2);
  p3 = mul_bf16x2(sub_bf16x2(((word >> 12) & kMask) | kBase, kBias), s_bf2);
}

__device__ __forceinline__ u32x8 unpack_i4_u2_to_bf16_v8(const uint2& w, uint32_t s_bf2) {
  u32x8 out;
  unpack_i4_word_to_bf16x2x4(w.x, s_bf2, out.v[0], out.v[1], out.v[2], out.v[3]);
  unpack_i4_word_to_bf16x2x4(w.y, s_bf2, out.v[4], out.v[5], out.v[6], out.v[7]);
  return out;
}

__device__ __forceinline__ void fma_i4_word_f32(
    float& acc_g, uint32_t word, const float4& av0, const float4& av1) {
  constexpr uint32_t kMask = 0x000F000Fu;
  constexpr uint32_t kBase = 0x43004300u;
  constexpr uint32_t kBias = 0x43084308u;
  const uint32_t p0 = sub_bf16x2((word & kMask) | kBase, kBias);
  const uint32_t p1 = sub_bf16x2(((word >> 4) & kMask) | kBase, kBias);
  const uint32_t p2 = sub_bf16x2(((word >> 8) & kMask) | kBase, kBias);
  const uint32_t p3 = sub_bf16x2(((word >> 12) & kMask) | kBase, kBias);
  acc_g = fmaf(__uint_as_float(p0 << 16), av0.x, acc_g);
  acc_g = fmaf(__uint_as_float(p0 & 0xFFFF0000u), av0.y, acc_g);
  acc_g = fmaf(__uint_as_float(p1 << 16), av0.z, acc_g);
  acc_g = fmaf(__uint_as_float(p1 & 0xFFFF0000u), av0.w, acc_g);
  acc_g = fmaf(__uint_as_float(p2 << 16), av1.x, acc_g);
  acc_g = fmaf(__uint_as_float(p2 & 0xFFFF0000u), av1.y, acc_g);
  acc_g = fmaf(__uint_as_float(p3 << 16), av1.z, acc_g);
  acc_g = fmaf(__uint_as_float(p3 & 0xFFFF0000u), av1.w, acc_g);
}

__device__ __noinline__ void fallback_gemm_w4a16_i4_f32(
    const B* __restrict__ A,
    const uint8_t* __restrict__ W,
    const B* __restrict__ S,
    float* __restrict__ C,
    int M, int N, int K) {
  pdl_wait();
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  const int k_words = K >> 3;
  const int k_groups = K >> 5;
  for (int n = tid; n < N; n += stride) {
    const uint32_t* w_row = reinterpret_cast<const uint32_t*>(W + static_cast<int64_t>(n) * (K >> 1));
    const B* s_row = S + static_cast<int64_t>(n) * k_groups;
    for (int m = 0; m < M; ++m) {
      const B* a_row = A + static_cast<int64_t>(m) * K;
      float acc = 0.0f;
      for (int w = 0; w < k_words; ++w) {
        const uint32_t word = w_row[w];
        const float sc = __bfloat162float(s_row[w >> 2]);
        const int kb = w << 3;
        float gacc = 0.0f;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          const int q0 = static_cast<int>((word >> (p * 4)) & 0xFu) - 8;
          const int q1 = static_cast<int>((word >> (16 + p * 4)) & 0xFu) - 8;
          gacc = fmaf(static_cast<float>(q0), __bfloat162float(a_row[kb + 2 * p]), gacc);
          gacc = fmaf(static_cast<float>(q1), __bfloat162float(a_row[kb + 2 * p + 1]), gacc);
        }
        acc = fmaf(gacc, sc, acc);
      }
      C[static_cast<int64_t>(m) * N + n] = acc;
    }
  }
  pdl_launch_dependents();
}

__device__ __forceinline__ void run_w4a16_i4_gemv_m1_f32_pdl(
    const B* __restrict__ A,
    const uint8_t* __restrict__ W,
    const B* __restrict__ S,
    float* __restrict__ C,
    int M, int N, int K) {
  constexpr int MAX_K = 3072;
  constexpr int MAX_CHUNKS = MAX_K / 32;  // 96 groups of 32 floats
  constexpr int CHUNK_STRIDE = 36;        // 32 + 4 pad -> 0 bank conflicts on LDS.128

  if (M <= 0 || N <= 0 || K <= 0) {
    pdl_wait();
    pdl_launch_dependents();
    return;
  }
  const bool fast_ok = (M == 1)
      && (K <= MAX_K)
      && ((K & 511) == 0)
      && ((reinterpret_cast<uintptr_t>(A) & 15u) == 0u)
      && ((reinterpret_cast<uintptr_t>(W) & 15u) == 0u);
  if (!fast_ok) {
    fallback_gemm_w4a16_i4_f32(A, W, S, C, M, N, K);
    return;
  }

  const int tid = threadIdx.x;
  const int hw = tid >> 4;       // 0..15 (16 rows/tile)
  const int lane16 = tid & 15;   // 0..15 (each lane = 1 group of 32 weights = 16 B!)
  const uint32_t hw_mask = (hw & 1) ? 0xFFFF0000u : 0x0000FFFFu;
  const int hw0 = blockIdx.x * 16 + hw;
  const int total_hw = gridDim.x * 16;
  const int k_half = K >> 1;
  const int k_groups = K >> 5;
  const int k_iters = K >> 9;    // K / 512 (exact 5 for K = 2560)
  const int w_off0 = lane16 * 16;

  // Prefetch first immutable W & S chunk before waiting on predecessor!
  uint4 w_cur = make_uint4(0u, 0u, 0u, 0u);
  uint16_t s_cur = 0u;
  if (hw0 < N) {
    w_cur = ld_w_i8_v4(W + static_cast<int64_t>(hw0) * k_half + w_off0);
    s_cur = __ldg(reinterpret_cast<const uint16_t*>(S + static_cast<int64_t>(hw0) * k_groups + lane16));
  }

  pdl_wait();

  __shared__ alignas(16) float s_a[MAX_CHUNKS * CHUNK_STRIDE];
  const uint4* a4 = reinterpret_cast<const uint4*>(A);
  const int n_vec8 = K >> 3;
  for (int i = tid; i < n_vec8; i += 256) {
    const uint4 v = a4[i];
    const int elem = i << 3;
    const int chunk = elem >> 5;
    const int off = elem & 31;
    float* dst = &s_a[chunk * CHUNK_STRIDE + off];
    *reinterpret_cast<float4*>(dst) = make_float4(
        __uint_as_float(v.x << 16),
        __uint_as_float(v.x & 0xFFFF0000u),
        __uint_as_float(v.y << 16),
        __uint_as_float(v.y & 0xFFFF0000u));
    *reinterpret_cast<float4*>(dst + 4) = make_float4(
        __uint_as_float(v.z << 16),
        __uint_as_float(v.z & 0xFFFF0000u),
        __uint_as_float(v.w << 16),
        __uint_as_float(v.w & 0xFFFF0000u));
  }
  __syncthreads();

  if (hw0 >= N) {
    pdl_launch_dependents();
    return;
  }

  for (int row = hw0; row < N; row += total_hw) {
    const uint8_t* w_row = W + static_cast<int64_t>(row) * k_half + w_off0;
    const uint16_t* s_row = reinterpret_cast<const uint16_t*>(S + static_cast<int64_t>(row) * k_groups);
    const int next_row = row + total_hw;
    const bool has_next_row = (next_row < N);
    float acc = 0.0f;

    for (int it = 0; it < k_iters; ++it) {
      uint4 w_nxt = make_uint4(0u, 0u, 0u, 0u);
      uint16_t s_nxt = 0u;
      if (it + 1 < k_iters) {
        w_nxt = ld_w_i8_v4(w_row + ((it + 1) << 8));
        s_nxt = __ldg(s_row + ((it + 1) << 4) + lane16);
      } else if (has_next_row) {
        w_nxt = ld_w_i8_v4(W + static_cast<int64_t>(next_row) * k_half + w_off0);
        s_nxt = __ldg(reinterpret_cast<const uint16_t*>(S + static_cast<int64_t>(next_row) * k_groups + lane16));
      }

      const float4* sa_ptr = reinterpret_cast<const float4*>(
          &s_a[(it * 16 + lane16) * CHUNK_STRIDE]);
      float acc_g = 0.0f;
      fma_i4_word_f32(acc_g, w_cur.x, sa_ptr[0], sa_ptr[1]);
      fma_i4_word_f32(acc_g, w_cur.y, sa_ptr[2], sa_ptr[3]);
      fma_i4_word_f32(acc_g, w_cur.z, sa_ptr[4], sa_ptr[5]);
      fma_i4_word_f32(acc_g, w_cur.w, sa_ptr[6], sa_ptr[7]);
      acc = fmaf(acc_g, __uint_as_float(static_cast<uint32_t>(s_cur) << 16), acc);

      w_cur = w_nxt;
      s_cur = s_nxt;
    }

    if (!has_next_row) {
      pdl_launch_dependents();
    }

#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
      acc += __shfl_xor_sync(hw_mask, acc, off, 16);
    }
    if (lane16 == 0) {
      C[row] = acc;
    }
  }
}

template <bool M_LE_8, int N_TILES>
__device__ __forceinline__ void run_w4a16_i4_mma_f32_pdl(
    const B* __restrict__ A,
    const uint8_t* __restrict__ W,
    const B* __restrict__ S,
    float* __restrict__ C,
    int M, int N, int K) {
  static_assert(N_TILES == 2, "coalesced 16-half-warp loader assumes N_TILES == 2 (BN == 16)");
  constexpr int M_CAP = M_LE_8 ? 8 : 16;
  if (M <= 0 || N <= 0 || K <= 0) {
    pdl_wait();
    pdl_launch_dependents();
    return;
  }
  const bool fast_ok = ((K & 511) == 0)
      && ((reinterpret_cast<uintptr_t>(A) & 31u) == 0u)
      && ((reinterpret_cast<uintptr_t>(W) & 15u) == 0u);
  if (!fast_ok) {
    fallback_gemm_w4a16_i4_f32(A, W, S, C, M, N, K);
    return;
  }

  constexpr int WARPS_K = 8;
  constexpr int K_STEP = 64 * WARPS_K;  // 512 elements/iter (2560 = 5 * 512 exact!)
  constexpr int BN = 16;
  const int num_tiles = (N + BN - 1) / BN;
  if (blockIdx.x >= num_tiles) {
    pdl_wait();
    pdl_launch_dependents();
    return;
  }

  const int tid = threadIdx.x;
  const int warp = tid >> 5;     // 0..7
  const int lane = tid & 31;     // 0..31
  const int g = lane >> 2;       // 0..7
  const int t = lane & 3;        // 0..3
  const int hw = tid >> 4;       // 0..15 (16 rows = BN)
  const int lane16 = tid & 15;   // 0..15 (16 groups * 32 elems = 512 elems!)

  __shared__ alignas(16) uint32_t s_W[2][16][68];
  __shared__ alignas(16) uint16_t s_S[2][16][18];
  __shared__ float4 s_red[WARPS_K - 1][32];

  const int k0 = warp * 64;
  const int k_half = K >> 1;
  const int k_groups = K >> 5;
  const int k_iters = K >> 9;    // K / 512
  const int t_grp = t >> 1;
  const int w_off0 = lane16 * 16;
  const bool c_align8 = ((N & 1) == 0) && ((reinterpret_cast<uintptr_t>(C) & 7u) == 0u);

  // Prefetch first 256B W burst + 32B S sector of tile 0 BEFORE pdl_wait()!
  const int first_row = blockIdx.x * BN + hw;
  uint4 w_cur = (first_row < N)
      ? ld_w_i8_v4(W + static_cast<int64_t>(first_row) * k_half + w_off0)
      : make_uint4(0u, 0u, 0u, 0u);
  uint16_t s_cur = (first_row < N)
      ? __ldg(reinterpret_cast<const uint16_t*>(S + static_cast<int64_t>(first_row) * k_groups + lane16))
      : 0u;
  pdl_wait();

  for (int m_base = 0; m_base < M; m_base += M_CAP) {
    const int m_rem = M - m_base;
    const B* a_base = A + static_cast<int64_t>(m_base) * K + t * 16;

    for (int tile = blockIdx.x; tile < num_tiles; tile += gridDim.x) {
      const int n_base = tile * BN;
      const int ld_row = n_base + hw;
      const bool ld_ok = (ld_row < N);
      const uint8_t* w_ld_row = W + static_cast<int64_t>(ld_row) * k_half + w_off0;
      const uint16_t* s_ld_row = reinterpret_cast<const uint16_t*>(S + static_cast<int64_t>(ld_row) * k_groups);

      const int next_tile = tile + gridDim.x;
      const bool has_next_tile = (next_tile < num_tiles);
      const bool has_next_m = (m_base + M_CAP < M);
      const int pf_tile = has_next_tile ? next_tile : (has_next_m ? blockIdx.x : -1);
      const int pf_row = (pf_tile >= 0) ? (pf_tile * BN + hw) : N;

      float acc[N_TILES][4];
#pragma unroll
      for (int nt = 0; nt < N_TILES; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
      }

      for (int it = 0; it < k_iters; ++it) {
        const int stg = it & 1;
        *reinterpret_cast<uint4*>(&s_W[stg][hw][lane16 * 4]) = w_cur;
        s_S[stg][hw][lane16] = s_cur;
        __syncthreads();

        // Issue next 256B W + 32B S burst BEFORE MMA compute!
        uint4 w_nxt = make_uint4(0u, 0u, 0u, 0u);
        uint16_t s_nxt = 0u;
        if (it + 1 < k_iters) {
          if (ld_ok) {
            w_nxt = ld_w_i8_v4(w_ld_row + ((it + 1) << 8));
            s_nxt = __ldg(s_ld_row + ((it + 1) << 4) + lane16);
          }
        } else if (pf_row < N) {
          w_nxt = ld_w_i8_v4(W + static_cast<int64_t>(pf_row) * k_half + w_off0);
          s_nxt = __ldg(reinterpret_cast<const uint16_t*>(S + static_cast<int64_t>(pf_row) * k_groups + lane16));
        }

        const int k = it * K_STEP + k0;
        const int m0 = g;
        u32x8 x0 = (m0 < m_rem) ? ld_x_v8(a_base + static_cast<int64_t>(m0) * K + k) : u32x8{};
        u32x8 x1 = {};
        if constexpr (!M_LE_8) {
          const int m1 = m0 + 8;
          if (m1 < m_rem) x1 = ld_x_v8(a_base + static_cast<int64_t>(m1) * K + k);
        }
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
          const int r = nt * 8 + g;
          const uint2 wq = *reinterpret_cast<const uint2*>(&s_W[stg][r][warp * 8 + t * 2]);
          const uint32_t su = static_cast<uint32_t>(s_S[stg][r][warp * 2 + t_grp]);
          const uint32_t s_bf2 = (su << 16) | su;
          const u32x8 w_bf16 = unpack_i4_u2_to_bf16_v8(wq, s_bf2);
          mma_v8_step(acc[nt], x0, x1, w_bf16);
        }

        w_cur = w_nxt;
        s_cur = s_nxt;
      }

      const bool is_last = (!has_next_m) && (!has_next_tile);

#pragma unroll
      for (int nt = 0; nt < N_TILES; ++nt) {
        if (warp > 0) {
          s_red[warp - 1][lane] = make_float4(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]);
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
            for (int w = 0; w < WARPS_K - 1; ++w) {
              const float4 v = s_red[w][lane];
              acc[nt][0] += v.x;
              acc[nt][1] += v.y;
              acc[nt][2] += v.z;
              acc[nt][3] += v.w;
            }
            const int m0 = g;
            if (m0 < m_rem) {
              float* dst = C + static_cast<int64_t>(m_base + m0) * N + col0;
              if (c1_ok && c_align8) {
                *reinterpret_cast<float2*>(dst) = make_float2(acc[nt][0], acc[nt][1]);
              } else {
                dst[0] = acc[nt][0];
                if (c1_ok) dst[1] = acc[nt][1];
              }
            }
            if constexpr (!M_LE_8) {
              const int m1 = m0 + 8;
              if (m1 < m_rem) {
                float* dst = C + static_cast<int64_t>(m_base + m1) * N + col0;
                if (c1_ok && c_align8) {
                  *reinterpret_cast<float2*>(dst) = make_float2(acc[nt][2], acc[nt][3]);
                } else {
                  dst[0] = acc[nt][2];
                  if (c1_ok) dst[1] = acc[nt][3];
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

// Load-time derive kernel: group-32 symmetric INT4 ([-7..+7], biased u4 = q + 8,
// interleaved nibble packing per 8-elem uint32_t word) + BF16 group scales.
// Grid: [min(ceil_div(V, 8), 1024), 1, 1], Block: [256, 1, 1] (1 warp/row).
extern "C" __global__ void lm_head_quant_int4_g32(
    const __nv_bfloat16* __restrict__ lm_head,
    uint8_t* __restrict__ out_i4,
    __nv_bfloat16* __restrict__ out_scale,
    int V,
    int H) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int stride = gridDim.x * 8;
  const int h_groups = H >> 5;
  const int h_words = H >> 3;

  for (int row = blockIdx.x * 8 + warp; row < V; row += stride) {
    const __nv_bfloat16* src = lm_head + static_cast<int64_t>(row) * H;
    uint32_t* dst_w = reinterpret_cast<uint32_t*>(out_i4 + static_cast<int64_t>(row) * (H >> 1));
    __nv_bfloat16* dst_s = out_scale + static_cast<int64_t>(row) * h_groups;

    for (int g = 0; g < h_groups; ++g) {
      const float val = __bfloat162float(src[g * 32 + lane]);
      float amax = fabsf(val);
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const float other = __shfl_xor_sync(0xFFFFFFFFu, amax, off);
        if (other > amax) amax = other;
      }
      const __nv_bfloat16 s_bf = __float2bfloat16_rn((amax > 0.0f) ? (amax / 7.0f) : 1.0f);
      const float s_f = __bfloat162float(s_bf);
      if (lane == 0) {
        dst_s[g] = s_bf;
      }
      int q = (amax > 0.0f && s_f > 0.0f) ? __float2int_rn(__fdiv_rn(val, s_f)) : 0;
      if (q > 7) q = 7;
      if (q < -7) q = -7;
      const uint32_t u = static_cast<uint32_t>(q + 8);

      // Pack 8 lanes into one interleaved uint32_t word:
      // even lanes (0,2,4,6) -> bits [0..3, 4..7, 8..11, 12..15]
      // odd  lanes (1,3,5,7) -> bits [16..19, 20..23, 24..27, 28..31]
      const int lane8 = lane & 7;
      const uint32_t shift = static_cast<uint32_t>((lane8 & 1) * 16 + (lane8 >> 1) * 4);
      uint32_t contrib = u << shift;
#pragma unroll
      for (int off = 4; off > 0; off >>= 1) {
        contrib |= __shfl_xor_sync(0xFFFFFFFFu, contrib, off, 8);
      }
      if (lane8 == 0) {
        const int w_idx = g * 4 + (lane >> 3);
        if (w_idx < h_words) {
          dst_w[w_idx] = contrib;
        }
      }
    }
  }
}

extern "C" __global__ __launch_bounds__(256, 4) void lm_head_int4_m1_f32(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const __nv_bfloat16* __restrict__ S,
    float* __restrict__ C,
    int M, int N, int K) {
  run_w4a16_i4_gemv_m1_f32_pdl(A, W, S, C, M, N, K);
}

extern "C" __global__ __launch_bounds__(256, 3) void lm_head_int4_m8_f32(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const __nv_bfloat16* __restrict__ S,
    float* __restrict__ C,
    int M, int N, int K) {
  run_w4a16_i4_mma_f32_pdl<true, 2>(A, W, S, C, M, N, K);
}

extern "C" __global__ __launch_bounds__(256, 3) void lm_head_int4_m16_f32(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const __nv_bfloat16* __restrict__ S,
    float* __restrict__ C,
    int M, int N, int K) {
  run_w4a16_i4_mma_f32_pdl<false, 2>(A, W, S, C, M, N, K);
}

// ===========================================================================
// Group-128 16-level symmetric INT4 (`2*q - 15` in {-15,-13,...,+13,+15},
// BF16 scales = amax / 15.0) + fused two-stage argmax for MTP draft lm_head.
// 207.48 MB total (vs 226.34 MB group-32 INT4), zero HBM logit writes
// (`mtp_scores` + `argmax_seqs` eliminated), 256-bit pure-read streaming,
// FP32 post-MMA group scaling (zero mul_bf16x2 in K-loop), ZERO target KL.
// ===========================================================================
namespace {

__device__ __forceinline__ bool is_better_argmax(float v, int idx, float bv, int bi) {
  return (v > bv) || (v == bv && idx < bi);
}

// Exact unpack of 8 interleaved 4-bit weights (`q in 0..15`) into 4 bf16x2 pairs
// with values in {-15, -13, -11, -9, -7, -5, -3, -1, +1, +3, +5, +7, +9, +11, +13, +15}.
__device__ __forceinline__ void unpack_i4_16lvl_word_to_bf16x2x4(
    uint32_t word, uint32_t& p0, uint32_t& p1, uint32_t& p2, uint32_t& p3) {
  constexpr uint32_t kMask = 0x001E001Eu;
  constexpr uint32_t kBase = 0x43004300u;  // bf16x2(128.0, 128.0)
  constexpr uint32_t kBias = 0x430F430Fu;  // bf16x2(143.0, 143.0)
  p0 = sub_bf16x2(((word << 1) & kMask)  | kBase, kBias);
  p1 = sub_bf16x2(((word >> 3) & kMask)  | kBase, kBias);
  p2 = sub_bf16x2(((word >> 7) & kMask)  | kBase, kBias);
  p3 = sub_bf16x2(((word >> 11) & kMask) | kBase, kBias);
}

__device__ __forceinline__ u32x8 unpack_i4_16lvl_u2_to_bf16_v8(const uint2& w) {
  u32x8 out;
  unpack_i4_16lvl_word_to_bf16x2x4(w.x, out.v[0], out.v[1], out.v[2], out.v[3]);
  unpack_i4_16lvl_word_to_bf16x2x4(w.y, out.v[4], out.v[5], out.v[6], out.v[7]);
  return out;
}

__device__ __forceinline__ void fma_i4_16lvl_word_f32(
    float& acc_g, uint32_t word, const float4& av0, const float4& av1) {
  uint32_t p0, p1, p2, p3;
  unpack_i4_16lvl_word_to_bf16x2x4(word, p0, p1, p2, p3);
  acc_g = fmaf(__uint_as_float(p0 << 16), av0.x, acc_g);
  acc_g = fmaf(__uint_as_float(p0 & 0xFFFF0000u), av0.y, acc_g);
  acc_g = fmaf(__uint_as_float(p1 << 16), av0.z, acc_g);
  acc_g = fmaf(__uint_as_float(p1 & 0xFFFF0000u), av0.w, acc_g);
  acc_g = fmaf(__uint_as_float(p2 << 16), av1.x, acc_g);
  acc_g = fmaf(__uint_as_float(p2 & 0xFFFF0000u), av1.y, acc_g);
  acc_g = fmaf(__uint_as_float(p3 << 16), av1.z, acc_g);
  acc_g = fmaf(__uint_as_float(p3 & 0xFFFF0000u), av1.w, acc_g);
}

__device__ __noinline__ void fallback_w4a16_g128_argmax_part(
    const B* __restrict__ A,
    const uint8_t* __restrict__ W,
    const B* __restrict__ S,
    float* __restrict__ part_val,
    int* __restrict__ part_idx,
    int M, int N, int K) {
  pdl_wait();
  const int tid = threadIdx.x;
  const int k_words = K >> 3;
  const int k_groups = K >> 7;
  __shared__ float sv[256];
  __shared__ int si[256];

  for (int m = 0; m < M; ++m) {
    const B* a_row = A + static_cast<int64_t>(m) * K;
    float best_v = -__builtin_inff();
    int best_i = INT_MAX;
    for (int n = blockIdx.x * blockDim.x + tid; n < N; n += gridDim.x * blockDim.x) {
      const uint32_t* w_row = reinterpret_cast<const uint32_t*>(W + static_cast<int64_t>(n) * (K >> 1));
      const B* s_row = S + static_cast<int64_t>(n) * k_groups;
      float acc = 0.0f;
      for (int w = 0; w < k_words; ++w) {
        const uint32_t word = w_row[w];
        const float sc = __bfloat162float(s_row[w >> 4]);
        const int kb = w << 3;
        float gacc = 0.0f;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          const int q0 = 2 * static_cast<int>((word >> (p * 4)) & 0xFu) - 15;
          const int q1 = 2 * static_cast<int>((word >> (16 + p * 4)) & 0xFu) - 15;
          gacc = fmaf(static_cast<float>(q0), __bfloat162float(a_row[kb + 2 * p]), gacc);
          gacc = fmaf(static_cast<float>(q1), __bfloat162float(a_row[kb + 2 * p + 1]), gacc);
        }
        acc = fmaf(gacc, sc, acc);
      }
      if (is_better_argmax(acc, n, best_v, best_i)) {
        best_v = acc;
        best_i = n;
      }
    }
    sv[tid] = best_v;
    si[tid] = best_i;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
      if (tid < s) {
        if (is_better_argmax(sv[tid + s], si[tid + s], sv[tid], si[tid])) {
          sv[tid] = sv[tid + s];
          si[tid] = si[tid + s];
        }
      }
      __syncthreads();
    }
    if (tid == 0) {
      part_val[static_cast<int64_t>(m) * gridDim.x + blockIdx.x] = sv[0];
      part_idx[static_cast<int64_t>(m) * gridDim.x + blockIdx.x] = si[0];
    }
    __syncthreads();
  }
  pdl_launch_dependents();
}

// M = 1 pure-read 256-bit (`v8.b32`) streaming group-128 16-level INT4 GEMV +
// fused CTA argmax (32 quarter-warps/CTA, 8 lanes/row * 32B = 256B = 512 elems/iter,
// 0-bank-conflict s_a, zero HBM logit writes, PDL).
__device__ __forceinline__ void run_w4a16_g128_m1_argmax_part_pdl(
    const B* __restrict__ A,
    const uint8_t* __restrict__ W,
    const B* __restrict__ S,
    float* __restrict__ part_val,
    int* __restrict__ part_idx,
    int M, int N, int K) {
  constexpr int MAX_K = 3072;
  constexpr int MAX_CHUNKS_64 = MAX_K / 64;  // 48 chunks of 64 floats
  constexpr int CHUNK_STRIDE = 68;           // 64 + 4 pad -> 0 bank conflicts on LDS.128

  if (M <= 0 || N <= 0 || K <= 0) {
    pdl_wait();
    if (threadIdx.x < M) {
      part_val[static_cast<int64_t>(threadIdx.x) * gridDim.x + blockIdx.x] = -__builtin_inff();
      part_idx[static_cast<int64_t>(threadIdx.x) * gridDim.x + blockIdx.x] = INT_MAX;
    }
    pdl_launch_dependents();
    return;
  }
  const bool fast_ok = (M == 1)
      && (K <= MAX_K)
      && ((K & 511) == 0)
      && ((reinterpret_cast<uintptr_t>(A) & 15u) == 0u)
      && ((reinterpret_cast<uintptr_t>(W) & 31u) == 0u);
  if (!fast_ok) {
    fallback_w4a16_g128_argmax_part(A, W, S, part_val, part_idx, M, N, K);
    return;
  }

  const int tid = threadIdx.x;
  const int qw = tid >> 3;        // 0..31 (32 rows/tile)
  const int lane8 = tid & 7;      // 0..7  (64 weights = 32B v8.b32 per iter!)
  const uint32_t qw_mask = 0xFFu << (tid & 24);
  const int qw0 = blockIdx.x * 32 + qw;
  const int total_qw = gridDim.x * 32;
  const int k_half = K >> 1;
  const int k_groups = K >> 7;
  const int k_iters = K >> 9;     // K / 512 (exact 5 for K = 2560)
  const int w_off0 = lane8 * 32;
  const int s_off0 = lane8 >> 1;  // 0..3 (4 groups of 128 per 512 elems!)

  // Prefetch first 256B W burst + scale BEFORE pdl_wait()!
  u32x8 w_cur = {};
  uint16_t s_cur = 0u;
  if (qw0 < N) {
    w_cur = ld_w_v8(W + static_cast<int64_t>(qw0) * k_half + w_off0);
    s_cur = __ldg(reinterpret_cast<const uint16_t*>(S + static_cast<int64_t>(qw0) * k_groups + s_off0));
  }

  pdl_wait();

  __shared__ alignas(16) float s_a[MAX_CHUNKS_64 * CHUNK_STRIDE];
  __shared__ float s_bv[32];
  __shared__ int s_bi[32];

  const uint4* a4 = reinterpret_cast<const uint4*>(A);
  const int n_vec8 = K >> 3;
  for (int i = tid; i < n_vec8; i += 256) {
    const uint4 v = a4[i];
    const int elem = i << 3;
    const int chunk = elem >> 6;
    const int off = elem & 63;
    float* dst = &s_a[chunk * CHUNK_STRIDE + off];
    *reinterpret_cast<float4*>(dst) = make_float4(
        __uint_as_float(v.x << 16),
        __uint_as_float(v.x & 0xFFFF0000u),
        __uint_as_float(v.y << 16),
        __uint_as_float(v.y & 0xFFFF0000u));
    *reinterpret_cast<float4*>(dst + 4) = make_float4(
        __uint_as_float(v.z << 16),
        __uint_as_float(v.z & 0xFFFF0000u),
        __uint_as_float(v.w << 16),
        __uint_as_float(v.w & 0xFFFF0000u));
  }
  __syncthreads();

  float best_v = -__builtin_inff();
  int best_i = INT_MAX;

  for (int row = qw0; row < N; row += total_qw) {
    const uint8_t* w_row = W + static_cast<int64_t>(row) * k_half + w_off0;
    const uint16_t* s_row = reinterpret_cast<const uint16_t*>(S + static_cast<int64_t>(row) * k_groups);
    const int next_row = row + total_qw;
    const bool has_next_row = (next_row < N);
    float acc = 0.0f;

    for (int it = 0; it < k_iters; ++it) {
      u32x8 w_nxt = {};
      uint16_t s_nxt = 0u;
      if (it + 1 < k_iters) {
        w_nxt = ld_w_v8(w_row + ((it + 1) << 8));
        s_nxt = __ldg(s_row + ((it + 1) << 2) + s_off0);
      } else if (has_next_row) {
        w_nxt = ld_w_v8(W + static_cast<int64_t>(next_row) * k_half + w_off0);
        s_nxt = __ldg(reinterpret_cast<const uint16_t*>(S + static_cast<int64_t>(next_row) * k_groups + s_off0));
      }

      const float4* sa = reinterpret_cast<const float4*>(
          &s_a[(it * 8 + lane8) * CHUNK_STRIDE]);
      float acc_g = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        fma_i4_16lvl_word_f32(acc_g, w_cur.v[i], sa[2 * i], sa[2 * i + 1]);
      }
      acc = fmaf(acc_g, __uint_as_float(static_cast<uint32_t>(s_cur) << 16), acc);

      w_cur = w_nxt;
      s_cur = s_nxt;
    }

#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      acc += __shfl_xor_sync(qw_mask, acc, off, 8);
    }
    if (lane8 == 0) {
      if (is_better_argmax(acc, row, best_v, best_i)) {
        best_v = acc;
        best_i = row;
      }
    }
  }

  if (lane8 == 0) {
    s_bv[qw] = best_v;
    s_bi[qw] = best_i;
  }
  __syncthreads();

  if (tid < 32) {
    float bv = s_bv[tid];
    int bi = s_bi[tid];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
      const int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
      if (is_better_argmax(ov, oi, bv, bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if (tid == 0) {
      part_val[blockIdx.x] = bv;
      part_idx[blockIdx.x] = bi;
    }
  }
  pdl_launch_dependents();
}

// M = 2..16 pure-read group-128 16-level INT4 MMA (`WARPS_K = 8`, `BN = 16`,
// FP32 post-MMA group scaling -> zero mul_bf16x2 in K-loop) + fused register-resident
// CTA argmax (zero HBM logit writes, PDL).
template <bool M_LE_8>
__device__ __forceinline__ void run_w4a16_g128_mma_argmax_part_pdl(
    const B* __restrict__ A,
    const uint8_t* __restrict__ W,
    const B* __restrict__ S,
    float* __restrict__ part_val,
    int* __restrict__ part_idx,
    int M, int N, int K) {
  constexpr int M_CAP = M_LE_8 ? 8 : 16;
  constexpr int WARPS_K = 8;
  constexpr int K_STEP = 64 * WARPS_K;  // 512 elements/iter
  constexpr int N_TILES = 2;
  constexpr int BN = 16;

  if (M <= 0 || N <= 0 || K <= 0) {
    pdl_wait();
    if (threadIdx.x < M) {
      part_val[static_cast<int64_t>(threadIdx.x) * gridDim.x + blockIdx.x] = -__builtin_inff();
      part_idx[static_cast<int64_t>(threadIdx.x) * gridDim.x + blockIdx.x] = INT_MAX;
    }
    pdl_launch_dependents();
    return;
  }
  const bool fast_ok = (M <= M_CAP)
      && ((K & 511) == 0)
      && ((reinterpret_cast<uintptr_t>(A) & 31u) == 0u)
      && ((reinterpret_cast<uintptr_t>(W) & 15u) == 0u);
  if (!fast_ok) {
    fallback_w4a16_g128_argmax_part(A, W, S, part_val, part_idx, M, N, K);
    return;
  }

  const int num_tiles = (N + BN - 1) / BN;
  if (blockIdx.x >= num_tiles) {
    pdl_wait();
    if (threadIdx.x < M) {
      part_val[static_cast<int64_t>(threadIdx.x) * gridDim.x + blockIdx.x] = -__builtin_inff();
      part_idx[static_cast<int64_t>(threadIdx.x) * gridDim.x + blockIdx.x] = INT_MAX;
    }
    pdl_launch_dependents();
    return;
  }

  const int tid = threadIdx.x;
  const int warp = tid >> 5;     // 0..7
  const int lane = tid & 31;     // 0..31
  const int g = lane >> 2;       // 0..7
  const int t = lane & 3;        // 0..3
  const int hw = tid >> 4;       // 0..15 (16 rows = BN)
  const int lane16 = tid & 15;   // 0..15 (16 x 16B = 256B = 512 weights/row)

  __shared__ alignas(16) uint32_t s_W[2][16][68];
  __shared__ alignas(16) uint16_t s_S[2][16][4];
  __shared__ float4 s_red[WARPS_K - 1][32];

  const int k0 = warp * 64;
  const int k_half = K >> 1;
  const int k_groups = K >> 7;
  const int k_iters = K >> 9;
  const int w_off0 = lane16 * 16;
  const int grp_w = warp >> 1;   // 0..3 (which 128-elem group inside the 512-elem iter!)

  // Prefetch first 256B W burst + 4 BF16 scales of tile 0 BEFORE pdl_wait()!
  const int first_row = blockIdx.x * BN + hw;
  uint4 w_cur = (first_row < N)
      ? ld_w_i8_v4(W + static_cast<int64_t>(first_row) * k_half + w_off0)
      : make_uint4(0u, 0u, 0u, 0u);
  uint16_t s_cur = (lane16 < 4 && first_row < N)
      ? __ldg(reinterpret_cast<const uint16_t*>(S + static_cast<int64_t>(first_row) * k_groups + lane16))
      : 0u;
  pdl_wait();

  const B* a_base = A + t * 16;

  float best_v0 = -__builtin_inff();
  int best_i0 = INT_MAX;
  float best_v1 = -__builtin_inff();
  int best_i1 = INT_MAX;

  for (int tile = blockIdx.x; tile < num_tiles; tile += gridDim.x) {
    const int n_base = tile * BN;
    const int ld_row = n_base + hw;
    const bool ld_ok = (ld_row < N);
    const uint8_t* w_ld_row = W + static_cast<int64_t>(ld_row) * k_half + w_off0;
    const uint16_t* s_ld_row = reinterpret_cast<const uint16_t*>(S + static_cast<int64_t>(ld_row) * k_groups);

    const int next_tile = tile + gridDim.x;
    const bool has_next_tile = (next_tile < num_tiles);
    const int pf_row = has_next_tile ? (next_tile * BN + hw) : N;

    float acc[N_TILES][4];
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
      acc[nt][0] = 0.0f;
      acc[nt][1] = 0.0f;
      acc[nt][2] = 0.0f;
      acc[nt][3] = 0.0f;
    }

    for (int it = 0; it < k_iters; ++it) {
      const int stg = it & 1;
      *reinterpret_cast<uint4*>(&s_W[stg][hw][lane16 * 4]) = w_cur;
      if (lane16 < 4) {
        s_S[stg][hw][lane16] = s_cur;
      }
      __syncthreads();

      // Issue next 256B W + scale burst BEFORE MMA compute!
      uint4 w_nxt = make_uint4(0u, 0u, 0u, 0u);
      uint16_t s_nxt = 0u;
      if (it + 1 < k_iters) {
        if (ld_ok) {
          w_nxt = ld_w_i8_v4(w_ld_row + ((it + 1) << 8));
          if (lane16 < 4) {
            s_nxt = __ldg(s_ld_row + ((it + 1) << 2) + lane16);
          }
        }
      } else if (pf_row < N) {
        w_nxt = ld_w_i8_v4(W + static_cast<int64_t>(pf_row) * k_half + w_off0);
        if (lane16 < 4) {
          s_nxt = __ldg(reinterpret_cast<const uint16_t*>(S + static_cast<int64_t>(pf_row) * k_groups + lane16));
        }
      }

      const int k = it * K_STEP + k0;
      const int m0 = g;
      u32x8 x0 = (m0 < M) ? ld_x_v8(a_base + static_cast<int64_t>(m0) * K + k) : u32x8{};
      u32x8 x1 = {};
      if constexpr (!M_LE_8) {
        const int m1 = m0 + 8;
        if (m1 < M) x1 = ld_x_v8(a_base + static_cast<int64_t>(m1) * K + k);
      }
#pragma unroll
      for (int nt = 0; nt < N_TILES; ++nt) {
        const int r = nt * 8 + g;
        const uint2 wq = *reinterpret_cast<const uint2*>(&s_W[stg][r][warp * 8 + t * 2]);
        const u32x8 w_bf16 = unpack_i4_16lvl_u2_to_bf16_v8(wq);
        float it_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        mma_v8_step(it_acc, x0, x1, w_bf16);
        // Output d[0], d[2] belong to W-row (nt*8 + 2*t); d[1], d[3] to W-row (nt*8 + 2*t + 1).
        const int r0 = nt * 8 + 2 * t;
        const float s0 = __uint_as_float(static_cast<uint32_t>(s_S[stg][r0][grp_w]) << 16);
        const float s1 = __uint_as_float(static_cast<uint32_t>(s_S[stg][r0 + 1][grp_w]) << 16);
        acc[nt][0] = fmaf(it_acc[0], s0, acc[nt][0]);
        acc[nt][1] = fmaf(it_acc[1], s1, acc[nt][1]);
        if constexpr (!M_LE_8) {
          acc[nt][2] = fmaf(it_acc[2], s0, acc[nt][2]);
          acc[nt][3] = fmaf(it_acc[3], s1, acc[nt][3]);
        }
      }

      w_cur = w_nxt;
      s_cur = s_nxt;
    }

#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
      if (warp > 0) {
        s_red[warp - 1][lane] = make_float4(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]);
      }
      __syncthreads();

      if (warp == 0) {
        const int col0 = n_base + nt * 8 + 2 * t;
        const int col1 = col0 + 1;
        const bool c0_ok = (col0 < N);
        const bool c1_ok = (col1 < N);
        if (c0_ok) {
#pragma unroll
          for (int w = 0; w < WARPS_K - 1; ++w) {
            const float4 v = s_red[w][lane];
            acc[nt][0] += v.x;
            acc[nt][1] += v.y;
            acc[nt][2] += v.z;
            acc[nt][3] += v.w;
          }
          if (g < M) {
            if (is_better_argmax(acc[nt][0], col0, best_v0, best_i0)) {
              best_v0 = acc[nt][0];
              best_i0 = col0;
            }
            if (c1_ok && is_better_argmax(acc[nt][1], col1, best_v0, best_i0)) {
              best_v0 = acc[nt][1];
              best_i0 = col1;
            }
          }
          if constexpr (!M_LE_8) {
            if (g + 8 < M) {
              if (is_better_argmax(acc[nt][2], col0, best_v1, best_i1)) {
                best_v1 = acc[nt][2];
                best_i1 = col0;
              }
              if (c1_ok && is_better_argmax(acc[nt][3], col1, best_v1, best_i1)) {
                best_v1 = acc[nt][3];
                best_i1 = col1;
              }
            }
          }
        }
      }
      if (nt + 1 < N_TILES || has_next_tile) {
        __syncthreads();
      }
    }
  }

  if (warp == 0) {
#pragma unroll
    for (int off = 2; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v0, off, 4);
      const int oi = __shfl_xor_sync(0xFFFFFFFFu, best_i0, off, 4);
      if (is_better_argmax(ov, oi, best_v0, best_i0)) {
        best_v0 = ov;
        best_i0 = oi;
      }
    }
    if (t == 0 && g < M) {
      part_val[static_cast<int64_t>(g) * gridDim.x + blockIdx.x] = best_v0;
      part_idx[static_cast<int64_t>(g) * gridDim.x + blockIdx.x] = best_i0;
    }
    if constexpr (!M_LE_8) {
#pragma unroll
      for (int off = 2; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v1, off, 4);
        const int oi = __shfl_xor_sync(0xFFFFFFFFu, best_i1, off, 4);
        if (is_better_argmax(ov, oi, best_v1, best_i1)) {
          best_v1 = ov;
          best_i1 = oi;
        }
      }
      if (t == 0 && g + 8 < M) {
        part_val[static_cast<int64_t>(g + 8) * gridDim.x + blockIdx.x] = best_v1;
        part_idx[static_cast<int64_t>(g + 8) * gridDim.x + blockIdx.x] = best_i1;
      }
    }
  }
  pdl_launch_dependents();
}

// ===========================================================================
// Group-128 16-level symmetric INT4 + fused Top-4 + Online Safe-Softmax (T=1)
// for dynamic tree speculative drafting (`M = 1`, `M = 2..8`, `M = 9..16`).
// Reads exact same INT4 weights/scales (0 B extra weight traffic vs argmax),
// stores per-quarter-warp / per-lane Top-4 + (m, l) state in SMEM outside the
// K-loop so inner-loop register pressure & occupancy remain identical to argmax.
// ===========================================================================

__device__ __forceinline__ void top4_insert(
    float (&v)[4], int (&i)[4], float x, int idx) {
  if (idx == INT_MAX || !is_better_argmax(x, idx, v[3], i[3])) return;
  v[3] = x;
  i[3] = idx;
  if (is_better_argmax(v[3], i[3], v[2], i[2])) {
    float tv = v[2]; int ti = i[2]; v[2] = v[3]; i[2] = i[3]; v[3] = tv; i[3] = ti;
    if (is_better_argmax(v[2], i[2], v[1], i[1])) {
      tv = v[1]; ti = i[1]; v[1] = v[2]; i[1] = i[2]; v[2] = tv; i[2] = ti;
      if (is_better_argmax(v[1], i[1], v[0], i[0])) {
        tv = v[0]; ti = i[0]; v[0] = v[1]; i[0] = i[1]; v[1] = tv; i[1] = ti;
      }
    }
  }
}

__device__ __forceinline__ void top4_merge(
    float (&v)[4], int (&i)[4],
    const float (&ov)[4], const int (&oi)[4]) {
  if (oi[0] != INT_MAX && is_better_argmax(ov[0], oi[0], v[3], i[3])) {
    top4_insert(v, i, ov[0], oi[0]);
    if (oi[1] != INT_MAX && is_better_argmax(ov[1], oi[1], v[3], i[3])) {
      top4_insert(v, i, ov[1], oi[1]);
      if (oi[2] != INT_MAX && is_better_argmax(ov[2], oi[2], v[3], i[3])) {
        top4_insert(v, i, ov[2], oi[2]);
        if (oi[3] != INT_MAX && is_better_argmax(ov[3], oi[3], v[3], i[3])) {
          top4_insert(v, i, ov[3], oi[3]);
        }
      }
    }
  }
}

__device__ __forceinline__ void softmax_add(float& m, float& l, float x) {
  if (l == 0.0f) {
    if (x > -__builtin_inff()) {
      m = x;
      l = 1.0f;
    }
    return;
  }
  if (x > m) {
    l = fmaf(l, expf(m - x), 1.0f);
    m = x;
  } else if (x > -__builtin_inff()) {
    l += expf(x - m);
  }
}

__device__ __forceinline__ void softmax_merge(
    float& m, float& l, float om, float ol) {
  if (ol == 0.0f) return;
  if (l == 0.0f) {
    m = om;
    l = ol;
    return;
  }
  if (om > m) {
    l = fmaf(l, expf(m - om), ol);
    m = om;
  } else {
    l = fmaf(ol, expf(om - m), l);
  }
}

__device__ __forceinline__ void store_empty_top4_part(
    float* __restrict__ part_val,
    int* __restrict__ part_idx,
    float* __restrict__ part_max,
    float* __restrict__ part_sum,
    int M) {
  for (int m = threadIdx.x; m < M; m += blockDim.x) {
    const int64_t p_idx = static_cast<int64_t>(m) * gridDim.x + blockIdx.x;
    const int64_t p_idx4 = p_idx * 4;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      part_val[p_idx4 + k] = -__builtin_inff();
      part_idx[p_idx4 + k] = INT_MAX;
    }
    part_max[p_idx] = -__builtin_inff();
    part_sum[p_idx] = 0.0f;
  }
}

__device__ __noinline__ void fallback_w4a16_g128_top4_part(
    const B* __restrict__ A,
    const uint8_t* __restrict__ W,
    const B* __restrict__ S,
    float* __restrict__ part_val,
    int* __restrict__ part_idx,
    float* __restrict__ part_max,
    float* __restrict__ part_sum,
    int M, int N, int K) {
  pdl_wait();
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int k_words = K >> 3;
  const int k_groups = K >> 7;
  // 8 warps x 40B = 320B static SMEM so callers stay <= 16 KB SMEM.
  __shared__ float sv[8][4];
  __shared__ int si[8][4];
  __shared__ float sm_s[8];
  __shared__ float sl_s[8];

  for (int m = 0; m < M; ++m) {
    const B* a_row = A + static_cast<int64_t>(m) * K;
    float bv[4] = {-__builtin_inff(), -__builtin_inff(), -__builtin_inff(), -__builtin_inff()};
    int bi[4] = {INT_MAX, INT_MAX, INT_MAX, INT_MAX};
    float sm = -__builtin_inff();
    float sl = 0.0f;
    for (int n = blockIdx.x * blockDim.x + tid; n < N; n += gridDim.x * blockDim.x) {
      const uint32_t* w_row = reinterpret_cast<const uint32_t*>(W + static_cast<int64_t>(n) * (K >> 1));
      const B* s_row = S + static_cast<int64_t>(n) * k_groups;
      float acc = 0.0f;
      for (int w = 0; w < k_words; ++w) {
        const uint32_t word = w_row[w];
        const float sc = __bfloat162float(s_row[w >> 4]);
        const int kb = w << 3;
        float gacc = 0.0f;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          const int q0 = 2 * static_cast<int>((word >> (p * 4)) & 0xFu) - 15;
          const int q1 = 2 * static_cast<int>((word >> (16 + p * 4)) & 0xFu) - 15;
          gacc = fmaf(static_cast<float>(q0), __bfloat162float(a_row[kb + 2 * p]), gacc);
          gacc = fmaf(static_cast<float>(q1), __bfloat162float(a_row[kb + 2 * p + 1]), gacc);
        }
        acc = fmaf(gacc, sc, acc);
      }
      top4_insert(bv, bi, acc, n);
      softmax_add(sm, sl, acc);
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      float ov[4];
      int oi[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        ov[k] = __shfl_xor_sync(0xFFFFFFFFu, bv[k], off);
        oi[k] = __shfl_xor_sync(0xFFFFFFFFu, bi[k], off);
      }
      const float om = __shfl_xor_sync(0xFFFFFFFFu, sm, off);
      const float ol = __shfl_xor_sync(0xFFFFFFFFu, sl, off);
      top4_merge(bv, bi, ov, oi);
      softmax_merge(sm, sl, om, ol);
    }
    if (lane == 0 && warp < 8) {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        sv[warp][k] = bv[k];
        si[warp][k] = bi[k];
      }
      sm_s[warp] = sm;
      sl_s[warp] = sl;
    }
    __syncthreads();
    if (tid < 8) {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        bv[k] = sv[tid][k];
        bi[k] = si[tid][k];
      }
      sm = sm_s[tid];
      sl = sl_s[tid];
#pragma unroll
      for (int off = 4; off > 0; off >>= 1) {
        float ov[4];
        int oi[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          ov[k] = __shfl_xor_sync(0xFFu, bv[k], off, 8);
          oi[k] = __shfl_xor_sync(0xFFu, bi[k], off, 8);
        }
        const float om = __shfl_xor_sync(0xFFu, sm, off, 8);
        const float ol = __shfl_xor_sync(0xFFu, sl, off, 8);
        top4_merge(bv, bi, ov, oi);
        softmax_merge(sm, sl, om, ol);
      }
      if (tid == 0) {
        const int64_t p_idx = static_cast<int64_t>(m) * gridDim.x + blockIdx.x;
        const int64_t p_idx4 = p_idx * 4;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          part_val[p_idx4 + k] = bv[k];
          part_idx[p_idx4 + k] = bi[k];
        }
        part_max[p_idx] = sm;
        part_sum[p_idx] = sl;
      }
    }
    __syncthreads();
  }
  pdl_launch_dependents();
}

// M = 1 pure-read 256-bit (`v8.b32`) streaming group-128 16-level INT4 GEMV +
// fused CTA Top-4 + Online Safe-Softmax (32 quarter-warps/CTA, 0-bank-conflict s_a, PDL).
__device__ __forceinline__ void run_w4a16_g128_m1_top4_part_pdl(
    const B* __restrict__ A,
    const uint8_t* __restrict__ W,
    const B* __restrict__ S,
    float* __restrict__ part_val,
    int* __restrict__ part_idx,
    float* __restrict__ part_max,
    float* __restrict__ part_sum,
    int M, int N, int K) {
  constexpr int MAX_K = 3072;
  constexpr int MAX_CHUNKS_64 = MAX_K / 64;  // 48 chunks of 64 floats
  constexpr int CHUNK_STRIDE = 68;           // 64 + 4 pad -> 0 bank conflicts on LDS.128

  if (M <= 0 || N <= 0 || K <= 0) {
    pdl_wait();
    store_empty_top4_part(part_val, part_idx, part_max, part_sum, M);
    pdl_launch_dependents();
    return;
  }
  const bool fast_ok = (M == 1)
      && (K <= MAX_K)
      && ((K & 511) == 0)
      && ((reinterpret_cast<uintptr_t>(A) & 15u) == 0u)
      && ((reinterpret_cast<uintptr_t>(W) & 31u) == 0u);
  if (!fast_ok) {
    fallback_w4a16_g128_top4_part(A, W, S, part_val, part_idx, part_max, part_sum, M, N, K);
    return;
  }

  const int tid = threadIdx.x;
  const int qw = tid >> 3;        // 0..31 (32 rows/tile)
  const int lane8 = tid & 7;      // 0..7  (64 weights = 32B v8.b32 per iter)
  const uint32_t qw_mask = 0xFFu << (tid & 24);
  const int qw0 = blockIdx.x * 32 + qw;
  const int total_qw = gridDim.x * 32;
  const int k_half = K >> 1;
  const int k_groups = K >> 7;
  const int k_iters = K >> 9;     // K / 512 (exact 5 for K = 2560)
  const int w_off0 = lane8 * 32;
  const int s_off0 = lane8 >> 1;  // 0..3 (4 groups of 128 per 512 elems)

  // Prefetch first 256B W burst + scale BEFORE pdl_wait()!
  u32x8 w_cur = {};
  uint16_t s_cur = 0u;
  if (qw0 < N) {
    w_cur = ld_w_v8(W + static_cast<int64_t>(qw0) * k_half + w_off0);
    s_cur = __ldg(reinterpret_cast<const uint16_t*>(S + static_cast<int64_t>(qw0) * k_groups + s_off0));
  }

  pdl_wait();

  __shared__ alignas(16) float s_a[MAX_CHUNKS_64 * CHUNK_STRIDE];
  __shared__ float s_tv[4][32];
  __shared__ int s_ti[4][32];
  __shared__ float s_tm[32];
  __shared__ float s_tl[32];

  if (tid < 32) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      s_tv[k][tid] = -__builtin_inff();
      s_ti[k][tid] = INT_MAX;
    }
    s_tm[tid] = -__builtin_inff();
    s_tl[tid] = 0.0f;
  }

  const uint4* a4 = reinterpret_cast<const uint4*>(A);
  const int n_vec8 = K >> 3;
  for (int i = tid; i < n_vec8; i += 256) {
    const uint4 v = a4[i];
    const int elem = i << 3;
    const int chunk = elem >> 6;
    const int off = elem & 63;
    float* dst = &s_a[chunk * CHUNK_STRIDE + off];
    *reinterpret_cast<float4*>(dst) = make_float4(
        __uint_as_float(v.x << 16),
        __uint_as_float(v.x & 0xFFFF0000u),
        __uint_as_float(v.y << 16),
        __uint_as_float(v.y & 0xFFFF0000u));
    *reinterpret_cast<float4*>(dst + 4) = make_float4(
        __uint_as_float(v.z << 16),
        __uint_as_float(v.z & 0xFFFF0000u),
        __uint_as_float(v.w << 16),
        __uint_as_float(v.w & 0xFFFF0000u));
  }
  __syncthreads();

  for (int row = qw0; row < N; row += total_qw) {
    const uint8_t* w_row = W + static_cast<int64_t>(row) * k_half + w_off0;
    const uint16_t* s_row = reinterpret_cast<const uint16_t*>(S + static_cast<int64_t>(row) * k_groups);
    const int next_row = row + total_qw;
    const bool has_next_row = (next_row < N);
    float acc = 0.0f;

    for (int it = 0; it < k_iters; ++it) {
      u32x8 w_nxt = {};
      uint16_t s_nxt = 0u;
      if (it + 1 < k_iters) {
        w_nxt = ld_w_v8(w_row + ((it + 1) << 8));
        s_nxt = __ldg(s_row + ((it + 1) << 2) + s_off0);
      } else if (has_next_row) {
        w_nxt = ld_w_v8(W + static_cast<int64_t>(next_row) * k_half + w_off0);
        s_nxt = __ldg(reinterpret_cast<const uint16_t*>(S + static_cast<int64_t>(next_row) * k_groups + s_off0));
      }

      const float4* sa = reinterpret_cast<const float4*>(
          &s_a[(it * 8 + lane8) * CHUNK_STRIDE]);
      float acc_g = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        fma_i4_16lvl_word_f32(acc_g, w_cur.v[i], sa[2 * i], sa[2 * i + 1]);
      }
      acc = fmaf(acc_g, __uint_as_float(static_cast<uint32_t>(s_cur) << 16), acc);

      w_cur = w_nxt;
      s_cur = s_nxt;
    }

#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      acc += __shfl_xor_sync(qw_mask, acc, off, 8);
    }
    if (lane8 == 0) {
      float sm = s_tm[qw];
      float sl = s_tl[qw];
      softmax_add(sm, sl, acc);
      s_tm[qw] = sm;
      s_tl[qw] = sl;

      const float v3 = s_tv[3][qw];
      const int i3 = s_ti[3][qw];
      if (is_better_argmax(acc, row, v3, i3)) {
        float tv[4] = {s_tv[0][qw], s_tv[1][qw], s_tv[2][qw], v3};
        int ti[4] = {s_ti[0][qw], s_ti[1][qw], s_ti[2][qw], i3};
        top4_insert(tv, ti, acc, row);
        s_tv[0][qw] = tv[0]; s_tv[1][qw] = tv[1]; s_tv[2][qw] = tv[2]; s_tv[3][qw] = tv[3];
        s_ti[0][qw] = ti[0]; s_ti[1][qw] = ti[1]; s_ti[2][qw] = ti[2]; s_ti[3][qw] = ti[3];
      }
    }
  }

  __syncthreads();

  if (tid < 32) {
    float bv[4] = {s_tv[0][tid], s_tv[1][tid], s_tv[2][tid], s_tv[3][tid]};
    int bi[4] = {s_ti[0][tid], s_ti[1][tid], s_ti[2][tid], s_ti[3][tid]};
    float sm = s_tm[tid];
    float sl = s_tl[tid];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      float ov[4];
      int oi[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        ov[k] = __shfl_xor_sync(0xFFFFFFFFu, bv[k], off);
        oi[k] = __shfl_xor_sync(0xFFFFFFFFu, bi[k], off);
      }
      const float om = __shfl_xor_sync(0xFFFFFFFFu, sm, off);
      const float ol = __shfl_xor_sync(0xFFFFFFFFu, sl, off);
      top4_merge(bv, bi, ov, oi);
      softmax_merge(sm, sl, om, ol);
    }
    if (tid == 0) {
      const int64_t p_idx = static_cast<int64_t>(blockIdx.x);
      const int64_t p_idx4 = p_idx * 4;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        part_val[p_idx4 + k] = bv[k];
        part_idx[p_idx4 + k] = bi[k];
      }
      part_max[p_idx] = sm;
      part_sum[p_idx] = sl;
    }
  }
  pdl_launch_dependents();
}

// M = 2..16 pure-read group-128 16-level INT4 MMA (`WARPS_K = 8`, `BN = 16`) +
// fused Top-4 + Online Safe-Softmax per CTA (0 HBM logit writes, PDL).
template <bool M_LE_8>
__device__ __forceinline__ void run_w4a16_g128_mma_top4_part_pdl(
    const B* __restrict__ A,
    const uint8_t* __restrict__ W,
    const B* __restrict__ S,
    float* __restrict__ part_val,
    int* __restrict__ part_idx,
    float* __restrict__ part_max,
    float* __restrict__ part_sum,
    int M, int N, int K) {
  constexpr int M_CAP = M_LE_8 ? 8 : 16;
  constexpr int S_SLOTS = M_CAP * 4;  // 32 for m8, 64 for m16 (1 per warp-0 lane per 8-row group)
  constexpr int WARPS_K = 8;
  constexpr int K_STEP = 64 * WARPS_K;  // 512 elements/iter
  constexpr int N_TILES = 2;
  constexpr int BN = 16;

  if (M <= 0 || N <= 0 || K <= 0) {
    pdl_wait();
    store_empty_top4_part(part_val, part_idx, part_max, part_sum, M);
    pdl_launch_dependents();
    return;
  }
  const bool fast_ok = (M <= M_CAP)
      && ((K & 511) == 0)
      && ((reinterpret_cast<uintptr_t>(A) & 31u) == 0u)
      && ((reinterpret_cast<uintptr_t>(W) & 15u) == 0u);
  if (!fast_ok) {
    fallback_w4a16_g128_top4_part(A, W, S, part_val, part_idx, part_max, part_sum, M, N, K);
    return;
  }

  const int num_tiles = (N + BN - 1) / BN;
  if (blockIdx.x >= num_tiles) {
    pdl_wait();
    store_empty_top4_part(part_val, part_idx, part_max, part_sum, M);
    pdl_launch_dependents();
    return;
  }

  const int tid = threadIdx.x;
  const int warp = tid >> 5;     // 0..7
  const int lane = tid & 31;     // 0..31
  const int g = lane >> 2;       // 0..7
  const int t = lane & 3;        // 0..3
  const int hw = tid >> 4;       // 0..15 (16 rows = BN)
  const int lane16 = tid & 15;   // 0..15 (16 x 16B = 256B = 512 weights/row)

  __shared__ alignas(16) uint32_t s_W[2][16][68];
  __shared__ alignas(16) uint16_t s_S[2][16][4];
  __shared__ float4 s_red[WARPS_K - 1][32];
  __shared__ float s_tv[4][S_SLOTS];
  __shared__ int s_ti[4][S_SLOTS];
  __shared__ float s_tm[S_SLOTS];
  __shared__ float s_tl[S_SLOTS];

  const int k0 = warp * 64;
  const int k_half = K >> 1;
  const int k_groups = K >> 7;
  const int k_iters = K >> 9;
  const int w_off0 = lane16 * 16;
  const int grp_w = warp >> 1;   // 0..3 (which 128-elem group inside the 512-elem iter)

  // Prefetch first 256B W burst + 4 BF16 scales of tile 0 BEFORE pdl_wait()!
  const int first_row = blockIdx.x * BN + hw;
  uint4 w_cur = (first_row < N)
      ? ld_w_i8_v4(W + static_cast<int64_t>(first_row) * k_half + w_off0)
      : make_uint4(0u, 0u, 0u, 0u);
  uint16_t s_cur = (lane16 < 4 && first_row < N)
      ? __ldg(reinterpret_cast<const uint16_t*>(S + static_cast<int64_t>(first_row) * k_groups + lane16))
      : 0u;
  pdl_wait();

  // Each lane in warp 0 exclusively owns slot `lane` (and `32 + lane` if !M_LE_8).
  if (warp == 0) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      s_tv[k][lane] = -__builtin_inff();
      s_ti[k][lane] = INT_MAX;
    }
    s_tm[lane] = -__builtin_inff();
    s_tl[lane] = 0.0f;
    if constexpr (!M_LE_8) {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        s_tv[k][32 + lane] = -__builtin_inff();
        s_ti[k][32 + lane] = INT_MAX;
      }
      s_tm[32 + lane] = -__builtin_inff();
      s_tl[32 + lane] = 0.0f;
    }
  }

  const B* a_base = A + t * 16;

  auto update_slot = [&](int slot, float val0, int c0, bool c1_valid, float val1, int c1) {
    float sm = s_tm[slot];
    float sl = s_tl[slot];
    softmax_add(sm, sl, val0);
    if (c1_valid) {
      softmax_add(sm, sl, val1);
    }
    s_tm[slot] = sm;
    s_tl[slot] = sl;

    const float v3 = s_tv[3][slot];
    const int i3 = s_ti[3][slot];
    const bool ins0 = is_better_argmax(val0, c0, v3, i3);
    const bool ins1 = c1_valid && is_better_argmax(val1, c1, v3, i3);
    if (ins0 || ins1) {
      float tv[4] = {s_tv[0][slot], s_tv[1][slot], s_tv[2][slot], v3};
      int ti[4] = {s_ti[0][slot], s_ti[1][slot], s_ti[2][slot], i3};
      if (ins0) top4_insert(tv, ti, val0, c0);
      if (ins1) top4_insert(tv, ti, val1, c1);
      s_tv[0][slot] = tv[0]; s_tv[1][slot] = tv[1]; s_tv[2][slot] = tv[2]; s_tv[3][slot] = tv[3];
      s_ti[0][slot] = ti[0]; s_ti[1][slot] = ti[1]; s_ti[2][slot] = ti[2]; s_ti[3][slot] = ti[3];
    }
  };

  for (int tile = blockIdx.x; tile < num_tiles; tile += gridDim.x) {
    const int n_base = tile * BN;
    const int ld_row = n_base + hw;
    const bool ld_ok = (ld_row < N);
    const uint8_t* w_ld_row = W + static_cast<int64_t>(ld_row) * k_half + w_off0;
    const uint16_t* s_ld_row = reinterpret_cast<const uint16_t*>(S + static_cast<int64_t>(ld_row) * k_groups);

    const int next_tile = tile + gridDim.x;
    const bool has_next_tile = (next_tile < num_tiles);
    const int pf_row = has_next_tile ? (next_tile * BN + hw) : N;

    float acc[N_TILES][4];
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
      acc[nt][0] = 0.0f;
      acc[nt][1] = 0.0f;
      acc[nt][2] = 0.0f;
      acc[nt][3] = 0.0f;
    }

    for (int it = 0; it < k_iters; ++it) {
      const int stg = it & 1;
      *reinterpret_cast<uint4*>(&s_W[stg][hw][lane16 * 4]) = w_cur;
      if (lane16 < 4) {
        s_S[stg][hw][lane16] = s_cur;
      }
      __syncthreads();

      // Issue next 256B W + scale burst BEFORE MMA compute!
      uint4 w_nxt = make_uint4(0u, 0u, 0u, 0u);
      uint16_t s_nxt = 0u;
      if (it + 1 < k_iters) {
        if (ld_ok) {
          w_nxt = ld_w_i8_v4(w_ld_row + ((it + 1) << 8));
          if (lane16 < 4) {
            s_nxt = __ldg(s_ld_row + ((it + 1) << 2) + lane16);
          }
        }
      } else if (pf_row < N) {
        w_nxt = ld_w_i8_v4(W + static_cast<int64_t>(pf_row) * k_half + w_off0);
        if (lane16 < 4) {
          s_nxt = __ldg(reinterpret_cast<const uint16_t*>(S + static_cast<int64_t>(pf_row) * k_groups + lane16));
        }
      }

      const int k = it * K_STEP + k0;
      const int m0 = g;
      u32x8 x0 = (m0 < M) ? ld_x_v8(a_base + static_cast<int64_t>(m0) * K + k) : u32x8{};
      u32x8 x1 = {};
      if constexpr (!M_LE_8) {
        const int m1 = m0 + 8;
        if (m1 < M) x1 = ld_x_v8(a_base + static_cast<int64_t>(m1) * K + k);
      }
#pragma unroll
      for (int nt = 0; nt < N_TILES; ++nt) {
        const int r = nt * 8 + g;
        const uint2 wq = *reinterpret_cast<const uint2*>(&s_W[stg][r][warp * 8 + t * 2]);
        const u32x8 w_bf16 = unpack_i4_16lvl_u2_to_bf16_v8(wq);
        float it_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        mma_v8_step(it_acc, x0, x1, w_bf16);
        const int r0 = nt * 8 + 2 * t;
        const float s0 = __uint_as_float(static_cast<uint32_t>(s_S[stg][r0][grp_w]) << 16);
        const float s1 = __uint_as_float(static_cast<uint32_t>(s_S[stg][r0 + 1][grp_w]) << 16);
        acc[nt][0] = fmaf(it_acc[0], s0, acc[nt][0]);
        acc[nt][1] = fmaf(it_acc[1], s1, acc[nt][1]);
        if constexpr (!M_LE_8) {
          acc[nt][2] = fmaf(it_acc[2], s0, acc[nt][2]);
          acc[nt][3] = fmaf(it_acc[3], s1, acc[nt][3]);
        }
      }

      w_cur = w_nxt;
      s_cur = s_nxt;
    }

#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
      if (warp > 0) {
        s_red[warp - 1][lane] = make_float4(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]);
      }
      __syncthreads();

      if (warp == 0) {
        const int col0 = n_base + nt * 8 + 2 * t;
        const int col1 = col0 + 1;
        const bool c0_ok = (col0 < N);
        const bool c1_ok = (col1 < N);
        if (c0_ok) {
#pragma unroll
          for (int w = 0; w < WARPS_K - 1; ++w) {
            const float4 v = s_red[w][lane];
            acc[nt][0] += v.x;
            acc[nt][1] += v.y;
            acc[nt][2] += v.z;
            acc[nt][3] += v.w;
          }
          if (g < M) {
            update_slot(lane, acc[nt][0], col0, c1_ok, acc[nt][1], col1);
          }
          if constexpr (!M_LE_8) {
            if (g + 8 < M) {
              update_slot(32 + lane, acc[nt][2], col0, c1_ok, acc[nt][3], col1);
            }
          }
        }
      }
      if (nt + 1 < N_TILES || has_next_tile) {
        __syncthreads();
      }
    }
  }

  if (warp == 0) {
    auto reduce_and_store = [&](int slot, int row_m) {
      float bv[4] = {s_tv[0][slot], s_tv[1][slot], s_tv[2][slot], s_tv[3][slot]};
      int bi[4] = {s_ti[0][slot], s_ti[1][slot], s_ti[2][slot], s_ti[3][slot]};
      float sm = s_tm[slot];
      float sl = s_tl[slot];
#pragma unroll
      for (int off = 2; off > 0; off >>= 1) {
        float ov[4];
        int oi[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          ov[k] = __shfl_xor_sync(0xFFFFFFFFu, bv[k], off, 4);
          oi[k] = __shfl_xor_sync(0xFFFFFFFFu, bi[k], off, 4);
        }
        const float om = __shfl_xor_sync(0xFFFFFFFFu, sm, off, 4);
        const float ol = __shfl_xor_sync(0xFFFFFFFFu, sl, off, 4);
        top4_merge(bv, bi, ov, oi);
        softmax_merge(sm, sl, om, ol);
      }
      if (t == 0 && row_m < M) {
        const int64_t p_idx = static_cast<int64_t>(row_m) * gridDim.x + blockIdx.x;
        const int64_t p_idx4 = p_idx * 4;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          part_val[p_idx4 + k] = bv[k];
          part_idx[p_idx4 + k] = bi[k];
        }
        part_max[p_idx] = sm;
        part_sum[p_idx] = sl;
      }
    };
    reduce_and_store(lane, g);
    if constexpr (!M_LE_8) {
      reduce_and_store(32 + lane, g + 8);
    }
  }
  pdl_launch_dependents();
}

}  // namespace

// Load-time derive kernel: group-128 16-level symmetric INT4 (`2*q - 15`,
// interleaved nibble packing per 8-elem uint32_t word) + BF16 group scales (`amax / 15.0`).
// Grid: [min(ceil_div(V, 8), 1024), 1, 1], Block: [256, 1, 1] (1 warp/row).
extern "C" __global__ void lm_head_quant_int4_g128(
    const __nv_bfloat16* __restrict__ lm_head,
    uint8_t* __restrict__ out_i4,
    __nv_bfloat16* __restrict__ out_scale,
    int V,
    int H) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int stride = gridDim.x * 8;
  const int h_groups = H >> 7;
  const int h_words = H >> 3;
  const int lane8 = lane & 7;
  const uint32_t shift = static_cast<uint32_t>((lane8 & 1) * 16 + (lane8 >> 1) * 4);

  for (int row = blockIdx.x * 8 + warp; row < V; row += stride) {
    const __nv_bfloat16* src = lm_head + static_cast<int64_t>(row) * H;
    uint32_t* dst_w = reinterpret_cast<uint32_t*>(out_i4 + static_cast<int64_t>(row) * (H >> 1));
    __nv_bfloat16* dst_s = out_scale + static_cast<int64_t>(row) * h_groups;

    for (int g = 0; g < h_groups; ++g) {
      float vals[4];
      float amax = 0.0f;
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        vals[s] = __bfloat162float(src[g * 128 + s * 32 + lane]);
        const float av = fabsf(vals[s]);
        if (av > amax) amax = av;
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const float other = __shfl_xor_sync(0xFFFFFFFFu, amax, off);
        if (other > amax) amax = other;
      }
      const __nv_bfloat16 s_bf = __float2bfloat16_rn((amax > 0.0f) ? (amax / 15.0f) : 0.0f);
      const float s_f = __bfloat162float(s_bf);
      if (lane == 0) {
        dst_s[g] = s_bf;
      }
      const float inv_2s = (amax > 0.0f && s_f > 0.0f) ? (0.5f / s_f) : 0.0f;

#pragma unroll
      for (int s = 0; s < 4; ++s) {
        int q = (amax > 0.0f && s_f > 0.0f) ? __float2int_rn(fmaf(vals[s], inv_2s, 7.5f)) : 7;
        if (q < 0) q = 0;
        if (q > 15) q = 15;
        uint32_t contrib = static_cast<uint32_t>(q) << shift;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
          contrib |= __shfl_xor_sync(0xFFFFFFFFu, contrib, off, 8);
        }
        if (lane8 == 0) {
          const int w_idx = g * 16 + s * 4 + (lane >> 3);
          if (w_idx < h_words) {
            dst_w[w_idx] = contrib;
          }
        }
      }
    }
  }
}

extern "C" __global__ __launch_bounds__(256, 4) void lm_head_int4_g128_m1_argmax_part(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const __nv_bfloat16* __restrict__ S,
    float* __restrict__ part_val,
    int* __restrict__ part_idx,
    int M, int N, int K) {
  run_w4a16_g128_m1_argmax_part_pdl(A, W, S, part_val, part_idx, M, N, K);
}

extern "C" __global__ __launch_bounds__(256, 3) void lm_head_int4_g128_m8_argmax_part(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const __nv_bfloat16* __restrict__ S,
    float* __restrict__ part_val,
    int* __restrict__ part_idx,
    int M, int N, int K) {
  run_w4a16_g128_mma_argmax_part_pdl<true>(A, W, S, part_val, part_idx, M, N, K);
}

extern "C" __global__ __launch_bounds__(256, 3) void lm_head_int4_g128_m16_argmax_part(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const __nv_bfloat16* __restrict__ S,
    float* __restrict__ part_val,
    int* __restrict__ part_idx,
    int M, int N, int K) {
  run_w4a16_g128_mma_argmax_part_pdl<false>(A, W, S, part_val, part_idx, M, N, K);
}

// Stage 2 argmax finalize across `num_parts` partial CTA results per sequence (PDL).
// Grid: [M, 1, 1], Block: [256, 1, 1].
extern "C" __global__ __launch_bounds__(256, 4) void lm_head_argmax_finalize(
    const float* __restrict__ part_val,
    const int* __restrict__ part_idx,
    long long* __restrict__ out_tokens,
    int M, int num_parts) {
  pdl_wait();
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  if (row >= M) {
    pdl_launch_dependents();
    return;
  }

  float bv = -__builtin_inff();
  int bi = INT_MAX;
  const int64_t base = static_cast<int64_t>(row) * num_parts;
  for (int i = tid; i < num_parts; i += 256) {
    const float v = part_val[base + i];
    const int idx = part_idx[base + i];
    if (is_better_argmax(v, idx, bv, bi)) {
      bv = v;
      bi = idx;
    }
  }

  // Warp reduce (8 warps)
  const int warp = tid >> 5;
  const int lane = tid & 31;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
    const int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
    if (is_better_argmax(ov, oi, bv, bi)) {
      bv = ov;
      bi = oi;
    }
  }
  __shared__ float sv[8];
  __shared__ int si[8];
  if (lane == 0) {
    sv[warp] = bv;
    si[warp] = bi;
  }
  __syncthreads();
  if (tid < 8) {
    bv = sv[tid];
    bi = si[tid];
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xFFu, bv, off, 8);
      const int oi = __shfl_xor_sync(0xFFu, bi, off, 8);
      if (is_better_argmax(ov, oi, bv, bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if (tid == 0) {
      out_tokens[row] = static_cast<long long>((bi == INT_MAX) ? 0 : bi);
    }
  }
  pdl_launch_dependents();
}

// ===========================================================================
// Fused Top-4 + Online Safe-Softmax (T = 1) Draft lm_head entry points (PDL)
// Partial shapes:
//   part_val: [M, gridDim.x, 4] f32
//   part_idx: [M, gridDim.x, 4] i32
//   part_max: [M, gridDim.x] f32
//   part_sum: [M, gridDim.x] f32
// Finalize outputs:
//   out_ids:   [M, 4] i64 (0 if sentinel)
//   out_probs: [M, 4] f32 (exact T=1 softmax prob, 0.0f if sentinel)
// ===========================================================================
extern "C" __global__ __launch_bounds__(256, 4) void lm_head_int4_g128_m1_top4_part(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const __nv_bfloat16* __restrict__ S,
    float* __restrict__ part_val,
    int* __restrict__ part_idx,
    float* __restrict__ part_max,
    float* __restrict__ part_sum,
    int M, int N, int K) {
  run_w4a16_g128_m1_top4_part_pdl(A, W, S, part_val, part_idx, part_max, part_sum, M, N, K);
}

extern "C" __global__ __launch_bounds__(256, 3) void lm_head_int4_g128_m8_top4_part(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const __nv_bfloat16* __restrict__ S,
    float* __restrict__ part_val,
    int* __restrict__ part_idx,
    float* __restrict__ part_max,
    float* __restrict__ part_sum,
    int M, int N, int K) {
  run_w4a16_g128_mma_top4_part_pdl<true>(A, W, S, part_val, part_idx, part_max, part_sum, M, N, K);
}

extern "C" __global__ __launch_bounds__(256, 3) void lm_head_int4_g128_m16_top4_part(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const __nv_bfloat16* __restrict__ S,
    float* __restrict__ part_val,
    int* __restrict__ part_idx,
    float* __restrict__ part_max,
    float* __restrict__ part_sum,
    int M, int N, int K) {
  run_w4a16_g128_mma_top4_part_pdl<false>(A, W, S, part_val, part_idx, part_max, part_sum, M, N, K);
}

// Stage 2 Top-4 + Online Safe-Softmax finalize across `num_parts` partial CTA results
// per sequence (PDL). Grid: [M, 1, 1], Block: [256, 1, 1].
extern "C" __global__ __launch_bounds__(256, 4) void lm_head_top4_finalize(
    const float* __restrict__ part_val,
    const int* __restrict__ part_idx,
    const float* __restrict__ part_max,
    const float* __restrict__ part_sum,
    long long* __restrict__ out_ids,
    float* __restrict__ out_probs,
    int M, int num_parts) {
  pdl_wait();
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  if (row >= M) {
    pdl_launch_dependents();
    return;
  }

  float bv[4] = {-__builtin_inff(), -__builtin_inff(), -__builtin_inff(), -__builtin_inff()};
  int bi[4] = {INT_MAX, INT_MAX, INT_MAX, INT_MAX};
  float sm = -__builtin_inff();
  float sl = 0.0f;

  const int64_t base = static_cast<int64_t>(row) * num_parts;
  for (int i = tid; i < num_parts; i += 256) {
    const int64_t idx = base + i;
    const int64_t idx4 = idx * 4;
    const float ov[4] = {
        part_val[idx4 + 0], part_val[idx4 + 1], part_val[idx4 + 2], part_val[idx4 + 3]};
    const int oi[4] = {
        part_idx[idx4 + 0], part_idx[idx4 + 1], part_idx[idx4 + 2], part_idx[idx4 + 3]};
    top4_merge(bv, bi, ov, oi);
    softmax_merge(sm, sl, part_max[idx], part_sum[idx]);
  }

  const int warp = tid >> 5;
  const int lane = tid & 31;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    float ov[4];
    int oi[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      ov[k] = __shfl_xor_sync(0xFFFFFFFFu, bv[k], off);
      oi[k] = __shfl_xor_sync(0xFFFFFFFFu, bi[k], off);
    }
    const float om = __shfl_xor_sync(0xFFFFFFFFu, sm, off);
    const float ol = __shfl_xor_sync(0xFFFFFFFFu, sl, off);
    top4_merge(bv, bi, ov, oi);
    softmax_merge(sm, sl, om, ol);
  }

  __shared__ float sv[8][4];
  __shared__ int si[8][4];
  __shared__ float sm_s[8];
  __shared__ float sl_s[8];
  if (lane == 0) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      sv[warp][k] = bv[k];
      si[warp][k] = bi[k];
    }
    sm_s[warp] = sm;
    sl_s[warp] = sl;
  }
  __syncthreads();

  if (tid < 8) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      bv[k] = sv[tid][k];
      bi[k] = si[tid][k];
    }
    sm = sm_s[tid];
    sl = sl_s[tid];
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      float ov[4];
      int oi[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        ov[k] = __shfl_xor_sync(0xFFu, bv[k], off, 8);
        oi[k] = __shfl_xor_sync(0xFFu, bi[k], off, 8);
      }
      const float om = __shfl_xor_sync(0xFFu, sm, off, 8);
      const float ol = __shfl_xor_sync(0xFFu, sl, off, 8);
      top4_merge(bv, bi, ov, oi);
      softmax_merge(sm, sl, om, ol);
    }
    if (tid == 0) {
      const int64_t out_base = static_cast<int64_t>(row) * 4;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const bool valid = (bi[k] != INT_MAX);
        out_ids[out_base + k] = valid ? static_cast<long long>(bi[k]) : 0LL;
        out_probs[out_base + k] = (valid && sl > 0.0f)
            ? (expf(bv[k] - sm) / sl)
            : 0.0f;
      }
    }
  }
  pdl_launch_dependents();
}
