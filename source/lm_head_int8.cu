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
