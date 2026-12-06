// SPDX-License-Identifier: Apache-2.0
// SM120/SM121 (GB10) Small-Batch Low-Bit Weight Compression Kernels:
//   - Load-time FP8 (E4M3 + 128x128 UE8M0) & BF16 derive kernels with optional
//     register-resident 16-point MSE-optimal clipping (`clip_mse != 0`, zero runtime overhead)
//   - W4A16 GEMV & MMA (Group-128 & Group-64; Symmetric 16-level `2*q - 15` and
//     Asymmetric `q * scale + zero` via the zero-point activation-sum trick)
//   - W6A16 GEMV & MMA (Group-128 INT6 `2*q - 63`, OCP FP6 E2M3 [1s/2e/3m, max=7.5],
//     and OCP FP6 E3M2 [1s/3e/2m, max=28.0]) using the Row-Level Split Bit-Planar
//     (`lo4 + hi2`) coalesced layout (plus Warp-Striped `3 x uint32` SOA and
//     256-bit `v8.b32` prototypes for empirical GB10 microbenchmark comparison)
//   - Fused Shared-Expert `sh_gu_swiglu` with Bailing V3 clamped SwiGLU (W4 & W6)
//   - Single-launch CTA-partitioned Mixed-Bitwidth `kda.qkvfg` (arbitrary 5-bit
//     partition of {q, k, v, f, g} between 4-bit and 6-bit, zero warp divergence)
//   - Bonus `lm_head` Group-128 INT6 -> FP32 GEMV/MMA (`[157184, 2560]`)
//
// All hot kernels use `ld.global.nc.L1::no_allocate.L2::256B` weight streaming,
// `ld.global.L1::evict_last.L2::evict_last` activation loads, zero-I2F BF16-mantissa
// / branchless HFMA2 unpack, Programmatic Dependent Launch (PDL), and STACK:0 LOCAL:0.

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <math.h>
#include <stdint.h>

using bf16 = __nv_bfloat16;
using fp8 = __nv_fp8_e4m3;

namespace {

struct alignas(32) u32x8 {
  uint32_t v[8];
};

enum QuantMode : int {
  QM_W4_G128_SYM       = 0,
  QM_W4_G64_SYM        = 1,
  QM_W4_G128_ASYM      = 2,
  QM_W4_G64_ASYM       = 3,
  QM_W6_INT6_G128      = 4,
  QM_W6_FP6_E2M3_G128  = 5,
  QM_W6_FP6_E3M2_G128  = 6,
};

template <int MODE>
struct ModeTraits {
  static constexpr bool is_w6   = (MODE == QM_W6_INT6_G128 || MODE == QM_W6_FP6_E2M3_G128 || MODE == QM_W6_FP6_E3M2_G128);
  static constexpr bool is_asym = (MODE == QM_W4_G128_ASYM || MODE == QM_W4_G64_ASYM);
  static constexpr int group_sz = (MODE == QM_W4_G64_SYM || MODE == QM_W4_G64_ASYM) ? 64 : 128;
  static constexpr int group_sh = (group_sz == 64) ? 6 : 7;
};

__device__ __forceinline__ float decode_ue8m0(uint8_t s) {
  return __uint_as_float(static_cast<uint32_t>(s) << 23);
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

__device__ __forceinline__ uint32_t ld_w_nc256_u1(const void* ptr) {
  uint32_t v;
  asm volatile(
      "ld.global.nc.L1::no_allocate.L2::256B.u32 %0, [%1];"
      : "=r"(v)
      : "l"(ptr));
  return v;
}

__device__ __forceinline__ uint2 ld_w_nc256_v2(const void* ptr) {
  uint2 v;
  asm volatile(
      "ld.global.nc.L1::no_allocate.L2::256B.v2.u32 {%0,%1}, [%2];"
      : "=r"(v.x), "=r"(v.y)
      : "l"(ptr));
  return v;
}

__device__ __forceinline__ uint4 ld_w_nc256_v4(const void* ptr) {
  uint4 v;
  asm volatile(
      "ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(ptr));
  return v;
}

__device__ __forceinline__ u32x8 ld_w_nc256_v8(const void* ptr) {
  u32x8 r;
  asm volatile(
      "ld.global.nc.L1::no_allocate.L2::256B.v8.b32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
      : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3]),
        "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
      : "l"(ptr));
  return r;
}

// Coherent global loads for mutable activations (NO .nc).
__device__ __forceinline__ uint4 ld_x_v4(const void* ptr) {
  uint4 r;
  asm volatile(
      "ld.global.L1::evict_last.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
      : "l"(ptr));
  return r;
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

__device__ __forceinline__ uint32_t sub_bf16x2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("sub.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}

__device__ __forceinline__ uint32_t fma_bf16x2(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t r;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
  return r;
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

// ===========================================================================
// Zero-I2F BF16-Mantissa & Branchless HFMA2 Unpack Helpers
// ===========================================================================

// Symmetric 16-level INT4: `2*q - 15` in {-15, -13, ..., +13, +15}.
__device__ __forceinline__ void unpack_w4_sym_word(
    uint32_t word, uint32_t& p0, uint32_t& p1, uint32_t& p2, uint32_t& p3) {
  constexpr uint32_t kMask = 0x001E001Eu;
  constexpr uint32_t kBase = 0x43004300u;  // bf16x2(128.0, 128.0)
  constexpr uint32_t kBias = 0x430F430Fu;  // bf16x2(143.0, 143.0)
  p0 = sub_bf16x2(((word << 1) & kMask)  | kBase, kBias);
  p1 = sub_bf16x2(((word >> 3) & kMask)  | kBase, kBias);
  p2 = sub_bf16x2(((word >> 7) & kMask)  | kBase, kBias);
  p3 = sub_bf16x2(((word >> 11) & kMask) | kBase, kBias);
}

// Asymmetric INT4: exact `q` in {0, 1, ..., 15}.
__device__ __forceinline__ void unpack_w4_asym_word(
    uint32_t word, uint32_t& p0, uint32_t& p1, uint32_t& p2, uint32_t& p3) {
  constexpr uint32_t kMask = 0x000F000Fu;
  constexpr uint32_t kBase = 0x43004300u;  // bf16x2(128.0, 128.0)
  p0 = sub_bf16x2((word & kMask)         | kBase, kBase);
  p1 = sub_bf16x2(((word >> 4) & kMask)  | kBase, kBase);
  p2 = sub_bf16x2(((word >> 8) & kMask)  | kBase, kBase);
  p3 = sub_bf16x2(((word >> 12) & kMask) | kBase, kBase);
}

// Symmetric 64-level INT6: 8 weights (4 bf16x2) from (w_lo, w_hi_half)
// where w_hi_half has the 8 2-bit hi values in bits [0..7] (even) & [16..23] (odd).
__device__ __forceinline__ void unpack_w6_int6_8(
    uint32_t w_lo, uint32_t w_hi_half,
    uint32_t& p0, uint32_t& p1, uint32_t& p2, uint32_t& p3) {
  constexpr uint32_t kLoMask = 0x001E001Eu;
  constexpr uint32_t kHiMask = 0x00600060u;
  constexpr uint32_t kBase   = 0x43004300u;  // bf16x2(128.0, 128.0)
  constexpr uint32_t kBias   = 0x433F433Fu;  // bf16x2(191.0, 191.0)
  p0 = sub_bf16x2(((w_lo << 1) & kLoMask)  | ((w_hi_half << 5) & kHiMask) | kBase, kBias);
  p1 = sub_bf16x2(((w_lo >> 3) & kLoMask)  | ((w_hi_half << 3) & kHiMask) | kBase, kBias);
  p2 = sub_bf16x2(((w_lo >> 7) & kLoMask)  | ((w_hi_half << 1) & kHiMask) | kBase, kBias);
  p3 = sub_bf16x2(((w_lo >> 11) & kLoMask) | ((w_hi_half >> 1) & kHiMask) | kBase, kBias);
}

// Branchless 100% bit-exact OCP FP6 E2M3 (1s/2e/3m, bias=1, max=7.5) pair -> bf16x2.
// All intermediate BF16 operands are normal (exp >= 126) -> immune to BF16 FTZ!
// lo4_pair: bits [3..0] & [19..16] = [e0, m2, m1, m0]
// hi2_pair: bits [1..0] & [17..16] = [s, e1]
__device__ __forceinline__ uint32_t decode_fp6_e2m3_pair_bf16x2(
    uint32_t lo4_pair, uint32_t hi2_pair) {
  const uint32_t sign   = (hi2_pair & 0x00020002u) << 14;
  const uint32_t mag5   = lo4_pair | ((hi2_pair & 0x00010001u) << 4);
  const uint32_t bf     = sign | ((mag5 << 4) + 0x3F003F00u);
  // e == 0 iff e1 (hi2 bit 0) == 0 AND e0 (lo4 bit 3) == 0 -> single LOP3 NOR!
  const uint32_t is_sub = (~((hi2_pair << 3) | lo4_pair)) & 0x00080008u;
  const uint32_t scale_fix = 0x3F803F80u + (is_sub << 4);          // 1.0 (norm) or 2.0 (sub)
  const uint32_t bias_mag  = (is_sub >> 3) * 0x3F80u;              // 0.0 (norm) or 1.0 (sub)
  const uint32_t bias_fix  = bias_mag | ((~sign) & (is_sub << 12)); // -1.0 (s=0) or +1.0 (s=1)
  return fma_bf16x2(bf, scale_fix, bias_fix);
}

// Branchless 100% bit-exact OCP FP6 E3M2 (1s/3e/2m, bias=3, max=28.0) pair -> bf16x2.
// lo4_pair: bits [3..0] & [19..16] = [e1, e0, m1, m0]
// hi2_pair: bits [1..0] & [17..16] = [s, e2]
__device__ __forceinline__ uint32_t decode_fp6_e3m2_pair_bf16x2(
    uint32_t lo4_pair, uint32_t hi2_pair) {
  const uint32_t sign = (hi2_pair & 0x00020002u) << 14;
  const uint32_t mag5 = lo4_pair | ((hi2_pair & 0x00010001u) << 4);
  const uint32_t bf   = sign | ((mag5 << 5) + 0x3E003E00u);
  const uint32_t t    = (mag5 & 0x001C001Cu) | 0x00200020u;
  const uint32_t is_sub = (~(t - 0x00040004u)) & 0x00200020u;
  const uint32_t scale_fix = 0x3F803F80u + (is_sub << 2);          // 1.0 (norm) or 2.0 (sub)
  const uint32_t bias_mag  = (is_sub >> 5) * 0x3E80u;              // 0.0 (norm) or 0.25 (sub)
  const uint32_t bias_sgn  = (sign ^ 0x80008000u) & (is_sub << 10); // -0.25 (s=0) or +0.25 (s=1)
  return fma_bf16x2(bf, scale_fix, bias_mag | bias_sgn);
}

// Unpack 8 weights (4 bf16x2 pairs) for any QuantMode.
// For W6 modes, `w_hi_shifted` holds the 8 2-bit hi values in bits [0..7] & [16..23]
// (i.e. `w_hi` for lower 8 weights, `w_hi >> 8` for upper 8 weights).
template <int MODE>
__device__ __forceinline__ uint4 unpack_8_to_bf16x2(uint32_t w_lo, uint32_t w_hi_shifted) {
  uint4 p;
  if constexpr (MODE == QM_W6_INT6_G128) {
    unpack_w6_int6_8(w_lo, w_hi_shifted, p.x, p.y, p.z, p.w);
  } else if constexpr (MODE == QM_W6_FP6_E2M3_G128) {
    constexpr uint32_t kLo4 = 0x000F000Fu;
    constexpr uint32_t kHi2 = 0x00030003u;
    p.x = decode_fp6_e2m3_pair_bf16x2( w_lo        & kLo4,  w_hi_shifted       & kHi2);
    p.y = decode_fp6_e2m3_pair_bf16x2((w_lo >> 4)  & kLo4, (w_hi_shifted >> 2) & kHi2);
    p.z = decode_fp6_e2m3_pair_bf16x2((w_lo >> 8)  & kLo4, (w_hi_shifted >> 4) & kHi2);
    p.w = decode_fp6_e2m3_pair_bf16x2((w_lo >> 12) & kLo4, (w_hi_shifted >> 6) & kHi2);
  } else if constexpr (MODE == QM_W6_FP6_E3M2_G128) {
    constexpr uint32_t kLo4 = 0x000F000Fu;
    constexpr uint32_t kHi2 = 0x00030003u;
    p.x = decode_fp6_e3m2_pair_bf16x2( w_lo        & kLo4,  w_hi_shifted       & kHi2);
    p.y = decode_fp6_e3m2_pair_bf16x2((w_lo >> 4)  & kLo4, (w_hi_shifted >> 2) & kHi2);
    p.z = decode_fp6_e3m2_pair_bf16x2((w_lo >> 8)  & kLo4, (w_hi_shifted >> 4) & kHi2);
    p.w = decode_fp6_e3m2_pair_bf16x2((w_lo >> 12) & kLo4, (w_hi_shifted >> 6) & kHi2);
  } else if constexpr (ModeTraits<MODE>::is_asym) {
    unpack_w4_asym_word(w_lo, p.x, p.y, p.z, p.w);
  } else {
    unpack_w4_sym_word(w_lo, p.x, p.y, p.z, p.w);
  }
  return p;
}

template <int MODE>
__device__ __forceinline__ u32x8 unpack_16_to_bf16x2(
    uint32_t w_lo0, uint32_t w_lo1, uint32_t w_hi) {
  const uint4 lo = unpack_8_to_bf16x2<MODE>(w_lo0, w_hi);
  const uint4 hi = unpack_8_to_bf16x2<MODE>(w_lo1, w_hi >> 8);
  u32x8 out;
  out.v[0] = lo.x; out.v[1] = lo.y; out.v[2] = lo.z; out.v[3] = lo.w;
  out.v[4] = hi.x; out.v[5] = hi.y; out.v[6] = hi.z; out.v[7] = hi.w;
  return out;
}

// Streaming unpack-interleaved MMA step: unpacks only 2 pairs (4 bf16) per HMMA,
// keeping live unpack temporaries minimal (eliminates FP6 MMA register spills!).
template <int MODE>
__device__ __forceinline__ void mma_v8_unpack_step(
    float (&acc)[4], const u32x8& x0, const u32x8& x1,
    uint32_t w_lo0, uint32_t w_lo1, uint32_t w_hi) {
  if constexpr (MODE == QM_W6_FP6_E2M3_G128 || MODE == QM_W6_FP6_E3M2_G128) {
    constexpr uint32_t kLo4 = 0x000F000Fu;
    constexpr uint32_t kHi2 = 0x00030003u;
    auto dec = [](uint32_t l, uint32_t h) __attribute__((always_inline)) -> uint32_t {
      if constexpr (MODE == QM_W6_FP6_E2M3_G128) {
        return decode_fp6_e2m3_pair_bf16x2(l, h);
      } else {
        return decode_fp6_e3m2_pair_bf16x2(l, h);
      }
    };
    mma_m16n8k16_acc(acc, x0.v[0], x1.v[0], x0.v[1], x1.v[1],
        dec( w_lo0        & kLo4,  w_hi        & kHi2),
        dec((w_lo0 >> 4)  & kLo4, (w_hi >> 2)  & kHi2));
    mma_m16n8k16_acc(acc, x0.v[2], x1.v[2], x0.v[3], x1.v[3],
        dec((w_lo0 >> 8)  & kLo4, (w_hi >> 4)  & kHi2),
        dec((w_lo0 >> 12) & kLo4, (w_hi >> 6)  & kHi2));
    const uint32_t wh1 = w_hi >> 8;
    mma_m16n8k16_acc(acc, x0.v[4], x1.v[4], x0.v[5], x1.v[5],
        dec( w_lo1        & kLo4,  wh1         & kHi2),
        dec((w_lo1 >> 4)  & kLo4, (wh1  >> 2)  & kHi2));
    mma_m16n8k16_acc(acc, x0.v[6], x1.v[6], x0.v[7], x1.v[7],
        dec((w_lo1 >> 8)  & kLo4, (wh1  >> 4)  & kHi2),
        dec((w_lo1 >> 12) & kLo4, (wh1  >> 6)  & kHi2));
  } else {
    const uint4 p_lo = unpack_8_to_bf16x2<MODE>(w_lo0, w_hi);
    mma_m16n8k16_acc(acc, x0.v[0], x1.v[0], x0.v[1], x1.v[1], p_lo.x, p_lo.y);
    mma_m16n8k16_acc(acc, x0.v[2], x1.v[2], x0.v[3], x1.v[3], p_lo.z, p_lo.w);
    const uint4 p_hi = unpack_8_to_bf16x2<MODE>(w_lo1, w_hi >> 8);
    mma_m16n8k16_acc(acc, x0.v[4], x1.v[4], x0.v[5], x1.v[5], p_hi.x, p_hi.y);
    mma_m16n8k16_acc(acc, x0.v[6], x1.v[6], x0.v[7], x1.v[7], p_hi.z, p_hi.w);
  }
}

template <int MODE>
__device__ __forceinline__ void mma_v8_unpack_step_m8(
    float (&acc)[4], const u32x8& x0,
    uint32_t w_lo0, uint32_t w_lo1, uint32_t w_hi) {
  const uint4 p_lo = unpack_8_to_bf16x2<MODE>(w_lo0, w_hi);
  mma_m16n8k16_acc(acc, x0.v[0], 0u, x0.v[1], 0u, p_lo.x, p_lo.y);
  mma_m16n8k16_acc(acc, x0.v[2], 0u, x0.v[3], 0u, p_lo.z, p_lo.w);
  const uint4 p_hi = unpack_8_to_bf16x2<MODE>(w_lo1, w_hi >> 8);
  mma_m16n8k16_acc(acc, x0.v[4], 0u, x0.v[5], 0u, p_hi.x, p_hi.y);
  mma_m16n8k16_acc(acc, x0.v[6], 0u, x0.v[7], 0u, p_hi.z, p_hi.w);
}

__device__ __forceinline__ float decode_fp6_e2m3_scalar(uint32_t code) {
  const uint32_t s = (code >> 5) & 1u;
  const uint32_t e = (code >> 3) & 3u;
  const uint32_t m = code & 7u;
  float v;
  if (e == 0u) {
    v = static_cast<float>(m) * 0.125f;
  } else {
    const float exp_f = __uint_as_float((e + 126u) << 23);
    v = exp_f * (1.0f + static_cast<float>(m) * 0.125f);
  }
  return s ? -v : v;
}

__device__ __forceinline__ float decode_fp6_e3m2_scalar(uint32_t code) {
  const uint32_t s = (code >> 5) & 1u;
  const uint32_t e = (code >> 2) & 7u;
  const uint32_t m = code & 3u;
  float v;
  if (e == 0u) {
    v = static_cast<float>(m) * 0.0625f;
  } else {
    const float exp_f = __uint_as_float((e + 124u) << 23);
    v = exp_f * (1.0f + static_cast<float>(m) * 0.25f);
  }
  return s ? -v : v;
}

// IEEE RNE quantization of float val to 6-bit OCP FP6 E2M3 code (in 0..63).
__device__ __forceinline__ uint32_t quant_fp6_e2m3_rne(float val) {
  const uint32_t sign = (__float_as_uint(val) >> 31) & 1u;
  const float x = fabsf(val);
  uint32_t mag;
  if (x >= 7.5f) {
    mag = 31u;
  } else if (x < 1.0f) {
    mag = static_cast<uint32_t>(__float2int_rn(x * 8.0f));
    if (mag > 8u) mag = 8u;
  } else {
    const uint32_t bits = __float_as_uint(x);
    const uint32_t rounded = bits + 0x0007FFFFu + ((bits >> 20) & 1u);
    const int e_new = static_cast<int>(rounded >> 23) - 126;  // (f_exp - 127) + 1
    const uint32_t m_new = (rounded >> 20) & 7u;
    if (e_new <= 0) {
      mag = 8u;
    } else if (e_new >= 4) {
      mag = 31u;
    } else {
      mag = (static_cast<uint32_t>(e_new) << 3) | m_new;
    }
  }
  return (mag == 0u) ? 0u : ((sign << 5) | mag);
}

// IEEE RNE quantization of float val to 6-bit OCP FP6 E3M2 code (in 0..63).
__device__ __forceinline__ uint32_t quant_fp6_e3m2_rne(float val) {
  const uint32_t sign = (__float_as_uint(val) >> 31) & 1u;
  const float x = fabsf(val);
  uint32_t mag;
  if (x >= 28.0f) {
    mag = 31u;
  } else if (x < 0.25f) {
    mag = static_cast<uint32_t>(__float2int_rn(x * 16.0f));
    if (mag > 4u) mag = 4u;
  } else {
    const uint32_t bits = __float_as_uint(x);
    const uint32_t rounded = bits + 0x000FFFFFu + ((bits >> 21) & 1u);
    const int e_new = static_cast<int>(rounded >> 23) - 124;  // (f_exp - 127) + 3
    const uint32_t m_new = (rounded >> 21) & 3u;
    if (e_new <= 0) {
      mag = 4u;
    } else if (e_new >= 8) {
      mag = 31u;
    } else {
      mag = (static_cast<uint32_t>(e_new) << 2) | m_new;
    }
  }
  return (mag == 0u) ? 0u : ((sign << 5) | mag);
}

// ===========================================================================
// Load-Time Derive Helpers (Warp-Parallel Quantization + 16-Point MSE Clip)
// ===========================================================================

__device__ __forceinline__ float warp_max_f32(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float o = __shfl_xor_sync(0xFFFFFFFFu, v, off);
    if (o > v) v = o;
  }
  return v;
}

__device__ __forceinline__ float warp_min_f32(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float o = __shfl_xor_sync(0xFFFFFFFFu, v, off);
    if (o < v) v = o;
  }
  return v;
}

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
  }
  return v;
}

__device__ __forceinline__ void pack_32_u4_to_4words(
    uint32_t u, int lane, uint32_t* dst_w4) {
  const int lane8 = lane & 7;
  const uint32_t shift = static_cast<uint32_t>((lane8 & 1) * 16 + (lane8 >> 1) * 4);
  uint32_t contrib = (u & 0xFu) << shift;
#pragma unroll
  for (int off = 4; off > 0; off >>= 1) {
    contrib |= __shfl_xor_sync(0xFFFFFFFFu, contrib, off, 8);
  }
  if (lane8 == 0) {
    dst_w4[lane >> 3] = contrib;
  }
}

__device__ __forceinline__ void pack_32_u2_to_2words(
    uint32_t h, int lane, uint32_t* dst_w2) {
  const int lane16 = lane & 15;
  const uint32_t shift = static_cast<uint32_t>((lane16 & 1) * 16 + (lane16 >> 1) * 2);
  uint32_t contrib = (h & 0x3u) << shift;
#pragma unroll
  for (int off = 8; off > 0; off >>= 1) {
    contrib |= __shfl_xor_sync(0xFFFFFFFFu, contrib, off, 16);
  }
  if (lane16 == 0) {
    dst_w2[lane >> 4] = contrib;
  }
}

template <int MODE>
__device__ __forceinline__ void quant_group_warp(
    const float (&vals)[ModeTraits<MODE>::group_sz / 32],
    int lane,
    int clip_mse,
    uint32_t* dst_lo_group,
    uint32_t* dst_hi_group,
    void* dst_scale_ptr,
    int group_idx) {
  constexpr int G = ModeTraits<MODE>::group_sz;
  constexpr int S_ELEMS = G / 32;

  if constexpr (!ModeTraits<MODE>::is_asym) {
    float amax = 0.0f;
#pragma unroll
    for (int s = 0; s < S_ELEMS; ++s) {
      const float av = fabsf(vals[s]);
      if (av > amax) amax = av;
    }
    amax = warp_max_f32(amax);

    constexpr float Q_MAX = (MODE == QM_W6_INT6_G128)     ? 63.0f
                          : (MODE == QM_W6_FP6_E2M3_G128) ? 7.5f
                          : (MODE == QM_W6_FP6_E3M2_G128) ? 28.0f
                                                          : 15.0f;
    bf16 best_s_bf = __float2bfloat16_rn((amax > 0.0f) ? (amax / Q_MAX) : 0.0f);

    if (clip_mse != 0 && amax > 0.0f) {
      float best_err = __builtin_inff();
      constexpr int N_CLIP = 16;  // alpha = 1.000, 0.975, ..., 0.625
      for (int c = 0; c < N_CLIP; ++c) {
        const float alpha = 1.0f - 0.025f * static_cast<float>(c);
        const bf16 cand_bf = __float2bfloat16_rn((amax * alpha) / Q_MAX);
        const float s_f = __bfloat162float(cand_bf);
        if (s_f <= 0.0f) continue;
        float err = 0.0f;
#pragma unroll
        for (int s = 0; s < S_ELEMS; ++s) {
          float w_hat;
          if constexpr (MODE == QM_W6_FP6_E2M3_G128) {
            const uint32_t q = quant_fp6_e2m3_rne(vals[s] / s_f);
            w_hat = decode_fp6_e2m3_scalar(q) * s_f;
          } else if constexpr (MODE == QM_W6_FP6_E3M2_G128) {
            const uint32_t q = quant_fp6_e3m2_rne(vals[s] / s_f);
            w_hat = decode_fp6_e3m2_scalar(q) * s_f;
          } else if constexpr (MODE == QM_W6_INT6_G128) {
            int q = __float2int_rn(fmaf(vals[s], 0.5f / s_f, 31.5f));
            if (q < 0) q = 0; if (q > 63) q = 63;
            w_hat = static_cast<float>(2 * q - 63) * s_f;
          } else {
            int q = __float2int_rn(fmaf(vals[s], 0.5f / s_f, 7.5f));
            if (q < 0) q = 0; if (q > 15) q = 15;
            w_hat = static_cast<float>(2 * q - 15) * s_f;
          }
          const float d = w_hat - vals[s];
          err = fmaf(d, d, err);
        }
        err = warp_sum_f32(err);
        if (err < best_err) {
          best_err = err;
          best_s_bf = cand_bf;
        }
      }
    }

    const float s_f = __bfloat162float(best_s_bf);
    if (lane == 0) {
      reinterpret_cast<bf16*>(dst_scale_ptr)[group_idx] = best_s_bf;
    }

#pragma unroll
    for (int s = 0; s < S_ELEMS; ++s) {
      uint32_t q;
      if constexpr (MODE == QM_W6_FP6_E2M3_G128) {
        q = (amax > 0.0f && s_f > 0.0f) ? quant_fp6_e2m3_rne(vals[s] / s_f) : 0u;
      } else if constexpr (MODE == QM_W6_FP6_E3M2_G128) {
        q = (amax > 0.0f && s_f > 0.0f) ? quant_fp6_e3m2_rne(vals[s] / s_f) : 0u;
      } else if constexpr (MODE == QM_W6_INT6_G128) {
        int qi = (amax > 0.0f && s_f > 0.0f) ? __float2int_rn(fmaf(vals[s], 0.5f / s_f, 31.5f)) : 31;
        if (qi < 0) qi = 0; if (qi > 63) qi = 63;
        q = static_cast<uint32_t>(qi);
      } else {
        int qi = (amax > 0.0f && s_f > 0.0f) ? __float2int_rn(fmaf(vals[s], 0.5f / s_f, 7.5f)) : 7;
        if (qi < 0) qi = 0; if (qi > 15) qi = 15;
        q = static_cast<uint32_t>(qi);
      }
      pack_32_u4_to_4words(q & 0xFu, lane, dst_lo_group + s * 4);
      if constexpr (ModeTraits<MODE>::is_w6) {
        pack_32_u2_to_2words((q >> 4) & 0x3u, lane, dst_hi_group + s * 2);
      }
    }
  } else {
    float vmin = vals[0];
    float vmax = vals[0];
#pragma unroll
    for (int s = 1; s < S_ELEMS; ++s) {
      if (vals[s] < vmin) vmin = vals[s];
      if (vals[s] > vmax) vmax = vals[s];
    }
    vmin = warp_min_f32(vmin);
    vmax = warp_max_f32(vmax);

    const float span = vmax - vmin;
    bf16 best_s_bf = __float2bfloat16_rn((span > 0.0f) ? (span / 15.0f) : 0.0f);
    bf16 best_z_bf = __float2bfloat16_rn(vmin);

    if (clip_mse != 0 && span > 0.0f) {
      const float mid = 0.5f * (vmin + vmax);
      const float half = 0.5f * span;
      float best_err = __builtin_inff();
      constexpr int N_CLIP = 16;  // alpha = 1.000 .. 0.625
      for (int c = 0; c < N_CLIP; ++c) {
        const float alpha = 1.0f - 0.025f * static_cast<float>(c);
        const float chalf = half * alpha;
        const bf16 cz_bf = __float2bfloat16_rn(mid - chalf);
        const bf16 cs_bf = __float2bfloat16_rn((2.0f * chalf) / 15.0f);
        const float s_f = __bfloat162float(cs_bf);
        const float z_f = __bfloat162float(cz_bf);
        if (s_f <= 0.0f) continue;
        const float inv_s = 1.0f / s_f;
        float err = 0.0f;
#pragma unroll
        for (int s = 0; s < S_ELEMS; ++s) {
          int qi = __float2int_rn((vals[s] - z_f) * inv_s);
          if (qi < 0) qi = 0; if (qi > 15) qi = 15;
          const float d = fmaf(static_cast<float>(qi), s_f, z_f) - vals[s];
          err = fmaf(d, d, err);
        }
        err = warp_sum_f32(err);
        if (err < best_err) {
          best_err = err;
          best_s_bf = cs_bf;
          best_z_bf = cz_bf;
        }
      }
    }

    const float s_f = __bfloat162float(best_s_bf);
    const float z_f = __bfloat162float(best_z_bf);
    if (lane == 0) {
      const uint32_t s_u16 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&best_s_bf));
      const uint32_t z_u16 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&best_z_bf));
      reinterpret_cast<uint32_t*>(dst_scale_ptr)[group_idx] = s_u16 | (z_u16 << 16);
    }

    const float inv_s = (span > 0.0f && s_f > 0.0f) ? (1.0f / s_f) : 0.0f;
#pragma unroll
    for (int s = 0; s < S_ELEMS; ++s) {
      int qi = (inv_s > 0.0f) ? __float2int_rn((vals[s] - z_f) * inv_s) : 0;
      if (qi < 0) qi = 0; if (qi > 15) qi = 15;
      pack_32_u4_to_4words(static_cast<uint32_t>(qi), lane, dst_lo_group + s * 4);
    }
  }
}

template <int MODE>
__device__ __forceinline__ void run_fp8_derive_row(
    const fp8* src_row,
    const uint8_t* src_s_row,
    uint8_t* dst_w_row,
    void* dst_s_row,
    int K, int clip_mse, int lane) {
  constexpr int G = ModeTraits<MODE>::group_sz;
  constexpr int S_ELEMS = G / 32;
  const int k_groups = K >> ModeTraits<MODE>::group_sh;
  uint32_t* dst_lo = reinterpret_cast<uint32_t*>(dst_w_row);
  uint32_t* dst_hi = ModeTraits<MODE>::is_w6
      ? reinterpret_cast<uint32_t*>(dst_w_row + (K >> 1))
      : nullptr;

  for (int g = 0; g < k_groups; ++g) {
    const int k_base = g * G;
    const float fp8_sc = decode_ue8m0(src_s_row[k_base >> 7]);
    float vals[S_ELEMS];
#pragma unroll
    for (int s = 0; s < S_ELEMS; ++s) {
      vals[s] = static_cast<float>(src_row[k_base + s * 32 + lane]) * fp8_sc;
    }
    quant_group_warp<MODE>(
        vals, lane, clip_mse,
        dst_lo + g * (G >> 3),
        ModeTraits<MODE>::is_w6 ? (dst_hi + g * (G >> 4)) : nullptr,
        dst_s_row, g);
  }
}

template <int MODE>
__device__ __forceinline__ void run_fp8_derive_kernel(
    const uint8_t* __restrict__ W_fp8,
    const uint8_t* __restrict__ S_fp8,
    uint8_t* __restrict__ out_W,
    void* __restrict__ out_S,
    int N, int K, int clip_mse) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int stride = gridDim.x * (blockDim.x >> 5);
  const int fp8_k_blocks = (K + 127) >> 7;
  const int64_t row_w_bytes = ModeTraits<MODE>::is_w6
      ? ((static_cast<int64_t>(K) * 3) >> 2)
      : (static_cast<int64_t>(K) >> 1);
  const int k_groups = K >> ModeTraits<MODE>::group_sh;
  const int64_t row_s_bytes = static_cast<int64_t>(k_groups) * (ModeTraits<MODE>::is_asym ? 4 : 2);

  for (int row = blockIdx.x * (blockDim.x >> 5) + warp; row < N; row += stride) {
    const fp8* src_row = reinterpret_cast<const fp8*>(W_fp8) + static_cast<int64_t>(row) * K;
    const uint8_t* src_s_row = S_fp8 + static_cast<int64_t>(row >> 7) * fp8_k_blocks;
    uint8_t* dst_w_row = out_W + static_cast<int64_t>(row) * row_w_bytes;
    void* dst_s_row = reinterpret_cast<uint8_t*>(out_S) + static_cast<int64_t>(row) * row_s_bytes;
    run_fp8_derive_row<MODE>(src_row, src_s_row, dst_w_row, dst_s_row, K, clip_mse, lane);
  }
}

// ===========================================================================
// Universal Reference Fallback (Arbitrary M, N, K, Alignment)
// ===========================================================================

template <int MODE>
__device__ __noinline__ void fallback_lowbit_gemv_bf16(
    const bf16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const void* __restrict__ S,
    bf16* __restrict__ C,
    int M, int N, int K,
    int n_cta_stride) {
  pdl_wait();
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int warps = blockDim.x >> 5;
  const int k_groups = K >> ModeTraits<MODE>::group_sh;
  const int64_t row_w_bytes = ModeTraits<MODE>::is_w6
      ? ((static_cast<int64_t>(K) * 3) >> 2)
      : (static_cast<int64_t>(K) >> 1);
  const int64_t row_s_bytes = static_cast<int64_t>(k_groups) * (ModeTraits<MODE>::is_asym ? 4 : 2);
  const int n_start = blockIdx.x * n_cta_stride + warp;
  const int n_end = blockIdx.x * n_cta_stride + n_cta_stride;

  for (int n = n_start; n < n_end; n += warps) {
    if (n >= N) break;
    const uint8_t* w_row = W + static_cast<int64_t>(n) * row_w_bytes;
    const uint32_t* w_lo = reinterpret_cast<const uint32_t*>(w_row);
    const uint32_t* w_hi = reinterpret_cast<const uint32_t*>(w_row + (K >> 1));
    const uint8_t* s_row_bytes = reinterpret_cast<const uint8_t*>(S) + static_cast<int64_t>(n) * row_s_bytes;

    for (int b = 0; b < M; ++b) {
      const bf16* a_row = A + static_cast<int64_t>(b) * K;
      float acc = 0.0f;
      for (int col = lane * 16; col < K; col += 512) {
        const int g = col >> ModeTraits<MODE>::group_sh;
        float sc, zp = 0.0f;
        if constexpr (ModeTraits<MODE>::is_asym) {
          const uint32_t sz = reinterpret_cast<const uint32_t*>(s_row_bytes)[g];
          sc = __uint_as_float(sz << 16);
          zp = __uint_as_float(sz & 0xFFFF0000u);
        } else {
          sc = __bfloat162float(reinterpret_cast<const bf16*>(s_row_bytes)[g]);
        }
        const uint32_t lo0 = w_lo[col >> 3];
        const uint32_t lo1 = w_lo[(col >> 3) + 1];
        const uint32_t hi  = ModeTraits<MODE>::is_w6 ? w_hi[col >> 4] : 0u;
        const u32x8 wp = unpack_16_to_bf16x2<MODE>(lo0, lo1, hi);
        float dg = 0.0f, sa = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float a0 = __bfloat162float(a_row[col + 2 * i + 0]);
          const float a1 = __bfloat162float(a_row[col + 2 * i + 1]);
          dg = fmaf(__uint_as_float(wp.v[i] << 16), a0, dg);
          dg = fmaf(__uint_as_float(wp.v[i] & 0xFFFF0000u), a1, dg);
          if constexpr (ModeTraits<MODE>::is_asym) sa += a0 + a1;
        }
        acc = fmaf(dg, sc, acc);
        if constexpr (ModeTraits<MODE>::is_asym) acc = fmaf(sa, zp, acc);
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
      }
      if (lane == 0) {
        C[static_cast<int64_t>(b) * N + n] = __float2bfloat16_rn(acc);
      }
    }
  }
  pdl_launch_dependents();
}

__device__ __forceinline__ bool is_lowbit_gemv_fast_aligned(
    const bf16* A, const uint8_t* W, int K) {
  return ((K & 127) == 0)
      && ((reinterpret_cast<uintptr_t>(A) & 31u) == 0u)
      && ((reinterpret_cast<uintptr_t>(W) & 15u) == 0u);
}

__device__ __forceinline__ bool is_lowbit_fast_aligned(
    const bf16* A, const uint8_t* W, int K) {
  return ((K & 255) == 0)
      && ((reinterpret_cast<uintptr_t>(A) & 31u) == 0u)
      && ((reinterpret_cast<uintptr_t>(W) & 15u) == 0u);
}

// ===========================================================================
// High-SOL Small-M GEMV Engine (Full-Warp 32 lanes/row, K_STEP = 512,
// Block = 256 -> 8 rows/CTA -> 320..2560 CTAs, 0 SMEM barriers, 32-48 warps/SM)
// Exact 256B lo4 + 128B hi2 coalesced bursts per warp on unchanged planar layout.
// ===========================================================================

template <int MODE, int M_EXACT>
__device__ __forceinline__ void lowbit_gemv_row_loop_exact(
    const bf16* __restrict__ A,
    const uint8_t* __restrict__ w_row,
    const uint8_t* __restrict__ s_row_bytes,
    int K, int lane,
    float (&acc)[M_EXACT]) {
  constexpr bool IS_W6 = ModeTraits<MODE>::is_w6;
  constexpr bool IS_ASYM = ModeTraits<MODE>::is_asym;
  constexpr int G_SH = ModeTraits<MODE>::group_sh;

  const uint8_t* w_hi_row = IS_W6 ? (w_row + (K >> 1)) : nullptr;
  const int col0 = lane * 16;

  uint2 w_lo_cur = (col0 < K) ? ld_w_nc256_v2(w_row + (col0 >> 1)) : make_uint2(0u, 0u);
  uint32_t w_hi_cur = (IS_W6 && col0 < K) ? ld_w_nc256_u1(w_hi_row + (col0 >> 2)) : 0u;
  uint32_t s_cur = 0u;
  if (col0 < K) {
    const int g0 = col0 >> G_SH;
    s_cur = IS_ASYM
        ? __ldg(reinterpret_cast<const uint32_t*>(s_row_bytes) + g0)
        : static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(s_row_bytes) + g0));
  }
  pdl_wait();

#pragma unroll
  for (int b = 0; b < M_EXACT; ++b) acc[b] = 0.0f;

  for (int col = col0; col < K; col += 512) {
    const int col_next = col + 512;
    uint2 w_lo_nxt = make_uint2(0u, 0u);
    uint32_t w_hi_nxt = 0u;
    uint32_t s_nxt = 0u;
    if (col_next < K) {
      w_lo_nxt = ld_w_nc256_v2(w_row + (col_next >> 1));
      if constexpr (IS_W6) {
        w_hi_nxt = ld_w_nc256_u1(w_hi_row + (col_next >> 2));
      }
      const int gn = col_next >> G_SH;
      s_nxt = IS_ASYM
          ? __ldg(reinterpret_cast<const uint32_t*>(s_row_bytes) + gn)
          : static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(s_row_bytes) + gn));
    }

    const float sc = __uint_as_float(s_cur << 16);
    const float zp = IS_ASYM ? __uint_as_float(s_cur & 0xFFFF0000u) : 0.0f;
    const u32x8 wp = unpack_16_to_bf16x2<MODE>(w_lo_cur.x, w_lo_cur.y, w_hi_cur);
    u32x8 xv_cur = ld_x_v8(A + col);
#pragma unroll
    for (int b = 0; b < M_EXACT; ++b) {
      u32x8 xv_nxt;
      if constexpr (M_EXACT > 1) {
        if (b + 1 < M_EXACT) {
          xv_nxt = ld_x_v8(A + static_cast<int64_t>(b + 1) * K + col);
        }
      }
      float dg = 0.0f, sa = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float a0 = __uint_as_float(xv_cur.v[i] << 16);
        const float a1 = __uint_as_float(xv_cur.v[i] & 0xFFFF0000u);
        dg = fmaf(__uint_as_float(wp.v[i] << 16), a0, dg);
        dg = fmaf(__uint_as_float(wp.v[i] & 0xFFFF0000u), a1, dg);
        if constexpr (IS_ASYM) sa += a0 + a1;
      }
      acc[b] = fmaf(dg, sc, acc[b]);
      if constexpr (IS_ASYM) acc[b] = fmaf(sa, zp, acc[b]);
      if constexpr (M_EXACT > 1) {
        if (b + 1 < M_EXACT) xv_cur = xv_nxt;
      }
    }

    w_lo_cur = w_lo_nxt;
    w_hi_cur = w_hi_nxt;
    s_cur = s_nxt;
  }
}

template <int MODE, int M_EXACT>
__device__ __forceinline__ void run_lowbit_gemv_exact_pdl(
    const bf16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const void* __restrict__ S,
    bf16* __restrict__ C,
    int M, int N, int K) {
  constexpr int N_CTA = 8;
  if (M <= 0 || N <= 0 || K <= 0) {
    pdl_wait();
    pdl_launch_dependents();
    return;
  }
  if (M != M_EXACT || !is_lowbit_gemv_fast_aligned(A, W, K)) {
    fallback_lowbit_gemv_bf16<MODE>(A, W, S, C, M, N, K, N_CTA);
    return;
  }

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int n = blockIdx.x * N_CTA + warp;
  if (n >= N) {
    pdl_wait();
    pdl_launch_dependents();
    return;
  }

  const int64_t row_w_bytes = ModeTraits<MODE>::is_w6
      ? ((static_cast<int64_t>(K) * 3) >> 2)
      : (static_cast<int64_t>(K) >> 1);
  const int k_groups = K >> ModeTraits<MODE>::group_sh;
  const int64_t row_s_bytes = static_cast<int64_t>(k_groups) * (ModeTraits<MODE>::is_asym ? 4 : 2);
  const uint8_t* w_row = W + static_cast<int64_t>(n) * row_w_bytes;
  const uint8_t* s_row = reinterpret_cast<const uint8_t*>(S) + static_cast<int64_t>(n) * row_s_bytes;

  float acc[M_EXACT];
  lowbit_gemv_row_loop_exact<MODE, M_EXACT>(A, w_row, s_row, K, lane, acc);

  pdl_launch_dependents();

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
    for (int b = 0; b < M_EXACT; ++b) {
      acc[b] += __shfl_down_sync(0xFFFFFFFFu, acc[b], off);
    }
  }
  if (lane == 0) {
#pragma unroll
    for (int b = 0; b < M_EXACT; ++b) {
      C[static_cast<int64_t>(b) * N + n] = __float2bfloat16_rn(acc[b]);
    }
  }
}

template <int MODE>
__device__ __forceinline__ void lowbit_gemv_row_loop_var8(
    const bf16* __restrict__ A,
    const uint8_t* __restrict__ w_row,
    const uint8_t* __restrict__ s_row_bytes,
    int M, int K, int lane,
    float (&acc)[8]) {
  constexpr bool IS_W6 = ModeTraits<MODE>::is_w6;
  constexpr bool IS_ASYM = ModeTraits<MODE>::is_asym;
  constexpr int G_SH = ModeTraits<MODE>::group_sh;

  const uint8_t* w_hi_row = IS_W6 ? (w_row + (K >> 1)) : nullptr;
  const int col0 = lane * 16;

  uint2 w_lo_cur = (col0 < K) ? ld_w_nc256_v2(w_row + (col0 >> 1)) : make_uint2(0u, 0u);
  uint32_t w_hi_cur = (IS_W6 && col0 < K) ? ld_w_nc256_u1(w_hi_row + (col0 >> 2)) : 0u;
  uint32_t s_cur = 0u;
  if (col0 < K) {
    const int g0 = col0 >> G_SH;
    s_cur = IS_ASYM
        ? __ldg(reinterpret_cast<const uint32_t*>(s_row_bytes) + g0)
        : static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(s_row_bytes) + g0));
  }
  pdl_wait();

#pragma unroll
  for (int b = 0; b < 8; ++b) acc[b] = 0.0f;

  for (int col = col0; col < K; col += 512) {
    const int col_next = col + 512;
    uint2 w_lo_nxt = make_uint2(0u, 0u);
    uint32_t w_hi_nxt = 0u;
    uint32_t s_nxt = 0u;
    if (col_next < K) {
      w_lo_nxt = ld_w_nc256_v2(w_row + (col_next >> 1));
      if constexpr (IS_W6) {
        w_hi_nxt = ld_w_nc256_u1(w_hi_row + (col_next >> 2));
      }
      const int gn = col_next >> G_SH;
      s_nxt = IS_ASYM
          ? __ldg(reinterpret_cast<const uint32_t*>(s_row_bytes) + gn)
          : static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(s_row_bytes) + gn));
    }

    const float sc = __uint_as_float(s_cur << 16);
    const float zp = IS_ASYM ? __uint_as_float(s_cur & 0xFFFF0000u) : 0.0f;
    const u32x8 wp = unpack_16_to_bf16x2<MODE>(w_lo_cur.x, w_lo_cur.y, w_hi_cur);
#pragma unroll
    for (int b = 0; b < 8; ++b) {
      if (b < M) {
        const u32x8 xv = ld_x_v8(A + static_cast<int64_t>(b) * K + col);
        float dg = 0.0f, sa = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float a0 = __uint_as_float(xv.v[i] << 16);
          const float a1 = __uint_as_float(xv.v[i] & 0xFFFF0000u);
          dg = fmaf(__uint_as_float(wp.v[i] << 16), a0, dg);
          dg = fmaf(__uint_as_float(wp.v[i] & 0xFFFF0000u), a1, dg);
          if constexpr (IS_ASYM) sa += a0 + a1;
        }
        acc[b] = fmaf(dg, sc, acc[b]);
        if constexpr (IS_ASYM) acc[b] = fmaf(sa, zp, acc[b]);
      }
    }

    w_lo_cur = w_lo_nxt;
    w_hi_cur = w_hi_nxt;
    s_cur = s_nxt;
  }
}

template <int MODE>
__device__ __forceinline__ void run_lowbit_gemv_var8_pdl(
    const bf16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const void* __restrict__ S,
    bf16* __restrict__ C,
    int M, int N, int K) {
  constexpr int N_CTA = 8;
  if (M <= 0 || N <= 0 || K <= 0) {
    pdl_wait();
    pdl_launch_dependents();
    return;
  }
  if (M > 8 || !is_lowbit_gemv_fast_aligned(A, W, K)) {
    fallback_lowbit_gemv_bf16<MODE>(A, W, S, C, M, N, K, N_CTA);
    return;
  }

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int n = blockIdx.x * N_CTA + warp;
  if (n >= N) {
    pdl_wait();
    pdl_launch_dependents();
    return;
  }

  const int64_t row_w_bytes = ModeTraits<MODE>::is_w6
      ? ((static_cast<int64_t>(K) * 3) >> 2)
      : (static_cast<int64_t>(K) >> 1);
  const int k_groups = K >> ModeTraits<MODE>::group_sh;
  const int64_t row_s_bytes = static_cast<int64_t>(k_groups) * (ModeTraits<MODE>::is_asym ? 4 : 2);
  const uint8_t* w_row = W + static_cast<int64_t>(n) * row_w_bytes;
  const uint8_t* s_row = reinterpret_cast<const uint8_t*>(S) + static_cast<int64_t>(n) * row_s_bytes;

  float acc[8];
  lowbit_gemv_row_loop_var8<MODE>(A, w_row, s_row, M, K, lane, acc);

  pdl_launch_dependents();

#pragma unroll
  for (int b = 0; b < 8; ++b) {
    if (b < M) {
      float v = acc[b];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
      }
      if (lane == 0) {
        C[static_cast<int64_t>(b) * N + n] = __float2bfloat16_rn(v);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 256-bit `v8.b32` (K_STEP = 512) GEMV Prototype for GB10 Burst-Size A/B Test
// (8 lanes/row x 32B lo4 = 256B + 8 lanes x 16B hi2 = 128B -> 384B/qw for W6)
// ---------------------------------------------------------------------------
template <int MODE, int M_EXACT>
__device__ __forceinline__ void run_lowbit_gemv_v8_exact_pdl(
    const bf16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const bf16* __restrict__ S,
    bf16* __restrict__ C,
    int M, int N, int K) {
  constexpr bool IS_W6 = ModeTraits<MODE>::is_w6;
  constexpr int N_CTA = 8;
  if (M != M_EXACT || (K & 511) != 0 || ((reinterpret_cast<uintptr_t>(W) & 31u) != 0u)) {
    fallback_lowbit_gemv_bf16<MODE>(A, W, S, C, M, N, K, N_CTA);
    return;
  }

  const int tid = threadIdx.x;
  const int qw = tid >> 3;
  const int lane8 = tid & 7;
  const int n_cta = blockIdx.x * N_CTA;
  const int n = n_cta + qw;
  if (n >= N) {
    pdl_wait();
    pdl_launch_dependents();
    return;
  }

  const int64_t row_w_bytes = IS_W6 ? ((static_cast<int64_t>(K) * 3) >> 2) : (static_cast<int64_t>(K) >> 1);
  const int k_groups = K >> 7;
  const uint8_t* w_row = W + static_cast<int64_t>(n) * row_w_bytes;
  const uint8_t* w_hi_row = IS_W6 ? (w_row + (K >> 1)) : nullptr;
  const uint16_t* s_row = reinterpret_cast<const uint16_t*>(S + static_cast<int64_t>(n) * k_groups);
  const int w_lo_off0 = lane8 * 32;
  const int w_hi_off0 = lane8 * 16;
  const int s_lane_off = lane8 >> 1;

  u32x8 wlo_cur = ld_w_nc256_v8(w_row + w_lo_off0);
  uint4 whi_cur = IS_W6 ? ld_w_nc256_v4(w_hi_row + w_hi_off0) : make_uint4(0u, 0u, 0u, 0u);
  uint16_t s_cur = __ldg(s_row + s_lane_off);
  pdl_wait();

  float acc[M_EXACT];
#pragma unroll
  for (int b = 0; b < M_EXACT; ++b) acc[b] = 0.0f;

  const int col0 = lane8 * 64;
  for (int k = 0; k < K; k += 512) {
    const int k_next = k + 512;
    u32x8 wlo_nxt = {};
    uint4 whi_nxt = make_uint4(0u, 0u, 0u, 0u);
    uint16_t s_nxt = 0u;
    if (k_next < K) {
      wlo_nxt = ld_w_nc256_v8(w_row + (k_next >> 1) + w_lo_off0);
      if constexpr (IS_W6) whi_nxt = ld_w_nc256_v4(w_hi_row + (k_next >> 2) + w_hi_off0);
      s_nxt = __ldg(s_row + (k_next >> 7) + s_lane_off);
    }

    const float sc = __uint_as_float(static_cast<uint32_t>(s_cur) << 16);
    const uint32_t hi_w[8] = {
        whi_cur.x, whi_cur.x >> 8, whi_cur.y, whi_cur.y >> 8,
        whi_cur.z, whi_cur.z >> 8, whi_cur.w, whi_cur.w >> 8};
    const int col = k + col0;

#pragma unroll
    for (int q = 0; q < 8; ++q) {
      const uint4 wp = unpack_8_to_bf16x2<MODE>(wlo_cur.v[q], hi_w[q]);
      const uint32_t wp_v[4] = {wp.x, wp.y, wp.z, wp.w};
      const int c_off = col + q * 8;
#pragma unroll
      for (int b = 0; b < M_EXACT; ++b) {
        const uint4 xv = ld_x_v4(A + static_cast<int64_t>(b) * K + c_off);
        const uint32_t xv_v[4] = {xv.x, xv.y, xv.z, xv.w};
        float dg = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          dg = fmaf(__uint_as_float(wp_v[i] << 16), __uint_as_float(xv_v[i] << 16), dg);
          dg = fmaf(__uint_as_float(wp_v[i] & 0xFFFF0000u), __uint_as_float(xv_v[i] & 0xFFFF0000u), dg);
        }
        acc[b] = fmaf(dg, sc, acc[b]);
      }
    }
    wlo_cur = wlo_nxt; whi_cur = whi_nxt; s_cur = s_nxt;
  }

  pdl_launch_dependents();

  const uint32_t qw_mask = 0xFFu << (tid & 24);
#pragma unroll
  for (int off = 4; off > 0; off >>= 1) {
#pragma unroll
    for (int b = 0; b < M_EXACT; ++b) {
      acc[b] += __shfl_down_sync(qw_mask, acc[b], off, 8);
    }
  }
  if (lane8 == 0) {
#pragma unroll
    for (int b = 0; b < M_EXACT; ++b) {
      C[static_cast<int64_t>(b) * N + n] = __float2bfloat16_rn(acc[b]);
    }
  }
}

// ===========================================================================
// SMEM-Buffered Coalesced W4A16 & W6A16 MMA Kernels (M = 9..16, 17..32; PDL)
// Block = 128 (WARPS_K = 4, K_STEP = 256 -> exact divisor of ALL K in 768..6144),
// BN = 16 (N_TILES = 2), zero-spill streaming unpack interleaved with HMMA.
// ===========================================================================

__device__ __forceinline__ float sum_bf16_v8_k64(const u32x8& x) {
  float s = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    s += __uint_as_float(x.v[i] << 16) + __uint_as_float(x.v[i] & 0xFFFF0000u);
  }
  s += __shfl_xor_sync(0xFFFFFFFFu, s, 1, 4);
  s += __shfl_xor_sync(0xFFFFFFFFu, s, 2, 4);
  return s;
}

template <int N_TILES>
struct MmaLoadTypes;

template <>
struct MmaLoadTypes<1> {
  using LoT = uint2;
  using HiT = uint32_t;
  static __device__ __forceinline__ LoT zero_lo() { return make_uint2(0u, 0u); }
  static __device__ __forceinline__ HiT zero_hi() { return 0u; }
  static __device__ __forceinline__ LoT ld_lo(const uint8_t* p, int ld_l) {
    return ld_w_nc256_v2(p + ld_l * 8);
  }
  static __device__ __forceinline__ HiT ld_hi(const uint8_t* p, int ld_l) {
    return ld_w_nc256_u1(p + ld_l * 4);
  }
  static __device__ __forceinline__ void st_lo(uint32_t* row, int ld_l, LoT v) {
    *reinterpret_cast<uint2*>(row + ld_l * 2) = v;
  }
  static __device__ __forceinline__ void st_hi(uint32_t* row, int ld_l, HiT v) {
    row[ld_l] = v;
  }
};

template <>
struct MmaLoadTypes<2> {
  using LoT = uint4;
  using HiT = uint2;
  static __device__ __forceinline__ LoT zero_lo() { return make_uint4(0u, 0u, 0u, 0u); }
  static __device__ __forceinline__ HiT zero_hi() { return make_uint2(0u, 0u); }
  static __device__ __forceinline__ LoT ld_lo(const uint8_t* p, int ld_l) {
    return ld_w_nc256_v4(p + ld_l * 16);
  }
  static __device__ __forceinline__ HiT ld_hi(const uint8_t* p, int ld_l) {
    return ld_w_nc256_v2(p + ld_l * 8);
  }
  static __device__ __forceinline__ void st_lo(uint32_t* row, int ld_l, LoT v) {
    *reinterpret_cast<uint4*>(row + ld_l * 4) = v;
  }
  static __device__ __forceinline__ void st_hi(uint32_t* row, int ld_l, HiT v) {
    *reinterpret_cast<uint2*>(row + ld_l * 2) = v;
  }
};

template <int MODE, int M_TILES, int N_TILES, bool M_LE_8 = false>
__device__ __forceinline__ void run_lowbit_mma_bf16_pdl(
    const bf16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const void* __restrict__ S,
    bf16* __restrict__ C,
    int M, int N, int K) {
  constexpr bool IS_W6 = ModeTraits<MODE>::is_w6;
  constexpr bool IS_ASYM = ModeTraits<MODE>::is_asym;
  constexpr int G_SH = ModeTraits<MODE>::group_sh;
  constexpr int GRPS_PER_STEP = 256 >> G_SH;
  constexpr int M_CAP = M_LE_8 ? 8 : (M_TILES * 16);
  constexpr int WARPS_K = 4;
  constexpr int K_STEP = 256;
  constexpr int BN = N_TILES * 8;
  using LT = MmaLoadTypes<N_TILES>;

  if (M <= 0 || N <= 0 || K <= 0) {
    pdl_wait();
    pdl_launch_dependents();
    return;
  }
  if (!is_lowbit_fast_aligned(A, W, K)) {
    fallback_lowbit_gemv_bf16<MODE>(A, W, S, C, M, N, K, BN);
    return;
  }

  const int num_tiles = (N + BN - 1) / BN;
  if (static_cast<int>(blockIdx.x) >= num_tiles) {
    pdl_wait();
    pdl_launch_dependents();
    return;
  }

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int ld_r = (N_TILES == 1) ? (tid >> 4) : (tid >> 3);
  const int ld_l = (N_TILES == 1) ? (tid & 15) : (tid & 7);

  __shared__ alignas(16) uint32_t s_Wlo[2][BN][36];
  __shared__ alignas(16) uint32_t s_Whi[IS_W6 ? 2 : 1][IS_W6 ? BN : 1][IS_W6 ? 20 : 1];
  __shared__ alignas(16) uint32_t s_S[2][BN][4];
  __shared__ float4 s_red[WARPS_K - 1][M_TILES][32];

  const int k_iters = K >> 8;
  const uint32_t row_w_bytes = IS_W6
      ? ((static_cast<uint32_t>(K) * 3u) >> 2)
      : (static_cast<uint32_t>(K) >> 1);

  const int first_row = static_cast<int>(blockIdx.x) * BN + ld_r;
  typename LT::LoT wlo_cur = LT::zero_lo();
  typename LT::HiT whi_cur = LT::zero_hi();
  if (first_row < N) {
    const uint8_t* w0 = W + static_cast<int64_t>(first_row) * row_w_bytes;
    wlo_cur = LT::ld_lo(w0, ld_l);
    if constexpr (IS_W6) whi_cur = LT::ld_hi(w0 + (K >> 1), ld_l);
  }
  pdl_wait();

  for (int m_base = 0; m_base < M; m_base += M_CAP) {
    const int m_rem = M - m_base;
    const bf16* a_base = A + static_cast<int64_t>(m_base) * K + t * 16;

    for (int tile = static_cast<int>(blockIdx.x); tile < num_tiles; tile += static_cast<int>(gridDim.x)) {
      const int n_base = tile * BN;
      const int ld_row = n_base + ld_r;
      const bool ld_ok = (ld_row < N);
      const uint8_t* w_ld_row = W + static_cast<int64_t>(ld_row) * row_w_bytes;

      float acc[M_TILES][N_TILES][4];
#pragma unroll
      for (int mt = 0; mt < M_TILES; ++mt) {
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
          acc[mt][nt][0] = 0.0f; acc[mt][nt][1] = 0.0f;
          acc[mt][nt][2] = 0.0f; acc[mt][nt][3] = 0.0f;
        }
      }

      for (int it = 0; it < k_iters; ++it) {
        const int stg = it & 1;
        LT::st_lo(&s_Wlo[stg][ld_r][0], ld_l, wlo_cur);
        if constexpr (IS_W6) {
          LT::st_hi(&s_Whi[stg][ld_r][0], ld_l, whi_cur);
        }
        if (ld_l < GRPS_PER_STEP) {
          uint32_t sv = 0u;
          if (ld_ok) {
            const int64_t s_off = static_cast<int64_t>(ld_row) * (K >> G_SH) + (it << (8 - G_SH)) + ld_l;
            sv = IS_ASYM
                ? __ldg(reinterpret_cast<const uint32_t*>(S) + s_off)
                : static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(S) + s_off));
          }
          s_S[stg][ld_r][ld_l] = sv;
        }
        __syncthreads();

        wlo_cur = LT::zero_lo();
        whi_cur = LT::zero_hi();
        if (it + 1 < k_iters) {
          if (ld_ok) {
            const int kn = (it + 1) << 8;
            wlo_cur = LT::ld_lo(w_ld_row + (kn >> 1), ld_l);
            if constexpr (IS_W6) {
              whi_cur = LT::ld_hi(w_ld_row + (K >> 1) + (kn >> 2), ld_l);
            }
          }
        } else {
          const int next_tile = tile + static_cast<int>(gridDim.x);
          const int pf_tile = (next_tile < num_tiles)
              ? next_tile
              : ((m_base + M_CAP < M) ? static_cast<int>(blockIdx.x) : -1);
          const int pf_row = (pf_tile >= 0) ? (pf_tile * BN + ld_r) : N;
          if (pf_row < N) {
            const uint8_t* wp = W + static_cast<int64_t>(pf_row) * row_w_bytes;
            wlo_cur = LT::ld_lo(wp, ld_l);
            if constexpr (IS_W6) whi_cur = LT::ld_hi(wp + (K >> 1), ld_l);
          }
        }

        const int k = it * K_STEP + (warp << 6);
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
          const int m0 = mt * 16 + g;
          const u32x8 x0 = (m0 < m_rem) ? ld_x_v8(a_base + static_cast<int64_t>(m0) * K + k) : u32x8{};
          u32x8 x1 = {};
          if constexpr (!M_LE_8) {
            const int m1 = m0 + 8;
            if (m1 < m_rem) x1 = ld_x_v8(a_base + static_cast<int64_t>(m1) * K + k);
          }
          float sa0 = 0.0f, sa1 = 0.0f;
          if constexpr (IS_ASYM) {
            sa0 = sum_bf16_v8_k64(x0);
            if constexpr (!M_LE_8) sa1 = sum_bf16_v8_k64(x1);
          }
#pragma unroll
          for (int nt = 0; nt < N_TILES; ++nt) {
            const int r = nt * 8 + g;
            const uint2 wlo = *reinterpret_cast<const uint2*>(&s_Wlo[stg][r][warp * 8 + t * 2]);
            const uint32_t whi = IS_W6 ? s_Whi[stg][r][warp * 4 + t] : 0u;
            float it_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if constexpr (M_LE_8) {
              mma_v8_unpack_step_m8<MODE>(it_acc, x0, wlo.x, wlo.y, whi);
            } else {
              mma_v8_unpack_step<MODE>(it_acc, x0, x1, wlo.x, wlo.y, whi);
            }

            const int r0 = nt * 8 + 2 * t;
            const int gw = (G_SH == 7) ? (warp >> 1) : warp;
            const uint32_t sr0 = s_S[stg][r0][gw];
            const uint32_t sr1 = s_S[stg][r0 + 1][gw];
            const float sc0 = __uint_as_float(sr0 << 16);
            const float sc1 = __uint_as_float(sr1 << 16);
            acc[mt][nt][0] = fmaf(it_acc[0], sc0, acc[mt][nt][0]);
            acc[mt][nt][1] = fmaf(it_acc[1], sc1, acc[mt][nt][1]);
            if constexpr (!M_LE_8) {
              acc[mt][nt][2] = fmaf(it_acc[2], sc0, acc[mt][nt][2]);
              acc[mt][nt][3] = fmaf(it_acc[3], sc1, acc[mt][nt][3]);
            }
            if constexpr (IS_ASYM) {
              const float zp0 = __uint_as_float(sr0 & 0xFFFF0000u);
              const float zp1 = __uint_as_float(sr1 & 0xFFFF0000u);
              acc[mt][nt][0] = fmaf(sa0, zp0, acc[mt][nt][0]);
              acc[mt][nt][1] = fmaf(sa0, zp1, acc[mt][nt][1]);
              if constexpr (!M_LE_8) {
                acc[mt][nt][2] = fmaf(sa1, zp0, acc[mt][nt][2]);
                acc[mt][nt][3] = fmaf(sa1, zp1, acc[mt][nt][3]);
              }
            }
          }
        }
      }

      const bool is_last = (m_base + M_CAP >= M) && (tile + static_cast<int>(gridDim.x) >= num_tiles);
      const bool c_align4 = ((N & 1) == 0) && ((reinterpret_cast<uintptr_t>(C) & 3u) == 0u);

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
                acc[mt][nt][0] += v.x; acc[mt][nt][1] += v.y;
                if constexpr (!M_LE_8) {
                  acc[mt][nt][2] += v.z; acc[mt][nt][3] += v.w;
                }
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
              if constexpr (!M_LE_8) {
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
        }
        if (nt + 1 < N_TILES || !is_last) {
          __syncthreads();
        }
      }
    }
  }
}

// ===========================================================================
// Fused Shared-Expert Gate+Up + Bailing V3 Clamped SwiGLU (W4 & W6, PDL)
// Grid: [ceil(inter / 8), 1, 1] (96 CTAs = 2 waves for inter=768), Block: [64, 1, 1]
// 8-weight sub-steps (`uint4` 16B activation loads) -> low registers & high occupancy!
// ===========================================================================

template <int MODE>
__device__ __noinline__ void fallback_lowbit_sh_gu_swiglu(
    const bf16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const void* __restrict__ S,
    bf16* __restrict__ C,
    int M, int inter, int K, float limit,
    int j_cta_stride) {
  pdl_wait();
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int warps = blockDim.x >> 5;
  const int k_groups = K >> ModeTraits<MODE>::group_sh;
  const int64_t row_w_bytes = ModeTraits<MODE>::is_w6
      ? ((static_cast<int64_t>(K) * 3) >> 2)
      : (static_cast<int64_t>(K) >> 1);
  const int64_t row_s_bytes = static_cast<int64_t>(k_groups) * (ModeTraits<MODE>::is_asym ? 4 : 2);
  const int j_start = blockIdx.x * j_cta_stride + warp;
  const int j_end = blockIdx.x * j_cta_stride + j_cta_stride;

  for (int j = j_start; j < j_end; j += warps) {
    if (j >= inter) break;
    const uint8_t* wg = W + static_cast<int64_t>(j) * row_w_bytes;
    const uint8_t* wu = W + static_cast<int64_t>(inter + j) * row_w_bytes;
    const uint8_t* sg = reinterpret_cast<const uint8_t*>(S) + static_cast<int64_t>(j) * row_s_bytes;
    const uint8_t* su = reinterpret_cast<const uint8_t*>(S) + static_cast<int64_t>(inter + j) * row_s_bytes;

    for (int b = 0; b < M; ++b) {
      const bf16* a_row = A + static_cast<int64_t>(b) * K;
      float acc_g = 0.0f, acc_u = 0.0f;
      for (int col = lane * 16; col < K; col += 512) {
        const int g = col >> ModeTraits<MODE>::group_sh;
        float sc_g, zp_g = 0.0f, sc_u, zp_u = 0.0f;
        if constexpr (ModeTraits<MODE>::is_asym) {
          const uint32_t szg = reinterpret_cast<const uint32_t*>(sg)[g];
          const uint32_t szu = reinterpret_cast<const uint32_t*>(su)[g];
          sc_g = __uint_as_float(szg << 16); zp_g = __uint_as_float(szg & 0xFFFF0000u);
          sc_u = __uint_as_float(szu << 16); zp_u = __uint_as_float(szu & 0xFFFF0000u);
        } else {
          sc_g = __bfloat162float(reinterpret_cast<const bf16*>(sg)[g]);
          sc_u = __bfloat162float(reinterpret_cast<const bf16*>(su)[g]);
        }
        const uint32_t* wgl = reinterpret_cast<const uint32_t*>(wg);
        const uint32_t* wgh = reinterpret_cast<const uint32_t*>(wg + (K >> 1));
        const uint32_t* wul = reinterpret_cast<const uint32_t*>(wu);
        const uint32_t* wuh = reinterpret_cast<const uint32_t*>(wu + (K >> 1));
        const u32x8 pg = unpack_16_to_bf16x2<MODE>(wgl[col >> 3], wgl[(col >> 3) + 1],
            ModeTraits<MODE>::is_w6 ? wgh[col >> 4] : 0u);
        const u32x8 pu = unpack_16_to_bf16x2<MODE>(wul[col >> 3], wul[(col >> 3) + 1],
            ModeTraits<MODE>::is_w6 ? wuh[col >> 4] : 0u);
        float dg = 0.0f, du = 0.0f, sa = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float a0 = __bfloat162float(a_row[col + 2 * i + 0]);
          const float a1 = __bfloat162float(a_row[col + 2 * i + 1]);
          dg = fmaf(__uint_as_float(pg.v[i] << 16), a0, dg);
          du = fmaf(__uint_as_float(pu.v[i] << 16), a0, du);
          dg = fmaf(__uint_as_float(pg.v[i] & 0xFFFF0000u), a1, dg);
          du = fmaf(__uint_as_float(pu.v[i] & 0xFFFF0000u), a1, du);
          if constexpr (ModeTraits<MODE>::is_asym) sa += a0 + a1;
        }
        acc_g = fmaf(dg, sc_g, acc_g);
        acc_u = fmaf(du, sc_u, acc_u);
        if constexpr (ModeTraits<MODE>::is_asym) {
          acc_g = fmaf(sa, zp_g, acc_g);
          acc_u = fmaf(sa, zp_u, acc_u);
        }
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        acc_g += __shfl_down_sync(0xFFFFFFFFu, acc_g, off);
        acc_u += __shfl_down_sync(0xFFFFFFFFu, acc_u, off);
      }
      if (lane == 0) {
        C[static_cast<int64_t>(b) * inter + j] = apply_bailing_swiglu_bf16(acc_g, acc_u, limit);
      }
    }
  }
  pdl_launch_dependents();
}

template <int MODE, int M_EXACT>
__device__ __forceinline__ void run_lowbit_sh_gu_swiglu_exact_pdl(
    const bf16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const void* __restrict__ S,
    bf16* __restrict__ C,
    int M, int inter, int K, float limit) {
  constexpr bool IS_W6 = ModeTraits<MODE>::is_w6;
  constexpr bool IS_ASYM = ModeTraits<MODE>::is_asym;
  constexpr int G_SH = ModeTraits<MODE>::group_sh;
  constexpr int J_CTA = 4;

  if (M <= 0 || inter <= 0 || K <= 0) {
    pdl_wait();
    pdl_launch_dependents();
    return;
  }
  if (M != M_EXACT || !is_lowbit_gemv_fast_aligned(A, W, K)) {
    fallback_lowbit_sh_gu_swiglu<MODE>(A, W, S, C, M, inter, K, limit, J_CTA);
    return;
  }

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int j = blockIdx.x * J_CTA + warp;
  if (j >= inter) {
    pdl_wait();
    pdl_launch_dependents();
    return;
  }

  const int64_t row_w_bytes = IS_W6
      ? ((static_cast<int64_t>(K) * 3) >> 2)
      : (static_cast<int64_t>(K) >> 1);
  const int k_groups = K >> G_SH;
  const int64_t row_s_bytes = static_cast<int64_t>(k_groups) * (IS_ASYM ? 4 : 2);
  const uint8_t* wg_row = W + static_cast<int64_t>(j) * row_w_bytes;
  const uint8_t* wu_row = W + static_cast<int64_t>(inter + j) * row_w_bytes;
  const uint8_t* wg_hi_row = IS_W6 ? (wg_row + (K >> 1)) : nullptr;
  const uint8_t* wu_hi_row = IS_W6 ? (wu_row + (K >> 1)) : nullptr;
  const uint8_t* sg_row = reinterpret_cast<const uint8_t*>(S) + static_cast<int64_t>(j) * row_s_bytes;
  const uint8_t* su_row = reinterpret_cast<const uint8_t*>(S) + static_cast<int64_t>(inter + j) * row_s_bytes;

  const int col0 = lane * 16;
  uint2 wgl_cur = (col0 < K) ? ld_w_nc256_v2(wg_row + (col0 >> 1)) : make_uint2(0u, 0u);
  uint2 wul_cur = (col0 < K) ? ld_w_nc256_v2(wu_row + (col0 >> 1)) : make_uint2(0u, 0u);
  uint32_t wgh_cur = (IS_W6 && col0 < K) ? ld_w_nc256_u1(wg_hi_row + (col0 >> 2)) : 0u;
  uint32_t wuh_cur = (IS_W6 && col0 < K) ? ld_w_nc256_u1(wu_hi_row + (col0 >> 2)) : 0u;
  uint32_t sg_cur = 0u, su_cur = 0u;
  if (col0 < K) {
    const int g0 = col0 >> G_SH;
    sg_cur = IS_ASYM
        ? __ldg(reinterpret_cast<const uint32_t*>(sg_row) + g0)
        : static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(sg_row) + g0));
    su_cur = IS_ASYM
        ? __ldg(reinterpret_cast<const uint32_t*>(su_row) + g0)
        : static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(su_row) + g0));
  }
  pdl_wait();

  float acc_g[M_EXACT];
  float acc_u[M_EXACT];
#pragma unroll
  for (int b = 0; b < M_EXACT; ++b) {
    acc_g[b] = 0.0f;
    acc_u[b] = 0.0f;
  }

  for (int col = col0; col < K; col += 512) {
    const int col_next = col + 512;
    uint2 wgl_nxt = make_uint2(0u, 0u);
    uint2 wul_nxt = make_uint2(0u, 0u);
    uint32_t wgh_nxt = 0u, wuh_nxt = 0u;
    uint32_t sg_nxt = 0u, su_nxt = 0u;
    if (col_next < K) {
      wgl_nxt = ld_w_nc256_v2(wg_row + (col_next >> 1));
      wul_nxt = ld_w_nc256_v2(wu_row + (col_next >> 1));
      if constexpr (IS_W6) {
        wgh_nxt = ld_w_nc256_u1(wg_hi_row + (col_next >> 2));
        wuh_nxt = ld_w_nc256_u1(wu_hi_row + (col_next >> 2));
      }
      const int gn = col_next >> G_SH;
      sg_nxt = IS_ASYM
          ? __ldg(reinterpret_cast<const uint32_t*>(sg_row) + gn)
          : static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(sg_row) + gn));
      su_nxt = IS_ASYM
          ? __ldg(reinterpret_cast<const uint32_t*>(su_row) + gn)
          : static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(su_row) + gn));
    }

    const float sc_g = __uint_as_float(sg_cur << 16);
    const float zp_g = IS_ASYM ? __uint_as_float(sg_cur & 0xFFFF0000u) : 0.0f;
    const float sc_u = __uint_as_float(su_cur << 16);
    const float zp_u = IS_ASYM ? __uint_as_float(su_cur & 0xFFFF0000u) : 0.0f;

    const u32x8 pg = unpack_16_to_bf16x2<MODE>(wgl_cur.x, wgl_cur.y, wgh_cur);
    const u32x8 pu = unpack_16_to_bf16x2<MODE>(wul_cur.x, wul_cur.y, wuh_cur);
    u32x8 xv_cur = ld_x_v8(A + col);
#pragma unroll
    for (int b = 0; b < M_EXACT; ++b) {
      u32x8 xv_nxt;
      if constexpr (M_EXACT > 1) {
        if (b + 1 < M_EXACT) {
          xv_nxt = ld_x_v8(A + static_cast<int64_t>(b + 1) * K + col);
        }
      }
      float dg = 0.0f, du = 0.0f, sa = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float a0 = __uint_as_float(xv_cur.v[i] << 16);
        const float a1 = __uint_as_float(xv_cur.v[i] & 0xFFFF0000u);
        dg = fmaf(__uint_as_float(pg.v[i] << 16), a0, dg);
        du = fmaf(__uint_as_float(pu.v[i] << 16), a0, du);
        dg = fmaf(__uint_as_float(pg.v[i] & 0xFFFF0000u), a1, dg);
        du = fmaf(__uint_as_float(pu.v[i] & 0xFFFF0000u), a1, du);
        if constexpr (IS_ASYM) sa += a0 + a1;
      }
      acc_g[b] = fmaf(dg, sc_g, acc_g[b]);
      acc_u[b] = fmaf(du, sc_u, acc_u[b]);
      if constexpr (IS_ASYM) {
        acc_g[b] = fmaf(sa, zp_g, acc_g[b]);
        acc_u[b] = fmaf(sa, zp_u, acc_u[b]);
      }
      if constexpr (M_EXACT > 1) {
        if (b + 1 < M_EXACT) xv_cur = xv_nxt;
      }
    }

    wgl_cur = wgl_nxt; wul_cur = wul_nxt;
    wgh_cur = wgh_nxt; wuh_cur = wuh_nxt;
    sg_cur = sg_nxt; su_cur = su_nxt;
  }

  pdl_launch_dependents();

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
    for (int b = 0; b < M_EXACT; ++b) {
      acc_g[b] += __shfl_down_sync(0xFFFFFFFFu, acc_g[b], off);
      acc_u[b] += __shfl_down_sync(0xFFFFFFFFu, acc_u[b], off);
    }
  }

  if (lane == 0) {
#pragma unroll
    for (int b = 0; b < M_EXACT; ++b) {
      C[static_cast<int64_t>(b) * inter + j] = apply_bailing_swiglu_bf16(acc_g[b], acc_u[b], limit);
    }
  }
}

template <int MODE>
__device__ __forceinline__ void run_lowbit_sh_gu_swiglu_var8_pdl(
    const bf16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const void* __restrict__ S,
    bf16* __restrict__ C,
    int M, int inter, int K, float limit) {
  constexpr bool IS_W6 = ModeTraits<MODE>::is_w6;
  constexpr bool IS_ASYM = ModeTraits<MODE>::is_asym;
  constexpr int G_SH = ModeTraits<MODE>::group_sh;
  constexpr int J_CTA = 4;

  if (M <= 0 || inter <= 0 || K <= 0) {
    pdl_wait();
    pdl_launch_dependents();
    return;
  }
  if (M > 8 || !is_lowbit_gemv_fast_aligned(A, W, K)) {
    fallback_lowbit_sh_gu_swiglu<MODE>(A, W, S, C, M, inter, K, limit, J_CTA);
    return;
  }

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int j = blockIdx.x * J_CTA + warp;
  if (j >= inter) {
    pdl_wait();
    pdl_launch_dependents();
    return;
  }

  const int64_t row_w_bytes = IS_W6
      ? ((static_cast<int64_t>(K) * 3) >> 2)
      : (static_cast<int64_t>(K) >> 1);
  const int k_groups = K >> G_SH;
  const int64_t row_s_bytes = static_cast<int64_t>(k_groups) * (IS_ASYM ? 4 : 2);
  const uint8_t* wg_row = W + static_cast<int64_t>(j) * row_w_bytes;
  const uint8_t* wu_row = W + static_cast<int64_t>(inter + j) * row_w_bytes;
  const uint8_t* wg_hi_row = IS_W6 ? (wg_row + (K >> 1)) : nullptr;
  const uint8_t* wu_hi_row = IS_W6 ? (wu_row + (K >> 1)) : nullptr;
  const uint8_t* sg_row = reinterpret_cast<const uint8_t*>(S) + static_cast<int64_t>(j) * row_s_bytes;
  const uint8_t* su_row = reinterpret_cast<const uint8_t*>(S) + static_cast<int64_t>(inter + j) * row_s_bytes;

  const int col0 = lane * 16;
  uint2 wgl_cur = (col0 < K) ? ld_w_nc256_v2(wg_row + (col0 >> 1)) : make_uint2(0u, 0u);
  uint2 wul_cur = (col0 < K) ? ld_w_nc256_v2(wu_row + (col0 >> 1)) : make_uint2(0u, 0u);
  uint32_t wgh_cur = (IS_W6 && col0 < K) ? ld_w_nc256_u1(wg_hi_row + (col0 >> 2)) : 0u;
  uint32_t wuh_cur = (IS_W6 && col0 < K) ? ld_w_nc256_u1(wu_hi_row + (col0 >> 2)) : 0u;
  uint32_t sg_cur = 0u, su_cur = 0u;
  if (col0 < K) {
    const int g0 = col0 >> G_SH;
    sg_cur = IS_ASYM
        ? __ldg(reinterpret_cast<const uint32_t*>(sg_row) + g0)
        : static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(sg_row) + g0));
    su_cur = IS_ASYM
        ? __ldg(reinterpret_cast<const uint32_t*>(su_row) + g0)
        : static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(su_row) + g0));
  }
  pdl_wait();

  float acc_g[8], acc_u[8];
#pragma unroll
  for (int b = 0; b < 8; ++b) { acc_g[b] = 0.0f; acc_u[b] = 0.0f; }

  for (int col = col0; col < K; col += 512) {
    const int col_next = col + 512;
    uint2 wgl_nxt = make_uint2(0u, 0u);
    uint2 wul_nxt = make_uint2(0u, 0u);
    uint32_t wgh_nxt = 0u, wuh_nxt = 0u;
    uint32_t sg_nxt = 0u, su_nxt = 0u;
    if (col_next < K) {
      wgl_nxt = ld_w_nc256_v2(wg_row + (col_next >> 1));
      wul_nxt = ld_w_nc256_v2(wu_row + (col_next >> 1));
      if constexpr (IS_W6) {
        wgh_nxt = ld_w_nc256_u1(wg_hi_row + (col_next >> 2));
        wuh_nxt = ld_w_nc256_u1(wu_hi_row + (col_next >> 2));
      }
      const int gn = col_next >> G_SH;
      sg_nxt = IS_ASYM
          ? __ldg(reinterpret_cast<const uint32_t*>(sg_row) + gn)
          : static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(sg_row) + gn));
      su_nxt = IS_ASYM
          ? __ldg(reinterpret_cast<const uint32_t*>(su_row) + gn)
          : static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(su_row) + gn));
    }

    const float sc_g = __uint_as_float(sg_cur << 16);
    const float zp_g = IS_ASYM ? __uint_as_float(sg_cur & 0xFFFF0000u) : 0.0f;
    const float sc_u = __uint_as_float(su_cur << 16);
    const float zp_u = IS_ASYM ? __uint_as_float(su_cur & 0xFFFF0000u) : 0.0f;

    const u32x8 pg = unpack_16_to_bf16x2<MODE>(wgl_cur.x, wgl_cur.y, wgh_cur);
    const u32x8 pu = unpack_16_to_bf16x2<MODE>(wul_cur.x, wul_cur.y, wuh_cur);
#pragma unroll
    for (int b = 0; b < 8; ++b) {
      if (b < M) {
        const u32x8 xv = ld_x_v8(A + static_cast<int64_t>(b) * K + col);
        float dg = 0.0f, du = 0.0f, sa = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float a0 = __uint_as_float(xv.v[i] << 16);
          const float a1 = __uint_as_float(xv.v[i] & 0xFFFF0000u);
          dg = fmaf(__uint_as_float(pg.v[i] << 16), a0, dg);
          du = fmaf(__uint_as_float(pu.v[i] << 16), a0, du);
          dg = fmaf(__uint_as_float(pg.v[i] & 0xFFFF0000u), a1, dg);
          du = fmaf(__uint_as_float(pu.v[i] & 0xFFFF0000u), a1, du);
          if constexpr (IS_ASYM) sa += a0 + a1;
        }
        acc_g[b] = fmaf(dg, sc_g, acc_g[b]);
        acc_u[b] = fmaf(du, sc_u, acc_u[b]);
        if constexpr (IS_ASYM) {
          acc_g[b] = fmaf(sa, zp_g, acc_g[b]);
          acc_u[b] = fmaf(sa, zp_u, acc_u[b]);
        }
      }
    }

    wgl_cur = wgl_nxt; wul_cur = wul_nxt;
    wgh_cur = wgh_nxt; wuh_cur = wuh_nxt;
    sg_cur = sg_nxt; su_cur = su_nxt;
  }

  pdl_launch_dependents();

#pragma unroll
  for (int b = 0; b < 8; ++b) {
    if (b < M) {
      float dg = acc_g[b], du = acc_u[b];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        dg += __shfl_down_sync(0xFFFFFFFFu, dg, off);
        du += __shfl_down_sync(0xFFFFFFFFu, du, off);
      }
      if (lane == 0) {
        C[static_cast<int64_t>(b) * inter + j] = apply_bailing_swiglu_bf16(dg, du, limit);
      }
    }
  }
}

// High-occupancy Fused `sh_gu_swiglu` MMA (Block = 256, WARPS_K = 8, K_STEP = 512, BN = 8).
// 96 CTAs x 8 warps = 16 active warps/SM (2x higher occupancy than block=128!),
// exact 256B lo4 + 128B hi2 coalesced bursts per row, 5 exact iters for K=2560.
template <int MODE, int M_TILES, bool M_LE_8 = false>
__device__ __forceinline__ void run_lowbit_sh_gu_swiglu_mma_pdl(
    const bf16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const void* __restrict__ S,
    bf16* __restrict__ C,
    int M, int inter, int K, float limit) {
  constexpr bool IS_W6 = ModeTraits<MODE>::is_w6;
  constexpr bool IS_ASYM = ModeTraits<MODE>::is_asym;
  constexpr int G_SH = ModeTraits<MODE>::group_sh;
  constexpr int GRPS_PER_STEP = 512 >> G_SH;
  constexpr int M_CAP = M_LE_8 ? 8 : (M_TILES * 16);
  constexpr int WARPS_K = 8;
  constexpr int K_STEP = 512;
  constexpr int BN = 8;

  if (M <= 0 || inter <= 0 || K <= 0) {
    pdl_wait();
    pdl_launch_dependents();
    return;
  }
  if ((K & 511) != 0 || ((reinterpret_cast<uintptr_t>(A) & 31u) != 0u) ||
      ((reinterpret_cast<uintptr_t>(W) & 15u) != 0u)) {
    fallback_lowbit_sh_gu_swiglu<MODE>(A, W, S, C, M, inter, K, limit, BN);
    return;
  }

  const int num_tiles = (inter + BN - 1) / BN;
  if (static_cast<int>(blockIdx.x) >= num_tiles) {
    pdl_wait();
    pdl_launch_dependents();
    return;
  }

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int hw = tid >> 4;
  const int lane16 = tid & 15;

  __shared__ alignas(16) uint32_t s_Wlo[2][16][68];
  __shared__ alignas(16) uint32_t s_Whi[IS_W6 ? 2 : 1][IS_W6 ? 16 : 1][IS_W6 ? 36 : 1];
  __shared__ alignas(16) uint32_t s_S[2][16][8];
  __shared__ float4 s_red[WARPS_K - 1][2][32];

  const int k0 = warp * 64;
  const int grp_w = (G_SH == 7) ? (warp >> 1) : warp;
  const int k_iters = K >> 9;
  const int64_t row_w_bytes = IS_W6
      ? ((static_cast<int64_t>(K) * 3) >> 2)
      : (static_cast<int64_t>(K) >> 1);
  const int k_groups = K >> G_SH;
  const int64_t row_s_bytes = static_cast<int64_t>(k_groups) * (IS_ASYM ? 4 : 2);
  const bool c_align4 = ((inter & 1) == 0) && ((reinterpret_cast<uintptr_t>(C) & 3u) == 0u);

  const int is_up = hw >> 3;
  const int local_j = hw & 7;
  const int first_j = static_cast<int>(blockIdx.x) * BN + local_j;
  uint4 wlo_cur = make_uint4(0u, 0u, 0u, 0u);
  uint2 whi_cur = make_uint2(0u, 0u);
  if (first_j < inter) {
    const int r = is_up * inter + first_j;
    const uint8_t* w0 = W + static_cast<int64_t>(r) * row_w_bytes;
    wlo_cur = ld_w_nc256_v4(w0 + lane16 * 16);
    if constexpr (IS_W6) whi_cur = ld_w_nc256_v2(w0 + (K >> 1) + lane16 * 8);
  }
  pdl_wait();

  for (int m_base = 0; m_base < M; m_base += M_CAP) {
    const int m_rem = M - m_base;
    const bf16* a_base = A + static_cast<int64_t>(m_base) * K + t * 16;

    for (int tile = static_cast<int>(blockIdx.x); tile < num_tiles; tile += static_cast<int>(gridDim.x)) {
      const int j_base = tile * BN;
      const int ld_j = j_base + local_j;
      const bool ld_ok = (ld_j < inter);
      const int ld_r = is_up * inter + ld_j;
      const uint8_t* w_ld_row = W + static_cast<int64_t>(ld_r) * row_w_bytes;

      const int next_tile = tile + static_cast<int>(gridDim.x);
      const bool has_next_tile = (next_tile < num_tiles);
      const bool has_next_m = (m_base + M_CAP < M);
      const int pf_tile = has_next_tile ? next_tile : (has_next_m ? static_cast<int>(blockIdx.x) : -1);
      const int pf_j = (pf_tile >= 0) ? (pf_tile * BN + local_j) : inter;

      float acc[M_TILES][2][4];
#pragma unroll
      for (int mt = 0; mt < M_TILES; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          acc[mt][nt][0] = 0.0f; acc[mt][nt][1] = 0.0f;
          acc[mt][nt][2] = 0.0f; acc[mt][nt][3] = 0.0f;
        }
      }

      for (int it = 0; it < k_iters; ++it) {
        const int stg = it & 1;
        *reinterpret_cast<uint4*>(&s_Wlo[stg][hw][lane16 * 4]) = wlo_cur;
        if constexpr (IS_W6) {
          *reinterpret_cast<uint2*>(&s_Whi[stg][hw][lane16 * 2]) = whi_cur;
        }
        if (lane16 < GRPS_PER_STEP) {
          uint32_t sv = 0u;
          if (ld_ok) {
            const uint8_t* s_ld_row = reinterpret_cast<const uint8_t*>(S) + static_cast<int64_t>(ld_r) * row_s_bytes;
            const int gn = (it << (9 - G_SH)) + lane16;
            sv = IS_ASYM
                ? __ldg(reinterpret_cast<const uint32_t*>(s_ld_row) + gn)
                : static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(s_ld_row) + gn));
          }
          s_S[stg][hw][lane16] = sv;
        }
        __syncthreads();

        wlo_cur = make_uint4(0u, 0u, 0u, 0u);
        whi_cur = make_uint2(0u, 0u);
        if (it + 1 < k_iters) {
          if (ld_ok) {
            const int kn = (it + 1) << 9;
            wlo_cur = ld_w_nc256_v4(w_ld_row + (kn >> 1) + lane16 * 16);
            if constexpr (IS_W6) whi_cur = ld_w_nc256_v2(w_ld_row + (K >> 1) + (kn >> 2) + lane16 * 8);
          }
        } else if (pf_j < inter) {
          const int pf_r = is_up * inter + pf_j;
          const uint8_t* wp = W + static_cast<int64_t>(pf_r) * row_w_bytes;
          wlo_cur = ld_w_nc256_v4(wp + lane16 * 16);
          if constexpr (IS_W6) whi_cur = ld_w_nc256_v2(wp + (K >> 1) + lane16 * 8);
        }

        const int k = it * K_STEP + k0;
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
          const int m0 = mt * 16 + g;
          const u32x8 x0 = (m0 < m_rem) ? ld_x_v8(a_base + static_cast<int64_t>(m0) * K + k) : u32x8{};
          u32x8 x1 = {};
          if constexpr (!M_LE_8) {
            const int m1 = m0 + 8;
            if (m1 < m_rem) x1 = ld_x_v8(a_base + static_cast<int64_t>(m1) * K + k);
          }
          float sa0 = 0.0f, sa1 = 0.0f;
          if constexpr (IS_ASYM) {
            sa0 = sum_bf16_v8_k64(x0);
            if constexpr (!M_LE_8) sa1 = sum_bf16_v8_k64(x1);
          }
#pragma unroll
          for (int nt = 0; nt < 2; ++nt) {
            const int r = nt * 8 + g;
            const uint2 wlo = *reinterpret_cast<const uint2*>(&s_Wlo[stg][r][warp * 8 + t * 2]);
            const uint32_t whi = IS_W6 ? s_Whi[stg][r][warp * 4 + t] : 0u;
            float it_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if constexpr (M_LE_8) {
              mma_v8_unpack_step_m8<MODE>(it_acc, x0, wlo.x, wlo.y, whi);
            } else {
              mma_v8_unpack_step<MODE>(it_acc, x0, x1, wlo.x, wlo.y, whi);
            }

            const int r0 = nt * 8 + 2 * t;
            const uint32_t sr0 = s_S[stg][r0][grp_w];
            const uint32_t sr1 = s_S[stg][r0 + 1][grp_w];
            const float sc0 = __uint_as_float(sr0 << 16);
            const float sc1 = __uint_as_float(sr1 << 16);
            acc[mt][nt][0] = fmaf(it_acc[0], sc0, acc[mt][nt][0]);
            acc[mt][nt][1] = fmaf(it_acc[1], sc1, acc[mt][nt][1]);
            if constexpr (!M_LE_8) {
              acc[mt][nt][2] = fmaf(it_acc[2], sc0, acc[mt][nt][2]);
              acc[mt][nt][3] = fmaf(it_acc[3], sc1, acc[mt][nt][3]);
            }
            if constexpr (IS_ASYM) {
              const float zp0 = __uint_as_float(sr0 & 0xFFFF0000u);
              const float zp1 = __uint_as_float(sr1 & 0xFFFF0000u);
              acc[mt][nt][0] = fmaf(sa0, zp0, acc[mt][nt][0]);
              acc[mt][nt][1] = fmaf(sa0, zp1, acc[mt][nt][1]);
              if constexpr (!M_LE_8) {
                acc[mt][nt][2] = fmaf(sa1, zp0, acc[mt][nt][2]);
                acc[mt][nt][3] = fmaf(sa1, zp1, acc[mt][nt][3]);
              }
            }
          }
        }
      }

      const bool is_last = (!has_next_m) && (!has_next_tile);
      const int col0 = j_base + 2 * t;
      const int col1 = col0 + 1;
      const bool c0_ok = (col0 < inter);
      const bool c1_ok = (col1 < inter);

#pragma unroll
      for (int mt = 0; mt < M_TILES; ++mt) {
        if (warp > 0) {
          s_red[warp - 1][0][lane] = make_float4(acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3]);
          s_red[warp - 1][1][lane] = make_float4(acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3]);
        }
        __syncthreads();
        if (mt == M_TILES - 1 && is_last) pdl_launch_dependents();

        if (warp == 0 && c0_ok) {
#pragma unroll
          for (int w = 0; w < WARPS_K - 1; ++w) {
            const float4 vg = s_red[w][0][lane];
            const float4 vu = s_red[w][1][lane];
            acc[mt][0][0] += vg.x; acc[mt][0][1] += vg.y;
            acc[mt][1][0] += vu.x; acc[mt][1][1] += vu.y;
            if constexpr (!M_LE_8) {
              acc[mt][0][2] += vg.z; acc[mt][0][3] += vg.w;
              acc[mt][1][2] += vu.z; acc[mt][1][3] += vu.w;
            }
          }
          const int m0 = mt * 16 + g;
          if (m0 < m_rem) {
            bf16* dst = C + static_cast<int64_t>(m_base + m0) * inter + col0;
            const bf16 y0 = apply_bailing_swiglu_bf16(acc[mt][0][0], acc[mt][1][0], limit);
            if (c1_ok && c_align4) {
              const bf16 y1 = apply_bailing_swiglu_bf16(acc[mt][0][1], acc[mt][1][1], limit);
              *reinterpret_cast<__nv_bfloat162*>(dst) = __halves2bfloat162(y0, y1);
            } else {
              dst[0] = y0;
              if (c1_ok) dst[1] = apply_bailing_swiglu_bf16(acc[mt][0][1], acc[mt][1][1], limit);
            }
          }
          if constexpr (!M_LE_8) {
            const int m1 = m0 + 8;
            if (m1 < m_rem) {
              bf16* dst = C + static_cast<int64_t>(m_base + m1) * inter + col0;
              const bf16 y2 = apply_bailing_swiglu_bf16(acc[mt][0][2], acc[mt][1][2], limit);
              if (c1_ok && c_align4) {
                const bf16 y3 = apply_bailing_swiglu_bf16(acc[mt][0][3], acc[mt][1][3], limit);
                *reinterpret_cast<__nv_bfloat162*>(dst) = __halves2bfloat162(y2, y3);
              } else {
                dst[0] = y2;
                if (c1_ok) dst[1] = apply_bailing_swiglu_bf16(acc[mt][0][3], acc[mt][1][3], limit);
              }
            }
          }
        }
        if (mt + 1 < M_TILES || !is_last) __syncthreads();
      }
    }
  }
}

// ===========================================================================
// Single-Launch CTA-Partitioned Mixed-Bitwidth `kda.qkvfg` GEMV & MMA
// ===========================================================================

template <int MODE>
__device__ __noinline__ void fallback_mixed_qkvfg_mode_bf16(
    const bf16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const void* __restrict__ S,
    bf16* __restrict__ C,
    int M, int N_total, int K, int packed_cta) {
  constexpr int N_CTA = 8;
  pdl_wait();
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int warps = blockDim.x >> 5;
  const int k_groups = K >> ModeTraits<MODE>::group_sh;
  const int64_t row_wb = ModeTraits<MODE>::is_w6
      ? ((static_cast<int64_t>(K) * 3) >> 2)
      : (static_cast<int64_t>(K) >> 1);
  const int64_t row_sb = static_cast<int64_t>(k_groups) * (ModeTraits<MODE>::is_asym ? 4 : 2);
  const int n_cta = blockIdx.x * N_CTA;
  for (int r = warp; r < N_CTA; r += warps) {
    const int row_out = n_cta + r;
    if (row_out >= N_total) break;
    const int64_t packed_r = static_cast<int64_t>(packed_cta + r);
    const uint8_t* wr = W + packed_r * row_wb;
    const uint32_t* wl = reinterpret_cast<const uint32_t*>(wr);
    const uint32_t* wh = reinterpret_cast<const uint32_t*>(wr + (K >> 1));
    const uint8_t* sr = reinterpret_cast<const uint8_t*>(S) + packed_r * row_sb;
    for (int b = 0; b < M; ++b) {
      const bf16* a_row = A + static_cast<int64_t>(b) * K;
      float acc = 0.0f;
      for (int col = lane * 16; col < K; col += 512) {
        const int g = col >> ModeTraits<MODE>::group_sh;
        float sc, zp = 0.0f;
        if constexpr (ModeTraits<MODE>::is_asym) {
          const uint32_t sz = reinterpret_cast<const uint32_t*>(sr)[g];
          sc = __uint_as_float(sz << 16); zp = __uint_as_float(sz & 0xFFFF0000u);
        } else {
          sc = __bfloat162float(reinterpret_cast<const bf16*>(sr)[g]);
        }
        const u32x8 wp = unpack_16_to_bf16x2<MODE>(
            wl[col >> 3], wl[(col >> 3) + 1], ModeTraits<MODE>::is_w6 ? wh[col >> 4] : 0u);
        float dg = 0.0f, sa = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float a0 = __bfloat162float(a_row[col + 2 * i + 0]);
          const float a1 = __bfloat162float(a_row[col + 2 * i + 1]);
          dg = fmaf(__uint_as_float(wp.v[i] << 16), a0, dg);
          dg = fmaf(__uint_as_float(wp.v[i] & 0xFFFF0000u), a1, dg);
          if constexpr (ModeTraits<MODE>::is_asym) sa += a0 + a1;
        }
        acc = fmaf(dg, sc, acc);
        if constexpr (ModeTraits<MODE>::is_asym) acc = fmaf(sa, zp, acc);
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
      if (lane == 0) C[static_cast<int64_t>(b) * N_total + row_out] = __float2bfloat16_rn(acc);
    }
  }
  pdl_launch_dependents();
}

template <int W4_MODE, int W6_MODE, int M_EXACT>
__device__ __forceinline__ void run_mixed_qkvfg_exact_pdl(
    const bf16* __restrict__ A,
    const uint8_t* __restrict__ W4,
    const void* __restrict__ S4,
    const uint8_t* __restrict__ W6,
    const bf16* __restrict__ S6,
    bf16* __restrict__ C,
    int M, int block_rows, int K, uint32_t bitmask) {
  constexpr int N_CTA = 8;
  const int N_total = 5 * block_rows;
  if (M <= 0 || block_rows <= 0 || K <= 0) {
    pdl_wait();
    pdl_launch_dependents();
    return;
  }
  const int n_cta = blockIdx.x * N_CTA;
  if (n_cta >= N_total) {
    pdl_wait();
    pdl_launch_dependents();
    return;
  }

  const int sub = n_cta / block_rows;
  const int local_cta = n_cta - sub * block_rows;
  const bool is_4bit = ((bitmask >> sub) & 1u) != 0u;
  const int n4_before = __popc(bitmask & ((1u << sub) - 1u));
  const int packed_cta = (is_4bit ? n4_before : (sub - n4_before)) * block_rows + local_cta;

  const bool fast_ok = (M == M_EXACT)
      && ((block_rows & 7) == 0)
      && ((K & 127) == 0)
      && ((reinterpret_cast<uintptr_t>(A) & 31u) == 0u)
      && (is_4bit ? ((reinterpret_cast<uintptr_t>(W4) & 15u) == 0u)
                  : ((reinterpret_cast<uintptr_t>(W6) & 15u) == 0u));

  if (!fast_ok) {
    if (is_4bit) {
      fallback_mixed_qkvfg_mode_bf16<W4_MODE>(A, W4, S4, C, M, N_total, K, packed_cta);
    } else {
      fallback_mixed_qkvfg_mode_bf16<W6_MODE>(A, W6, S6, C, M, N_total, K, packed_cta);
    }
    return;
  }

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int n_out = n_cta + warp;
  const int n_packed = packed_cta + warp;

  float acc[M_EXACT];
  if (is_4bit) {
    const int64_t row_wb = static_cast<int64_t>(K) >> 1;
    const int64_t row_sb = static_cast<int64_t>(K >> ModeTraits<W4_MODE>::group_sh) *
                           (ModeTraits<W4_MODE>::is_asym ? 4 : 2);
    lowbit_gemv_row_loop_exact<W4_MODE, M_EXACT>(
        A, W4 + static_cast<int64_t>(n_packed) * row_wb,
        reinterpret_cast<const uint8_t*>(S4) + static_cast<int64_t>(n_packed) * row_sb,
        K, lane, acc);
  } else {
    const int64_t row_wb = (static_cast<int64_t>(K) * 3) >> 2;
    const int64_t row_sb = static_cast<int64_t>(K >> ModeTraits<W6_MODE>::group_sh) * 2;
    lowbit_gemv_row_loop_exact<W6_MODE, M_EXACT>(
        A, W6 + static_cast<int64_t>(n_packed) * row_wb,
        reinterpret_cast<const uint8_t*>(S6) + static_cast<int64_t>(n_packed) * row_sb,
        K, lane, acc);
  }

  pdl_launch_dependents();

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
    for (int b = 0; b < M_EXACT; ++b) {
      acc[b] += __shfl_down_sync(0xFFFFFFFFu, acc[b], off);
    }
  }
  if (lane == 0) {
#pragma unroll
    for (int b = 0; b < M_EXACT; ++b) {
      C[static_cast<int64_t>(b) * N_total + n_out] = __float2bfloat16_rn(acc[b]);
    }
  }
}

template <int W4_MODE, int W6_MODE>
__device__ __forceinline__ void run_mixed_qkvfg_var8_pdl(
    const bf16* __restrict__ A,
    const uint8_t* __restrict__ W4,
    const void* __restrict__ S4,
    const uint8_t* __restrict__ W6,
    const bf16* __restrict__ S6,
    bf16* __restrict__ C,
    int M, int block_rows, int K, uint32_t bitmask) {
  constexpr int N_CTA = 8;
  const int N_total = 5 * block_rows;
  if (M <= 0 || block_rows <= 0 || K <= 0 || M > 8 || (block_rows & 7) != 0 || (K & 127) != 0) {
    pdl_wait();
    pdl_launch_dependents();
    return;
  }
  const int n_cta = blockIdx.x * N_CTA;
  if (n_cta >= N_total) {
    pdl_wait();
    pdl_launch_dependents();
    return;
  }

  const int sub = n_cta / block_rows;
  const int local_cta = n_cta - sub * block_rows;
  const bool is_4bit = ((bitmask >> sub) & 1u) != 0u;
  const int n4_before = __popc(bitmask & ((1u << sub) - 1u));
  const int packed_cta = (is_4bit ? n4_before : (sub - n4_before)) * block_rows + local_cta;

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int n_out = n_cta + warp;
  const int n_packed = packed_cta + warp;

  float acc[8];
  if (is_4bit) {
    const int64_t row_wb = static_cast<int64_t>(K) >> 1;
    const int64_t row_sb = static_cast<int64_t>(K >> ModeTraits<W4_MODE>::group_sh) *
                           (ModeTraits<W4_MODE>::is_asym ? 4 : 2);
    lowbit_gemv_row_loop_var8<W4_MODE>(
        A, W4 + static_cast<int64_t>(n_packed) * row_wb,
        reinterpret_cast<const uint8_t*>(S4) + static_cast<int64_t>(n_packed) * row_sb,
        M, K, lane, acc);
  } else {
    const int64_t row_wb = (static_cast<int64_t>(K) * 3) >> 2;
    const int64_t row_sb = static_cast<int64_t>(K >> ModeTraits<W6_MODE>::group_sh) * 2;
    lowbit_gemv_row_loop_var8<W6_MODE>(
        A, W6 + static_cast<int64_t>(n_packed) * row_wb,
        reinterpret_cast<const uint8_t*>(S6) + static_cast<int64_t>(n_packed) * row_sb,
        M, K, lane, acc);
  }

  pdl_launch_dependents();

#pragma unroll
  for (int b = 0; b < 8; ++b) {
    if (b < M) {
      float v = acc[b];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
      }
      if (lane == 0) {
        C[static_cast<int64_t>(b) * N_total + n_out] = __float2bfloat16_rn(v);
      }
    }
  }
}

template <int M_TILES, int N_TILES>
struct alignas(16) MixedMmaSmem {
  uint32_t s_Wlo[2][N_TILES * 8][36];
  uint32_t s_Whi[2][N_TILES * 8][20];
  uint32_t s_S[2][N_TILES * 8][4];
  float4 s_red[3][M_TILES][32];
};

template <int MODE, int M_TILES, int N_TILES, bool M_LE_8>
__device__ __forceinline__ void run_mixed_qkvfg_mma_tile_pdl(
    const bf16* __restrict__ A,
    const uint8_t* __restrict__ W_ptr,
    const void* __restrict__ S_ptr,
    bf16* __restrict__ C,
    int M, int N_total, int K,
    int n_base, int packed_base,
    MixedMmaSmem<M_TILES, N_TILES>& smem) {
  constexpr bool IS_W6 = ModeTraits<MODE>::is_w6;
  constexpr bool IS_ASYM = ModeTraits<MODE>::is_asym;
  constexpr int G_SH = ModeTraits<MODE>::group_sh;
  constexpr int GRPS_PER_STEP = 256 >> G_SH;
  constexpr int M_CAP = M_LE_8 ? 8 : (M_TILES * 16);
  constexpr int WARPS_K = 4;
  constexpr int K_STEP = 256;
  using LT = MmaLoadTypes<N_TILES>;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int ld_r = (N_TILES == 1) ? (tid >> 4) : (tid >> 3);
  const int ld_l = (N_TILES == 1) ? (tid & 15) : (tid & 7);

  auto& s_Wlo = smem.s_Wlo;
  auto& s_Whi = smem.s_Whi;
  auto& s_S   = smem.s_S;
  auto& s_red = smem.s_red;

  const int k0 = warp * 64;
  const int grp_w = (G_SH == 7) ? (warp >> 1) : warp;
  const int k_iters = K >> 8;
  const int64_t row_w_bytes = IS_W6 ? ((static_cast<int64_t>(K) * 3) >> 2) : (static_cast<int64_t>(K) >> 1);
  const int64_t row_s_bytes = static_cast<int64_t>(K >> G_SH) * (IS_ASYM ? 4 : 2);
  const int ld_row = packed_base + ld_r;
  const uint8_t* w_ld_row = W_ptr + static_cast<int64_t>(ld_row) * row_w_bytes;
  const uint8_t* s_ld_row = reinterpret_cast<const uint8_t*>(S_ptr) + static_cast<int64_t>(ld_row) * row_s_bytes;

  typename LT::LoT wlo_cur = LT::ld_lo(w_ld_row, ld_l);
  typename LT::HiT whi_cur = IS_W6 ? LT::ld_hi(w_ld_row + (K >> 1), ld_l) : LT::zero_hi();
  uint32_t s_cur = 0u;
  if (ld_l < GRPS_PER_STEP) {
    s_cur = IS_ASYM
        ? __ldg(reinterpret_cast<const uint32_t*>(s_ld_row) + ld_l)
        : static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(s_ld_row) + ld_l));
  }
  pdl_wait();

  for (int m_base = 0; m_base < M; m_base += M_CAP) {
    const int m_rem = M - m_base;
    const bf16* a_base = A + static_cast<int64_t>(m_base) * K + t * 16;
    const bool has_next_m = (m_base + M_CAP < M);

    float acc[M_TILES][N_TILES][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
#pragma unroll
      for (int nt = 0; nt < N_TILES; ++nt) {
        acc[mt][nt][0] = 0.0f; acc[mt][nt][1] = 0.0f;
        acc[mt][nt][2] = 0.0f; acc[mt][nt][3] = 0.0f;
      }
    }

    for (int it = 0; it < k_iters; ++it) {
      const int stg = it & 1;
      LT::st_lo(&s_Wlo[stg][ld_r][0], ld_l, wlo_cur);
      if constexpr (IS_W6) LT::st_hi(&s_Whi[stg][ld_r][0], ld_l, whi_cur);
      if (ld_l < GRPS_PER_STEP) s_S[stg][ld_r][ld_l] = s_cur;
      __syncthreads();

      typename LT::LoT wlo_nxt = LT::zero_lo();
      typename LT::HiT whi_nxt = LT::zero_hi();
      uint32_t s_nxt = 0u;
      if (it + 1 < k_iters) {
        const int kn = (it + 1) << 8;
        wlo_nxt = LT::ld_lo(w_ld_row + (kn >> 1), ld_l);
        if constexpr (IS_W6) whi_nxt = LT::ld_hi(w_ld_row + (K >> 1) + (kn >> 2), ld_l);
        if (ld_l < GRPS_PER_STEP) {
          const int gn = (kn >> G_SH) + ld_l;
          s_nxt = IS_ASYM
              ? __ldg(reinterpret_cast<const uint32_t*>(s_ld_row) + gn)
              : static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(s_ld_row) + gn));
        }
      } else if (has_next_m) {
        wlo_nxt = LT::ld_lo(w_ld_row, ld_l);
        if constexpr (IS_W6) whi_nxt = LT::ld_hi(w_ld_row + (K >> 1), ld_l);
        if (ld_l < GRPS_PER_STEP) {
          s_nxt = IS_ASYM
              ? __ldg(reinterpret_cast<const uint32_t*>(s_ld_row) + ld_l)
              : static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(s_ld_row) + ld_l));
        }
      }

      const int k = it * K_STEP + k0;
#pragma unroll
      for (int mt = 0; mt < M_TILES; ++mt) {
        const int m0 = mt * 16 + g;
        const u32x8 x0 = (m0 < m_rem) ? ld_x_v8(a_base + static_cast<int64_t>(m0) * K + k) : u32x8{};
        u32x8 x1 = {};
        if constexpr (!M_LE_8) {
          const int m1 = m0 + 8;
          if (m1 < m_rem) x1 = ld_x_v8(a_base + static_cast<int64_t>(m1) * K + k);
        }
        float sa0 = 0.0f, sa1 = 0.0f;
        if constexpr (IS_ASYM) {
          sa0 = sum_bf16_v8_k64(x0);
          if constexpr (!M_LE_8) sa1 = sum_bf16_v8_k64(x1);
        }
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
          const int r = nt * 8 + g;
          const uint2 wlo = *reinterpret_cast<const uint2*>(&s_Wlo[stg][r][warp * 8 + t * 2]);
          const uint32_t whi = IS_W6 ? s_Whi[stg][r][warp * 4 + t] : 0u;
          float it_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
          if constexpr (M_LE_8) {
            mma_v8_unpack_step_m8<MODE>(it_acc, x0, wlo.x, wlo.y, whi);
          } else {
            mma_v8_unpack_step<MODE>(it_acc, x0, x1, wlo.x, wlo.y, whi);
          }

          const int r0 = nt * 8 + 2 * t;
          const uint32_t sr0 = s_S[stg][r0][grp_w];
          const uint32_t sr1 = s_S[stg][r0 + 1][grp_w];
          const float sc0 = __uint_as_float(sr0 << 16);
          const float sc1 = __uint_as_float(sr1 << 16);
          acc[mt][nt][0] = fmaf(it_acc[0], sc0, acc[mt][nt][0]);
          acc[mt][nt][1] = fmaf(it_acc[1], sc1, acc[mt][nt][1]);
          if constexpr (!M_LE_8) {
            acc[mt][nt][2] = fmaf(it_acc[2], sc0, acc[mt][nt][2]);
            acc[mt][nt][3] = fmaf(it_acc[3], sc1, acc[mt][nt][3]);
          }
          if constexpr (IS_ASYM) {
            const float zp0 = __uint_as_float(sr0 & 0xFFFF0000u);
            const float zp1 = __uint_as_float(sr1 & 0xFFFF0000u);
            acc[mt][nt][0] = fmaf(sa0, zp0, acc[mt][nt][0]);
            acc[mt][nt][1] = fmaf(sa0, zp1, acc[mt][nt][1]);
            if constexpr (!M_LE_8) {
              acc[mt][nt][2] = fmaf(sa1, zp0, acc[mt][nt][2]);
              acc[mt][nt][3] = fmaf(sa1, zp1, acc[mt][nt][3]);
            }
          }
        }
      }
      wlo_cur = wlo_nxt; whi_cur = whi_nxt; s_cur = s_nxt;
    }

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
      if (nt == N_TILES - 1 && !has_next_m) pdl_launch_dependents();
      if (warp == 0) {
        const int col0 = n_base + nt * 8 + 2 * t;
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
#pragma unroll
          for (int w = 0; w < WARPS_K - 1; ++w) {
            const float4 v = s_red[w][mt][lane];
            acc[mt][nt][0] += v.x; acc[mt][nt][1] += v.y;
            if constexpr (!M_LE_8) {
              acc[mt][nt][2] += v.z; acc[mt][nt][3] += v.w;
            }
          }
          const int m0 = mt * 16 + g;
          if (m0 < m_rem) {
            *reinterpret_cast<__nv_bfloat162*>(C + static_cast<int64_t>(m_base + m0) * N_total + col0) =
                __floats2bfloat162_rn(acc[mt][nt][0], acc[mt][nt][1]);
          }
          if constexpr (!M_LE_8) {
            const int m1 = m0 + 8;
            if (m1 < m_rem) {
              *reinterpret_cast<__nv_bfloat162*>(C + static_cast<int64_t>(m_base + m1) * N_total + col0) =
                  __floats2bfloat162_rn(acc[mt][nt][2], acc[mt][nt][3]);
            }
          }
        }
      }
      if (nt + 1 < N_TILES || has_next_m) __syncthreads();
    }
  }
}

template <int W4_MODE, int W6_MODE, int M_TILES, int N_TILES = 2, bool M_LE_8 = false>
__device__ __forceinline__ void run_mixed_qkvfg_mma_pdl(
    const bf16* __restrict__ A,
    const uint8_t* __restrict__ W4,
    const void* __restrict__ S4,
    const uint8_t* __restrict__ W6,
    const bf16* __restrict__ S6,
    bf16* __restrict__ C,
    int M, int block_rows, int K, uint32_t bitmask) {
  constexpr int BN = N_TILES * 8;
  const int N_total = 5 * block_rows;
  const int n_base = static_cast<int>(blockIdx.x) * BN;
  if (M <= 0 || block_rows <= 0 || K <= 0 || n_base >= N_total || (block_rows & (BN - 1)) != 0 || (K & 255) != 0) {
    pdl_wait();
    pdl_launch_dependents();
    return;
  }

  const int sub = n_base / block_rows;
  const int local_base = n_base - sub * block_rows;
  const bool is_4bit = ((bitmask >> sub) & 1u) != 0u;
  const int n4_before = __popc(bitmask & ((1u << sub) - 1u));
  const int packed_base = (is_4bit ? n4_before : (sub - n4_before)) * block_rows + local_base;

  __shared__ MixedMmaSmem<M_TILES, N_TILES> smem;
  if (is_4bit) {
    run_mixed_qkvfg_mma_tile_pdl<W4_MODE, M_TILES, N_TILES, M_LE_8>(
        A, W4, S4, C, M, N_total, K, n_base, packed_base, smem);
  } else {
    run_mixed_qkvfg_mma_tile_pdl<W6_MODE, M_TILES, N_TILES, M_LE_8>(
        A, W6, S6, C, M, N_total, K, n_base, packed_base, smem);
  }
}

// ===========================================================================
// Warp-Striped 3x uint32 SOA Layout Prototype for W6 INT6 (Layout Comparison)
// ===========================================================================

template <int M_EXACT>
__device__ __forceinline__ void run_w6_int6_soa3_exact_pdl(
    const bf16* __restrict__ A,
    const uint8_t* __restrict__ W_soa,
    const bf16* __restrict__ S,
    bf16* __restrict__ C,
    int M, int N, int K) {
  if (M != M_EXACT || (K & 511) != 0) {
    pdl_wait();
    pdl_launch_dependents();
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

  const int k_chunks = K >> 9;
  const int k_groups = K >> 7;
  const uint32_t* w_row = reinterpret_cast<const uint32_t*>(
      W_soa + static_cast<int64_t>(n) * ((static_cast<int64_t>(K) * 3) >> 2));
  const uint16_t* s_row = reinterpret_cast<const uint16_t*>(S + static_cast<int64_t>(n) * k_groups);
  const int s_lane = lane >> 3;

  uint32_t w0_cur = ld_w_nc256_u1(w_row + lane);
  uint32_t w1_cur = ld_w_nc256_u1(w_row + 32 + lane);
  uint32_t w2_cur = ld_w_nc256_u1(w_row + 64 + lane);
  uint16_t s_cur = __ldg(s_row + s_lane);
  pdl_wait();

  float acc[M_EXACT];
#pragma unroll
  for (int b = 0; b < M_EXACT; ++b) acc[b] = 0.0f;

  for (int c = 0; c < k_chunks; ++c) {
    uint32_t w0_nxt = 0u, w1_nxt = 0u, w2_nxt = 0u;
    uint16_t s_nxt = 0u;
    if (c + 1 < k_chunks) {
      const uint32_t* wn = w_row + (c + 1) * 96;
      w0_nxt = ld_w_nc256_u1(wn + lane);
      w1_nxt = ld_w_nc256_u1(wn + 32 + lane);
      w2_nxt = ld_w_nc256_u1(wn + 64 + lane);
      s_nxt = __ldg(s_row + ((c + 1) << 2) + s_lane);
    }

    const float sc = __uint_as_float(static_cast<uint32_t>(s_cur) << 16);
    const u32x8 wp = unpack_16_to_bf16x2<QM_W6_INT6_G128>(w0_cur, w1_cur, w2_cur);
    const int col = (c << 9) + (lane << 4);
    u32x8 xv_cur = ld_x_v8(A + col);
#pragma unroll
    for (int b = 0; b < M_EXACT; ++b) {
      u32x8 xv_nxt;
      if constexpr (M_EXACT > 1) {
        if (b + 1 < M_EXACT) xv_nxt = ld_x_v8(A + static_cast<int64_t>(b + 1) * K + col);
      }
      float dg = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        dg = fmaf(__uint_as_float(wp.v[i] << 16), __uint_as_float(xv_cur.v[i] << 16), dg);
        dg = fmaf(__uint_as_float(wp.v[i] & 0xFFFF0000u), __uint_as_float(xv_cur.v[i] & 0xFFFF0000u), dg);
      }
      acc[b] = fmaf(dg, sc, acc[b]);
      if constexpr (M_EXACT > 1) {
        if (b + 1 < M_EXACT) xv_cur = xv_nxt;
      }
    }

    w0_cur = w0_nxt; w1_cur = w1_nxt; w2_cur = w2_nxt; s_cur = s_nxt;
  }

  pdl_launch_dependents();

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
    for (int b = 0; b < M_EXACT; ++b) {
      acc[b] += __shfl_down_sync(0xFFFFFFFFu, acc[b], off);
    }
  }
  if (lane == 0) {
#pragma unroll
    for (int b = 0; b < M_EXACT; ++b) {
      C[static_cast<int64_t>(b) * N + n] = __float2bfloat16_rn(acc[b]);
    }
  }
}

// ===========================================================================
// Bonus: `lm_head` Group-128 INT6 -> FP32 (`[157184, 2560]`, M = 1..64+)
// ===========================================================================

__device__ __noinline__ void fallback_lm_head_int6_g128_f32(
    const bf16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const bf16* __restrict__ S,
    float* __restrict__ C,
    int M, int N, int K) {
  pdl_wait();
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int warps = blockDim.x >> 5;
  const int stride = static_cast<int>(gridDim.x) * warps;
  const int64_t row_w_bytes = (static_cast<int64_t>(K) * 3) >> 2;
  const int k_groups = K >> 7;

  for (int row = static_cast<int>(blockIdx.x) * warps + warp; row < N; row += stride) {
    const uint8_t* w_row = W + static_cast<int64_t>(row) * row_w_bytes;
    const uint32_t* w_lo = reinterpret_cast<const uint32_t*>(w_row);
    const uint32_t* w_hi = reinterpret_cast<const uint32_t*>(w_row + (K >> 1));
    const bf16* s_row = S + static_cast<int64_t>(row) * k_groups;

    for (int b = 0; b < M; ++b) {
      const bf16* a_row = A + static_cast<int64_t>(b) * K;
      float acc = 0.0f;
      for (int col = lane * 16; col < K; col += 512) {
        const float sc = __bfloat162float(s_row[col >> 7]);
        const u32x8 wp = unpack_16_to_bf16x2<QM_W6_INT6_G128>(
            w_lo[col >> 3], w_lo[(col >> 3) + 1], w_hi[col >> 4]);
        float dg = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          dg = fmaf(__uint_as_float(wp.v[i] << 16), __bfloat162float(a_row[col + 2 * i + 0]), dg);
          dg = fmaf(__uint_as_float(wp.v[i] & 0xFFFF0000u), __bfloat162float(a_row[col + 2 * i + 1]), dg);
        }
        acc = fmaf(dg, sc, acc);
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
      }
      if (lane == 0) {
        C[static_cast<int64_t>(b) * N + row] = acc;
      }
    }
  }
  pdl_launch_dependents();
}

template <int M_TILES, bool M_LE_8>
__device__ __forceinline__ void run_lm_head_int6_g128_mma_f32_pdl(
    const bf16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const bf16* __restrict__ S,
    float* __restrict__ C,
    int M, int N, int K) {
  constexpr int M_CAP = M_LE_8 ? 8 : (M_TILES * 16);
  constexpr int WARPS_K = 8;
  constexpr int K_STEP = 512;
  constexpr int N_TILES = 2;
  constexpr int BN = 16;
  if (M <= 0 || N <= 0 || K <= 0) {
    pdl_wait();
    pdl_launch_dependents();
    return;
  }
  if ((K & 511) != 0 ||
      ((reinterpret_cast<uintptr_t>(A) & 31u) != 0u) ||
      ((reinterpret_cast<uintptr_t>(W) & 15u) != 0u)) {
    fallback_lm_head_int6_g128_f32(A, W, S, C, M, N, K);
    return;
  }

  const int num_tiles = (N + BN - 1) / BN;
  if (static_cast<int>(blockIdx.x) >= num_tiles) {
    pdl_wait();
    pdl_launch_dependents();
    return;
  }

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int hw = tid >> 4;
  const int lane16 = tid & 15;

  __shared__ alignas(16) uint32_t s_Wlo[2][16][68];
  __shared__ alignas(16) uint32_t s_Whi[2][16][36];
  __shared__ alignas(16) uint16_t s_S[2][16][4];
  __shared__ float4 s_red[WARPS_K - 1][M_TILES][32];

  const int k0 = warp * 64;
  const int grp_w = warp >> 1;
  const int64_t row_w_bytes = (static_cast<int64_t>(K) * 3) >> 2;
  const int k_iters = K >> 9;

  const int first_row = static_cast<int>(blockIdx.x) * BN + hw;
  uint4 wlo_cur = make_uint4(0u, 0u, 0u, 0u);
  uint2 whi_cur = make_uint2(0u, 0u);
  if (first_row < N) {
    const uint8_t* wr = W + static_cast<int64_t>(first_row) * row_w_bytes;
    wlo_cur = ld_w_nc256_v4(wr + lane16 * 16);
    whi_cur = ld_w_nc256_v2(wr + (K >> 1) + lane16 * 8);
  }
  pdl_wait();

  for (int m_base = 0; m_base < M; m_base += M_CAP) {
    const int m_rem = M - m_base;
    const bf16* a_base = A + static_cast<int64_t>(m_base) * K + t * 16;

    for (int tile = static_cast<int>(blockIdx.x); tile < num_tiles; tile += static_cast<int>(gridDim.x)) {
      const int n_base = tile * BN;
      const int ld_row = n_base + hw;
      const uint8_t* w_ld_row = W + static_cast<int64_t>(ld_row) * row_w_bytes;
      const int pf_tile = (tile + static_cast<int>(gridDim.x) < num_tiles)
          ? (tile + static_cast<int>(gridDim.x))
          : ((m_base + M_CAP < M) ? static_cast<int>(blockIdx.x) : -1);
      const int pf_row = (pf_tile >= 0) ? (pf_tile * BN + hw) : N;

      float acc[M_TILES][N_TILES][4];
#pragma unroll
      for (int mt = 0; mt < M_TILES; ++mt) {
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
          acc[mt][nt][0] = 0.0f; acc[mt][nt][1] = 0.0f;
          acc[mt][nt][2] = 0.0f; acc[mt][nt][3] = 0.0f;
        }
      }

      for (int it = 0; it < k_iters; ++it) {
        const int stg = it & 1;
        *reinterpret_cast<uint4*>(&s_Wlo[stg][hw][lane16 * 4]) = wlo_cur;
        *reinterpret_cast<uint2*>(&s_Whi[stg][hw][lane16 * 2]) = whi_cur;
        if (lane16 < 4) {
          s_S[stg][hw][lane16] = (ld_row < N)
              ? __ldg(reinterpret_cast<const uint16_t*>(S + static_cast<int64_t>(ld_row) * (K >> 7) + (it << 2) + lane16))
              : 0u;
        }
        __syncthreads();

        uint4 wlo_nxt = make_uint4(0u, 0u, 0u, 0u);
        uint2 whi_nxt = make_uint2(0u, 0u);
        if (it + 1 < k_iters) {
          if (ld_row < N) {
            const int it1 = it + 1;
            wlo_nxt = ld_w_nc256_v4(w_ld_row + (it1 << 8) + lane16 * 16);
            whi_nxt = ld_w_nc256_v2(w_ld_row + (K >> 1) + (it1 << 7) + lane16 * 8);
          }
        } else if (pf_row < N) {
          const uint8_t* wp = W + static_cast<int64_t>(pf_row) * row_w_bytes;
          wlo_nxt = ld_w_nc256_v4(wp + lane16 * 16);
          whi_nxt = ld_w_nc256_v2(wp + (K >> 1) + lane16 * 8);
        }

        const int k = it * K_STEP + k0;
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
          const int m0 = mt * 16 + g;
          const u32x8 x0 = (m0 < m_rem) ? ld_x_v8(a_base + static_cast<int64_t>(m0) * K + k) : u32x8{};
          u32x8 x1 = {};
          if constexpr (!M_LE_8) {
            const int m1 = m0 + 8;
            if (m1 < m_rem) x1 = ld_x_v8(a_base + static_cast<int64_t>(m1) * K + k);
          }
#pragma unroll
          for (int nt = 0; nt < N_TILES; ++nt) {
            const int r = nt * 8 + g;
            const uint2 wlo = *reinterpret_cast<const uint2*>(&s_Wlo[stg][r][warp * 8 + t * 2]);
            const uint32_t whi = s_Whi[stg][r][warp * 4 + t];
            float it_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if constexpr (M_LE_8) {
              mma_v8_unpack_step_m8<QM_W6_INT6_G128>(it_acc, x0, wlo.x, wlo.y, whi);
            } else {
              mma_v8_unpack_step<QM_W6_INT6_G128>(it_acc, x0, x1, wlo.x, wlo.y, whi);
            }
            const int r0 = nt * 8 + 2 * t;
            const float s0 = __uint_as_float(static_cast<uint32_t>(s_S[stg][r0][grp_w]) << 16);
            const float s1 = __uint_as_float(static_cast<uint32_t>(s_S[stg][r0 + 1][grp_w]) << 16);
            acc[mt][nt][0] = fmaf(it_acc[0], s0, acc[mt][nt][0]);
            acc[mt][nt][1] = fmaf(it_acc[1], s1, acc[mt][nt][1]);
            if constexpr (!M_LE_8) {
              acc[mt][nt][2] = fmaf(it_acc[2], s0, acc[mt][nt][2]);
              acc[mt][nt][3] = fmaf(it_acc[3], s1, acc[mt][nt][3]);
            }
          }
        }

        wlo_cur = wlo_nxt; whi_cur = whi_nxt;
      }

      const bool is_last = (m_base + M_CAP >= M) && (tile + static_cast<int>(gridDim.x) >= num_tiles);
      const bool c_align8 = ((N & 1) == 0) && ((reinterpret_cast<uintptr_t>(C) & 7u) == 0u);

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
        if (nt == N_TILES - 1 && is_last) pdl_launch_dependents();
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
                if constexpr (!M_LE_8) {
                  acc[mt][nt][2] += v.z;
                  acc[mt][nt][3] += v.w;
                }
              }
              const int m0 = mt * 16 + g;
              if (m0 < m_rem) {
                float* dst = C + static_cast<int64_t>(m_base + m0) * N + col0;
                if (c1_ok && c_align8) {
                  *reinterpret_cast<float2*>(dst) = make_float2(acc[mt][nt][0], acc[mt][nt][1]);
                } else {
                  dst[0] = acc[mt][nt][0];
                  if (c1_ok) dst[1] = acc[mt][nt][1];
                }
              }
              if constexpr (!M_LE_8) {
                const int m1 = m0 + 8;
                if (m1 < m_rem) {
                  float* dst = C + static_cast<int64_t>(m_base + m1) * N + col0;
                  if (c1_ok && c_align8) {
                    *reinterpret_cast<float2*>(dst) = make_float2(acc[mt][nt][2], acc[mt][nt][3]);
                  } else {
                    dst[0] = acc[mt][nt][2];
                    if (c1_ok) dst[1] = acc[mt][nt][3];
                  }
                }
              }
            }
          }
        }
        if (nt + 1 < N_TILES || !is_last) __syncthreads();
      }
    }
  }
}

__device__ __forceinline__ void run_lm_head_int6_g128_mma_m64_2wg_f32_pdl(
    const bf16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const bf16* __restrict__ S,
    float* __restrict__ C,
    int M, int N, int K) {
  constexpr int M_CAP = 64;
  constexpr int M_TILES_WG = 2;
  constexpr int WARPS_K = 4;
  constexpr int K_STEP = 256;
  constexpr int N_TILES = 2;
  constexpr int BN = 16;

  if (M <= 0 || N <= 0 || K <= 0) {
    pdl_wait();
    pdl_launch_dependents();
    return;
  }
  if ((K & 255) != 0 ||
      ((reinterpret_cast<uintptr_t>(A) & 31u) != 0u) ||
      ((reinterpret_cast<uintptr_t>(W) & 15u) != 0u)) {
    fallback_lm_head_int6_g128_f32(A, W, S, C, M, N, K);
    return;
  }

  const int num_tiles = (N + BN - 1) / BN;
  if (static_cast<int>(blockIdx.x) >= num_tiles) {
    pdl_wait();
    pdl_launch_dependents();
    return;
  }

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int wg = warp >> 2;
  const int kw = warp & 3;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int ld_tid = tid & 127;
  const int ld_r = ld_tid >> 3;
  const int ld_lane8 = ld_tid & 7;

  __shared__ alignas(16) uint32_t s_Wlo[2][16][36];
  __shared__ alignas(16) uint32_t s_Whi[2][16][20];
  __shared__ alignas(16) uint16_t s_S[2][16][4];
  __shared__ float4 s_red[2][WARPS_K - 1][M_TILES_WG][32];

  const int k0 = kw * 64;
  const int grp_w = kw >> 1;
  const int64_t row_w_bytes = (static_cast<int64_t>(K) * 3) >> 2;
  const int k_iters = K >> 8;

  const int first_row = static_cast<int>(blockIdx.x) * BN + ld_r;
  uint4 w_cur = make_uint4(0u, 0u, 0u, 0u);
  if (first_row < N) {
    const uint8_t* wr = W + static_cast<int64_t>(first_row) * row_w_bytes;
    if (wg == 0) {
      w_cur = ld_w_nc256_v4(wr + ld_lane8 * 16);
    } else {
      const uint2 h = ld_w_nc256_v2(wr + (K >> 1) + ld_lane8 * 8);
      w_cur.x = h.x;
      w_cur.y = h.y;
      if (ld_lane8 < 2) {
        w_cur.z = static_cast<uint32_t>(
            __ldg(reinterpret_cast<const uint16_t*>(S + static_cast<int64_t>(first_row) * (K >> 7) + ld_lane8)));
      }
    }
  }
  pdl_wait();

  for (int m_base = 0; m_base < M; m_base += M_CAP) {
    const int wg_m_base = m_base + wg * 32;
    const int m_rem = M - wg_m_base;
    const bf16* a_base = A + static_cast<int64_t>(wg_m_base) * K + t * 16;

    for (int tile = static_cast<int>(blockIdx.x); tile < num_tiles; tile += static_cast<int>(gridDim.x)) {
      const int n_base = tile * BN;
      const int ld_row = n_base + ld_r;
      const bool ld_ok = (ld_row < N);
      const uint8_t* w_ld_row = W + static_cast<int64_t>(ld_row) * row_w_bytes;
      const uint16_t* s_ld_row = reinterpret_cast<const uint16_t*>(S + static_cast<int64_t>(ld_row) * (K >> 7));
      const int pf_tile = (tile + static_cast<int>(gridDim.x) < num_tiles)
          ? (tile + static_cast<int>(gridDim.x))
          : ((m_base + M_CAP < M) ? static_cast<int>(blockIdx.x) : -1);
      const int pf_row = (pf_tile >= 0) ? (pf_tile * BN + ld_r) : N;

      float acc[M_TILES_WG][N_TILES][4];
#pragma unroll
      for (int mt = 0; mt < M_TILES_WG; ++mt) {
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
          acc[mt][nt][0] = 0.0f; acc[mt][nt][1] = 0.0f;
          acc[mt][nt][2] = 0.0f; acc[mt][nt][3] = 0.0f;
        }
      }

      for (int it = 0; it < k_iters; ++it) {
        const int stg = it & 1;
        if (wg == 0) {
          *reinterpret_cast<uint4*>(&s_Wlo[stg][ld_r][ld_lane8 * 4]) = w_cur;
        } else {
          *reinterpret_cast<uint2*>(&s_Whi[stg][ld_r][ld_lane8 * 2]) = make_uint2(w_cur.x, w_cur.y);
          if (ld_lane8 < 2) s_S[stg][ld_r][ld_lane8] = static_cast<uint16_t>(w_cur.z);
        }
        __syncthreads();

        uint4 w_nxt = make_uint4(0u, 0u, 0u, 0u);
        if (it + 1 < k_iters) {
          if (ld_ok) {
            const int kn = (it + 1) << 8;
            if (wg == 0) {
              w_nxt = ld_w_nc256_v4(w_ld_row + (kn >> 1) + ld_lane8 * 16);
            } else {
              const uint2 h = ld_w_nc256_v2(w_ld_row + (K >> 1) + (kn >> 2) + ld_lane8 * 8);
              w_nxt.x = h.x;
              w_nxt.y = h.y;
              if (ld_lane8 < 2) w_nxt.z = static_cast<uint32_t>(__ldg(s_ld_row + ((it + 1) << 1) + ld_lane8));
            }
          }
        } else if (pf_row < N) {
          const uint8_t* wp = W + static_cast<int64_t>(pf_row) * row_w_bytes;
          if (wg == 0) {
            w_nxt = ld_w_nc256_v4(wp + ld_lane8 * 16);
          } else {
            const uint2 h = ld_w_nc256_v2(wp + (K >> 1) + ld_lane8 * 8);
            w_nxt.x = h.x;
            w_nxt.y = h.y;
            if (ld_lane8 < 2) {
              w_nxt.z = static_cast<uint32_t>(
                  __ldg(reinterpret_cast<const uint16_t*>(S + static_cast<int64_t>(pf_row) * (K >> 7) + ld_lane8)));
            }
          }
        }

        if (m_rem > 0) {
          const int k = it * K_STEP + k0;
#pragma unroll
          for (int mt = 0; mt < M_TILES_WG; ++mt) {
            const int m0 = mt * 16 + g;
            const int m1 = m0 + 8;
            const u32x8 x0 = (m0 < m_rem) ? ld_x_v8(a_base + static_cast<int64_t>(m0) * K + k) : u32x8{};
            const u32x8 x1 = (m1 < m_rem) ? ld_x_v8(a_base + static_cast<int64_t>(m1) * K + k) : u32x8{};
#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
              const int r = nt * 8 + g;
              const uint2 wlo = *reinterpret_cast<const uint2*>(&s_Wlo[stg][r][kw * 8 + t * 2]);
              const uint32_t whi = s_Whi[stg][r][kw * 4 + t];
              float it_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
              mma_v8_unpack_step<QM_W6_INT6_G128>(it_acc, x0, x1, wlo.x, wlo.y, whi);
              const int r0 = nt * 8 + 2 * t;
              const float s0 = __uint_as_float(static_cast<uint32_t>(s_S[stg][r0][grp_w]) << 16);
              const float s1 = __uint_as_float(static_cast<uint32_t>(s_S[stg][r0 + 1][grp_w]) << 16);
              acc[mt][nt][0] = fmaf(it_acc[0], s0, acc[mt][nt][0]);
              acc[mt][nt][1] = fmaf(it_acc[1], s1, acc[mt][nt][1]);
              acc[mt][nt][2] = fmaf(it_acc[2], s0, acc[mt][nt][2]);
              acc[mt][nt][3] = fmaf(it_acc[3], s1, acc[mt][nt][3]);
            }
          }
        }

        w_cur = w_nxt;
      }

      const bool is_last = (m_base + M_CAP >= M) && (tile + static_cast<int>(gridDim.x) >= num_tiles);
      const bool c_align8 = ((N & 1) == 0) && ((reinterpret_cast<uintptr_t>(C) & 7u) == 0u);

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
        if (nt == N_TILES - 1 && is_last) pdl_launch_dependents();
        if (kw == 0 && m_rem > 0) {
          const int col0 = n_base + nt * 8 + 2 * t;
          const int col1 = col0 + 1;
          const bool c0_ok = (col0 < N);
          const bool c1_ok = (col1 < N);
          if (c0_ok) {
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
                float* dst = C + static_cast<int64_t>(wg_m_base + m0) * N + col0;
                if (c1_ok && c_align8) {
                  *reinterpret_cast<float2*>(dst) = make_float2(acc[mt][nt][0], acc[mt][nt][1]);
                } else {
                  dst[0] = acc[mt][nt][0];
                  if (c1_ok) dst[1] = acc[mt][nt][1];
                }
              }
              const int m1 = m0 + 8;
              if (m1 < m_rem) {
                float* dst = C + static_cast<int64_t>(wg_m_base + m1) * N + col0;
                if (c1_ok && c_align8) {
                  *reinterpret_cast<float2*>(dst) = make_float2(acc[mt][nt][2], acc[mt][nt][3]);
                } else {
                  dst[0] = acc[mt][nt][2];
                  if (c1_ok) dst[1] = acc[mt][nt][3];
                }
              }
            }
          }
        }
        if (nt + 1 < N_TILES || !is_last) __syncthreads();
      }
    }
  }
}

}  // namespace

// ===========================================================================
// Exported C Entry Points
// ===========================================================================

// 1. Load-Time Derive Kernels
extern "C" __global__ void fp8_to_int4_g128_sym(
    const uint8_t* __restrict__ W_fp8, const uint8_t* __restrict__ S_fp8,
    uint8_t* __restrict__ out_W4, bf16* __restrict__ out_S,
    int N, int K, int clip_mse) {
  run_fp8_derive_kernel<QM_W4_G128_SYM>(W_fp8, S_fp8, out_W4, out_S, N, K, clip_mse);
}

extern "C" __global__ void fp8_to_int4_g64_sym(
    const uint8_t* __restrict__ W_fp8, const uint8_t* __restrict__ S_fp8,
    uint8_t* __restrict__ out_W4, bf16* __restrict__ out_S,
    int N, int K, int clip_mse) {
  run_fp8_derive_kernel<QM_W4_G64_SYM>(W_fp8, S_fp8, out_W4, out_S, N, K, clip_mse);
}

extern "C" __global__ void fp8_to_int4_g128_asym(
    const uint8_t* __restrict__ W_fp8, const uint8_t* __restrict__ S_fp8,
    uint8_t* __restrict__ out_W4, uint32_t* __restrict__ out_SZ,
    int N, int K, int clip_mse) {
  run_fp8_derive_kernel<QM_W4_G128_ASYM>(W_fp8, S_fp8, out_W4, out_SZ, N, K, clip_mse);
}

extern "C" __global__ void fp8_to_int4_g64_asym(
    const uint8_t* __restrict__ W_fp8, const uint8_t* __restrict__ S_fp8,
    uint8_t* __restrict__ out_W4, uint32_t* __restrict__ out_SZ,
    int N, int K, int clip_mse) {
  run_fp8_derive_kernel<QM_W4_G64_ASYM>(W_fp8, S_fp8, out_W4, out_SZ, N, K, clip_mse);
}

extern "C" __global__ void fp8_to_int6_g128_sym(
    const uint8_t* __restrict__ W_fp8, const uint8_t* __restrict__ S_fp8,
    uint8_t* __restrict__ out_W6, bf16* __restrict__ out_S,
    int N, int K, int clip_mse) {
  run_fp8_derive_kernel<QM_W6_INT6_G128>(W_fp8, S_fp8, out_W6, out_S, N, K, clip_mse);
}

extern "C" __global__ void fp8_to_fp6_e2m3_g128(
    const uint8_t* __restrict__ W_fp8, const uint8_t* __restrict__ S_fp8,
    uint8_t* __restrict__ out_W6, bf16* __restrict__ out_S,
    int N, int K, int clip_mse) {
  run_fp8_derive_kernel<QM_W6_FP6_E2M3_G128>(W_fp8, S_fp8, out_W6, out_S, N, K, clip_mse);
}

extern "C" __global__ void fp8_to_fp6_e3m2_g128(
    const uint8_t* __restrict__ W_fp8, const uint8_t* __restrict__ S_fp8,
    uint8_t* __restrict__ out_W6, bf16* __restrict__ out_S,
    int N, int K, int clip_mse) {
  run_fp8_derive_kernel<QM_W6_FP6_E3M2_G128>(W_fp8, S_fp8, out_W6, out_S, N, K, clip_mse);
}

extern "C" __global__ void fp8_to_int6_g128_soa3(
    const uint8_t* __restrict__ W_fp8, const uint8_t* __restrict__ S_fp8,
    uint8_t* __restrict__ out_W6_soa, bf16* __restrict__ out_S,
    int N, int K, int clip_mse) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int stride = gridDim.x * (blockDim.x >> 5);
  const int fp8_k_blocks = (K + 127) >> 7;
  const int k_chunks = K >> 9;
  const int k_groups = K >> 7;
  const int64_t row_w_bytes = (static_cast<int64_t>(K) * 3) >> 2;

  for (int row = blockIdx.x * (blockDim.x >> 5) + warp; row < N; row += stride) {
    const fp8* src_row = reinterpret_cast<const fp8*>(W_fp8) + static_cast<int64_t>(row) * K;
    const uint8_t* src_s_row = S_fp8 + static_cast<int64_t>(row >> 7) * fp8_k_blocks;
    uint32_t* dst_w = reinterpret_cast<uint32_t*>(out_W6_soa + static_cast<int64_t>(row) * row_w_bytes);
    bf16* dst_s = out_S + static_cast<int64_t>(row) * k_groups;

    for (int c = 0; c < k_chunks; ++c) {
      uint32_t* chunk_dst = dst_w + c * 96;
      for (int g4 = 0; g4 < 4; ++g4) {
        const int g_idx = c * 4 + g4;
        const int k_base = g_idx * 128;
        const float fp8_sc = decode_ue8m0(src_s_row[k_base >> 7]);
        float vals[4];
        float amax = 0.0f;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          vals[s] = static_cast<float>(src_row[k_base + s * 32 + lane]) * fp8_sc;
          const float av = fabsf(vals[s]);
          if (av > amax) amax = av;
        }
        amax = warp_max_f32(amax);
        bf16 s_bf = __float2bfloat16_rn((amax > 0.0f) ? (amax / 63.0f) : 0.0f);
        if (clip_mse != 0 && amax > 0.0f) {
          float best_err = __builtin_inff();
          for (int ci = 0; ci < 16; ++ci) {
            const bf16 cand = __float2bfloat16_rn((amax * (1.0f - 0.025f * ci)) / 63.0f);
            const float sf = __bfloat162float(cand);
            if (sf <= 0.0f) continue;
            float err = 0.0f;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
              int q = __float2int_rn(fmaf(vals[s], 0.5f / sf, 31.5f));
              if (q < 0) q = 0; if (q > 63) q = 63;
              const float d = static_cast<float>(2 * q - 63) * sf - vals[s];
              err = fmaf(d, d, err);
            }
            err = warp_sum_f32(err);
            if (err < best_err) { best_err = err; s_bf = cand; }
          }
        }
        const float s_f = __bfloat162float(s_bf);
        if (lane == 0) dst_s[g_idx] = s_bf;

#pragma unroll
        for (int s = 0; s < 4; ++s) {
          int qi = (amax > 0.0f && s_f > 0.0f) ? __float2int_rn(fmaf(vals[s], 0.5f / s_f, 31.5f)) : 31;
          if (qi < 0) qi = 0; if (qi > 63) qi = 63;
          const uint32_t q = static_cast<uint32_t>(qi);
          const int lane8 = lane & 7;
          const uint32_t shift4 = static_cast<uint32_t>((lane8 & 1) * 16 + (lane8 >> 1) * 4);
          uint32_t c4 = (q & 0xFu) << shift4;
#pragma unroll
          for (int off = 4; off > 0; off >>= 1) c4 |= __shfl_xor_sync(0xFFFFFFFFu, c4, off, 8);
          if (lane8 == 0) {
            const int gemv_lane = g4 * 8 + s * 2 + (lane >> 4);
            const int half = (lane >> 3) & 1;
            chunk_dst[half * 32 + gemv_lane] = c4;
          }
          const int lane16 = lane & 15;
          const uint32_t shift2 = static_cast<uint32_t>((lane16 & 1) * 16 + (lane16 >> 1) * 2);
          uint32_t c2 = ((q >> 4) & 0x3u) << shift2;
#pragma unroll
          for (int off = 8; off > 0; off >>= 1) c2 |= __shfl_xor_sync(0xFFFFFFFFu, c2, off, 16);
          if (lane16 == 0) {
            const int gemv_lane = g4 * 8 + s * 2 + (lane >> 4);
            chunk_dst[64 + gemv_lane] = c2;
          }
        }
      }
    }
  }
}

// Universal mixed-bitwidth derive for `kda.qkvfg` (`5 * block_rows` FP8 rows).
// w4_mode: 0=g128_sym, 1=g64_sym, 2=g128_asym, 3=g64_asym
// w6_fmt:  0=int6_g128, 1=fp6_e2m3_g128, 2=fp6_e3m2_g128
extern "C" __global__ void fp8_to_mixed_qkvfg(
    const uint8_t* __restrict__ W_fp8,
    const uint8_t* __restrict__ S_fp8,
    uint8_t* __restrict__ out_W4,
    void* __restrict__ out_S4,
    uint8_t* __restrict__ out_W6,
    bf16* __restrict__ out_S6,
    int block_rows, int K, uint32_t bitmask,
    int w4_mode, int w6_fmt, int clip_mse) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int stride = gridDim.x * (blockDim.x >> 5);
  const int N_total = 5 * block_rows;
  const int fp8_k_blocks = (K + 127) >> 7;
  const int64_t row_w4_bytes = static_cast<int64_t>(K) >> 1;
  const int64_t row_w6_bytes = (static_cast<int64_t>(K) * 3) >> 2;
  const int w4_g_sh = (w4_mode == 1 || w4_mode == 3) ? 6 : 7;
  const int w4_s_elem = (w4_mode == 2 || w4_mode == 3) ? 4 : 2;
  const int64_t row_s4_bytes = static_cast<int64_t>(K >> w4_g_sh) * w4_s_elem;
  const int64_t row_s6_bytes = static_cast<int64_t>(K >> 7) * 2;

  for (int row = blockIdx.x * (blockDim.x >> 5) + warp; row < N_total; row += stride) {
    const int sub = row / block_rows;
    const int local_n = row - sub * block_rows;
    const bool is_4bit = ((bitmask >> sub) & 1u) != 0u;
    const int n4_before = __popc(bitmask & ((1u << sub) - 1u));
    const int packed_n = (is_4bit ? n4_before : (sub - n4_before)) * block_rows + local_n;

    const fp8* src_row = reinterpret_cast<const fp8*>(W_fp8) + static_cast<int64_t>(row) * K;
    const uint8_t* src_s_row = S_fp8 + static_cast<int64_t>(row >> 7) * fp8_k_blocks;

    if (is_4bit) {
      uint8_t* dst_w = out_W4 + static_cast<int64_t>(packed_n) * row_w4_bytes;
      void* dst_s = reinterpret_cast<uint8_t*>(out_S4) + static_cast<int64_t>(packed_n) * row_s4_bytes;
      if (w4_mode == 1) {
        run_fp8_derive_row<QM_W4_G64_SYM>(src_row, src_s_row, dst_w, dst_s, K, clip_mse, lane);
      } else if (w4_mode == 2) {
        run_fp8_derive_row<QM_W4_G128_ASYM>(src_row, src_s_row, dst_w, dst_s, K, clip_mse, lane);
      } else if (w4_mode == 3) {
        run_fp8_derive_row<QM_W4_G64_ASYM>(src_row, src_s_row, dst_w, dst_s, K, clip_mse, lane);
      } else {
        run_fp8_derive_row<QM_W4_G128_SYM>(src_row, src_s_row, dst_w, dst_s, K, clip_mse, lane);
      }
    } else {
      uint8_t* dst_w = out_W6 + static_cast<int64_t>(packed_n) * row_w6_bytes;
      void* dst_s = reinterpret_cast<uint8_t*>(out_S6) + static_cast<int64_t>(packed_n) * row_s6_bytes;
      if (w6_fmt == 1) {
        run_fp8_derive_row<QM_W6_FP6_E2M3_G128>(src_row, src_s_row, dst_w, dst_s, K, clip_mse, lane);
      } else if (w6_fmt == 2) {
        run_fp8_derive_row<QM_W6_FP6_E3M2_G128>(src_row, src_s_row, dst_w, dst_s, K, clip_mse, lane);
      } else {
        run_fp8_derive_row<QM_W6_INT6_G128>(src_row, src_s_row, dst_w, dst_s, K, clip_mse, lane);
      }
    }
  }
}

extern "C" __global__ void bf16_to_int6_g128_sym(
    const bf16* __restrict__ W_bf16,
    uint8_t* __restrict__ out_W6,
    bf16* __restrict__ out_S,
    int N, int K, int clip_mse) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int stride = gridDim.x * (blockDim.x >> 5);
  const int k_groups = K >> 7;
  const int64_t row_w_bytes = (static_cast<int64_t>(K) * 3) >> 2;

  for (int row = blockIdx.x * (blockDim.x >> 5) + warp; row < N; row += stride) {
    const bf16* src = W_bf16 + static_cast<int64_t>(row) * K;
    uint8_t* dst_w = out_W6 + static_cast<int64_t>(row) * row_w_bytes;
    uint32_t* dst_lo = reinterpret_cast<uint32_t*>(dst_w);
    uint32_t* dst_hi = reinterpret_cast<uint32_t*>(dst_w + (K >> 1));
    bf16* dst_s = out_S + static_cast<int64_t>(row) * k_groups;

    for (int g = 0; g < k_groups; ++g) {
      float vals[4];
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        vals[s] = __bfloat162float(src[g * 128 + s * 32 + lane]);
      }
      quant_group_warp<QM_W6_INT6_G128>(vals, lane, clip_mse, dst_lo + g * 16, dst_hi + g * 8, dst_s, g);
    }
  }
}

// Diagnostic LUT kernels: verify 100% bit-exact FP6 E2M3 & E3M2 BF16x2 decode across all 64 codes.
extern "C" __global__ void debug_decode_fp6_e2m3_lut(bf16* __restrict__ out64) {
  const int i = threadIdx.x;
  if (i < 32) {
    const uint32_t c0 = static_cast<uint32_t>(2 * i);
    const uint32_t c1 = static_cast<uint32_t>(2 * i + 1);
    const uint32_t lo4 = (c0 & 0xFu) | ((c1 & 0xFu) << 16);
    const uint32_t hi2 = ((c0 >> 4) & 0x3u) | (((c1 >> 4) & 0x3u) << 16);
    *reinterpret_cast<uint32_t*>(out64 + 2 * i) = decode_fp6_e2m3_pair_bf16x2(lo4, hi2);
  }
}

extern "C" __global__ void debug_decode_fp6_e3m2_lut(bf16* __restrict__ out64) {
  const int i = threadIdx.x;
  if (i < 32) {
    const uint32_t c0 = static_cast<uint32_t>(2 * i);
    const uint32_t c1 = static_cast<uint32_t>(2 * i + 1);
    const uint32_t lo4 = (c0 & 0xFu) | ((c1 & 0xFu) << 16);
    const uint32_t hi2 = ((c0 >> 4) & 0x3u) | (((c1 >> 4) & 0x3u) << 16);
    *reinterpret_cast<uint32_t*>(out64 + 2 * i) = decode_fp6_e3m2_pair_bf16x2(lo4, hi2);
  }
}

// ---------------------------------------------------------------------------
// 2. W4A16 & W6A16 GEMV + MMA Entries
// Launch geometry matches `fp8_gemv.cu`:
//   - m1, m2, m4, var8: grid=[ceil(N/8),1,1], block=[256,1,1] (32 lanes/row, 0 barriers)
//   - m8:               grid=[ceil(N/8),1,1], block=[128,1,1] (BN=8 M_LE_8 MMA)
//   - mma_m16_n8, m32_n8: grid=[ceil(N/8),1,1], block=[128,1,1] (BN=8 MMA for N=2560)
//   - mma_m16, mma_m32: grid=[ceil(N/16),1,1], block=[128,1,1] (BN=16 MMA for N>=6144)
// ---------------------------------------------------------------------------
#define DEFINE_LOWBIT_GEMV_SUITE(PREFIX, MODE, S_TYPE, MMA32_MIN_BLOCKS)                           \
  extern "C" __global__ __launch_bounds__(256, 4) void PREFIX##_gemv_m1_bf16(                      \
      const bf16* __restrict__ A, const uint8_t* __restrict__ W, const S_TYPE* __restrict__ S,     \
      bf16* __restrict__ C, int M, int N, int K) {                                                 \
    run_lowbit_gemv_exact_pdl<MODE, 1>(A, W, S, C, M, N, K);                                       \
  }                                                                                                \
  extern "C" __global__ __launch_bounds__(256, 4) void PREFIX##_gemv_m2_bf16(                      \
      const bf16* __restrict__ A, const uint8_t* __restrict__ W, const S_TYPE* __restrict__ S,     \
      bf16* __restrict__ C, int M, int N, int K) {                                                 \
    run_lowbit_gemv_exact_pdl<MODE, 2>(A, W, S, C, M, N, K);                                       \
  }                                                                                                \
  extern "C" __global__ __launch_bounds__(256, 4) void PREFIX##_gemv_m4_bf16(                      \
      const bf16* __restrict__ A, const uint8_t* __restrict__ W, const S_TYPE* __restrict__ S,     \
      bf16* __restrict__ C, int M, int N, int K) {                                                 \
    run_lowbit_gemv_exact_pdl<MODE, 4>(A, W, S, C, M, N, K);                                       \
  }                                                                                                \
  extern "C" __global__ __launch_bounds__(128, 6) void PREFIX##_gemv_m8_bf16(                      \
      const bf16* __restrict__ A, const uint8_t* __restrict__ W, const S_TYPE* __restrict__ S,     \
      bf16* __restrict__ C, int M, int N, int K) {                                                 \
    run_lowbit_mma_bf16_pdl<MODE, 1, 2, true>(A, W, S, C, M, N, K);                                \
  }                                                                                                \
  extern "C" __global__ __launch_bounds__(256, 3) void PREFIX##_gemv_var8_bf16(                    \
      const bf16* __restrict__ A, const uint8_t* __restrict__ W, const S_TYPE* __restrict__ S,     \
      bf16* __restrict__ C, int M, int N, int K) {                                                 \
    run_lowbit_gemv_var8_pdl<MODE>(A, W, S, C, M, N, K);                                           \
  }                                                                                                \
  extern "C" __global__ __launch_bounds__(128, 6) void PREFIX##_mma_m16_bf16(                      \
      const bf16* __restrict__ A, const uint8_t* __restrict__ W, const S_TYPE* __restrict__ S,     \
      bf16* __restrict__ C, int M, int N, int K) {                                                 \
    run_lowbit_mma_bf16_pdl<MODE, 1, 2, false>(A, W, S, C, M, N, K);                               \
  }                                                                                                \
  extern "C" __global__ __launch_bounds__(128, 6) void PREFIX##_mma_m16_n8_bf16(                   \
      const bf16* __restrict__ A, const uint8_t* __restrict__ W, const S_TYPE* __restrict__ S,     \
      bf16* __restrict__ C, int M, int N, int K) {                                                 \
    run_lowbit_mma_bf16_pdl<MODE, 1, 1, false>(A, W, S, C, M, N, K);                               \
  }                                                                                                \
  extern "C" __global__ __launch_bounds__(128, MMA32_MIN_BLOCKS) void PREFIX##_mma_m32_bf16(       \
      const bf16* __restrict__ A, const uint8_t* __restrict__ W, const S_TYPE* __restrict__ S,     \
      bf16* __restrict__ C, int M, int N, int K) {                                                 \
    run_lowbit_mma_bf16_pdl<MODE, 2, 2, false>(A, W, S, C, M, N, K);                               \
  }                                                                                                \
  extern "C" __global__ __launch_bounds__(128, 4) void PREFIX##_mma_m32_n8_bf16(                   \
      const bf16* __restrict__ A, const uint8_t* __restrict__ W, const S_TYPE* __restrict__ S,     \
      bf16* __restrict__ C, int M, int N, int K) {                                                 \
    run_lowbit_mma_bf16_pdl<MODE, 2, 1, false>(A, W, S, C, M, N, K);                               \
  }

DEFINE_LOWBIT_GEMV_SUITE(w4_g128s,       QM_W4_G128_SYM,      bf16,     4)
DEFINE_LOWBIT_GEMV_SUITE(w4_g64s,        QM_W4_G64_SYM,       bf16,     4)
DEFINE_LOWBIT_GEMV_SUITE(w4_g128a,       QM_W4_G128_ASYM,     uint32_t, 4)
DEFINE_LOWBIT_GEMV_SUITE(w4_g64a,        QM_W4_G64_ASYM,      uint32_t, 4)
DEFINE_LOWBIT_GEMV_SUITE(w6_int6_g128,   QM_W6_INT6_G128,     bf16,     4)
DEFINE_LOWBIT_GEMV_SUITE(w6_fp6_e2m3_g128, QM_W6_FP6_E2M3_G128, bf16,   4)
DEFINE_LOWBIT_GEMV_SUITE(w6_fp6_e3m2_g128, QM_W6_FP6_E3M2_G128, bf16,   4)

// 256-bit v8.b32 (K_STEP=512) A/B comparison entries (Grid: [ceil(N/8),1,1], Block: [64,1,1])
extern "C" __global__ __launch_bounds__(64, 10) void w4_g128s_v8_gemv_m1_bf16(
    const bf16* __restrict__ A, const uint8_t* __restrict__ W, const bf16* __restrict__ S,
    bf16* __restrict__ C, int M, int N, int K) {
  run_lowbit_gemv_v8_exact_pdl<QM_W4_G128_SYM, 1>(A, W, S, C, M, N, K);
}
extern "C" __global__ __launch_bounds__(64, 8) void w4_g128s_v8_gemv_m4_bf16(
    const bf16* __restrict__ A, const uint8_t* __restrict__ W, const bf16* __restrict__ S,
    bf16* __restrict__ C, int M, int N, int K) {
  run_lowbit_gemv_v8_exact_pdl<QM_W4_G128_SYM, 4>(A, W, S, C, M, N, K);
}
extern "C" __global__ __launch_bounds__(64, 8) void w4_g128s_v8_gemv_m8_bf16(
    const bf16* __restrict__ A, const uint8_t* __restrict__ W, const bf16* __restrict__ S,
    bf16* __restrict__ C, int M, int N, int K) {
  run_lowbit_gemv_v8_exact_pdl<QM_W4_G128_SYM, 8>(A, W, S, C, M, N, K);
}
extern "C" __global__ __launch_bounds__(64, 10) void w6_int6_g128_v8_gemv_m1_bf16(
    const bf16* __restrict__ A, const uint8_t* __restrict__ W, const bf16* __restrict__ S,
    bf16* __restrict__ C, int M, int N, int K) {
  run_lowbit_gemv_v8_exact_pdl<QM_W6_INT6_G128, 1>(A, W, S, C, M, N, K);
}
extern "C" __global__ __launch_bounds__(64, 8) void w6_int6_g128_v8_gemv_m4_bf16(
    const bf16* __restrict__ A, const uint8_t* __restrict__ W, const bf16* __restrict__ S,
    bf16* __restrict__ C, int M, int N, int K) {
  run_lowbit_gemv_v8_exact_pdl<QM_W6_INT6_G128, 4>(A, W, S, C, M, N, K);
}
extern "C" __global__ __launch_bounds__(64, 6) void w6_int6_g128_v8_gemv_m8_bf16(
    const bf16* __restrict__ A, const uint8_t* __restrict__ W, const bf16* __restrict__ S,
    bf16* __restrict__ C, int M, int N, int K) {
  run_lowbit_gemv_v8_exact_pdl<QM_W6_INT6_G128, 8>(A, W, S, C, M, N, K);
}

// W6 INT6 SOA3 layout comparison entries (Grid: [ceil(N/8),1,1], Block: [256,1,1])
extern "C" __global__ __launch_bounds__(256, 4) void w6_int6_g128_soa3_gemv_m1_bf16(
    const bf16* __restrict__ A, const uint8_t* __restrict__ W, const bf16* __restrict__ S,
    bf16* __restrict__ C, int M, int N, int K) {
  run_w6_int6_soa3_exact_pdl<1>(A, W, S, C, M, N, K);
}
extern "C" __global__ __launch_bounds__(256, 4) void w6_int6_g128_soa3_gemv_m4_bf16(
    const bf16* __restrict__ A, const uint8_t* __restrict__ W, const bf16* __restrict__ S,
    bf16* __restrict__ C, int M, int N, int K) {
  run_w6_int6_soa3_exact_pdl<4>(A, W, S, C, M, N, K);
}
extern "C" __global__ __launch_bounds__(256, 3) void w6_int6_g128_soa3_gemv_m8_bf16(
    const bf16* __restrict__ A, const uint8_t* __restrict__ W, const bf16* __restrict__ S,
    bf16* __restrict__ C, int M, int N, int K) {
  run_w6_int6_soa3_exact_pdl<8>(A, W, S, C, M, N, K);
}

// ---------------------------------------------------------------------------
// 3. Fused Shared-Expert Gate+Up + SwiGLU Entries
//   - m1, m2, m4, var8: grid=[ceil(inter/4),1,1], block=[128,1,1] (192 CTAs = 16 warps/SM)
//   - m8, mma_m16, mma_m32: grid=[ceil(inter/8),1,1], block=[256,1,1] (96 CTAs = 16 warps/SM)
// ---------------------------------------------------------------------------
#define DEFINE_SH_GU_SWIGLU_SUITE(PREFIX, MODE, S_TYPE)                                            \
  extern "C" __global__ __launch_bounds__(128, 4) void PREFIX##_sh_gu_swiglu_m1_bf16(              \
      const bf16* __restrict__ A, const uint8_t* __restrict__ W, const S_TYPE* __restrict__ S,     \
      bf16* __restrict__ C, int M, int inter, int K, float limit) {                                \
    run_lowbit_sh_gu_swiglu_exact_pdl<MODE, 1>(A, W, S, C, M, inter, K, limit);                    \
  }                                                                                                \
  extern "C" __global__ __launch_bounds__(128, 4) void PREFIX##_sh_gu_swiglu_m2_bf16(              \
      const bf16* __restrict__ A, const uint8_t* __restrict__ W, const S_TYPE* __restrict__ S,     \
      bf16* __restrict__ C, int M, int inter, int K, float limit) {                                \
    run_lowbit_sh_gu_swiglu_exact_pdl<MODE, 2>(A, W, S, C, M, inter, K, limit);                    \
  }                                                                                                \
  extern "C" __global__ __launch_bounds__(128, 4) void PREFIX##_sh_gu_swiglu_m4_bf16(              \
      const bf16* __restrict__ A, const uint8_t* __restrict__ W, const S_TYPE* __restrict__ S,     \
      bf16* __restrict__ C, int M, int inter, int K, float limit) {                                \
    run_lowbit_sh_gu_swiglu_exact_pdl<MODE, 4>(A, W, S, C, M, inter, K, limit);                    \
  }                                                                                                \
  extern "C" __global__ __launch_bounds__(256, 2) void PREFIX##_sh_gu_swiglu_m8_bf16(              \
      const bf16* __restrict__ A, const uint8_t* __restrict__ W, const S_TYPE* __restrict__ S,     \
      bf16* __restrict__ C, int M, int inter, int K, float limit) {                                \
    run_lowbit_sh_gu_swiglu_mma_pdl<MODE, 1, true>(A, W, S, C, M, inter, K, limit);                \
  }                                                                                                \
  extern "C" __global__ __launch_bounds__(128, 4) void PREFIX##_sh_gu_swiglu_var8_bf16(            \
      const bf16* __restrict__ A, const uint8_t* __restrict__ W, const S_TYPE* __restrict__ S,     \
      bf16* __restrict__ C, int M, int inter, int K, float limit) {                                \
    run_lowbit_sh_gu_swiglu_var8_pdl<MODE>(A, W, S, C, M, inter, K, limit);                        \
  }                                                                                                \
  extern "C" __global__ __launch_bounds__(256, 2) void PREFIX##_sh_gu_swiglu_mma_m16_bf16(         \
      const bf16* __restrict__ A, const uint8_t* __restrict__ W, const S_TYPE* __restrict__ S,     \
      bf16* __restrict__ C, int M, int inter, int K, float limit) {                                \
    run_lowbit_sh_gu_swiglu_mma_pdl<MODE, 1, false>(A, W, S, C, M, inter, K, limit);               \
  }                                                                                                \
  extern "C" __global__ __launch_bounds__(256, 2) void PREFIX##_sh_gu_swiglu_mma_m32_bf16(         \
      const bf16* __restrict__ A, const uint8_t* __restrict__ W, const S_TYPE* __restrict__ S,     \
      bf16* __restrict__ C, int M, int inter, int K, float limit) {                                \
    run_lowbit_sh_gu_swiglu_mma_pdl<MODE, 2, false>(A, W, S, C, M, inter, K, limit);               \
  }

DEFINE_SH_GU_SWIGLU_SUITE(w4_g128s,         QM_W4_G128_SYM,      bf16)
DEFINE_SH_GU_SWIGLU_SUITE(w4_g64s,          QM_W4_G64_SYM,       bf16)
DEFINE_SH_GU_SWIGLU_SUITE(w4_g128a,         QM_W4_G128_ASYM,     uint32_t)
DEFINE_SH_GU_SWIGLU_SUITE(w4_g64a,          QM_W4_G64_ASYM,      uint32_t)
DEFINE_SH_GU_SWIGLU_SUITE(w6_int6_g128,     QM_W6_INT6_G128,     bf16)
DEFINE_SH_GU_SWIGLU_SUITE(w6_fp6_e2m3_g128, QM_W6_FP6_E2M3_G128, bf16)
DEFINE_SH_GU_SWIGLU_SUITE(w6_fp6_e3m2_g128, QM_W6_FP6_E3M2_G128, bf16)

// ---------------------------------------------------------------------------
// 4. Single-Launch Mixed-Bitwidth `kda.qkvfg` Entries
//   - m1, m2, m4, var8: grid=[ceil(5*block_rows/8),1,1], block=[256,1,1]
//   - m8:               grid=[ceil(5*block_rows/8),1,1], block=[128,1,1] (BN=8 M_LE_8 MMA)
//   - mma_m16, mma_m32: grid=[ceil(5*block_rows/16),1,1], block=[128,1,1] (BN=16 MMA)
// ---------------------------------------------------------------------------
#define DEFINE_MIXED_QKVFG_SUITE(PREFIX, W4M, W6M)                                                 \
  extern "C" __global__ __launch_bounds__(256, 4) void PREFIX##_m1_bf16(                           \
      const bf16* __restrict__ A, const uint8_t* __restrict__ W4, const void* __restrict__ S4,     \
      const uint8_t* __restrict__ W6, const bf16* __restrict__ S6, bf16* __restrict__ C,           \
      int M, int block_rows, int K, uint32_t bitmask) {                                            \
    run_mixed_qkvfg_exact_pdl<W4M, W6M, 1>(A, W4, S4, W6, S6, C, M, block_rows, K, bitmask);       \
  }                                                                                                \
  extern "C" __global__ __launch_bounds__(256, 4) void PREFIX##_m2_bf16(                           \
      const bf16* __restrict__ A, const uint8_t* __restrict__ W4, const void* __restrict__ S4,     \
      const uint8_t* __restrict__ W6, const bf16* __restrict__ S6, bf16* __restrict__ C,           \
      int M, int block_rows, int K, uint32_t bitmask) {                                            \
    run_mixed_qkvfg_exact_pdl<W4M, W6M, 2>(A, W4, S4, W6, S6, C, M, block_rows, K, bitmask);       \
  }                                                                                                \
  extern "C" __global__ __launch_bounds__(256, 4) void PREFIX##_m4_bf16(                           \
      const bf16* __restrict__ A, const uint8_t* __restrict__ W4, const void* __restrict__ S4,     \
      const uint8_t* __restrict__ W6, const bf16* __restrict__ S6, bf16* __restrict__ C,           \
      int M, int block_rows, int K, uint32_t bitmask) {                                            \
    run_mixed_qkvfg_exact_pdl<W4M, W6M, 4>(A, W4, S4, W6, S6, C, M, block_rows, K, bitmask);       \
  }                                                                                                \
  extern "C" __global__ __launch_bounds__(128, 6) void PREFIX##_m8_bf16(                           \
      const bf16* __restrict__ A, const uint8_t* __restrict__ W4, const void* __restrict__ S4,     \
      const uint8_t* __restrict__ W6, const bf16* __restrict__ S6, bf16* __restrict__ C,           \
      int M, int block_rows, int K, uint32_t bitmask) {                                            \
    run_mixed_qkvfg_mma_pdl<W4M, W6M, 1, 2, true>(A, W4, S4, W6, S6, C, M, block_rows, K, bitmask);\
  }                                                                                                \
  extern "C" __global__ __launch_bounds__(256, 3) void PREFIX##_var8_bf16(                         \
      const bf16* __restrict__ A, const uint8_t* __restrict__ W4, const void* __restrict__ S4,     \
      const uint8_t* __restrict__ W6, const bf16* __restrict__ S6, bf16* __restrict__ C,           \
      int M, int block_rows, int K, uint32_t bitmask) {                                            \
    run_mixed_qkvfg_var8_pdl<W4M, W6M>(A, W4, S4, W6, S6, C, M, block_rows, K, bitmask);           \
  }                                                                                                \
  extern "C" __global__ __launch_bounds__(128, 4) void PREFIX##_mma_m16_bf16(                      \
      const bf16* __restrict__ A, const uint8_t* __restrict__ W4, const void* __restrict__ S4,     \
      const uint8_t* __restrict__ W6, const bf16* __restrict__ S6, bf16* __restrict__ C,           \
      int M, int block_rows, int K, uint32_t bitmask) {                                            \
    run_mixed_qkvfg_mma_pdl<W4M, W6M, 1, 2, false>(A, W4, S4, W6, S6, C, M, block_rows, K, bitmask);\
  }                                                                                                \
  extern "C" __global__ __launch_bounds__(128, 3) void PREFIX##_mma_m32_bf16(                      \
      const bf16* __restrict__ A, const uint8_t* __restrict__ W4, const void* __restrict__ S4,     \
      const uint8_t* __restrict__ W6, const bf16* __restrict__ S6, bf16* __restrict__ C,           \
      int M, int block_rows, int K, uint32_t bitmask) {                                            \
    run_mixed_qkvfg_mma_pdl<W4M, W6M, 2, 2, false>(A, W4, S4, W6, S6, C, M, block_rows, K, bitmask);\
  }

DEFINE_MIXED_QKVFG_SUITE(mixed_qkvfg_i4s_i6,         QM_W4_G128_SYM,  QM_W6_INT6_G128)
DEFINE_MIXED_QKVFG_SUITE(mixed_qkvfg_i4s_fp6e2m3,    QM_W4_G128_SYM,  QM_W6_FP6_E2M3_G128)
DEFINE_MIXED_QKVFG_SUITE(mixed_qkvfg_i4g64s_fp6e2m3, QM_W4_G64_SYM,   QM_W6_FP6_E2M3_G128)
DEFINE_MIXED_QKVFG_SUITE(mixed_qkvfg_i4g64a_i6,      QM_W4_G64_ASYM,  QM_W6_INT6_G128)
DEFINE_MIXED_QKVFG_SUITE(mixed_qkvfg_i4g64a_fp6e2m3, QM_W4_G64_ASYM,  QM_W6_FP6_E2M3_G128)
DEFINE_MIXED_QKVFG_SUITE(mixed_qkvfg_i4a_i6,         QM_W4_G128_ASYM, QM_W6_INT6_G128)
DEFINE_MIXED_QKVFG_SUITE(mixed_qkvfg_i4a_fp6e2m3,    QM_W4_G128_ASYM, QM_W6_FP6_E2M3_G128)

// ---------------------------------------------------------------------------
// 5. Bonus `lm_head` Group-128 INT6 -> FP32 Entries (Full M = 1..64+ Coverage)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 2) void lm_head_int6_g128_m1_f32(
    const bf16* __restrict__ A, const uint8_t* __restrict__ W, const bf16* __restrict__ S,
    float* __restrict__ C, int M, int N, int K) {
  run_lm_head_int6_g128_mma_f32_pdl<1, true>(A, W, S, C, M, N, K);
}

extern "C" __global__ __launch_bounds__(256, 2) void lm_head_int6_g128_m8_f32(
    const bf16* __restrict__ A, const uint8_t* __restrict__ W, const bf16* __restrict__ S,
    float* __restrict__ C, int M, int N, int K) {
  run_lm_head_int6_g128_mma_f32_pdl<1, true>(A, W, S, C, M, N, K);
}

extern "C" __global__ __launch_bounds__(256, 2) void lm_head_int6_g128_m16_f32(
    const bf16* __restrict__ A, const uint8_t* __restrict__ W, const bf16* __restrict__ S,
    float* __restrict__ C, int M, int N, int K) {
  run_lm_head_int6_g128_mma_f32_pdl<1, false>(A, W, S, C, M, N, K);
}

extern "C" __global__ __launch_bounds__(256, 2) void lm_head_int6_g128_m32_f32(
    const bf16* __restrict__ A, const uint8_t* __restrict__ W, const bf16* __restrict__ S,
    float* __restrict__ C, int M, int N, int K) {
  run_lm_head_int6_g128_mma_f32_pdl<2, false>(A, W, S, C, M, N, K);
}

extern "C" __global__ __launch_bounds__(256, 2) void lm_head_int6_g128_m64_f32(
    const bf16* __restrict__ A, const uint8_t* __restrict__ W, const bf16* __restrict__ S,
    float* __restrict__ C, int M, int N, int K) {
  run_lm_head_int6_g128_mma_m64_2wg_f32_pdl(A, W, S, C, M, N, K);
}
