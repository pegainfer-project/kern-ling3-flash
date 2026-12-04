// SPDX-License-Identifier: Apache-2.0
// SM120/SM121 CUTLASS PtrArray (num_groups=1) blockwise-scaled FP8 GEMM
// (1x128 activation scales MN-major + 128x128 weight scales K-major, BF16 output).

#if !defined(FP8_METADATA_PROBE) && defined(__CUDA_ARCH_LIST__) && (__CUDA_ARCH_LIST__ < 1200)
#define FP8_METADATA_PROBE 1
#endif

#ifdef FP8_METADATA_PROBE
#define CUTLASS_ENABLE_DIRECT_CUDA_DRIVER_CALL 1
#include <cuda.h>
#include <cstdio>
#include <cstring>
#include <vector>
struct CapturedTmaCall {
  uint64_t magic;
  int format, rank, interleave, swizzle, l2_promotion, oob_fill;
  uint64_t global_dim[5];
  uint64_t global_strides[4];
  uint32_t box_dim[5];
  uint32_t elem_strides[5];
};
static std::vector<CapturedTmaCall> g_tma_calls;
extern "C" CUresult CUDAAPI cuTensorMapEncodeTiled(
    CUtensorMap* tensorMap,
    CUtensorMapDataType tensorDataType,
    cuuint32_t tensorRank,
    void* globalAddress,
    const cuuint64_t* globalDim,
    const cuuint64_t* globalStrides,
    const cuuint32_t* boxDim,
    const cuuint32_t* elementStrides,
    CUtensorMapInterleave interleave,
    CUtensorMapSwizzle swizzle,
    CUtensorMapL2promotion l2Promotion,
    CUtensorMapFloatOOBfill oobFill) {
  (void)globalAddress;
  CapturedTmaCall c{};
  c.magic = 0xCAFE000000000000ULL + g_tma_calls.size();
  c.format = int(tensorDataType);
  c.rank = int(tensorRank);
  c.interleave = int(interleave);
  c.swizzle = int(swizzle);
  c.l2_promotion = int(l2Promotion);
  c.oob_fill = int(oobFill);
  for (uint32_t i = 0; i < tensorRank && i < 5; ++i) {
    c.global_dim[i] = globalDim[i];
    c.box_dim[i] = boxDim[i];
    c.elem_strides[i] = elementStrides[i];
  }
  for (uint32_t i = 0; i + 1 < tensorRank && i < 4; ++i) {
    c.global_strides[i] = globalStrides[i];
  }
  g_tma_calls.push_back(c);
  std::memset(tensorMap, 0, sizeof(*tensorMap));
  std::memcpy(tensorMap, &c.magic, sizeof(c.magic));
  return CUDA_SUCCESS;
}
#endif

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cute/tensor.hpp>
#include <cutlass/cutlass.h>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/dispatch_policy.hpp>
#include <cutlass/gemm/group_array_problem_shape.hpp>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/layout/matrix.h>
#include <cutlass/numeric_types.h>

namespace fp8_sm120 {

using namespace cute;

template <class StrideIntT>
CUTLASS_HOST_DEVICE cute::Stride<StrideIntT, cute::Int<1>, cute::Int<0>> make_packed_stride(
    cute::Stride<StrideIntT, cute::Int<1>, cute::Int<0>> s, cute::Shape<int, int, int> shape_MKL) {
  auto s_copy = s;
  cute::get<0>(s_copy) = static_cast<StrideIntT>(cute::get<1>(shape_MKL));
  return s_copy;
}

template <class StrideIntT>
CUTLASS_HOST_DEVICE cute::Stride<cute::Int<1>, StrideIntT, cute::Int<0>> make_packed_stride(
    cute::Stride<cute::Int<1>, StrideIntT, cute::Int<0>> s, cute::Shape<int, int, int> shape_MKL) {
  auto s_copy = s;
  cute::get<1>(s_copy) = static_cast<StrideIntT>(cute::get<0>(shape_MKL));
  return s_copy;
}

using ProblemShape = cutlass::gemm::GroupProblemShape<Shape<int, int, int>>;
using ElementA = cutlass::float_e4m3_t;
using LayoutA = cutlass::layout::RowMajor;
constexpr int AlignmentA = 16;

using ElementB = cutlass::float_e4m3_t;
using LayoutB = cutlass::layout::ColumnMajor;
constexpr int AlignmentB = 16;

using ElementC = void;
using ElementD = cutlass::bfloat16_t;
using LayoutD = cutlass::layout::RowMajor;
constexpr int AlignmentD = 8;

using ElementAccumulator = float;
using ElementCompute = float;
using ElementSF = float;
using ClusterShape = Shape<_1, _1, _1>;

using ScaleConfig = cutlass::detail::Sm120BlockwiseScaleConfig<
    1, 128, 128, cute::UMMA::Major::MN, cute::UMMA::Major::K>;
using LayoutSFA = decltype(ScaleConfig::deduce_layoutSFA());
using LayoutSFB = decltype(ScaleConfig::deduce_layoutSFB());

template <class TileShape, class Schedule>
struct Traits {
  using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
      cutlass::arch::Sm120, cutlass::arch::OpClassTensorOp,
      TileShape, ClusterShape,
      cutlass::epilogue::collective::EpilogueTileAuto,
      ElementAccumulator, ElementCompute,
      ElementC, LayoutD*, AlignmentD,
      ElementD, LayoutD*, AlignmentD,
      cutlass::epilogue::collective::EpilogueScheduleAuto>::CollectiveOp;

  using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
      cutlass::arch::Sm120, cutlass::arch::OpClassTensorOp,
      ElementA, cute::tuple<LayoutA*, LayoutSFA*>, AlignmentA,
      ElementB, cute::tuple<LayoutB*, LayoutSFB*>, AlignmentB,
      ElementAccumulator,
      TileShape, ClusterShape,
      cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(
          sizeof(typename CollectiveEpilogue::SharedStorage))>,
      Schedule>::CollectiveOp;

  using BaseKernel = cutlass::gemm::kernel::GemmUniversal<
      ProblemShape, CollectiveMainloop, CollectiveEpilogue, void>;
};

struct KernelCoop128 : public Traits<Shape<_128, _128, _128>, cutlass::gemm::KernelScheduleSm120Blockwise>::BaseKernel {};
struct KernelPing64  : public Traits<Shape<_64, _128, _128>, cutlass::gemm::KernelTmaWarpSpecializedBlockwisePingpongSm120>::BaseKernel {};

using UnderlyingProblemShape = typename ProblemShape::UnderlyingProblemShape;
using StrideA = typename KernelCoop128::InternalStrideA;
using StrideB = typename KernelCoop128::InternalStrideB;
using StrideD = typename KernelCoop128::InternalStrideD;

static_assert(std::is_same_v<typename KernelPing64::InternalStrideA, StrideA>);
static_assert(std::is_same_v<typename KernelPing64::InternalStrideB, StrideB>);
static_assert(std::is_same_v<typename KernelPing64::InternalStrideD, StrideD>);
static_assert(KernelCoop128::SharedStorageSize <= 101376, "Coop128 exceeds SM120 99KiB SMEM");
static_assert(KernelPing64::SharedStorageSize <= 101376, "Ping64 exceeds SM120 99KiB SMEM");

}  // namespace fp8_sm120

#ifndef FP8_METADATA_PROBE

__device__ __forceinline__ void sm120_pdl_wait() {
#if (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void sm120_pdl_launch_dependents() {
#if (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ void write_ptr_array_descs(
    const uint8_t* W,
    __nv_bfloat16* C,
    const uint8_t* AQ,
    const float* SA,
    float* SW_f32,
    void* problem_sizes_out,
    void* A_ptr_out,
    void* B_ptr_out,
    void* SFA_ptr_out,
    void* SFB_ptr_out,
    void* D_ptr_out,
    void* stride_A_out,
    void* stride_B_out,
    void* stride_D_out,
    void* layout_SFA_out,
    void* layout_SFB_out,
    int M, int N, int K) {
  auto* ps = reinterpret_cast<fp8_sm120::UnderlyingProblemShape*>(problem_sizes_out);
  auto** a_ptr = reinterpret_cast<const fp8_sm120::ElementA**>(A_ptr_out);
  auto** b_ptr = reinterpret_cast<const fp8_sm120::ElementB**>(B_ptr_out);
  auto** sfa_ptr = reinterpret_cast<const fp8_sm120::ElementSF**>(SFA_ptr_out);
  auto** sfb_ptr = reinterpret_cast<const fp8_sm120::ElementSF**>(SFB_ptr_out);
  auto** d_ptr = reinterpret_cast<fp8_sm120::ElementD**>(D_ptr_out);
  auto* dA = reinterpret_cast<fp8_sm120::StrideA*>(stride_A_out);
  auto* dB = reinterpret_cast<fp8_sm120::StrideB*>(stride_B_out);
  auto* dD = reinterpret_cast<fp8_sm120::StrideD*>(stride_D_out);
  auto* lSFA = reinterpret_cast<fp8_sm120::LayoutSFA*>(layout_SFA_out);
  auto* lSFB = reinterpret_cast<fp8_sm120::LayoutSFB*>(layout_SFB_out);

  ps[0] = fp8_sm120::UnderlyingProblemShape(M, N, K);
  dA[0] = fp8_sm120::make_packed_stride(fp8_sm120::StrideA{}, {M, K, 1});
  dB[0] = fp8_sm120::make_packed_stride(fp8_sm120::StrideB{}, {N, K, 1});
  dD[0] = fp8_sm120::make_packed_stride(fp8_sm120::StrideD{}, {M, N, 1});
  a_ptr[0] = reinterpret_cast<const fp8_sm120::ElementA*>(AQ);
  b_ptr[0] = reinterpret_cast<const fp8_sm120::ElementB*>(W);
  sfa_ptr[0] = SA;
  sfb_ptr[0] = SW_f32;
  d_ptr[0] = reinterpret_cast<fp8_sm120::ElementD*>(C);
  lSFA[0] = fp8_sm120::ScaleConfig::tile_atom_to_shape_SFA(cute::make_shape(M, N, K, 1));
  lSFB[0] = fp8_sm120::ScaleConfig::tile_atom_to_shape_SFB(cute::make_shape(M, N, K, 1));
}

// Fused vectorized BF16 -> FP8 (1x128, MN-major SA) activation quantization +
// UE8M0 -> FP32 weight scale unpack (K-major SFB) + PtrArray (num_groups=1) arg prep.
// Supports both Block=128 (8 rows/CTA) and Block=256 (16 rows/CTA) dynamically;
// Grid: [ceil_div(M, blockDim.x / 16), K / 128, 1], PDL-enabled.
extern "C" __global__ __launch_bounds__(256) void fp8_quant_and_prep_sm120(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ S_W,
    __nv_bfloat16* __restrict__ C,
    uint8_t* __restrict__ AQ,
    float* __restrict__ SA,
    float* __restrict__ SW_f32,
    void* problem_sizes_out,
    void* A_ptr_out,
    void* B_ptr_out,
    void* SFA_ptr_out,
    void* SFB_ptr_out,
    void* D_ptr_out,
    void* stride_A_out,
    void* stride_B_out,
    void* stride_D_out,
    void* layout_SFA_out,
    void* layout_SFB_out,
    int M, int N, int K) {
  const int tid = threadIdx.x;
  const int hw = tid >> 4;
  const int lane16 = tid & 15;
  const int rows_per_cta = blockDim.x >> 4;
  const int row = blockIdx.x * rows_per_cta + hw;
  const int kb = blockIdx.y;
  const int k_blocks = K >> 7;

  // Block (0, 0) unpacks immutable S_W -> SW_f32 and populates PtrArray descriptors BEFORE pdl_wait().
  if (blockIdx.x == 0 && blockIdx.y == 0) {
    const int n_blocks = N >> 7;
    const int total_sw = n_blocks * k_blocks;
    for (int i = tid; i < total_sw; i += blockDim.x) {
      SW_f32[i] = __uint_as_float(static_cast<uint32_t>(S_W[i]) << 23);
    }
    if (tid == 0) {
      write_ptr_array_descs(
          W, C, AQ, SA, SW_f32,
          problem_sizes_out, A_ptr_out, B_ptr_out, SFA_ptr_out, SFB_ptr_out, D_ptr_out,
          stride_A_out, stride_B_out, stride_D_out, layout_SFA_out, layout_SFB_out,
          M, N, K);
    }
  }

  sm120_pdl_wait();

  if (row < M) {
    const uint32_t hw_mask = (hw & 1) ? 0xFFFF0000u : 0x0000FFFFu;
    const int k_off = (kb << 7) + (lane16 << 3);
    const uint4 raw = *reinterpret_cast<const uint4*>(A + static_cast<int64_t>(row) * K + k_off);
    float v[8];
    v[0] = __uint_as_float(raw.x << 16);
    v[1] = __uint_as_float(raw.x & 0xFFFF0000u);
    v[2] = __uint_as_float(raw.y << 16);
    v[3] = __uint_as_float(raw.y & 0xFFFF0000u);
    v[4] = __uint_as_float(raw.z << 16);
    v[5] = __uint_as_float(raw.z & 0xFFFF0000u);
    v[6] = __uint_as_float(raw.w << 16);
    v[7] = __uint_as_float(raw.w & 0xFFFF0000u);

    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
      amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, off, 16));
    }

    const float scale = fmaxf(amax, 1e-12f) * (1.0f / 448.0f);
    const float inv_scale = __fdiv_rn(1.0f, scale);
    if (lane16 == 0) {
      SA[static_cast<int64_t>(kb) * M + row] = scale;
    }

    uint16_t q2[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;"
          : "=h"(q2[i])
          : "f"(v[2 * i] * inv_scale), "f"(v[2 * i + 1] * inv_scale));
    }
    *reinterpret_cast<uint2*>(AQ + static_cast<int64_t>(row) * K + k_off) =
        *reinterpret_cast<const uint2*>(q2);
  }
  sm120_pdl_launch_dependents();
}

// Row-contiguous vectorized BF16 -> FP8 (1x128, MN-major SA) + S_W unpack + PtrArray prep.
// Each CTA processes an entire contiguous row of A[row, 0..K-1] in 100% coalesced DRAM bursts.
// Grid: [M, 1, 1], Block: [256, 1, 1] (16 half-warps = 2048 elems/pass), PDL-enabled.
extern "C" __global__ __launch_bounds__(256, 4) void fp8_quant_and_prep_row_sm120(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ S_W,
    __nv_bfloat16* __restrict__ C,
    uint8_t* __restrict__ AQ,
    float* __restrict__ SA,
    float* __restrict__ SW_f32,
    void* problem_sizes_out,
    void* A_ptr_out,
    void* B_ptr_out,
    void* SFA_ptr_out,
    void* SFB_ptr_out,
    void* D_ptr_out,
    void* stride_A_out,
    void* stride_B_out,
    void* stride_D_out,
    void* layout_SFA_out,
    void* layout_SFB_out,
    int M, int N, int K) {
  const int tid = threadIdx.x;
  const int hw = tid >> 4;        // 0..15
  const int lane16 = tid & 15;    // 0..15
  const int row = blockIdx.x;
  const int k_blocks = K >> 7;

  if (row == 0) {
    const int n_blocks = N >> 7;
    const int total_sw = n_blocks * k_blocks;
    for (int i = tid; i < total_sw; i += 256) {
      SW_f32[i] = __uint_as_float(static_cast<uint32_t>(S_W[i]) << 23);
    }
    if (tid == 0) {
      write_ptr_array_descs(
          W, C, AQ, SA, SW_f32,
          problem_sizes_out, A_ptr_out, B_ptr_out, SFA_ptr_out, SFB_ptr_out, D_ptr_out,
          stride_A_out, stride_B_out, stride_D_out, layout_SFA_out, layout_SFB_out,
          M, N, K);
    }
  }

  sm120_pdl_wait();

  if (row < M) {
    const uint32_t hw_mask = (hw & 1) ? 0xFFFF0000u : 0x0000FFFFu;
    const __nv_bfloat16* a_row = A + static_cast<int64_t>(row) * K;
    uint8_t* aq_row = AQ + static_cast<int64_t>(row) * K;
    for (int kb = hw; kb < k_blocks; kb += 16) {
      const int k_off = (kb << 7) + (lane16 << 3);
      const uint4 raw = *reinterpret_cast<const uint4*>(a_row + k_off);
      float v[8];
      v[0] = __uint_as_float(raw.x << 16);
      v[1] = __uint_as_float(raw.x & 0xFFFF0000u);
      v[2] = __uint_as_float(raw.y << 16);
      v[3] = __uint_as_float(raw.y & 0xFFFF0000u);
      v[4] = __uint_as_float(raw.z << 16);
      v[5] = __uint_as_float(raw.z & 0xFFFF0000u);
      v[6] = __uint_as_float(raw.w << 16);
      v[7] = __uint_as_float(raw.w & 0xFFFF0000u);

      float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
      amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, off, 16));
      }

      const float scale = fmaxf(amax, 1e-12f) * (1.0f / 448.0f);
      const float inv_scale = __fdiv_rn(1.0f, scale);
      if (lane16 == 0) {
        SA[static_cast<int64_t>(kb) * M + row] = scale;
      }

      uint16_t q2[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;"
            : "=h"(q2[i])
            : "f"(v[2 * i] * inv_scale), "f"(v[2 * i + 1] * inv_scale));
      }
      *reinterpret_cast<uint2*>(aq_row + k_off) = *reinterpret_cast<const uint2*>(q2);
    }
  }
  sm120_pdl_launch_dependents();
}

// Lightweight prep-only kernel when AQ and SA have ALREADY been written by a fused
// producer (rms_norm_bf16_fp8_v2 / add_rms_norm_bf16_fp8_v2 / silu_mul_fp8_sm120_v2).
// Grid: [1, 1, 1], Block: [128, 1, 1], PDL-enabled (overlaps S_W unpack with producer tail!).
extern "C" __global__ __launch_bounds__(128) void fp8_prep_only_sm120(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ S_W,
    __nv_bfloat16* __restrict__ C,
    const uint8_t* __restrict__ AQ,
    const float* __restrict__ SA,
    float* __restrict__ SW_f32,
    void* problem_sizes_out,
    void* A_ptr_out,
    void* B_ptr_out,
    void* SFA_ptr_out,
    void* SFB_ptr_out,
    void* D_ptr_out,
    void* stride_A_out,
    void* stride_B_out,
    void* stride_D_out,
    void* layout_SFA_out,
    void* layout_SFB_out,
    int M, int N, int K) {
  const int tid = threadIdx.x;
  const int n_blocks = N >> 7;
  const int k_blocks = K >> 7;
  const int total_sw = n_blocks * k_blocks;
  for (int i = tid; i < total_sw; i += 128) {
    SW_f32[i] = __uint_as_float(static_cast<uint32_t>(S_W[i]) << 23);
  }
  if (tid == 0) {
    write_ptr_array_descs(
        W, C, AQ, SA, SW_f32,
        problem_sizes_out, A_ptr_out, B_ptr_out, SFA_ptr_out, SFB_ptr_out, D_ptr_out,
        stride_A_out, stride_B_out, stride_D_out, layout_SFA_out, layout_SFB_out,
        M, N, K);
  }
  // Ensure producer's AQ/SA stores are globally visible before returning to CUTLASS GEMM.
  sm120_pdl_wait();
}

template __global__ void cutlass::device_kernel<fp8_sm120::KernelCoop128>(
    CUTLASS_GRID_CONSTANT typename fp8_sm120::KernelCoop128::Params const);
template __global__ void cutlass::device_kernel<fp8_sm120::KernelPing64>(
    CUTLASS_GRID_CONSTANT typename fp8_sm120::KernelPing64::Params const);

#else  // FP8_METADATA_PROBE

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>

template <class Kernel>
static void emit_variant(const char* name, int tile_m, int tile_n, int sm_count) {
  using Params = typename Kernel::Params;
  using Arguments = typename Kernel::Arguments;
  using CollectiveMainloop = typename Kernel::CollectiveMainloop;
  using CollectiveEpilogue = typename Kernel::CollectiveEpilogue;

  using TileScheduler = typename Kernel::TileScheduler;
  using RasterOrderOptions = typename TileScheduler::RasterOrderOptions;
  using RasterOrder = typename TileScheduler::RasterOrder;
  static_assert(sizeof(decltype(Params{}.scheduler.max_swizzle_size_)) == 4);
  static_assert(sizeof(decltype(Params{}.scheduler.raster_order_)) == 4);

  auto build_params = [&](int sm, uint8_t* ws_base, int swizzle, RasterOrderOptions raster) -> Params {
    Arguments args{
        cutlass::gemm::GemmUniversalMode::kGrouped,
        {1, nullptr, nullptr},
        {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr},
        {{}, nullptr, nullptr, nullptr, nullptr},
        cutlass::KernelHardwareInfo{0, sm, 0},
        {swizzle, raster},
    };
    args.epilogue.thread.alpha = 1.0f;
    args.epilogue.thread.beta = 0.0f;
    return Kernel::to_underlying_arguments(args, ws_base);
  };

  auto paint_stack = [](uint8_t val) __attribute__((noinline)) {
    volatile uint8_t buf[16384];
    for (size_t i = 0; i < sizeof(buf); ++i) buf[i] = val;
  };

  alignas(128) uint8_t dummy_ws[65536] = {};
  g_tma_calls.clear();
  paint_stack(0xAA);
  Params p0 = build_params(sm_count, dummy_ws, 1, RasterOrderOptions::AlongM);
  std::vector<CapturedTmaCall> tmas = g_tma_calls;
  g_tma_calls.clear();
  paint_stack(0x55);
  Params p0_chk = build_params(sm_count, dummy_ws, 1, RasterOrderOptions::AlongM);
  g_tma_calls.clear();
  paint_stack(0xAA);
  Params p0_alt = build_params(sm_count, dummy_ws, 8, RasterOrderOptions::AlongN);

  auto zero_tma = [](Params& p) {
    std::memset(&p.mainloop.tma_load_a.tma_desc_, 0, 128);
    std::memset(&p.mainloop.tma_load_b.tma_desc_, 0, 128);
    std::memset(&p.epilogue.tma_store_d.tma_desc_, 0, 128);
  };
  zero_tma(p0);
  zero_tma(p0_chk);
  zero_tma(p0_alt);
  p0.mainloop.tensormaps = nullptr;
  p0.epilogue.tensormaps = nullptr;
  p0.workspace = nullptr;
  p0_chk.mainloop.tensormaps = nullptr;
  p0_chk.epilogue.tensormaps = nullptr;
  p0_chk.workspace = nullptr;
  p0_alt.mainloop.tensormaps = nullptr;
  p0_alt.epilogue.tensormaps = nullptr;
  p0_alt.workspace = nullptr;

  auto off = [&](const void* field) -> size_t {
    return size_t(reinterpret_cast<const char*>(field) - reinterpret_cast<const char*>(&p0));
  };

  uint8_t* b0 = reinterpret_cast<uint8_t*>(&p0);
  const uint8_t* b0_chk = reinterpret_cast<const uint8_t*>(&p0_chk);
  const uint8_t* b0_alt = reinterpret_cast<const uint8_t*>(&p0_alt);
  const size_t off_swiz = off(&p0.scheduler.max_swizzle_size_);
  const size_t off_rast = off(&p0.scheduler.raster_order_);
  for (size_t i = 0; i < sizeof(Params); ++i) {
    if (b0[i] != b0_chk[i]) {
      b0[i] = 0;
    } else {
      const bool in_swiz = (i >= off_swiz && i < off_swiz + 4);
      const bool in_rast = (i >= off_rast && i < off_rast + 4);
      if (!in_swiz && !in_rast) {
        assert(b0[i] == b0_alt[i] && "Unexpected Params diff when changing swizzle/raster_order");
      }
    }
  }

  size_t epi_ws_bytes = CollectiveEpilogue::get_workspace_size(p0.problem_shape, {}, sm_count);
  size_t main_ws_bytes = CollectiveMainloop::get_workspace_size(p0.problem_shape, {}, sm_count);

  printf("\"%s\":{\n", name);
  printf("  \"tile_m\":%d,\"tile_n\":%d,\"tile_k\":128,\n", tile_m, tile_n);
  printf("  \"shared_mem\":%d,\"max_threads\":%u,\n",
         int(Kernel::SharedStorageSize), unsigned(Kernel::MaxThreadsPerBlock));
  printf("  \"sm_count\":%d,\"epi_ws_bytes\":%zu,\"main_ws_bytes\":%zu,\n",
         sm_count, epi_ws_bytes, main_ws_bytes);
  printf("  \"sizeof\":{\"problem_shape\":%zu,\"stride_a\":%zu,\"stride_b\":%zu,\"stride_d\":%zu,\"layout_sfa\":%zu,\"layout_sfb\":%zu},\n",
         sizeof(fp8_sm120::UnderlyingProblemShape), sizeof(fp8_sm120::StrideA),
         sizeof(fp8_sm120::StrideB), sizeof(fp8_sm120::StrideD),
         sizeof(fp8_sm120::LayoutSFA), sizeof(fp8_sm120::LayoutSFB));
  printf("  \"abi\":{\"size\":%zu,\"offsets\":{", sizeof(Params));
  printf("\"problem_shapes\":%zu,\"scheduler_problem_shapes\":%zu,",
         off(&p0.problem_shape.problem_shapes),
         off(&p0.scheduler.problem_shapes_.problem_shapes));
  printf("\"ptr_A\":%zu,\"dA\":%zu,\"ptr_B\":%zu,\"dB\":%zu,",
         off(&p0.mainloop.ptr_A), off(&p0.mainloop.dA),
         off(&p0.mainloop.ptr_B), off(&p0.mainloop.dB));
  printf("\"ptr_SFA\":%zu,\"layout_SFA\":%zu,\"ptr_SFB\":%zu,\"layout_SFB\":%zu,",
         off(&p0.mainloop.ptr_SFA), off(&p0.mainloop.layout_SFA),
         off(&p0.mainloop.ptr_SFB), off(&p0.mainloop.layout_SFB));
  printf("\"ptr_D\":%zu,\"dD\":%zu,",
         off(&p0.epilogue.ptr_D), off(&p0.epilogue.dD));
  printf("\"mainloop_tensormaps\":%zu,\"epilogue_tensormaps\":%zu,",
         off(&p0.mainloop.tensormaps), off(&p0.epilogue.tensormaps));
  printf("\"tma_load_a\":%zu,\"tma_load_b\":%zu,\"tma_store_d\":%zu,",
         off(&p0.mainloop.tma_load_a.tma_desc_),
         off(&p0.mainloop.tma_load_b.tma_desc_),
         off(&p0.epilogue.tma_store_d.tma_desc_));
  printf("\"hw_info_sm_count\":%zu,\"scheduler_blocks_across_problem\":%zu,\"scheduler_max_swizzle_size\":%zu,\"scheduler_raster_order\":%zu},",
         off(&p0.hw_info.sm_count), off(&p0.scheduler.blocks_across_problem_),
         off_swiz, off_rast);
  printf("\"raster_along_m\":%d,\"raster_along_n\":%d,",
         int(RasterOrder::AlongM), int(RasterOrder::AlongN));
  printf("\"tma_calls\":[");
  for (size_t idx = 0; idx < tmas.size(); ++idx) {
    const auto& c = tmas[idx];
    printf("%s{\"format\":%d,\"rank\":%d,\"swizzle\":%d,\"l2\":%d,\"dims\":[",
           idx ? "," : "", c.format, c.rank, c.swizzle, c.l2_promotion);
    for (int d = 0; d < c.rank; ++d) printf("%s%llu", d ? "," : "", (unsigned long long)c.global_dim[d]);
    printf("],\"strides\":[");
    for (int d = 0; d + 1 < c.rank; ++d) printf("%s%llu", d ? "," : "", (unsigned long long)c.global_strides[d]);
    printf("],\"box\":[");
    for (int d = 0; d < c.rank; ++d) printf("%s%u", d ? "," : "", c.box_dim[d]);
    printf("]}");
  }
  printf("],\"bytes\":[");
  for (size_t i = 0; i < sizeof(Params); ++i) {
    printf("%s%u", i ? "," : "", unsigned(b0[i]));
  }
  printf("]}\n}");
}

int main() {
  printf("{\n");
  emit_variant<fp8_sm120::KernelCoop128>("coop128", 128, 128, 48);
  printf(",\n");
  emit_variant<fp8_sm120::KernelPing64>("ping64", 64, 128, 48);
  printf("\n}\n");
  return 0;
}

#endif
