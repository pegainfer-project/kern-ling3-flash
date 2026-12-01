#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// Minimal example kernels demonstrating kern's extern "C" ABI convention.
// Replace with your model's real operators during Stage 1 (kern-bringup).
extern "C" __global__ void rms_norm_bf16(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int hidden_size,
    float eps
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int stride = blockDim.x;
    const __nv_bfloat16* row_in = x + static_cast<size_t>(row) * hidden_size;
    __nv_bfloat16* row_out = out + static_cast<size_t>(row) * hidden_size;

    float sum_sq = 0.0f;
    for (int i = tid; i < hidden_size; i += stride) {
        float v = __bfloat162float(row_in[i]);
        sum_sq += v * v;
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_sq += __shfl_down_sync(0xffffffff, sum_sq, offset);
    }

    __shared__ float warp_sums[32];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) {
        warp_sums[warp] = sum_sq;
    }
    __syncthreads();

    float total = 0.0f;
    if (warp == 0) {
        int num_warps = (stride + 31) >> 5;
        total = (lane < num_warps) ? warp_sums[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            total += __shfl_down_sync(0xffffffff, total, offset);
        }
        if (lane == 0) {
            warp_sums[0] = rsqrtf(total / static_cast<float>(hidden_size) + eps);
        }
    }
    __syncthreads();

    const float inv_rms = warp_sums[0];
    for (int i = tid; i < hidden_size; i += stride) {
        float v = __bfloat162float(row_in[i]) * inv_rms * __bfloat162float(weight[i]);
        row_out[i] = __float2bfloat16(v);
    }
}

// Placeholder serving-protocol stub so the template manifest passes `kern verify`
// out of the box. Replace with real embedding/attention/LM-head ops in kern-bringup.
extern "C" __global__ void template_prefill_stub(
    const int64_t* __restrict__ token_ids,
    const int64_t* __restrict__ positions,
    const int64_t* __restrict__ slot_mapping,
    void* __restrict__ kv_state,
    __nv_bfloat16* __restrict__ hidden
) {
    (void)token_ids;
    (void)positions;
    (void)slot_mapping;
    (void)kv_state;
    (void)hidden;
}

extern "C" __global__ void template_decode_stub(
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ block_table,
    const void* __restrict__ kv_state,
    const __nv_bfloat16* __restrict__ hidden,
    int64_t* __restrict__ next_token
) {
    (void)seq_lens;
    (void)block_table;
    (void)kv_state;
    (void)hidden;
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        next_token[0] = 0;
    }
}
