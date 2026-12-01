// SPDX-License-Identifier: Apache-2.0
// Kimi Delta Attention (KDA) CUDA kernels for Ling-3.0-flash-fp4:
//   - Depthwise causal short conv1d (W=4, silu, no bias): prefill, decode, verify (rows=2), commit
//   - Safe-gate KDA recurrence (H=32, K=128, V=128, FP32 state, lower_bound=-5.0, L2 eps=1e-6):
//     recurrent prefill (T <= 64), decode (rows=1), verify (rows=2), state commit
//
// KDA per-sequence state layout (per KDA layer line = 2,170,880 bytes):
//   [0 .. 2,097,152)       : float S[32][128][128]   (H=32, V=128, K=128 contiguous)
//   [2,097,152 .. 2,170,880): bf16 conv[3][12288]    (3 history taps oldest->newest, q|k|v)
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

using bf16 = __nv_bfloat16;

static constexpr int KDA_H = 32;
static constexpr int KDA_D = 128;
static constexpr int KDA_PROJ = KDA_H * KDA_D;          // 4096
static constexpr int KDA_QKV = 3 * KDA_PROJ;            // 12288
static constexpr int KDA_QKVFG = 5 * KDA_PROJ;          // 20480
static constexpr long long KDA_STATE_BYTES = (long long)KDA_H * KDA_D * KDA_D * 4LL; // 2,097,152
static constexpr long long KDA_CONV_BYTES = 3LL * KDA_QKV * 2LL;                      // 73,728
static constexpr long long KDA_LINE_BYTES = KDA_STATE_BYTES + KDA_CONV_BYTES;         // 2,170,880
static constexpr float KDA_LOWER_BOUND = -5.0f;
static constexpr float KDA_L2_EPS = 1e-6f;
static constexpr float KDA_Q_SCALE = 0.088388347648318447f; // 1 / sqrt(128)

__device__ __forceinline__ float silu_f32(float x) {
  return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_f32(float x) {
  return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ float block_sum_128(float v, float* smem4) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  v = warp_sum(v);
  if (lane == 0) smem4[wid] = v;
  __syncthreads();
  if (wid == 0) {
    float x = (lane < 4) ? smem4[lane] : 0.0f;
    x = warp_sum(x);
    if (lane == 0) smem4[0] = x;
  }
  __syncthreads();
  const float res = smem4[0];
  __syncthreads();
  return res;
}

// ============================================================================
// Short Conv1d (W=4, silu, no bias) on q|k|v (12288 channels)
// ============================================================================

// Single-sequence chunked prefill conv1d.
// Grid: [48, 1, 1], Block: [256, 1, 1] (48 * 256 = 12288 channels)
extern "C" __global__ void kda_conv1d_prefill(
    const bf16* __restrict__ qkvfg,     // [T, 20480] bf16
    const bf16* __restrict__ conv_w,    // [12288, 4] bf16
    void* __restrict__ kda_state,       // per-seq state base
    const int* __restrict__ kda_lines,  // [35, max_seqs] i32
    const long long* __restrict__ positions, // [T] i64
    bf16* __restrict__ qkv_out,         // [T, 12288] bf16
    int T,
    int layer_kda_idx,
    int max_seqs) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= KDA_QKV) return;
  const int line = kda_lines[layer_kda_idx * max_seqs + 0];
  bf16* hist = reinterpret_cast<bf16*>(
      reinterpret_cast<char*>(kda_state) + (long long)line * KDA_LINE_BYTES + KDA_STATE_BYTES);

  const float w0 = __bfloat162float(conv_w[c * 4 + 0]);
  const float w1 = __bfloat162float(conv_w[c * 4 + 1]);
  const float w2 = __bfloat162float(conv_w[c * 4 + 2]);
  const float w3 = __bfloat162float(conv_w[c * 4 + 3]);

  const bool reset = (positions[0] == 0);
  float h0 = reset ? 0.0f : __bfloat162float(hist[0 * KDA_QKV + c]);
  float h1 = reset ? 0.0f : __bfloat162float(hist[1 * KDA_QKV + c]);
  float h2 = reset ? 0.0f : __bfloat162float(hist[2 * KDA_QKV + c]);

  for (int t = 0; t < T; ++t) {
    const float x = __bfloat162float(qkvfg[(long long)t * KDA_QKVFG + c]);
    const float acc = fmaf(w3, x, fmaf(w2, h2, fmaf(w1, h1, w0 * h0)));
    qkv_out[(long long)t * KDA_QKV + c] = __float2bfloat16_rn(silu_f32(acc));
    h0 = h1;
    h1 = h2;
    h2 = x;
  }

  hist[0 * KDA_QKV + c] = __float2bfloat16_rn(h0);
  hist[1 * KDA_QKV + c] = __float2bfloat16_rn(h1);
  hist[2 * KDA_QKV + c] = __float2bfloat16_rn(h2);
}

// Batched decode conv1d (rows = 1 per seq).
// Grid: [48, seqs, 1], Block: [256, 1, 1]
extern "C" __global__ void kda_conv1d_decode(
    const bf16* __restrict__ qkvfg,     // [seqs, 20480] bf16
    const bf16* __restrict__ conv_w,    // [12288, 4] bf16
    void* __restrict__ kda_state,
    const int* __restrict__ kda_lines,  // [35, max_seqs] i32
    bf16* __restrict__ qkv_out,         // [seqs, 12288] bf16
    int seqs,
    int layer_kda_idx,
    int max_seqs) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int seq = blockIdx.y;
  if (c >= KDA_QKV || seq >= seqs) return;
  const int line = kda_lines[layer_kda_idx * max_seqs + seq];
  bf16* hist = reinterpret_cast<bf16*>(
      reinterpret_cast<char*>(kda_state) + (long long)line * KDA_LINE_BYTES + KDA_STATE_BYTES);

  const float w0 = __bfloat162float(conv_w[c * 4 + 0]);
  const float w1 = __bfloat162float(conv_w[c * 4 + 1]);
  const float w2 = __bfloat162float(conv_w[c * 4 + 2]);
  const float w3 = __bfloat162float(conv_w[c * 4 + 3]);

  const float h0 = __bfloat162float(hist[0 * KDA_QKV + c]);
  const float h1 = __bfloat162float(hist[1 * KDA_QKV + c]);
  const float h2 = __bfloat162float(hist[2 * KDA_QKV + c]);
  const bf16 x_bf = qkvfg[(long long)seq * KDA_QKVFG + c];
  const float x = __bfloat162float(x_bf);

  const float acc = fmaf(w3, x, fmaf(w2, h2, fmaf(w1, h1, w0 * h0)));
  qkv_out[(long long)seq * KDA_QKV + c] = __float2bfloat16_rn(silu_f32(acc));

  hist[0 * KDA_QKV + c] = hist[1 * KDA_QKV + c];
  hist[1 * KDA_QKV + c] = hist[2 * KDA_QKV + c];
  hist[2 * KDA_QKV + c] = x_bf;
}

// Batched speculative verify conv1d (rows = 2 per seq, non-mutating on conv_hist).
// Saves raw (x0, x1) into conv_raw_step[layer_kda_idx][seq][2][12288] for commit after nacc.
// Grid: [48, seqs, 1], Block: [256, 1, 1]
extern "C" __global__ void kda_conv1d_verify(
    const bf16* __restrict__ qkvfg,         // [seqs * 2, 20480] bf16
    const bf16* __restrict__ conv_w,        // [12288, 4] bf16
    const void* __restrict__ kda_state,
    const int* __restrict__ kda_lines,      // [35, max_seqs] i32
    bf16* __restrict__ qkv_out,             // [seqs * 2, 12288] bf16
    bf16* __restrict__ conv_raw_step,       // [35, max_seqs, 2, 12288] bf16
    int seqs,
    int layer_kda_idx,
    int max_seqs) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int seq = blockIdx.y;
  if (c >= KDA_QKV || seq >= seqs) return;
  const int line = kda_lines[layer_kda_idx * max_seqs + seq];
  const bf16* hist = reinterpret_cast<const bf16*>(
      reinterpret_cast<const char*>(kda_state) + (long long)line * KDA_LINE_BYTES + KDA_STATE_BYTES);

  const float w0 = __bfloat162float(conv_w[c * 4 + 0]);
  const float w1 = __bfloat162float(conv_w[c * 4 + 1]);
  const float w2 = __bfloat162float(conv_w[c * 4 + 2]);
  const float w3 = __bfloat162float(conv_w[c * 4 + 3]);

  const float h0 = __bfloat162float(hist[0 * KDA_QKV + c]);
  const float h1 = __bfloat162float(hist[1 * KDA_QKV + c]);
  const float h2 = __bfloat162float(hist[2 * KDA_QKV + c]);

  const bf16 x0_bf = qkvfg[(long long)(seq * 2 + 0) * KDA_QKVFG + c];
  const bf16 x1_bf = qkvfg[(long long)(seq * 2 + 1) * KDA_QKVFG + c];
  const float x0 = __bfloat162float(x0_bf);
  const float x1 = __bfloat162float(x1_bf);

  const float acc0 = fmaf(w3, x0, fmaf(w2, h2, fmaf(w1, h1, w0 * h0)));
  const float acc1 = fmaf(w3, x1, fmaf(w2, x0, fmaf(w1, h2, w0 * h1)));

  qkv_out[(long long)(seq * 2 + 0) * KDA_QKV + c] = __float2bfloat16_rn(silu_f32(acc0));
  qkv_out[(long long)(seq * 2 + 1) * KDA_QKV + c] = __float2bfloat16_rn(silu_f32(acc1));

  const long long raw_base = ((long long)layer_kda_idx * max_seqs + seq) * 2LL * KDA_QKV;
  conv_raw_step[raw_base + c] = x0_bf;
  conv_raw_step[raw_base + KDA_QKV + c] = x1_bf;
}

// Commit conv1d history across all 35 KDA layers given nacc[seq] in {1, 2}.
// Grid: [48, seqs, 35], Block: [256, 1, 1]
extern "C" __global__ void kda_conv1d_commit(
    const bf16* __restrict__ conv_raw_step, // [35, max_seqs, 2, 12288] bf16
    void* __restrict__ kda_state,
    const int* __restrict__ kda_lines,      // [35, max_seqs] i32
    const int* __restrict__ nacc,           // [seqs] i32
    int seqs,
    int max_seqs) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int seq = blockIdx.y;
  const int lk = blockIdx.z;
  if (c >= KDA_QKV || seq >= seqs) return;

  const int n = nacc[seq];
  const int line = kda_lines[lk * max_seqs + seq];
  bf16* hist = reinterpret_cast<bf16*>(
      reinterpret_cast<char*>(kda_state) + (long long)line * KDA_LINE_BYTES + KDA_STATE_BYTES);
  const long long raw_base = ((long long)lk * max_seqs + seq) * 2LL * KDA_QKV;
  const bf16 x0 = conv_raw_step[raw_base + c];
  const bf16 x1 = conv_raw_step[raw_base + KDA_QKV + c];

  const bf16 h1 = hist[1 * KDA_QKV + c];
  const bf16 h2 = hist[2 * KDA_QKV + c];
  if (n >= 2) {
    hist[0 * KDA_QKV + c] = h2;
    hist[1 * KDA_QKV + c] = x0;
    hist[2 * KDA_QKV + c] = x1;
  } else {
    hist[0 * KDA_QKV + c] = h1;
    hist[1 * KDA_QKV + c] = h2;
    hist[2 * KDA_QKV + c] = x0;
  }
}

// ============================================================================
// KDA Recurrence (FP32 state S[H=32, V=128, K=128], safe_gate lower_bound=-5)
// ============================================================================

// Batched decode KDA step (rows = 1 per seq).
// Grid: [32, seqs, 1], Block: [128, 1, 1]
extern "C" __global__ void kda_decode_step(
    const bf16* __restrict__ qkv,       // [seqs, 12288] post-conv1d (q|k|v)
    const bf16* __restrict__ qkvfg,     // [seqs, 20480] (f at offset 12288)
    const bf16* __restrict__ b_raw,     // [seqs, 32]
    const float* __restrict__ A_log,    // [32]
    const float* __restrict__ dt_bias,  // [4096]
    void* __restrict__ kda_state,
    const int* __restrict__ kda_lines,  // [35, max_seqs]
    bf16* __restrict__ out,             // [seqs, 4096]
    int seqs,
    int layer_kda_idx,
    int max_seqs) {
  const int h = blockIdx.x;
  const int seq = blockIdx.y;
  const int tid = threadIdx.x;
  if (h >= KDA_H || seq >= seqs) return;

  __shared__ float s_q[KDA_D];
  __shared__ float s_k[KDA_D];
  __shared__ float s_dec[KDA_D];
  __shared__ float s_v[KDA_D];
  __shared__ float smem_red[4];

  const bf16* row_qkv = qkv + (long long)seq * KDA_QKV;
  const bf16* row_f = qkvfg + (long long)seq * KDA_QKVFG + 3 * KDA_PROJ;

  const float qv = __bfloat162float(row_qkv[h * KDA_D + tid]);
  const float kv = __bfloat162float(row_qkv[KDA_PROJ + h * KDA_D + tid]);
  const float vv = __bfloat162float(row_qkv[2 * KDA_PROJ + h * KDA_D + tid]);
  const float fv = __bfloat162float(row_f[h * KDA_D + tid]);

  const float q_inv = rsqrtf(block_sum_128(qv * qv, smem_red) + KDA_L2_EPS) * KDA_Q_SCALE;
  const float k_inv = rsqrtf(block_sum_128(kv * kv, smem_red) + KDA_L2_EPS);

  const float exp_a = expf(A_log[h]);
  const float g = KDA_LOWER_BOUND * sigmoid_f32(exp_a * (fv + dt_bias[h * KDA_D + tid]));
  s_q[tid] = qv * q_inv;
  s_k[tid] = kv * k_inv;
  s_dec[tid] = expf(g);
  s_v[tid] = vv;
  __syncthreads();

  const float beta = sigmoid_f32(__bfloat162float(b_raw[(long long)seq * KDA_H + h]));
  const int line = kda_lines[layer_kda_idx * max_seqs + seq];
  float* S = reinterpret_cast<float*>(
      reinterpret_cast<char*>(kda_state) + (long long)line * KDA_LINE_BYTES) + (long long)h * KDA_D * KDA_D;

  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int k0 = lane * 4;
  const float4 q4 = *reinterpret_cast<const float4*>(s_q + k0);
  const float4 k4 = *reinterpret_cast<const float4*>(s_k + k0);
  const float4 d4 = *reinterpret_cast<const float4*>(s_dec + k0);

  bf16* out_row = out + (long long)seq * KDA_PROJ + h * KDA_D;

  for (int v = wid; v < KDA_D; v += 4) {
    float4* sp = reinterpret_cast<float4*>(S + v * KDA_D + k0);
    float4 s4 = *sp;
    s4.x *= d4.x;
    s4.y *= d4.y;
    s4.z *= d4.z;
    s4.w *= d4.w;

    float pred = s4.x * k4.x + s4.y * k4.y + s4.z * k4.z + s4.w * k4.w;
    pred = warp_sum(pred);
    pred = __shfl_sync(0xffffffffu, pred, 0);
    const float delta = beta * (s_v[v] - pred);

    s4.x = fmaf(delta, k4.x, s4.x);
    s4.y = fmaf(delta, k4.y, s4.y);
    s4.z = fmaf(delta, k4.z, s4.z);
    s4.w = fmaf(delta, k4.w, s4.w);
    *sp = s4;

    float ov = s4.x * q4.x + s4.y * q4.y + s4.z * q4.z + s4.w * q4.w;
    ov = warp_sum(ov);
    if (lane == 0) {
      out_row[v] = __float2bfloat16_rn(ov);
    }
  }
}

// Batched speculative verify KDA step (rows = 2 per seq).
// Reads S_{p-1}, writes S_p back to kda_state (committed for nacc=1),
// and writes S_{p+1} to kda_state_step1 (committed if nacc=2).
// Grid: [32, seqs, 1], Block: [128, 1, 1]
extern "C" __global__ void kda_verify_step(
    const bf16* __restrict__ qkv,           // [seqs * 2, 12288]
    const bf16* __restrict__ qkvfg,         // [seqs * 2, 20480]
    const bf16* __restrict__ b_raw,         // [seqs * 2, 32]
    const float* __restrict__ A_log,        // [32]
    const float* __restrict__ dt_bias,      // [4096]
    void* __restrict__ kda_state,
    const int* __restrict__ kda_lines,      // [35, max_seqs]
    float* __restrict__ kda_state_step1,    // [35, max_seqs, 32, 128, 128] fp32
    bf16* __restrict__ out,                 // [seqs * 2, 4096]
    int seqs,
    int layer_kda_idx,
    int max_seqs) {
  const int h = blockIdx.x;
  const int seq = blockIdx.y;
  const int tid = threadIdx.x;
  if (h >= KDA_H || seq >= seqs) return;

  __shared__ float s_q[2][KDA_D];
  __shared__ float s_k[2][KDA_D];
  __shared__ float s_dec[2][KDA_D];
  __shared__ float s_v[2][KDA_D];
  __shared__ float smem_red[4];

  const float exp_a = expf(A_log[h]);
  const float bias_val = dt_bias[h * KDA_D + tid];
  float beta_r[2];

#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const long long row = (long long)seq * 2 + r;
    const bf16* row_qkv = qkv + row * KDA_QKV;
    const bf16* row_f = qkvfg + row * KDA_QKVFG + 3 * KDA_PROJ;

    const float qv = __bfloat162float(row_qkv[h * KDA_D + tid]);
    const float kv = __bfloat162float(row_qkv[KDA_PROJ + h * KDA_D + tid]);
    const float vv = __bfloat162float(row_qkv[2 * KDA_PROJ + h * KDA_D + tid]);
    const float fv = __bfloat162float(row_f[h * KDA_D + tid]);

    const float q_inv = rsqrtf(block_sum_128(qv * qv, smem_red) + KDA_L2_EPS) * KDA_Q_SCALE;
    const float k_inv = rsqrtf(block_sum_128(kv * kv, smem_red) + KDA_L2_EPS);
    const float g = KDA_LOWER_BOUND * sigmoid_f32(exp_a * (fv + bias_val));

    s_q[r][tid] = qv * q_inv;
    s_k[r][tid] = kv * k_inv;
    s_dec[r][tid] = expf(g);
    s_v[r][tid] = vv;
    beta_r[r] = sigmoid_f32(__bfloat162float(b_raw[row * KDA_H + h]));
    __syncthreads();
  }

  const int line = kda_lines[layer_kda_idx * max_seqs + seq];
  float* S0 = reinterpret_cast<float*>(
      reinterpret_cast<char*>(kda_state) + (long long)line * KDA_LINE_BYTES) + (long long)h * KDA_D * KDA_D;
  float* S1 = kda_state_step1 + (((long long)layer_kda_idx * max_seqs + seq) * KDA_H + h) * KDA_D * KDA_D;

  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int k0 = lane * 4;

  const float4 q0 = *reinterpret_cast<const float4*>(s_q[0] + k0);
  const float4 k0v = *reinterpret_cast<const float4*>(s_k[0] + k0);
  const float4 d0 = *reinterpret_cast<const float4*>(s_dec[0] + k0);
  const float4 q1 = *reinterpret_cast<const float4*>(s_q[1] + k0);
  const float4 k1v = *reinterpret_cast<const float4*>(s_k[1] + k0);
  const float4 d1 = *reinterpret_cast<const float4*>(s_dec[1] + k0);

  bf16* out0 = out + (long long)(seq * 2 + 0) * KDA_PROJ + h * KDA_D;
  bf16* out1 = out + (long long)(seq * 2 + 1) * KDA_PROJ + h * KDA_D;

  for (int v = wid; v < KDA_D; v += 4) {
    float4* sp0 = reinterpret_cast<float4*>(S0 + v * KDA_D + k0);
    float4* sp1 = reinterpret_cast<float4*>(S1 + v * KDA_D + k0);
    float4 s4 = *sp0;

    // Step 0 -> commit S_p into S0
    s4.x *= d0.x; s4.y *= d0.y; s4.z *= d0.z; s4.w *= d0.w;
    float pred0 = warp_sum(s4.x * k0v.x + s4.y * k0v.y + s4.z * k0v.z + s4.w * k0v.w);
    pred0 = __shfl_sync(0xffffffffu, pred0, 0);
    const float delta0 = beta_r[0] * (s_v[0][v] - pred0);
    s4.x = fmaf(delta0, k0v.x, s4.x);
    s4.y = fmaf(delta0, k0v.y, s4.y);
    s4.z = fmaf(delta0, k0v.z, s4.z);
    s4.w = fmaf(delta0, k0v.w, s4.w);
    *sp0 = s4;

    float ov0 = warp_sum(s4.x * q0.x + s4.y * q0.y + s4.z * q0.z + s4.w * q0.w);
    if (lane == 0) out0[v] = __float2bfloat16_rn(ov0);

    // Step 1 -> stage S_{p+1} into S1
    s4.x *= d1.x; s4.y *= d1.y; s4.z *= d1.z; s4.w *= d1.w;
    float pred1 = warp_sum(s4.x * k1v.x + s4.y * k1v.y + s4.z * k1v.z + s4.w * k1v.w);
    pred1 = __shfl_sync(0xffffffffu, pred1, 0);
    const float delta1 = beta_r[1] * (s_v[1][v] - pred1);
    s4.x = fmaf(delta1, k1v.x, s4.x);
    s4.y = fmaf(delta1, k1v.y, s4.y);
    s4.z = fmaf(delta1, k1v.z, s4.z);
    s4.w = fmaf(delta1, k1v.w, s4.w);
    *sp1 = s4;

    float ov1 = warp_sum(s4.x * q1.x + s4.y * q1.y + s4.z * q1.z + s4.w * q1.w);
    if (lane == 0) out1[v] = __float2bfloat16_rn(ov1);
  }
}

// Commit KDA recurrent state across all 35 layers when nacc[seq] == 2.
// Grid: [32, seqs, 35], Block: [256, 1, 1]
extern "C" __global__ void kda_state_commit(
    const float* __restrict__ kda_state_step1, // [35, max_seqs, 32, 128, 128] fp32
    void* __restrict__ kda_state,
    const int* __restrict__ kda_lines,         // [35, max_seqs]
    const int* __restrict__ nacc,              // [seqs]
    int seqs,
    int max_seqs) {
  const int h = blockIdx.x;
  const int seq = blockIdx.y;
  const int lk = blockIdx.z;
  if (h >= KDA_H || seq >= seqs) return;
  if (nacc[seq] < 2) return;

  const int line = kda_lines[lk * max_seqs + seq];
  float4* dst = reinterpret_cast<float4*>(
      reinterpret_cast<float*>(reinterpret_cast<char*>(kda_state) + (long long)line * KDA_LINE_BYTES) +
      (long long)h * KDA_D * KDA_D);
  const float4* src = reinterpret_cast<const float4*>(
      kda_state_step1 + (((long long)lk * max_seqs + seq) * KDA_H + h) * KDA_D * KDA_D);

  // 128 * 128 floats = 4096 float4s
  for (int i = threadIdx.x; i < 4096; i += blockDim.x) {
    dst[i] = src[i];
  }
}

// Single-sequence recurrent KDA prefill (exact FP32 recurrence, used for T <= 64 and Level 0 oracle).
// Holds S[v_slice][128] in registers across all T tokens so S is loaded once and stored once!
// Grid: [32, 16, 1], Block: [128, 1, 1] (blockIdx.y splits V=128 into 16 tiles of 8 v-rows -> 512 blocks!)
extern "C" __global__ void kda_recurrent_prefill(
    const bf16* __restrict__ qkv,            // [T, 12288] post-conv1d
    const bf16* __restrict__ qkvfg,          // [T, 20480]
    const bf16* __restrict__ b_raw,          // [T, 32]
    const float* __restrict__ A_log,         // [32]
    const float* __restrict__ dt_bias,       // [4096]
    void* __restrict__ kda_state,
    const int* __restrict__ kda_lines,       // [35, max_seqs]
    const long long* __restrict__ positions, // [T]
    bf16* __restrict__ out,                  // [T, 4096]
    int T,
    int layer_kda_idx,
    int max_seqs) {
  const int h = blockIdx.x;
  const int v_tile = blockIdx.y; // 0..15, each owns 8 v-rows (2 per warp across 4 warps)
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  if (h >= KDA_H || v_tile >= 16) return;

  const int line = kda_lines[layer_kda_idx * max_seqs + 0];
  float* S = reinterpret_cast<float*>(
      reinterpret_cast<char*>(kda_state) + (long long)line * KDA_LINE_BYTES) + (long long)h * KDA_D * KDA_D;
  const bool reset = (positions[0] == 0);

  const int v0 = v_tile * 8 + wid * 2;
  const int v1 = v0 + 1;
  const int k0 = lane * 4;

  float4 s0 = reset ? make_float4(0.f, 0.f, 0.f, 0.f) : *reinterpret_cast<const float4*>(S + v0 * KDA_D + k0);
  float4 s1 = reset ? make_float4(0.f, 0.f, 0.f, 0.f) : *reinterpret_cast<const float4*>(S + v1 * KDA_D + k0);

  __shared__ float s_q[KDA_D];
  __shared__ float s_k[KDA_D];
  __shared__ float s_dec[KDA_D];
  __shared__ float smem_red[4];

  const float exp_a = expf(A_log[h]);
  const float bias_val = dt_bias[h * KDA_D + tid];

  for (int t = 0; t < T; ++t) {
    const bf16* row_qkv = qkv + (long long)t * KDA_QKV;
    const bf16* row_f = qkvfg + (long long)t * KDA_QKVFG + 3 * KDA_PROJ;

    const float qv = __bfloat162float(row_qkv[h * KDA_D + tid]);
    const float kv = __bfloat162float(row_qkv[KDA_PROJ + h * KDA_D + tid]);
    const float fv = __bfloat162float(row_f[h * KDA_D + tid]);

    const float q_inv = rsqrtf(block_sum_128(qv * qv, smem_red) + KDA_L2_EPS) * KDA_Q_SCALE;
    const float k_inv = rsqrtf(block_sum_128(kv * kv, smem_red) + KDA_L2_EPS);
    const float g = KDA_LOWER_BOUND * sigmoid_f32(exp_a * (fv + bias_val));

    s_q[tid] = qv * q_inv;
    s_k[tid] = kv * k_inv;
    s_dec[tid] = expf(g);
    __syncthreads();

    const float beta = sigmoid_f32(__bfloat162float(b_raw[(long long)t * KDA_H + h]));
    const float4 q4 = *reinterpret_cast<const float4*>(s_q + k0);
    const float4 k4 = *reinterpret_cast<const float4*>(s_k + k0);
    const float4 d4 = *reinterpret_cast<const float4*>(s_dec + k0);

    // v0
    s0.x *= d4.x; s0.y *= d4.y; s0.z *= d4.z; s0.w *= d4.w;
    float p0 = warp_sum(s0.x * k4.x + s0.y * k4.y + s0.z * k4.z + s0.w * k4.w);
    p0 = __shfl_sync(0xffffffffu, p0, 0);
    const float vv0 = __bfloat162float(row_qkv[2 * KDA_PROJ + h * KDA_D + v0]);
    const float dl0 = beta * (vv0 - p0);
    s0.x = fmaf(dl0, k4.x, s0.x); s0.y = fmaf(dl0, k4.y, s0.y);
    s0.z = fmaf(dl0, k4.z, s0.z); s0.w = fmaf(dl0, k4.w, s0.w);
    float ov0 = warp_sum(s0.x * q4.x + s0.y * q4.y + s0.z * q4.z + s0.w * q4.w);
    if (lane == 0) out[(long long)t * KDA_PROJ + h * KDA_D + v0] = __float2bfloat16_rn(ov0);

    // v1
    s1.x *= d4.x; s1.y *= d4.y; s1.z *= d4.z; s1.w *= d4.w;
    float p1 = warp_sum(s1.x * k4.x + s1.y * k4.y + s1.z * k4.z + s1.w * k4.w);
    p1 = __shfl_sync(0xffffffffu, p1, 0);
    const float vv1 = __bfloat162float(row_qkv[2 * KDA_PROJ + h * KDA_D + v1]);
    const float dl1 = beta * (vv1 - p1);
    s1.x = fmaf(dl1, k4.x, s1.x); s1.y = fmaf(dl1, k4.y, s1.y);
    s1.z = fmaf(dl1, k4.z, s1.z); s1.w = fmaf(dl1, k4.w, s1.w);
    float ov1 = warp_sum(s1.x * q4.x + s1.y * q4.y + s1.z * q4.z + s1.w * q4.w);
    if (lane == 0) out[(long long)t * KDA_PROJ + h * KDA_D + v1] = __float2bfloat16_rn(ov1);
    __syncthreads();
  }

  *reinterpret_cast<float4*>(S + v0 * KDA_D + k0) = s0;
  *reinterpret_cast<float4*>(S + v1 * KDA_D + k0) = s1;
}
