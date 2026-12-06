// SPDX-License-Identifier: Apache-2.0
// Gated Multi-Latent Attention (MLA) kernels with FP8 E4M3 paged KV cache for Ling-3.0-flash-fp4:
//   - H = 32, qk_nope = 128, qk_rope = 64, qk_head_dim = 192, v_head_dim = 128, kv_lora_rank = 512
//   - rope_interleave = true, rope_theta = 6000000.0, scale = 1 / sqrt(192)
//   - Paged KV cache layout (PAGE_SIZE = 16, NUM_MLA_LAYERS = 8 [7 main + 1 MTP]):
//       bytes_per_token = 8 * 672 = 5376 bytes
//       Page-layer-major within each page of 16 tokens:
//         page_layer_base = (page_id * 8 + mla_idx) * (16 * 672)
//       Per token (672 bytes, 32-byte aligned):
//         [0..512)   : c_kv_fp8[512]   (__nv_fp8_e4m3, 4 groups of 128)
//         [512..640) : k_rope_bf16[64] (__nv_bfloat16, post-interleaved-RoPE)
//         [640..656) : scales[4]       (float, per-128-group dequant scale = amax / 448.0)
//         [656..672) : pad[16]
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

using bf16 = __nv_bfloat16;
using fp8 = __nv_fp8_e4m3;

static constexpr int MLA_H = 32;
static constexpr int MLA_NOPE = 128;
static constexpr int MLA_ROPE = 64;
static constexpr int MLA_QK = 192;
static constexpr int MLA_V = 128;
static constexpr int MLA_LAT = 512;
static constexpr int MLA_KVDIM = 576; // 512 + 64
static constexpr int MLA_PAGE = 16;
static constexpr int MLA_LAYERS = 8;  // 7 main + 1 MTP
static constexpr long long MLA_SLOT_BYTES = 672LL;
static constexpr long long MLA_PAGE_LAYER_BYTES = MLA_PAGE * MLA_SLOT_BYTES; // 10,752
static constexpr long long MLA_PAGE_TOTAL_BYTES = MLA_LAYERS * MLA_PAGE_LAYER_BYTES; // 86,016 (= 16 * 5376)
static constexpr double MLA_ROPE_THETA = 6000000.0;
static constexpr float MLA_SCALE = 0.07216878364870323f; // 1 / sqrt(192)

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, o));
  return v;
}

__device__ __forceinline__ char* mla_slot_ptr(void* kv_cache, long long slot, int mla_idx) {
  const long long page = slot >> 4;
  const long long off = slot & 15LL;
  return reinterpret_cast<char*>(kv_cache) +
         page * MLA_PAGE_TOTAL_BYTES +
         (long long)mla_idx * MLA_PAGE_LAYER_BYTES +
         off * MLA_SLOT_BYTES;
}

__device__ __forceinline__ const char* mla_page_ptr(const void* kv_cache, int page, int mla_idx) {
  return reinterpret_cast<const char*>(kv_cache) +
         (long long)page * MLA_PAGE_TOTAL_BYTES +
         (long long)mla_idx * MLA_PAGE_LAYER_BYTES;
}

// ----------------------------------------------------------------------------
// 1. kv_a_layernorm + interleaved RoPE on k_rope + quantize c_kv -> FP8 paged KV
// Grid: [rows, 1, 1], Block: [256, 1, 1]
// ----------------------------------------------------------------------------
extern "C" __global__ void mla_kv_norm_rope_cache_fp8(
    const bf16* __restrict__ kv_a,           // [rows, 576] = [c_kv(512) | k_rope(64)]
    const bf16* __restrict__ kv_norm_w,      // [512]
    const long long* __restrict__ positions, // [rows]
    const long long* __restrict__ slots,     // [rows]
    void* __restrict__ kv_cache,
    int rows,
    int mla_idx,
    float eps) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  if (row >= rows) return;
  const long long slot = slots[row];
  if (slot < 0) return;

  __shared__ float s_ckv[MLA_LAT];
  __shared__ float s_red[8];

  const bf16* kv_row = kv_a + (long long)row * MLA_KVDIM;
  // Each thread loads 2 elements of c_kv (256 * 2 = 512)
  const float x0 = __bfloat162float(kv_row[tid]);
  const float x1 = __bfloat162float(kv_row[tid + 256]);
  float sq = x0 * x0 + x1 * x1;

  const int lane = tid & 31;
  const int wid = tid >> 5;
  sq = warp_sum(sq);
  if (lane == 0) s_red[wid] = sq;
  __syncthreads();
  if (wid == 0) {
    float t = (lane < 8) ? s_red[lane] : 0.0f;
    t = warp_sum(t);
    if (lane == 0) s_red[0] = rsqrtf(t * (1.0f / 512.0f) + eps);
  }
  __syncthreads();
  const float inv_rms = s_red[0];

  s_ckv[tid] = x0 * inv_rms * __bfloat162float(kv_norm_w[tid]);
  s_ckv[tid + 256] = x1 * inv_rms * __bfloat162float(kv_norm_w[tid + 256]);
  __syncthreads();

  char* dst = mla_slot_ptr(kv_cache, slot, mla_idx);
  fp8* dst_fp8 = reinterpret_cast<fp8*>(dst);
  bf16* dst_rope = reinterpret_cast<bf16*>(dst + 512);
  float* dst_sc = reinterpret_cast<float*>(dst + 640);

  // Quantize 4 groups of 128: warps 0..3 -> groups 0..3 (each warp handles 128 elems = 4/lane)
  if (wid < 4) {
    const int g = wid;
    const float* grp = s_ckv + g * 128;
    const float v0 = grp[lane * 4 + 0];
    const float v1 = grp[lane * 4 + 1];
    const float v2 = grp[lane * 4 + 2];
    const float v3 = grp[lane * 4 + 3];
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = warp_max(amax);
    amax = __shfl_sync(0xffffffffu, amax, 0);
    const float sc = fmaxf(amax, 1e-12f) * (1.0f / 448.0f);
    const float inv_sc = 1.0f / sc;
    if (lane == 0) dst_sc[g] = sc;
    dst_fp8[g * 128 + lane * 4 + 0] = fp8(v0 * inv_sc);
    dst_fp8[g * 128 + lane * 4 + 1] = fp8(v1 * inv_sc);
    dst_fp8[g * 128 + lane * 4 + 2] = fp8(v2 * inv_sc);
    dst_fp8[g * 128 + lane * 4 + 3] = fp8(v3 * inv_sc);
  } else if (wid == 4) {
    // Warp 4 (32 lanes): interleaved RoPE on k_rope[64] -> non-interleaved [re_0..31 | im_0..31]
    const double pos = static_cast<double>(positions[row]);
    const double angle = pos * pow(MLA_ROPE_THETA, -(2.0 * lane) / 64.0);
    const float c = static_cast<float>(cos(angle));
    const float s = static_cast<float>(sin(angle));
    const float re = __bfloat162float(kv_row[MLA_LAT + lane * 2 + 0]);
    const float im = __bfloat162float(kv_row[MLA_LAT + lane * 2 + 1]);
    dst_rope[lane] = __float2bfloat16_rn(re * c - im * s);
    dst_rope[32 + lane] = __float2bfloat16_rn(im * c + re * s);
  }
}

// ----------------------------------------------------------------------------
// 2. Q absorb (q_nope [rows, 32, 128] @ W_UK [32, 128, 512]) + interleaved Q RoPE
//    Produces q_abs [rows, 32, 576] = [q_abs_lat(512) | q_rope_rot(64)]
// ----------------------------------------------------------------------------
// Grid: [32, 16, ceil(rows / 8)], Block: [256, 1, 1]
//   blockIdx.x = head (0..31)
//   blockIdx.y = d_kv tile (0..15, 32 cols each -> 512 total)
//   blockIdx.z = row tile (8 rows each)
extern "C" __global__ void mla_q_absorb_bf16(
    const bf16* __restrict__ q_proj,     // [rows, 32, 192]
    const bf16* __restrict__ kv_b_w,     // [32, 256, 512] (W_UK is [:, 0..127, :])
    bf16* __restrict__ q_abs,            // [rows, 32, 576]
    int rows) {
  const int h = blockIdx.x;
  const int col_tile = blockIdx.y; // 0..15
  const int r0 = blockIdx.z * 8;
  const int r_cnt = min(8, rows - r0);
  if (h >= MLA_H || col_tile >= 16 || r_cnt <= 0) return;

  const int tid = threadIdx.x;
  const int lane = tid & 31; // d_kv within tile (0..31)
  const int wid = tid >> 5;  // row within tile (0..7)
  const int d_kv = col_tile * 32 + lane;

  __shared__ bf16 s_q[8][MLA_NOPE];
  // Cooperative load of up to 8 rows x 128 bf16 = 1024 bf16 (4 per thread)
  for (int idx = tid; idx < r_cnt * MLA_NOPE; idx += 256) {
    const int rr = idx >> 7;
    const int dd = idx & 127;
    s_q[rr][dd] = q_proj[((long long)(r0 + rr) * MLA_H + h) * MLA_QK + dd];
  }
  __syncthreads();

  if (wid >= r_cnt) return;
  const bf16* w_head = kv_b_w + (long long)h * (256LL * MLA_LAT);
  float acc = 0.0f;
  const bf16* qr = s_q[wid];
  for (int d = 0; d < MLA_NOPE; ++d) {
    acc = fmaf(__bfloat162float(qr[d]), __bfloat162float(w_head[(long long)d * MLA_LAT + d_kv]), acc);
  }
  q_abs[((long long)(r0 + wid) * MLA_H + h) * MLA_KVDIM + d_kv] = __float2bfloat16_rn(acc);
}

// Interleaved RoPE on Q rope slice [rows, 32, 128..191] -> q_abs [rows, 32, 512..575]
// Grid: [rows, 32, 1], Block: [32, 1, 1]
extern "C" __global__ void mla_q_rope_bf16(
    const bf16* __restrict__ q_proj,         // [rows, 32, 192]
    const long long* __restrict__ positions, // [rows]
    bf16* __restrict__ q_abs,                // [rows, 32, 576]
    int rows) {
  const int row = blockIdx.x;
  const int h = blockIdx.y;
  const int lane = threadIdx.x; // 0..31
  if (row >= rows || h >= MLA_H || lane >= 32) return;

  const double pos = static_cast<double>(positions[row]);
  const double angle = pos * pow(MLA_ROPE_THETA, -(2.0 * lane) / 64.0);
  const float c = static_cast<float>(cos(angle));
  const float s = static_cast<float>(sin(angle));

  const bf16* src = q_proj + ((long long)row * MLA_H + h) * MLA_QK + MLA_NOPE;
  bf16* dst = q_abs + ((long long)row * MLA_H + h) * MLA_KVDIM + MLA_LAT;
  const float re = __bfloat162float(src[lane * 2 + 0]);
  const float im = __bfloat162float(src[lane * 2 + 1]);
  dst[lane] = __float2bfloat16_rn(re * c - im * s);
  dst[32 + lane] = __float2bfloat16_rn(im * c + re * s);
}

// ----------------------------------------------------------------------------
// 3. Absorbed FP8 Paged MLA Attention (Unified for Prefill, Decode, & Verify!)
//    Each CTA processes 16 heads (h_grp in {0, 1}), 1 query row, and 1 KV split.
//    - Prefill: rows = T (1 seq), kv_limit = positions[row] + 1, splits = 1 -> writes o_lat directly
//    - Decode / Verify: rows = seqs * rows_per_seq, split-KV across splits_max -> partial_o + partial_lse,
//      then mla_attn_reduce merges splits -> o_lat.
// ----------------------------------------------------------------------------
// Exact token-range scan over [tok_start, tok_end) using page table bt_row.
__device__ __forceinline__ void mla_scan_kv_tokens(
    const bf16* __restrict__ q_row_base,
    const void* __restrict__ kv_cache,
    const int* __restrict__ bt_row,
    int mla_idx,
    int h_base,
    int tok_start,
    int tok_end,
    float* o0,
    float* o1,
    float& m0,
    float& l0,
    float& m1,
    float& l1) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int h0 = h_base + wid * 2;
  const int h1 = h0 + 1;

  float q0_lat[16], q1_lat[16];
  const bf16* qp0 = q_row_base + (long long)h0 * MLA_KVDIM;
  const bf16* qp1 = q_row_base + (long long)h1 * MLA_KVDIM;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int idx = i * 32 + lane;
    q0_lat[i] = __bfloat162float(qp0[idx]);
    q1_lat[i] = __bfloat162float(qp1[idx]);
  }
  const float q0_r0 = __bfloat162float(qp0[512 + lane]);
  const float q0_r1 = __bfloat162float(qp0[544 + lane]);
  const float q1_r0 = __bfloat162float(qp1[512 + lane]);
  const float q1_r1 = __bfloat162float(qp1[544 + lane]);

  __shared__ bf16 s_kv[MLA_PAGE][18][32];

#pragma unroll
  for (int i = 0; i < 16; ++i) {
    o0[i] = 0.0f;
    o1[i] = 0.0f;
  }
  m0 = -__builtin_inff();
  l0 = 0.0f;
  m1 = -__builtin_inff();
  l1 = 0.0f;

  if (tok_start >= tok_end) return;

  const int p_first = tok_start >> 4;
  const int p_last = (tok_end - 1) >> 4;

  const int tok = tid >> 4; // 0..15
  const int sub = tid & 15; // 0..15

  for (int p = p_first; p <= p_last; ++p) {
    const int page_tok0 = p << 4;
    const int t_lo = max(0, tok_start - page_tok0);
    const int t_hi = min(MLA_PAGE, tok_end - page_tok0);

    const int page_id = bt_row[p];
    const char* pbase = mla_page_ptr(kv_cache, page_id, mla_idx);

    if (tok >= t_lo && tok < t_hi) {
      const char* tslot = pbase + (long long)tok * MLA_SLOT_BYTES;
      const fp8* c_fp8 = reinterpret_cast<const fp8*>(tslot);
      const bf16* k_rp = reinterpret_cast<const bf16*>(tslot + 512);
      const float* sc = reinterpret_cast<const float*>(tslot + 640);

#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const float s = sc[g];
        const int base_idx = g * 128 + sub * 8;
        const uint2 packed = *reinterpret_cast<const uint2*>(c_fp8 + base_idx);
        const fp8* fp = reinterpret_cast<const fp8*>(&packed);
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          const int idx = base_idx + u;
          s_kv[tok][idx >> 5][idx & 31] = __float2bfloat16_rn(float(fp[u]) * s);
        }
      }
      const int r_base = sub * 4;
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int idx = r_base + u;
        s_kv[tok][16 + (idx >> 5)][idx & 31] = k_rp[idx];
      }
    }
    __syncthreads();

    for (int t = t_lo; t < t_hi; ++t) {
      float kv_lat[16];
      float dot0 = 0.0f;
      float dot1 = 0.0f;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const float v = __bfloat162float(s_kv[t][i][lane]);
        kv_lat[i] = v;
        dot0 = fmaf(q0_lat[i], v, dot0);
        dot1 = fmaf(q1_lat[i], v, dot1);
      }
      const float kr0 = __bfloat162float(s_kv[t][16][lane]);
      const float kr1 = __bfloat162float(s_kv[t][17][lane]);
      dot0 = fmaf(q0_r0, kr0, fmaf(q0_r1, kr1, dot0));
      dot1 = fmaf(q1_r0, kr0, fmaf(q1_r1, kr1, dot1));

      dot0 = warp_sum(dot0) * MLA_SCALE;
      dot1 = warp_sum(dot1) * MLA_SCALE;
      dot0 = __shfl_sync(0xffffffffu, dot0, 0);
      dot1 = __shfl_sync(0xffffffffu, dot1, 0);

      // Online softmax for h0
      const float m0_new = fmaxf(m0, dot0);
      const float a0 = (m0 == -__builtin_inff()) ? 0.0f : expf(m0 - m0_new);
      const float p0 = expf(dot0 - m0_new);
      l0 = l0 * a0 + p0;
      m0 = m0_new;
#pragma unroll
      for (int i = 0; i < 16; ++i) o0[i] = fmaf(p0, kv_lat[i], o0[i] * a0);

      // Online softmax for h1
      const float m1_new = fmaxf(m1, dot1);
      const float a1 = (m1 == -__builtin_inff()) ? 0.0f : expf(m1 - m1_new);
      const float p1 = expf(dot1 - m1_new);
      l1 = l1 * a1 + p1;
      m1 = m1_new;
#pragma unroll
      for (int i = 0; i < 16; ++i) o1[i] = fmaf(p1, kv_lat[i], o1[i] * a1);
    }
    __syncthreads();
  }
}

// Prefill absorbed FP8 paged MLA attention (single seq, causal up to positions[row]).
// Grid: [T, 2, 1], Block: [256, 1, 1]
extern "C" __global__ void mla_attn_fp8_prefill(
    const bf16* __restrict__ q_abs,          // [T, 32, 576]
    const void* __restrict__ kv_cache,
    const int* __restrict__ block_table,     // [seqs, max_blocks] (seq 0)
    const long long* __restrict__ positions, // [T]
    bf16* __restrict__ o_lat,                // [T, 32, 512]
    int T,
    int mla_idx,
    int max_blocks) {
  const int row = blockIdx.x;
  const int h_grp = blockIdx.y; // 0 or 1
  if (row >= T || h_grp >= 2) return;

  const int h_base = h_grp * 16;
  const int kv_len = static_cast<int>(positions[row]) + 1;

  float o0[16], o1[16], m0, l0, m1, l1;
  mla_scan_kv_tokens(
      q_abs + (long long)row * MLA_H * MLA_KVDIM,
      kv_cache,
      block_table,
      mla_idx,
      h_base,
      0,
      kv_len,
      o0, o1, m0, l0, m1, l1);

  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int h0 = h_base + wid * 2;
  const int h1 = h0 + 1;
  const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;

  bf16* dst0 = o_lat + ((long long)row * MLA_H + h0) * MLA_LAT;
  bf16* dst1 = o_lat + ((long long)row * MLA_H + h1) * MLA_LAT;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    dst0[i * 32 + lane] = __float2bfloat16_rn(o0[i] * inv_l0);
    dst1[i * 32 + lane] = __float2bfloat16_rn(o1[i] * inv_l1);
  }
}

// Split-KV absorbed FP8 paged MLA attention for Decode (rows_per_seq=1) and Verify (rows_per_seq=2).
// Query row (seq * rows_per_seq + r) attends [0 .. positions[row] + 1).
// Grid: [seqs * rows_per_seq, 2, num_splits], Block: [256, 1, 1]
extern "C" __global__ void mla_attn_fp8_split(
    const bf16* __restrict__ q_abs,          // [rows, 32, 576]
    const void* __restrict__ kv_cache,
    const int* __restrict__ block_table,     // [seqs, max_blocks]
    const long long* __restrict__ positions, // [rows]
    float* __restrict__ partial_o,           // [rows, 32, num_splits, 512] f32
    float* __restrict__ partial_m,           // [rows, 32, num_splits] f32
    float* __restrict__ partial_l,           // [rows, 32, num_splits] f32
    int seqs,
    int rows_per_seq,
    int mla_idx,
    int max_blocks,
    int num_splits) {
  const int row = blockIdx.x;
  const int h_grp = blockIdx.y;
  const int sp = blockIdx.z;
  const int total_rows = seqs * rows_per_seq;
  if (row >= total_rows || h_grp >= 2 || sp >= num_splits) return;

  const int seq = row / rows_per_seq;
  const int kv_len = static_cast<int>(positions[row]) + 1;
  // Split in multiples of MLA_PAGE (16) so page loads don't overlap across splits
  const int total_pages = (kv_len + MLA_PAGE - 1) >> 4;
  const int pages_per_split = (total_pages + num_splits - 1) / num_splits;
  const int p0 = sp * pages_per_split;
  const int p1 = min(total_pages, p0 + pages_per_split);
  const int tok_start = min(kv_len, p0 << 4);
  const int tok_end = min(kv_len, p1 << 4);

  const int h_base = h_grp * 16;
  float o0[16], o1[16], m0, l0, m1, l1;
  mla_scan_kv_tokens(
      q_abs + (long long)row * MLA_H * MLA_KVDIM,
      kv_cache,
      block_table + (long long)seq * max_blocks,
      mla_idx,
      h_base,
      tok_start,
      tok_end,
      o0, o1, m0, l0, m1, l1);

  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int h0 = h_base + wid * 2;
  const int h1 = h0 + 1;

  const long long base0 = ((long long)row * MLA_H + h0) * num_splits + sp;
  const long long base1 = ((long long)row * MLA_H + h1) * num_splits + sp;
  if (lane == 0) {
    partial_m[base0] = m0;
    partial_l[base0] = l0;
    partial_m[base1] = m1;
    partial_l[base1] = l1;
  }
  float* po0 = partial_o + base0 * MLA_LAT;
  float* po1 = partial_o + base1 * MLA_LAT;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    po0[i * 32 + lane] = o0[i];
    po1[i * 32 + lane] = o1[i];
  }
}

// Merge split-KV partials into o_lat [rows, 32, 512] bf16.
// Grid: [rows, 32, 1], Block: [256, 1, 1] (each thread handles 2 latent dims: d and d+256)
extern "C" __global__ void mla_attn_fp8_reduce(
    const float* __restrict__ partial_o, // [rows, 32, num_splits, 512]
    const float* __restrict__ partial_m, // [rows, 32, num_splits]
    const float* __restrict__ partial_l, // [rows, 32, num_splits]
    bf16* __restrict__ o_lat,            // [rows, 32, 512]
    int rows,
    int num_splits) {
  const int row = blockIdx.x;
  const int h = blockIdx.y;
  const int tid = threadIdx.x; // 0..255
  if (row >= rows || h >= MLA_H) return;

  const long long ml_base = ((long long)row * MLA_H + h) * num_splits;
  float m_all = -__builtin_inff();
  for (int sp = 0; sp < num_splits; ++sp) {
    m_all = fmaxf(m_all, partial_m[ml_base + sp]);
  }

  float l_all = 0.0f;
  float acc0 = 0.0f;
  float acc1 = 0.0f;
  for (int sp = 0; sp < num_splits; ++sp) {
    const float ms = partial_m[ml_base + sp];
    const float ls = partial_l[ml_base + sp];
    if (ls > 0.0f) {
      const float w = expf(ms - m_all);
      l_all += ls * w;
      const float* po = partial_o + (ml_base + sp) * MLA_LAT;
      acc0 = fmaf(w, po[tid], acc0);
      acc1 = fmaf(w, po[tid + 256], acc1);
    }
  }
  const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
  bf16* dst = o_lat + ((long long)row * MLA_H + h) * MLA_LAT;
  dst[tid] = __float2bfloat16_rn(acc0 * inv_l);
  dst[tid + 256] = __float2bfloat16_rn(acc1 * inv_l);
}

// ----------------------------------------------------------------------------
// 4. V up-projection + head-wise sigmoid gate:
//    attn_out[r, h, d_v] = (o_lat[r, h, :] @ W_UV[h, d_v, :]) * sigmoid(g_raw[r, h])
//    W_UV[h] sits at kv_b_w[h, 128..255, 0..511].
// Grid: [32, 16, ceil(rows / 8)], Block: [256, 1, 1]
//   blockIdx.x = head (0..31)
//   blockIdx.y = d_v tile (0..15, 8 rows per tile -> 128 total; 1 warp per d_v row!)
//   blockIdx.z = row tile (8 rows per tile)
// ----------------------------------------------------------------------------
extern "C" __global__ void mla_v_up_gate_bf16(
    const bf16* __restrict__ o_lat,  // [rows, 32, 512]
    const bf16* __restrict__ kv_b_w, // [32, 256, 512] (W_UV is [:, 128..255, :])
    const bf16* __restrict__ g_raw,  // [rows, 32] (head-wise gate logits)
    bf16* __restrict__ out,          // [rows, 32, 128]
    int rows) {
  const int h = blockIdx.x;
  const int dv_tile = blockIdx.y; // 0..15
  const int r0 = blockIdx.z * 8;
  const int r_cnt = min(8, rows - r0);
  if (h >= MLA_H || dv_tile >= 16 || r_cnt <= 0) return;

  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5; // 0..7
  const int dv = dv_tile * 8 + wid;

  const bf16* w_row = kv_b_w + ((long long)h * 256LL + (MLA_NOPE + dv)) * MLA_LAT;
  // Each lane loads 16 contiguous bf16s (512 / 32 = 16 -> 2 uint4s!)
  const int k0 = lane * 16;
  const uint4 w0 = *reinterpret_cast<const uint4*>(w_row + k0);
  const uint4 w1 = *reinterpret_cast<const uint4*>(w_row + k0 + 8);
  const bf16* wp0 = reinterpret_cast<const bf16*>(&w0);
  const bf16* wp1 = reinterpret_cast<const bf16*>(&w1);
  float wf[16];
#pragma unroll
  for (int i = 0; i < 8; ++i) wf[i] = __bfloat162float(wp0[i]);
#pragma unroll
  for (int i = 0; i < 8; ++i) wf[8 + i] = __bfloat162float(wp1[i]);

  for (int b = 0; b < r_cnt; ++b) {
    const int r = r0 + b;
    const bf16* ol = o_lat + ((long long)r * MLA_H + h) * MLA_LAT + k0;
    const uint4 a0 = *reinterpret_cast<const uint4*>(ol);
    const uint4 a1 = *reinterpret_cast<const uint4*>(ol + 8);
    const bf16* ap0 = reinterpret_cast<const bf16*>(&a0);
    const bf16* ap1 = reinterpret_cast<const bf16*>(&a1);
    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) dot = fmaf(wf[i], __bfloat162float(ap0[i]), dot);
#pragma unroll
    for (int i = 0; i < 8; ++i) dot = fmaf(wf[8 + i], __bfloat162float(ap1[i]), dot);
    dot = warp_sum(dot);
    if (lane == 0) {
      const float g = __bfloat162float(g_raw[(long long)r * MLA_H + h]);
      const float gate = 1.0f / (1.0f + expf(-g));
      out[((long long)r * MLA_H + h) * MLA_V + dv] = __float2bfloat16_rn(dot * gate);
    }
  }
}

// ============================================================================
// 5. Bit-exact optimized MLA Attention v2 (SM121):
//    - mla_attn_fp8_prefill_v2: Half-warp (16 lanes/head x 2 heads/subwarp = 4 heads/warp,
//      8 warps = 32 heads/CTA, 72 KB double-buffered float4 SMEM, 0 unpacks, 0 spills,
//      reverse causal CTA scheduling, exact baseline FMA/reduction/online-softmax order).
//    - mla_attn_fp8_split_v2_*: Shared-KV multi-row/multi-head half-warp split-KV kernels
//      with packed bf16x2 36 KB double-buffered SMEM, 0 bank conflicts, 0 spills, exact
//      per-row split boundaries, and PDL support.
//    - mla_attn_fp8_reduce_pdl: Bit-exact split-KV reduction with PDL wait.
// ============================================================================

__device__ __forceinline__ void mla_pdl_wait() {
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void mla_pdl_launch_dependents() {
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ float subwarp16_sum_xor(float v) {
#pragma unroll
  for (int o = 8; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ void subwarp16_sum_xor2(float& v0, float& v1) {
#pragma unroll
  for (int o = 8; o > 0; o >>= 1) {
    const float t0 = __shfl_xor_sync(0xffffffffu, v0, o);
    const float t1 = __shfl_xor_sync(0xffffffffu, v1, o);
    v0 += t0;
    v1 += t1;
  }
}

__device__ __forceinline__ uint32_t mla_fp8x2_scale_to_bf16x2(uint8_t b0, uint8_t b1, float s) {
  const uint16_t raw = static_cast<uint16_t>(b0) | (static_cast<uint16_t>(b1) << 8);
  const __half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2(raw, __NV_E4M3);
  const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
  const __nv_bfloat162 b2 = __floats2bfloat162_rn(f2.x * s, f2.y * s);
  return *reinterpret_cast<const uint32_t*>(&b2);
}

__device__ __forceinline__ float mla_bf16_lo_to_f32(uint32_t packed) {
  return __uint_as_float(packed << 16);
}

__device__ __forceinline__ float mla_bf16_hi_to_f32(uint32_t packed) {
  return __uint_as_float(packed & 0xFFFF0000u);
}

__device__ __forceinline__ float4 mla_fp8x4_scale_to_f4(
    uint8_t b0, uint8_t b1, uint8_t b2, uint8_t b3, float s) {
  const uint32_t u0 = mla_fp8x2_scale_to_bf16x2(b0, b1, s);
  const uint32_t u1 = mla_fp8x2_scale_to_bf16x2(b2, b3, s);
  return make_float4(
      mla_bf16_lo_to_f32(u0), mla_bf16_hi_to_f32(u0),
      mla_bf16_lo_to_f32(u1), mla_bf16_hi_to_f32(u1));
}

struct MlaHW16F32Page {
  float4 lat[MLA_PAGE][8][16];
  float4 rope[MLA_PAGE][16];
};

__device__ __forceinline__ void mla_load_f32_page_w8(
    float4 s_lat[MLA_PAGE][8][16],
    float4 s_rope[MLA_PAGE][16],
    const char* __restrict__ pbase,
    int t_hi,
    int wid,
    int lane) {
  const int k = lane & 15;
  const int half = lane >> 4;
#pragma unroll
  for (int tw = 0; tw < 2; ++tw) {
    const int tok = wid + tw * 8;
    if (tok < t_hi) {
      const char* tslot = pbase + (long long)tok * MLA_SLOT_BYTES;
      const uint8_t* gp = reinterpret_cast<const uint8_t*>(tslot) + lane;
      const float4 sc = *reinterpret_cast<const float4*>(tslot + 640);
      s_lat[tok][half * 4 + 0][k] = mla_fp8x4_scale_to_f4(gp[0],   gp[32],  gp[64],  gp[96],  sc.x);
      s_lat[tok][half * 4 + 1][k] = mla_fp8x4_scale_to_f4(gp[128], gp[160], gp[192], gp[224], sc.y);
      s_lat[tok][half * 4 + 2][k] = mla_fp8x4_scale_to_f4(gp[256], gp[288], gp[320], gp[352], sc.z);
      s_lat[tok][half * 4 + 3][k] = mla_fp8x4_scale_to_f4(gp[384], gp[416], gp[448], gp[480], sc.w);
      const bf16* k_rp = reinterpret_cast<const bf16*>(tslot + 512);
      const float r0 = __bfloat162float(k_rp[lane]);
      const float r1 = __bfloat162float(k_rp[32 + lane]);
      const float r2 = __shfl_down_sync(0xffffffffu, r0, 16);
      const float r3 = __shfl_down_sync(0xffffffffu, r1, 16);
      if (half == 0) s_rope[tok][k] = make_float4(r0, r1, r2, r3);
    }
  }
}

__device__ __forceinline__ void mla_hw16_f32_slow_update(
    const float4 a0, const float4 a1, const float4 a2, const float4 a3,
    const float4 b0, const float4 b1, const float4 b2, const float4 b3,
    float dot,
    float oa[16],
    float ob[16],
    float& m_s,
    float& l_s) {
  const float m_new = fmaxf(m_s, dot);
  const float a = (m_s == -__builtin_inff()) ? 0.0f : expf(m_s - m_new);
  const float pv = expf(dot - m_new);
  l_s = fmaf(l_s, a, pv);
  m_s = m_new;
  oa[0]  = fmaf(pv, a0.x, oa[0]  * a); ob[0]  = fmaf(pv, b0.x, ob[0]  * a);
  oa[1]  = fmaf(pv, a0.y, oa[1]  * a); ob[1]  = fmaf(pv, b0.y, ob[1]  * a);
  oa[2]  = fmaf(pv, a0.z, oa[2]  * a); ob[2]  = fmaf(pv, b0.z, ob[2]  * a);
  oa[3]  = fmaf(pv, a0.w, oa[3]  * a); ob[3]  = fmaf(pv, b0.w, ob[3]  * a);
  oa[4]  = fmaf(pv, a1.x, oa[4]  * a); ob[4]  = fmaf(pv, b1.x, ob[4]  * a);
  oa[5]  = fmaf(pv, a1.y, oa[5]  * a); ob[5]  = fmaf(pv, b1.y, ob[5]  * a);
  oa[6]  = fmaf(pv, a1.z, oa[6]  * a); ob[6]  = fmaf(pv, b1.z, ob[6]  * a);
  oa[7]  = fmaf(pv, a1.w, oa[7]  * a); ob[7]  = fmaf(pv, b1.w, ob[7]  * a);
  oa[8]  = fmaf(pv, a2.x, oa[8]  * a); ob[8]  = fmaf(pv, b2.x, ob[8]  * a);
  oa[9]  = fmaf(pv, a2.y, oa[9]  * a); ob[9]  = fmaf(pv, b2.y, ob[9]  * a);
  oa[10] = fmaf(pv, a2.z, oa[10] * a); ob[10] = fmaf(pv, b2.z, ob[10] * a);
  oa[11] = fmaf(pv, a2.w, oa[11] * a); ob[11] = fmaf(pv, b2.w, ob[11] * a);
  oa[12] = fmaf(pv, a3.x, oa[12] * a); ob[12] = fmaf(pv, b3.x, ob[12] * a);
  oa[13] = fmaf(pv, a3.y, oa[13] * a); ob[13] = fmaf(pv, b3.y, ob[13] * a);
  oa[14] = fmaf(pv, a3.z, oa[14] * a); ob[14] = fmaf(pv, b3.z, ob[14] * a);
  oa[15] = fmaf(pv, a3.w, oa[15] * a); ob[15] = fmaf(pv, b3.w, ob[15] * a);
}

// Bit-exact Prefill MLA attention v2 (Grid: [T, 1, 1], Block: [256, 1, 1], Dynamic SMEM: 73728 B)
extern "C" __global__ __launch_bounds__(256, 1) void mla_attn_fp8_prefill_v2(
    const bf16* __restrict__ q_abs,          // [T, 32, 576]
    const void* __restrict__ kv_cache,
    const int* __restrict__ block_table,     // [seqs, max_blocks] (seq 0)
    const long long* __restrict__ positions, // [T]
    bf16* __restrict__ o_lat,                // [T, 32, 512]
    int T,
    int mla_idx,
    int max_blocks) {
  const int row = (T - 1) - (int)blockIdx.x;
  if (row < 0 || row >= T) return;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int k = lane & 15;
  const int sw = lane >> 4;
  const int h0 = wid * 4 + sw * 2;
  const int h1 = h0 + 1;
  const int kv_len = static_cast<int>(positions[row]) + 1;

  float oa0[16], ob0[16], oa1[16], ob1[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    oa0[i] = 0.0f; ob0[i] = 0.0f;
    oa1[i] = 0.0f; ob1[i] = 0.0f;
  }
  float m0 = -__builtin_inff(), l0 = 0.0f;
  float m1 = -__builtin_inff(), l1 = 0.0f;

  if (kv_len > 0) {
    float qa0[16], qb0[16], qa1[16], qb1[16];
    const bf16* qp0 = q_abs + ((long long)row * MLA_H + h0) * MLA_KVDIM;
    const bf16* qp1 = q_abs + ((long long)row * MLA_H + h1) * MLA_KVDIM;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      qa0[i] = __bfloat162float(qp0[i * 32 + k]);
      qb0[i] = __bfloat162float(qp0[i * 32 + k + 16]);
      qa1[i] = __bfloat162float(qp1[i * 32 + k]);
      qb1[i] = __bfloat162float(qp1[i * 32 + k + 16]);
    }
    const float q0ar0 = __bfloat162float(qp0[512 + k]);
    const float q0ar1 = __bfloat162float(qp0[544 + k]);
    const float q0br0 = __bfloat162float(qp0[512 + k + 16]);
    const float q0br1 = __bfloat162float(qp0[544 + k + 16]);
    const float q1ar0 = __bfloat162float(qp1[512 + k]);
    const float q1ar1 = __bfloat162float(qp1[544 + k]);
    const float q1br0 = __bfloat162float(qp1[512 + k + 16]);
    const float q1br1 = __bfloat162float(qp1[544 + k + 16]);

    extern __shared__ MlaHW16F32Page s_pg[];
    const int p_last = (kv_len - 1) >> 4;

    mla_load_f32_page_w8(
        s_pg[0].lat, s_pg[0].rope,
        mla_page_ptr(kv_cache, block_table[0], mla_idx),
        min(MLA_PAGE, kv_len), wid, lane);
    __syncthreads();

    for (int p = 0; p <= p_last; ++p) {
      const int cur = p & 1;
      const int t_hi = min(MLA_PAGE, kv_len - (p << 4));
      for (int t = 0; t < t_hi; ++t) {
        const float4 a0 = s_pg[cur].lat[t][0][k];
        const float4 a1 = s_pg[cur].lat[t][1][k];
        const float4 a2 = s_pg[cur].lat[t][2][k];
        const float4 a3 = s_pg[cur].lat[t][3][k];
        const float4 b0 = s_pg[cur].lat[t][4][k];
        const float4 b1 = s_pg[cur].lat[t][5][k];
        const float4 b2 = s_pg[cur].lat[t][6][k];
        const float4 b3 = s_pg[cur].lat[t][7][k];
        const float4 kr = s_pg[cur].rope[t][k];

        float da0 = 0.0f, db0 = 0.0f, da1 = 0.0f, db1 = 0.0f;
        da0 = fmaf(qa0[0],  a0.x, da0); da1 = fmaf(qa1[0],  a0.x, da1); db0 = fmaf(qb0[0],  b0.x, db0); db1 = fmaf(qb1[0],  b0.x, db1);
        da0 = fmaf(qa0[1],  a0.y, da0); da1 = fmaf(qa1[1],  a0.y, da1); db0 = fmaf(qb0[1],  b0.y, db0); db1 = fmaf(qb1[1],  b0.y, db1);
        da0 = fmaf(qa0[2],  a0.z, da0); da1 = fmaf(qa1[2],  a0.z, da1); db0 = fmaf(qb0[2],  b0.z, db0); db1 = fmaf(qb1[2],  b0.z, db1);
        da0 = fmaf(qa0[3],  a0.w, da0); da1 = fmaf(qa1[3],  a0.w, da1); db0 = fmaf(qb0[3],  b0.w, db0); db1 = fmaf(qb1[3],  b0.w, db1);
        da0 = fmaf(qa0[4],  a1.x, da0); da1 = fmaf(qa1[4],  a1.x, da1); db0 = fmaf(qb0[4],  b1.x, db0); db1 = fmaf(qb1[4],  b1.x, db1);
        da0 = fmaf(qa0[5],  a1.y, da0); da1 = fmaf(qa1[5],  a1.y, da1); db0 = fmaf(qb0[5],  b1.y, db0); db1 = fmaf(qb1[5],  b1.y, db1);
        da0 = fmaf(qa0[6],  a1.z, da0); da1 = fmaf(qa1[6],  a1.z, da1); db0 = fmaf(qb0[6],  b1.z, db0); db1 = fmaf(qb1[6],  b1.z, db1);
        da0 = fmaf(qa0[7],  a1.w, da0); da1 = fmaf(qa1[7],  a1.w, da1); db0 = fmaf(qb0[7],  b1.w, db0); db1 = fmaf(qb1[7],  b1.w, db1);
        da0 = fmaf(qa0[8],  a2.x, da0); da1 = fmaf(qa1[8],  a2.x, da1); db0 = fmaf(qb0[8],  b2.x, db0); db1 = fmaf(qb1[8],  b2.x, db1);
        da0 = fmaf(qa0[9],  a2.y, da0); da1 = fmaf(qa1[9],  a2.y, da1); db0 = fmaf(qb0[9],  b2.y, db0); db1 = fmaf(qb1[9],  b2.y, db1);
        da0 = fmaf(qa0[10], a2.z, da0); da1 = fmaf(qa1[10], a2.z, da1); db0 = fmaf(qb0[10], b2.z, db0); db1 = fmaf(qb1[10], b2.z, db1);
        da0 = fmaf(qa0[11], a2.w, da0); da1 = fmaf(qa1[11], a2.w, da1); db0 = fmaf(qb0[11], b2.w, db0); db1 = fmaf(qb1[11], b2.w, db1);
        da0 = fmaf(qa0[12], a3.x, da0); da1 = fmaf(qa1[12], a3.x, da1); db0 = fmaf(qb0[12], b3.x, db0); db1 = fmaf(qb1[12], b3.x, db1);
        da0 = fmaf(qa0[13], a3.y, da0); da1 = fmaf(qa1[13], a3.y, da1); db0 = fmaf(qb0[13], b3.y, db0); db1 = fmaf(qb1[13], b3.y, db1);
        da0 = fmaf(qa0[14], a3.z, da0); da1 = fmaf(qa1[14], a3.z, da1); db0 = fmaf(qb0[14], b3.z, db0); db1 = fmaf(qb1[14], b3.z, db1);
        da0 = fmaf(qa0[15], a3.w, da0); da1 = fmaf(qa1[15], a3.w, da1); db0 = fmaf(qb0[15], b3.w, db0); db1 = fmaf(qb1[15], b3.w, db1);
        da0 = fmaf(q0ar0, kr.x, fmaf(q0ar1, kr.y, da0));
        db0 = fmaf(q0br0, kr.z, fmaf(q0br1, kr.w, db0));
        da1 = fmaf(q1ar0, kr.x, fmaf(q1ar1, kr.y, da1));
        db1 = fmaf(q1br0, kr.z, fmaf(q1br1, kr.w, db1));

        float dot0 = da0 + db0;
        float dot1 = da1 + db1;
        subwarp16_sum_xor2(dot0, dot1);
        dot0 *= MLA_SCALE;
        dot1 *= MLA_SCALE;

        if (m0 >= dot0 && m1 >= dot1 && m0 > -__builtin_inff() && m1 > -__builtin_inff()) {
          const float pv0 = expf(dot0 - m0);
          const float pv1 = expf(dot1 - m1);
          l0 += pv0;
          l1 += pv1;
          oa0[0]  = fmaf(pv0, a0.x, oa0[0]);  oa1[0]  = fmaf(pv1, a0.x, oa1[0]);  ob0[0]  = fmaf(pv0, b0.x, ob0[0]);  ob1[0]  = fmaf(pv1, b0.x, ob1[0]);
          oa0[1]  = fmaf(pv0, a0.y, oa0[1]);  oa1[1]  = fmaf(pv1, a0.y, oa1[1]);  ob0[1]  = fmaf(pv0, b0.y, ob0[1]);  ob1[1]  = fmaf(pv1, b0.y, ob1[1]);
          oa0[2]  = fmaf(pv0, a0.z, oa0[2]);  oa1[2]  = fmaf(pv1, a0.z, oa1[2]);  ob0[2]  = fmaf(pv0, b0.z, ob0[2]);  ob1[2]  = fmaf(pv1, b0.z, ob1[2]);
          oa0[3]  = fmaf(pv0, a0.w, oa0[3]);  oa1[3]  = fmaf(pv1, a0.w, oa1[3]);  ob0[3]  = fmaf(pv0, b0.w, ob0[3]);  ob1[3]  = fmaf(pv1, b0.w, ob1[3]);
          oa0[4]  = fmaf(pv0, a1.x, oa0[4]);  oa1[4]  = fmaf(pv1, a1.x, oa1[4]);  ob0[4]  = fmaf(pv0, b1.x, ob0[4]);  ob1[4]  = fmaf(pv1, b1.x, ob1[4]);
          oa0[5]  = fmaf(pv0, a1.y, oa0[5]);  oa1[5]  = fmaf(pv1, a1.y, oa1[5]);  ob0[5]  = fmaf(pv0, b1.y, ob0[5]);  ob1[5]  = fmaf(pv1, b1.y, ob1[5]);
          oa0[6]  = fmaf(pv0, a1.z, oa0[6]);  oa1[6]  = fmaf(pv1, a1.z, oa1[6]);  ob0[6]  = fmaf(pv0, b1.z, ob0[6]);  ob1[6]  = fmaf(pv1, b1.z, ob1[6]);
          oa0[7]  = fmaf(pv0, a1.w, oa0[7]);  oa1[7]  = fmaf(pv1, a1.w, oa1[7]);  ob0[7]  = fmaf(pv0, b1.w, ob0[7]);  ob1[7]  = fmaf(pv1, b1.w, ob1[7]);
          oa0[8]  = fmaf(pv0, a2.x, oa0[8]);  oa1[8]  = fmaf(pv1, a2.x, oa1[8]);  ob0[8]  = fmaf(pv0, b2.x, ob0[8]);  ob1[8]  = fmaf(pv1, b2.x, ob1[8]);
          oa0[9]  = fmaf(pv0, a2.y, oa0[9]);  oa1[9]  = fmaf(pv1, a2.y, oa1[9]);  ob0[9]  = fmaf(pv0, b2.y, ob0[9]);  ob1[9]  = fmaf(pv1, b2.y, ob1[9]);
          oa0[10] = fmaf(pv0, a2.z, oa0[10]); oa1[10] = fmaf(pv1, a2.z, oa1[10]); ob0[10] = fmaf(pv0, b2.z, ob0[10]); ob1[10] = fmaf(pv1, b2.z, ob1[10]);
          oa0[11] = fmaf(pv0, a2.w, oa0[11]); oa1[11] = fmaf(pv1, a2.w, oa1[11]); ob0[11] = fmaf(pv0, b2.w, ob0[11]); ob1[11] = fmaf(pv1, b2.w, ob1[11]);
          oa0[12] = fmaf(pv0, a3.x, oa0[12]); oa1[12] = fmaf(pv1, a3.x, oa1[12]); ob0[12] = fmaf(pv0, b3.x, ob0[12]); ob1[12] = fmaf(pv1, b3.x, ob1[12]);
          oa0[13] = fmaf(pv0, a3.y, oa0[13]); oa1[13] = fmaf(pv1, a3.y, oa1[13]); ob0[13] = fmaf(pv0, b3.y, ob0[13]); ob1[13] = fmaf(pv1, b3.y, ob1[13]);
          oa0[14] = fmaf(pv0, a3.z, oa0[14]); oa1[14] = fmaf(pv1, a3.z, oa1[14]); ob0[14] = fmaf(pv0, b3.z, ob0[14]); ob1[14] = fmaf(pv1, b3.z, ob1[14]);
          oa0[15] = fmaf(pv0, a3.w, oa0[15]); oa1[15] = fmaf(pv1, a3.w, oa1[15]); ob0[15] = fmaf(pv0, b3.w, ob0[15]); ob1[15] = fmaf(pv1, b3.w, ob1[15]);
        } else {
          mla_hw16_f32_slow_update(a0, a1, a2, a3, b0, b1, b2, b3, dot0, oa0, ob0, m0, l0);
          mla_hw16_f32_slow_update(a0, a1, a2, a3, b0, b1, b2, b3, dot1, oa1, ob1, m1, l1);
        }
      }

      if (p + 1 <= p_last) {
        mla_load_f32_page_w8(
            s_pg[(p + 1) & 1].lat, s_pg[(p + 1) & 1].rope,
            mla_page_ptr(kv_cache, block_table[p + 1], mla_idx),
            min(MLA_PAGE, kv_len - ((p + 1) << 4)), wid, lane);
      }
      __syncthreads();
    }
  }

  const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
  bf16* dst0 = o_lat + ((long long)row * MLA_H + h0) * MLA_LAT;
  bf16* dst1 = o_lat + ((long long)row * MLA_H + h1) * MLA_LAT;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    dst0[i * 32 + k] = __float2bfloat16_rn(oa0[i] * inv_l0);
    dst0[i * 32 + k + 16] = __float2bfloat16_rn(ob0[i] * inv_l0);
    dst1[i * 32 + k] = __float2bfloat16_rn(oa1[i] * inv_l1);
    dst1[i * 32 + k + 16] = __float2bfloat16_rn(ob1[i] * inv_l1);
  }
}

template <int N_WARPS>
__device__ __forceinline__ void mla_load_bf16_page_hw16(
    uint4 s_lat[MLA_PAGE][4][16],
    uint2 s_rope[MLA_PAGE][16],
    const char* __restrict__ pbase,
    int t_lo,
    int t_hi,
    int wid,
    int lane) {
  const int k = lane & 15;
  const int half = lane >> 4;
#pragma unroll
  for (int tok = wid; tok < MLA_PAGE; tok += N_WARPS) {
    if (tok >= t_lo && tok < t_hi) {
      const char* tslot = pbase + (long long)tok * MLA_SLOT_BYTES;
      const uint8_t* gp = reinterpret_cast<const uint8_t*>(tslot) + lane;
      const bf16* k_rp = reinterpret_cast<const bf16*>(tslot + 512);
      const float4 sc = *reinterpret_cast<const float4*>(tslot + 640);
      uint4 v_lo, v_hi;
      v_lo.x = mla_fp8x2_scale_to_bf16x2(gp[0],   gp[32],  sc.x);
      v_lo.y = mla_fp8x2_scale_to_bf16x2(gp[64],  gp[96],  sc.x);
      v_lo.z = mla_fp8x2_scale_to_bf16x2(gp[128], gp[160], sc.y);
      v_lo.w = mla_fp8x2_scale_to_bf16x2(gp[192], gp[224], sc.y);
      v_hi.x = mla_fp8x2_scale_to_bf16x2(gp[256], gp[288], sc.z);
      v_hi.y = mla_fp8x2_scale_to_bf16x2(gp[320], gp[352], sc.z);
      v_hi.z = mla_fp8x2_scale_to_bf16x2(gp[384], gp[416], sc.w);
      v_hi.w = mla_fp8x2_scale_to_bf16x2(gp[448], gp[480], sc.w);
      s_lat[tok][half * 2 + 0][k] = v_lo;
      s_lat[tok][half * 2 + 1][k] = v_hi;
      const uint16_t kr0 = *reinterpret_cast<const uint16_t*>(k_rp + lane);
      const uint16_t kr1 = *reinterpret_cast<const uint16_t*>(k_rp + 32 + lane);
      const uint32_t rp = static_cast<uint32_t>(kr0) | (static_cast<uint32_t>(kr1) << 16);
      const uint32_t rp_hi = __shfl_down_sync(0xffffffffu, rp, 16);
      if (half == 0) s_rope[tok][k] = make_uint2(rp, rp_hi);
    }
  }
}

template <int RPS, int H_TILE>
__device__ __forceinline__ void mla_split_hw16_impl(
    const bf16* __restrict__ q_abs,
    const void* __restrict__ kv_cache,
    const int* __restrict__ block_table,
    const long long* __restrict__ positions,
    float* __restrict__ partial_o,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int seqs,
    int mla_idx,
    int max_blocks,
    int num_splits) {
  constexpr int H_GRPS = MLA_H / H_TILE;
  constexpr int W_CTA = (RPS * H_TILE) / 2;
  const int hg = blockIdx.x;
  const int seq = blockIdx.y;
  const int sp = blockIdx.z;
  if (hg >= H_GRPS || seq >= seqs || sp >= num_splits) return;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int k = lane & 15;
  const int sw = lane >> 4;
  const int flat = wid * 2 + sw;
  const int rq = flat / H_TILE;
  const int lh = flat % H_TILE;
  const int my_row = seq * RPS + rq;
  const int my_head = hg * H_TILE + lh;

  // Wait for preceding q_abs / kv_cache producers under PDL
  mla_pdl_wait();

  // Compute exact baseline split boundaries (in SMEM for RPS > 1 to avoid live register spills!)
  __shared__ int s_meta[6]; // p_union_lo, p_union_hi, tok_union_lo, tok_union_hi, p_fast_lo, p_fast_hi
  if (tid == 0) {
    int p_ulo = 0x7fffffff, p_uhi = -1;
    int t_ulo = 0x7fffffff, t_uhi = 0;
    int p_flo = 0, p_fhi = 0x7fffffff;
    bool any_empty = false;
#pragma unroll
    for (int r = 0; r < RPS; ++r) {
      const int kl = static_cast<int>(positions[seq * RPS + r]) + 1;
      const int tp = (kl + MLA_PAGE - 1) >> 4;
      const int pps = (tp + num_splits - 1) / num_splits;
      const int p0 = sp * pps;
      const int p1 = min(tp, p0 + pps);
      const int ts = min(kl, p0 << 4);
      const int te = min(kl, p1 << 4);
      if (ts < te) {
        p_ulo = min(p_ulo, ts >> 4);
        p_uhi = max(p_uhi, (te - 1) >> 4);
        t_ulo = min(t_ulo, ts);
        t_uhi = max(t_uhi, te);
        p_flo = max(p_flo, (ts + MLA_PAGE - 1) >> 4);
        p_fhi = min(p_fhi, te >> 4);
      } else {
        any_empty = true;
      }
    }
    if (any_empty) { p_flo = p_uhi + 1; p_fhi = -1; }
    s_meta[0] = p_ulo; s_meta[1] = p_uhi;
    s_meta[2] = t_ulo; s_meta[3] = t_uhi;
    s_meta[4] = p_flo; s_meta[5] = p_fhi;
  }
  __syncthreads();

  const int p_union_lo = s_meta[0];
  const int p_union_hi = s_meta[1];
  const int tok_union_lo = s_meta[2];
  const int tok_union_hi = s_meta[3];
  const int p_fast_lo = s_meta[4];
  const int p_fast_hi = s_meta[5];

  int my_tok_start = 0, my_tok_end = 0;
  if constexpr (RPS > 1) {
    const int kl = static_cast<int>(positions[my_row]) + 1;
    const int tp = (kl + MLA_PAGE - 1) >> 4;
    const int pps = (tp + num_splits - 1) / num_splits;
    const int p0 = sp * pps;
    const int p1 = min(tp, p0 + pps);
    my_tok_start = min(kl, p0 << 4);
    my_tok_end = min(kl, p1 << 4);
  }

  float oa[16], ob[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) { oa[i] = 0.0f; ob[i] = 0.0f; }
  float m_s = -__builtin_inff(), l_s = 0.0f;

  if (p_union_lo <= p_union_hi) {
    float qa[16], qb[16];
    const bf16* qp = q_abs + ((long long)my_row * MLA_H + my_head) * MLA_KVDIM;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      qa[i] = __bfloat162float(qp[i * 32 + k]);
      qb[i] = __bfloat162float(qp[i * 32 + k + 16]);
    }
    const float qar0 = __bfloat162float(qp[512 + k]);
    const float qar1 = __bfloat162float(qp[544 + k]);
    const float qbr0 = __bfloat162float(qp[512 + k + 16]);
    const float qbr1 = __bfloat162float(qp[544 + k + 16]);

    __shared__ uint4 s_lat[2][MLA_PAGE][4][16];
    __shared__ uint2 s_rope[2][MLA_PAGE][16];
    const int* bt_row = block_table + (long long)seq * max_blocks;

    {
      const int p0_tok0 = p_union_lo << 4;
      mla_load_bf16_page_hw16<W_CTA>(
          s_lat[0], s_rope[0],
          mla_page_ptr(kv_cache, bt_row[p_union_lo], mla_idx),
          max(0, tok_union_lo - p0_tok0),
          min(MLA_PAGE, tok_union_hi - p0_tok0),
          wid, lane);
      __syncthreads();
    }

    for (int p = p_union_lo; p <= p_union_hi; ++p) {
      const int cur = (p - p_union_lo) & 1;
      const int page_tok0 = p << 4;
      const int t_lo = max(0, tok_union_lo - page_tok0);
      const int t_hi = min(MLA_PAGE, tok_union_hi - page_tok0);
      const bool fast = (RPS == 1) || (p >= p_fast_lo && p < p_fast_hi);

      for (int t = t_lo; t < t_hi; ++t) {
        const uint4 ka0 = s_lat[cur][t][0][k];
        const uint4 ka1 = s_lat[cur][t][1][k];
        const uint4 kb0 = s_lat[cur][t][2][k];
        const uint4 kb1 = s_lat[cur][t][3][k];
        const uint2 kr  = s_rope[cur][t][k];
        const uint32_t pa[8] = {ka0.x, ka0.y, ka0.z, ka0.w, ka1.x, ka1.y, ka1.z, ka1.w};
        const uint32_t pb[8] = {kb0.x, kb0.y, kb0.z, kb0.w, kb1.x, kb1.y, kb1.z, kb1.w};

        float da = 0.0f, db = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          da = fmaf(qa[2 * i + 0], mla_bf16_lo_to_f32(pa[i]), da);
          db = fmaf(qb[2 * i + 0], mla_bf16_lo_to_f32(pb[i]), db);
          da = fmaf(qa[2 * i + 1], mla_bf16_hi_to_f32(pa[i]), da);
          db = fmaf(qb[2 * i + 1], mla_bf16_hi_to_f32(pb[i]), db);
        }
        da = fmaf(qar0, mla_bf16_lo_to_f32(kr.x), fmaf(qar1, mla_bf16_hi_to_f32(kr.x), da));
        db = fmaf(qbr0, mla_bf16_lo_to_f32(kr.y), fmaf(qbr1, mla_bf16_hi_to_f32(kr.y), db));
        const float dot = subwarp16_sum_xor(da + db) * MLA_SCALE;

        const int abs_t = page_tok0 + t;
        if (fast || (abs_t >= my_tok_start && abs_t < my_tok_end)) {
          if (m_s >= dot && m_s > -__builtin_inff()) {
            const float pv = expf(dot - m_s);
            l_s += pv;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              oa[2 * i + 0] = fmaf(pv, mla_bf16_lo_to_f32(pa[i]), oa[2 * i + 0]);
              ob[2 * i + 0] = fmaf(pv, mla_bf16_lo_to_f32(pb[i]), ob[2 * i + 0]);
              oa[2 * i + 1] = fmaf(pv, mla_bf16_hi_to_f32(pa[i]), oa[2 * i + 1]);
              ob[2 * i + 1] = fmaf(pv, mla_bf16_hi_to_f32(pb[i]), ob[2 * i + 1]);
            }
          } else {
            const float m_new = fmaxf(m_s, dot);
            const float a = (m_s == -__builtin_inff()) ? 0.0f : expf(m_s - m_new);
            const float pv = expf(dot - m_new);
            l_s = fmaf(l_s, a, pv);
            m_s = m_new;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              oa[2 * i + 0] = fmaf(pv, mla_bf16_lo_to_f32(pa[i]), oa[2 * i + 0] * a);
              ob[2 * i + 0] = fmaf(pv, mla_bf16_lo_to_f32(pb[i]), ob[2 * i + 0] * a);
              oa[2 * i + 1] = fmaf(pv, mla_bf16_hi_to_f32(pa[i]), oa[2 * i + 1] * a);
              ob[2 * i + 1] = fmaf(pv, mla_bf16_hi_to_f32(pb[i]), ob[2 * i + 1] * a);
            }
          }
        }
      }

      if (p + 1 <= p_union_hi) {
        const int nxt = (p + 1 - p_union_lo) & 1;
        const int nxt_tok0 = (p + 1) << 4;
        mla_load_bf16_page_hw16<W_CTA>(
            s_lat[nxt], s_rope[nxt],
            mla_page_ptr(kv_cache, bt_row[p + 1], mla_idx),
            max(0, tok_union_lo - nxt_tok0),
            min(MLA_PAGE, tok_union_hi - nxt_tok0),
            wid, lane);
      }
      __syncthreads();
    }
  }

  const long long base = ((long long)my_row * MLA_H + my_head) * num_splits + sp;
  if (k == 0) {
    partial_m[base] = m_s;
    partial_l[base] = l_s;
  }
  float* po = partial_o + base * MLA_LAT;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    po[i * 32 + k] = oa[i];
    po[i * 32 + k + 16] = ob[i];
  }
  mla_pdl_launch_dependents();
}

#define DEFINE_MLA_SPLIT_V2(NAME, RPS, H_TILE, BLOCK_THREADS)                                 \
  extern "C" __global__ __launch_bounds__(BLOCK_THREADS, 1) void NAME(                        \
      const bf16* __restrict__ q_abs,                                                         \
      const void* __restrict__ kv_cache,                                                      \
      const int* __restrict__ block_table,                                                    \
      const long long* __restrict__ positions,                                                \
      float* __restrict__ partial_o,                                                          \
      float* __restrict__ partial_m,                                                          \
      float* __restrict__ partial_l,                                                          \
      int seqs,                                                                               \
      int rows_per_seq,                                                                       \
      int mla_idx,                                                                            \
      int max_blocks,                                                                         \
      int num_splits) {                                                                       \
    mla_split_hw16_impl<RPS, H_TILE>(                                                         \
        q_abs, kv_cache, block_table, positions,                                              \
        partial_o, partial_m, partial_l,                                                      \
        seqs, mla_idx, max_blocks, num_splits);                                               \
  }

DEFINE_MLA_SPLIT_V2(mla_attn_fp8_split_v2_r1_h8,  1,  8, 128)
DEFINE_MLA_SPLIT_V2(mla_attn_fp8_split_v2_r1_h16, 1, 16, 256)
DEFINE_MLA_SPLIT_V2(mla_attn_fp8_split_v2_r1_h32, 1, 32, 512)
DEFINE_MLA_SPLIT_V2(mla_attn_fp8_split_v2_r2_h8,  2,  8, 256)
DEFINE_MLA_SPLIT_V2(mla_attn_fp8_split_v2_r2_h16, 2, 16, 512)
DEFINE_MLA_SPLIT_V2(mla_attn_fp8_split_v2_r4_h8,  4,  8, 512)
#undef DEFINE_MLA_SPLIT_V2

// Bit-exact split-KV reduce with PDL wait (Grid: [rows, 32, 1], Block: [256, 1, 1])
extern "C" __global__ void mla_attn_fp8_reduce_pdl(
    const float* __restrict__ partial_o, // [rows, 32, num_splits, 512]
    const float* __restrict__ partial_m, // [rows, 32, num_splits]
    const float* __restrict__ partial_l, // [rows, 32, num_splits]
    bf16* __restrict__ o_lat,            // [rows, 32, 512]
    int rows,
    int num_splits) {
  const int row = blockIdx.x;
  const int h = blockIdx.y;
  const int tid = threadIdx.x;
  if (row >= rows || h >= MLA_H) return;

  const long long ml_base = ((long long)row * MLA_H + h) * num_splits;
  mla_pdl_wait();

  float m_all = -__builtin_inff();
  for (int sp = 0; sp < num_splits; ++sp) {
    m_all = fmaxf(m_all, partial_m[ml_base + sp]);
  }

  float l_all = 0.0f;
  float acc0 = 0.0f;
  float acc1 = 0.0f;
  for (int sp = 0; sp < num_splits; ++sp) {
    const float ms = partial_m[ml_base + sp];
    const float ls = partial_l[ml_base + sp];
    if (ls > 0.0f) {
      const float w = expf(ms - m_all);
      l_all += ls * w;
      const float* po = partial_o + (ml_base + sp) * MLA_LAT;
      acc0 = fmaf(w, po[tid], acc0);
      acc1 = fmaf(w, po[tid + 256], acc1);
    }
  }
  const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
  bf16* dst = o_lat + ((long long)row * MLA_H + h) * MLA_LAT;
  dst[tid] = __float2bfloat16_rn(acc0 * inv_l);
  dst[tid + 256] = __float2bfloat16_rn(acc1 * inv_l);
  mla_pdl_launch_dependents();
}

// ============================================================================
// 6. Bit-exact optimized MLA Projections & KV Cache v2 (SM121):
//    - Precomputed IEEE-754 double RoPE inv_freq table (0 pow(), 0 stack frame).
//    - mla_kv_norm_rope_cache_fp8_v2: weight preload, packed uint32 FP8 stores, PDL.
//    - mla_q_rope_bf16_v2: 1 CTA/row (computes cos/sin ONCE per row vs 32x), PDL.
//    - mla_q_absorb_small_v2 (rows <= 16): loads W_UK once across all rows, 128B coalesced, PDL.
//    - mla_q_absorb_tiled_v2 (rows >= 17): 64x64 register-tiled (TM=8, TN=4) double-buffered
//      FP32 SMEM GEMM in exact d=0..127 FMA order, PDL.
//    - mla_v_up_gate_small_v2 (rows <= 16): weight preload, SMEM o_lat & precomputed gate, PDL.
//    - mla_v_up_gate_prefill_v2 (rows >= 17): BM=32 x BN=64 bank-conflict-free split-SMEM o_lat,
//      4 dv rows/warp batched warp_sum in exact baseline 16-elem lane-sum order, PDL.
// ============================================================================

__device__ __constant__ double kMlaInvFreq[32] = {
    0x1.0000000000000p+0,  0x1.3a60e07ca030cp-1,  0x1.8211cb5adb4a2p-2,  0x1.da1beca5372dep-3,
    0x1.231cd53d5072fp-3,  0x1.657f87a41e61ap-4,  0x1.b705b5afcaf84p-5,  0x1.0d9191fc3caadp-5,
    0x1.4b0a9008bbee1p-6,  0x1.96883aeb20138p-7,  0x1.f33cefd79970ep-8,  0x1.328ad5685f6a0p-8,
    0x1.78724aa0c1f7bp-9,  0x1.ce4aa4806e6a8p-10, 0x1.1bdb3f92ca7b7p-10, 0x1.5c96571bead9bp-11,
    0x1.ac1450e627b21p-12, 0x1.06d9751d67bf1p-12, 0x1.42ca31b0388fbp-13, 0x1.8c6627d2d6dbap-14,
    0x1.e6cb4ec1e6f91p-15, 0x1.2ae6cadb1f01ep-15, 0x1.6f1031784a872p-16, 0x1.c2c4c4a0f556fp-17,
    0x1.14c7f71f635adp-17, 0x1.53e602cee1eb8p-18, 0x1.a168bfc1893e8p-19, 0x1.004c38411350bp-19,
    0x1.3abe7a54609cep-20, 0x1.8284bd794264cp-21, 0x1.daa9151e18dafp-22, 0x1.237381c4ed955p-22,
};

// Bit-exact KV norm + RoPE + FP8 paged KV write with zero pow() stack frame & PDL.
// Grid: [rows, 1, 1], Block: [256, 1, 1]
extern "C" __global__ void mla_kv_norm_rope_cache_fp8_v2(
    const bf16* __restrict__ kv_a,           // [rows, 576] = [c_kv(512) | k_rope(64)]
    const bf16* __restrict__ kv_norm_w,      // [512]
    const long long* __restrict__ positions, // [rows]
    const long long* __restrict__ slots,     // [rows]
    void* __restrict__ kv_cache,
    int rows,
    int mla_idx,
    float eps) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  if (row >= rows) return;

  // Preload constant norm weights before waiting on kv_a producer
  const float w0 = __bfloat162float(kv_norm_w[tid]);
  const float w1 = __bfloat162float(kv_norm_w[tid + 256]);

  mla_pdl_wait();

  const long long slot = slots[row];
  if (slot < 0) {
    mla_pdl_launch_dependents();
    return;
  }

  __shared__ float s_ckv[MLA_LAT];
  __shared__ float s_red[8];

  const bf16* kv_row = kv_a + (long long)row * MLA_KVDIM;
  const float x0 = __bfloat162float(kv_row[tid]);
  const float x1 = __bfloat162float(kv_row[tid + 256]);
  float sq = x0 * x0 + x1 * x1;

  const int lane = tid & 31;
  const int wid = tid >> 5;
  sq = warp_sum(sq);
  if (lane == 0) s_red[wid] = sq;
  __syncthreads();
  if (wid == 0) {
    float t = (lane < 8) ? s_red[lane] : 0.0f;
    t = warp_sum(t);
    if (lane == 0) s_red[0] = rsqrtf(t * (1.0f / 512.0f) + eps);
  }
  __syncthreads();
  const float inv_rms = s_red[0];

  s_ckv[tid] = x0 * inv_rms * w0;
  s_ckv[tid + 256] = x1 * inv_rms * w1;
  __syncthreads();

  char* dst = mla_slot_ptr(kv_cache, slot, mla_idx);
  uint32_t* dst_fp8_u32 = reinterpret_cast<uint32_t*>(dst);
  bf16* dst_rope = reinterpret_cast<bf16*>(dst + 512);
  float* dst_sc = reinterpret_cast<float*>(dst + 640);

  if (wid < 4) {
    const int g = wid;
    const float4 v4 = *reinterpret_cast<const float4*>(s_ckv + g * 128 + lane * 4);
    float amax = fmaxf(fmaxf(fabsf(v4.x), fabsf(v4.y)), fmaxf(fabsf(v4.z), fabsf(v4.w)));
    amax = warp_max(amax);
    amax = __shfl_sync(0xffffffffu, amax, 0);
    const float sc = fmaxf(amax, 1e-12f) * (1.0f / 448.0f);
    const float inv_sc = 1.0f / sc;
    if (lane == 0) dst_sc[g] = sc;
    fp8 q[4];
    q[0] = fp8(v4.x * inv_sc);
    q[1] = fp8(v4.y * inv_sc);
    q[2] = fp8(v4.z * inv_sc);
    q[3] = fp8(v4.w * inv_sc);
    dst_fp8_u32[g * 32 + lane] = *reinterpret_cast<const uint32_t*>(q);
  } else if (wid == 4) {
    const double pos = static_cast<double>(positions[row]);
    const double angle = pos * kMlaInvFreq[lane];
    double sd, cd;
    sincos(angle, &sd, &cd);
    const float c = static_cast<float>(cd);
    const float s = static_cast<float>(sd);
    const uint32_t pair = reinterpret_cast<const uint32_t*>(kv_row + MLA_LAT)[lane];
    const float re = mla_bf16_lo_to_f32(pair);
    const float im = mla_bf16_hi_to_f32(pair);
    dst_rope[lane] = __float2bfloat16_rn(re * c - im * s);
    dst_rope[32 + lane] = __float2bfloat16_rn(im * c + re * s);
  }
  mla_pdl_launch_dependents();
}

// Bit-exact Q RoPE v2: 1 CTA per row computes cos/sin ONCE (32x fewer FP64 trig calls),
// zero pow() stack frame, coalesced uint32 loads, PDL.
// Grid: [rows, 1, 1], Block: [256, 1, 1]
extern "C" __global__ void mla_q_rope_bf16_v2(
    const bf16* __restrict__ q_proj,         // [rows, 32, 192]
    const long long* __restrict__ positions, // [rows]
    bf16* __restrict__ q_abs,                // [rows, 32, 576]
    int rows) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;

  __shared__ float s_cos[32];
  __shared__ float s_sin[32];

  mla_pdl_wait();

  if (wid == 0) {
    const double pos = static_cast<double>(positions[row]);
    const double angle = pos * kMlaInvFreq[lane];
    double sd, cd;
    sincos(angle, &sd, &cd);
    s_cos[lane] = static_cast<float>(cd);
    s_sin[lane] = static_cast<float>(sd);
  }
  __syncthreads();

  const float c = s_cos[lane];
  const float s = s_sin[lane];
  const bf16* row_src = q_proj + (long long)row * (MLA_H * MLA_QK) + MLA_NOPE;
  bf16* row_dst = q_abs + (long long)row * (MLA_H * MLA_KVDIM) + MLA_LAT;

#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int h = wid + j * 8;
    const uint32_t pair = reinterpret_cast<const uint32_t*>(row_src + (long long)h * MLA_QK)[lane];
    const float re = mla_bf16_lo_to_f32(pair);
    const float im = mla_bf16_hi_to_f32(pair);
    bf16* dst = row_dst + (long long)h * MLA_KVDIM;
    dst[lane] = __float2bfloat16_rn(re * c - im * s);
    dst[32 + lane] = __float2bfloat16_rn(im * c + re * s);
  }
  mla_pdl_launch_dependents();
}

// Bit-exact small-batch Q absorb (rows <= 16): loads W_UK ONCE across all rows,
// 128-byte coalesced uint32 loads/stores, exact d=0..127 FMA order, PDL.
// Grid: [32, 4, 1], Block: [64, 1, 1]
extern "C" __global__ void mla_q_absorb_small_v2(
    const bf16* __restrict__ q_proj, // [rows, 32, 192]
    const bf16* __restrict__ kv_b_w, // [32, 256, 512]
    bf16* __restrict__ q_abs,        // [rows, 32, 576]
    int rows) {
  const int h = blockIdx.x;
  const int col_tile = blockIdx.y; // 0..3 (128 cols each)
  if (h >= MLA_H || col_tile >= 4 || rows <= 0) return;

  const int tid = threadIdx.x; // 0..63
  const int d_kv = col_tile * 128 + tid * 2;
  const bf16* w_head = kv_b_w + (long long)h * (256LL * MLA_LAT) + d_kv;

  // Preload first 8 d-rows of W_UK before PDL wait (hides HBM latency behind q_proj)
  uint32_t w_pre[8];
#pragma unroll
  for (int d = 0; d < 8; ++d) {
    w_pre[d] = *reinterpret_cast<const uint32_t*>(w_head + (long long)d * MLA_LAT);
  }

  mla_pdl_wait();

  __shared__ float s_q[16][MLA_NOPE];
  const int total_u4 = rows * 16; // 128 bf16 = 16 uint4 per row
  for (int idx = tid; idx < total_u4; idx += 64) {
    const int rr = idx >> 4;
    const int dd = (idx & 15) << 3;
    const uint4 qv = *reinterpret_cast<const uint4*>(
        q_proj + ((long long)rr * MLA_H + h) * MLA_QK + dd);
    const uint32_t words[4] = {qv.x, qv.y, qv.z, qv.w};
    float4* dst4 = reinterpret_cast<float4*>(&s_q[rr][dd]);
    dst4[0] = make_float4(
        mla_bf16_lo_to_f32(words[0]), mla_bf16_hi_to_f32(words[0]),
        mla_bf16_lo_to_f32(words[1]), mla_bf16_hi_to_f32(words[1]));
    dst4[1] = make_float4(
        mla_bf16_lo_to_f32(words[2]), mla_bf16_hi_to_f32(words[2]),
        mla_bf16_lo_to_f32(words[3]), mla_bf16_hi_to_f32(words[3]));
  }
  __syncthreads();

  auto store_pair = [&](int r, float a0, float a1) {
    __nv_bfloat162 b2 = __floats2bfloat162_rn(a0, a1);
    *reinterpret_cast<uint32_t*>(q_abs + ((long long)r * MLA_H + h) * MLA_KVDIM + d_kv) =
        *reinterpret_cast<const uint32_t*>(&b2);
  };

  if (rows == 1) {
    float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
    for (int d = 0; d < 8; ++d) {
      const float qv = s_q[0][d];
      a0 = fmaf(qv, mla_bf16_lo_to_f32(w_pre[d]), a0);
      a1 = fmaf(qv, mla_bf16_hi_to_f32(w_pre[d]), a1);
    }
    for (int d = 8; d < MLA_NOPE; ++d) {
      const uint32_t wp = *reinterpret_cast<const uint32_t*>(w_head + (long long)d * MLA_LAT);
      const float qv = s_q[0][d];
      a0 = fmaf(qv, mla_bf16_lo_to_f32(wp), a0);
      a1 = fmaf(qv, mla_bf16_hi_to_f32(wp), a1);
    }
    store_pair(0, a0, a1);
  } else if (rows == 2) {
    float a0[2] = {0.0f, 0.0f};
    float a1[2] = {0.0f, 0.0f};
#pragma unroll
    for (int d = 0; d < 8; ++d) {
      const float w0 = mla_bf16_lo_to_f32(w_pre[d]);
      const float w1 = mla_bf16_hi_to_f32(w_pre[d]);
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const float qv = s_q[r][d];
        a0[r] = fmaf(qv, w0, a0[r]);
        a1[r] = fmaf(qv, w1, a1[r]);
      }
    }
    for (int d = 8; d < MLA_NOPE; ++d) {
      const uint32_t wp = *reinterpret_cast<const uint32_t*>(w_head + (long long)d * MLA_LAT);
      const float w0 = mla_bf16_lo_to_f32(wp);
      const float w1 = mla_bf16_hi_to_f32(wp);
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const float qv = s_q[r][d];
        a0[r] = fmaf(qv, w0, a0[r]);
        a1[r] = fmaf(qv, w1, a1[r]);
      }
    }
    store_pair(0, a0[0], a1[0]);
    store_pair(1, a0[1], a1[1]);
  } else if (rows == 4) {
    float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int d = 0; d < 8; ++d) {
      const float w0 = mla_bf16_lo_to_f32(w_pre[d]);
      const float w1 = mla_bf16_hi_to_f32(w_pre[d]);
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const float qv = s_q[r][d];
        a0[r] = fmaf(qv, w0, a0[r]);
        a1[r] = fmaf(qv, w1, a1[r]);
      }
    }
    for (int d = 8; d < MLA_NOPE; ++d) {
      const uint32_t wp = *reinterpret_cast<const uint32_t*>(w_head + (long long)d * MLA_LAT);
      const float w0 = mla_bf16_lo_to_f32(wp);
      const float w1 = mla_bf16_hi_to_f32(wp);
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const float qv = s_q[r][d];
        a0[r] = fmaf(qv, w0, a0[r]);
        a1[r] = fmaf(qv, w1, a1[r]);
      }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) store_pair(r, a0[r], a1[r]);
  } else if (rows <= 8) {
    float a0[8], a1[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) { a0[r] = 0.0f; a1[r] = 0.0f; }
#pragma unroll
    for (int d = 0; d < 8; ++d) {
      const float w0 = mla_bf16_lo_to_f32(w_pre[d]);
      const float w1 = mla_bf16_hi_to_f32(w_pre[d]);
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        if (r < rows) {
          const float qv = s_q[r][d];
          a0[r] = fmaf(qv, w0, a0[r]);
          a1[r] = fmaf(qv, w1, a1[r]);
        }
      }
    }
    for (int d = 8; d < MLA_NOPE; ++d) {
      const uint32_t wp = *reinterpret_cast<const uint32_t*>(w_head + (long long)d * MLA_LAT);
      const float w0 = mla_bf16_lo_to_f32(wp);
      const float w1 = mla_bf16_hi_to_f32(wp);
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        if (r < rows) {
          const float qv = s_q[r][d];
          a0[r] = fmaf(qv, w0, a0[r]);
          a1[r] = fmaf(qv, w1, a1[r]);
        }
      }
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      if (r < rows) store_pair(r, a0[r], a1[r]);
    }
  } else {
    float a0[16], a1[16];
#pragma unroll
    for (int r = 0; r < 16; ++r) { a0[r] = 0.0f; a1[r] = 0.0f; }
#pragma unroll
    for (int d = 0; d < 8; ++d) {
      const float w0 = mla_bf16_lo_to_f32(w_pre[d]);
      const float w1 = mla_bf16_hi_to_f32(w_pre[d]);
#pragma unroll
      for (int r = 0; r < 16; ++r) {
        if (r < rows) {
          const float qv = s_q[r][d];
          a0[r] = fmaf(qv, w0, a0[r]);
          a1[r] = fmaf(qv, w1, a1[r]);
        }
      }
    }
    for (int d = 8; d < MLA_NOPE; ++d) {
      const uint32_t wp = *reinterpret_cast<const uint32_t*>(w_head + (long long)d * MLA_LAT);
      const float w0 = mla_bf16_lo_to_f32(wp);
      const float w1 = mla_bf16_hi_to_f32(wp);
#pragma unroll
      for (int r = 0; r < 16; ++r) {
        if (r < rows) {
          const float qv = s_q[r][d];
          a0[r] = fmaf(qv, w0, a0[r]);
          a1[r] = fmaf(qv, w1, a1[r]);
        }
      }
    }
#pragma unroll
    for (int r = 0; r < 16; ++r) {
      if (r < rows) store_pair(r, a0[r], a1[r]);
    }
  }
  mla_pdl_launch_dependents();
}

// Bit-exact register-tiled Q absorb (rows >= 17): BM=64, BN=64, BK=16, TM=8, TN=4,
// double-buffered FP32 SMEM with overlapped global loads, exact d=0..127 FMA order, PDL.
// Grid: [32, 8, ceil(rows / 64)], Block: [128, 1, 1]
extern "C" __global__ __launch_bounds__(128, 2) void mla_q_absorb_tiled_v2(
    const bf16* __restrict__ q_proj, // [rows, 32, 192]
    const bf16* __restrict__ kv_b_w, // [32, 256, 512]
    bf16* __restrict__ q_abs,        // [rows, 32, 576]
    int rows) {
  const int h = blockIdx.x;
  const int col0 = blockIdx.y * 64;
  const int r0 = blockIdx.z * 64;
  const int r_cnt = min(64, rows - r0);
  if (h >= MLA_H || col0 >= MLA_LAT || r_cnt <= 0) return;

  const int tid = threadIdx.x; // 0..127
  const int ty = tid >> 4;     // 0..7 (8 rows/thread)
  const int tx = tid & 15;     // 0..15 (4 cols/thread)

  const int wk = tid >> 3;         // 0..15
  const int wn = (tid & 7) << 3;   // 0, 8, ..., 56
  const int qm = tid >> 1;         // 0..63
  const int qk = (tid & 1) << 3;   // 0 or 8

  const bf16* w_base = kv_b_w + (long long)h * (256LL * MLA_LAT) + col0 + wn;
  const bf16* q_row_ptr = q_proj + ((long long)(r0 + qm) * MLA_H + h) * MLA_QK + qk;

  __shared__ float s_q[2][16][68];
  __shared__ float s_w[2][16][64];

  // Preload first W_UK chunk (k0 = 0) before PDL wait
  uint4 w_reg = *reinterpret_cast<const uint4*>(w_base + (long long)wk * MLA_LAT);

  mla_pdl_wait();

  uint4 q_reg = (qm < r_cnt) ? *reinterpret_cast<const uint4*>(q_row_ptr) : make_uint4(0, 0, 0, 0);

  auto store_tile = [&](int buf, uint4 wr, uint4 qr) {
    const uint32_t ww[4] = {wr.x, wr.y, wr.z, wr.w};
    float4* sw4 = reinterpret_cast<float4*>(&s_w[buf][wk][wn]);
    sw4[0] = make_float4(
        mla_bf16_lo_to_f32(ww[0]), mla_bf16_hi_to_f32(ww[0]),
        mla_bf16_lo_to_f32(ww[1]), mla_bf16_hi_to_f32(ww[1]));
    sw4[1] = make_float4(
        mla_bf16_lo_to_f32(ww[2]), mla_bf16_hi_to_f32(ww[2]),
        mla_bf16_lo_to_f32(ww[3]), mla_bf16_hi_to_f32(ww[3]));
    const uint32_t qw[4] = {qr.x, qr.y, qr.z, qr.w};
    s_q[buf][qk + 0][qm] = mla_bf16_lo_to_f32(qw[0]);
    s_q[buf][qk + 1][qm] = mla_bf16_hi_to_f32(qw[0]);
    s_q[buf][qk + 2][qm] = mla_bf16_lo_to_f32(qw[1]);
    s_q[buf][qk + 3][qm] = mla_bf16_hi_to_f32(qw[1]);
    s_q[buf][qk + 4][qm] = mla_bf16_lo_to_f32(qw[2]);
    s_q[buf][qk + 5][qm] = mla_bf16_hi_to_f32(qw[2]);
    s_q[buf][qk + 6][qm] = mla_bf16_lo_to_f32(qw[3]);
    s_q[buf][qk + 7][qm] = mla_bf16_hi_to_f32(qw[3]);
  };

  store_tile(0, w_reg, q_reg);
  __syncthreads();

  float acc[8][4];
#pragma unroll
  for (int mi = 0; mi < 8; ++mi) {
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) acc[mi][ni] = 0.0f;
  }

  for (int kb = 0; kb < 8; ++kb) {
    const int cur = kb & 1;
    if (kb + 1 < 8) {
      const int k_next = (kb + 1) * 16;
      w_reg = *reinterpret_cast<const uint4*>(w_base + (long long)(k_next + wk) * MLA_LAT);
      q_reg = (qm < r_cnt) ? *reinterpret_cast<const uint4*>(q_row_ptr + k_next) : make_uint4(0, 0, 0, 0);
    }

#pragma unroll
    for (int k = 0; k < 16; ++k) {
      const float4 q0 = *reinterpret_cast<const float4*>(&s_q[cur][k][ty * 8 + 0]);
      const float4 q1 = *reinterpret_cast<const float4*>(&s_q[cur][k][ty * 8 + 4]);
      const float4 wf = *reinterpret_cast<const float4*>(&s_w[cur][k][tx * 4]);
      const float qv[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
      for (int mi = 0; mi < 8; ++mi) {
        acc[mi][0] = fmaf(qv[mi], wf.x, acc[mi][0]);
        acc[mi][1] = fmaf(qv[mi], wf.y, acc[mi][1]);
        acc[mi][2] = fmaf(qv[mi], wf.z, acc[mi][2]);
        acc[mi][3] = fmaf(qv[mi], wf.w, acc[mi][3]);
      }
    }

    if (kb + 1 < 8) {
      store_tile((kb + 1) & 1, w_reg, q_reg);
      __syncthreads();
    }
  }

#pragma unroll
  for (int mi = 0; mi < 8; ++mi) {
    const int m = ty * 8 + mi;
    if (m < r_cnt) {
      __nv_bfloat162 b0 = __floats2bfloat162_rn(acc[mi][0], acc[mi][1]);
      __nv_bfloat162 b1 = __floats2bfloat162_rn(acc[mi][2], acc[mi][3]);
      uint2 out4 = make_uint2(*reinterpret_cast<const uint32_t*>(&b0),
                              *reinterpret_cast<const uint32_t*>(&b1));
      *reinterpret_cast<uint2*>(
          q_abs + ((long long)(r0 + m) * MLA_H + h) * MLA_KVDIM + col0 + tx * 4) = out4;
    }
  }
  mla_pdl_launch_dependents();
}

// Bit-exact small-batch V up-projection + sigmoid gate (rows <= 16):
// loads W_UV once before PDL wait, stages o_lat in bank-conflict-free split SMEM,
// precomputes sigmoid(g) once per row, exact 16-elem lane sum + warp_sum order.
// Grid: [32, 16, 1], Block: [256, 1, 1]
extern "C" __global__ void mla_v_up_gate_small_v2(
    const bf16* __restrict__ o_lat,  // [rows, 32, 512]
    const bf16* __restrict__ kv_b_w, // [32, 256, 512]
    const bf16* __restrict__ g_raw,  // [rows, 32]
    bf16* __restrict__ out,          // [rows, 32, 128]
    int rows) {
  const int h = blockIdx.x;
  const int dv_tile = blockIdx.y; // 0..15
  if (h >= MLA_H || dv_tile >= 16 || rows <= 0) return;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5; // 0..7
  const int dv = dv_tile * 8 + wid;
  const int k0 = lane * 16;

  // Preload W_UV before PDL wait (hides HBM load behind mla_attn_reduce)
  const bf16* w_row = kv_b_w + ((long long)h * 256LL + (MLA_NOPE + dv)) * MLA_LAT + k0;
  const uint4 w0 = *reinterpret_cast<const uint4*>(w_row);
  const uint4 w1 = *reinterpret_cast<const uint4*>(w_row + 8);
  const uint32_t ww[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
  float wf[16];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    wf[2 * i + 0] = mla_bf16_lo_to_f32(ww[i]);
    wf[2 * i + 1] = mla_bf16_hi_to_f32(ww[i]);
  }

  mla_pdl_wait();

  __shared__ uint4 s_olat0[16][32];
  __shared__ uint4 s_olat1[16][32];
  __shared__ float s_gate[16];

  if (tid < rows) {
    const float g = __bfloat162float(g_raw[(long long)tid * MLA_H + h]);
    s_gate[tid] = 1.0f / (1.0f + expf(-g));
  }
  const int total_u4 = rows * 64; // 512 bf16 = 64 uint4 per row
  for (int idx = tid; idx < total_u4; idx += 256) {
    const int rr = idx >> 6;
    const int c = idx & 63;
    const uint4 v = *reinterpret_cast<const uint4*>(
        o_lat + ((long long)rr * MLA_H + h) * MLA_LAT + c * 8);
    if ((c & 1) == 0) {
      s_olat0[rr][c >> 1] = v;
    } else {
      s_olat1[rr][c >> 1] = v;
    }
  }
  __syncthreads();

  for (int r = 0; r < rows; ++r) {
    const uint4 a0 = s_olat0[r][lane];
    const uint4 a1 = s_olat1[r][lane];
    const uint32_t aw[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      dot = fmaf(wf[2 * i + 0], mla_bf16_lo_to_f32(aw[i]), dot);
      dot = fmaf(wf[2 * i + 1], mla_bf16_hi_to_f32(aw[i]), dot);
    }
    dot = warp_sum(dot);
    if (lane == 0) {
      out[((long long)r * MLA_H + h) * MLA_V + dv] = __float2bfloat16_rn(dot * s_gate[r]);
    }
  }
  mla_pdl_launch_dependents();
}

// Bit-exact tiled prefill V up-projection + sigmoid gate (rows >= 17):
// BM=32 rows x BN=64 dv/CTA, bank-conflict-free split SMEM for o_lat (32 KB),
// 4 dv rows/warp with batched warp_sum and exact 16-elem lane sum order, PDL.
// Grid: [32, 2, ceil(rows / 32)], Block: [256, 1, 1]
extern "C" __global__ __launch_bounds__(256, 2) void mla_v_up_gate_prefill_v2(
    const bf16* __restrict__ o_lat,  // [rows, 32, 512]
    const bf16* __restrict__ kv_b_w, // [32, 256, 512]
    const bf16* __restrict__ g_raw,  // [rows, 32]
    bf16* __restrict__ out,          // [rows, 32, 128]
    int rows) {
  const int h = blockIdx.x;
  const int dv_blk = blockIdx.y; // 0..1 (64 dv rows each)
  const int r0 = blockIdx.z * 32;
  const int r_cnt = min(32, rows - r0);
  if (h >= MLA_H || dv_blk >= 2 || r_cnt <= 0) return;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5; // 0..7
  const int k0 = lane * 16;
  const int dv_warp = dv_blk * 64 + wid * 8;
  const bf16* w_head = kv_b_w + (long long)h * (256LL * MLA_LAT);

  auto load_4_w = [&](int dv_start, float wf[4][16]) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const bf16* wr = w_head + (long long)(MLA_NOPE + dv_start + j) * MLA_LAT + k0;
      const uint4 w0 = *reinterpret_cast<const uint4*>(wr);
      const uint4 w1 = *reinterpret_cast<const uint4*>(wr + 8);
      const uint32_t ww[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        wf[j][2 * i + 0] = mla_bf16_lo_to_f32(ww[i]);
        wf[j][2 * i + 1] = mla_bf16_hi_to_f32(ww[i]);
      }
    }
  };

  // Preload first 4 dv weight rows before PDL wait
  float wf[4][16];
  load_4_w(dv_warp, wf);

  mla_pdl_wait();

  __shared__ uint4 s_olat0[32][32];
  __shared__ uint4 s_olat1[32][32];
  __shared__ float s_gate[32];

  if (tid < r_cnt) {
    const float g = __bfloat162float(g_raw[(long long)(r0 + tid) * MLA_H + h]);
    s_gate[tid] = 1.0f / (1.0f + expf(-g));
  }
  const int total_u4 = r_cnt * 64;
  for (int idx = tid; idx < total_u4; idx += 256) {
    const int rr = idx >> 6;
    const int c = idx & 63;
    const uint4 v = *reinterpret_cast<const uint4*>(
        o_lat + ((long long)(r0 + rr) * MLA_H + h) * MLA_LAT + c * 8);
    if ((c & 1) == 0) {
      s_olat0[rr][c >> 1] = v;
    } else {
      s_olat1[rr][c >> 1] = v;
    }
  }
  __syncthreads();

#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    if (pass == 1) load_4_w(dv_warp + 4, wf);
    const int dv_start = dv_warp + pass * 4;
    for (int b = 0; b < r_cnt; ++b) {
      const uint4 a0 = s_olat0[b][lane];
      const uint4 a1 = s_olat1[b][lane];
      const uint32_t aw[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
      float af[16];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        af[2 * i + 0] = mla_bf16_lo_to_f32(aw[i]);
        af[2 * i + 1] = mla_bf16_hi_to_f32(aw[i]);
      }
      float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const float a = af[i];
        d0 = fmaf(wf[0][i], a, d0);
        d1 = fmaf(wf[1][i], a, d1);
        d2 = fmaf(wf[2][i], a, d2);
        d3 = fmaf(wf[3][i], a, d3);
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        d0 += __shfl_down_sync(0xffffffffu, d0, o);
        d1 += __shfl_down_sync(0xffffffffu, d1, o);
        d2 += __shfl_down_sync(0xffffffffu, d2, o);
        d3 += __shfl_down_sync(0xffffffffu, d3, o);
      }
      if (lane == 0) {
        const float gate = s_gate[b];
        __nv_bfloat162 b0 = __floats2bfloat162_rn(d0 * gate, d1 * gate);
        __nv_bfloat162 b1 = __floats2bfloat162_rn(d2 * gate, d3 * gate);
        uint2 out4 = make_uint2(*reinterpret_cast<const uint32_t*>(&b0),
                                *reinterpret_cast<const uint32_t*>(&b1));
        *reinterpret_cast<uint2*>(
            out + ((long long)(r0 + b) * MLA_H + h) * MLA_V + dv_start) = out4;
      }
    }
  }
  mla_pdl_launch_dependents();
}

// ============================================================================
// 7. Bit-exact 3-Way Pipelined MLA Prefill v3 & Split-KV v3 (SM121):
//    - 2-token register ping-pong (zero SMEM reload in PV).
//    - 1-MUFU.EX2 half-lane expf + 2 SHFL.IDX broadcast (bit-identical via
//      commutative IEEE-754 XOR-butterfly reduction).
//    - Interleaves 4 SHFL.BFLY stages + 4 PV chunks + spaced LDS.128(t+1)
//      prefetch with fixed scoreboard ordering (d+=s before LDS).
//    - L1 cache prefetch (prefetch.global.L1 / CCTL.E.PF1) of page p+1 at t=13.
//    - Fast 1-EX2 epilogue for token t=15.
// ============================================================================

__device__ __forceinline__ float4 mla_lds_f4_vol(const float4* ptr) {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
  float4 v;
  asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "r"(addr));
  return v;
}

__device__ __forceinline__ void mla_prefetch_l1(const void* ptr) {
  asm volatile("prefetch.global.L1 [%0];" :: "l"(ptr));
}

__device__ __forceinline__ void mla_prefetch_page_l1_w8(
    const char* __restrict__ pbase, int t_hi, int wid, int lane) {
  if (lane < 12) {
    const int tw = (lane >= 6) ? 1 : 0;
    const int ln = (lane >= 6) ? (lane - 6) : lane;
    const int tok = wid + tw * 8;
    if (tok < t_hi) {
      mla_prefetch_l1(pbase + (long long)tok * MLA_SLOT_BYTES + ln * 128);
    }
  }
}

__device__ __forceinline__ void mla_prefetch_page_l1_range_w8(
    const char* __restrict__ pbase, int t_lo, int t_hi, int wid, int lane) {
  if (lane < 12) {
    const int tw = (lane >= 6) ? 1 : 0;
    const int ln = (lane >= 6) ? (lane - 6) : lane;
    const int tok = wid + tw * 8;
    if (tok >= t_lo && tok < t_hi) {
      mla_prefetch_l1(pbase + (long long)tok * MLA_SLOT_BYTES + ln * 128);
    }
  }
}

__device__ __forceinline__ void mla_load_f32_page_range_w8(
    float4 s_lat[MLA_PAGE][8][16],
    float4 s_rope[MLA_PAGE][16],
    const char* __restrict__ pbase,
    int t_lo,
    int t_hi,
    int wid,
    int lane) {
  const int k = lane & 15;
  const int half = lane >> 4;
#pragma unroll
  for (int tw = 0; tw < 2; ++tw) {
    const int tok = wid + tw * 8;
    if (tok >= t_lo && tok < t_hi) {
      const char* tslot = pbase + (long long)tok * MLA_SLOT_BYTES;
      const uint8_t* gp = reinterpret_cast<const uint8_t*>(tslot) + lane;
      const float4 sc = *reinterpret_cast<const float4*>(tslot + 640);
      s_lat[tok][half * 4 + 0][k] = mla_fp8x4_scale_to_f4(gp[0],   gp[32],  gp[64],  gp[96],  sc.x);
      s_lat[tok][half * 4 + 1][k] = mla_fp8x4_scale_to_f4(gp[128], gp[160], gp[192], gp[224], sc.y);
      s_lat[tok][half * 4 + 2][k] = mla_fp8x4_scale_to_f4(gp[256], gp[288], gp[320], gp[352], sc.z);
      s_lat[tok][half * 4 + 3][k] = mla_fp8x4_scale_to_f4(gp[384], gp[416], gp[448], gp[480], sc.w);
      const bf16* k_rp = reinterpret_cast<const bf16*>(tslot + 512);
      const float r0 = __bfloat162float(k_rp[lane]);
      const float r1 = __bfloat162float(k_rp[32 + lane]);
      const float r2 = __shfl_down_sync(0xffffffffu, r0, 16);
      const float r3 = __shfl_down_sync(0xffffffffu, r1, 16);
      if (half == 0) s_rope[tok][k] = make_float4(r0, r1, r2, r3);
    }
  }
}

struct MlaSplitV3F32Smem {
  MlaHW16F32Page pg[2];
  int meta[6];
};

// Bit-exact Prefill MLA attention v3 (Grid: [T, 1, 1], Block: [256, 1, 1], Dynamic SMEM: 73728 B)
extern "C" __global__ __launch_bounds__(256, 1) void mla_attn_fp8_prefill_v3(
    const bf16* __restrict__ q_abs,          // [T, 32, 576]
    const void* __restrict__ kv_cache,
    const int* __restrict__ block_table,     // [seqs, max_blocks] (seq 0)
    const long long* __restrict__ positions, // [T]
    bf16* __restrict__ o_lat,                // [T, 32, 512]
    int T,
    int mla_idx,
    int max_blocks) {
  const int row = (T - 1) - (int)blockIdx.x;
  if (row < 0 || row >= T) return;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int k = lane & 15;
  const int sw = lane >> 4;
  const int h0 = wid * 4 + sw * 2;
  const int h1 = h0 + 1;
  const int kv_len = static_cast<int>(positions[row]) + 1;

  float oa0[16], ob0[16], oa1[16], ob1[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    oa0[i] = 0.0f; ob0[i] = 0.0f;
    oa1[i] = 0.0f; ob1[i] = 0.0f;
  }
  float m0 = -__builtin_inff(), l0 = 0.0f;
  float m1 = -__builtin_inff(), l1 = 0.0f;

  if (kv_len > 0) {
    float qa0[16], qb0[16], qa1[16], qb1[16];
    const bf16* qp0 = q_abs + ((long long)row * MLA_H + h0) * MLA_KVDIM;
    const bf16* qp1 = q_abs + ((long long)row * MLA_H + h1) * MLA_KVDIM;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      qa0[i] = __bfloat162float(qp0[i * 32 + k]);
      qb0[i] = __bfloat162float(qp0[i * 32 + k + 16]);
      qa1[i] = __bfloat162float(qp1[i * 32 + k]);
      qb1[i] = __bfloat162float(qp1[i * 32 + k + 16]);
    }
    const float q0ar0 = __bfloat162float(qp0[512 + k]);
    const float q0ar1 = __bfloat162float(qp0[544 + k]);
    const float q0br0 = __bfloat162float(qp0[512 + k + 16]);
    const float q0br1 = __bfloat162float(qp0[544 + k + 16]);
    const float q1ar0 = __bfloat162float(qp1[512 + k]);
    const float q1ar1 = __bfloat162float(qp1[544 + k]);
    const float q1br0 = __bfloat162float(qp1[512 + k + 16]);
    const float q1br1 = __bfloat162float(qp1[544 + k + 16]);

    auto qk_regs = [&](const float4& na0, const float4& na1, const float4& na2, const float4& na3,
                       const float4& nb0, const float4& nb1, const float4& nb2, const float4& nb3,
                       const float4& kr, float& out0, float& out1) {
      float da0 = 0.0f, db0 = 0.0f, da1 = 0.0f, db1 = 0.0f;
      da0 = fmaf(qa0[0],  na0.x, da0); da1 = fmaf(qa1[0],  na0.x, da1); db0 = fmaf(qb0[0],  nb0.x, db0); db1 = fmaf(qb1[0],  nb0.x, db1);
      da0 = fmaf(qa0[1],  na0.y, da0); da1 = fmaf(qa1[1],  na0.y, da1); db0 = fmaf(qb0[1],  nb0.y, db0); db1 = fmaf(qb1[1],  nb0.y, db1);
      da0 = fmaf(qa0[2],  na0.z, da0); da1 = fmaf(qa1[2],  na0.z, da1); db0 = fmaf(qb0[2],  nb0.z, db0); db1 = fmaf(qb1[2],  nb0.z, db1);
      da0 = fmaf(qa0[3],  na0.w, da0); da1 = fmaf(qa1[3],  na0.w, da1); db0 = fmaf(qb0[3],  nb0.w, db0); db1 = fmaf(qb1[3],  nb0.w, db1);
      da0 = fmaf(qa0[4],  na1.x, da0); da1 = fmaf(qa1[4],  na1.x, da1); db0 = fmaf(qb0[4],  nb1.x, db0); db1 = fmaf(qb1[4],  nb1.x, db1);
      da0 = fmaf(qa0[5],  na1.y, da0); da1 = fmaf(qa1[5],  na1.y, da1); db0 = fmaf(qb0[5],  nb1.y, db0); db1 = fmaf(qb1[5],  nb1.y, db1);
      da0 = fmaf(qa0[6],  na1.z, da0); da1 = fmaf(qa1[6],  na1.z, da1); db0 = fmaf(qb0[6],  nb1.z, db0); db1 = fmaf(qb1[6],  nb1.z, db1);
      da0 = fmaf(qa0[7],  na1.w, da0); da1 = fmaf(qa1[7],  na1.w, da1); db0 = fmaf(qb0[7],  nb1.w, db0); db1 = fmaf(qb1[7],  nb1.w, db1);
      da0 = fmaf(qa0[8],  na2.x, da0); da1 = fmaf(qa1[8],  na2.x, da1); db0 = fmaf(qb0[8],  nb2.x, db0); db1 = fmaf(qb1[8],  nb2.x, db1);
      da0 = fmaf(qa0[9],  na2.y, da0); da1 = fmaf(qa1[9],  na2.y, da1); db0 = fmaf(qb0[9],  nb2.y, db0); db1 = fmaf(qb1[9],  nb2.y, db1);
      da0 = fmaf(qa0[10], na2.z, da0); da1 = fmaf(qa1[10], na2.z, da1); db0 = fmaf(qb0[10], nb2.z, db0); db1 = fmaf(qb1[10], nb2.z, db1);
      da0 = fmaf(qa0[11], na2.w, da0); da1 = fmaf(qa1[11], na2.w, da1); db0 = fmaf(qb0[11], nb2.w, db0); db1 = fmaf(qb1[11], nb2.w, db1);
      da0 = fmaf(qa0[12], na3.x, da0); da1 = fmaf(qa1[12], na3.x, da1); db0 = fmaf(qb0[12], nb3.x, db0); db1 = fmaf(qb1[12], nb3.x, db1);
      da0 = fmaf(qa0[13], na3.y, da0); da1 = fmaf(qa1[13], na3.y, da1); db0 = fmaf(qb0[13], nb3.y, db0); db1 = fmaf(qb1[13], nb3.y, db1);
      da0 = fmaf(qa0[14], na3.z, da0); da1 = fmaf(qa1[14], na3.z, da1); db0 = fmaf(qb0[14], nb3.z, db0); db1 = fmaf(qb1[14], nb3.z, db1);
      da0 = fmaf(qa0[15], na3.w, da0); da1 = fmaf(qa1[15], na3.w, da1); db0 = fmaf(qb0[15], nb3.w, db0); db1 = fmaf(qb1[15], nb3.w, db1);
      da0 = fmaf(q0ar0, kr.x, fmaf(q0ar1, kr.y, da0));
      db0 = fmaf(q0br0, kr.z, fmaf(q0br1, kr.w, db0));
      da1 = fmaf(q1ar0, kr.x, fmaf(q1ar1, kr.y, da1));
      db1 = fmaf(q1br0, kr.z, fmaf(q1br1, kr.w, db1));
      out0 = da0 + db0;
      out1 = da1 + db1;
    };

    auto step_3way = [&](const MlaHW16F32Page& pg, int t_next, bool do_prefetch,
                         float4& pa0, float4& pa1, float4& pa2, float4& pa3,
                         float4& pb0, float4& pb1, float4& pb2, float4& pb3,
                         const float4& na0, const float4& na1, const float4& na2, const float4& na3,
                         const float4& nb0, const float4& nb1, const float4& nb2, const float4& nb3,
                         float4& kr, float& dot0_prev, float& dot1_prev) {
      const bool fast = (m0 >= dot0_prev && m1 >= dot1_prev && m0 > -__builtin_inff() && m1 > -__builtin_inff());
      if (__all_sync(0xffffffffu, fast)) {
        const float e_val = expf((k < 8) ? (dot0_prev - m0) : (dot1_prev - m1));
        float d0, d1;
        qk_regs(na0, na1, na2, na3, nb0, nb1, nb2, nb3, kr, d0, d1);
        const float pv0 = __shfl_sync(0xffffffffu, e_val, (sw << 4) + 0);
        const float pv1 = __shfl_sync(0xffffffffu, e_val, (sw << 4) + 8);
        l0 += pv0;
        l1 += pv1;

        float s0 = __shfl_xor_sync(0xffffffffu, d0, 8), s1 = __shfl_xor_sync(0xffffffffu, d1, 8);
        oa0[0] = fmaf(pv0, pa0.x, oa0[0]); oa1[0] = fmaf(pv1, pa0.x, oa1[0]); ob0[0] = fmaf(pv0, pb0.x, ob0[0]); ob1[0] = fmaf(pv1, pb0.x, ob1[0]);
        oa0[1] = fmaf(pv0, pa0.y, oa0[1]); oa1[1] = fmaf(pv1, pa0.y, oa1[1]); ob0[1] = fmaf(pv0, pb0.y, ob0[1]); ob1[1] = fmaf(pv1, pb0.y, ob1[1]);
        oa0[2] = fmaf(pv0, pa0.z, oa0[2]); oa1[2] = fmaf(pv1, pa0.z, oa1[2]); ob0[2] = fmaf(pv0, pb0.z, ob0[2]); ob1[2] = fmaf(pv1, pb0.z, ob1[2]);
        oa0[3] = fmaf(pv0, pa0.w, oa0[3]); oa1[3] = fmaf(pv1, pa0.w, oa1[3]); ob0[3] = fmaf(pv0, pb0.w, ob0[3]); ob1[3] = fmaf(pv1, pb0.w, ob1[3]);
        d0 += s0; d1 += s1;
        s0 = __shfl_xor_sync(0xffffffffu, d0, 4); s1 = __shfl_xor_sync(0xffffffffu, d1, 4);
        if (do_prefetch) { pa0 = mla_lds_f4_vol(&pg.lat[t_next][0][k]); pb0 = mla_lds_f4_vol(&pg.lat[t_next][4][k]); }

        oa0[4] = fmaf(pv0, pa1.x, oa0[4]); oa1[4] = fmaf(pv1, pa1.x, oa1[4]); ob0[4] = fmaf(pv0, pb1.x, ob0[4]); ob1[4] = fmaf(pv1, pb1.x, ob1[4]);
        oa0[5] = fmaf(pv0, pa1.y, oa0[5]); oa1[5] = fmaf(pv1, pa1.y, oa1[5]); ob0[5] = fmaf(pv0, pb1.y, ob0[5]); ob1[5] = fmaf(pv1, pb1.y, ob1[5]);
        oa0[6] = fmaf(pv0, pa1.z, oa0[6]); oa1[6] = fmaf(pv1, pa1.z, oa1[6]); ob0[6] = fmaf(pv0, pb1.z, ob0[6]); ob1[6] = fmaf(pv1, pb1.z, ob1[6]);
        oa0[7] = fmaf(pv0, pa1.w, oa0[7]); oa1[7] = fmaf(pv1, pa1.w, oa1[7]); ob0[7] = fmaf(pv0, pb1.w, ob0[7]); ob1[7] = fmaf(pv1, pb1.w, ob1[7]);
        d0 += s0; d1 += s1;
        s0 = __shfl_xor_sync(0xffffffffu, d0, 2); s1 = __shfl_xor_sync(0xffffffffu, d1, 2);
        if (do_prefetch) { pa1 = mla_lds_f4_vol(&pg.lat[t_next][1][k]); pb1 = mla_lds_f4_vol(&pg.lat[t_next][5][k]); }

        oa0[8]  = fmaf(pv0, pa2.x, oa0[8]);  oa1[8]  = fmaf(pv1, pa2.x, oa1[8]);  ob0[8]  = fmaf(pv0, pb2.x, ob0[8]);  ob1[8]  = fmaf(pv1, pb2.x, ob1[8]);
        oa0[9]  = fmaf(pv0, pa2.y, oa0[9]);  oa1[9]  = fmaf(pv1, pa2.y, oa1[9]);  ob0[9]  = fmaf(pv0, pb2.y, ob0[9]);  ob1[9]  = fmaf(pv1, pb2.y, ob1[9]);
        oa0[10] = fmaf(pv0, pa2.z, oa0[10]); oa1[10] = fmaf(pv1, pa2.z, oa1[10]); ob0[10] = fmaf(pv0, pb2.z, ob0[10]); ob1[10] = fmaf(pv1, pb2.z, ob1[10]);
        oa0[11] = fmaf(pv0, pa2.w, oa0[11]); oa1[11] = fmaf(pv1, pa2.w, oa1[11]); ob0[11] = fmaf(pv0, pb2.w, ob0[11]); ob1[11] = fmaf(pv1, pb2.w, ob1[11]);
        d0 += s0; d1 += s1;
        s0 = __shfl_xor_sync(0xffffffffu, d0, 1); s1 = __shfl_xor_sync(0xffffffffu, d1, 1);
        if (do_prefetch) { pa2 = mla_lds_f4_vol(&pg.lat[t_next][2][k]); pb2 = mla_lds_f4_vol(&pg.lat[t_next][6][k]); }

        oa0[12] = fmaf(pv0, pa3.x, oa0[12]); oa1[12] = fmaf(pv1, pa3.x, oa1[12]); ob0[12] = fmaf(pv0, pb3.x, ob0[12]); ob1[12] = fmaf(pv1, pb3.x, ob1[12]);
        oa0[13] = fmaf(pv0, pa3.y, oa0[13]); oa1[13] = fmaf(pv1, pa3.y, oa1[13]); ob0[13] = fmaf(pv0, pb3.y, ob0[13]); ob1[13] = fmaf(pv1, pb3.y, ob1[13]);
        oa0[14] = fmaf(pv0, pa3.z, oa0[14]); oa1[14] = fmaf(pv1, pa3.z, oa1[14]); ob0[14] = fmaf(pv0, pb3.z, ob0[14]); ob1[14] = fmaf(pv1, pb3.z, ob1[14]);
        oa0[15] = fmaf(pv0, pa3.w, oa0[15]); oa1[15] = fmaf(pv1, pa3.w, oa1[15]); ob0[15] = fmaf(pv0, pb3.w, ob0[15]); ob1[15] = fmaf(pv1, pb3.w, ob1[15]);
        dot0_prev = (d0 + s0) * MLA_SCALE;
        dot1_prev = (d1 + s1) * MLA_SCALE;
        if (do_prefetch) {
          pa3 = mla_lds_f4_vol(&pg.lat[t_next][3][k]);
          pb3 = mla_lds_f4_vol(&pg.lat[t_next][7][k]);
          kr  = mla_lds_f4_vol(&pg.rope[t_next][k]);
        }
      } else {
        mla_hw16_f32_slow_update(pa0, pa1, pa2, pa3, pb0, pb1, pb2, pb3, dot0_prev, oa0, ob0, m0, l0);
        mla_hw16_f32_slow_update(pa0, pa1, pa2, pa3, pb0, pb1, pb2, pb3, dot1_prev, oa1, ob1, m1, l1);
        qk_regs(na0, na1, na2, na3, nb0, nb1, nb2, nb3, kr, dot0_prev, dot1_prev);
        subwarp16_sum_xor2(dot0_prev, dot1_prev);
        dot0_prev *= MLA_SCALE;
        dot1_prev *= MLA_SCALE;
        if (do_prefetch) {
          pa0 = pg.lat[t_next][0][k]; pb0 = pg.lat[t_next][4][k];
          pa1 = pg.lat[t_next][1][k]; pb1 = pg.lat[t_next][5][k];
          pa2 = pg.lat[t_next][2][k]; pb2 = pg.lat[t_next][6][k];
          pa3 = pg.lat[t_next][3][k]; pb3 = pg.lat[t_next][7][k];
          kr  = pg.rope[t_next][k];
        }
      }
    };

    auto epilogue_fast_or_slow = [&](const float4& a0, const float4& a1, const float4& a2, const float4& a3,
                                     const float4& b0, const float4& b1, const float4& b2, const float4& b3,
                                     float dot0, float dot1) {
      const bool fast = (m0 >= dot0 && m1 >= dot1 && m0 > -__builtin_inff() && m1 > -__builtin_inff());
      if (__all_sync(0xffffffffu, fast)) {
        const float e_val = expf((k < 8) ? (dot0 - m0) : (dot1 - m1));
        const float pv0 = __shfl_sync(0xffffffffu, e_val, (sw << 4) + 0);
        const float pv1 = __shfl_sync(0xffffffffu, e_val, (sw << 4) + 8);
        l0 += pv0;
        l1 += pv1;
        oa0[0]  = fmaf(pv0, a0.x, oa0[0]);  oa1[0]  = fmaf(pv1, a0.x, oa1[0]);  ob0[0]  = fmaf(pv0, b0.x, ob0[0]);  ob1[0]  = fmaf(pv1, b0.x, ob1[0]);
        oa0[1]  = fmaf(pv0, a0.y, oa0[1]);  oa1[1]  = fmaf(pv1, a0.y, oa1[1]);  ob0[1]  = fmaf(pv0, b0.y, ob0[1]);  ob1[1]  = fmaf(pv1, b0.y, ob1[1]);
        oa0[2]  = fmaf(pv0, a0.z, oa0[2]);  oa1[2]  = fmaf(pv1, a0.z, oa1[2]);  ob0[2]  = fmaf(pv0, b0.z, ob0[2]);  ob1[2]  = fmaf(pv1, b0.z, ob1[2]);
        oa0[3]  = fmaf(pv0, a0.w, oa0[3]);  oa1[3]  = fmaf(pv1, a0.w, oa1[3]);  ob0[3]  = fmaf(pv0, b0.w, ob0[3]);  ob1[3]  = fmaf(pv1, b0.w, ob1[3]);
        oa0[4]  = fmaf(pv0, a1.x, oa0[4]);  oa1[4]  = fmaf(pv1, a1.x, oa1[4]);  ob0[4]  = fmaf(pv0, b1.x, ob0[4]);  ob1[4]  = fmaf(pv1, b1.x, ob1[4]);
        oa0[5]  = fmaf(pv0, a1.y, oa0[5]);  oa1[5]  = fmaf(pv1, a1.y, oa1[5]);  ob0[5]  = fmaf(pv0, b1.y, ob0[5]);  ob1[5]  = fmaf(pv1, b1.y, ob1[5]);
        oa0[6]  = fmaf(pv0, a1.z, oa0[6]);  oa1[6]  = fmaf(pv1, a1.z, oa1[6]);  ob0[6]  = fmaf(pv0, b1.z, ob0[6]);  ob1[6]  = fmaf(pv1, b1.z, ob1[6]);
        oa0[7]  = fmaf(pv0, a1.w, oa0[7]);  oa1[7]  = fmaf(pv1, a1.w, oa1[7]);  ob0[7]  = fmaf(pv0, b1.w, ob0[7]);  ob1[7]  = fmaf(pv1, b1.w, ob1[7]);
        oa0[8]  = fmaf(pv0, a2.x, oa0[8]);  oa1[8]  = fmaf(pv1, a2.x, oa1[8]);  ob0[8]  = fmaf(pv0, b2.x, ob0[8]);  ob1[8]  = fmaf(pv1, b2.x, ob1[8]);
        oa0[9]  = fmaf(pv0, a2.y, oa0[9]);  oa1[9]  = fmaf(pv1, a2.y, oa1[9]);  ob0[9]  = fmaf(pv0, b2.y, ob0[9]);  ob1[9]  = fmaf(pv1, b2.y, ob1[9]);
        oa0[10] = fmaf(pv0, a2.z, oa0[10]); oa1[10] = fmaf(pv1, a2.z, oa1[10]); ob0[10] = fmaf(pv0, b2.z, ob0[10]); ob1[10] = fmaf(pv1, b2.z, ob1[10]);
        oa0[11] = fmaf(pv0, a2.w, oa0[11]); oa1[11] = fmaf(pv1, a2.w, oa1[11]); ob0[11] = fmaf(pv0, b2.w, ob0[11]); ob1[11] = fmaf(pv1, b2.w, ob1[11]);
        oa0[12] = fmaf(pv0, a3.x, oa0[12]); oa1[12] = fmaf(pv1, a3.x, oa1[12]); ob0[12] = fmaf(pv0, b3.x, ob0[12]); ob1[12] = fmaf(pv1, b3.x, ob1[12]);
        oa0[13] = fmaf(pv0, a3.y, oa0[13]); oa1[13] = fmaf(pv1, a3.y, oa1[13]); ob0[13] = fmaf(pv0, b3.y, ob0[13]); ob1[13] = fmaf(pv1, b3.y, ob1[13]);
        oa0[14] = fmaf(pv0, a3.z, oa0[14]); oa1[14] = fmaf(pv1, a3.z, oa1[14]); ob0[14] = fmaf(pv0, b3.z, ob0[14]); ob1[14] = fmaf(pv1, b3.z, ob1[14]);
        oa0[15] = fmaf(pv0, a3.w, oa0[15]); oa1[15] = fmaf(pv1, a3.w, oa1[15]); ob0[15] = fmaf(pv0, b3.w, ob0[15]); ob1[15] = fmaf(pv1, b3.w, ob1[15]);
      } else {
        mla_hw16_f32_slow_update(a0, a1, a2, a3, b0, b1, b2, b3, dot0, oa0, ob0, m0, l0);
        mla_hw16_f32_slow_update(a0, a1, a2, a3, b0, b1, b2, b3, dot1, oa1, ob1, m1, l1);
      }
    };

    extern __shared__ char mla_v3_smem[];
    MlaHW16F32Page* pg = reinterpret_cast<MlaHW16F32Page*>(mla_v3_smem);
    const int p_last = (kv_len - 1) >> 4;
    mla_load_f32_page_w8(
        pg[0].lat, pg[0].rope,
        mla_page_ptr(kv_cache, block_table[0], mla_idx),
        min(MLA_PAGE, kv_len), wid, lane);
    __syncthreads();

    for (int p = 0; p <= p_last; ++p) {
      const int cur = p & 1;
      const int t_hi = min(MLA_PAGE, kv_len - (p << 4));
      const int nxt_t_hi = (p + 1 <= p_last) ? min(MLA_PAGE, kv_len - ((p + 1) << 4)) : 0;
      if (t_hi == MLA_PAGE) {
        const char* nxt_pbase = (p + 1 <= p_last) ? mla_page_ptr(kv_cache, block_table[p + 1], mla_idx) : nullptr;
        float4 aa0 = pg[cur].lat[0][0][k], ab0 = pg[cur].lat[0][4][k];
        float4 aa1 = pg[cur].lat[0][1][k], ab1 = pg[cur].lat[0][5][k];
        float4 aa2 = pg[cur].lat[0][2][k], ab2 = pg[cur].lat[0][6][k];
        float4 aa3 = pg[cur].lat[0][3][k], ab3 = pg[cur].lat[0][7][k];
        float4 kr  = pg[cur].rope[0][k];
        float dot0_prev, dot1_prev;
        qk_regs(aa0, aa1, aa2, aa3, ab0, ab1, ab2, ab3, kr, dot0_prev, dot1_prev);
        float4 ba0 = pg[cur].lat[1][0][k], bb0 = pg[cur].lat[1][4][k];
        float4 ba1 = pg[cur].lat[1][1][k], bb1 = pg[cur].lat[1][5][k];
        float4 ba2 = pg[cur].lat[1][2][k], bb2 = pg[cur].lat[1][6][k];
        float4 ba3 = pg[cur].lat[1][3][k], bb3 = pg[cur].lat[1][7][k];
        kr = pg[cur].rope[1][k];
        subwarp16_sum_xor2(dot0_prev, dot1_prev);
        dot0_prev *= MLA_SCALE;
        dot1_prev *= MLA_SCALE;

        for (int t = 1; t < 13; t += 2) {
          step_3way(pg[cur], t + 1, true, aa0, aa1, aa2, aa3, ab0, ab1, ab2, ab3,
                                          ba0, ba1, ba2, ba3, bb0, bb1, bb2, bb3, kr, dot0_prev, dot1_prev);
          step_3way(pg[cur], t + 2, true, ba0, ba1, ba2, ba3, bb0, bb1, bb2, bb3,
                                          aa0, aa1, aa2, aa3, ab0, ab1, ab2, ab3, kr, dot0_prev, dot1_prev);
        }
        if (nxt_pbase) {
          mla_prefetch_page_l1_w8(nxt_pbase, nxt_t_hi, wid, lane);
        }
        step_3way(pg[cur], 14, true,  aa0, aa1, aa2, aa3, ab0, ab1, ab2, ab3,
                                      ba0, ba1, ba2, ba3, bb0, bb1, bb2, bb3, kr, dot0_prev, dot1_prev);
        step_3way(pg[cur], 15, true,  ba0, ba1, ba2, ba3, bb0, bb1, bb2, bb3,
                                      aa0, aa1, aa2, aa3, ab0, ab1, ab2, ab3, kr, dot0_prev, dot1_prev);
        step_3way(pg[cur], 0,  false, aa0, aa1, aa2, aa3, ab0, ab1, ab2, ab3,
                                      ba0, ba1, ba2, ba3, bb0, bb1, bb2, bb3, kr, dot0_prev, dot1_prev);
        epilogue_fast_or_slow(ba0, ba1, ba2, ba3, bb0, bb1, bb2, bb3, dot0_prev, dot1_prev);

        if (nxt_pbase) {
          mla_load_f32_page_w8(
              pg[(p + 1) & 1].lat, pg[(p + 1) & 1].rope,
              nxt_pbase, nxt_t_hi, wid, lane);
        }
      } else {
        for (int t = 0; t < t_hi; ++t) {
          const float4 a0 = pg[cur].lat[t][0][k], b0 = pg[cur].lat[t][4][k];
          const float4 a1 = pg[cur].lat[t][1][k], b1 = pg[cur].lat[t][5][k];
          const float4 a2 = pg[cur].lat[t][2][k], b2 = pg[cur].lat[t][6][k];
          const float4 a3 = pg[cur].lat[t][3][k], b3 = pg[cur].lat[t][7][k];
          const float4 kr = pg[cur].rope[t][k];
          float dot0, dot1;
          qk_regs(a0, a1, a2, a3, b0, b1, b2, b3, kr, dot0, dot1);
          subwarp16_sum_xor2(dot0, dot1);
          dot0 *= MLA_SCALE;
          dot1 *= MLA_SCALE;
          mla_hw16_f32_slow_update(a0, a1, a2, a3, b0, b1, b2, b3, dot0, oa0, ob0, m0, l0);
          mla_hw16_f32_slow_update(a0, a1, a2, a3, b0, b1, b2, b3, dot1, oa1, ob1, m1, l1);
        }
      }
      __syncthreads();
    }
  }

  const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
  bf16* dst0 = o_lat + ((long long)row * MLA_H + h0) * MLA_LAT;
  bf16* dst1 = o_lat + ((long long)row * MLA_H + h1) * MLA_LAT;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    dst0[i * 32 + k] = __float2bfloat16_rn(oa0[i] * inv_l0);
    dst0[i * 32 + k + 16] = __float2bfloat16_rn(ob0[i] * inv_l0);
    dst1[i * 32 + k] = __float2bfloat16_rn(oa1[i] * inv_l1);
    dst1[i * 32 + k + 16] = __float2bfloat16_rn(ob1[i] * inv_l1);
  }
}

// Bit-exact 2-head/subwarp 3-way pipelined Split-KV MLA v3 (256T, Dynamic SMEM: 73760 B, PDL).
template <int RPS, int H_TILE>
__device__ __forceinline__ void mla_split_v3_2h_impl(
    const bf16* __restrict__ q_abs,
    const void* __restrict__ kv_cache,
    const int* __restrict__ block_table,
    const long long* __restrict__ positions,
    float* __restrict__ partial_o,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int seqs,
    int mla_idx,
    int max_blocks,
    int num_splits) {
  constexpr int H_GRPS = MLA_H / H_TILE;
  constexpr int H_PAIRS = H_TILE / 2;
  const int hg = blockIdx.x;
  const int seq = blockIdx.y;
  const int sp = blockIdx.z;
  if (hg >= H_GRPS || seq >= seqs || sp >= num_splits) return;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int k = lane & 15;
  const int sw = lane >> 4;
  const int flat = wid * 2 + sw;
  const int rq = flat / H_PAIRS;
  const int lp = flat % H_PAIRS;
  const int my_row = seq * RPS + rq;
  const int h0 = hg * H_TILE + lp * 2;
  const int h1 = h0 + 1;

  mla_pdl_wait();

  extern __shared__ char mla_v3_smem[];
  MlaSplitV3F32Smem* sm = reinterpret_cast<MlaSplitV3F32Smem*>(mla_v3_smem);
  if (tid == 0) {
    int p_ulo = 0x7fffffff, p_uhi = -1;
    int t_ulo = 0x7fffffff, t_uhi = 0;
    int p_flo = 0, p_fhi = 0x7fffffff;
    bool any_empty = false;
#pragma unroll
    for (int r = 0; r < RPS; ++r) {
      const int kl = static_cast<int>(positions[seq * RPS + r]) + 1;
      const int tp = (kl + MLA_PAGE - 1) >> 4;
      const int pps = (tp + num_splits - 1) / num_splits;
      const int p0 = sp * pps;
      const int p1 = min(tp, p0 + pps);
      const int ts = min(kl, p0 << 4);
      const int te = min(kl, p1 << 4);
      if (ts < te) {
        p_ulo = min(p_ulo, ts >> 4);
        p_uhi = max(p_uhi, (te - 1) >> 4);
        t_ulo = min(t_ulo, ts);
        t_uhi = max(t_uhi, te);
        p_flo = max(p_flo, (ts + MLA_PAGE - 1) >> 4);
        p_fhi = min(p_fhi, te >> 4);
      } else {
        any_empty = true;
      }
    }
    if (any_empty) { p_flo = p_uhi + 1; p_fhi = -1; }
    sm->meta[0] = p_ulo; sm->meta[1] = p_uhi;
    sm->meta[2] = t_ulo; sm->meta[3] = t_uhi;
    sm->meta[4] = p_flo; sm->meta[5] = p_fhi;
  }
  __syncthreads();

  const int p_union_lo = sm->meta[0];
  const int p_union_hi = sm->meta[1];
  const int tok_union_lo = sm->meta[2];
  const int tok_union_hi = sm->meta[3];
  const int p_fast_lo = sm->meta[4];
  const int p_fast_hi = sm->meta[5];

  int my_tok_start = 0, my_tok_end = 0;
  if constexpr (RPS > 1) {
    const int kl = static_cast<int>(positions[my_row]) + 1;
    const int tp = (kl + MLA_PAGE - 1) >> 4;
    const int pps = (tp + num_splits - 1) / num_splits;
    const int p0 = sp * pps;
    const int p1 = min(tp, p0 + pps);
    my_tok_start = min(kl, p0 << 4);
    my_tok_end = min(kl, p1 << 4);
  }

  float oa0[16], ob0[16], oa1[16], ob1[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    oa0[i] = 0.0f; ob0[i] = 0.0f;
    oa1[i] = 0.0f; ob1[i] = 0.0f;
  }
  float m0 = -__builtin_inff(), l0 = 0.0f;
  float m1 = -__builtin_inff(), l1 = 0.0f;

  if (p_union_lo <= p_union_hi) {
    float qa0[16], qb0[16], qa1[16], qb1[16];
    const bf16* qp0 = q_abs + ((long long)my_row * MLA_H + h0) * MLA_KVDIM;
    const bf16* qp1 = q_abs + ((long long)my_row * MLA_H + h1) * MLA_KVDIM;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      qa0[i] = __bfloat162float(qp0[i * 32 + k]);
      qb0[i] = __bfloat162float(qp0[i * 32 + k + 16]);
      qa1[i] = __bfloat162float(qp1[i * 32 + k]);
      qb1[i] = __bfloat162float(qp1[i * 32 + k + 16]);
    }
    const float q0ar0 = __bfloat162float(qp0[512 + k]);
    const float q0ar1 = __bfloat162float(qp0[544 + k]);
    const float q0br0 = __bfloat162float(qp0[512 + k + 16]);
    const float q0br1 = __bfloat162float(qp0[544 + k + 16]);
    const float q1ar0 = __bfloat162float(qp1[512 + k]);
    const float q1ar1 = __bfloat162float(qp1[544 + k]);
    const float q1br0 = __bfloat162float(qp1[512 + k + 16]);
    const float q1br1 = __bfloat162float(qp1[544 + k + 16]);

    auto qk_regs = [&](const float4& na0, const float4& na1, const float4& na2, const float4& na3,
                       const float4& nb0, const float4& nb1, const float4& nb2, const float4& nb3,
                       const float4& kr, float& out0, float& out1) {
      float da0 = 0.0f, db0 = 0.0f, da1 = 0.0f, db1 = 0.0f;
      da0 = fmaf(qa0[0],  na0.x, da0); da1 = fmaf(qa1[0],  na0.x, da1); db0 = fmaf(qb0[0],  nb0.x, db0); db1 = fmaf(qb1[0],  nb0.x, db1);
      da0 = fmaf(qa0[1],  na0.y, da0); da1 = fmaf(qa1[1],  na0.y, da1); db0 = fmaf(qb0[1],  nb0.y, db0); db1 = fmaf(qb1[1],  nb0.y, db1);
      da0 = fmaf(qa0[2],  na0.z, da0); da1 = fmaf(qa1[2],  na0.z, da1); db0 = fmaf(qb0[2],  nb0.z, db0); db1 = fmaf(qb1[2],  nb0.z, db1);
      da0 = fmaf(qa0[3],  na0.w, da0); da1 = fmaf(qa1[3],  na0.w, da1); db0 = fmaf(qb0[3],  nb0.w, db0); db1 = fmaf(qb1[3],  nb0.w, db1);
      da0 = fmaf(qa0[4],  na1.x, da0); da1 = fmaf(qa1[4],  na1.x, da1); db0 = fmaf(qb0[4],  nb1.x, db0); db1 = fmaf(qb1[4],  nb1.x, db1);
      da0 = fmaf(qa0[5],  na1.y, da0); da1 = fmaf(qa1[5],  na1.y, da1); db0 = fmaf(qb0[5],  nb1.y, db0); db1 = fmaf(qb1[5],  nb1.y, db1);
      da0 = fmaf(qa0[6],  na1.z, da0); da1 = fmaf(qa1[6],  na1.z, da1); db0 = fmaf(qb0[6],  nb1.z, db0); db1 = fmaf(qb1[6],  nb1.z, db1);
      da0 = fmaf(qa0[7],  na1.w, da0); da1 = fmaf(qa1[7],  na1.w, da1); db0 = fmaf(qb0[7],  nb1.w, db0); db1 = fmaf(qb1[7],  nb1.w, db1);
      da0 = fmaf(qa0[8],  na2.x, da0); da1 = fmaf(qa1[8],  na2.x, da1); db0 = fmaf(qb0[8],  nb2.x, db0); db1 = fmaf(qb1[8],  nb2.x, db1);
      da0 = fmaf(qa0[9],  na2.y, da0); da1 = fmaf(qa1[9],  na2.y, da1); db0 = fmaf(qb0[9],  nb2.y, db0); db1 = fmaf(qb1[9],  nb2.y, db1);
      da0 = fmaf(qa0[10], na2.z, da0); da1 = fmaf(qa1[10], na2.z, da1); db0 = fmaf(qb0[10], nb2.z, db0); db1 = fmaf(qb1[10], nb2.z, db1);
      da0 = fmaf(qa0[11], na2.w, da0); da1 = fmaf(qa1[11], na2.w, da1); db0 = fmaf(qb0[11], nb2.w, db0); db1 = fmaf(qb1[11], nb2.w, db1);
      da0 = fmaf(qa0[12], na3.x, da0); da1 = fmaf(qa1[12], na3.x, da1); db0 = fmaf(qb0[12], nb3.x, db0); db1 = fmaf(qb1[12], nb3.x, db1);
      da0 = fmaf(qa0[13], na3.y, da0); da1 = fmaf(qa1[13], na3.y, da1); db0 = fmaf(qb0[13], nb3.y, db0); db1 = fmaf(qb1[13], nb3.y, db1);
      da0 = fmaf(qa0[14], na3.z, da0); da1 = fmaf(qa1[14], na3.z, da1); db0 = fmaf(qb0[14], nb3.z, db0); db1 = fmaf(qb1[14], nb3.z, db1);
      da0 = fmaf(qa0[15], na3.w, da0); da1 = fmaf(qa1[15], na3.w, da1); db0 = fmaf(qb0[15], nb3.w, db0); db1 = fmaf(qb1[15], nb3.w, db1);
      da0 = fmaf(q0ar0, kr.x, fmaf(q0ar1, kr.y, da0));
      db0 = fmaf(q0br0, kr.z, fmaf(q0br1, kr.w, db0));
      da1 = fmaf(q1ar0, kr.x, fmaf(q1ar1, kr.y, da1));
      db1 = fmaf(q1br0, kr.z, fmaf(q1br1, kr.w, db1));
      out0 = da0 + db0;
      out1 = da1 + db1;
    };

    auto step_3way = [&](const MlaHW16F32Page& pg, int t_next, bool do_prefetch,
                         float4& pa0, float4& pa1, float4& pa2, float4& pa3,
                         float4& pb0, float4& pb1, float4& pb2, float4& pb3,
                         const float4& na0, const float4& na1, const float4& na2, const float4& na3,
                         const float4& nb0, const float4& nb1, const float4& nb2, const float4& nb3,
                         float4& kr, float& dot0_prev, float& dot1_prev) {
      const bool fast = (m0 >= dot0_prev && m1 >= dot1_prev && m0 > -__builtin_inff() && m1 > -__builtin_inff());
      if (__all_sync(0xffffffffu, fast)) {
        const float e_val = expf((k < 8) ? (dot0_prev - m0) : (dot1_prev - m1));
        float d0, d1;
        qk_regs(na0, na1, na2, na3, nb0, nb1, nb2, nb3, kr, d0, d1);
        const float pv0 = __shfl_sync(0xffffffffu, e_val, (sw << 4) + 0);
        const float pv1 = __shfl_sync(0xffffffffu, e_val, (sw << 4) + 8);
        l0 += pv0;
        l1 += pv1;

        float s0 = __shfl_xor_sync(0xffffffffu, d0, 8), s1 = __shfl_xor_sync(0xffffffffu, d1, 8);
        oa0[0] = fmaf(pv0, pa0.x, oa0[0]); oa1[0] = fmaf(pv1, pa0.x, oa1[0]); ob0[0] = fmaf(pv0, pb0.x, ob0[0]); ob1[0] = fmaf(pv1, pb0.x, ob1[0]);
        oa0[1] = fmaf(pv0, pa0.y, oa0[1]); oa1[1] = fmaf(pv1, pa0.y, oa1[1]); ob0[1] = fmaf(pv0, pb0.y, ob0[1]); ob1[1] = fmaf(pv1, pb0.y, ob1[1]);
        oa0[2] = fmaf(pv0, pa0.z, oa0[2]); oa1[2] = fmaf(pv1, pa0.z, oa1[2]); ob0[2] = fmaf(pv0, pb0.z, ob0[2]); ob1[2] = fmaf(pv1, pb0.z, ob1[2]);
        oa0[3] = fmaf(pv0, pa0.w, oa0[3]); oa1[3] = fmaf(pv1, pa0.w, oa1[3]); ob0[3] = fmaf(pv0, pb0.w, ob0[3]); ob1[3] = fmaf(pv1, pb0.w, ob1[3]);
        d0 += s0; d1 += s1;
        s0 = __shfl_xor_sync(0xffffffffu, d0, 4); s1 = __shfl_xor_sync(0xffffffffu, d1, 4);
        if (do_prefetch) { pa0 = mla_lds_f4_vol(&pg.lat[t_next][0][k]); pb0 = mla_lds_f4_vol(&pg.lat[t_next][4][k]); }

        oa0[4] = fmaf(pv0, pa1.x, oa0[4]); oa1[4] = fmaf(pv1, pa1.x, oa1[4]); ob0[4] = fmaf(pv0, pb1.x, ob0[4]); ob1[4] = fmaf(pv1, pb1.x, ob1[4]);
        oa0[5] = fmaf(pv0, pa1.y, oa0[5]); oa1[5] = fmaf(pv1, pa1.y, oa1[5]); ob0[5] = fmaf(pv0, pb1.y, ob0[5]); ob1[5] = fmaf(pv1, pb1.y, ob1[5]);
        oa0[6] = fmaf(pv0, pa1.z, oa0[6]); oa1[6] = fmaf(pv1, pa1.z, oa1[6]); ob0[6] = fmaf(pv0, pb1.z, ob0[6]); ob1[6] = fmaf(pv1, pb1.z, ob1[6]);
        oa0[7] = fmaf(pv0, pa1.w, oa0[7]); oa1[7] = fmaf(pv1, pa1.w, oa1[7]); ob0[7] = fmaf(pv0, pb1.w, ob0[7]); ob1[7] = fmaf(pv1, pb1.w, ob1[7]);
        d0 += s0; d1 += s1;
        s0 = __shfl_xor_sync(0xffffffffu, d0, 2); s1 = __shfl_xor_sync(0xffffffffu, d1, 2);
        if (do_prefetch) { pa1 = mla_lds_f4_vol(&pg.lat[t_next][1][k]); pb1 = mla_lds_f4_vol(&pg.lat[t_next][5][k]); }

        oa0[8]  = fmaf(pv0, pa2.x, oa0[8]);  oa1[8]  = fmaf(pv1, pa2.x, oa1[8]);  ob0[8]  = fmaf(pv0, pb2.x, ob0[8]);  ob1[8]  = fmaf(pv1, pb2.x, ob1[8]);
        oa0[9]  = fmaf(pv0, pa2.y, oa0[9]);  oa1[9]  = fmaf(pv1, pa2.y, oa1[9]);  ob0[9]  = fmaf(pv0, pb2.y, ob0[9]);  ob1[9]  = fmaf(pv1, pb2.y, ob1[9]);
        oa0[10] = fmaf(pv0, pa2.z, oa0[10]); oa1[10] = fmaf(pv1, pa2.z, oa1[10]); ob0[10] = fmaf(pv0, pb2.z, ob0[10]); ob1[10] = fmaf(pv1, pb2.z, ob1[10]);
        oa0[11] = fmaf(pv0, pa2.w, oa0[11]); oa1[11] = fmaf(pv1, pa2.w, oa1[11]); ob0[11] = fmaf(pv0, pb2.w, ob0[11]); ob1[11] = fmaf(pv1, pb2.w, ob1[11]);
        d0 += s0; d1 += s1;
        s0 = __shfl_xor_sync(0xffffffffu, d0, 1); s1 = __shfl_xor_sync(0xffffffffu, d1, 1);
        if (do_prefetch) { pa2 = mla_lds_f4_vol(&pg.lat[t_next][2][k]); pb2 = mla_lds_f4_vol(&pg.lat[t_next][6][k]); }

        oa0[12] = fmaf(pv0, pa3.x, oa0[12]); oa1[12] = fmaf(pv1, pa3.x, oa1[12]); ob0[12] = fmaf(pv0, pb3.x, ob0[12]); ob1[12] = fmaf(pv1, pb3.x, ob1[12]);
        oa0[13] = fmaf(pv0, pa3.y, oa0[13]); oa1[13] = fmaf(pv1, pa3.y, oa1[13]); ob0[13] = fmaf(pv0, pb3.y, ob0[13]); ob1[13] = fmaf(pv1, pb3.y, ob1[13]);
        oa0[14] = fmaf(pv0, pa3.z, oa0[14]); oa1[14] = fmaf(pv1, pa3.z, oa1[14]); ob0[14] = fmaf(pv0, pb3.z, ob0[14]); ob1[14] = fmaf(pv1, pb3.z, ob1[14]);
        oa0[15] = fmaf(pv0, pa3.w, oa0[15]); oa1[15] = fmaf(pv1, pa3.w, oa1[15]); ob0[15] = fmaf(pv0, pb3.w, ob0[15]); ob1[15] = fmaf(pv1, pb3.w, ob1[15]);
        dot0_prev = (d0 + s0) * MLA_SCALE;
        dot1_prev = (d1 + s1) * MLA_SCALE;
        if (do_prefetch) {
          pa3 = mla_lds_f4_vol(&pg.lat[t_next][3][k]);
          pb3 = mla_lds_f4_vol(&pg.lat[t_next][7][k]);
          kr  = mla_lds_f4_vol(&pg.rope[t_next][k]);
        }
      } else {
        mla_hw16_f32_slow_update(pa0, pa1, pa2, pa3, pb0, pb1, pb2, pb3, dot0_prev, oa0, ob0, m0, l0);
        mla_hw16_f32_slow_update(pa0, pa1, pa2, pa3, pb0, pb1, pb2, pb3, dot1_prev, oa1, ob1, m1, l1);
        qk_regs(na0, na1, na2, na3, nb0, nb1, nb2, nb3, kr, dot0_prev, dot1_prev);
        subwarp16_sum_xor2(dot0_prev, dot1_prev);
        dot0_prev *= MLA_SCALE;
        dot1_prev *= MLA_SCALE;
        if (do_prefetch) {
          pa0 = pg.lat[t_next][0][k]; pb0 = pg.lat[t_next][4][k];
          pa1 = pg.lat[t_next][1][k]; pb1 = pg.lat[t_next][5][k];
          pa2 = pg.lat[t_next][2][k]; pb2 = pg.lat[t_next][6][k];
          pa3 = pg.lat[t_next][3][k]; pb3 = pg.lat[t_next][7][k];
          kr  = pg.rope[t_next][k];
        }
      }
    };

    auto epilogue_fast_or_slow = [&](const float4& a0, const float4& a1, const float4& a2, const float4& a3,
                                     const float4& b0, const float4& b1, const float4& b2, const float4& b3,
                                     float dot0, float dot1) {
      const bool fast = (m0 >= dot0 && m1 >= dot1 && m0 > -__builtin_inff() && m1 > -__builtin_inff());
      if (__all_sync(0xffffffffu, fast)) {
        const float e_val = expf((k < 8) ? (dot0 - m0) : (dot1 - m1));
        const float pv0 = __shfl_sync(0xffffffffu, e_val, (sw << 4) + 0);
        const float pv1 = __shfl_sync(0xffffffffu, e_val, (sw << 4) + 8);
        l0 += pv0;
        l1 += pv1;
        oa0[0]  = fmaf(pv0, a0.x, oa0[0]);  oa1[0]  = fmaf(pv1, a0.x, oa1[0]);  ob0[0]  = fmaf(pv0, b0.x, ob0[0]);  ob1[0]  = fmaf(pv1, b0.x, ob1[0]);
        oa0[1]  = fmaf(pv0, a0.y, oa0[1]);  oa1[1]  = fmaf(pv1, a0.y, oa1[1]);  ob0[1]  = fmaf(pv0, b0.y, ob0[1]);  ob1[1]  = fmaf(pv1, b0.y, ob1[1]);
        oa0[2]  = fmaf(pv0, a0.z, oa0[2]);  oa1[2]  = fmaf(pv1, a0.z, oa1[2]);  ob0[2]  = fmaf(pv0, b0.z, ob0[2]);  ob1[2]  = fmaf(pv1, b0.z, ob1[2]);
        oa0[3]  = fmaf(pv0, a0.w, oa0[3]);  oa1[3]  = fmaf(pv1, a0.w, oa1[3]);  ob0[3]  = fmaf(pv0, b0.w, ob0[3]);  ob1[3]  = fmaf(pv1, b0.w, ob1[3]);
        oa0[4]  = fmaf(pv0, a1.x, oa0[4]);  oa1[4]  = fmaf(pv1, a1.x, oa1[4]);  ob0[4]  = fmaf(pv0, b1.x, ob0[4]);  ob1[4]  = fmaf(pv1, b1.x, ob1[4]);
        oa0[5]  = fmaf(pv0, a1.y, oa0[5]);  oa1[5]  = fmaf(pv1, a1.y, oa1[5]);  ob0[5]  = fmaf(pv0, b1.y, ob0[5]);  ob1[5]  = fmaf(pv1, b1.y, ob1[5]);
        oa0[6]  = fmaf(pv0, a1.z, oa0[6]);  oa1[6]  = fmaf(pv1, a1.z, oa1[6]);  ob0[6]  = fmaf(pv0, b1.z, ob0[6]);  ob1[6]  = fmaf(pv1, b1.z, ob1[6]);
        oa0[7]  = fmaf(pv0, a1.w, oa0[7]);  oa1[7]  = fmaf(pv1, a1.w, oa1[7]);  ob0[7]  = fmaf(pv0, b1.w, ob0[7]);  ob1[7]  = fmaf(pv1, b1.w, ob1[7]);
        oa0[8]  = fmaf(pv0, a2.x, oa0[8]);  oa1[8]  = fmaf(pv1, a2.x, oa1[8]);  ob0[8]  = fmaf(pv0, b2.x, ob0[8]);  ob1[8]  = fmaf(pv1, b2.x, ob1[8]);
        oa0[9]  = fmaf(pv0, a2.y, oa0[9]);  oa1[9]  = fmaf(pv1, a2.y, oa1[9]);  ob0[9]  = fmaf(pv0, b2.y, ob0[9]);  ob1[9]  = fmaf(pv1, b2.y, ob1[9]);
        oa0[10] = fmaf(pv0, a2.z, oa0[10]); oa1[10] = fmaf(pv1, a2.z, oa1[10]); ob0[10] = fmaf(pv0, b2.z, ob0[10]); ob1[10] = fmaf(pv1, b2.z, ob1[10]);
        oa0[11] = fmaf(pv0, a2.w, oa0[11]); oa1[11] = fmaf(pv1, a2.w, oa1[11]); ob0[11] = fmaf(pv0, b2.w, ob0[11]); ob1[11] = fmaf(pv1, b2.w, ob1[11]);
        oa0[12] = fmaf(pv0, a3.x, oa0[12]); oa1[12] = fmaf(pv1, a3.x, oa1[12]); ob0[12] = fmaf(pv0, b3.x, ob0[12]); ob1[12] = fmaf(pv1, b3.x, ob1[12]);
        oa0[13] = fmaf(pv0, a3.y, oa0[13]); oa1[13] = fmaf(pv1, a3.y, oa1[13]); ob0[13] = fmaf(pv0, b3.y, ob0[13]); ob1[13] = fmaf(pv1, b3.y, ob1[13]);
        oa0[14] = fmaf(pv0, a3.z, oa0[14]); oa1[14] = fmaf(pv1, a3.z, oa1[14]); ob0[14] = fmaf(pv0, b3.z, ob0[14]); ob1[14] = fmaf(pv1, b3.z, ob1[14]);
        oa0[15] = fmaf(pv0, a3.w, oa0[15]); oa1[15] = fmaf(pv1, a3.w, oa1[15]); ob0[15] = fmaf(pv0, b3.w, ob0[15]); ob1[15] = fmaf(pv1, b3.w, ob1[15]);
      } else {
        mla_hw16_f32_slow_update(a0, a1, a2, a3, b0, b1, b2, b3, dot0, oa0, ob0, m0, l0);
        mla_hw16_f32_slow_update(a0, a1, a2, a3, b0, b1, b2, b3, dot1, oa1, ob1, m1, l1);
      }
    };

    const int* bt_row = block_table + (long long)seq * max_blocks;
    {
      const int p0_tok0 = p_union_lo << 4;
      mla_load_f32_page_range_w8(
          sm->pg[0].lat, sm->pg[0].rope,
          mla_page_ptr(kv_cache, bt_row[p_union_lo], mla_idx),
          max(0, tok_union_lo - p0_tok0), min(MLA_PAGE, tok_union_hi - p0_tok0), wid, lane);
      __syncthreads();
    }

    for (int p = p_union_lo; p <= p_union_hi; ++p) {
      const int cur = (p - p_union_lo) & 1;
      const int page_tok0 = p << 4;
      const int t_lo = max(0, tok_union_lo - page_tok0);
      const int t_hi = min(MLA_PAGE, tok_union_hi - page_tok0);
      const bool fast_page = ((RPS == 1) || (p >= p_fast_lo && p < p_fast_hi)) && (t_lo == 0) && (t_hi == MLA_PAGE);

      if (fast_page) {
        const char* nxt_pbase = (p + 1 <= p_union_hi) ? mla_page_ptr(kv_cache, bt_row[p + 1], mla_idx) : nullptr;
        const int nxt_tok0 = (p + 1) << 4;
        const int nxt_t_lo = (p + 1 <= p_union_hi) ? max(0, tok_union_lo - nxt_tok0) : 0;
        const int nxt_t_hi = (p + 1 <= p_union_hi) ? min(MLA_PAGE, tok_union_hi - nxt_tok0) : 0;
        float4 aa0 = sm->pg[cur].lat[0][0][k], ab0 = sm->pg[cur].lat[0][4][k];
        float4 aa1 = sm->pg[cur].lat[0][1][k], ab1 = sm->pg[cur].lat[0][5][k];
        float4 aa2 = sm->pg[cur].lat[0][2][k], ab2 = sm->pg[cur].lat[0][6][k];
        float4 aa3 = sm->pg[cur].lat[0][3][k], ab3 = sm->pg[cur].lat[0][7][k];
        float4 kr  = sm->pg[cur].rope[0][k];
        float dot0_prev, dot1_prev;
        qk_regs(aa0, aa1, aa2, aa3, ab0, ab1, ab2, ab3, kr, dot0_prev, dot1_prev);
        float4 ba0 = sm->pg[cur].lat[1][0][k], bb0 = sm->pg[cur].lat[1][4][k];
        float4 ba1 = sm->pg[cur].lat[1][1][k], bb1 = sm->pg[cur].lat[1][5][k];
        float4 ba2 = sm->pg[cur].lat[1][2][k], bb2 = sm->pg[cur].lat[1][6][k];
        float4 ba3 = sm->pg[cur].lat[1][3][k], bb3 = sm->pg[cur].lat[1][7][k];
        kr = sm->pg[cur].rope[1][k];
        subwarp16_sum_xor2(dot0_prev, dot1_prev);
        dot0_prev *= MLA_SCALE;
        dot1_prev *= MLA_SCALE;

        for (int t = 1; t < 13; t += 2) {
          step_3way(sm->pg[cur], t + 1, true, aa0, aa1, aa2, aa3, ab0, ab1, ab2, ab3,
                                              ba0, ba1, ba2, ba3, bb0, bb1, bb2, bb3, kr, dot0_prev, dot1_prev);
          step_3way(sm->pg[cur], t + 2, true, ba0, ba1, ba2, ba3, bb0, bb1, bb2, bb3,
                                              aa0, aa1, aa2, aa3, ab0, ab1, ab2, ab3, kr, dot0_prev, dot1_prev);
        }
        if (nxt_pbase) {
          mla_prefetch_page_l1_range_w8(nxt_pbase, nxt_t_lo, nxt_t_hi, wid, lane);
        }
        step_3way(sm->pg[cur], 14, true,  aa0, aa1, aa2, aa3, ab0, ab1, ab2, ab3,
                                          ba0, ba1, ba2, ba3, bb0, bb1, bb2, bb3, kr, dot0_prev, dot1_prev);
        step_3way(sm->pg[cur], 15, true,  ba0, ba1, ba2, ba3, bb0, bb1, bb2, bb3,
                                          aa0, aa1, aa2, aa3, ab0, ab1, ab2, ab3, kr, dot0_prev, dot1_prev);
        step_3way(sm->pg[cur], 0,  false, aa0, aa1, aa2, aa3, ab0, ab1, ab2, ab3,
                                          ba0, ba1, ba2, ba3, bb0, bb1, bb2, bb3, kr, dot0_prev, dot1_prev);
        epilogue_fast_or_slow(ba0, ba1, ba2, ba3, bb0, bb1, bb2, bb3, dot0_prev, dot1_prev);

        if (nxt_pbase) {
          mla_load_f32_page_range_w8(
              sm->pg[(p + 1 - p_union_lo) & 1].lat, sm->pg[(p + 1 - p_union_lo) & 1].rope,
              nxt_pbase, nxt_t_lo, nxt_t_hi, wid, lane);
        }
      } else {
        const bool fast = (RPS == 1) || (p >= p_fast_lo && p < p_fast_hi);
        for (int t = t_lo; t < t_hi; ++t) {
          const float4 a0 = sm->pg[cur].lat[t][0][k], b0 = sm->pg[cur].lat[t][4][k];
          const float4 a1 = sm->pg[cur].lat[t][1][k], b1 = sm->pg[cur].lat[t][5][k];
          const float4 a2 = sm->pg[cur].lat[t][2][k], b2 = sm->pg[cur].lat[t][6][k];
          const float4 a3 = sm->pg[cur].lat[t][3][k], b3 = sm->pg[cur].lat[t][7][k];
          const float4 kr = sm->pg[cur].rope[t][k];
          float dot0, dot1;
          qk_regs(a0, a1, a2, a3, b0, b1, b2, b3, kr, dot0, dot1);
          subwarp16_sum_xor2(dot0, dot1);
          dot0 *= MLA_SCALE;
          dot1 *= MLA_SCALE;
          const int abs_t = page_tok0 + t;
          if (fast || (abs_t >= my_tok_start && abs_t < my_tok_end)) {
            mla_hw16_f32_slow_update(a0, a1, a2, a3, b0, b1, b2, b3, dot0, oa0, ob0, m0, l0);
            mla_hw16_f32_slow_update(a0, a1, a2, a3, b0, b1, b2, b3, dot1, oa1, ob1, m1, l1);
          }
        }
        if (p + 1 <= p_union_hi) {
          const int nxt_tok0 = (p + 1) << 4;
          mla_load_f32_page_range_w8(
              sm->pg[(p + 1 - p_union_lo) & 1].lat, sm->pg[(p + 1 - p_union_lo) & 1].rope,
              mla_page_ptr(kv_cache, bt_row[p + 1], mla_idx),
              max(0, tok_union_lo - nxt_tok0), min(MLA_PAGE, tok_union_hi - nxt_tok0), wid, lane);
        }
      }
      __syncthreads();
    }
  }

  const long long base0 = ((long long)my_row * MLA_H + h0) * num_splits + sp;
  const long long base1 = ((long long)my_row * MLA_H + h1) * num_splits + sp;
  if (k == 0) {
    partial_m[base0] = m0; partial_l[base0] = l0;
    partial_m[base1] = m1; partial_l[base1] = l1;
  }
  float* po0 = partial_o + base0 * MLA_LAT;
  float* po1 = partial_o + base1 * MLA_LAT;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    po0[i * 32 + k] = oa0[i]; po0[i * 32 + k + 16] = ob0[i];
    po1[i * 32 + k] = oa1[i]; po1[i * 32 + k + 16] = ob1[i];
  }
  mla_pdl_launch_dependents();
}

#define DEFINE_MLA_SPLIT_V3(NAME, RPS, H_TILE)                                                \
  extern "C" __global__ __launch_bounds__(256, 1) void NAME(                                  \
      const bf16* __restrict__ q_abs,                                                         \
      const void* __restrict__ kv_cache,                                                      \
      const int* __restrict__ block_table,                                                    \
      const long long* __restrict__ positions,                                                \
      float* __restrict__ partial_o,                                                          \
      float* __restrict__ partial_m,                                                          \
      float* __restrict__ partial_l,                                                          \
      int seqs,                                                                               \
      int rows_per_seq,                                                                       \
      int mla_idx,                                                                            \
      int max_blocks,                                                                         \
      int num_splits) {                                                                       \
    mla_split_v3_2h_impl<RPS, H_TILE>(                                                        \
        q_abs, kv_cache, block_table, positions,                                              \
        partial_o, partial_m, partial_l,                                                      \
        seqs, mla_idx, max_blocks, num_splits);                                               \
  }

DEFINE_MLA_SPLIT_V3(mla_attn_fp8_split_v3_r1_h32, 1, 32)
DEFINE_MLA_SPLIT_V3(mla_attn_fp8_split_v3_r2_h16, 2, 16)
DEFINE_MLA_SPLIT_V3(mla_attn_fp8_split_v3_r4_h8,  4,  8)
#undef DEFINE_MLA_SPLIT_V3

// ============================================================================
// 8. Phase 2 Tensor Core Absorbed FP8 Paged MLA Prefill (SM121 warp MMA m16n8k16):
//    - M=32 (1 query token x all 32 heads sharing single-head MQA KV cache), BN=32 (2 pages/step).
//    - 4 warps (128 threads, 2 CTAs/SM = 8 warps/SM), 47,232 B dynamic SMEM, 0 spills.
//    - Q_lat resident in 64 regs/thread (0 ldmatrix for Q_lat!), Q_rope in 4 KB SMEM.
//    - 2-way split-K (Q@K^T) / split-N (P@V) with 64-thread warp-pair bar.sync (no full-CTA sync
//      for softmax!), register-matched P fragment exchange (no ldmatrix for P!), pipelined
//      ldmatrix for K and V, zero-register L1 prefetch of next KV pages, and PDL.
// ============================================================================

static constexpr float MLA_SCALE_LOG2E = 0.10411755213030691f; // (1 / sqrt(192)) * log2(e)

__device__ __forceinline__ float mla_fast_exp2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ uint32_t mla_dequant_fp8x2_to_bf16x2(uint16_t packed2, float sc) {
  uint32_t h2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(packed2));
  const __half2 hh = *reinterpret_cast<const __half2*>(&h2);
  const float2 ff = __half22float2(hh);
  const __nv_bfloat162 b2 = __floats2bfloat162_rn(ff.x * sc, ff.y * sc);
  return *reinterpret_cast<const uint32_t*>(&b2);
}

__device__ __forceinline__ void mla_dequant_fp8x16_to_bf16_u4(
    uint4 raw, float sc, uint4& out0, uint4& out1) {
  out0.x = mla_dequant_fp8x2_to_bf16x2(static_cast<uint16_t>(raw.x & 0xffffu), sc);
  out0.y = mla_dequant_fp8x2_to_bf16x2(static_cast<uint16_t>(raw.x >> 16), sc);
  out0.z = mla_dequant_fp8x2_to_bf16x2(static_cast<uint16_t>(raw.y & 0xffffu), sc);
  out0.w = mla_dequant_fp8x2_to_bf16x2(static_cast<uint16_t>(raw.y >> 16), sc);
  out1.x = mla_dequant_fp8x2_to_bf16x2(static_cast<uint16_t>(raw.z & 0xffffu), sc);
  out1.y = mla_dequant_fp8x2_to_bf16x2(static_cast<uint16_t>(raw.z >> 16), sc);
  out1.z = mla_dequant_fp8x2_to_bf16x2(static_cast<uint16_t>(raw.w & 0xffffu), sc);
  out1.w = mla_dequant_fp8x2_to_bf16x2(static_cast<uint16_t>(raw.w >> 16), sc);
}

__device__ __forceinline__ void mla_ldmatrix_x4(uint32_t r[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}

__device__ __forceinline__ void mla_ldmatrix_x4_trans(uint32_t r[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}

__device__ __forceinline__ void mla_mma_m16n8k16_bf16(
    float d[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mla_mma_m16n8k16_f16(
    float d[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t mla_pack_f2_f16x2(float a, float b) {
  const __half2 h2 = __floats2half2_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h2);
}

__device__ __forceinline__ uint32_t mla_dequant_fp8x2_to_f16x2(uint16_t packed2, float sc) {
  uint32_t h2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(packed2));
  const __half2 hh = *reinterpret_cast<const __half2*>(&h2);
  const float2 ff = __half22float2(hh);
  const float x0 = fminf(fmaxf(ff.x * sc, -65504.0f), 65504.0f);
  const float x1 = fminf(fmaxf(ff.y * sc, -65504.0f), 65504.0f);
  const __half2 out = __floats2half2_rn(x0, x1);
  return *reinterpret_cast<const uint32_t*>(&out);
}

__device__ __forceinline__ void mla_dequant_fp8x16_to_f16_u4(
    uint4 raw, float sc, uint4& out0, uint4& out1) {
  out0.x = mla_dequant_fp8x2_to_f16x2(static_cast<uint16_t>(raw.x & 0xffffu), sc);
  out0.y = mla_dequant_fp8x2_to_f16x2(static_cast<uint16_t>(raw.x >> 16), sc);
  out0.z = mla_dequant_fp8x2_to_f16x2(static_cast<uint16_t>(raw.y & 0xffffu), sc);
  out0.w = mla_dequant_fp8x2_to_f16x2(static_cast<uint16_t>(raw.y >> 16), sc);
  out1.x = mla_dequant_fp8x2_to_f16x2(static_cast<uint16_t>(raw.z & 0xffffu), sc);
  out1.y = mla_dequant_fp8x2_to_f16x2(static_cast<uint16_t>(raw.z >> 16), sc);
  out1.z = mla_dequant_fp8x2_to_f16x2(static_cast<uint16_t>(raw.w & 0xffffu), sc);
  out1.w = mla_dequant_fp8x2_to_f16x2(static_cast<uint16_t>(raw.w >> 16), sc);
}

__device__ __forceinline__ uint32_t mla_bf16x2_to_f16x2_safe(uint32_t b2_raw) {
  const float f0 = fminf(fmaxf(__uint_as_float(b2_raw << 16), -65504.0f), 65504.0f);
  const float f1 = fminf(fmaxf(__uint_as_float(b2_raw & 0xFFFF0000u), -65504.0f), 65504.0f);
  const __half2 h2 = __floats2half2_rn(f0, f1);
  return *reinterpret_cast<const uint32_t*>(&h2);
}

__device__ __forceinline__ uint4 mla_bf16u4_to_f16u4_safe(uint4 v) {
  return make_uint4(mla_bf16x2_to_f16x2_safe(v.x), mla_bf16x2_to_f16x2_safe(v.y),
                    mla_bf16x2_to_f16x2_safe(v.z), mla_bf16x2_to_f16x2_safe(v.w));
}

__device__ __forceinline__ void mla_bar_sync_64_pair(int wm) {
  if (wm == 0) {
    asm volatile("bar.sync 1, 64;" ::: "memory");
  } else if (wm == 1) {
    asm volatile("bar.sync 2, 64;" ::: "memory");
  } else if (wm == 2) {
    asm volatile("bar.sync 3, 64;" ::: "memory");
  } else {
    asm volatile("bar.sync 4, 64;" ::: "memory");
  }
}

__device__ __forceinline__ uint32_t mla_pack_f2_bf16x2(float a, float b) {
  const __nv_bfloat162 b2 = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&b2);
}

// Grid: [T, 1, 1], Block: [128, 1, 1], Dynamic SMEM: 47232 bytes (2 CTAs/SM), PDL enabled.
extern "C" __global__ __launch_bounds__(128, 2) void mla_attn_fp8_prefill_tc(
    const bf16* __restrict__ q_abs,          // [T, 32, 576]
    const void* __restrict__ kv_cache,
    const int* __restrict__ block_table,     // [seqs, max_blocks] (seq 0)
    const long long* __restrict__ positions, // [T]
    bf16* __restrict__ o_lat,                // [T, 32, 512]
    int T,
    int mla_idx,
    int max_blocks) {
  // Reverse row scheduling: longest causal rows launch first to eliminate wave tail.
  const int r = (T - 1) - (int)blockIdx.x;
  if (r < 0 || r >= T) return;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;   // 0..3
  const int lane = tid & 31;
  const int wm = wid >> 1;    // 0..1 (heads 0..15 vs 16..31)
  const int wk = wid & 1;     // 0..1 (split-K in QK^T, split-N in PV)

  const int my_pos = static_cast<int>(positions[r]);
  const int kv_len = my_pos + 1;
  const int total_pages = (kv_len > 0) ? ((kv_len + MLA_PAGE - 1) >> 4) : 0;

  extern __shared__ __align__(128) uint8_t smem_tc[];
  uint4* sKV = reinterpret_cast<uint4*>(smem_tc);                        // [9][32][8] = 36864 B
  float4* sReduce = reinterpret_cast<float4*>(sKV + 9 * 32 * 8);         // [2][2][2][32] = 4096 B
  uint4* sP_u4 = reinterpret_cast<uint4*>(sReduce + 2 * 2 * 2 * 32);     // [2][2][32] = 2048 B
  float* sAlpha = reinterpret_cast<float*>(sP_u4 + 2 * 2 * 32);          // [2][2][8] = 128 B
  uint4* sQ_rope = reinterpret_cast<uint4*>(sAlpha + 2 * 2 * 8);         // [32][8] = 4096 B

  const uint32_t sKV_base = static_cast<uint32_t>(__cvta_generic_to_shared(sKV));
  const uint32_t sQR_base = static_cast<uint32_t>(__cvta_generic_to_shared(sQ_rope));

  mla_pdl_wait();

  // Stage Q [32, 576] through sKV (latent) & sQ_rope (rope), then load Q_lat into 64 regs/thread.
  {
    const int m0 = tid >> 3;
    const int c8 = tid & 7;
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int m_loc = m0 + pass * 16;
      const int c8_swiz = c8 ^ (m_loc & 7);
      const bf16* q_ptr = q_abs + ((long long)r * MLA_H + m_loc) * MLA_KVDIM + c8 * 8;
#pragma unroll
      for (int blk = 0; blk < 8; ++blk) {
        sKV[(blk * 32 + m_loc) * 8 + c8_swiz] =
            mla_bf16u4_to_f16u4_safe(*reinterpret_cast<const uint4*>(q_ptr + blk * 64));
      }
      sQ_rope[m_loc * 8 + c8_swiz] = *reinterpret_cast<const uint4*>(q_ptr + 8 * 64);
    }
  }
  __syncthreads();

  const int a_row_qk = wm * 16 + (lane & 15);
  const int a_row_qk_sw = a_row_qk & 7;
  uint32_t q_reg[16][4];
#pragma unroll
  for (int s = 0; s < 16; ++s) {
    const int blk = wk * 4 + (s >> 2);
    const int k16 = s & 3;
    const int a_c8 = (2 * k16 + (lane >> 4)) ^ a_row_qk_sw;
    mla_ldmatrix_x4(q_reg[s], sKV_base + (((blk * 32 + a_row_qk) * 8 + a_c8) << 4));
  }
  __syncthreads();

  float o_acc[32][4];
#pragma unroll
  for (int nt = 0; nt < 32; ++nt) {
    o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f; o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
  }
  float m_state = -__builtin_inff();
  float l_state = 0.0f;

  const int kv_t_in_page = tid >> 3;
  const int kv_sub = tid & 7;
  const int kv_half_sub = kv_sub >> 2;
  const int kv_sub_in_blk = kv_sub & 3;
  const int kv_sw = kv_t_in_page & 7;
  const int kv_c_first = (2 * kv_sub_in_blk + kv_half_sub) ^ kv_sw;
  const int kv_c_second = (2 * kv_sub_in_blk + (1 - kv_half_sub)) ^ kv_sw;
  const int kv_rope_c = kv_sub ^ kv_sw;

  auto dequant_store_tok = [&](int tok, const char* tslot) {
    if (tslot) {
      const float4 sc4 = *reinterpret_cast<const float4*>(tslot + 640);
      const uint4 f0 = *reinterpret_cast<const uint4*>(tslot + 0 * 128 + kv_sub * 16);
      const uint4 f1 = *reinterpret_cast<const uint4*>(tslot + 1 * 128 + kv_sub * 16);
      const uint4 f2 = *reinterpret_cast<const uint4*>(tslot + 2 * 128 + kv_sub * 16);
      const uint4 f3 = *reinterpret_cast<const uint4*>(tslot + 3 * 128 + kv_sub * 16);
      const uint4 rp = *reinterpret_cast<const uint4*>(tslot + 512 + kv_sub * 16);
      uint4 b0, b1;
      mla_dequant_fp8x16_to_f16_u4(f0, sc4.x, b0, b1);
      uint4* d0 = sKV + ((0 + kv_half_sub) * 32 + tok) * 8;
      d0[kv_c_first] = kv_half_sub ? b1 : b0; d0[kv_c_second] = kv_half_sub ? b0 : b1;
      mla_dequant_fp8x16_to_f16_u4(f1, sc4.y, b0, b1);
      uint4* d1 = sKV + ((2 + kv_half_sub) * 32 + tok) * 8;
      d1[kv_c_first] = kv_half_sub ? b1 : b0; d1[kv_c_second] = kv_half_sub ? b0 : b1;
      mla_dequant_fp8x16_to_f16_u4(f2, sc4.z, b0, b1);
      uint4* d2 = sKV + ((4 + kv_half_sub) * 32 + tok) * 8;
      d2[kv_c_first] = kv_half_sub ? b1 : b0; d2[kv_c_second] = kv_half_sub ? b0 : b1;
      mla_dequant_fp8x16_to_f16_u4(f3, sc4.w, b0, b1);
      uint4* d3 = sKV + ((6 + kv_half_sub) * 32 + tok) * 8;
      d3[kv_c_first] = kv_half_sub ? b1 : b0; d3[kv_c_second] = kv_half_sub ? b0 : b1;
      sKV[(8 * 32 + tok) * 8 + kv_rope_c] = rp;
    } else {
      const uint4 z = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        uint4* dst_blk = sKV + ((2 * g + kv_half_sub) * 32 + tok) * 8;
        dst_blk[kv_c_first] = z; dst_blk[kv_c_second] = z;
      }
      sKV[(8 * 32 + tok) * 8 + kv_rope_c] = z;
    }
  };

  const int g_mma = lane >> 2;
  const int tq_mma = lane & 3;
  const int b0_row_qk = (lane & 7) + 8 * (lane >> 4);
  const int b1_row_qk = 16 + b0_row_qk;
  const int b_row_qk_sw = b0_row_qk & 7;
  const int v_lane15 = lane & 15;
  const int v_lane_hi = lane >> 4;

  for (int p_pair = 0; p_pair < total_pages; p_pair += 2) {
    {
      const int g0 = (p_pair << 4) + kv_t_in_page;
      const char* ts0 = (g0 < kv_len)
          ? (mla_page_ptr(kv_cache, block_table[p_pair], mla_idx) + (long long)kv_t_in_page * MLA_SLOT_BYTES)
          : nullptr;
      const int g1 = ((p_pair + 1) << 4) + kv_t_in_page;
      const char* ts1 = (g1 < kv_len)
          ? (mla_page_ptr(kv_cache, block_table[p_pair + 1], mla_idx) + (long long)kv_t_in_page * MLA_SLOT_BYTES)
          : nullptr;
      dequant_store_tok(kv_t_in_page, ts0);
      dequant_store_tok(16 + kv_t_in_page, ts1);
    }
    __syncthreads();

    // 1. Q @ K^T with pipelined ldmatrix
    float s_acc[4][4] = {{0}};
    uint32_t b0_c[4], b1_c[4];
    {
      const int b_c8_0 = ((lane >> 3) & 1) ^ b_row_qk_sw;
      mla_ldmatrix_x4(b0_c, sKV_base + ((((wk * 4) * 32 + b0_row_qk) * 8 + b_c8_0) << 4));
      mla_ldmatrix_x4(b1_c, sKV_base + ((((wk * 4) * 32 + b1_row_qk) * 8 + b_c8_0) << 4));
    }
#pragma unroll
    for (int s = 0; s < 16; ++s) {
      mla_mma_m16n8k16_f16(s_acc[0], q_reg[s], b0_c[0], b0_c[1]);
      mla_mma_m16n8k16_f16(s_acc[1], q_reg[s], b0_c[2], b0_c[3]);
      if (s + 1 < 16) {
        const int ns = s + 1;
        const int blk_n = wk * 4 + (ns >> 2);
        const int k16_n = ns & 3;
        const int b_c8_n = (2 * k16_n + ((lane >> 3) & 1)) ^ b_row_qk_sw;
        mla_ldmatrix_x4(b0_c, sKV_base + (((blk_n * 32 + b0_row_qk) * 8 + b_c8_n) << 4));
      }
      mla_mma_m16n8k16_f16(s_acc[2], q_reg[s], b1_c[0], b1_c[1]);
      mla_mma_m16n8k16_f16(s_acc[3], q_reg[s], b1_c[2], b1_c[3]);
      if (s + 1 < 16) {
        const int ns = s + 1;
        const int blk_n = wk * 4 + (ns >> 2);
        const int k16_n = ns & 3;
        const int b_c8_n = (2 * k16_n + ((lane >> 3) & 1)) ^ b_row_qk_sw;
        mla_ldmatrix_x4(b1_c, sKV_base + (((blk_n * 32 + b1_row_qk) * 8 + b_c8_n) << 4));
      }
    }
#pragma unroll
    for (int rs = 0; rs < 2; ++rs) {
      const int k16 = wk * 2 + rs;
      const int a_c8 = (2 * k16 + (lane >> 4)) ^ a_row_qk_sw;
      const int b_c8 = (2 * k16 + ((lane >> 3) & 1)) ^ b_row_qk_sw;
      uint32_t qa[4];
      mla_ldmatrix_x4(qa, sQR_base + ((a_row_qk * 8 + a_c8) << 4));
      mla_ldmatrix_x4(b0_c, sKV_base + (((8 * 32 + b0_row_qk) * 8 + b_c8) << 4));
      mla_ldmatrix_x4(b1_c, sKV_base + (((8 * 32 + b1_row_qk) * 8 + b_c8) << 4));
      mla_mma_m16n8k16_bf16(s_acc[0], qa, b0_c[0], b0_c[1]);
      mla_mma_m16n8k16_bf16(s_acc[1], qa, b0_c[2], b0_c[3]);
      mla_mma_m16n8k16_bf16(s_acc[2], qa, b1_c[0], b1_c[1]);
      mla_mma_m16n8k16_bf16(s_acc[3], qa, b1_c[2], b1_c[3]);
    }

    // 2. 2-way split-K exchange via warp-pair bar.sync (bank-conflict-free float4)
    float4* red_mine = sReduce + ((wm * 2 + wk) * 2) * 32;
    float4* red_other = sReduce + ((wm * 2 + (wk ^ 1)) * 2) * 32;
    if (wk == 0) {
      red_mine[0 * 32 + lane] = make_float4(s_acc[0][2], s_acc[0][3], s_acc[1][2], s_acc[1][3]);
      red_mine[1 * 32 + lane] = make_float4(s_acc[2][2], s_acc[2][3], s_acc[3][2], s_acc[3][3]);
    } else {
      red_mine[0 * 32 + lane] = make_float4(s_acc[0][0], s_acc[0][1], s_acc[1][0], s_acc[1][1]);
      red_mine[1 * 32 + lane] = make_float4(s_acc[2][0], s_acc[2][1], s_acc[3][0], s_acc[3][1]);
    }
    mla_bar_sync_64_pair(wm);

    const float4 o0 = red_other[0 * 32 + lane];
    const float4 o1 = red_other[1 * 32 + lane];
    float v[8];
    if (wk == 0) {
      v[0] = (s_acc[0][0] + o0.x) * MLA_SCALE_LOG2E; v[1] = (s_acc[0][1] + o0.y) * MLA_SCALE_LOG2E;
      v[2] = (s_acc[1][0] + o0.z) * MLA_SCALE_LOG2E; v[3] = (s_acc[1][1] + o0.w) * MLA_SCALE_LOG2E;
      v[4] = (s_acc[2][0] + o1.x) * MLA_SCALE_LOG2E; v[5] = (s_acc[2][1] + o1.y) * MLA_SCALE_LOG2E;
      v[6] = (s_acc[3][0] + o1.z) * MLA_SCALE_LOG2E; v[7] = (s_acc[3][1] + o1.w) * MLA_SCALE_LOG2E;
    } else {
      v[0] = (s_acc[0][2] + o0.x) * MLA_SCALE_LOG2E; v[1] = (s_acc[0][3] + o0.y) * MLA_SCALE_LOG2E;
      v[2] = (s_acc[1][2] + o0.z) * MLA_SCALE_LOG2E; v[3] = (s_acc[1][3] + o0.w) * MLA_SCALE_LOG2E;
      v[4] = (s_acc[2][2] + o1.x) * MLA_SCALE_LOG2E; v[5] = (s_acc[2][3] + o1.y) * MLA_SCALE_LOG2E;
      v[6] = (s_acc[3][2] + o1.z) * MLA_SCALE_LOG2E; v[7] = (s_acc[3][3] + o1.w) * MLA_SCALE_LOG2E;
    }

    // 3. FP32 online softmax within 4-lane quad (only 2 XOR shuffles)
    const int kv_tile_start = p_pair << 4;
    float alpha = 1.0f;
    uint4 my_p;
    if (kv_tile_start + 31 <= my_pos) {
      float rmax = fmaxf(fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3])),
                         fmaxf(fmaxf(v[4], v[5]), fmaxf(v[6], v[7])));
      rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
      rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
      const float m_new = fmaxf(m_state, rmax);
      alpha = (m_state == -__builtin_inff()) ? 0.0f : mla_fast_exp2(m_state - m_new);
      float p[8];
      float psum = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) { p[i] = mla_fast_exp2(v[i] - m_new); psum += p[i]; }
      psum += __shfl_xor_sync(0xffffffffu, psum, 1);
      psum += __shfl_xor_sync(0xffffffffu, psum, 2);
      l_state = fmaf(l_state, alpha, psum);
      m_state = m_new;
      my_p = make_uint4(mla_pack_f2_f16x2(p[0], p[1]), mla_pack_f2_f16x2(p[2], p[3]),
                        mla_pack_f2_f16x2(p[4], p[5]), mla_pack_f2_f16x2(p[6], p[7]));
    } else {
      const int c_base = kv_tile_start + 2 * tq_mma;
      bool val_ok[8];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        val_ok[2 * nt + 0] = (c_base + nt * 8 + 0 <= my_pos);
        val_ok[2 * nt + 1] = (c_base + nt * 8 + 1 <= my_pos);
        if (!val_ok[2 * nt + 0]) v[2 * nt + 0] = -__builtin_inff();
        if (!val_ok[2 * nt + 1]) v[2 * nt + 1] = -__builtin_inff();
      }
      float rmax = fmaxf(fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3])),
                         fmaxf(fmaxf(v[4], v[5]), fmaxf(v[6], v[7])));
      rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
      rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
      const float m_new = fmaxf(m_state, rmax);
      alpha = (m_state == -__builtin_inff()) ? 0.0f : mla_fast_exp2(m_state - m_new);
      float p[8];
      float psum = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) { p[i] = val_ok[i] ? mla_fast_exp2(v[i] - m_new) : 0.0f; psum += p[i]; }
      psum += __shfl_xor_sync(0xffffffffu, psum, 1);
      psum += __shfl_xor_sync(0xffffffffu, psum, 2);
      l_state = fmaf(l_state, alpha, psum);
      m_state = m_new;
      my_p = make_uint4(mla_pack_f2_f16x2(p[0], p[1]), mla_pack_f2_f16x2(p[2], p[3]),
                        mla_pack_f2_f16x2(p[4], p[5]), mla_pack_f2_f16x2(p[6], p[7]));
    }

    sP_u4[(wm * 2 + wk) * 32 + lane] = my_p;
    if (tq_mma == 0) sAlpha[(wm * 2 + wk) * 8 + g_mma] = alpha;
    mla_bar_sync_64_pair(wm);

    // Zero-register L1 prefetch of next KV pages while Tensor Cores execute P @ V.
    if (p_pair + 2 < total_pages && kv_sub < 6) {
      const int g0 = ((p_pair + 2) << 4) + kv_t_in_page;
      if (g0 < kv_len) {
        mla_prefetch_l1(mla_page_ptr(kv_cache, block_table[p_pair + 2], mla_idx) +
                        (long long)kv_t_in_page * MLA_SLOT_BYTES + kv_sub * 128);
      }
      const int g1 = ((p_pair + 3) << 4) + kv_t_in_page;
      if (g1 < kv_len) {
        mla_prefetch_l1(mla_page_ptr(kv_cache, block_table[p_pair + 3], mla_idx) +
                        (long long)kv_t_in_page * MLA_SLOT_BYTES + kv_sub * 128);
      }
    }

    // 4. Rescale O (skip when all rows in warp have alpha == 1.0f) & compute O += P @ V
    const uint4 other_p = sP_u4[(wm * 2 + (wk ^ 1)) * 32 + lane];
    const uint4 p_lo = (wk == 0) ? my_p : other_p;
    const uint4 p_hi = (wk == 0) ? other_p : my_p;
    const uint32_t a_ks0[4] = {p_lo.x, p_hi.x, p_lo.y, p_hi.y};
    const uint32_t a_ks1[4] = {p_lo.z, p_hi.z, p_lo.w, p_hi.w};
    const float alpha_lo = sAlpha[(wm * 2 + 0) * 8 + g_mma];
    const float alpha_hi = sAlpha[(wm * 2 + 1) * 8 + g_mma];

    if (!__all_sync(0xffffffffu, alpha_lo == 1.0f && alpha_hi == 1.0f)) {
#pragma unroll
      for (int nt = 0; nt < 32; ++nt) {
        o_acc[nt][0] *= alpha_lo; o_acc[nt][1] *= alpha_lo;
        o_acc[nt][2] *= alpha_hi; o_acc[nt][3] *= alpha_hi;
      }
    }

#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const uint32_t* a = (ks == 0) ? a_ks0 : a_ks1;
      const int v_row = ks * 16 + v_lane15;
      const int v_sw = v_row & 7;
      uint32_t b_cur[4], b_nxt[4];
      mla_ldmatrix_x4_trans(b_cur, sKV_base + ((((wk * 4) * 32 + v_row) * 8 + (v_lane_hi ^ v_sw)) << 4));
#pragma unroll
      for (int step = 0; step < 16; ++step) {
        const int nt = step * 2;
        if (step + 1 < 16) {
          const int ns = step + 1;
          const int blk_n = wk * 4 + (ns >> 2);
          const int n16_n = ns & 3;
          const int v_c8_n = (2 * n16_n + v_lane_hi) ^ v_sw;
          mla_ldmatrix_x4_trans(b_nxt, sKV_base + (((blk_n * 32 + v_row) * 8 + v_c8_n) << 4));
        }
        mla_mma_m16n8k16_f16(o_acc[nt],     a, b_cur[0], b_cur[1]);
        mla_mma_m16n8k16_f16(o_acc[nt + 1], a, b_cur[2], b_cur[3]);
        if (step + 1 < 16) {
          b_cur[0] = b_nxt[0]; b_cur[1] = b_nxt[1]; b_cur[2] = b_nxt[2]; b_cur[3] = b_nxt[3];
        }
      }
    }
    __syncthreads();
  }

  // Epilogue: normalize and store BF16 o_lat [T, 32, 512]
  if (tq_mma == 0) {
    sAlpha[(wm * 2 + wk) * 8 + g_mma] = (l_state > 0.0f) ? (1.0f / l_state) : 0.0f;
  }
  mla_bar_sync_64_pair(wm);

  const int h_lo = wm * 16 + g_mma;
  const int h_hi = h_lo + 8;
  const float inv_l_lo = sAlpha[(wm * 2 + 0) * 8 + g_mma];
  const float inv_l_hi = sAlpha[(wm * 2 + 1) * 8 + g_mma];
  const int d_base = wk * 256 + 2 * tq_mma;
  bf16* dst_lo = o_lat + ((long long)r * MLA_H + h_lo) * MLA_LAT + d_base;
  bf16* dst_hi = o_lat + ((long long)r * MLA_H + h_hi) * MLA_LAT + d_base;
#pragma unroll
  for (int nt = 0; nt < 32; ++nt) {
    *reinterpret_cast<__nv_bfloat162*>(dst_lo + nt * 8) =
        __floats2bfloat162_rn(o_acc[nt][0] * inv_l_lo, o_acc[nt][1] * inv_l_lo);
    *reinterpret_cast<__nv_bfloat162*>(dst_hi + nt * 8) =
        __floats2bfloat162_rn(o_acc[nt][2] * inv_l_hi, o_acc[nt][3] * inv_l_hi);
  }
  mla_pdl_launch_dependents();
}

// ============================================================================
// 9. Phase 2 Tensor Core Shared-KV Split-KV MLA Attention & Projections (SM121):
//    - mla_attn_fp8_split_tc_r1: 2-CTA/SM M=32 (1 row x 32 heads), BN=32, 0 spills, PDL.
//    - mla_attn_fp8_split_tc_m64: double-buffered sKV M=64 (2 rows x 32 heads) for r2/r4,
//      r_grp fastest for L2 sharing across r4, 0 spills, PDL.
//    - mla_attn_fp8_reduce_vec_pdl: vectorized float4 LDG.128 reduce up to 64 splits, PDL.
//    - mla_q_absorb_tc & mla_v_up_gate_tc: warp MMA m16n8k16 projections with PDL preload.
// ============================================================================

static constexpr float MLA_LN2 = 0.6931471805599453f;

// Grid: [seqs, 1, num_splits], Block: [128, 1, 1], Dynamic SMEM: 47232 B (2 CTAs/SM), PDL.
extern "C" __global__ __launch_bounds__(128, 2) void mla_attn_fp8_split_tc_r1(
    const bf16* __restrict__ q_abs,          // [seqs, 32, 576]
    const void* __restrict__ kv_cache,
    const int* __restrict__ block_table,     // [seqs, max_blocks]
    const long long* __restrict__ positions, // [seqs]
    float* __restrict__ partial_o,           // [seqs, 32, num_splits, 512]
    float* __restrict__ partial_m,           // [seqs, 32, num_splits]
    float* __restrict__ partial_l,           // [seqs, 32, num_splits]
    int seqs,
    int rows_per_seq,
    int mla_idx,
    int max_blocks,
    int num_splits) {
  const int seq = blockIdx.x;
  const int sp = blockIdx.z;
  if (seq >= seqs || sp >= num_splits) return;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int wm = wid >> 1;
  const int wk = wid & 1;

  const int my_pos = static_cast<int>(positions[seq]);
  const int kv_len = my_pos + 1;
  const int total_pages = (kv_len > 0) ? ((kv_len + MLA_PAGE - 1) >> 4) : 0;
  const int pages_per_split = (total_pages + num_splits - 1) / num_splits;
  const int p0 = sp * pages_per_split;
  const int p1 = min(total_pages, p0 + pages_per_split);

  if (p0 >= p1) {
    if (tid < MLA_H) {
      const long long ml_idx = ((long long)seq * MLA_H + tid) * num_splits + sp;
      partial_m[ml_idx] = -__builtin_inff();
      partial_l[ml_idx] = 0.0f;
    }
    mla_pdl_launch_dependents();
    return;
  }

  extern __shared__ __align__(128) uint8_t smem_tc[];
  uint4* sKV = reinterpret_cast<uint4*>(smem_tc);                        // [9][32][8] = 36864 B
  float4* sReduce = reinterpret_cast<float4*>(sKV + 9 * 32 * 8);         // [2][2][2][32] = 4096 B
  uint4* sP_u4 = reinterpret_cast<uint4*>(sReduce + 2 * 2 * 2 * 32);     // [2][2][32] = 2048 B
  float* sAlpha = reinterpret_cast<float*>(sP_u4 + 2 * 2 * 32);          // [2][2][8] = 128 B
  uint4* sQ_rope = reinterpret_cast<uint4*>(sAlpha + 2 * 2 * 8);         // [32][8] = 4096 B

  const uint32_t sKV_base = static_cast<uint32_t>(__cvta_generic_to_shared(sKV));
  const uint32_t sQR_base = static_cast<uint32_t>(__cvta_generic_to_shared(sQ_rope));

  mla_pdl_wait();

  {
    const int m0 = tid >> 3;
    const int c8 = tid & 7;
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int m_loc = m0 + pass * 16;
      const int c8_swiz = c8 ^ (m_loc & 7);
      const bf16* q_ptr = q_abs + ((long long)seq * MLA_H + m_loc) * MLA_KVDIM + c8 * 8;
#pragma unroll
      for (int blk = 0; blk < 8; ++blk)
        sKV[(blk * 32 + m_loc) * 8 + c8_swiz] =
            mla_bf16u4_to_f16u4_safe(*reinterpret_cast<const uint4*>(q_ptr + blk * 64));
      sQ_rope[m_loc * 8 + c8_swiz] = *reinterpret_cast<const uint4*>(q_ptr + 8 * 64);
    }
  }
  __syncthreads();

  const int a_row_qk = wm * 16 + (lane & 15);
  const int a_row_qk_sw = a_row_qk & 7;
  uint32_t q_reg[16][4];
#pragma unroll
  for (int s = 0; s < 16; ++s) {
    const int blk = wk * 4 + (s >> 2);
    const int k16 = s & 3;
    const int a_c8 = (2 * k16 + (lane >> 4)) ^ a_row_qk_sw;
    mla_ldmatrix_x4(q_reg[s], sKV_base + (((blk * 32 + a_row_qk) * 8 + a_c8) << 4));
  }
  __syncthreads();

  float o_acc[32][4];
#pragma unroll
  for (int nt = 0; nt < 32; ++nt) {
    o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f; o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
  }
  float m_state = -__builtin_inff();
  float l_state = 0.0f;

  const int kv_tok0 = tid >> 3;
  const int kv_sub = tid & 7;
  const int kv_t_in_page = kv_tok0;
  const int kv_half_sub = kv_sub >> 2;
  const int kv_sub_in_blk = kv_sub & 3;
  const int kv_sw = kv_tok0 & 7;
  const int kv_c_first = (2 * kv_sub_in_blk + kv_half_sub) ^ kv_sw;
  const int kv_c_second = (2 * kv_sub_in_blk + (1 - kv_half_sub)) ^ kv_sw;
  const int kv_rope_c = kv_sub ^ kv_sw;

  const int* bt_row = block_table + (long long)seq * max_blocks;
  const int kv_end = min(kv_len, p1 << 4);

  auto load_kv_pair = [&](int p_pair) {
#pragma unroll
    for (int po = 0; po < 2; ++po) {
      const int p = p_pair + po;
      const int kv_tok = po * 16 + kv_tok0;
      const int kv_global_tok = (p << 4) + kv_t_in_page;
      if (kv_global_tok < kv_end) {
        const char* tslot = mla_page_ptr(kv_cache, bt_row[p], mla_idx) +
                            (long long)kv_t_in_page * MLA_SLOT_BYTES;
        const float4 sc4 = *reinterpret_cast<const float4*>(tslot + 640);
        const float sc_arr[4] = {sc4.x, sc4.y, sc4.z, sc4.w};
#pragma unroll
        for (int g = 0; g < 4; ++g) {
          uint4 b0, b1;
          mla_dequant_fp8x16_to_f16_u4(
              *reinterpret_cast<const uint4*>(tslot + g * 128 + kv_sub * 16), sc_arr[g], b0, b1);
          const int blk = 2 * g + kv_half_sub;
          uint4* dst_blk = sKV + (blk * 32 + kv_tok) * 8;
          dst_blk[kv_c_first] = kv_half_sub ? b1 : b0;
          dst_blk[kv_c_second] = kv_half_sub ? b0 : b1;
        }
        sKV[(8 * 32 + kv_tok) * 8 + kv_rope_c] = *reinterpret_cast<const uint4*>(tslot + 512 + kv_sub * 16);
      } else {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int g = 0; g < 4; ++g) {
          const int blk = 2 * g + kv_half_sub;
          uint4* dst_blk = sKV + (blk * 32 + kv_tok) * 8;
          dst_blk[kv_c_first] = z; dst_blk[kv_c_second] = z;
        }
        sKV[(8 * 32 + kv_tok) * 8 + kv_rope_c] = z;
      }
    }
  };

  const int g_mma = lane >> 2;
  const int tq_mma = lane & 3;
  const int b0_row_qk = (lane & 7) + 8 * (lane >> 4);
  const int b1_row_qk = 16 + b0_row_qk;
  const int b_row_qk_sw = b0_row_qk & 7;
  const int v_lane15 = lane & 15;
  const int v_lane_hi = lane >> 4;

  for (int p_pair = p0; p_pair < p1; p_pair += 2) {
    load_kv_pair(p_pair);
    __syncthreads();

    float s_acc[4][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f},
                         {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    uint32_t b0_c[4], b1_c[4];
    {
      const int b_c8_0 = ((lane >> 3) & 1) ^ b_row_qk_sw;
      mla_ldmatrix_x4(b0_c, sKV_base + ((((wk * 4) * 32 + b0_row_qk) * 8 + b_c8_0) << 4));
      mla_ldmatrix_x4(b1_c, sKV_base + ((((wk * 4) * 32 + b1_row_qk) * 8 + b_c8_0) << 4));
    }
#pragma unroll
    for (int s = 0; s < 16; ++s) {
      mla_mma_m16n8k16_f16(s_acc[0], q_reg[s], b0_c[0], b0_c[1]);
      mla_mma_m16n8k16_f16(s_acc[1], q_reg[s], b0_c[2], b0_c[3]);
      if (s + 1 < 16) {
        const int ns = s + 1;
        const int blk_n = wk * 4 + (ns >> 2);
        const int k16_n = ns & 3;
        const int b_c8_n = (2 * k16_n + ((lane >> 3) & 1)) ^ b_row_qk_sw;
        mla_ldmatrix_x4(b0_c, sKV_base + (((blk_n * 32 + b0_row_qk) * 8 + b_c8_n) << 4));
      }
      mla_mma_m16n8k16_f16(s_acc[2], q_reg[s], b1_c[0], b1_c[1]);
      mla_mma_m16n8k16_f16(s_acc[3], q_reg[s], b1_c[2], b1_c[3]);
      if (s + 1 < 16) {
        const int ns = s + 1;
        const int blk_n = wk * 4 + (ns >> 2);
        const int k16_n = ns & 3;
        const int b_c8_n = (2 * k16_n + ((lane >> 3) & 1)) ^ b_row_qk_sw;
        mla_ldmatrix_x4(b1_c, sKV_base + (((blk_n * 32 + b1_row_qk) * 8 + b_c8_n) << 4));
      }
    }
#pragma unroll
    for (int rs = 0; rs < 2; ++rs) {
      const int k16 = wk * 2 + rs;
      const int a_c8 = (2 * k16 + (lane >> 4)) ^ a_row_qk_sw;
      const int b_c8 = (2 * k16 + ((lane >> 3) & 1)) ^ b_row_qk_sw;
      uint32_t qa[4];
      mla_ldmatrix_x4(qa, sQR_base + ((a_row_qk * 8 + a_c8) << 4));
      mla_ldmatrix_x4(b0_c, sKV_base + (((8 * 32 + b0_row_qk) * 8 + b_c8) << 4));
      mla_ldmatrix_x4(b1_c, sKV_base + (((8 * 32 + b1_row_qk) * 8 + b_c8) << 4));
      mla_mma_m16n8k16_bf16(s_acc[0], qa, b0_c[0], b0_c[1]);
      mla_mma_m16n8k16_bf16(s_acc[1], qa, b0_c[2], b0_c[3]);
      mla_mma_m16n8k16_bf16(s_acc[2], qa, b1_c[0], b1_c[1]);
      mla_mma_m16n8k16_bf16(s_acc[3], qa, b1_c[2], b1_c[3]);
    }

    float4* red_mine = sReduce + ((wm * 2 + wk) * 2) * 32;
    float4* red_other = sReduce + ((wm * 2 + (wk ^ 1)) * 2) * 32;
    if (wk == 0) {
      red_mine[0 * 32 + lane] = make_float4(s_acc[0][2], s_acc[0][3], s_acc[1][2], s_acc[1][3]);
      red_mine[1 * 32 + lane] = make_float4(s_acc[2][2], s_acc[2][3], s_acc[3][2], s_acc[3][3]);
    } else {
      red_mine[0 * 32 + lane] = make_float4(s_acc[0][0], s_acc[0][1], s_acc[1][0], s_acc[1][1]);
      red_mine[1 * 32 + lane] = make_float4(s_acc[2][0], s_acc[2][1], s_acc[3][0], s_acc[3][1]);
    }
    mla_bar_sync_64_pair(wm);

    const float4 o0 = red_other[0 * 32 + lane];
    const float4 o1 = red_other[1 * 32 + lane];
    float v[8];
    if (wk == 0) {
      v[0] = (s_acc[0][0] + o0.x) * MLA_SCALE_LOG2E; v[1] = (s_acc[0][1] + o0.y) * MLA_SCALE_LOG2E;
      v[2] = (s_acc[1][0] + o0.z) * MLA_SCALE_LOG2E; v[3] = (s_acc[1][1] + o0.w) * MLA_SCALE_LOG2E;
      v[4] = (s_acc[2][0] + o1.x) * MLA_SCALE_LOG2E; v[5] = (s_acc[2][1] + o1.y) * MLA_SCALE_LOG2E;
      v[6] = (s_acc[3][0] + o1.z) * MLA_SCALE_LOG2E; v[7] = (s_acc[3][1] + o1.w) * MLA_SCALE_LOG2E;
    } else {
      v[0] = (s_acc[0][2] + o0.x) * MLA_SCALE_LOG2E; v[1] = (s_acc[0][3] + o0.y) * MLA_SCALE_LOG2E;
      v[2] = (s_acc[1][2] + o0.z) * MLA_SCALE_LOG2E; v[3] = (s_acc[1][3] + o0.w) * MLA_SCALE_LOG2E;
      v[4] = (s_acc[2][2] + o1.x) * MLA_SCALE_LOG2E; v[5] = (s_acc[2][3] + o1.y) * MLA_SCALE_LOG2E;
      v[6] = (s_acc[3][2] + o1.z) * MLA_SCALE_LOG2E; v[7] = (s_acc[3][3] + o1.w) * MLA_SCALE_LOG2E;
    }

    const int kv_tile_start = p_pair << 4;
    float alpha = 1.0f;
    uint4 my_p;
    if (kv_tile_start + 32 <= kv_end) {
      float rmax = fmaxf(fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3])),
                         fmaxf(fmaxf(v[4], v[5]), fmaxf(v[6], v[7])));
      rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
      rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
      const float m_new = fmaxf(m_state, rmax);
      alpha = (m_state == -__builtin_inff()) ? 0.0f : mla_fast_exp2(m_state - m_new);
      float p[8];
      float psum = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) { p[i] = mla_fast_exp2(v[i] - m_new); psum += p[i]; }
      psum += __shfl_xor_sync(0xffffffffu, psum, 1);
      psum += __shfl_xor_sync(0xffffffffu, psum, 2);
      l_state = fmaf(l_state, alpha, psum);
      m_state = m_new;
      my_p = make_uint4(mla_pack_f2_f16x2(p[0], p[1]), mla_pack_f2_f16x2(p[2], p[3]),
                        mla_pack_f2_f16x2(p[4], p[5]), mla_pack_f2_f16x2(p[6], p[7]));
    } else if (kv_tile_start < kv_end) {
      const int c_base = kv_tile_start + 2 * tq_mma;
      bool val_ok[8];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        val_ok[2 * nt + 0] = (c_base + nt * 8 + 0 < kv_end);
        val_ok[2 * nt + 1] = (c_base + nt * 8 + 1 < kv_end);
        if (!val_ok[2 * nt + 0]) v[2 * nt + 0] = -__builtin_inff();
        if (!val_ok[2 * nt + 1]) v[2 * nt + 1] = -__builtin_inff();
      }
      float rmax = fmaxf(fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3])),
                         fmaxf(fmaxf(v[4], v[5]), fmaxf(v[6], v[7])));
      rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
      rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
      const float m_new = fmaxf(m_state, rmax);
      alpha = (m_state == -__builtin_inff()) ? 0.0f : mla_fast_exp2(m_state - m_new);
      float p[8];
      float psum = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) { p[i] = val_ok[i] ? mla_fast_exp2(v[i] - m_new) : 0.0f; psum += p[i]; }
      psum += __shfl_xor_sync(0xffffffffu, psum, 1);
      psum += __shfl_xor_sync(0xffffffffu, psum, 2);
      l_state = fmaf(l_state, alpha, psum);
      m_state = m_new;
      my_p = make_uint4(mla_pack_f2_f16x2(p[0], p[1]), mla_pack_f2_f16x2(p[2], p[3]),
                        mla_pack_f2_f16x2(p[4], p[5]), mla_pack_f2_f16x2(p[6], p[7]));
    } else {
      my_p = make_uint4(0u, 0u, 0u, 0u);
    }

    sP_u4[(wm * 2 + wk) * 32 + lane] = my_p;
    if (tq_mma == 0) sAlpha[(wm * 2 + wk) * 8 + g_mma] = alpha;
    mla_bar_sync_64_pair(wm);

    const float alpha_lo = sAlpha[(wm * 2 + 0) * 8 + g_mma];
    const float alpha_hi = sAlpha[(wm * 2 + 1) * 8 + g_mma];
    if (!__all_sync(0xffffffffu, alpha_lo == 1.0f && alpha_hi == 1.0f)) {
#pragma unroll
      for (int nt = 0; nt < 32; ++nt) {
        o_acc[nt][0] *= alpha_lo; o_acc[nt][1] *= alpha_lo;
        o_acc[nt][2] *= alpha_hi; o_acc[nt][3] *= alpha_hi;
      }
    }

    if (p_pair + 2 < p1) {
#pragma unroll
      for (int po = 0; po < 2; ++po) {
        const int p_nxt = p_pair + 2 + po;
        if (((p_nxt << 4) + kv_t_in_page) < kv_end) {
          const char* tslot = mla_page_ptr(kv_cache, bt_row[p_nxt], mla_idx) +
                              (long long)kv_t_in_page * MLA_SLOT_BYTES;
          if (kv_sub < 5) {
            asm volatile("prefetch.global.L1 [%0];" :: "l"(tslot + kv_sub * 128));
          } else if (kv_sub == 5) {
            asm volatile("prefetch.global.L1 [%0];" :: "l"(tslot + 640));
          }
        }
      }
    }

    const uint4 other_p = sP_u4[(wm * 2 + (wk ^ 1)) * 32 + lane];
    const uint4 p_lo = (wk == 0) ? my_p : other_p;
    const uint4 p_hi = (wk == 0) ? other_p : my_p;

#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const uint32_t a[4] = {
          (ks == 0) ? p_lo.x : p_lo.z,
          (ks == 0) ? p_hi.x : p_hi.z,
          (ks == 0) ? p_lo.y : p_lo.w,
          (ks == 0) ? p_hi.y : p_hi.w,
      };
      const int v_row = ks * 16 + v_lane15;
      const int v_sw = v_row & 7;
      uint32_t b_cur[4], b_nxt[4];
      mla_ldmatrix_x4_trans(b_cur, sKV_base + ((((wk * 4) * 32 + v_row) * 8 + (v_lane_hi ^ v_sw)) << 4));
#pragma unroll
      for (int step = 0; step < 16; ++step) {
        const int nt = step * 2;
        if (step + 1 < 16) {
          const int ns = step + 1;
          const int blk_n = wk * 4 + (ns >> 2);
          const int n16_n = ns & 3;
          const int v_c8_n = (2 * n16_n + v_lane_hi) ^ v_sw;
          mla_ldmatrix_x4_trans(b_nxt, sKV_base + (((blk_n * 32 + v_row) * 8 + v_c8_n) << 4));
        }
        mla_mma_m16n8k16_f16(o_acc[nt],     a, b_cur[0], b_cur[1]);
        mla_mma_m16n8k16_f16(o_acc[nt + 1], a, b_cur[2], b_cur[3]);
        if (step + 1 < 16) {
          b_cur[0] = b_nxt[0]; b_cur[1] = b_nxt[1]; b_cur[2] = b_nxt[2]; b_cur[3] = b_nxt[3];
        }
      }
    }
    if (p_pair + 2 < p1) __syncthreads();
  }

  if (tq_mma == 0) {
    const int h = wm * 16 + wk * 8 + g_mma;
    const long long ml_idx = ((long long)seq * MLA_H + h) * num_splits + sp;
    partial_m[ml_idx] = (l_state > 0.0f) ? (m_state * MLA_LN2) : -__builtin_inff();
    partial_l[ml_idx] = l_state;
  }
  const int h_lo = wm * 16 + g_mma;
  const int h_hi = h_lo + 8;
  const int d_base = wk * 256 + 2 * tq_mma;
  float* dst_lo = partial_o + (((long long)seq * MLA_H + h_lo) * num_splits + sp) * MLA_LAT + d_base;
  float* dst_hi = partial_o + (((long long)seq * MLA_H + h_hi) * num_splits + sp) * MLA_LAT + d_base;
#pragma unroll
  for (int nt = 0; nt < 32; ++nt) {
    *reinterpret_cast<float2*>(dst_lo + nt * 8) = make_float2(o_acc[nt][0], o_acc[nt][1]);
    *reinterpret_cast<float2*>(dst_hi + nt * 8) = make_float2(o_acc[nt][2], o_acc[nt][3]);
  }
  mla_pdl_launch_dependents();
}

// Grid: [rows_per_seq / 2, seqs, num_splits], Block: [256, 1, 1], Dynamic SMEM: 94464 B, PDL.
extern "C" __global__ __launch_bounds__(256, 1) void mla_attn_fp8_split_tc_m64(
    const bf16* __restrict__ q_abs,          // [seqs * rows_per_seq, 32, 576]
    const void* __restrict__ kv_cache,
    const int* __restrict__ block_table,     // [seqs, max_blocks]
    const long long* __restrict__ positions, // [seqs * rows_per_seq]
    float* __restrict__ partial_o,           // [seqs * rows_per_seq, 32, num_splits, 512]
    float* __restrict__ partial_m,           // [seqs * rows_per_seq, 32, num_splits]
    float* __restrict__ partial_l,           // [seqs * rows_per_seq, 32, num_splits]
    int seqs,
    int rows_per_seq,
    int mla_idx,
    int max_blocks,
    int num_splits) {
  const int r_grp = blockIdx.x;
  const int seq = blockIdx.y;
  const int sp = blockIdx.z;
  const int r0 = seq * rows_per_seq + r_grp * 2;
  if (seq >= seqs || sp >= num_splits || r_grp * 2 >= rows_per_seq) return;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int wm = wid >> 1;
  const int wk = wid & 1;

  const int pos0 = static_cast<int>(positions[r0]);
  const int pos1 = static_cast<int>(positions[r0 + 1]);
  const int max_kv_len = max(pos0, pos1) + 1;
  const int total_pages = (max_kv_len > 0) ? ((max_kv_len + MLA_PAGE - 1) >> 4) : 0;
  const int pages_per_split = (total_pages + num_splits - 1) / num_splits;
  const int p0 = sp * pages_per_split;
  const int p1 = min(total_pages, p0 + pages_per_split);

  if (p0 >= p1) {
    if (tid < 64) {
      const int qb = tid >> 5;
      const int h = tid & 31;
      const long long ml_idx = ((long long)(r0 + qb) * MLA_H + h) * num_splits + sp;
      partial_m[ml_idx] = -__builtin_inff();
      partial_l[ml_idx] = 0.0f;
    }
    mla_pdl_launch_dependents();
    return;
  }

  const int my_pos = (wm < 2) ? pos0 : pos1;
  const int kv_end = min(max_kv_len, p1 << 4);
  const int my_end = min(my_pos + 1, kv_end);

  extern __shared__ __align__(128) uint8_t smem_v2[];
  uint4* sKV = reinterpret_cast<uint4*>(smem_v2);                       // [2][9][32][8] = 73728 B
  float4* sReduce = reinterpret_cast<float4*>(sKV + 2 * 9 * 32 * 8);    // [4][2][2][32] = 8192 B
  uint4* sP_u4 = reinterpret_cast<uint4*>(sReduce + 4 * 2 * 2 * 32);    // [4][2][32] = 4096 B
  float* sAlpha = reinterpret_cast<float*>(sP_u4 + 4 * 2 * 32);         // [4][2][8] = 256 B
  uint4* sQ_rope = reinterpret_cast<uint4*>(sAlpha + 4 * 2 * 8);        // [64][8] = 8192 B

  const uint32_t sKV0_base = static_cast<uint32_t>(__cvta_generic_to_shared(sKV));

  mla_pdl_wait();

  {
    const int m_loc = tid >> 3;
    const int c8 = tid & 7;
    const int c8_swiz = c8 ^ (m_loc & 7);
#pragma unroll
    for (int qb = 0; qb < 2; ++qb) {
      uint4* dst_buf = sKV + qb * (9 * 32 * 8);
      const bf16* q_ptr = q_abs + ((long long)(r0 + qb) * MLA_H + m_loc) * MLA_KVDIM + c8 * 8;
#pragma unroll
      for (int blk = 0; blk < 8; ++blk)
        dst_buf[(blk * 32 + m_loc) * 8 + c8_swiz] =
            mla_bf16u4_to_f16u4_safe(*reinterpret_cast<const uint4*>(q_ptr + blk * 64));
      sQ_rope[(qb * 32 + m_loc) * 8 + c8_swiz] = *reinterpret_cast<const uint4*>(q_ptr + 8 * 64);
    }
  }
  __syncthreads();

  const int q_buf = wm >> 1;
  const int a_row_qk = (wm & 1) * 16 + (lane & 15);
  const int a_row_qk_sw = a_row_qk & 7;
  const uint32_t q_src_base = sKV0_base + (q_buf ? 36864u : 0u);

  uint32_t q_reg[16][4];
#pragma unroll
  for (int s = 0; s < 16; ++s) {
    const int blk = wk * 4 + (s >> 2);
    const int k16 = s & 3;
    const int a_c8 = (2 * k16 + (lane >> 4)) ^ a_row_qk_sw;
    mla_ldmatrix_x4(q_reg[s], q_src_base + (((blk * 32 + a_row_qk) * 8 + a_c8) << 4));
  }
  __syncthreads();

  float o_acc[32][4];
#pragma unroll
  for (int nt = 0; nt < 32; ++nt) {
    o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f; o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
  }
  float m_state = -__builtin_inff();
  float l_state = 0.0f;

  const int kv_tok = tid >> 3;
  const int kv_sub = tid & 7;
  const int kv_page_off = kv_tok >> 4;
  const int kv_t_in_page = kv_tok & 15;
  const int kv_half_sub = kv_sub >> 2;
  const int kv_sub_in_blk = kv_sub & 3;
  const int kv_sw = kv_tok & 7;
  const int kv_c_first = (2 * kv_sub_in_blk + kv_half_sub) ^ kv_sw;
  const int kv_c_second = (2 * kv_sub_in_blk + (1 - kv_half_sub)) ^ kv_sw;
  const int kv_rope_c = kv_sub ^ kv_sw;

  const int* bt_row = block_table + (long long)seq * max_blocks;

  auto get_tslot = [&](int p_pair) -> const char* {
    const int p = p_pair + kv_page_off;
    const int kv_global_tok = (p << 4) + kv_t_in_page;
    if (kv_global_tok < kv_end) {
      return mla_page_ptr(kv_cache, bt_row[p], mla_idx) +
             (long long)kv_t_in_page * MLA_SLOT_BYTES;
    }
    return nullptr;
  };

  auto dequant_store_group = [&](uint4* dst_kv, int g, uint4 raw_g, float sc) {
    uint4 b0, b1;
    mla_dequant_fp8x16_to_f16_u4(raw_g, sc, b0, b1);
    const int blk = 2 * g + kv_half_sub;
    uint4* dst_blk = dst_kv + (blk * 32 + kv_tok) * 8;
    dst_blk[kv_c_first] = kv_half_sub ? b1 : b0;
    dst_blk[kv_c_second] = kv_half_sub ? b0 : b1;
  };

  {
    const char* tslot = get_tslot(p0);
    if (tslot) {
      const float4 sc4 = *reinterpret_cast<const float4*>(tslot + 640);
      dequant_store_group(sKV, 0, *reinterpret_cast<const uint4*>(tslot + 0 * 128 + kv_sub * 16), sc4.x);
      dequant_store_group(sKV, 1, *reinterpret_cast<const uint4*>(tslot + 1 * 128 + kv_sub * 16), sc4.y);
      dequant_store_group(sKV, 2, *reinterpret_cast<const uint4*>(tslot + 2 * 128 + kv_sub * 16), sc4.z);
      dequant_store_group(sKV, 3, *reinterpret_cast<const uint4*>(tslot + 3 * 128 + kv_sub * 16), sc4.w);
      sKV[(8 * 32 + kv_tok) * 8 + kv_rope_c] = *reinterpret_cast<const uint4*>(tslot + 512 + kv_sub * 16);
    } else {
      const uint4 z = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const int blk = 2 * g + kv_half_sub;
        uint4* dst_blk = sKV + (blk * 32 + kv_tok) * 8;
        dst_blk[kv_c_first] = z; dst_blk[kv_c_second] = z;
      }
      sKV[(8 * 32 + kv_tok) * 8 + kv_rope_c] = z;
    }
    __syncthreads();
  }

  const int g_mma = lane >> 2;
  const int tq_mma = lane & 3;
  const int b0_row_qk = (lane & 7) + 8 * (lane >> 4);
  const int b1_row_qk = 16 + b0_row_qk;
  const int b_row_qk_sw = b0_row_qk & 7;
  const int v_lane15 = lane & 15;
  const int v_lane_hi = lane >> 4;

  for (int p_pair = p0; p_pair < p1; p_pair += 2) {
    const int cur = ((p_pair - p0) >> 1) & 1;
    const uint32_t cur_base = sKV0_base + (cur ? 36864u : 0u);

    float s_acc[4][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f},
                         {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    uint32_t b0_c[4], b1_c[4];
    {
      const int b_c8_0 = ((lane >> 3) & 1) ^ b_row_qk_sw;
      mla_ldmatrix_x4(b0_c, cur_base + ((((wk * 4) * 32 + b0_row_qk) * 8 + b_c8_0) << 4));
      mla_ldmatrix_x4(b1_c, cur_base + ((((wk * 4) * 32 + b1_row_qk) * 8 + b_c8_0) << 4));
    }
#pragma unroll
    for (int s = 0; s < 16; ++s) {
      mla_mma_m16n8k16_f16(s_acc[0], q_reg[s], b0_c[0], b0_c[1]);
      mla_mma_m16n8k16_f16(s_acc[1], q_reg[s], b0_c[2], b0_c[3]);
      if (s + 1 < 16) {
        const int ns = s + 1;
        const int blk_n = wk * 4 + (ns >> 2);
        const int k16_n = ns & 3;
        const int b_c8_n = (2 * k16_n + ((lane >> 3) & 1)) ^ b_row_qk_sw;
        mla_ldmatrix_x4(b0_c, cur_base + (((blk_n * 32 + b0_row_qk) * 8 + b_c8_n) << 4));
      }
      mla_mma_m16n8k16_f16(s_acc[2], q_reg[s], b1_c[0], b1_c[1]);
      mla_mma_m16n8k16_f16(s_acc[3], q_reg[s], b1_c[2], b1_c[3]);
      if (s + 1 < 16) {
        const int ns = s + 1;
        const int blk_n = wk * 4 + (ns >> 2);
        const int k16_n = ns & 3;
        const int b_c8_n = (2 * k16_n + ((lane >> 3) & 1)) ^ b_row_qk_sw;
        mla_ldmatrix_x4(b1_c, cur_base + (((blk_n * 32 + b1_row_qk) * 8 + b_c8_n) << 4));
      }
    }
#pragma unroll
    for (int rs = 0; rs < 2; ++rs) {
      const int k16 = wk * 2 + rs;
      const int a_c8 = (2 * k16 + (lane >> 4)) ^ a_row_qk_sw;
      const int b_c8 = (2 * k16 + ((lane >> 3) & 1)) ^ b_row_qk_sw;
      uint32_t qa[4];
      mla_ldmatrix_x4(qa, (sKV0_base + 86272u) + (((q_buf * 32 + a_row_qk) * 8 + a_c8) << 4));
      mla_ldmatrix_x4(b0_c, cur_base + (((8 * 32 + b0_row_qk) * 8 + b_c8) << 4));
      mla_ldmatrix_x4(b1_c, cur_base + (((8 * 32 + b1_row_qk) * 8 + b_c8) << 4));
      mla_mma_m16n8k16_bf16(s_acc[0], qa, b0_c[0], b0_c[1]);
      mla_mma_m16n8k16_bf16(s_acc[1], qa, b0_c[2], b0_c[3]);
      mla_mma_m16n8k16_bf16(s_acc[2], qa, b1_c[0], b1_c[1]);
      mla_mma_m16n8k16_bf16(s_acc[3], qa, b1_c[2], b1_c[3]);
    }

    float4* red_mine = sReduce + ((wm * 2 + wk) * 2) * 32;
    float4* red_other = sReduce + ((wm * 2 + (wk ^ 1)) * 2) * 32;
    if (wk == 0) {
      red_mine[0 * 32 + lane] = make_float4(s_acc[0][2], s_acc[0][3], s_acc[1][2], s_acc[1][3]);
      red_mine[1 * 32 + lane] = make_float4(s_acc[2][2], s_acc[2][3], s_acc[3][2], s_acc[3][3]);
    } else {
      red_mine[0 * 32 + lane] = make_float4(s_acc[0][0], s_acc[0][1], s_acc[1][0], s_acc[1][1]);
      red_mine[1 * 32 + lane] = make_float4(s_acc[2][0], s_acc[2][1], s_acc[3][0], s_acc[3][1]);
    }
    mla_bar_sync_64_pair(wm);

    const float4 o0 = red_other[0 * 32 + lane];
    const float4 o1 = red_other[1 * 32 + lane];
    float v[8];
    if (wk == 0) {
      v[0] = (s_acc[0][0] + o0.x) * MLA_SCALE_LOG2E; v[1] = (s_acc[0][1] + o0.y) * MLA_SCALE_LOG2E;
      v[2] = (s_acc[1][0] + o0.z) * MLA_SCALE_LOG2E; v[3] = (s_acc[1][1] + o0.w) * MLA_SCALE_LOG2E;
      v[4] = (s_acc[2][0] + o1.x) * MLA_SCALE_LOG2E; v[5] = (s_acc[2][1] + o1.y) * MLA_SCALE_LOG2E;
      v[6] = (s_acc[3][0] + o1.z) * MLA_SCALE_LOG2E; v[7] = (s_acc[3][1] + o1.w) * MLA_SCALE_LOG2E;
    } else {
      v[0] = (s_acc[0][2] + o0.x) * MLA_SCALE_LOG2E; v[1] = (s_acc[0][3] + o0.y) * MLA_SCALE_LOG2E;
      v[2] = (s_acc[1][2] + o0.z) * MLA_SCALE_LOG2E; v[3] = (s_acc[1][3] + o0.w) * MLA_SCALE_LOG2E;
      v[4] = (s_acc[2][2] + o1.x) * MLA_SCALE_LOG2E; v[5] = (s_acc[2][3] + o1.y) * MLA_SCALE_LOG2E;
      v[6] = (s_acc[3][2] + o1.z) * MLA_SCALE_LOG2E; v[7] = (s_acc[3][3] + o1.w) * MLA_SCALE_LOG2E;
    }

    const int kv_tile_start = p_pair << 4;
    float alpha = 1.0f;
    uint4 my_p;
    if (kv_tile_start + 32 <= my_end) {
      float rmax = fmaxf(fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3])),
                         fmaxf(fmaxf(v[4], v[5]), fmaxf(v[6], v[7])));
      rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
      rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
      const float m_new = fmaxf(m_state, rmax);
      alpha = (m_state == -__builtin_inff()) ? 0.0f : mla_fast_exp2(m_state - m_new);
      float p[8];
      float psum = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) { p[i] = mla_fast_exp2(v[i] - m_new); psum += p[i]; }
      psum += __shfl_xor_sync(0xffffffffu, psum, 1);
      psum += __shfl_xor_sync(0xffffffffu, psum, 2);
      l_state = fmaf(l_state, alpha, psum);
      m_state = m_new;
      my_p = make_uint4(mla_pack_f2_f16x2(p[0], p[1]), mla_pack_f2_f16x2(p[2], p[3]),
                        mla_pack_f2_f16x2(p[4], p[5]), mla_pack_f2_f16x2(p[6], p[7]));
    } else if (kv_tile_start < my_end) {
      const int c_base = kv_tile_start + 2 * tq_mma;
      bool val_ok[8];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        val_ok[2 * nt + 0] = (c_base + nt * 8 + 0 < my_end);
        val_ok[2 * nt + 1] = (c_base + nt * 8 + 1 < my_end);
        if (!val_ok[2 * nt + 0]) v[2 * nt + 0] = -__builtin_inff();
        if (!val_ok[2 * nt + 1]) v[2 * nt + 1] = -__builtin_inff();
      }
      float rmax = fmaxf(fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3])),
                         fmaxf(fmaxf(v[4], v[5]), fmaxf(v[6], v[7])));
      rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
      rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
      const float m_new = fmaxf(m_state, rmax);
      alpha = (m_state == -__builtin_inff()) ? 0.0f : mla_fast_exp2(m_state - m_new);
      float p[8];
      float psum = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) { p[i] = val_ok[i] ? mla_fast_exp2(v[i] - m_new) : 0.0f; psum += p[i]; }
      psum += __shfl_xor_sync(0xffffffffu, psum, 1);
      psum += __shfl_xor_sync(0xffffffffu, psum, 2);
      l_state = fmaf(l_state, alpha, psum);
      m_state = m_new;
      my_p = make_uint4(mla_pack_f2_f16x2(p[0], p[1]), mla_pack_f2_f16x2(p[2], p[3]),
                        mla_pack_f2_f16x2(p[4], p[5]), mla_pack_f2_f16x2(p[6], p[7]));
    } else {
      my_p = make_uint4(0u, 0u, 0u, 0u);
    }

    sP_u4[(wm * 2 + wk) * 32 + lane] = my_p;
    if (tq_mma == 0) sAlpha[(wm * 2 + wk) * 8 + g_mma] = alpha;
    mla_bar_sync_64_pair(wm);

    const float alpha_lo = sAlpha[(wm * 2 + 0) * 8 + g_mma];
    const float alpha_hi = sAlpha[(wm * 2 + 1) * 8 + g_mma];
    if (!__all_sync(0xffffffffu, alpha_lo == 1.0f && alpha_hi == 1.0f)) {
#pragma unroll
      for (int nt = 0; nt < 32; ++nt) {
        o_acc[nt][0] *= alpha_lo; o_acc[nt][1] *= alpha_lo;
        o_acc[nt][2] *= alpha_hi; o_acc[nt][3] *= alpha_hi;
      }
    }

    const bool has_next = (p_pair + 2 < p1);
    if (has_next) {
      const char* pf_tslot = get_tslot(p_pair + 2);
      if (pf_tslot) {
        if (kv_sub < 5) {
          asm volatile("prefetch.global.L1 [%0];" :: "l"(pf_tslot + kv_sub * 128));
        } else if (kv_sub == 5) {
          asm volatile("prefetch.global.L1 [%0];" :: "l"(pf_tslot + 640));
        }
      }
    }

    {
      const uint4 other_p = sP_u4[(wm * 2 + (wk ^ 1)) * 32 + lane];
      const uint4 p_lo = (wk == 0) ? my_p : other_p;
      const uint4 p_hi = (wk == 0) ? other_p : my_p;
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const uint32_t a[4] = {
            (ks == 0) ? p_lo.x : p_lo.z,
            (ks == 0) ? p_hi.x : p_hi.z,
            (ks == 0) ? p_lo.y : p_lo.w,
            (ks == 0) ? p_hi.y : p_hi.w,
        };
        const int v_row = ks * 16 + v_lane15;
        const int v_sw = v_row & 7;
        uint32_t b_cur[4], b_nxt[4];
        mla_ldmatrix_x4_trans(b_cur, cur_base + ((((wk * 4) * 32 + v_row) * 8 + (v_lane_hi ^ v_sw)) << 4));
#pragma unroll
        for (int step = 0; step < 16; ++step) {
          const int nt = step * 2;
          if (step + 1 < 16) {
            const int ns = step + 1;
            const int blk_n = wk * 4 + (ns >> 2);
            const int n16_n = ns & 3;
            const int v_c8_n = (2 * n16_n + v_lane_hi) ^ v_sw;
            mla_ldmatrix_x4_trans(b_nxt, cur_base + (((blk_n * 32 + v_row) * 8 + v_c8_n) << 4));
          }
          mla_mma_m16n8k16_f16(o_acc[nt],     a, b_cur[0], b_cur[1]);
          mla_mma_m16n8k16_f16(o_acc[nt + 1], a, b_cur[2], b_cur[3]);
          if (step + 1 < 16) {
            b_cur[0] = b_nxt[0]; b_cur[1] = b_nxt[1]; b_cur[2] = b_nxt[2]; b_cur[3] = b_nxt[3];
          }
        }
      }
    }

    if (has_next) {
      uint4* nxt_kv = sKV + (cur ^ 1) * (9 * 32 * 8);
      const char* nxt_tslot = get_tslot(p_pair + 2);
      if (nxt_tslot) {
        const float4 sc4 = *reinterpret_cast<const float4*>(nxt_tslot + 640);
        dequant_store_group(nxt_kv, 0, *reinterpret_cast<const uint4*>(nxt_tslot + 0 * 128 + kv_sub * 16), sc4.x);
        dequant_store_group(nxt_kv, 1, *reinterpret_cast<const uint4*>(nxt_tslot + 1 * 128 + kv_sub * 16), sc4.y);
        dequant_store_group(nxt_kv, 2, *reinterpret_cast<const uint4*>(nxt_tslot + 2 * 128 + kv_sub * 16), sc4.z);
        dequant_store_group(nxt_kv, 3, *reinterpret_cast<const uint4*>(nxt_tslot + 3 * 128 + kv_sub * 16), sc4.w);
        nxt_kv[(8 * 32 + kv_tok) * 8 + kv_rope_c] = *reinterpret_cast<const uint4*>(nxt_tslot + 512 + kv_sub * 16);
      } else {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int g = 0; g < 4; ++g) {
          const int blk = 2 * g + kv_half_sub;
          uint4* dst_blk = nxt_kv + (blk * 32 + kv_tok) * 8;
          dst_blk[kv_c_first] = z; dst_blk[kv_c_second] = z;
        }
        nxt_kv[(8 * 32 + kv_tok) * 8 + kv_rope_c] = z;
      }
      __syncthreads();
    }
  }

  const int my_r = r0 + (wm >> 1);
  if (tq_mma == 0) {
    const int h = (wm & 1) * 16 + wk * 8 + g_mma;
    const long long ml_idx = ((long long)my_r * MLA_H + h) * num_splits + sp;
    partial_m[ml_idx] = (l_state > 0.0f) ? (m_state * MLA_LN2) : -__builtin_inff();
    partial_l[ml_idx] = l_state;
  }
  const int h_lo = (wm & 1) * 16 + g_mma;
  const int h_hi = h_lo + 8;
  const int d_base = wk * 256 + 2 * tq_mma;
  float* dst_lo = partial_o + (((long long)my_r * MLA_H + h_lo) * num_splits + sp) * MLA_LAT + d_base;
  float* dst_hi = partial_o + (((long long)my_r * MLA_H + h_hi) * num_splits + sp) * MLA_LAT + d_base;
#pragma unroll
  for (int nt = 0; nt < 32; ++nt) {
    *reinterpret_cast<float2*>(dst_lo + nt * 8) = make_float2(o_acc[nt][0], o_acc[nt][1]);
    *reinterpret_cast<float2*>(dst_hi + nt * 8) = make_float2(o_acc[nt][2], o_acc[nt][3]);
  }
  mla_pdl_launch_dependents();
}

// Vectorized PDL Split-KV Reduce (float4 LDG.128, up to 64 splits).
// Grid: [rows, 32, 1], Block: [128, 1, 1]
extern "C" __global__ __launch_bounds__(128, 4) void mla_attn_fp8_reduce_vec_pdl(
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    bf16* __restrict__ o_lat,
    int rows,
    int num_splits) {
  const int row = blockIdx.x;
  const int h = blockIdx.y;
  const int tid = threadIdx.x;
  if (row >= rows || h >= MLA_H) return;

  __shared__ float s_w[128];
  __shared__ float s_inv_l;

  const long long ml_base = ((long long)row * MLA_H + h) * num_splits;
  mla_pdl_wait();

  if (tid < 32) {
    float m_loc = -__builtin_inff();
    for (int sp = tid; sp < num_splits; sp += 32) {
      m_loc = fmaxf(m_loc, partial_m[ml_base + sp]);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m_loc = fmaxf(m_loc, __shfl_xor_sync(0xffffffffu, m_loc, o));

    float l_loc = 0.0f;
    for (int sp = tid; sp < num_splits; sp += 32) {
      const float ls = partial_l[ml_base + sp];
      const float w = (ls > 0.0f) ? expf(partial_m[ml_base + sp] - m_loc) : 0.0f;
      s_w[sp] = w;
      l_loc += ls * w;
    }
    l_loc = warp_sum(l_loc);
    if (tid == 0) {
      s_inv_l = (l_loc > 0.0f) ? (1.0f / l_loc) : 0.0f;
    }
  }
  __syncthreads();

  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  const float* po_base = partial_o + ml_base * MLA_LAT + tid * 4;
  for (int sp = 0; sp < num_splits; ++sp) {
    const float w = s_w[sp];
    if (w != 0.0f) {
      const float4 v = *reinterpret_cast<const float4*>(po_base + (long long)sp * MLA_LAT);
      acc.x = fmaf(w, v.x, acc.x);
      acc.y = fmaf(w, v.y, acc.y);
      acc.z = fmaf(w, v.z, acc.z);
      acc.w = fmaf(w, v.w, acc.w);
    }
  }
  const float inv_l = s_inv_l;
  uint2 out_u2;
  __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&out_u2);
  o2[0] = __floats2bfloat162_rn(acc.x * inv_l, acc.y * inv_l);
  o2[1] = __floats2bfloat162_rn(acc.z * inv_l, acc.w * inv_l);
  *reinterpret_cast<uint2*>(o_lat + ((long long)row * MLA_H + h) * MLA_LAT + tid * 4) = out_u2;
  mla_pdl_launch_dependents();
}

// Tensor Core MMA Q absorb (m16n8k16, 48 KB SMEM = 2 CTAs/SM, PDL weight preload).
// Grid: [4, ceil(rows / 64), 32], Block: [256, 1, 1]
extern "C" __global__ __launch_bounds__(256, 2) void mla_q_absorb_tc(
    const bf16* __restrict__ q_proj, // [rows, 32, 192]
    const bf16* __restrict__ kv_b_w, // [32, 256, 512]
    bf16* __restrict__ q_abs,        // [rows, 32, 576]
    int rows) {
  const int cs_idx = blockIdx.x;
  const int r0 = blockIdx.y * 64;
  const int h = blockIdx.z;
  const int r_cnt = min(64, rows - r0);
  if (h >= MLA_H || cs_idx >= 4 || r_cnt <= 0) return;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int c0 = cs_idx * 128;

  __shared__ __align__(128) uint4 sQ[2 * 64 * 8];
  __shared__ __align__(128) uint4 sW[2 * 128 * 8];

  const bf16* w_base = kv_b_w + (long long)h * (256LL * MLA_LAT) + c0;
  uint4 wv[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int idx = tid + i * 256;
    const int d = idx >> 4;
    const int c8 = idx & 15;
    wv[i] = *reinterpret_cast<const uint4*>(w_base + (long long)d * MLA_LAT + c8 * 8);
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int idx = tid + i * 256;
    const int d = idx >> 4;
    const int c8 = idx & 15;
    sW[((c8 >> 3) * 128 + d) * 8 + ((c8 & 7) ^ (d & 7))] = wv[i];
  }

  mla_pdl_wait();

  uint4 qv[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int idx = tid + i * 256;
    const int r = idx >> 4;
    const int k8 = idx & 15;
    qv[i] = (r < r_cnt)
        ? *reinterpret_cast<const uint4*>(q_proj + ((long long)(r0 + r) * MLA_H + h) * MLA_QK + k8 * 8)
        : make_uint4(0u, 0u, 0u, 0u);
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int idx = tid + i * 256;
    const int r = idx >> 4;
    const int k8 = idx & 15;
    sQ[((k8 >> 3) * 64 + r) * 8 + ((k8 & 7) ^ (r & 7))] = qv[i];
  }
  __syncthreads();

  const uint32_t sQ_base = static_cast<uint32_t>(__cvta_generic_to_shared(sQ));
  const uint32_t sW_base = static_cast<uint32_t>(__cvta_generic_to_shared(sW));

  const int w_blk = wid >> 2;
  const int w_n16 = wid & 3;
  const int l15 = lane & 15;
  const int l_hi = lane >> 4;
  uint32_t bw[8][4];
#pragma unroll
  for (int ks = 0; ks < 8; ++ks) {
    const int d_row = ks * 16 + l15;
    const int c8 = (2 * w_n16 + l_hi) ^ (d_row & 7);
    mla_ldmatrix_x4_trans(bw[ks], sW_base + (((w_blk * 128 + d_row) * 8 + c8) << 4));
  }

  const int tiles = (r_cnt + 15) >> 4;
  const int g_mma = lane >> 2;
  const int tq_mma = lane & 3;

  for (int mt = 0; mt < tiles; ++mt) {
    float c_acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      const int k_blk = ks >> 2;
      const int k16 = ks & 3;
      const int q_row = mt * 16 + l15;
      const int q_c8 = (2 * k16 + l_hi) ^ (q_row & 7);
      uint32_t a[4];
      mla_ldmatrix_x4(a, sQ_base + (((k_blk * 64 + q_row) * 8 + q_c8) << 4));
      mla_mma_m16n8k16_bf16(c_acc[0], a, bw[ks][0], bw[ks][1]);
      mla_mma_m16n8k16_bf16(c_acc[1], a, bw[ks][2], bw[ks][3]);
    }
    const int r_lo = mt * 16 + g_mma;
    const int r_hi = r_lo + 8;
    const int col_off = c0 + wid * 16 + 2 * tq_mma;
    if (r_lo < r_cnt) {
      bf16* dst = q_abs + ((long long)(r0 + r_lo) * MLA_H + h) * MLA_KVDIM + col_off;
      *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(c_acc[0][0], c_acc[0][1]);
      *reinterpret_cast<__nv_bfloat162*>(dst + 8) = __floats2bfloat162_rn(c_acc[1][0], c_acc[1][1]);
    }
    if (r_hi < r_cnt) {
      bf16* dst = q_abs + ((long long)(r0 + r_hi) * MLA_H + h) * MLA_KVDIM + col_off;
      *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(c_acc[0][2], c_acc[0][3]);
      *reinterpret_cast<__nv_bfloat162*>(dst + 8) = __floats2bfloat162_rn(c_acc[1][2], c_acc[1][3]);
    }
  }
  mla_pdl_launch_dependents();
}

// Tensor Core MMA V up-projection + head-wise sigmoid gate (16 KB SMEM = 4 CTAs/SM, PDL).
// Grid: [2, ceil(rows / 64), 32], Block: [256, 1, 1]
extern "C" __global__ __launch_bounds__(256, 4) void mla_v_up_gate_tc(
    const bf16* __restrict__ o_lat,  // [rows, 32, 512]
    const bf16* __restrict__ kv_b_w, // [32, 256, 512]
    const bf16* __restrict__ g_raw,  // [rows, 32]
    bf16* __restrict__ out,          // [rows, 32, 128]
    int rows) {
  const int n_half = blockIdx.x;
  const int r0 = blockIdx.y * 64;
  const int h = blockIdx.z;
  const int r_cnt = min(64, rows - r0);
  if (h >= MLA_H || n_half >= 2 || r_cnt <= 0) return;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int wm = wid >> 1;
  const int wn = wid & 1;
  const int dv0 = n_half * 64;

  __shared__ __align__(128) uint4 sA[64 * 8];
  __shared__ __align__(128) uint4 sB[64 * 8];
  const uint32_t sA_base = static_cast<uint32_t>(__cvta_generic_to_shared(sA));
  const uint32_t sB_base = static_cast<uint32_t>(__cvta_generic_to_shared(sB));

  float c_acc[4][4] = {
      {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f},
      {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f},
  };

  const int row_ld0 = tid >> 3;
  const int row_ld1 = row_ld0 + 32;
  const int k8 = tid & 7;
  const int sw0 = k8 ^ (row_ld0 & 7);
  const int sw1 = k8 ^ (row_ld1 & 7);

  const bf16* w_base = kv_b_w + ((long long)h * 256LL + MLA_NOPE + dv0) * MLA_LAT;
  const int a_row = wm * 16 + (lane & 15);
  const int a_sw = a_row & 7;
  const int b0_row = wn * 32 + (lane & 7) + 8 * (lane >> 4);
  const int b1_row = b0_row + 16;
  const int b_sw = b0_row & 7;

  uint4 wb0 = *reinterpret_cast<const uint4*>(w_base + (long long)row_ld0 * MLA_LAT + k8 * 8);
  uint4 wb1 = *reinterpret_cast<const uint4*>(w_base + (long long)row_ld1 * MLA_LAT + k8 * 8);
  mla_pdl_wait();

  for (int bk = 0; bk < 8; ++bk) {
    const int k_off = bk * 64 + k8 * 8;
    sA[row_ld0 * 8 + sw0] = (row_ld0 < r_cnt)
        ? *reinterpret_cast<const uint4*>(o_lat + ((long long)(r0 + row_ld0) * MLA_H + h) * MLA_LAT + k_off)
        : make_uint4(0u, 0u, 0u, 0u);
    sA[row_ld1 * 8 + sw1] = (row_ld1 < r_cnt)
        ? *reinterpret_cast<const uint4*>(o_lat + ((long long)(r0 + row_ld1) * MLA_H + h) * MLA_LAT + k_off)
        : make_uint4(0u, 0u, 0u, 0u);
    if (bk == 0) {
      sB[row_ld0 * 8 + sw0] = wb0;
      sB[row_ld1 * 8 + sw1] = wb1;
    } else {
      sB[row_ld0 * 8 + sw0] = *reinterpret_cast<const uint4*>(w_base + (long long)row_ld0 * MLA_LAT + k_off);
      sB[row_ld1 * 8 + sw1] = *reinterpret_cast<const uint4*>(w_base + (long long)row_ld1 * MLA_LAT + k_off);
    }
    __syncthreads();

#pragma unroll
    for (int k16 = 0; k16 < 4; ++k16) {
      const int a_c8 = (2 * k16 + (lane >> 4)) ^ a_sw;
      const int b_c8 = (2 * k16 + ((lane >> 3) & 1)) ^ b_sw;
      uint32_t a[4], b0[4], b1[4];
      mla_ldmatrix_x4(a, sA_base + ((a_row * 8 + a_c8) << 4));
      mla_ldmatrix_x4(b0, sB_base + ((b0_row * 8 + b_c8) << 4));
      mla_ldmatrix_x4(b1, sB_base + ((b1_row * 8 + b_c8) << 4));
      mla_mma_m16n8k16_bf16(c_acc[0], a, b0[0], b0[1]);
      mla_mma_m16n8k16_bf16(c_acc[1], a, b0[2], b0[3]);
      mla_mma_m16n8k16_bf16(c_acc[2], a, b1[0], b1[1]);
      mla_mma_m16n8k16_bf16(c_acc[3], a, b1[2], b1[3]);
    }
    __syncthreads();
  }

  const int g_mma = lane >> 2;
  const int tq_mma = lane & 3;
  const int r_lo = wm * 16 + g_mma;
  const int r_hi = r_lo + 8;
  const int dv_col = dv0 + wn * 32 + 2 * tq_mma;

  if (r_lo < r_cnt) {
    const float g = __bfloat162float(g_raw[(long long)(r0 + r_lo) * MLA_H + h]);
    const float gate = 1.0f / (1.0f + expf(-g));
    bf16* dst = out + ((long long)(r0 + r_lo) * MLA_H + h) * MLA_V + dv_col;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      *reinterpret_cast<__nv_bfloat162*>(dst + nt * 8) =
          __floats2bfloat162_rn(c_acc[nt][0] * gate, c_acc[nt][1] * gate);
    }
  }
  if (r_hi < r_cnt) {
    const float g = __bfloat162float(g_raw[(long long)(r0 + r_hi) * MLA_H + h]);
    const float gate = 1.0f / (1.0f + expf(-g));
    bf16* dst = out + ((long long)(r0 + r_hi) * MLA_H + h) * MLA_V + dv_col;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      *reinterpret_cast<__nv_bfloat162*>(dst + nt * 8) =
          __floats2bfloat162_rn(c_acc[nt][2] * gate, c_acc[nt][3] * gate);
    }
  }
  mla_pdl_launch_dependents();
}

// ============================================================================
// 10. Unabsorbed Chunked-KV BF16 MLA Prefill (tokens >= 256, SM121 warp MMA):
//     - mla_q_rope_unabs_bf16: in-place interleaved RoPE on q_proj[:, 32, 128..191]
//       bit-exact with mla_q_rope_bf16_v2.
//     - mla_kv_gather_dequant: gather & FP8->BF16 dequant paged KV chunk ->
//       contiguous kv_a_bf16 [kv_len_c, 512] + k_rope_bf16 [kv_len_c, 64].
//     - mla_mha_prefill_bf16_chunk: FlashAttention-2 SM121 warp MMA (d_qk=192, d_v=128)
//       with CTA_TILE_Q=64, CTA_TILE_KV=64, 4 warps (128 threads, 2 CTAs/SM = 8 warps/SM),
//       fused k_nope + k_rope SMEM loads (zero concat_k buffer!), Q resident in 48 regs/thread
//       (zero Q ldmatrix!), 40 KB K/V ping-pong cp.async SMEM, exact causal mask, online
//       chunk merge, and fused sigmoid head-gate finalization.
// ============================================================================

__device__ __forceinline__ void mla_cp_async_16(uint32_t smem_addr, const void* gmem_ptr) {
  asm volatile(
      "cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n"
      :: "r"(smem_addr), "l"(gmem_ptr)
      : "memory");
}

__device__ __forceinline__ void mla_cp_async_16_zfill(
    uint32_t smem_addr, const void* gmem_ptr, bool valid) {
  const int src_bytes = valid ? 16 : 0;
  asm volatile(
      "cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n"
      :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes)
      : "memory");
}

__device__ __forceinline__ void mla_cp_async_16_nofill(
    uint32_t smem_addr, const void* gmem_ptr, bool valid) {
  asm volatile(
      "{\n"
      " .reg .pred p;\n"
      " setp.ne.b32 p, %0, 0;\n"
      " @p cp.async.cg.shared.global.L2::128B [%1], [%2], 16;\n"
      "}\n"
      :: "r"((int)valid), "r"(smem_addr), "l"(gmem_ptr)
      : "memory");
}

__device__ __forceinline__ void mla_cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void mla_cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

// In-place interleaved RoPE on q_proj [rows, 32, 192] slice [128..191] -> [re_0..31 | im_0..31].
// Bit-exact with mla_q_rope_bf16_v2. Grid: [rows, 1, 1], Block: [256, 1, 1].
extern "C" __global__ __launch_bounds__(256, 4) void mla_q_rope_unabs_bf16(
    bf16* __restrict__ q_proj,               // [rows, 32, 192] (mutated in-place on 128..191)
    const long long* __restrict__ positions, // [rows]
    int rows) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;

  __shared__ float s_cos[32];
  __shared__ float s_sin[32];

  mla_pdl_wait();

  if (wid == 0) {
    const double pos = static_cast<double>(positions[row]);
    const double angle = pos * kMlaInvFreq[lane];
    double sd, cd;
    sincos(angle, &sd, &cd);
    s_cos[lane] = static_cast<float>(cd);
    s_sin[lane] = static_cast<float>(sd);
  }
  __syncthreads();

  const float c = s_cos[lane];
  const float s = s_sin[lane];
  bf16* row_base = q_proj + (long long)row * (MLA_H * MLA_QK) + MLA_NOPE;

#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int h = wid + j * 8;
    bf16* ptr = row_base + (long long)h * MLA_QK;
    const uint32_t pair = reinterpret_cast<const uint32_t*>(ptr)[lane];
    const float re = mla_bf16_lo_to_f32(pair);
    const float im = mla_bf16_hi_to_f32(pair);
    const bf16 out_re = __float2bfloat16_rn(re * c - im * s);
    const bf16 out_im = __float2bfloat16_rn(im * c + re * s);
    __syncwarp();
    ptr[lane] = out_re;
    ptr[32 + lane] = out_im;
  }
  mla_pdl_launch_dependents();
}

// Gather & dequantize a paged FP8 KV chunk [kv_start .. kv_start + kv_len_c) into contiguous
// BF16 buffers: kv_a_bf16 [kv_len_c, 512] and k_rope_bf16 [kv_len_c, 64].
// Grid: [ceil_div(kv_len_c, 4), 1, 1], Block: [128, 1, 1] (1 warp per token).
extern "C" __global__ __launch_bounds__(128, 4) void mla_kv_gather_dequant(
    const void* __restrict__ kv_cache,
    const int* __restrict__ block_table, // [seqs, max_blocks] (seq 0)
    bf16* __restrict__ kv_a_bf16,        // [kv_len_c, 512]
    bf16* __restrict__ k_rope_bf16,      // [kv_len_c, 64]
    int kv_start,
    int kv_len_c,
    int mla_idx,
    int max_blocks) {
  const int tid = threadIdx.x;
  const int wid = tid >> 5;   // 0..3
  const int lane = tid & 31;  // 0..31
  const int local_t = blockIdx.x * 4 + wid;
  if (local_t >= kv_len_c) return;

  const int abs_t = kv_start + local_t;
  const int page = block_table[abs_t >> 4];
  const int off = abs_t & 15;
  const char* tslot = mla_page_ptr(kv_cache, page, mla_idx) +
                      (long long)off * MLA_SLOT_BYTES;

  const float4 sc4 = *reinterpret_cast<const float4*>(tslot + 640);
  const int grp = lane >> 3;  // 0..3 (8 lanes x 16 FP8 = 128 elems per group)
  const float sc = (grp == 0) ? sc4.x : (grp == 1) ? sc4.y : (grp == 2) ? sc4.z : sc4.w;
  const uint4 raw = *reinterpret_cast<const uint4*>(tslot + lane * 16);
  uint4 out0, out1;
  mla_dequant_fp8x16_to_bf16_u4(raw, sc, out0, out1);

  uint4* dst_lat = reinterpret_cast<uint4*>(kv_a_bf16 + (long long)local_t * MLA_LAT);
  dst_lat[lane * 2 + 0] = out0;
  dst_lat[lane * 2 + 1] = out1;

  if (lane < 8) {
    reinterpret_cast<uint4*>(k_rope_bf16 + (long long)local_t * MLA_ROPE)[lane] =
        *reinterpret_cast<const uint4*>(tslot + 512 + lane * 16);
  }
}

// Shared online softmax + P packing helper for 16 Q rows (2 rows per thread: lo, hi) x 64 KV cols.
// Overwrites s_acc in-place (zero extra register pressure), overlaps MUFU ex2 with FMA o_acc rescale,
// uses separate lo/hi rescale-skip predicates, and balanced tree row-sum reduction.
__device__ __forceinline__ void mla_unabs_softmax_64(
    float s_acc[8][4],
    float o_acc[16][4],
    float& m_lo, float& l_lo,
    float& m_hi, float& l_hi,
    uint32_t p_bf16[4][4],
    int kv_tile, int kv_start, int kv_len_c,
    int pos_min_warp, int pos_lo, int pos_hi, int tq) {
  float alpha_lo = 1.0f;
  float alpha_hi = 1.0f;

  if (kv_tile + 64 <= kv_len_c && kv_start + kv_tile + 63 <= pos_min_warp) {
    // Unmasked fast path: all 64 KV columns valid for every row in this warp.
    float rmax_lo = fmaxf(
        fmaxf(fmaxf(fmaxf(s_acc[0][0], s_acc[0][1]), fmaxf(s_acc[1][0], s_acc[1][1])),
              fmaxf(fmaxf(s_acc[2][0], s_acc[2][1]), fmaxf(s_acc[3][0], s_acc[3][1]))),
        fmaxf(fmaxf(fmaxf(s_acc[4][0], s_acc[4][1]), fmaxf(s_acc[5][0], s_acc[5][1])),
              fmaxf(fmaxf(s_acc[6][0], s_acc[6][1]), fmaxf(s_acc[7][0], s_acc[7][1]))));
    float rmax_hi = fmaxf(
        fmaxf(fmaxf(fmaxf(s_acc[0][2], s_acc[0][3]), fmaxf(s_acc[1][2], s_acc[1][3])),
              fmaxf(fmaxf(s_acc[2][2], s_acc[2][3]), fmaxf(s_acc[3][2], s_acc[3][3]))),
        fmaxf(fmaxf(fmaxf(s_acc[4][2], s_acc[4][3]), fmaxf(s_acc[5][2], s_acc[5][3])),
              fmaxf(fmaxf(s_acc[6][2], s_acc[6][3]), fmaxf(s_acc[7][2], s_acc[7][3]))));
    rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xffffffffu, rmax_lo, 1));
    rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xffffffffu, rmax_lo, 2));
    rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xffffffffu, rmax_hi, 1));
    rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xffffffffu, rmax_hi, 2));

    const float rmax_lo_s = rmax_lo * MLA_SCALE_LOG2E;
    const float rmax_hi_s = rmax_hi * MLA_SCALE_LOG2E;
    float m_lo_new = m_lo;
    if (rmax_lo_s > m_lo) {
      alpha_lo = (m_lo == -__builtin_inff()) ? 0.0f : mla_fast_exp2(m_lo - rmax_lo_s);
      m_lo_new = rmax_lo_s;
    }
    float m_hi_new = m_hi;
    if (rmax_hi_s > m_hi) {
      alpha_hi = (m_hi == -__builtin_inff()) ? 0.0f : mla_fast_exp2(m_hi - rmax_hi_s);
      m_hi_new = rmax_hi_s;
    }

    // Issue all 32 ex2.approx back-to-back into s_acc in-place (zero extra regs).
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      s_acc[nt][0] = mla_fast_exp2(fmaf(s_acc[nt][0], MLA_SCALE_LOG2E, -m_lo_new));
      s_acc[nt][1] = mla_fast_exp2(fmaf(s_acc[nt][1], MLA_SCALE_LOG2E, -m_lo_new));
      s_acc[nt][2] = mla_fast_exp2(fmaf(s_acc[nt][2], MLA_SCALE_LOG2E, -m_hi_new));
      s_acc[nt][3] = mla_fast_exp2(fmaf(s_acc[nt][3], MLA_SCALE_LOG2E, -m_hi_new));
    }

    // Overlap FMA o_acc rescale with MUFU ex2 latency; check lo & hi independently!
    if (!__all_sync(0xffffffffu, alpha_lo == 1.0f)) {
#pragma unroll
      for (int nt = 0; nt < 16; ++nt) {
        o_acc[nt][0] *= alpha_lo;
        o_acc[nt][1] *= alpha_lo;
      }
    }
    if (!__all_sync(0xffffffffu, alpha_hi == 1.0f)) {
#pragma unroll
      for (int nt = 0; nt < 16; ++nt) {
        o_acc[nt][2] *= alpha_hi;
        o_acc[nt][3] *= alpha_hi;
      }
    }

    // Balanced tree reduction for row sums.
    float psum_lo =
        ((s_acc[0][0] + s_acc[0][1]) + (s_acc[1][0] + s_acc[1][1])) +
        ((s_acc[2][0] + s_acc[2][1]) + (s_acc[3][0] + s_acc[3][1])) +
        ((s_acc[4][0] + s_acc[4][1]) + (s_acc[5][0] + s_acc[5][1])) +
        ((s_acc[6][0] + s_acc[6][1]) + (s_acc[7][0] + s_acc[7][1]));
    float psum_hi =
        ((s_acc[0][2] + s_acc[0][3]) + (s_acc[1][2] + s_acc[1][3])) +
        ((s_acc[2][2] + s_acc[2][3]) + (s_acc[3][2] + s_acc[3][3])) +
        ((s_acc[4][2] + s_acc[4][3]) + (s_acc[5][2] + s_acc[5][3])) +
        ((s_acc[6][2] + s_acc[6][3]) + (s_acc[7][2] + s_acc[7][3]));
    psum_lo += __shfl_xor_sync(0xffffffffu, psum_lo, 1);
    psum_lo += __shfl_xor_sync(0xffffffffu, psum_lo, 2);
    psum_hi += __shfl_xor_sync(0xffffffffu, psum_hi, 1);
    psum_hi += __shfl_xor_sync(0xffffffffu, psum_hi, 2);
    l_lo = fmaf(l_lo, alpha_lo, psum_lo);
    l_hi = fmaf(l_hi, alpha_hi, psum_hi);
    m_lo = m_lo_new;
    m_hi = m_hi_new;
  } else {
    // Exact causal / boundary masked path.
    const int k_lim_lo = min(kv_len_c, pos_lo - kv_start + 1);
    const int k_lim_hi = min(kv_len_c, pos_hi - kv_start + 1);
    const int j_base = kv_tile + 2 * tq;

    float rmax_lo = -__builtin_inff();
    float rmax_hi = -__builtin_inff();
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int j0 = j_base + nt * 8;
      if (j0 < k_lim_lo) rmax_lo = fmaxf(rmax_lo, s_acc[nt][0]);
      if (j0 + 1 < k_lim_lo) rmax_lo = fmaxf(rmax_lo, s_acc[nt][1]);
      if (j0 < k_lim_hi) rmax_hi = fmaxf(rmax_hi, s_acc[nt][2]);
      if (j0 + 1 < k_lim_hi) rmax_hi = fmaxf(rmax_hi, s_acc[nt][3]);
    }
    rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xffffffffu, rmax_lo, 1));
    rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xffffffffu, rmax_lo, 2));
    rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xffffffffu, rmax_hi, 1));
    rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xffffffffu, rmax_hi, 2));

    float psum_lo = 0.0f;
    float psum_hi = 0.0f;
    float m_lo_new = m_lo;
    float m_hi_new = m_hi;
    const bool valid_lo = (rmax_lo > -__builtin_inff());
    const bool valid_hi = (rmax_hi > -__builtin_inff());

    if (valid_lo) {
      const float rmax_lo_s = rmax_lo * MLA_SCALE_LOG2E;
      if (rmax_lo_s > m_lo) {
        alpha_lo = (m_lo == -__builtin_inff()) ? 0.0f : mla_fast_exp2(m_lo - rmax_lo_s);
        m_lo_new = rmax_lo_s;
      }
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int j0 = j_base + nt * 8;
        const float p0 = (j0 < k_lim_lo) ? mla_fast_exp2(fmaf(s_acc[nt][0], MLA_SCALE_LOG2E, -m_lo_new)) : 0.0f;
        const float p1 = (j0 + 1 < k_lim_lo) ? mla_fast_exp2(fmaf(s_acc[nt][1], MLA_SCALE_LOG2E, -m_lo_new)) : 0.0f;
        s_acc[nt][0] = p0; s_acc[nt][1] = p1;
        psum_lo += p0 + p1;
      }
    } else {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) { s_acc[nt][0] = 0.0f; s_acc[nt][1] = 0.0f; }
    }

    if (valid_hi) {
      const float rmax_hi_s = rmax_hi * MLA_SCALE_LOG2E;
      if (rmax_hi_s > m_hi) {
        alpha_hi = (m_hi == -__builtin_inff()) ? 0.0f : mla_fast_exp2(m_hi - rmax_hi_s);
        m_hi_new = rmax_hi_s;
      }
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int j0 = j_base + nt * 8;
        const float p2 = (j0 < k_lim_hi) ? mla_fast_exp2(fmaf(s_acc[nt][2], MLA_SCALE_LOG2E, -m_hi_new)) : 0.0f;
        const float p3 = (j0 + 1 < k_lim_hi) ? mla_fast_exp2(fmaf(s_acc[nt][3], MLA_SCALE_LOG2E, -m_hi_new)) : 0.0f;
        s_acc[nt][2] = p2; s_acc[nt][3] = p3;
        psum_hi += p2 + p3;
      }
    } else {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) { s_acc[nt][2] = 0.0f; s_acc[nt][3] = 0.0f; }
    }

    // Warp-convergent quad reductions (all 32 lanes participate!).
    psum_lo += __shfl_xor_sync(0xffffffffu, psum_lo, 1);
    psum_lo += __shfl_xor_sync(0xffffffffu, psum_lo, 2);
    psum_hi += __shfl_xor_sync(0xffffffffu, psum_hi, 1);
    psum_hi += __shfl_xor_sync(0xffffffffu, psum_hi, 2);
    if (valid_lo) {
      l_lo = fmaf(l_lo, alpha_lo, psum_lo);
      m_lo = m_lo_new;
    }
    if (valid_hi) {
      l_hi = fmaf(l_hi, alpha_hi, psum_hi);
      m_hi = m_hi_new;
    }

    if (!__all_sync(0xffffffffu, alpha_lo == 1.0f)) {
#pragma unroll
      for (int nt = 0; nt < 16; ++nt) {
        o_acc[nt][0] *= alpha_lo;
        o_acc[nt][1] *= alpha_lo;
      }
    }
    if (!__all_sync(0xffffffffu, alpha_hi == 1.0f)) {
#pragma unroll
      for (int nt = 0; nt < 16; ++nt) {
        o_acc[nt][2] *= alpha_hi;
        o_acc[nt][3] *= alpha_hi;
      }
    }
  }

#pragma unroll
  for (int kv16 = 0; kv16 < 4; ++kv16) {
    p_bf16[kv16][0] = mla_pack_f2_bf16x2(s_acc[2 * kv16 + 0][0], s_acc[2 * kv16 + 0][1]);
    p_bf16[kv16][1] = mla_pack_f2_bf16x2(s_acc[2 * kv16 + 0][2], s_acc[2 * kv16 + 0][3]);
    p_bf16[kv16][2] = mla_pack_f2_bf16x2(s_acc[2 * kv16 + 1][0], s_acc[2 * kv16 + 1][1]);
    p_bf16[kv16][3] = mla_pack_f2_bf16x2(s_acc[2 * kv16 + 1][2], s_acc[2 * kv16 + 1][3]);
  }
}

// Epilogue helper: per-row either finalize (o / l * sigmoid(g) -> BF16 out) or save (o_acc, m, l).
__device__ __forceinline__ void mla_unabs_epilogue_row(
    float o_acc[16][4], int idx_offset,
    float m_val, float l_val,
    int r, int pos_r, int h, int tokens,
    int kv_start, int kv_len_c, bool is_last, int tq,
    const bf16* __restrict__ g_raw,
    float* __restrict__ o_acc_buf,
    float* __restrict__ ml_acc_buf,
    bf16* __restrict__ out) {
  if (r >= tokens || pos_r < kv_start) return;
  const int col_base = 2 * tq;
  if (is_last || pos_r < kv_start + kv_len_c) {
    const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    const float g = __bfloat162float(g_raw[(long long)r * MLA_H + h]);
    const float scale = inv_l / (1.0f + expf(-g));
    bf16* dst = out + ((long long)r * MLA_H + h) * MLA_V + col_base;
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      *reinterpret_cast<__nv_bfloat162*>(dst + nt * 8) =
          __floats2bfloat162_rn(o_acc[nt][idx_offset] * scale,
                                o_acc[nt][idx_offset + 1] * scale);
    }
  } else {
    if (tq == 0) {
      *reinterpret_cast<float2*>(ml_acc_buf + ((long long)h * tokens + r) * 2) =
          make_float2(m_val, l_val);
    }
    float* dst = o_acc_buf + ((long long)h * tokens + r) * MLA_V + col_base;
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      *reinterpret_cast<float2*>(dst + nt * 8) =
          make_float2(o_acc[nt][idx_offset], o_acc[nt][idx_offset + 1]);
    }
  }
}

// Unabsorbed Chunked-KV BF16 MLA Prefill Kernel (SM121 warp MMA m16n8k16):
//   - CTA_TILE_Q = 64, CTA_TILE_KV = 64, 4 warps (128 threads, 2 CTAs/SM = 8 warps/SM).
//   - Q [16, 192] resident in 48 regs/thread (zero Q ldmatrix in main loop!).
//   - 40 KB dynamic SMEM (2 CTAs/SM = 80 KB <= 101 KB): K [3][64][8] (24 KB) + V [2][64][8] (16 KB)
//     with XOR-swizzled 128B layout and overlapped cp.async K/V ping-pong.
//   - Fused k_nope (from kv_decomp) + k_rope (from k_rope) SMEM load: zero concat_k buffer!
//   - Grid: [ceil_div(tokens, 64), ceil_div(kv_len_c, KV_CHUNK), 32], Block: [128, 1, 1], SMEM: 40960 B.
extern "C" __global__ __launch_bounds__(128, 2) void mla_mha_prefill_bf16_chunk(
    const bf16* __restrict__ q_rot,
    const bf16* __restrict__ kv_decomp,
    const bf16* __restrict__ k_rope,
    const long long* __restrict__ positions,
    const bf16* __restrict__ g_raw,
    float* __restrict__ o_acc_buf,
    float* __restrict__ ml_acc_buf,
    bf16* __restrict__ out,
    int tokens,
    int kv_start,
    int kv_len_c,
    int ctx) {
  const int q_tile = (gridDim.x - 1) - (int)blockIdx.x;
  const int q0 = q_tile * 64;
  const int h = blockIdx.z;
  if (q0 >= tokens || kv_len_c <= 0 || h >= MLA_H) return;

  const int q_hi_idx = min(q0 + 64, tokens) - 1;
  const int pos_max_cta = static_cast<int>(positions[q_hi_idx]);
  if (pos_max_cta < kv_start) return;

  const int kv_limit_cta = min(kv_len_c, pos_max_cta - kv_start + 1);
  const int num_iters = (kv_limit_cta + 63) >> 6;
  const bool is_last = (kv_start + kv_len_c >= ctx);

  const int tid = threadIdx.x;
  const int wid = tid >> 5;   // 0..3
  const int lane = tid & 31;
  const int g_mma = lane >> 2;
  const int tq_mma = lane & 3;

  const int q_warp = q0 + wid * 16;
  const int r_lo = q_warp + g_mma;
  const int r_hi = r_lo + 8;
  const int pos_lo = (r_lo < tokens) ? static_cast<int>(positions[r_lo]) : -1;
  const int pos_hi = (r_hi < tokens) ? static_cast<int>(positions[r_hi]) : -1;
  const int pos_min_warp = (q_warp < tokens) ? static_cast<int>(positions[q_warp]) : -1;

  extern __shared__ __align__(128) uint8_t smem_raw[];
  uint4* sK = reinterpret_cast<uint4*>(smem_raw);   // [3][64][8] = 24576 B (overlay sQ [3][64][8])
  uint4* sV = sK + 3 * 64 * 8;                      // [2][64][8] = 16384 B
  const uint32_t sK_base = static_cast<uint32_t>(__cvta_generic_to_shared(sK));
  const uint32_t sV_base = static_cast<uint32_t>(__cvta_generic_to_shared(sV));

  const int ld_row0 = tid >> 3;   // 0..15
  const int ld_c8 = tid & 7;      // 0..7
  const int ld_sw = ld_row0 & 7;
  const int ld_c8_sw = ld_c8 ^ ld_sw;
  {
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int qr = ld_row0 + p * 16;
      const bool q_ok = (q0 + qr < tokens);
      const bf16* qp = q_rot + ((long long)(q0 + qr) * MLA_H + h) * MLA_QK + ld_c8 * 8;
      mla_cp_async_16_nofill(sK_base + (((0 * 64 + qr) * 8 + ld_c8_sw) << 4), qp, q_ok);
      mla_cp_async_16_nofill(sK_base + (((1 * 64 + qr) * 8 + ld_c8_sw) << 4), qp + 64, q_ok);
      mla_cp_async_16_nofill(sK_base + (((2 * 64 + qr) * 8 + ld_c8_sw) << 4), qp + 128, q_ok);
    }
    mla_cp_async_commit();
  }

  float o_acc[16][4];
  float m_lo = -__builtin_inff(), l_lo = 0.0f;
  float m_hi = -__builtin_inff(), l_hi = 0.0f;
  if (kv_start == 0) {
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f;
      o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
    }
  } else {
    const int col_base = 2 * tq_mma;
    if (r_lo < tokens && pos_lo >= kv_start) {
      const float2 ml = *reinterpret_cast<const float2*>(ml_acc_buf + ((long long)h * tokens + r_lo) * 2);
      m_lo = ml.x; l_lo = ml.y;
      const float* src = o_acc_buf + ((long long)h * tokens + r_lo) * MLA_V + col_base;
#pragma unroll
      for (int nt = 0; nt < 16; ++nt) {
        const float2 v = *reinterpret_cast<const float2*>(src + nt * 8);
        o_acc[nt][0] = v.x; o_acc[nt][1] = v.y;
      }
    } else {
#pragma unroll
      for (int nt = 0; nt < 16; ++nt) { o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f; }
    }
    if (r_hi < tokens && pos_hi >= kv_start) {
      const float2 ml = *reinterpret_cast<const float2*>(ml_acc_buf + ((long long)h * tokens + r_hi) * 2);
      m_hi = ml.x; l_hi = ml.y;
      const float* src = o_acc_buf + ((long long)h * tokens + r_hi) * MLA_V + col_base;
#pragma unroll
      for (int nt = 0; nt < 16; ++nt) {
        const float2 v = *reinterpret_cast<const float2*>(src + nt * 8);
        o_acc[nt][2] = v.x; o_acc[nt][3] = v.y;
      }
    } else {
#pragma unroll
      for (int nt = 0; nt < 16; ++nt) { o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f; }
    }
  }

  mla_cp_async_wait<0>();
  __syncthreads();

  uint32_t q_reg[12][4];
  {
    const int q_row = wid * 16 + (lane & 15);
    const int q_sw = q_row & 7;
    const int q_hi_c = lane >> 4;
#pragma unroll
    for (int ks = 0; ks < 12; ++ks) {
      const int blk = ks >> 2;
      const int k16 = ks & 3;
      const int c8 = (2 * k16 + q_hi_c) ^ q_sw;
      mla_ldmatrix_x4(q_reg[ks], sK_base + (((blk * 64 + q_row) * 8 + c8) << 4));
    }
  }
  __syncthreads();

  const bf16* kv_h_base = kv_decomp + (long long)h * 256 + ld_c8 * 8;
  const bf16* kr_base = k_rope + ld_c8 * 8;

  auto issue_load_K = [&](int kv_tile) {
    if (kv_tile + 64 <= kv_len_c) {
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const int r = ld_row0 + p * 16;
        const int t = kv_tile + r;
        const bf16* kp = kv_h_base + (long long)t * (MLA_H * 256);
        const bf16* rp = kr_base + (long long)t * MLA_ROPE;
        mla_cp_async_16(sK_base + (((0 * 64 + r) * 8 + ld_c8_sw) << 4), kp);
        mla_cp_async_16(sK_base + (((1 * 64 + r) * 8 + ld_c8_sw) << 4), kp + 64);
        mla_cp_async_16(sK_base + (((2 * 64 + r) * 8 + ld_c8_sw) << 4), rp);
      }
    } else {
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const int r = ld_row0 + p * 16;
        const int t = kv_tile + r;
        const bool ok = (t < kv_len_c);
        const bf16* kp = ok ? (kv_h_base + (long long)t * (MLA_H * 256)) : kv_decomp;
        const bf16* rp = ok ? (kr_base + (long long)t * MLA_ROPE) : k_rope;
        mla_cp_async_16_zfill(sK_base + (((0 * 64 + r) * 8 + ld_c8_sw) << 4), kp, ok);
        mla_cp_async_16_zfill(sK_base + (((1 * 64 + r) * 8 + ld_c8_sw) << 4), ok ? (kp + 64) : kv_decomp, ok);
        mla_cp_async_16_zfill(sK_base + (((2 * 64 + r) * 8 + ld_c8_sw) << 4), rp, ok);
      }
    }
    mla_cp_async_commit();
  };

  auto issue_load_V = [&](int kv_tile) {
    if (kv_tile + 64 <= kv_len_c) {
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const int r = ld_row0 + p * 16;
        const int t = kv_tile + r;
        const bf16* vp = kv_h_base + (long long)t * (MLA_H * 256) + 128;
        mla_cp_async_16(sV_base + (((0 * 64 + r) * 8 + ld_c8_sw) << 4), vp);
        mla_cp_async_16(sV_base + (((1 * 64 + r) * 8 + ld_c8_sw) << 4), vp + 64);
      }
    } else {
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const int r = ld_row0 + p * 16;
        const int t = kv_tile + r;
        const bool ok = (t < kv_len_c);
        const bf16* vp = ok ? (kv_h_base + (long long)t * (MLA_H * 256) + 128) : kv_decomp;
        mla_cp_async_16_zfill(sV_base + (((0 * 64 + r) * 8 + ld_c8_sw) << 4), vp, ok);
        mla_cp_async_16_zfill(sV_base + (((1 * 64 + r) * 8 + ld_c8_sw) << 4), ok ? (vp + 64) : kv_decomp, ok);
      }
    }
    mla_cp_async_commit();
  };

  const int k_row0 = (lane & 7) + 8 * (lane >> 4);
  const int k_sw = k_row0 & 7;
  const int k_c8_0 = ((lane >> 3) & 1) ^ k_sw;

  const int v_lane15 = lane & 15;
  const int v_sw = v_lane15 & 7;
  const int v_c8_0 = (lane >> 4) ^ v_sw;

  issue_load_K(0);
  issue_load_V(0);

  for (int iter = 0; iter < num_iters; ++iter) {
    const int kv_tile = iter * 64;
    const bool has_next = (iter + 1 < num_iters);

    mla_cp_async_wait<1>();
    __syncthreads();

    float s_acc[8][4] = {
        {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f},
        {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f},
        {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f},
        {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f},
    };
    uint32_t b_cur[4], b_nxt[4];
    mla_ldmatrix_x4(b_cur, sK_base + ((k_row0 * 8 + k_c8_0) << 4));
#pragma unroll
    for (int ks = 0; ks < 12; ++ks) {
#pragma unroll
      for (int n16 = 0; n16 < 4; ++n16) {
        const int next_step = ks * 4 + n16 + 1;
        if (next_step < 48) {
          const int ks_n = next_step >> 2;
          const int n16_n = next_step & 3;
          const int blk_n = ks_n >> 2;
          const int k16_n = ks_n & 3;
          const int c8_n = k_c8_0 ^ (2 * k16_n);
          mla_ldmatrix_x4(b_nxt, sK_base + ((((blk_n * 64 + n16_n * 16 + k_row0) * 8) + c8_n) << 4));
        }
        mla_mma_m16n8k16_bf16(s_acc[2 * n16 + 0], q_reg[ks], b_cur[0], b_cur[1]);
        mla_mma_m16n8k16_bf16(s_acc[2 * n16 + 1], q_reg[ks], b_cur[2], b_cur[3]);
        if (next_step < 48) {
          b_cur[0] = b_nxt[0]; b_cur[1] = b_nxt[1]; b_cur[2] = b_nxt[2]; b_cur[3] = b_nxt[3];
        }
      }
    }

    uint32_t p_bf16[4][4];
    mla_unabs_softmax_64(
        s_acc, o_acc, m_lo, l_lo, m_hi, l_hi, p_bf16,
        kv_tile, kv_start, kv_len_c, pos_min_warp, pos_lo, pos_hi, tq_mma);

    __syncthreads();
    if (has_next) {
      issue_load_K(kv_tile + 64);
      mla_cp_async_wait<1>();
    } else {
      mla_cp_async_wait<0>();
    }
    __syncthreads();

    mla_ldmatrix_x4_trans(b_cur, sV_base + ((v_lane15 * 8 + v_c8_0) << 4));
#pragma unroll
    for (int kv16 = 0; kv16 < 4; ++kv16) {
#pragma unroll
      for (int d16 = 0; d16 < 8; ++d16) {
        const int next_step = kv16 * 8 + d16 + 1;
        if (next_step < 32) {
          const int kv_n = next_step >> 3;
          const int d16_n = next_step & 7;
          const int blk_n = d16_n >> 2;
          const int n16_n = d16_n & 3;
          const int c8_n = v_c8_0 ^ (2 * n16_n);
          mla_ldmatrix_x4_trans(b_nxt, sV_base + ((((blk_n * 64 + kv_n * 16 + v_lane15) * 8) + c8_n) << 4));
        }
        mla_mma_m16n8k16_bf16(o_acc[2 * d16 + 0], p_bf16[kv16], b_cur[0], b_cur[1]);
        mla_mma_m16n8k16_bf16(o_acc[2 * d16 + 1], p_bf16[kv16], b_cur[2], b_cur[3]);
        if (next_step < 32) {
          b_cur[0] = b_nxt[0]; b_cur[1] = b_nxt[1]; b_cur[2] = b_nxt[2]; b_cur[3] = b_nxt[3];
        }
      }
    }

    if (has_next) {
      __syncthreads();
      issue_load_V(kv_tile + 64);
    }
  }

  mla_unabs_epilogue_row(
      o_acc, 0, m_lo, l_lo, r_lo, pos_lo, h, tokens, kv_start, kv_len_c, is_last,
      tq_mma, g_raw, o_acc_buf, ml_acc_buf, out);
  mla_unabs_epilogue_row(
      o_acc, 2, m_hi, l_hi, r_hi, pos_hi, h, tokens, kv_start, kv_len_c, is_last,
      tq_mma, g_raw, o_acc_buf, ml_acc_buf, out);
}

// ============================================================================
// 11. Round-2 Decode/Verify MLA Optimizations:
//     - mla_dequant_fp8x16_to_f16_u4_exact: exact FP32-scale FP8->FP16 dequant
//       (single scale clamp per 16 elems, zero per-elem clamp, 0 KL drift)
//     - mla_sincos_f64_nostack: stackless exact FP64 Cody-Waite + Horner sincos
//       (0 bit mismatch vs FP64 sincos, STACK:0 LOCAL:0)
//     - mla_q_absorb_rope_tc: fused Q-absorb + exact interleaved RoPE, W_UK preloaded
//       into registers before PDL wait, 32 KB overlaid SMEM (3 CTAs/SM), all M <= 255
//     - mla_v_up_gate_tc_v2: 128 CTAs (grid=[4,ceil(M/64),32]), 100% W_UV preloaded into
//       registers before PDL wait, 32 KB overlaid SMEM (3 CTAs/SM), all M <= 32
//     - mla_attn_fp8_split_tc_r1_v2 / m64_v2: balanced page-pair splits, preloaded
//       __ldg page table IDs, cp.async.ca raw-KV double-buffering (m64_v2), exact
//       FP32-scale dequant, 1 barrier/iter.
// ============================================================================

__device__ __forceinline__ void mla_cp_async_16_ca_zfill(
    uint32_t smem_addr, const void* gmem_ptr, bool valid) {
  const int src_bytes = valid ? 16 : 0;
  asm volatile(
      "cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
      :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes)
      : "memory");
}

__device__ __forceinline__ uint32_t mla_dequant_fp8x2_to_f16x2_sc(
    uint16_t packed2, float sc_safe) {
  uint32_t h2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(packed2));
  const float2 ff = __half22float2(*reinterpret_cast<const __half2*>(&h2));
  const __half2 out = __floats2half2_rn(ff.x * sc_safe, ff.y * sc_safe);
  return *reinterpret_cast<const uint32_t*>(&out);
}

__device__ __forceinline__ void mla_dequant_fp8x16_to_f16_u4_exact(
    uint4 raw, float sc, uint4& out0, uint4& out1) {
  const float sc_safe = fminf(fmaxf(sc, -146.214f), 146.214f);
  out0.x = mla_dequant_fp8x2_to_f16x2_sc(static_cast<uint16_t>(raw.x & 0xffffu), sc_safe);
  out0.y = mla_dequant_fp8x2_to_f16x2_sc(static_cast<uint16_t>(raw.x >> 16), sc_safe);
  out0.z = mla_dequant_fp8x2_to_f16x2_sc(static_cast<uint16_t>(raw.y & 0xffffu), sc_safe);
  out0.w = mla_dequant_fp8x2_to_f16x2_sc(static_cast<uint16_t>(raw.y >> 16), sc_safe);
  out1.x = mla_dequant_fp8x2_to_f16x2_sc(static_cast<uint16_t>(raw.z & 0xffffu), sc_safe);
  out1.y = mla_dequant_fp8x2_to_f16x2_sc(static_cast<uint16_t>(raw.z >> 16), sc_safe);
  out1.z = mla_dequant_fp8x2_to_f16x2_sc(static_cast<uint16_t>(raw.w & 0xffffu), sc_safe);
  out1.w = mla_dequant_fp8x2_to_f16x2_sc(static_cast<uint16_t>(raw.w >> 16), sc_safe);
}

__device__ __forceinline__ void mla_sincos_f64_nostack(double angle, float& out_s, float& out_c) {
  constexpr double kInvPiOver2 = 0x1.45f306dc9c883p-1;
  constexpr double kPiOver2H1 = 0x1.921fb54442d18p+0;
  constexpr double kPiOver2H2 = 0x1.1a62633145c07p-54;
  constexpr double kPiOver2H3 = -0x1.f1976b7ed8fbcp-110;
  const double qd = rint(angle * kInvPiOver2);
  const long long qi = __double2ll_rn(qd);
  double r = fma(-qd, kPiOver2H1, angle);
  r = fma(-qd, kPiOver2H2, r);
  r = fma(-qd, kPiOver2H3, r);
  const double r2 = r * r;
  const double sr = r * fma(r2, fma(r2, fma(r2, fma(r2, fma(r2, fma(r2, fma(r2,
      -1.0 / 1307674368000.0, 1.0 / 6227020800.0), -1.0 / 39916800.0),
      1.0 / 362880.0), -1.0 / 5040.0), 1.0 / 120.0), -1.0 / 6.0), 1.0);
  const double cr = fma(r2, fma(r2, fma(r2, fma(r2, fma(r2, fma(r2, fma(r2,
      -1.0 / 87178291200.0, 1.0 / 479001600.0), -1.0 / 3628800.0),
      1.0 / 40320.0), -1.0 / 720.0), 1.0 / 24.0), -0.5), 1.0);
  const int quad = static_cast<int>(qi & 3LL);
  const double sd = (quad & 1) ? ((quad & 2) ? -cr : cr) : ((quad & 2) ? -sr : sr);
  const double cd = (quad & 1) ? ((quad & 2) ? sr : -sr) : ((quad & 2) ? -cr : cr);
  out_s = static_cast<float>(sd);
  out_c = static_cast<float>(cd);
}

// Fused Q absorb + interleaved RoPE (all M <= 255): W_UK preloaded into regs before PDL wait,
// 32 KB overlaid SMEM (3 CTAs/SM), exact stackless FP64 RoPE fused into cs_idx < 2.
// Grid: [4, ceil(rows / 64), 32], Block: [256, 1, 1]
extern "C" __global__ __launch_bounds__(256, 3) void mla_q_absorb_rope_tc(
    const bf16* __restrict__ q_proj,         // [rows, 32, 192]
    const bf16* __restrict__ kv_b_w,         // [32, 256, 512]
    const long long* __restrict__ positions, // [rows]
    bf16* __restrict__ q_abs,                // [rows, 32, 576]
    int rows) {
  const int cs_idx = blockIdx.x;
  const int r0 = blockIdx.y * 64;
  const int h = blockIdx.z;
  const int r_cnt = min(64, rows - r0);
  if (h >= MLA_H || cs_idx >= 4 || r_cnt <= 0) return;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int c0 = cs_idx * 128;

  // 32 KB shared buffer: first holds W_UK [2][128][8], then overlaid with sQ [2][64][8] (16 KB)
  __shared__ __align__(128) uint4 sBuf[2 * 128 * 8];
  const uint32_t sBuf_base = static_cast<uint32_t>(__cvta_generic_to_shared(sBuf));

  // Preload 100% of this CTA's W_UK slice into registers BEFORE PDL wait
  const bf16* w_base = kv_b_w + (long long)h * (256LL * MLA_LAT) + c0;
  uint4 wv[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int idx = tid + i * 256;
    const int d = idx >> 4;
    const int c8 = idx & 15;
    wv[i] = *reinterpret_cast<const uint4*>(w_base + (long long)d * MLA_LAT + c8 * 8);
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int idx = tid + i * 256;
    const int d = idx >> 4;
    const int c8 = idx & 15;
    sBuf[((c8 >> 3) * 128 + d) * 8 + ((c8 & 7) ^ (d & 7))] = wv[i];
  }
  __syncthreads();

  const int w_blk = wid >> 2;
  const int w_n16 = wid & 3;
  const int l15 = lane & 15;
  const int l_hi = lane >> 4;
  uint32_t bw[8][4];
#pragma unroll
  for (int ks = 0; ks < 8; ++ks) {
    const int d_row = ks * 16 + l15;
    const int c8 = (2 * w_n16 + l_hi) ^ (d_row & 7);
    mla_ldmatrix_x4_trans(bw[ks], sBuf_base + (((w_blk * 128 + d_row) * 8 + c8) << 4));
  }
  __syncthreads();

  mla_pdl_wait();

  const int tiles = (r_cnt + 15) >> 4;
  uint4 qv[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    if (i < tiles) {
      const int idx = tid + i * 256;
      const int r = idx >> 4;
      const int k8 = idx & 15;
      qv[i] = (r < r_cnt)
          ? *reinterpret_cast<const uint4*>(q_proj + ((long long)(r0 + r) * MLA_H + h) * MLA_QK + k8 * 8)
          : make_uint4(0u, 0u, 0u, 0u);
    }
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    if (i < tiles) {
      const int idx = tid + i * 256;
      const int r = idx >> 4;
      const int k8 = idx & 15;
      sBuf[((k8 >> 3) * 64 + r) * 8 + ((k8 & 7) ^ (r & 7))] = qv[i];
    }
  }
  __syncthreads();

  const int g_mma = lane >> 2;
  const int tq_mma = lane & 3;
  for (int mt = 0; mt < tiles; ++mt) {
    float c_acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      const int k_blk = ks >> 2;
      const int k16 = ks & 3;
      const int q_row = mt * 16 + l15;
      const int q_c8 = (2 * k16 + l_hi) ^ (q_row & 7);
      uint32_t a[4];
      mla_ldmatrix_x4(a, sBuf_base + (((k_blk * 64 + q_row) * 8 + q_c8) << 4));
      mla_mma_m16n8k16_bf16(c_acc[0], a, bw[ks][0], bw[ks][1]);
      mla_mma_m16n8k16_bf16(c_acc[1], a, bw[ks][2], bw[ks][3]);
    }
    const int r_lo = mt * 16 + g_mma;
    const int r_hi = r_lo + 8;
    const int col_off = c0 + wid * 16 + 2 * tq_mma;
    if (r_lo < r_cnt) {
      bf16* dst = q_abs + ((long long)(r0 + r_lo) * MLA_H + h) * MLA_KVDIM + col_off;
      *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(c_acc[0][0], c_acc[0][1]);
      *reinterpret_cast<__nv_bfloat162*>(dst + 8) = __floats2bfloat162_rn(c_acc[1][0], c_acc[1][1]);
    }
    if (r_hi < r_cnt) {
      bf16* dst = q_abs + ((long long)(r0 + r_hi) * MLA_H + h) * MLA_KVDIM + col_off;
      *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(c_acc[0][2], c_acc[0][3]);
      *reinterpret_cast<__nv_bfloat162*>(dst + 8) = __floats2bfloat162_rn(c_acc[1][2], c_acc[1][3]);
    }
  }

  // Fused exact interleaved RoPE (bit-exact with mla_q_rope_bf16_v2):
  // CTAs (cs_idx < 2, h) cover rows r = cs_idx * 32 + h (up to 64 rows with 0 serial loop!),
  // computing FP64 sincos ONCE per row across all 32 heads.
  const int rope_r = cs_idx * 32 + h;
  if (cs_idx < 2 && rope_r < r_cnt) {
    __syncthreads();
    float* s_cos = reinterpret_cast<float*>(sBuf);
    float* s_sin = s_cos + 32;
    if (wid == 0) {
      const double pos = static_cast<double>(positions[r0 + rope_r]);
      const double angle = pos * kMlaInvFreq[lane];
      float sf, cf;
      mla_sincos_f64_nostack(angle, sf, cf);
      s_cos[lane] = cf;
      s_sin[lane] = sf;
    }
    __syncthreads();
    const float c = s_cos[lane];
    const float s = s_sin[lane];
    const bf16* row_src = q_proj + (long long)(r0 + rope_r) * (MLA_H * MLA_QK) + MLA_NOPE;
    bf16* row_dst = q_abs + (long long)(r0 + rope_r) * (MLA_H * MLA_KVDIM) + MLA_LAT;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int hh = wid + j * 8;
      const uint32_t pair = reinterpret_cast<const uint32_t*>(row_src + (long long)hh * MLA_QK)[lane];
      const float re = mla_bf16_lo_to_f32(pair);
      const float im = mla_bf16_hi_to_f32(pair);
      bf16* dst = row_dst + (long long)hh * MLA_KVDIM;
      dst[lane] = __float2bfloat16_rn(re * c - im * s);
      dst[32 + lane] = __float2bfloat16_rn(im * c + re * s);
    }
  }

  mla_pdl_launch_dependents();
}

// High-BW Tensor Core V up-projection + head-wise sigmoid gate (all M <= 255):
// Grid: [4, ceil(rows / 64), 32] (128 CTAs -> no 64-CTA tail), Block: [256, 1, 1],
// 100% of W_UV preloaded into registers before PDL wait, 32 KB overlaid SMEM (3 CTAs/SM).
extern "C" __global__ __launch_bounds__(256, 3) void mla_v_up_gate_tc_v2(
    const bf16* __restrict__ o_lat,  // [rows, 32, 512]
    const bf16* __restrict__ kv_b_w, // [32, 256, 512]
    const bf16* __restrict__ g_raw,  // [rows, 32]
    bf16* __restrict__ out,          // [rows, 32, 128]
    int rows) {
  const int n_tile = blockIdx.x; // 0..3 (32 dv rows each)
  const int r0 = blockIdx.y * 64;
  const int h = blockIdx.z;
  const int r_cnt = min(64, rows - r0);
  if (h >= MLA_H || n_tile >= 4 || r_cnt <= 0) return;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int wn = wid & 1;   // 0..1 (16 dv rows each)
  const int wk = wid >> 1;  // 0..3 (128 K dims each = 2 K-blocks = 8 k16 steps)
  const int dv0 = n_tile * 32;

  // 32 KB shared buffer: first holds W_UV [8][32][8], then overlaid with
  // sA [8][16][8] (16 KB) + sRed [4][2][2][32] float4 (8 KB) + sGate[64] (256 B).
  __shared__ __align__(128) uint4 sBuf[8 * 32 * 8];
  const uint32_t sBuf_base = static_cast<uint32_t>(__cvta_generic_to_shared(sBuf));

  // Preload 100% of this CTA's W_UV [32, 512] slice into registers BEFORE PDL wait
  const bf16* w_base = kv_b_w + ((long long)h * 256LL + MLA_NOPE + dv0) * MLA_LAT;
  uint4 wv[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int idx = tid + i * 256;
    const int dv_r = idx >> 6;  // 0..31
    const int k8 = idx & 63;    // 0..63
    wv[i] = *reinterpret_cast<const uint4*>(w_base + (long long)dv_r * MLA_LAT + k8 * 8);
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int idx = tid + i * 256;
    const int dv_r = idx >> 6;
    const int k8 = idx & 63;
    const int k_blk = k8 >> 3;
    const int c8 = (k8 & 7) ^ (dv_r & 7);
    sBuf[(k_blk * 32 + dv_r) * 8 + c8] = wv[i];
  }
  __syncthreads();

  const int b_row = wn * 16 + (lane & 7) + 8 * (lane >> 4);
  const int b_sw = b_row & 7;
  uint32_t bw[8][4];
#pragma unroll
  for (int ks = 0; ks < 8; ++ks) {
    const int k_blk = wk * 2 + (ks >> 2);
    const int k16 = ks & 3;
    const int b_c8 = (2 * k16 + ((lane >> 3) & 1)) ^ b_sw;
    mla_ldmatrix_x4(bw[ks], sBuf_base + (((k_blk * 32 + b_row) * 8 + b_c8) << 4));
  }
  __syncthreads();

  mla_pdl_wait();

  uint4* sA = sBuf;                                        // [8][16][8] = 16384 B
  float4* sRed = reinterpret_cast<float4*>(sBuf + 1024);   // [4][2][2][32] = 8192 B
  float* sGate = reinterpret_cast<float*>(sRed + 512);     // [64] = 256 B

  if (tid < r_cnt) {
    const float g = __bfloat162float(g_raw[(long long)(r0 + tid) * MLA_H + h]);
    sGate[tid] = 1.0f / (1.0f + expf(-g));
  }

  const int tiles = (r_cnt + 15) >> 4;
  const int a_row = lane & 15;
  const int a_sw = a_row & 7;
  const int a_hi = lane >> 4;
  const int g_mma = lane >> 2;
  const int tq_mma = lane & 3;

  for (int mt = 0; mt < tiles; ++mt) {
    const int m_base = mt * 16;
    const int m_cnt = min(16, r_cnt - m_base);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if (i * 4 < m_cnt) {
        const int idx = tid + i * 256;
        const int mr = idx >> 6;
        const int k8 = idx & 63;
        const int k_blk = k8 >> 3;
        const int c8 = (k8 & 7) ^ (mr & 7);
        sA[(k_blk * 16 + mr) * 8 + c8] = (mr < m_cnt)
            ? *reinterpret_cast<const uint4*>(
                  o_lat + ((long long)(r0 + m_base + mr) * MLA_H + h) * MLA_LAT + k8 * 8)
            : make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();

    float c_acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      const int k_blk = wk * 2 + (ks >> 2);
      const int k16 = ks & 3;
      const int a_c8 = (2 * k16 + a_hi) ^ a_sw;
      uint32_t a[4];
      mla_ldmatrix_x4(a, sBuf_base + (((k_blk * 16 + a_row) * 8 + a_c8) << 4));
      mla_mma_m16n8k16_bf16(c_acc[0], a, bw[ks][0], bw[ks][1]);
      mla_mma_m16n8k16_bf16(c_acc[1], a, bw[ks][2], bw[ks][3]);
    }

    if (wk > 0) {
      sRed[((wk * 2 + wn) * 2 + 0) * 32 + lane] = make_float4(c_acc[0][0], c_acc[0][1], c_acc[0][2], c_acc[0][3]);
      sRed[((wk * 2 + wn) * 2 + 1) * 32 + lane] = make_float4(c_acc[1][0], c_acc[1][1], c_acc[1][2], c_acc[1][3]);
    }
    __syncthreads();

    if (wk == 0) {
#pragma unroll
      for (int kw = 1; kw < 4; ++kw) {
        const float4 r0v = sRed[((kw * 2 + wn) * 2 + 0) * 32 + lane];
        const float4 r1v = sRed[((kw * 2 + wn) * 2 + 1) * 32 + lane];
        c_acc[0][0] += r0v.x; c_acc[0][1] += r0v.y; c_acc[0][2] += r0v.z; c_acc[0][3] += r0v.w;
        c_acc[1][0] += r1v.x; c_acc[1][1] += r1v.y; c_acc[1][2] += r1v.z; c_acc[1][3] += r1v.w;
      }
      const int r_lo = m_base + g_mma;
      const int r_hi = r_lo + 8;
      const int dv_col = dv0 + wn * 16 + 2 * tq_mma;
      if (r_lo < r_cnt) {
        const float gate = sGate[r_lo];
        bf16* dst = out + ((long long)(r0 + r_lo) * MLA_H + h) * MLA_V + dv_col;
        *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(c_acc[0][0] * gate, c_acc[0][1] * gate);
        *reinterpret_cast<__nv_bfloat162*>(dst + 8) = __floats2bfloat162_rn(c_acc[1][0] * gate, c_acc[1][1] * gate);
      }
      if (r_hi < r_cnt) {
        const float gate = sGate[r_hi];
        bf16* dst = out + ((long long)(r0 + r_hi) * MLA_H + h) * MLA_V + dv_col;
        *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(c_acc[0][2] * gate, c_acc[0][3] * gate);
        *reinterpret_cast<__nv_bfloat162*>(dst + 8) = __floats2bfloat162_rn(c_acc[1][2] * gate, c_acc[1][3] * gate);
      }
    }
    if (mt + 1 < tiles) __syncthreads();
  }
  mla_pdl_launch_dependents();
}

// High-occupancy exact FP32-scale Split-KV MLA Attention (rows_per_seq == 1).
// Grid: [seqs, 1, num_splits], Block: [128, 1, 1], Dynamic SMEM: 47232 B (2 CTAs/SM!), PDL.
extern "C" __global__ __launch_bounds__(128, 2) void mla_attn_fp8_split_tc_r1_v2(
    const bf16* __restrict__ q_abs,          // [seqs, 32, 576]
    const void* __restrict__ kv_cache,
    const int* __restrict__ block_table,     // [seqs, max_blocks]
    const long long* __restrict__ positions, // [seqs]
    float* __restrict__ partial_o,           // [seqs, 32, num_splits, 512]
    float* __restrict__ partial_m,           // [seqs, 32, num_splits]
    float* __restrict__ partial_l,           // [seqs, 32, num_splits]
    int seqs,
    int rows_per_seq,
    int mla_idx,
    int max_blocks,
    int num_splits) {
  const int seq = blockIdx.x;
  const int sp = blockIdx.z;
  if (seq >= seqs || sp >= num_splits) return;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int wm = wid >> 1;
  const int wk = wid & 1;

  const int my_pos = static_cast<int>(positions[seq]);
  const int kv_len = my_pos + 1;
  const int total_pages = (kv_len > 0) ? ((kv_len + MLA_PAGE - 1) >> 4) : 0;
  const int total_pairs = (total_pages + 1) >> 1;
  const int pair0 = (sp * total_pairs) / num_splits;
  const int pair1 = ((sp + 1) * total_pairs) / num_splits;
  const int p0 = pair0 << 1;
  const int p1 = min(total_pages, pair1 << 1);

  if (p0 >= p1) {
    if (tid < MLA_H) {
      const long long ml_idx = ((long long)seq * MLA_H + tid) * num_splits + sp;
      partial_m[ml_idx] = -__builtin_inff();
      partial_l[ml_idx] = 0.0f;
    }
    mla_pdl_launch_dependents();
    return;
  }

  extern __shared__ __align__(128) uint8_t smem_r1v2[];
  uint4* sKV = reinterpret_cast<uint4*>(smem_r1v2);                      // [9][32][8] = 36864 B
  float4* sReduce = reinterpret_cast<float4*>(sKV + 9 * 32 * 8);         // [2][2][2][32] = 4096 B
  uint4* sP_u4 = reinterpret_cast<uint4*>(sReduce + 2 * 2 * 2 * 32);     // [2][2][32] = 2048 B
  float* sAlpha = reinterpret_cast<float*>(sP_u4 + 2 * 2 * 32);          // [2][2][8] = 128 B
  uint4* sQ_rope = reinterpret_cast<uint4*>(sAlpha + 2 * 2 * 8);         // [32][8] = 4096 B (total 47232 B)

  const uint32_t sKV_base = static_cast<uint32_t>(__cvta_generic_to_shared(sKV));
  const uint32_t sQR_base = static_cast<uint32_t>(__cvta_generic_to_shared(sQ_rope));

  mla_pdl_wait();

  {
    const int m0 = tid >> 3;
    const int c8 = tid & 7;
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int m_loc = m0 + pass * 16;
      const int c8_swiz = c8 ^ (m_loc & 7);
      const bf16* q_ptr = q_abs + ((long long)seq * MLA_H + m_loc) * MLA_KVDIM + c8 * 8;
#pragma unroll
      for (int blk = 0; blk < 8; ++blk)
        sKV[(blk * 32 + m_loc) * 8 + c8_swiz] =
            mla_bf16u4_to_f16u4_safe(*reinterpret_cast<const uint4*>(q_ptr + blk * 64));
      sQ_rope[m_loc * 8 + c8_swiz] = *reinterpret_cast<const uint4*>(q_ptr + 8 * 64);
    }
  }
  __syncthreads();

  const int a_row_qk = wm * 16 + (lane & 15);
  const int a_row_qk_sw = a_row_qk & 7;
  uint32_t q_reg[16][4];
#pragma unroll
  for (int s = 0; s < 16; ++s) {
    const int blk = wk * 4 + (s >> 2);
    const int k16 = s & 3;
    const int a_c8 = (2 * k16 + (lane >> 4)) ^ a_row_qk_sw;
    mla_ldmatrix_x4(q_reg[s], sKV_base + (((blk * 32 + a_row_qk) * 8 + a_c8) << 4));
  }
  __syncthreads();

  float o_acc[32][4];
#pragma unroll
  for (int nt = 0; nt < 32; ++nt) {
    o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f; o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
  }
  float m_state = -__builtin_inff();
  float l_state = 0.0f;

  const int kv_tok0 = tid >> 3;
  const int kv_sub = tid & 7;
  const int kv_t_in_page = kv_tok0;
  const int kv_half_sub = kv_sub >> 2;
  const int kv_sub_in_blk = kv_sub & 3;
  const int kv_sw = kv_tok0 & 7;
  const int kv_c_first = (2 * kv_sub_in_blk + kv_half_sub) ^ kv_sw;
  const int kv_c_second = (2 * kv_sub_in_blk + (1 - kv_half_sub)) ^ kv_sw;
  const int kv_rope_c = kv_sub ^ kv_sw;

  const int* bt_row = block_table + (long long)seq * max_blocks;
  const int kv_end = min(kv_len, p1 << 4);

  auto load_kv_pair = [&](int p_pair, int pg0, int pg1) {
#pragma unroll
    for (int po = 0; po < 2; ++po) {
      const int p = p_pair + po;
      const int kv_tok = po * 16 + kv_tok0;
      const int kv_global_tok = (p << 4) + kv_t_in_page;
      if (kv_global_tok < kv_end) {
        const char* tslot = mla_page_ptr(kv_cache, (po == 0) ? pg0 : pg1, mla_idx) +
                            (long long)kv_t_in_page * MLA_SLOT_BYTES;
        const float4 sc4 = *reinterpret_cast<const float4*>(tslot + 640);
        const uint4 r0 = *reinterpret_cast<const uint4*>(tslot + 0 * 128 + kv_sub * 16);
        const uint4 r1 = *reinterpret_cast<const uint4*>(tslot + 1 * 128 + kv_sub * 16);
        const uint4 r2 = *reinterpret_cast<const uint4*>(tslot + 2 * 128 + kv_sub * 16);
        const uint4 r3 = *reinterpret_cast<const uint4*>(tslot + 3 * 128 + kv_sub * 16);
        const uint4 kr = *reinterpret_cast<const uint4*>(tslot + 512 + kv_sub * 16);
        uint4 b0, b1;
        mla_dequant_fp8x16_to_f16_u4_exact(r0, sc4.x, b0, b1);
        { uint4* d = sKV + ((0 + kv_half_sub) * 32 + kv_tok) * 8; d[kv_c_first] = kv_half_sub ? b1 : b0; d[kv_c_second] = kv_half_sub ? b0 : b1; }
        mla_dequant_fp8x16_to_f16_u4_exact(r1, sc4.y, b0, b1);
        { uint4* d = sKV + ((2 + kv_half_sub) * 32 + kv_tok) * 8; d[kv_c_first] = kv_half_sub ? b1 : b0; d[kv_c_second] = kv_half_sub ? b0 : b1; }
        mla_dequant_fp8x16_to_f16_u4_exact(r2, sc4.z, b0, b1);
        { uint4* d = sKV + ((4 + kv_half_sub) * 32 + kv_tok) * 8; d[kv_c_first] = kv_half_sub ? b1 : b0; d[kv_c_second] = kv_half_sub ? b0 : b1; }
        mla_dequant_fp8x16_to_f16_u4_exact(r3, sc4.w, b0, b1);
        { uint4* d = sKV + ((6 + kv_half_sub) * 32 + kv_tok) * 8; d[kv_c_first] = kv_half_sub ? b1 : b0; d[kv_c_second] = kv_half_sub ? b0 : b1; }
        sKV[(8 * 32 + kv_tok) * 8 + kv_rope_c] = kr;
      } else {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int g = 0; g < 4; ++g) {
          uint4* d = sKV + ((2 * g + kv_half_sub) * 32 + kv_tok) * 8;
          d[kv_c_first] = z; d[kv_c_second] = z;
        }
        sKV[(8 * 32 + kv_tok) * 8 + kv_rope_c] = z;
      }
    }
  };

  const int g_mma = lane >> 2;
  const int tq_mma = lane & 3;
  const int b0_row_qk = (lane & 7) + 8 * (lane >> 4);
  const int b1_row_qk = 16 + b0_row_qk;
  const int b_row_qk_sw = b0_row_qk & 7;
  const int v_lane15 = lane & 15;
  const int v_lane_hi = lane >> 4;

  int pg0 = __ldg(&bt_row[p0]);
  int pg1 = (p0 + 1 < p1) ? __ldg(&bt_row[p0 + 1]) : 0;

  for (int p_pair = p0; p_pair < p1; p_pair += 2) {
    load_kv_pair(p_pair, pg0, pg1);
    if (p_pair + 2 < p1) {
      pg0 = __ldg(&bt_row[p_pair + 2]);
      pg1 = (p_pair + 3 < p1) ? __ldg(&bt_row[p_pair + 3]) : 0;
    }
    __syncthreads();

    float s_acc[4][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f},
                         {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    uint32_t b0_c[4], b1_c[4];
    {
      const int b_c8_0 = ((lane >> 3) & 1) ^ b_row_qk_sw;
      mla_ldmatrix_x4(b0_c, sKV_base + ((((wk * 4) * 32 + b0_row_qk) * 8 + b_c8_0) << 4));
      mla_ldmatrix_x4(b1_c, sKV_base + ((((wk * 4) * 32 + b1_row_qk) * 8 + b_c8_0) << 4));
    }
#pragma unroll
    for (int s = 0; s < 16; ++s) {
      mla_mma_m16n8k16_f16(s_acc[0], q_reg[s], b0_c[0], b0_c[1]);
      mla_mma_m16n8k16_f16(s_acc[1], q_reg[s], b0_c[2], b0_c[3]);
      if (s + 1 < 16) {
        const int ns = s + 1;
        const int blk_n = wk * 4 + (ns >> 2);
        const int k16_n = ns & 3;
        const int b_c8_n = (2 * k16_n + ((lane >> 3) & 1)) ^ b_row_qk_sw;
        mla_ldmatrix_x4(b0_c, sKV_base + (((blk_n * 32 + b0_row_qk) * 8 + b_c8_n) << 4));
      }
      mla_mma_m16n8k16_f16(s_acc[2], q_reg[s], b1_c[0], b1_c[1]);
      mla_mma_m16n8k16_f16(s_acc[3], q_reg[s], b1_c[2], b1_c[3]);
      if (s + 1 < 16) {
        const int ns = s + 1;
        const int blk_n = wk * 4 + (ns >> 2);
        const int k16_n = ns & 3;
        const int b_c8_n = (2 * k16_n + ((lane >> 3) & 1)) ^ b_row_qk_sw;
        mla_ldmatrix_x4(b1_c, sKV_base + (((blk_n * 32 + b1_row_qk) * 8 + b_c8_n) << 4));
      }
    }
#pragma unroll
    for (int rs = 0; rs < 2; ++rs) {
      const int k16 = wk * 2 + rs;
      const int a_c8 = (2 * k16 + (lane >> 4)) ^ a_row_qk_sw;
      const int b_c8 = (2 * k16 + ((lane >> 3) & 1)) ^ b_row_qk_sw;
      uint32_t qa[4];
      mla_ldmatrix_x4(qa, sQR_base + ((a_row_qk * 8 + a_c8) << 4));
      mla_ldmatrix_x4(b0_c, sKV_base + (((8 * 32 + b0_row_qk) * 8 + b_c8) << 4));
      mla_ldmatrix_x4(b1_c, sKV_base + (((8 * 32 + b1_row_qk) * 8 + b_c8) << 4));
      mla_mma_m16n8k16_bf16(s_acc[0], qa, b0_c[0], b0_c[1]);
      mla_mma_m16n8k16_bf16(s_acc[1], qa, b0_c[2], b0_c[3]);
      mla_mma_m16n8k16_bf16(s_acc[2], qa, b1_c[0], b1_c[1]);
      mla_mma_m16n8k16_bf16(s_acc[3], qa, b1_c[2], b1_c[3]);
    }

    float4* red_mine = sReduce + ((wm * 2 + wk) * 2) * 32;
    float4* red_other = sReduce + ((wm * 2 + (wk ^ 1)) * 2) * 32;
    if (wk == 0) {
      red_mine[0 * 32 + lane] = make_float4(s_acc[0][2], s_acc[0][3], s_acc[1][2], s_acc[1][3]);
      red_mine[1 * 32 + lane] = make_float4(s_acc[2][2], s_acc[2][3], s_acc[3][2], s_acc[3][3]);
    } else {
      red_mine[0 * 32 + lane] = make_float4(s_acc[0][0], s_acc[0][1], s_acc[1][0], s_acc[1][1]);
      red_mine[1 * 32 + lane] = make_float4(s_acc[2][0], s_acc[2][1], s_acc[3][0], s_acc[3][1]);
    }
    mla_bar_sync_64_pair(wm);

    const float4 o0 = red_other[0 * 32 + lane];
    const float4 o1 = red_other[1 * 32 + lane];
    float v[8];
    if (wk == 0) {
      v[0] = (s_acc[0][0] + o0.x) * MLA_SCALE_LOG2E; v[1] = (s_acc[0][1] + o0.y) * MLA_SCALE_LOG2E;
      v[2] = (s_acc[1][0] + o0.z) * MLA_SCALE_LOG2E; v[3] = (s_acc[1][1] + o0.w) * MLA_SCALE_LOG2E;
      v[4] = (s_acc[2][0] + o1.x) * MLA_SCALE_LOG2E; v[5] = (s_acc[2][1] + o1.y) * MLA_SCALE_LOG2E;
      v[6] = (s_acc[3][0] + o1.z) * MLA_SCALE_LOG2E; v[7] = (s_acc[3][1] + o1.w) * MLA_SCALE_LOG2E;
    } else {
      v[0] = (s_acc[0][2] + o0.x) * MLA_SCALE_LOG2E; v[1] = (s_acc[0][3] + o0.y) * MLA_SCALE_LOG2E;
      v[2] = (s_acc[1][2] + o0.z) * MLA_SCALE_LOG2E; v[3] = (s_acc[1][3] + o0.w) * MLA_SCALE_LOG2E;
      v[4] = (s_acc[2][2] + o1.x) * MLA_SCALE_LOG2E; v[5] = (s_acc[2][3] + o1.y) * MLA_SCALE_LOG2E;
      v[6] = (s_acc[3][2] + o1.z) * MLA_SCALE_LOG2E; v[7] = (s_acc[3][3] + o1.w) * MLA_SCALE_LOG2E;
    }

    const int kv_tile_start = p_pair << 4;
    float alpha = 1.0f;
    uint4 my_p;
    if (kv_tile_start + 32 <= kv_end) {
      float rmax = fmaxf(fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3])),
                         fmaxf(fmaxf(v[4], v[5]), fmaxf(v[6], v[7])));
      rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
      rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
      const float m_new = fmaxf(m_state, rmax);
      alpha = (m_state == -__builtin_inff()) ? 0.0f : mla_fast_exp2(m_state - m_new);
      float p[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) p[i] = mla_fast_exp2(v[i] - m_new);
      float psum = ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
      psum += __shfl_xor_sync(0xffffffffu, psum, 1);
      psum += __shfl_xor_sync(0xffffffffu, psum, 2);
      l_state = fmaf(l_state, alpha, psum);
      m_state = m_new;
      my_p = make_uint4(mla_pack_f2_f16x2(p[0], p[1]), mla_pack_f2_f16x2(p[2], p[3]),
                        mla_pack_f2_f16x2(p[4], p[5]), mla_pack_f2_f16x2(p[6], p[7]));
    } else if (kv_tile_start < kv_end) {
      const int c_base = kv_tile_start + 2 * tq_mma;
      bool val_ok[8];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        val_ok[2 * nt + 0] = (c_base + nt * 8 + 0 < kv_end);
        val_ok[2 * nt + 1] = (c_base + nt * 8 + 1 < kv_end);
        if (!val_ok[2 * nt + 0]) v[2 * nt + 0] = -__builtin_inff();
        if (!val_ok[2 * nt + 1]) v[2 * nt + 1] = -__builtin_inff();
      }
      float rmax = fmaxf(fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3])),
                         fmaxf(fmaxf(v[4], v[5]), fmaxf(v[6], v[7])));
      rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
      rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
      const float m_new = fmaxf(m_state, rmax);
      alpha = (m_state == -__builtin_inff()) ? 0.0f : mla_fast_exp2(m_state - m_new);
      float p[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) p[i] = val_ok[i] ? mla_fast_exp2(v[i] - m_new) : 0.0f;
      float psum = ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
      psum += __shfl_xor_sync(0xffffffffu, psum, 1);
      psum += __shfl_xor_sync(0xffffffffu, psum, 2);
      l_state = fmaf(l_state, alpha, psum);
      m_state = m_new;
      my_p = make_uint4(mla_pack_f2_f16x2(p[0], p[1]), mla_pack_f2_f16x2(p[2], p[3]),
                        mla_pack_f2_f16x2(p[4], p[5]), mla_pack_f2_f16x2(p[6], p[7]));
    } else {
      my_p = make_uint4(0u, 0u, 0u, 0u);
    }

    sP_u4[(wm * 2 + wk) * 32 + lane] = my_p;
    if (tq_mma == 0) sAlpha[(wm * 2 + wk) * 8 + g_mma] = alpha;
    mla_bar_sync_64_pair(wm);

    const float alpha_lo = sAlpha[(wm * 2 + 0) * 8 + g_mma];
    const float alpha_hi = sAlpha[(wm * 2 + 1) * 8 + g_mma];
    if (!__all_sync(0xffffffffu, alpha_lo == 1.0f)) {
#pragma unroll
      for (int nt = 0; nt < 32; ++nt) { o_acc[nt][0] *= alpha_lo; o_acc[nt][1] *= alpha_lo; }
    }
    if (!__all_sync(0xffffffffu, alpha_hi == 1.0f)) {
#pragma unroll
      for (int nt = 0; nt < 32; ++nt) { o_acc[nt][2] *= alpha_hi; o_acc[nt][3] *= alpha_hi; }
    }

    if (p_pair + 2 < p1) {
#pragma unroll
      for (int po = 0; po < 2; ++po) {
        const int p_nxt = p_pair + 2 + po;
        if (((p_nxt << 4) + kv_t_in_page) < kv_end) {
          const char* tslot = mla_page_ptr(kv_cache, (po == 0) ? pg0 : pg1, mla_idx) +
                              (long long)kv_t_in_page * MLA_SLOT_BYTES;
          if (kv_sub < 5) {
            asm volatile("prefetch.global.L1 [%0];" :: "l"(tslot + kv_sub * 128));
          } else if (kv_sub == 5) {
            asm volatile("prefetch.global.L1 [%0];" :: "l"(tslot + 640));
          }
        }
      }
    }

    const uint4 other_p = sP_u4[(wm * 2 + (wk ^ 1)) * 32 + lane];
    const uint4 p_lo = (wk == 0) ? my_p : other_p;
    const uint4 p_hi = (wk == 0) ? other_p : my_p;

#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const uint32_t a[4] = {
          (ks == 0) ? p_lo.x : p_lo.z,
          (ks == 0) ? p_hi.x : p_hi.z,
          (ks == 0) ? p_lo.y : p_lo.w,
          (ks == 0) ? p_hi.y : p_hi.w,
      };
      const int v_row = ks * 16 + v_lane15;
      const int v_sw = v_row & 7;
      uint32_t b_cur[4], b_nxt[4];
      mla_ldmatrix_x4_trans(b_cur, sKV_base + ((((wk * 4) * 32 + v_row) * 8 + (v_lane_hi ^ v_sw)) << 4));
#pragma unroll
      for (int step = 0; step < 16; ++step) {
        const int nt = step * 2;
        if (step + 1 < 16) {
          const int ns = step + 1;
          const int blk_n = wk * 4 + (ns >> 2);
          const int n16_n = ns & 3;
          const int v_c8_n = (2 * n16_n + v_lane_hi) ^ v_sw;
          mla_ldmatrix_x4_trans(b_nxt, sKV_base + (((blk_n * 32 + v_row) * 8 + v_c8_n) << 4));
        }
        mla_mma_m16n8k16_f16(o_acc[nt],     a, b_cur[0], b_cur[1]);
        mla_mma_m16n8k16_f16(o_acc[nt + 1], a, b_cur[2], b_cur[3]);
        if (step + 1 < 16) {
          b_cur[0] = b_nxt[0]; b_cur[1] = b_nxt[1]; b_cur[2] = b_nxt[2]; b_cur[3] = b_nxt[3];
        }
      }
    }
    if (p_pair + 2 < p1) __syncthreads();
  }

  if (tq_mma == 0) {
    const int h = wm * 16 + wk * 8 + g_mma;
    const long long ml_idx = ((long long)seq * MLA_H + h) * num_splits + sp;
    partial_m[ml_idx] = (l_state > 0.0f) ? (m_state * MLA_LN2) : -__builtin_inff();
    partial_l[ml_idx] = l_state;
  }
  const int h_lo = wm * 16 + g_mma;
  const int h_hi = h_lo + 8;
  const int d_base = wk * 256 + 2 * tq_mma;
  float* dst_lo = partial_o + (((long long)seq * MLA_H + h_lo) * num_splits + sp) * MLA_LAT + d_base;
  float* dst_hi = partial_o + (((long long)seq * MLA_H + h_hi) * num_splits + sp) * MLA_LAT + d_base;
#pragma unroll
  for (int nt = 0; nt < 32; ++nt) {
    *reinterpret_cast<float2*>(dst_lo + nt * 8) = make_float2(o_acc[nt][0], o_acc[nt][1]);
    *reinterpret_cast<float2*>(dst_hi + nt * 8) = make_float2(o_acc[nt][2], o_acc[nt][3]);
  }
  mla_pdl_launch_dependents();
}

// Pipelined cp.async.cg + exact FP32-scale Split-KV MLA Attention (rows_per_seq == 2 or 4).
// Grid: [rows_per_seq / 2, seqs, num_splits], Block: [256, 1, 1], Dynamic SMEM: 94976 B, PDL.
extern "C" __global__ __launch_bounds__(256, 1) void mla_attn_fp8_split_tc_m64_v2(
    const bf16* __restrict__ q_abs,          // [seqs * rows_per_seq, 32, 576]
    const void* __restrict__ kv_cache,
    const int* __restrict__ block_table,     // [seqs, max_blocks]
    const long long* __restrict__ positions, // [seqs * rows_per_seq]
    float* __restrict__ partial_o,           // [seqs * rows_per_seq, 32, num_splits, 512]
    float* __restrict__ partial_m,           // [seqs * rows_per_seq, 32, num_splits]
    float* __restrict__ partial_l,           // [seqs * rows_per_seq, 32, num_splits]
    int seqs,
    int rows_per_seq,
    int mla_idx,
    int max_blocks,
    int num_splits) {
  const int r_grp = blockIdx.x;
  const int seq = blockIdx.y;
  const int sp = blockIdx.z;
  const int r0 = seq * rows_per_seq + r_grp * 2;
  if (seq >= seqs || sp >= num_splits || r_grp * 2 >= rows_per_seq) return;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int wm = wid >> 1;
  const int wk = wid & 1;

  const int pos0 = static_cast<int>(positions[r0]);
  const int pos1 = static_cast<int>(positions[r0 + 1]);
  const int max_kv_len = max(pos0, pos1) + 1;
  const int total_pages = (max_kv_len > 0) ? ((max_kv_len + MLA_PAGE - 1) >> 4) : 0;
  const int total_pairs = (total_pages + 1) >> 1;
  const int pair0 = (sp * total_pairs) / num_splits;
  const int pair1 = ((sp + 1) * total_pairs) / num_splits;
  const int p0 = pair0 << 1;
  const int p1 = min(total_pages, pair1 << 1);

  if (p0 >= p1) {
    if (tid < 64) {
      const int qb = tid >> 5;
      const int h = tid & 31;
      const long long ml_idx = ((long long)(r0 + qb) * MLA_H + h) * num_splits + sp;
      partial_m[ml_idx] = -__builtin_inff();
      partial_l[ml_idx] = 0.0f;
    }
    mla_pdl_launch_dependents();
    return;
  }

  const int my_pos = (wm < 2) ? pos0 : pos1;
  const int kv_end = min(max_kv_len, p1 << 4);
  const int my_end = min(my_pos + 1, kv_end);

  extern __shared__ __align__(128) uint8_t smem_m64v2[];
  uint4* sKV = reinterpret_cast<uint4*>(smem_m64v2);                    // [2][9][32][8] = 73728 B
  float4* sReduce = reinterpret_cast<float4*>(sKV + 2 * 9 * 32 * 8);    // [4][2][2][32] = 8192 B
  uint4* sP_u4 = reinterpret_cast<uint4*>(sReduce + 4 * 2 * 2 * 32);    // [4][2][32] = 4096 B
  float* sAlpha = reinterpret_cast<float*>(sP_u4 + 4 * 2 * 32);         // [4][2][8] = 256 B
  uint4* sQ_rope = reinterpret_cast<uint4*>(sAlpha + 4 * 2 * 8);        // [64][8] = 8192 B
  float4* sRawSc = reinterpret_cast<float4*>(sQ_rope + 64 * 8);         // [32] = 512 B (total 94976 B)

  const uint32_t sKV0_base = static_cast<uint32_t>(__cvta_generic_to_shared(sKV));
  const uint32_t sQR_base = static_cast<uint32_t>(__cvta_generic_to_shared(sQ_rope));
  const uint32_t sSc_base = static_cast<uint32_t>(__cvta_generic_to_shared(sRawSc));

  mla_pdl_wait();

  {
    const int m_loc = tid >> 3;
    const int c8 = tid & 7;
    const int c8_swiz = c8 ^ (m_loc & 7);
#pragma unroll
    for (int qb = 0; qb < 2; ++qb) {
      uint4* dst_buf = sKV + qb * (9 * 32 * 8);
      const bf16* q_ptr = q_abs + ((long long)(r0 + qb) * MLA_H + m_loc) * MLA_KVDIM + c8 * 8;
#pragma unroll
      for (int blk = 0; blk < 8; ++blk)
        dst_buf[(blk * 32 + m_loc) * 8 + c8_swiz] =
            mla_bf16u4_to_f16u4_safe(*reinterpret_cast<const uint4*>(q_ptr + blk * 64));
      sQ_rope[(qb * 32 + m_loc) * 8 + c8_swiz] = *reinterpret_cast<const uint4*>(q_ptr + 8 * 64);
    }
  }
  __syncthreads();

  const int q_buf = wm >> 1;
  const int a_row_qk = (wm & 1) * 16 + (lane & 15);
  const int a_row_qk_sw = a_row_qk & 7;
  const uint32_t q_src_base = sKV0_base + (q_buf ? 36864u : 0u);

  uint32_t q_reg[16][4];
#pragma unroll
  for (int s = 0; s < 16; ++s) {
    const int blk = wk * 4 + (s >> 2);
    const int k16 = s & 3;
    const int a_c8 = (2 * k16 + (lane >> 4)) ^ a_row_qk_sw;
    mla_ldmatrix_x4(q_reg[s], q_src_base + (((blk * 32 + a_row_qk) * 8 + a_c8) << 4));
  }
  __syncthreads();

  float o_acc[32][4];
#pragma unroll
  for (int nt = 0; nt < 32; ++nt) {
    o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f; o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
  }
  float m_state = -__builtin_inff();
  float l_state = 0.0f;

  const int kv_tok = tid >> 3;
  const int kv_sub = tid & 7;
  const int kv_page_off = kv_tok >> 4;
  const int kv_t_in_page = kv_tok & 15;
  const int kv_half_sub = kv_sub >> 2;
  const int kv_sub_in_blk = kv_sub & 3;
  const int kv_sw = kv_tok & 7;
  const int kv_c_first = (2 * kv_sub_in_blk + kv_half_sub) ^ kv_sw;
  const int kv_c_second = (2 * kv_sub_in_blk + (1 - kv_half_sub)) ^ kv_sw;
  const int kv_rope_c = kv_sub ^ kv_sw;

  const int* bt_row = block_table + (long long)seq * max_blocks;

  auto issue_raw_kv = [&](uint32_t dst_base, int p_pair, int page_id) {
    const int p = p_pair + kv_page_off;
    const int kv_global_tok = (p << 4) + kv_t_in_page;
    const bool ok = (kv_global_tok < kv_end);
    const char* tslot = ok
        ? (mla_page_ptr(kv_cache, page_id, mla_idx) + (long long)kv_t_in_page * MLA_SLOT_BYTES)
        : reinterpret_cast<const char*>(kv_cache);
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      mla_cp_async_16_ca_zfill(
          dst_base + ((((4 + g) * 32 + kv_tok) * 8 + kv_sub) << 4),
          tslot + g * 128 + kv_sub * 16, ok);
    }
    mla_cp_async_16_ca_zfill(
        dst_base + (((8 * 32 + kv_tok) * 8 + kv_rope_c) << 4),
        tslot + 512 + kv_sub * 16, ok);
    if (kv_sub == 0) {
      mla_cp_async_16_ca_zfill(sSc_base + (kv_tok << 4), tslot + 640, ok);
    }
    mla_cp_async_commit();
  };

  auto dequant_inplace = [&](uint4* dst_kv) {
    mla_cp_async_wait<0>();
    __syncwarp();
    const float4 sc4 = sRawSc[kv_tok];
    const uint4 r0 = dst_kv[(4 * 32 + kv_tok) * 8 + kv_sub];
    const uint4 r1 = dst_kv[(5 * 32 + kv_tok) * 8 + kv_sub];
    const uint4 r2 = dst_kv[(6 * 32 + kv_tok) * 8 + kv_sub];
    const uint4 r3 = dst_kv[(7 * 32 + kv_tok) * 8 + kv_sub];
    __syncwarp();
    uint4 b0, b1;
    mla_dequant_fp8x16_to_f16_u4_exact(r0, sc4.x, b0, b1);
    { uint4* d = dst_kv + ((0 + kv_half_sub) * 32 + kv_tok) * 8; d[kv_c_first] = kv_half_sub ? b1 : b0; d[kv_c_second] = kv_half_sub ? b0 : b1; }
    mla_dequant_fp8x16_to_f16_u4_exact(r1, sc4.y, b0, b1);
    { uint4* d = dst_kv + ((2 + kv_half_sub) * 32 + kv_tok) * 8; d[kv_c_first] = kv_half_sub ? b1 : b0; d[kv_c_second] = kv_half_sub ? b0 : b1; }
    mla_dequant_fp8x16_to_f16_u4_exact(r2, sc4.z, b0, b1);
    { uint4* d = dst_kv + ((4 + kv_half_sub) * 32 + kv_tok) * 8; d[kv_c_first] = kv_half_sub ? b1 : b0; d[kv_c_second] = kv_half_sub ? b0 : b1; }
    mla_dequant_fp8x16_to_f16_u4_exact(r3, sc4.w, b0, b1);
    { uint4* d = dst_kv + ((6 + kv_half_sub) * 32 + kv_tok) * 8; d[kv_c_first] = kv_half_sub ? b1 : b0; d[kv_c_second] = kv_half_sub ? b0 : b1; }
  };

  const int page0 = ((p0 + kv_page_off) < p1) ? __ldg(&bt_row[p0 + kv_page_off]) : 0;
  issue_raw_kv(sKV0_base, p0, page0);
  int page_nxt = ((p0 + 2 + kv_page_off) < p1) ? __ldg(&bt_row[p0 + 2 + kv_page_off]) : 0;
  dequant_inplace(sKV);
  __syncthreads();

  const int g_mma = lane >> 2;
  const int tq_mma = lane & 3;
  const int b0_row_qk = (lane & 7) + 8 * (lane >> 4);
  const int b1_row_qk = 16 + b0_row_qk;
  const int b_row_qk_sw = b0_row_qk & 7;
  const int v_lane15 = lane & 15;
  const int v_lane_hi = lane >> 4;

  for (int p_pair = p0; p_pair < p1; p_pair += 2) {
    const int cur = ((p_pair - p0) >> 1) & 1;
    const uint32_t cur_base = sKV0_base + (cur ? 36864u : 0u);
    const uint32_t nxt_base = sKV0_base + (cur ? 0u : 36864u);
    const bool has_next = (p_pair + 2 < p1);

    if (has_next) {
      issue_raw_kv(nxt_base, p_pair + 2, page_nxt);
      if (p_pair + 4 + kv_page_off < p1) {
        page_nxt = __ldg(&bt_row[p_pair + 4 + kv_page_off]);
      }
    }

    float s_acc[4][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f},
                         {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    uint32_t b0_c[4], b1_c[4];
    {
      const int b_c8_0 = ((lane >> 3) & 1) ^ b_row_qk_sw;
      mla_ldmatrix_x4(b0_c, cur_base + ((((wk * 4) * 32 + b0_row_qk) * 8 + b_c8_0) << 4));
      mla_ldmatrix_x4(b1_c, cur_base + ((((wk * 4) * 32 + b1_row_qk) * 8 + b_c8_0) << 4));
    }
#pragma unroll
    for (int s = 0; s < 16; ++s) {
      mla_mma_m16n8k16_f16(s_acc[0], q_reg[s], b0_c[0], b0_c[1]);
      mla_mma_m16n8k16_f16(s_acc[1], q_reg[s], b0_c[2], b0_c[3]);
      if (s + 1 < 16) {
        const int ns = s + 1;
        const int blk_n = wk * 4 + (ns >> 2);
        const int k16_n = ns & 3;
        const int b_c8_n = (2 * k16_n + ((lane >> 3) & 1)) ^ b_row_qk_sw;
        mla_ldmatrix_x4(b0_c, cur_base + (((blk_n * 32 + b0_row_qk) * 8 + b_c8_n) << 4));
      }
      mla_mma_m16n8k16_f16(s_acc[2], q_reg[s], b1_c[0], b1_c[1]);
      mla_mma_m16n8k16_f16(s_acc[3], q_reg[s], b1_c[2], b1_c[3]);
      if (s + 1 < 16) {
        const int ns = s + 1;
        const int blk_n = wk * 4 + (ns >> 2);
        const int k16_n = ns & 3;
        const int b_c8_n = (2 * k16_n + ((lane >> 3) & 1)) ^ b_row_qk_sw;
        mla_ldmatrix_x4(b1_c, cur_base + (((blk_n * 32 + b1_row_qk) * 8 + b_c8_n) << 4));
      }
    }
#pragma unroll
    for (int rs = 0; rs < 2; ++rs) {
      const int k16 = wk * 2 + rs;
      const int a_c8 = (2 * k16 + (lane >> 4)) ^ a_row_qk_sw;
      const int b_c8 = (2 * k16 + ((lane >> 3) & 1)) ^ b_row_qk_sw;
      uint32_t qa[4];
      mla_ldmatrix_x4(qa, sQR_base + (((q_buf * 32 + a_row_qk) * 8 + a_c8) << 4));
      mla_ldmatrix_x4(b0_c, cur_base + (((8 * 32 + b0_row_qk) * 8 + b_c8) << 4));
      mla_ldmatrix_x4(b1_c, cur_base + (((8 * 32 + b1_row_qk) * 8 + b_c8) << 4));
      mla_mma_m16n8k16_bf16(s_acc[0], qa, b0_c[0], b0_c[1]);
      mla_mma_m16n8k16_bf16(s_acc[1], qa, b0_c[2], b0_c[3]);
      mla_mma_m16n8k16_bf16(s_acc[2], qa, b1_c[0], b1_c[1]);
      mla_mma_m16n8k16_bf16(s_acc[3], qa, b1_c[2], b1_c[3]);
    }

    float4* red_mine = sReduce + ((wm * 2 + wk) * 2) * 32;
    float4* red_other = sReduce + ((wm * 2 + (wk ^ 1)) * 2) * 32;
    if (wk == 0) {
      red_mine[0 * 32 + lane] = make_float4(s_acc[0][2], s_acc[0][3], s_acc[1][2], s_acc[1][3]);
      red_mine[1 * 32 + lane] = make_float4(s_acc[2][2], s_acc[2][3], s_acc[3][2], s_acc[3][3]);
    } else {
      red_mine[0 * 32 + lane] = make_float4(s_acc[0][0], s_acc[0][1], s_acc[1][0], s_acc[1][1]);
      red_mine[1 * 32 + lane] = make_float4(s_acc[2][0], s_acc[2][1], s_acc[3][0], s_acc[3][1]);
    }
    mla_bar_sync_64_pair(wm);

    const float4 o0 = red_other[0 * 32 + lane];
    const float4 o1 = red_other[1 * 32 + lane];
    float v[8];
    if (wk == 0) {
      v[0] = (s_acc[0][0] + o0.x) * MLA_SCALE_LOG2E; v[1] = (s_acc[0][1] + o0.y) * MLA_SCALE_LOG2E;
      v[2] = (s_acc[1][0] + o0.z) * MLA_SCALE_LOG2E; v[3] = (s_acc[1][1] + o0.w) * MLA_SCALE_LOG2E;
      v[4] = (s_acc[2][0] + o1.x) * MLA_SCALE_LOG2E; v[5] = (s_acc[2][1] + o1.y) * MLA_SCALE_LOG2E;
      v[6] = (s_acc[3][0] + o1.z) * MLA_SCALE_LOG2E; v[7] = (s_acc[3][1] + o1.w) * MLA_SCALE_LOG2E;
    } else {
      v[0] = (s_acc[0][2] + o0.x) * MLA_SCALE_LOG2E; v[1] = (s_acc[0][3] + o0.y) * MLA_SCALE_LOG2E;
      v[2] = (s_acc[1][2] + o0.z) * MLA_SCALE_LOG2E; v[3] = (s_acc[1][3] + o0.w) * MLA_SCALE_LOG2E;
      v[4] = (s_acc[2][2] + o1.x) * MLA_SCALE_LOG2E; v[5] = (s_acc[2][3] + o1.y) * MLA_SCALE_LOG2E;
      v[6] = (s_acc[3][2] + o1.z) * MLA_SCALE_LOG2E; v[7] = (s_acc[3][3] + o1.w) * MLA_SCALE_LOG2E;
    }

    const int kv_tile_start = p_pair << 4;
    float alpha = 1.0f;
    uint4 my_p;
    if (kv_tile_start + 32 <= my_end) {
      float rmax = fmaxf(fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3])),
                         fmaxf(fmaxf(v[4], v[5]), fmaxf(v[6], v[7])));
      rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
      rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
      const float m_new = fmaxf(m_state, rmax);
      alpha = (m_state == -__builtin_inff()) ? 0.0f : mla_fast_exp2(m_state - m_new);
      float p[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) p[i] = mla_fast_exp2(v[i] - m_new);
      float psum = ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
      psum += __shfl_xor_sync(0xffffffffu, psum, 1);
      psum += __shfl_xor_sync(0xffffffffu, psum, 2);
      l_state = fmaf(l_state, alpha, psum);
      m_state = m_new;
      my_p = make_uint4(mla_pack_f2_f16x2(p[0], p[1]), mla_pack_f2_f16x2(p[2], p[3]),
                        mla_pack_f2_f16x2(p[4], p[5]), mla_pack_f2_f16x2(p[6], p[7]));
    } else if (kv_tile_start < my_end) {
      const int c_base = kv_tile_start + 2 * tq_mma;
      bool val_ok[8];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        val_ok[2 * nt + 0] = (c_base + nt * 8 + 0 < my_end);
        val_ok[2 * nt + 1] = (c_base + nt * 8 + 1 < my_end);
        if (!val_ok[2 * nt + 0]) v[2 * nt + 0] = -__builtin_inff();
        if (!val_ok[2 * nt + 1]) v[2 * nt + 1] = -__builtin_inff();
      }
      float rmax = fmaxf(fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3])),
                         fmaxf(fmaxf(v[4], v[5]), fmaxf(v[6], v[7])));
      rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
      rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
      const float m_new = fmaxf(m_state, rmax);
      alpha = (m_state == -__builtin_inff()) ? 0.0f : mla_fast_exp2(m_state - m_new);
      float p[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) p[i] = val_ok[i] ? mla_fast_exp2(v[i] - m_new) : 0.0f;
      float psum = ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
      psum += __shfl_xor_sync(0xffffffffu, psum, 1);
      psum += __shfl_xor_sync(0xffffffffu, psum, 2);
      l_state = fmaf(l_state, alpha, psum);
      m_state = m_new;
      my_p = make_uint4(mla_pack_f2_f16x2(p[0], p[1]), mla_pack_f2_f16x2(p[2], p[3]),
                        mla_pack_f2_f16x2(p[4], p[5]), mla_pack_f2_f16x2(p[6], p[7]));
    } else {
      my_p = make_uint4(0u, 0u, 0u, 0u);
    }

    sP_u4[(wm * 2 + wk) * 32 + lane] = my_p;
    if (tq_mma == 0) sAlpha[(wm * 2 + wk) * 8 + g_mma] = alpha;
    mla_bar_sync_64_pair(wm);

    const float alpha_lo = sAlpha[(wm * 2 + 0) * 8 + g_mma];
    const float alpha_hi = sAlpha[(wm * 2 + 1) * 8 + g_mma];
    if (!__all_sync(0xffffffffu, alpha_lo == 1.0f)) {
#pragma unroll
      for (int nt = 0; nt < 32; ++nt) { o_acc[nt][0] *= alpha_lo; o_acc[nt][1] *= alpha_lo; }
    }
    if (!__all_sync(0xffffffffu, alpha_hi == 1.0f)) {
#pragma unroll
      for (int nt = 0; nt < 32; ++nt) { o_acc[nt][2] *= alpha_hi; o_acc[nt][3] *= alpha_hi; }
    }

    const uint4 other_p = sP_u4[(wm * 2 + (wk ^ 1)) * 32 + lane];
    const uint4 p_lo = (wk == 0) ? my_p : other_p;
    const uint4 p_hi = (wk == 0) ? other_p : my_p;

#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const uint32_t a[4] = {
          (ks == 0) ? p_lo.x : p_lo.z,
          (ks == 0) ? p_hi.x : p_hi.z,
          (ks == 0) ? p_lo.y : p_lo.w,
          (ks == 0) ? p_hi.y : p_hi.w,
      };
      const int v_row = ks * 16 + v_lane15;
      const int v_sw = v_row & 7;
      uint32_t b_cur[4], b_nxt[4];
      mla_ldmatrix_x4_trans(b_cur, cur_base + ((((wk * 4) * 32 + v_row) * 8 + (v_lane_hi ^ v_sw)) << 4));
#pragma unroll
      for (int step = 0; step < 16; ++step) {
        const int nt = step * 2;
        if (step + 1 < 16) {
          const int ns = step + 1;
          const int blk_n = wk * 4 + (ns >> 2);
          const int n16_n = ns & 3;
          const int v_c8_n = (2 * n16_n + v_lane_hi) ^ v_sw;
          mla_ldmatrix_x4_trans(b_nxt, cur_base + (((blk_n * 32 + v_row) * 8 + v_c8_n) << 4));
        }
        mla_mma_m16n8k16_f16(o_acc[nt],     a, b_cur[0], b_cur[1]);
        mla_mma_m16n8k16_f16(o_acc[nt + 1], a, b_cur[2], b_cur[3]);
        if (step + 1 < 16) {
          b_cur[0] = b_nxt[0]; b_cur[1] = b_nxt[1]; b_cur[2] = b_nxt[2]; b_cur[3] = b_nxt[3];
        }
      }
    }

    if (has_next) {
      dequant_inplace(sKV + (cur ^ 1) * (9 * 32 * 8));
      __syncthreads();
    }
  }

  const int my_r = r0 + (wm >> 1);
  if (tq_mma == 0) {
    const int h = (wm & 1) * 16 + wk * 8 + g_mma;
    const long long ml_idx = ((long long)my_r * MLA_H + h) * num_splits + sp;
    partial_m[ml_idx] = (l_state > 0.0f) ? (m_state * MLA_LN2) : -__builtin_inff();
    partial_l[ml_idx] = l_state;
  }
  const int h_lo = (wm & 1) * 16 + g_mma;
  const int h_hi = h_lo + 8;
  const int d_base = wk * 256 + 2 * tq_mma;
  float* dst_lo = partial_o + (((long long)my_r * MLA_H + h_lo) * num_splits + sp) * MLA_LAT + d_base;
  float* dst_hi = partial_o + (((long long)my_r * MLA_H + h_hi) * num_splits + sp) * MLA_LAT + d_base;
#pragma unroll
  for (int nt = 0; nt < 32; ++nt) {
    *reinterpret_cast<float2*>(dst_lo + nt * 8) = make_float2(o_acc[nt][0], o_acc[nt][1]);
    *reinterpret_cast<float2*>(dst_hi + nt * 8) = make_float2(o_acc[nt][2], o_acc[nt][3]);
  }
  mla_pdl_launch_dependents();
}

// Tree-masked pipelined cp.async.cg + exact FP32-scale Split-KV MLA Attention (M = 4 dynamic tree).
// Takes ORIGINAL linear positions [seqs * 4] (P + 0..3) and packed uint32_t tree_topo [seqs].
// Uses zero-overhead unmasked fast path for prefix 0..P-1 and 4-bit ancestor mask on tail P..P+3.
// Grid: [2, seqs, num_splits], Block: [256, 1, 1], Dynamic SMEM: 94976 B, PDL.
extern "C" __global__ __launch_bounds__(256, 1) void mla_attn_fp8_split_tc_m64_tree4(
    const bf16* __restrict__ q_abs,          // [seqs * 4, 32, 576]
    const void* __restrict__ kv_cache,
    const int* __restrict__ block_table,     // [seqs, max_blocks]
    const long long* __restrict__ positions, // [seqs * 4] (original P + 0..3)
    const uint32_t* __restrict__ tree_topo,  // [seqs]
    float* __restrict__ partial_o,           // [seqs * 4, 32, num_splits, 512]
    float* __restrict__ partial_m,           // [seqs * 4, 32, num_splits]
    float* __restrict__ partial_l,           // [seqs * 4, 32, num_splits]
    int seqs,
    int rows_per_seq,
    int mla_idx,
    int max_blocks,
    int num_splits) {
  const int r_grp = blockIdx.x;
  const int seq = blockIdx.y;
  const int sp = blockIdx.z;
  const int r0 = seq * rows_per_seq + r_grp * 2;
  if (seq >= seqs || sp >= num_splits || r_grp * 2 >= rows_per_seq) return;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int wm = wid >> 1;
  const int wk = wid & 1;

  const int P = static_cast<int>(positions[seq * rows_per_seq]);
  const int pos0 = static_cast<int>(positions[r0]);
  const int pos1 = static_cast<int>(positions[r0 + 1]);
  const int max_kv_len = max(pos0, pos1) + 1;
  const int total_pages = (max_kv_len > 0) ? ((max_kv_len + MLA_PAGE - 1) >> 4) : 0;
  const int total_pairs = (total_pages + 1) >> 1;
  const int pair0 = (sp * total_pairs) / num_splits;
  const int pair1 = ((sp + 1) * total_pairs) / num_splits;
  const int p0 = pair0 << 1;
  const int p1 = min(total_pages, pair1 << 1);

  if (p0 >= p1) {
    if (tid < 64) {
      const int qb = tid >> 5;
      const int h = tid & 31;
      const long long ml_idx = ((long long)(r0 + qb) * MLA_H + h) * num_splits + sp;
      partial_m[ml_idx] = -__builtin_inff();
      partial_l[ml_idx] = 0.0f;
    }
    mla_pdl_launch_dependents();
    return;
  }

  const int my_pos = (wm < 2) ? pos0 : pos1;
  const int kv_end = min(max_kv_len, p1 << 4);
  const int my_end = min(my_pos + 1, kv_end);
  const int unmasked_end = min(P, my_end);
  const int local_i = r_grp * 2 + (wm >> 1);

  extern __shared__ __align__(128) uint8_t smem_m64_tree4[];
  uint4* sKV = reinterpret_cast<uint4*>(smem_m64_tree4);                // [2][9][32][8] = 73728 B
  float4* sReduce = reinterpret_cast<float4*>(sKV + 2 * 9 * 32 * 8);    // [4][2][2][32] = 8192 B
  uint4* sP_u4 = reinterpret_cast<uint4*>(sReduce + 4 * 2 * 2 * 32);    // [4][2][32] = 4096 B
  float* sAlpha = reinterpret_cast<float*>(sP_u4 + 4 * 2 * 32);         // [4][2][8] = 256 B
  uint4* sQ_rope = reinterpret_cast<uint4*>(sAlpha + 4 * 2 * 8);        // [64][8] = 8192 B
  float4* sRawSc = reinterpret_cast<float4*>(sQ_rope + 64 * 8);         // [32] = 512 B (total 94976 B)

  const uint32_t sKV0_base = static_cast<uint32_t>(__cvta_generic_to_shared(sKV));
  const uint32_t sQR_base = static_cast<uint32_t>(__cvta_generic_to_shared(sQ_rope));
  const uint32_t sSc_base = static_cast<uint32_t>(__cvta_generic_to_shared(sRawSc));

  mla_pdl_wait();

  const uint32_t my_mask = (tree_topo[seq] >> (8 + 4 * local_i)) & 0xFu;

  {
    const int m_loc = tid >> 3;
    const int c8 = tid & 7;
    const int c8_swiz = c8 ^ (m_loc & 7);
#pragma unroll
    for (int qb = 0; qb < 2; ++qb) {
      uint4* dst_buf = sKV + qb * (9 * 32 * 8);
      const bf16* q_ptr = q_abs + ((long long)(r0 + qb) * MLA_H + m_loc) * MLA_KVDIM + c8 * 8;
#pragma unroll
      for (int blk = 0; blk < 8; ++blk)
        dst_buf[(blk * 32 + m_loc) * 8 + c8_swiz] =
            mla_bf16u4_to_f16u4_safe(*reinterpret_cast<const uint4*>(q_ptr + blk * 64));
      sQ_rope[(qb * 32 + m_loc) * 8 + c8_swiz] = *reinterpret_cast<const uint4*>(q_ptr + 8 * 64);
    }
  }
  __syncthreads();

  const int q_buf = wm >> 1;
  const int a_row_qk = (wm & 1) * 16 + (lane & 15);
  const int a_row_qk_sw = a_row_qk & 7;
  const uint32_t q_src_base = sKV0_base + (q_buf ? 36864u : 0u);

  uint32_t q_reg[16][4];
#pragma unroll
  for (int s = 0; s < 16; ++s) {
    const int blk = wk * 4 + (s >> 2);
    const int k16 = s & 3;
    const int a_c8 = (2 * k16 + (lane >> 4)) ^ a_row_qk_sw;
    mla_ldmatrix_x4(q_reg[s], q_src_base + (((blk * 32 + a_row_qk) * 8 + a_c8) << 4));
  }
  __syncthreads();

  float o_acc[32][4];
#pragma unroll
  for (int nt = 0; nt < 32; ++nt) {
    o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f; o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
  }
  float m_state = -__builtin_inff();
  float l_state = 0.0f;

  const int kv_tok = tid >> 3;
  const int kv_sub = tid & 7;
  const int kv_page_off = kv_tok >> 4;
  const int kv_t_in_page = kv_tok & 15;
  const int kv_half_sub = kv_sub >> 2;
  const int kv_sub_in_blk = kv_sub & 3;
  const int kv_sw = kv_tok & 7;
  const int kv_c_first = (2 * kv_sub_in_blk + kv_half_sub) ^ kv_sw;
  const int kv_c_second = (2 * kv_sub_in_blk + (1 - kv_half_sub)) ^ kv_sw;
  const int kv_rope_c = kv_sub ^ kv_sw;

  const int* bt_row = block_table + (long long)seq * max_blocks;

  auto issue_raw_kv = [&](uint32_t dst_base, int p_pair, int page_id) {
    const int p = p_pair + kv_page_off;
    const int kv_global_tok = (p << 4) + kv_t_in_page;
    const bool ok = (kv_global_tok < kv_end);
    const char* tslot = ok
        ? (mla_page_ptr(kv_cache, page_id, mla_idx) + (long long)kv_t_in_page * MLA_SLOT_BYTES)
        : reinterpret_cast<const char*>(kv_cache);
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      mla_cp_async_16_ca_zfill(
          dst_base + ((((4 + g) * 32 + kv_tok) * 8 + kv_sub) << 4),
          tslot + g * 128 + kv_sub * 16, ok);
    }
    mla_cp_async_16_ca_zfill(
        dst_base + (((8 * 32 + kv_tok) * 8 + kv_rope_c) << 4),
        tslot + 512 + kv_sub * 16, ok);
    if (kv_sub == 0) {
      mla_cp_async_16_ca_zfill(sSc_base + (kv_tok << 4), tslot + 640, ok);
    }
    mla_cp_async_commit();
  };

  auto dequant_inplace = [&](uint4* dst_kv) {
    mla_cp_async_wait<0>();
    __syncwarp();
    const float4 sc4 = sRawSc[kv_tok];
    const uint4 r0 = dst_kv[(4 * 32 + kv_tok) * 8 + kv_sub];
    const uint4 r1 = dst_kv[(5 * 32 + kv_tok) * 8 + kv_sub];
    const uint4 r2 = dst_kv[(6 * 32 + kv_tok) * 8 + kv_sub];
    const uint4 r3 = dst_kv[(7 * 32 + kv_tok) * 8 + kv_sub];
    __syncwarp();
    uint4 b0, b1;
    mla_dequant_fp8x16_to_f16_u4_exact(r0, sc4.x, b0, b1);
    { uint4* d = dst_kv + ((0 + kv_half_sub) * 32 + kv_tok) * 8; d[kv_c_first] = kv_half_sub ? b1 : b0; d[kv_c_second] = kv_half_sub ? b0 : b1; }
    mla_dequant_fp8x16_to_f16_u4_exact(r1, sc4.y, b0, b1);
    { uint4* d = dst_kv + ((2 + kv_half_sub) * 32 + kv_tok) * 8; d[kv_c_first] = kv_half_sub ? b1 : b0; d[kv_c_second] = kv_half_sub ? b0 : b1; }
    mla_dequant_fp8x16_to_f16_u4_exact(r2, sc4.z, b0, b1);
    { uint4* d = dst_kv + ((4 + kv_half_sub) * 32 + kv_tok) * 8; d[kv_c_first] = kv_half_sub ? b1 : b0; d[kv_c_second] = kv_half_sub ? b0 : b1; }
    mla_dequant_fp8x16_to_f16_u4_exact(r3, sc4.w, b0, b1);
    { uint4* d = dst_kv + ((6 + kv_half_sub) * 32 + kv_tok) * 8; d[kv_c_first] = kv_half_sub ? b1 : b0; d[kv_c_second] = kv_half_sub ? b0 : b1; }
  };

  const int page0 = ((p0 + kv_page_off) < p1) ? __ldg(&bt_row[p0 + kv_page_off]) : 0;
  issue_raw_kv(sKV0_base, p0, page0);
  int page_nxt = ((p0 + 2 + kv_page_off) < p1) ? __ldg(&bt_row[p0 + 2 + kv_page_off]) : 0;
  dequant_inplace(sKV);
  __syncthreads();

  const int g_mma = lane >> 2;
  const int tq_mma = lane & 3;
  const int b0_row_qk = (lane & 7) + 8 * (lane >> 4);
  const int b1_row_qk = 16 + b0_row_qk;
  const int b_row_qk_sw = b0_row_qk & 7;
  const int v_lane15 = lane & 15;
  const int v_lane_hi = lane >> 4;

  for (int p_pair = p0; p_pair < p1; p_pair += 2) {
    const int cur = ((p_pair - p0) >> 1) & 1;
    const uint32_t cur_base = sKV0_base + (cur ? 36864u : 0u);
    const uint32_t nxt_base = sKV0_base + (cur ? 0u : 36864u);
    const bool has_next = (p_pair + 2 < p1);

    if (has_next) {
      issue_raw_kv(nxt_base, p_pair + 2, page_nxt);
      if (p_pair + 4 + kv_page_off < p1) {
        page_nxt = __ldg(&bt_row[p_pair + 4 + kv_page_off]);
      }
    }

    float s_acc[4][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f},
                         {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    uint32_t b0_c[4], b1_c[4];
    {
      const int b_c8_0 = ((lane >> 3) & 1) ^ b_row_qk_sw;
      mla_ldmatrix_x4(b0_c, cur_base + ((((wk * 4) * 32 + b0_row_qk) * 8 + b_c8_0) << 4));
      mla_ldmatrix_x4(b1_c, cur_base + ((((wk * 4) * 32 + b1_row_qk) * 8 + b_c8_0) << 4));
    }
#pragma unroll
    for (int s = 0; s < 16; ++s) {
      mla_mma_m16n8k16_f16(s_acc[0], q_reg[s], b0_c[0], b0_c[1]);
      mla_mma_m16n8k16_f16(s_acc[1], q_reg[s], b0_c[2], b0_c[3]);
      if (s + 1 < 16) {
        const int ns = s + 1;
        const int blk_n = wk * 4 + (ns >> 2);
        const int k16_n = ns & 3;
        const int b_c8_n = (2 * k16_n + ((lane >> 3) & 1)) ^ b_row_qk_sw;
        mla_ldmatrix_x4(b0_c, cur_base + (((blk_n * 32 + b0_row_qk) * 8 + b_c8_n) << 4));
      }
      mla_mma_m16n8k16_f16(s_acc[2], q_reg[s], b1_c[0], b1_c[1]);
      mla_mma_m16n8k16_f16(s_acc[3], q_reg[s], b1_c[2], b1_c[3]);
      if (s + 1 < 16) {
        const int ns = s + 1;
        const int blk_n = wk * 4 + (ns >> 2);
        const int k16_n = ns & 3;
        const int b_c8_n = (2 * k16_n + ((lane >> 3) & 1)) ^ b_row_qk_sw;
        mla_ldmatrix_x4(b1_c, cur_base + (((blk_n * 32 + b1_row_qk) * 8 + b_c8_n) << 4));
      }
    }
#pragma unroll
    for (int rs = 0; rs < 2; ++rs) {
      const int k16 = wk * 2 + rs;
      const int a_c8 = (2 * k16 + (lane >> 4)) ^ a_row_qk_sw;
      const int b_c8 = (2 * k16 + ((lane >> 3) & 1)) ^ b_row_qk_sw;
      uint32_t qa[4];
      mla_ldmatrix_x4(qa, sQR_base + (((q_buf * 32 + a_row_qk) * 8 + a_c8) << 4));
      mla_ldmatrix_x4(b0_c, cur_base + (((8 * 32 + b0_row_qk) * 8 + b_c8) << 4));
      mla_ldmatrix_x4(b1_c, cur_base + (((8 * 32 + b1_row_qk) * 8 + b_c8) << 4));
      mla_mma_m16n8k16_bf16(s_acc[0], qa, b0_c[0], b0_c[1]);
      mla_mma_m16n8k16_bf16(s_acc[1], qa, b0_c[2], b0_c[3]);
      mla_mma_m16n8k16_bf16(s_acc[2], qa, b1_c[0], b1_c[1]);
      mla_mma_m16n8k16_bf16(s_acc[3], qa, b1_c[2], b1_c[3]);
    }

    float4* red_mine = sReduce + ((wm * 2 + wk) * 2) * 32;
    float4* red_other = sReduce + ((wm * 2 + (wk ^ 1)) * 2) * 32;
    if (wk == 0) {
      red_mine[0 * 32 + lane] = make_float4(s_acc[0][2], s_acc[0][3], s_acc[1][2], s_acc[1][3]);
      red_mine[1 * 32 + lane] = make_float4(s_acc[2][2], s_acc[2][3], s_acc[3][2], s_acc[3][3]);
    } else {
      red_mine[0 * 32 + lane] = make_float4(s_acc[0][0], s_acc[0][1], s_acc[1][0], s_acc[1][1]);
      red_mine[1 * 32 + lane] = make_float4(s_acc[2][0], s_acc[2][1], s_acc[3][0], s_acc[3][1]);
    }
    mla_bar_sync_64_pair(wm);

    const float4 o0 = red_other[0 * 32 + lane];
    const float4 o1 = red_other[1 * 32 + lane];
    float v[8];
    if (wk == 0) {
      v[0] = (s_acc[0][0] + o0.x) * MLA_SCALE_LOG2E; v[1] = (s_acc[0][1] + o0.y) * MLA_SCALE_LOG2E;
      v[2] = (s_acc[1][0] + o0.z) * MLA_SCALE_LOG2E; v[3] = (s_acc[1][1] + o0.w) * MLA_SCALE_LOG2E;
      v[4] = (s_acc[2][0] + o1.x) * MLA_SCALE_LOG2E; v[5] = (s_acc[2][1] + o1.y) * MLA_SCALE_LOG2E;
      v[6] = (s_acc[3][0] + o1.z) * MLA_SCALE_LOG2E; v[7] = (s_acc[3][1] + o1.w) * MLA_SCALE_LOG2E;
    } else {
      v[0] = (s_acc[0][2] + o0.x) * MLA_SCALE_LOG2E; v[1] = (s_acc[0][3] + o0.y) * MLA_SCALE_LOG2E;
      v[2] = (s_acc[1][2] + o0.z) * MLA_SCALE_LOG2E; v[3] = (s_acc[1][3] + o0.w) * MLA_SCALE_LOG2E;
      v[4] = (s_acc[2][2] + o1.x) * MLA_SCALE_LOG2E; v[5] = (s_acc[2][3] + o1.y) * MLA_SCALE_LOG2E;
      v[6] = (s_acc[3][2] + o1.z) * MLA_SCALE_LOG2E; v[7] = (s_acc[3][3] + o1.w) * MLA_SCALE_LOG2E;
    }

    const int kv_tile_start = p_pair << 4;
    float alpha = 1.0f;
    uint4 my_p;
    if (kv_tile_start + 32 <= unmasked_end) {
      float rmax = fmaxf(fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3])),
                         fmaxf(fmaxf(v[4], v[5]), fmaxf(v[6], v[7])));
      rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
      rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
      const float m_new = fmaxf(m_state, rmax);
      alpha = (m_state == -__builtin_inff()) ? 0.0f : mla_fast_exp2(m_state - m_new);
      float p[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) p[i] = mla_fast_exp2(v[i] - m_new);
      float psum = ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
      psum += __shfl_xor_sync(0xffffffffu, psum, 1);
      psum += __shfl_xor_sync(0xffffffffu, psum, 2);
      l_state = fmaf(l_state, alpha, psum);
      m_state = m_new;
      my_p = make_uint4(mla_pack_f2_f16x2(p[0], p[1]), mla_pack_f2_f16x2(p[2], p[3]),
                        mla_pack_f2_f16x2(p[4], p[5]), mla_pack_f2_f16x2(p[6], p[7]));
    } else if (kv_tile_start < my_end) {
      const int c_base = kv_tile_start + 2 * tq_mma;
      bool val_ok[8];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int col0 = c_base + nt * 8 + 0;
        const int col1 = c_base + nt * 8 + 1;
        val_ok[2 * nt + 0] = (col0 < P) || (col0 < my_end && ((my_mask >> (col0 - P)) & 1u) != 0u);
        val_ok[2 * nt + 1] = (col1 < P) || (col1 < my_end && ((my_mask >> (col1 - P)) & 1u) != 0u);
        if (!val_ok[2 * nt + 0]) v[2 * nt + 0] = -__builtin_inff();
        if (!val_ok[2 * nt + 1]) v[2 * nt + 1] = -__builtin_inff();
      }
      float rmax = fmaxf(fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3])),
                         fmaxf(fmaxf(v[4], v[5]), fmaxf(v[6], v[7])));
      rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
      rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
      const float m_new = fmaxf(m_state, rmax);
      const bool has_valid = (m_new > -__builtin_inff());
      alpha = has_valid
          ? ((m_state == -__builtin_inff()) ? 0.0f : mla_fast_exp2(m_state - m_new))
          : 1.0f;
      float p[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) p[i] = (has_valid && val_ok[i]) ? mla_fast_exp2(v[i] - m_new) : 0.0f;
      float psum = ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
      psum += __shfl_xor_sync(0xffffffffu, psum, 1);
      psum += __shfl_xor_sync(0xffffffffu, psum, 2);
      if (has_valid) {
        l_state = fmaf(l_state, alpha, psum);
        m_state = m_new;
      }
      my_p = make_uint4(mla_pack_f2_f16x2(p[0], p[1]), mla_pack_f2_f16x2(p[2], p[3]),
                        mla_pack_f2_f16x2(p[4], p[5]), mla_pack_f2_f16x2(p[6], p[7]));
    } else {
      my_p = make_uint4(0u, 0u, 0u, 0u);
    }

    sP_u4[(wm * 2 + wk) * 32 + lane] = my_p;
    if (tq_mma == 0) sAlpha[(wm * 2 + wk) * 8 + g_mma] = alpha;
    mla_bar_sync_64_pair(wm);

    const float alpha_lo = sAlpha[(wm * 2 + 0) * 8 + g_mma];
    const float alpha_hi = sAlpha[(wm * 2 + 1) * 8 + g_mma];
    if (!__all_sync(0xffffffffu, alpha_lo == 1.0f)) {
#pragma unroll
      for (int nt = 0; nt < 32; ++nt) { o_acc[nt][0] *= alpha_lo; o_acc[nt][1] *= alpha_lo; }
    }
    if (!__all_sync(0xffffffffu, alpha_hi == 1.0f)) {
#pragma unroll
      for (int nt = 0; nt < 32; ++nt) { o_acc[nt][2] *= alpha_hi; o_acc[nt][3] *= alpha_hi; }
    }

    const uint4 other_p = sP_u4[(wm * 2 + (wk ^ 1)) * 32 + lane];
    const uint4 p_lo = (wk == 0) ? my_p : other_p;
    const uint4 p_hi = (wk == 0) ? other_p : my_p;

#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const uint32_t a[4] = {
          (ks == 0) ? p_lo.x : p_lo.z,
          (ks == 0) ? p_hi.x : p_hi.z,
          (ks == 0) ? p_lo.y : p_lo.w,
          (ks == 0) ? p_hi.y : p_hi.w,
      };
      const int v_row = ks * 16 + v_lane15;
      const int v_sw = v_row & 7;
      uint32_t b_cur[4], b_nxt[4];
      mla_ldmatrix_x4_trans(b_cur, cur_base + ((((wk * 4) * 32 + v_row) * 8 + (v_lane_hi ^ v_sw)) << 4));
#pragma unroll
      for (int step = 0; step < 16; ++step) {
        const int nt = step * 2;
        if (step + 1 < 16) {
          const int ns = step + 1;
          const int blk_n = wk * 4 + (ns >> 2);
          const int n16_n = ns & 3;
          const int v_c8_n = (2 * n16_n + v_lane_hi) ^ v_sw;
          mla_ldmatrix_x4_trans(b_nxt, cur_base + (((blk_n * 32 + v_row) * 8 + v_c8_n) << 4));
        }
        mla_mma_m16n8k16_f16(o_acc[nt],     a, b_cur[0], b_cur[1]);
        mla_mma_m16n8k16_f16(o_acc[nt + 1], a, b_cur[2], b_cur[3]);
        if (step + 1 < 16) {
          b_cur[0] = b_nxt[0]; b_cur[1] = b_nxt[1]; b_cur[2] = b_nxt[2]; b_cur[3] = b_nxt[3];
        }
      }
    }

    if (has_next) {
      dequant_inplace(sKV + (cur ^ 1) * (9 * 32 * 8));
      __syncthreads();
    }
  }

  const int my_r = r0 + (wm >> 1);
  if (tq_mma == 0) {
    const int h = (wm & 1) * 16 + wk * 8 + g_mma;
    const long long ml_idx = ((long long)my_r * MLA_H + h) * num_splits + sp;
    partial_m[ml_idx] = (l_state > 0.0f) ? (m_state * MLA_LN2) : -__builtin_inff();
    partial_l[ml_idx] = l_state;
  }
  const int h_lo = (wm & 1) * 16 + g_mma;
  const int h_hi = h_lo + 8;
  const int d_base = wk * 256 + 2 * tq_mma;
  float* dst_lo = partial_o + (((long long)my_r * MLA_H + h_lo) * num_splits + sp) * MLA_LAT + d_base;
  float* dst_hi = partial_o + (((long long)my_r * MLA_H + h_hi) * num_splits + sp) * MLA_LAT + d_base;
#pragma unroll
  for (int nt = 0; nt < 32; ++nt) {
    *reinterpret_cast<float2*>(dst_lo + nt * 8) = make_float2(o_acc[nt][0], o_acc[nt][1]);
    *reinterpret_cast<float2*>(dst_hi + nt * 8) = make_float2(o_acc[nt][2], o_acc[nt][3]);
  }
  mla_pdl_launch_dependents();
}

// Compact accepted winning-path MLA KV slots [P+0 .. P+nacc-1] across all 7 target MLA layers
// (layer 7 is MTP KV, handled by mtp.catchup_kv). Naturally handles 16-token page boundaries
// since slots[seq*4 + *] are physical paged slot indices.
// Grid: [7, seqs, 1], Block: [64, 1, 1], PDL.
extern "C" __global__ void mla_kv_compact_tree4(
    void* __restrict__ kv_cache,
    const long long* __restrict__ slots,     // [seqs * 4]
    const int* __restrict__ nacc,            // [seqs]
    const uint32_t* __restrict__ win_path,   // [seqs]
    int seqs) {
  const int mla_idx = blockIdx.x;
  const int seq = blockIdx.y;
  const int tid = threadIdx.x;
  if (mla_idx >= 7 || seq >= seqs) return;

  mla_pdl_wait();

  const int n = nacc[seq];
  if (n <= 1 || n >= 4) {
    mla_pdl_launch_dependents();
    return;
  }

  const uint32_t wp = win_path[seq];
  const long long sbase = (long long)seq * 4;
  for (int d = 1; d < n; ++d) {
    const int src_node = static_cast<int>((wp >> (2 * d)) & 3u);
    if (src_node != d) {
      const long long src_slot = slots[sbase + src_node];
      const long long dst_slot = slots[sbase + d];
      if (src_slot >= 0 && dst_slot >= 0 && tid < 42) {
        const uint4* src = reinterpret_cast<const uint4*>(mla_slot_ptr(kv_cache, src_slot, mla_idx));
        uint4* dst = reinterpret_cast<uint4*>(mla_slot_ptr(kv_cache, dst_slot, mla_idx));
        dst[tid] = src[tid];
      }
    }
    __syncthreads();
  }
  mla_pdl_launch_dependents();
}
//     - mla_kv_b_quant_int8: Fused BF16 GEMM (kv_a @ kv_b_w^T) + INT8 quant +
//         V transpose + SageAttention V-column permutation + XOR pre-swizzle!
//         * Eliminates cublaslt_bf16_tn's 402 MB BF16 kv_decomp DRAM round-trip!
//         * Outputs 2 compact packed buffers:
//             kv_packed [32, kv_tiles, 1088] uint4 (17408 B / tile / head):
//               +0     (512 u4): K_nope_i8 [64][8]    (XOR c16 ^ (r & 7))
//               +8192  (512 u4): V_t_i8    [2][128][2] (SageAttn col-perm + XOR t16 ^ ((d>>2)&1))
//               +16384 (16  u4): k_sc      [64] fp32
//               +16640 (32  u4): v_sc      [128] fp32
//               +17152 (16  u4): pad to 128B alignment
//             kr_packed [kv_tiles, 272] uint4 (4352 B / tile, shared across heads):
//               +0     (256 u4): K_rope_i8 [64][4]    (XOR c16 ^ ((r>>1) & 3))
//               +4096  (16  u4): k_rope_sc [64] fp32
//     - mla_mha_prefill_int8_chunk: 2-stage cp.async.cg double-buffered SM121 m16n8k32:
//         * 11 flat L1-bypassing cp.async.cg/thread (zero swizzle/pointer math!)
//         * 80 IMMA (48 s8xs8 QK + 32 u8xs8 PV), 40 LDSM, 2 BAR / KV-64 iter
//         * Log2(255)-folded softmax + ZERO shfl/prmt P_u8 repack (SageAttn V-perm)
//         * 43520 B SMEM (2 CTAs/SM), STACK:0 LOCAL:0
// ============================================================================

static constexpr float MLA_LOG2_255 = 7.994353436858858f;
static constexpr int MLA_KV_PACKED_U4 = 1088;  // 17408 B per (h, tile)
static constexpr int MLA_KR_PACKED_U4 = 272;   //  4352 B per tile

__device__ __forceinline__ void mla_cp_async_16_cg(uint32_t smem_addr, const void* gmem_ptr) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void mla_mma_m16n8k32_s8s8(
    int32_t d[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mla_mma_m16n8k32_u8s8(
    int32_t d[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t mla_pack_i4_s8x4(int i0, int i1, int i2, int i3) {
  uint32_t out;
  asm("{ .reg .u32 r4;"
      "cvt.pack.sat.s8.s32.b32 r4, %4, %3, 0;"
      "cvt.pack.sat.s8.s32.b32 %0, %2, %1, r4;"
      "}"
      : "=r"(out)
      : "r"(i0), "r"(i1), "r"(i2), "r"(i3));
  return out;
}

__device__ __forceinline__ uint32_t mla_pack_i4_u8x4(int i0, int i1, int i2, int i3) {
  uint32_t out;
  asm("{ .reg .u32 r4;"
      "cvt.pack.sat.u8.s32.b32 r4, %4, %3, 0;"
      "cvt.pack.sat.u8.s32.b32 %0, %2, %1, r4;"
      "}"
      : "=r"(out)
      : "r"(i0), "r"(i1), "r"(i2), "r"(i3));
  return out;
}

__device__ __forceinline__ uint32_t mla_bf16x2_absmax_u32(uint32_t acc, uint32_t raw) {
  const uint32_t a = raw & 0x7fff7fffu;
  uint32_t out;
  asm("max.bf16x2 %0, %1, %2;" : "=r"(out) : "r"(acc), "r"(a));
  return out;
}

__device__ __forceinline__ uint32_t mla_pack_bf16x4_s8x4(uint32_t b01, uint32_t b23, float inv) {
  const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b01));
  const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b23));
  return mla_pack_i4_s8x4(
      __float2int_rn(f01.x * inv), __float2int_rn(f01.y * inv),
      __float2int_rn(f23.x * inv), __float2int_rn(f23.y * inv));
}

// Fused kv_b_proj (BF16 GEMM [kv_len_c, 512] x [8192, 512]^T) + INT8 quant + V transpose/perm + XOR swizzle.
// M=128 (2 KV-64 tiles/CTA), N=128, 3-stage cp.async (49152 B SMEM, 2x L2 weight reuse -> cuts L2 traffic 33%!).
// Grid: [64, ceil_div(kv_tiles, 2), 1] (bx = h*2 + is_v, by = tile_pair), Block: [256, 1, 1], SMEM: 49152 B.
extern "C" __global__ __launch_bounds__(256, 2) void mla_kv_b_quant_int8(
    const bf16* __restrict__ kv_a_bf16,  // [kv_len_c, 512] BF16
    const bf16* __restrict__ kv_b_w,     // [32 * 256, 512] BF16
    const bf16* __restrict__ k_rope,     // [kv_len_c, 64] BF16
    uint8_t* __restrict__ kv_packed_raw, // [32, kv_tiles, 17408] u8 (1088 uint4 / (h, tile))
    uint8_t* __restrict__ kr_packed_raw, // [kv_tiles, 4352] u8 (272 uint4 / tile)
    int kv_len_c) {
  const int bx = blockIdx.x;
  const int tile0 = blockIdx.y * 2;
  const int kv_tiles = (kv_len_c + 63) >> 6;
  if (bx >= 64 || tile0 >= kv_tiles || kv_len_c <= 0) return;

  const int h = bx >> 1;
  const int is_v = bx & 1;
  const int kv_tile0 = tile0 * 64;
  const int w_row0 = h * 256 + (is_v ? 128 : 0);

  const int tid = threadIdx.x;
  const int wid = tid >> 5;       // 0..7
  const int lane = tid & 31;
  const int sub_tile = wid >> 2;  // 0 (warps 0..3 -> tile0) or 1 (warps 4..7 -> tile0+1)
  const int sub_wid = wid & 3;    // 0..3
  const int sub_tid = tid & 127;  // 0..127
  const int g_mma = lane >> 2;
  const int tq_mma = lane & 3;

  // 3-stage pipelined SMEM (16384 B / stage -> 49152 B total, 2 CTAs/SM = 98304 B <= 101376 B):
  //   Stage s: sA [128][4] uint4 (8192 B) + sB [128][4] uint4 (8192 B)
  extern __shared__ __align__(128) uint8_t smem_kvb[];
  static constexpr uint32_t KVB_STAGE = 16384u;
  const uint32_t smem_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem_kvb));

  const int ld_r0 = tid >> 2;  // 0..63
  const int ld_c4 = tid & 3;   // 0..3
  const int ld_c4_sw = ld_c4 ^ ((ld_r0 >> 1) & 3);

  auto issue_ab = [&](int st, int k0) {
    const uint32_t sb = smem_base + static_cast<uint32_t>(st) * KVB_STAGE;
    // sA: [128][4] uint4 = 2 cp.async per thread
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int r = ld_r0 + p * 64;
      const int t = kv_tile0 + r;
      const bool ok = (t < kv_len_c);
      const bf16* ap = ok ? (kv_a_bf16 + (long long)t * MLA_LAT + k0 + ld_c4 * 8) : kv_a_bf16;
      mla_cp_async_16_zfill(sb + ((r * 4 + ld_c4_sw) << 4), ap, ok);
    }
    // sB: [128][4] uint4 = 2 cp.async per thread
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int d = ld_r0 + p * 64;
      mla_cp_async_16(
          sb + 8192u + ((d * 4 + ld_c4_sw) << 4),
          kv_b_w + ((long long)(w_row0 + d) * MLA_LAT + k0 + ld_c4 * 8));
    }
    mla_cp_async_commit();
  };

  float acc[16][4];
#pragma unroll
  for (int nt = 0; nt < 16; ++nt) {
    acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
  }

  const int a_row = wid * 16 + (lane & 15);
  const int a_sw = (a_row >> 1) & 3;
  const int a_c4_0 = (lane >> 4) ^ a_sw;
  const int b_d0 = (lane & 7) + 8 * (lane >> 4);
  const int b_sw = (b_d0 >> 1) & 3;
  const int b_c4_0 = ((lane >> 3) & 1) ^ b_sw;

  // Prologue: K = 512 = 16 steps of K_STEP = 32 (3-stage pipeline).
  issue_ab(0, 0);
  issue_ab(1, 32);
  issue_ab(2, 64);

#pragma unroll 1
  for (int ki = 0; ki < 16; ++ki) {
    const int cur = ki % 3;
    const uint32_t sb = smem_base + static_cast<uint32_t>(cur) * KVB_STAGE;
    if (ki + 2 < 16) mla_cp_async_wait<2>();
    else if (ki + 1 < 16) mla_cp_async_wait<1>();
    else mla_cp_async_wait<0>();
    __syncthreads();

    uint32_t a0[4], a1[4], b_cur[4], b_nxt[4];
    mla_ldmatrix_x4(a0, sb + ((a_row * 4 + a_c4_0) << 4));
    mla_ldmatrix_x4(a1, sb + ((a_row * 4 + (a_c4_0 ^ 2)) << 4));
    mla_ldmatrix_x4(b_cur, sb + 8192u + ((b_d0 * 4 + b_c4_0) << 4));
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const uint32_t* ar = (ks == 0) ? a0 : a1;
#pragma unroll
      for (int n16 = 0; n16 < 8; ++n16) {
        const int next_step = ks * 8 + n16 + 1;
        if (next_step < 16) {
          const int ks_n = next_step >> 3;
          const int n16_n = next_step & 7;
          mla_ldmatrix_x4(
              b_nxt, sb + 8192u + ((((n16_n * 16 + b_d0) * 4) + (b_c4_0 ^ (2 * ks_n))) << 4));
        }
        mla_mma_m16n8k16_bf16(acc[2 * n16 + 0], ar, b_cur[0], b_cur[1]);
        mla_mma_m16n8k16_bf16(acc[2 * n16 + 1], ar, b_cur[2], b_cur[3]);
        if (next_step < 16) {
          b_cur[0] = b_nxt[0]; b_cur[1] = b_nxt[1]; b_cur[2] = b_nxt[2]; b_cur[3] = b_nxt[3];
        }
      }
    }

    if (ki + 3 < 16) {
      __syncthreads();
      issue_ab(cur, (ki + 3) * 32);
    }
  }
  __syncthreads();

  const int my_tile = tile0 + sub_tile;
  const bool tile_valid = (my_tile < kv_tiles);
  const int my_kv_tile = my_tile * 64;
  uint8_t* my_smem = smem_kvb + (sub_tile ? 24576u : 0u);
  uint4* kv_tile_u4 = reinterpret_cast<uint4*>(kv_packed_raw) +
                      ((long long)h * kv_tiles + my_tile) * MLA_KV_PACKED_U4;
  const int r_lo = sub_wid * 16 + g_mma;
  const int r_hi = r_lo + 8;

  if (!is_v) {
    // --- K_nope epilogue: per-row blk-128 INT8 quant -> pre-swizzled sOut_i8 -> coalesced STG.128 ---
    float am_lo = 0.0f, am_hi = 0.0f;
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      am_lo = fmaxf(am_lo, fmaxf(fabsf(acc[nt][0]), fabsf(acc[nt][1])));
      am_hi = fmaxf(am_hi, fmaxf(fabsf(acc[nt][2]), fabsf(acc[nt][3])));
    }
    am_lo = fmaxf(am_lo, __shfl_xor_sync(0xffffffffu, am_lo, 1));
    am_lo = fmaxf(am_lo, __shfl_xor_sync(0xffffffffu, am_lo, 2));
    am_hi = fmaxf(am_hi, __shfl_xor_sync(0xffffffffu, am_hi, 1));
    am_hi = fmaxf(am_hi, __shfl_xor_sync(0xffffffffu, am_hi, 2));

    const float inv_lo = (am_lo > 1e-30f) ? (127.0f / am_lo) : 0.0f;
    const float inv_hi = (am_hi > 1e-30f) ? (127.0f / am_hi) : 0.0f;
    const float sc_lo = (am_lo > 1e-30f) ? (am_lo * (1.0f / 127.0f)) : 0.0f;
    const float sc_hi = (am_hi > 1e-30f) ? (am_hi * (1.0f / 127.0f)) : 0.0f;

    if (tile_valid && tq_mma == 0) {
      float* k_sc_out = reinterpret_cast<float*>(kv_tile_u4 + 1024);
      k_sc_out[r_lo] = sc_lo;
      k_sc_out[r_hi] = sc_hi;
    }

    uint4* sOut_i8 = reinterpret_cast<uint4*>(my_smem);  // [64][8] = 8192 B
    const int sw_lo = r_lo & 7;  // == g_mma == r_hi & 7
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      const int c16_sw = (nt >> 1) ^ sw_lo;
      const int u16_idx = (nt & 1) * 4 + tq_mma;
      const uint32_t pl = mla_pack_i4_s8x4(
          __float2int_rn(acc[nt][0] * inv_lo), __float2int_rn(acc[nt][1] * inv_lo), 0, 0);
      const uint32_t ph = mla_pack_i4_s8x4(
          __float2int_rn(acc[nt][2] * inv_hi), __float2int_rn(acc[nt][3] * inv_hi), 0, 0);
      reinterpret_cast<uint16_t*>(&sOut_i8[r_lo * 8 + c16_sw])[u16_idx] = static_cast<uint16_t>(pl & 0xffffu);
      reinterpret_cast<uint16_t*>(&sOut_i8[r_hi * 8 + c16_sw])[u16_idx] = static_cast<uint16_t>(ph & 0xffffu);
    }
    __syncthreads();
    if (tile_valid) {
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        kv_tile_u4[p * 128 + sub_tid] = sOut_i8[p * 128 + sub_tid];
      }
    }

    // Shared K_rope quantization once per tile (h == 0 && !is_v), warp-convergent shuffles!
    if (h == 0) {
      __syncthreads();
      uint4* sKr_i8 = reinterpret_cast<uint4*>(my_smem);  // [64][4] = 4096 B
      uint4* kr_tile_u4 = reinterpret_cast<uint4*>(kr_packed_raw) + (long long)my_tile * MLA_KR_PACKED_U4;
      float* kr_sc_out = reinterpret_cast<float*>(kr_tile_u4 + 256);
      const int kr_r0 = sub_tid >> 3;  // 0..15
      const int kr_c8 = sub_tid & 7;   // 0..7
      const int kr_c16 = kr_c8 >> 1;
      const int kr_half = kr_c8 & 1;
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const int r = kr_r0 + p * 16;
        const int t = my_kv_tile + r;
        const uint4 raw = (tile_valid && t < kv_len_c)
            ? *reinterpret_cast<const uint4*>(k_rope + (long long)t * MLA_ROPE + kr_c8 * 8)
            : make_uint4(0u, 0u, 0u, 0u);
        uint32_t m2 = mla_bf16x2_absmax_u32(0u, raw.x);
        m2 = mla_bf16x2_absmax_u32(m2, raw.y);
        m2 = mla_bf16x2_absmax_u32(m2, raw.z);
        m2 = mla_bf16x2_absmax_u32(m2, raw.w);
        const float2 mf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&m2));
        float amax = fmaxf(mf.x, mf.y);
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        const float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
        const float sc = (amax > 1e-30f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const uint2 q8 = make_uint2(
            mla_pack_bf16x4_s8x4(raw.x, raw.y, inv),
            mla_pack_bf16x4_s8x4(raw.z, raw.w, inv));
        reinterpret_cast<uint2*>(&sKr_i8[r * 4 + (kr_c16 ^ ((r >> 1) & 3))])[kr_half] = q8;
        if (tile_valid && kr_c8 == 0) kr_sc_out[r] = sc;
      }
      __syncthreads();
      if (tile_valid) {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
          kr_tile_u4[p * 128 + sub_tid] = sKr_i8[p * 128 + sub_tid];
        }
      }
    }
  } else {
    // --- V epilogue: stage BF16 -> transpose + SageAttn col-perm + per-64-tok ch quant -> pre-swizzled STG.128 ---
    uint4* sV_bf16 = reinterpret_cast<uint4*>(my_smem);           // [2][64][8] = 16384 B
    uint4* sV_i8 = reinterpret_cast<uint4*>(my_smem + 16384u);    // [2][128][2] = 8192 B
    const int sw_v = g_mma ^ ((sub_wid >> 1) << 2);
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      const int blk = nt >> 3;
      const int c8_sw = (nt & 7) ^ sw_v;
      reinterpret_cast<__nv_bfloat162*>(&sV_bf16[(blk * 64 + r_lo) * 8 + c8_sw])[tq_mma] =
          __floats2bfloat162_rn(acc[nt][0], acc[nt][1]);
      reinterpret_cast<__nv_bfloat162*>(&sV_bf16[(blk * 64 + r_hi) * 8 + c8_sw])[tq_mma] =
          __floats2bfloat162_rn(acc[nt][2], acc[nt][3]);
    }
    __syncthreads();

    const int v_h = sub_tid & 1;
    const int v_cp = sub_tid >> 1;
    const int v_blk = v_cp >> 5;
    const int v_c8 = (v_cp >> 2) & 7;
    const int v_sub = v_cp & 3;
    const int v_c8_h = v_c8 ^ (v_h << 2);
    const int v_d0 = 2 * v_cp;
    const int v_d_a = v_d0 + v_h;
    const int v_d_b = v_d0 + (1 - v_h);
    const int v_t16_sw = (v_cp >> 1) & 1;

    uint32_t raw[32];
    uint32_t m2 = 0u;
#pragma unroll
    for (int t = 0; t < 32; ++t) {
      const uint32_t w = reinterpret_cast<const uint32_t*>(
          &sV_bf16[(v_blk * 64 + v_h * 32 + t) * 8 + (v_c8_h ^ (t & 7))])[v_sub];
      raw[t] = w;
      m2 = mla_bf16x2_absmax_u32(m2, w);
    }
    const float2 mf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&m2));
    const float am0 = fmaxf(mf.x, __shfl_xor_sync(0xffffffffu, mf.x, 1));
    const float am1 = fmaxf(mf.y, __shfl_xor_sync(0xffffffffu, mf.y, 1));
    const float inv0 = (am0 > 1e-30f) ? (127.0f / am0) : 0.0f;
    const float inv1 = (am1 > 1e-30f) ? (127.0f / am1) : 0.0f;
    const float sc0 = (am0 > 1e-30f) ? (am0 * (1.0f / 127.0f)) : 0.0f;
    const float sc1 = (am1 > 1e-30f) ? (am1 * (1.0f / 127.0f)) : 0.0f;
    if (tile_valid && v_h == 0) {
      float* v_sc_out = reinterpret_cast<float*>(kv_tile_u4 + 1040);
      *reinterpret_cast<float2*>(&v_sc_out[v_d0]) = make_float2(sc0, sc1);
    }

    uint32_t p0[8], p1[8];
#pragma unroll
    for (int g = 0; g < 8; ++g) {
      const int b = (g & 4) * 4 + (g & 3) * 2;
      const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw[b + 0]));
      const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw[b + 1]));
      const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw[b + 8]));
      const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw[b + 9]));
      p0[g] = mla_pack_i4_s8x4(
          __float2int_rn(f0.x * inv0), __float2int_rn(f1.x * inv0),
          __float2int_rn(f2.x * inv0), __float2int_rn(f3.x * inv0));
      p1[g] = mla_pack_i4_s8x4(
          __float2int_rn(f0.y * inv1), __float2int_rn(f1.y * inv1),
          __float2int_rn(f2.y * inv1), __float2int_rn(f3.y * inv1));
    }
    const uint4 v0_lo = make_uint4(p0[0], p0[1], p0[2], p0[3]);
    const uint4 v0_hi = make_uint4(p0[4], p0[5], p0[6], p0[7]);
    const uint4 v1_lo = make_uint4(p1[0], p1[1], p1[2], p1[3]);
    const uint4 v1_hi = make_uint4(p1[4], p1[5], p1[6], p1[7]);
    sV_i8[(v_h * 128 + v_d_a) * 2 + (0 ^ v_t16_sw)] = v_h ? v1_lo : v0_lo;
    sV_i8[(v_h * 128 + v_d_a) * 2 + (1 ^ v_t16_sw)] = v_h ? v1_hi : v0_hi;
    sV_i8[(v_h * 128 + v_d_b) * 2 + (0 ^ v_t16_sw)] = v_h ? v0_lo : v1_lo;
    sV_i8[(v_h * 128 + v_d_b) * 2 + (1 ^ v_t16_sw)] = v_h ? v0_hi : v1_hi;
    __syncthreads();
    if (tile_valid) {
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        kv_tile_u4[512 + p * 128 + sub_tid] = sV_i8[p * 128 + sub_tid];
      }
    }
  }
}

// Log2(255)-folded online softmax + ZERO-shfl/prmt direct u8 pack (matches SageAttn V-perm!).
__device__ __forceinline__ void mla_unabs_softmax_64_u8_noperm(
    float s_acc[8][4],
    float o_acc[16][4],
    float& m_lo,
    float& l_lo,
    float& m_hi,
    float& l_hi,
    uint32_t p_u8[2][4],
    float& sc_p_lo,
    float& sc_p_hi,
    int kv_tile,
    int kv_start,
    int kv_len_c,
    int pos_min_warp,
    int pos_lo,
    int pos_hi,
    int tq) {
  const int tile_kv_end = kv_tile + 64;
  const bool fully_unmasked =
      (tile_kv_end <= kv_len_c) && (kv_start + tile_kv_end - 1 <= pos_min_warp);

  float alpha_lo = 1.0f;
  float alpha_hi = 1.0f;

  if (fully_unmasked) {
    float rmax_lo = fmaxf(
        fmaxf(fmaxf(s_acc[0][0], s_acc[0][1]), fmaxf(s_acc[1][0], s_acc[1][1])),
        fmaxf(fmaxf(s_acc[2][0], s_acc[2][1]), fmaxf(s_acc[3][0], s_acc[3][1])));
    rmax_lo = fmaxf(
        rmax_lo,
        fmaxf(
            fmaxf(fmaxf(s_acc[4][0], s_acc[4][1]), fmaxf(s_acc[5][0], s_acc[5][1])),
            fmaxf(fmaxf(s_acc[6][0], s_acc[6][1]), fmaxf(s_acc[7][0], s_acc[7][1]))));
    float rmax_hi = fmaxf(
        fmaxf(fmaxf(s_acc[0][2], s_acc[0][3]), fmaxf(s_acc[1][2], s_acc[1][3])),
        fmaxf(fmaxf(s_acc[2][2], s_acc[2][3]), fmaxf(s_acc[3][2], s_acc[3][3])));
    rmax_hi = fmaxf(
        rmax_hi,
        fmaxf(
            fmaxf(fmaxf(s_acc[4][2], s_acc[4][3]), fmaxf(s_acc[5][2], s_acc[5][3])),
            fmaxf(fmaxf(s_acc[6][2], s_acc[6][3]), fmaxf(s_acc[7][2], s_acc[7][3]))));
    rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xffffffffu, rmax_lo, 1));
    rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xffffffffu, rmax_lo, 2));
    rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xffffffffu, rmax_hi, 1));
    rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xffffffffu, rmax_hi, 2));

    float m_lo_new = m_lo, pmax_lo = 1.0f;
    if (rmax_lo > m_lo) {
      alpha_lo = (m_lo == -__builtin_inff()) ? 0.0f : mla_fast_exp2(m_lo - rmax_lo);
      m_lo_new = rmax_lo;
    } else {
      pmax_lo = mla_fast_exp2(rmax_lo - m_lo);
    }
    float m_hi_new = m_hi, pmax_hi = 1.0f;
    if (rmax_hi > m_hi) {
      alpha_hi = (m_hi == -__builtin_inff()) ? 0.0f : mla_fast_exp2(m_hi - rmax_hi);
      m_hi_new = rmax_hi;
    } else {
      pmax_hi = mla_fast_exp2(rmax_hi - m_hi);
    }
    sc_p_lo = pmax_lo * (1.0f / 255.0f);
    sc_p_hi = pmax_hi * (1.0f / 255.0f);
    const float bias_lo = rmax_lo - MLA_LOG2_255;
    const float bias_hi = rmax_hi - MLA_LOG2_255;

    float usum_lo = 0.0f, usum_hi = 0.0f;
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int n0 = hh * 4;
      const float q0l = mla_fast_exp2(s_acc[n0 + 0][0] - bias_lo);
      const float q1l = mla_fast_exp2(s_acc[n0 + 0][1] - bias_lo);
      const float q2l = mla_fast_exp2(s_acc[n0 + 1][0] - bias_lo);
      const float q3l = mla_fast_exp2(s_acc[n0 + 1][1] - bias_lo);
      p_u8[hh][0] = mla_pack_i4_u8x4(
          __float2int_rn(q0l), __float2int_rn(q1l), __float2int_rn(q2l), __float2int_rn(q3l));
      usum_lo += (q0l + q1l) + (q2l + q3l);

      const float q0h = mla_fast_exp2(s_acc[n0 + 0][2] - bias_hi);
      const float q1h = mla_fast_exp2(s_acc[n0 + 0][3] - bias_hi);
      const float q2h = mla_fast_exp2(s_acc[n0 + 1][2] - bias_hi);
      const float q3h = mla_fast_exp2(s_acc[n0 + 1][3] - bias_hi);
      p_u8[hh][1] = mla_pack_i4_u8x4(
          __float2int_rn(q0h), __float2int_rn(q1h), __float2int_rn(q2h), __float2int_rn(q3h));
      usum_hi += (q0h + q1h) + (q2h + q3h);

      const float q4l = mla_fast_exp2(s_acc[n0 + 2][0] - bias_lo);
      const float q5l = mla_fast_exp2(s_acc[n0 + 2][1] - bias_lo);
      const float q6l = mla_fast_exp2(s_acc[n0 + 3][0] - bias_lo);
      const float q7l = mla_fast_exp2(s_acc[n0 + 3][1] - bias_lo);
      p_u8[hh][2] = mla_pack_i4_u8x4(
          __float2int_rn(q4l), __float2int_rn(q5l), __float2int_rn(q6l), __float2int_rn(q7l));
      usum_lo += (q4l + q5l) + (q6l + q7l);

      const float q4h = mla_fast_exp2(s_acc[n0 + 2][2] - bias_hi);
      const float q5h = mla_fast_exp2(s_acc[n0 + 2][3] - bias_hi);
      const float q6h = mla_fast_exp2(s_acc[n0 + 3][2] - bias_hi);
      const float q7h = mla_fast_exp2(s_acc[n0 + 3][3] - bias_hi);
      p_u8[hh][3] = mla_pack_i4_u8x4(
          __float2int_rn(q4h), __float2int_rn(q5h), __float2int_rn(q6h), __float2int_rn(q7h));
      usum_hi += (q4h + q5h) + (q6h + q7h);
    }

    if (!__all_sync(0xffffffffu, alpha_lo == 1.0f)) {
#pragma unroll
      for (int nt = 0; nt < 16; ++nt) { o_acc[nt][0] *= alpha_lo; o_acc[nt][1] *= alpha_lo; }
    }
    if (!__all_sync(0xffffffffu, alpha_hi == 1.0f)) {
#pragma unroll
      for (int nt = 0; nt < 16; ++nt) { o_acc[nt][2] *= alpha_hi; o_acc[nt][3] *= alpha_hi; }
    }
    usum_lo += __shfl_xor_sync(0xffffffffu, usum_lo, 1);
    usum_lo += __shfl_xor_sync(0xffffffffu, usum_lo, 2);
    usum_hi += __shfl_xor_sync(0xffffffffu, usum_hi, 1);
    usum_hi += __shfl_xor_sync(0xffffffffu, usum_hi, 2);
    l_lo = fmaf(l_lo, alpha_lo, usum_lo * sc_p_lo);
    l_hi = fmaf(l_hi, alpha_hi, usum_hi * sc_p_hi);
    m_lo = m_lo_new;
    m_hi = m_hi_new;
  } else {
    const int k_lim_lo = min(kv_len_c, pos_lo - kv_start + 1);
    const int k_lim_hi = min(kv_len_c, pos_hi - kv_start + 1);
    const int j_base = kv_tile + 2 * tq;
    float rmax_lo = -__builtin_inff(), rmax_hi = -__builtin_inff();
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int j0 = j_base + nt * 8;
      if (j0 < k_lim_lo) rmax_lo = fmaxf(rmax_lo, s_acc[nt][0]);
      if (j0 + 1 < k_lim_lo) rmax_lo = fmaxf(rmax_lo, s_acc[nt][1]);
      if (j0 < k_lim_hi) rmax_hi = fmaxf(rmax_hi, s_acc[nt][2]);
      if (j0 + 1 < k_lim_hi) rmax_hi = fmaxf(rmax_hi, s_acc[nt][3]);
    }
    rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xffffffffu, rmax_lo, 1));
    rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xffffffffu, rmax_lo, 2));
    rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xffffffffu, rmax_hi, 1));
    rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xffffffffu, rmax_hi, 2));

    float usum_lo = 0.0f, usum_hi = 0.0f;
    float m_lo_new = m_lo, m_hi_new = m_hi;
    const bool valid_lo = (rmax_lo > -__builtin_inff());
    const bool valid_hi = (rmax_hi > -__builtin_inff());
    sc_p_lo = 0.0f;
    sc_p_hi = 0.0f;
    if (valid_lo) {
      float pmax_lo = 1.0f;
      if (rmax_lo > m_lo) {
        alpha_lo = (m_lo == -__builtin_inff()) ? 0.0f : mla_fast_exp2(m_lo - rmax_lo);
        m_lo_new = rmax_lo;
      } else {
        pmax_lo = mla_fast_exp2(rmax_lo - m_lo);
      }
      sc_p_lo = pmax_lo * (1.0f / 255.0f);
      const float bias_lo = rmax_lo - MLA_LOG2_255;
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int j0 = j_base + nt * 8;
        const float q0 = (j0 < k_lim_lo) ? mla_fast_exp2(s_acc[nt][0] - bias_lo) : 0.0f;
        const float q1 = (j0 + 1 < k_lim_lo) ? mla_fast_exp2(s_acc[nt][1] - bias_lo) : 0.0f;
        s_acc[nt][0] = q0; s_acc[nt][1] = q1;
        usum_lo += q0 + q1;
      }
    } else {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) { s_acc[nt][0] = 0.0f; s_acc[nt][1] = 0.0f; }
    }
    if (valid_hi) {
      float pmax_hi = 1.0f;
      if (rmax_hi > m_hi) {
        alpha_hi = (m_hi == -__builtin_inff()) ? 0.0f : mla_fast_exp2(m_hi - rmax_hi);
        m_hi_new = rmax_hi;
      } else {
        pmax_hi = mla_fast_exp2(rmax_hi - m_hi);
      }
      sc_p_hi = pmax_hi * (1.0f / 255.0f);
      const float bias_hi = rmax_hi - MLA_LOG2_255;
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int j0 = j_base + nt * 8;
        const float q2 = (j0 < k_lim_hi) ? mla_fast_exp2(s_acc[nt][2] - bias_hi) : 0.0f;
        const float q3 = (j0 + 1 < k_lim_hi) ? mla_fast_exp2(s_acc[nt][3] - bias_hi) : 0.0f;
        s_acc[nt][2] = q2; s_acc[nt][3] = q3;
        usum_hi += q2 + q3;
      }
    } else {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) { s_acc[nt][2] = 0.0f; s_acc[nt][3] = 0.0f; }
    }
    usum_lo += __shfl_xor_sync(0xffffffffu, usum_lo, 1);
    usum_lo += __shfl_xor_sync(0xffffffffu, usum_lo, 2);
    usum_hi += __shfl_xor_sync(0xffffffffu, usum_hi, 1);
    usum_hi += __shfl_xor_sync(0xffffffffu, usum_hi, 2);
    if (valid_lo) { l_lo = fmaf(l_lo, alpha_lo, usum_lo * sc_p_lo); m_lo = m_lo_new; }
    if (valid_hi) { l_hi = fmaf(l_hi, alpha_hi, usum_hi * sc_p_hi); m_hi = m_hi_new; }
    if (!__all_sync(0xffffffffu, alpha_lo == 1.0f)) {
#pragma unroll
      for (int nt = 0; nt < 16; ++nt) { o_acc[nt][0] *= alpha_lo; o_acc[nt][1] *= alpha_lo; }
    }
    if (!__all_sync(0xffffffffu, alpha_hi == 1.0f)) {
#pragma unroll
      for (int nt = 0; nt < 16; ++nt) { o_acc[nt][2] *= alpha_hi; o_acc[nt][3] *= alpha_hi; }
    }
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int n0 = hh * 4;
      p_u8[hh][0] = mla_pack_i4_u8x4(
          __float2int_rn(s_acc[n0 + 0][0]), __float2int_rn(s_acc[n0 + 0][1]),
          __float2int_rn(s_acc[n0 + 1][0]), __float2int_rn(s_acc[n0 + 1][1]));
      p_u8[hh][1] = mla_pack_i4_u8x4(
          __float2int_rn(s_acc[n0 + 0][2]), __float2int_rn(s_acc[n0 + 0][3]),
          __float2int_rn(s_acc[n0 + 1][2]), __float2int_rn(s_acc[n0 + 1][3]));
      p_u8[hh][2] = mla_pack_i4_u8x4(
          __float2int_rn(s_acc[n0 + 2][0]), __float2int_rn(s_acc[n0 + 2][1]),
          __float2int_rn(s_acc[n0 + 3][0]), __float2int_rn(s_acc[n0 + 3][1]));
      p_u8[hh][3] = mla_pack_i4_u8x4(
          __float2int_rn(s_acc[n0 + 2][2]), __float2int_rn(s_acc[n0 + 2][3]),
          __float2int_rn(s_acc[n0 + 3][2]), __float2int_rn(s_acc[n0 + 3][3]));
    }
  }
}

// 2-stage cp.async.cg Double-Buffered INT8/UINT8 Unabsorbed MLA Prefill.
// Grid: [ceil_div(tokens, 64), ceil_div(kv_len_c, KV_CHUNK), 32], Block: [128, 1, 1], SMEM: 43520 B.
extern "C" __global__ __launch_bounds__(128, 2) void mla_mha_prefill_int8_chunk(
    const bf16* __restrict__ q_rot,
    const uint8_t* __restrict__ kv_packed_raw,
    const uint8_t* __restrict__ kr_packed_raw,
    const long long* __restrict__ positions,
    const bf16* __restrict__ g_raw,
    float* __restrict__ o_acc_buf,
    float* __restrict__ ml_acc_buf,
    bf16* __restrict__ out,
    int tokens,
    int kv_start,
    int kv_len_c,
    int ctx) {
  const int q_tile = (gridDim.x - 1) - (int)blockIdx.x;
  const int q0 = q_tile * 64;
  const int h = blockIdx.z;
  if (q0 >= tokens || kv_len_c <= 0 || h >= MLA_H) return;

  const int q_hi_idx = min(q0 + 64, tokens) - 1;
  const int pos_max_cta = static_cast<int>(positions[q_hi_idx]);
  if (pos_max_cta < kv_start) return;

  const int kv_tiles = (kv_len_c + 63) >> 6;
  const int kv_limit_cta = min(kv_len_c, pos_max_cta - kv_start + 1);
  const int num_iters = (kv_limit_cta + 63) >> 6;
  const bool is_last = (kv_start + kv_len_c >= ctx);

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int g_mma = lane >> 2;
  const int tq_mma = lane & 3;

  const int q_warp = q0 + wid * 16;
  const int r_lo = q_warp + g_mma;
  const int r_hi = r_lo + 8;
  const int pos_lo = (r_lo < tokens) ? static_cast<int>(positions[r_lo]) : -1;
  const int pos_hi = (r_hi < tokens) ? static_cast<int>(positions[r_hi]) : -1;
  const int pos_min_warp = (q_warp < tokens) ? static_cast<int>(positions[q_warp]) : -1;

  // Per-stage layout (21760 B -> 2 stages = 43520 B <= 49664 B -> 2 CTAs/SM):
  //   +0     : sK_i8      [64][8]     uint4 =  8192 B (from kv_packed +0)
  //   +8192  : sV_i8      [2][128][2] uint4 =  8192 B (from kv_packed +8192)
  //   +16384 : sK_sc      [64]        float =   256 B (from kv_packed +16384)
  //   +16640 : sV_sc      [128]       float =   512 B (from kv_packed +16640)
  //   +17152 : pad        16          uint4 =   256 B
  //   +17408 : sK_rope_i8 [64][4]     uint4 =  4096 B (from kr_packed +0)
  //   +21504 : sKr_sc     [64]        float =   256 B (from kr_packed +4096)
  extern __shared__ __align__(128) uint8_t smem_i8[];
  static constexpr uint32_t STAGE_BYTES = 21760u;
  const uint32_t smem_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem_i8));

  // Startup Q cp.async (24576 B) overlapped with o_acc init!
  const int ld_row0 = tid >> 3;
  const int ld_c8 = tid & 7;
  const int ld_c8_sw = ld_c8 ^ (ld_row0 & 7);
  {
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int qr = ld_row0 + p * 16;
      const bool q_ok = (q0 + qr < tokens);
      const bf16* qp = q_ok ? (q_rot + ((long long)(q0 + qr) * MLA_H + h) * MLA_QK + ld_c8 * 8) : q_rot;
      mla_cp_async_16_zfill(smem_base + (((0 * 64 + qr) * 8 + ld_c8_sw) << 4), qp, q_ok);
      mla_cp_async_16_zfill(smem_base + (((1 * 64 + qr) * 8 + ld_c8_sw) << 4), q_ok ? (qp + 64) : q_rot, q_ok);
      mla_cp_async_16_zfill(smem_base + (((2 * 64 + qr) * 8 + ld_c8_sw) << 4), q_ok ? (qp + 128) : q_rot, q_ok);
    }
    mla_cp_async_commit();
  }

  float o_acc[16][4];
  float m_lo = -__builtin_inff(), l_lo = 0.0f;
  float m_hi = -__builtin_inff(), l_hi = 0.0f;
  if (kv_start == 0) {
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f; o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
    }
  } else {
    const int col_base = 2 * tq_mma;
    if (r_lo < tokens && pos_lo >= kv_start) {
      const float2 ml = *reinterpret_cast<const float2*>(ml_acc_buf + ((long long)h * tokens + r_lo) * 2);
      m_lo = ml.x; l_lo = ml.y;
      const float* src = o_acc_buf + ((long long)h * tokens + r_lo) * MLA_V + col_base;
#pragma unroll
      for (int nt = 0; nt < 16; ++nt) {
        const float2 v = *reinterpret_cast<const float2*>(src + nt * 8);
        o_acc[nt][0] = v.x; o_acc[nt][1] = v.y;
      }
    } else {
#pragma unroll
      for (int nt = 0; nt < 16; ++nt) { o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f; }
    }
    if (r_hi < tokens && pos_hi >= kv_start) {
      const float2 ml = *reinterpret_cast<const float2*>(ml_acc_buf + ((long long)h * tokens + r_hi) * 2);
      m_hi = ml.x; l_hi = ml.y;
      const float* src = o_acc_buf + ((long long)h * tokens + r_hi) * MLA_V + col_base;
#pragma unroll
      for (int nt = 0; nt < 16; ++nt) {
        const float2 v = *reinterpret_cast<const float2*>(src + nt * 8);
        o_acc[nt][2] = v.x; o_acc[nt][3] = v.y;
      }
    } else {
#pragma unroll
      for (int nt = 0; nt < 16; ++nt) { o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f; }
    }
  }

  mla_cp_async_wait<0>();
  __syncthreads();

  // Quantize Q once into sQ_i8 (+24576) + sQ_ri8 (+32768) + sQ_sc (+36864) + sQr_sc (+37120).
  uint32_t q_nope_i8[4][4];
  uint32_t q_rope_i8[2][4];
  float sc_q_lo, sc_q_hi, sc_qr_lo, sc_qr_hi;
  {
    const uint4* sQ_bf16 = reinterpret_cast<const uint4*>(smem_i8);
    uint4* sQ_i8 = reinterpret_cast<uint4*>(smem_i8 + 24576u);
    uint4* sQ_ri8 = reinterpret_cast<uint4*>(smem_i8 + 32768u);
    float* sQ_sc = reinterpret_cast<float*>(smem_i8 + 36864u);
    float* sQr_sc = reinterpret_cast<float*>(smem_i8 + 37120u);

    const int qk_r0 = tid >> 4;
    const int qk_c16 = tid & 15;
    const int qk_blk64 = qk_c16 >> 3;
    const int qk_c8 = qk_c16 & 7;
    const int qk_i8_c16 = qk_c16 >> 1;
    const int qk_i8_half = qk_c16 & 1;
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      const int qr = qk_r0 + p * 8;
      const int r_sw = qr & 7;
      const uint4 raw = sQ_bf16[(qk_blk64 * 64 + qr) * 8 + (qk_c8 ^ r_sw)];
      uint32_t m2 = mla_bf16x2_absmax_u32(0u, raw.x);
      m2 = mla_bf16x2_absmax_u32(m2, raw.y);
      m2 = mla_bf16x2_absmax_u32(m2, raw.z);
      m2 = mla_bf16x2_absmax_u32(m2, raw.w);
      const float2 mf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&m2));
      float amax = fmaxf(mf.x, mf.y);
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
      const float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
      if (qk_c16 == 0) sQ_sc[qr] = (amax > 1e-30f) ? (amax * (MLA_SCALE_LOG2E / 127.0f)) : 0.0f;
      const uint2 q8 = make_uint2(mla_pack_bf16x4_s8x4(raw.x, raw.y, inv), mla_pack_bf16x4_s8x4(raw.z, raw.w, inv));
      reinterpret_cast<uint2*>(&sQ_i8[qr * 8 + (qk_i8_c16 ^ r_sw)])[qk_i8_half] = q8;
    }

    const uint4* sQr_bf16 = sQ_bf16 + 2 * 64 * 8;
    const int kr_r0 = tid >> 3;
    const int kr_c8 = tid & 7;
    const int kr_i8_c16 = kr_c8 >> 1;
    const int kr_i8_half = kr_c8 & 1;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int qr = kr_r0 + p * 16;
      const uint4 raw = sQr_bf16[qr * 8 + (kr_c8 ^ (qr & 7))];
      uint32_t m2 = mla_bf16x2_absmax_u32(0u, raw.x);
      m2 = mla_bf16x2_absmax_u32(m2, raw.y);
      m2 = mla_bf16x2_absmax_u32(m2, raw.z);
      m2 = mla_bf16x2_absmax_u32(m2, raw.w);
      const float2 mf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&m2));
      float amax = fmaxf(mf.x, mf.y);
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
      const float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
      if (kr_c8 == 0) sQr_sc[qr] = (amax > 1e-30f) ? (amax * (MLA_SCALE_LOG2E / 127.0f)) : 0.0f;
      const uint2 q8 = make_uint2(mla_pack_bf16x4_s8x4(raw.x, raw.y, inv), mla_pack_bf16x4_s8x4(raw.z, raw.w, inv));
      reinterpret_cast<uint2*>(&sQ_ri8[qr * 4 + (kr_i8_c16 ^ ((qr >> 1) & 3))])[kr_i8_half] = q8;
    }
    __syncthreads();

    const int q_row = wid * 16 + (lane & 15);
    const int q_sw = q_row & 7;
    const int qr_sw = (q_row >> 1) & 3;
    const int q_hi_c = lane >> 4;
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      mla_ldmatrix_x4(q_nope_i8[ks], smem_base + 24576u + ((q_row * 8 + ((2 * ks + q_hi_c) ^ q_sw)) << 4));
    }
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      mla_ldmatrix_x4(q_rope_i8[ks], smem_base + 32768u + ((q_row * 4 + ((2 * ks + q_hi_c) ^ qr_sw)) << 4));
    }
    const int qr_lo_s = wid * 16 + g_mma;
    const int qr_hi_s = qr_lo_s + 8;
    sc_q_lo = sQ_sc[qr_lo_s];
    sc_q_hi = sQ_sc[qr_hi_s];
    sc_qr_lo = sQr_sc[qr_lo_s];
    sc_qr_hi = sQr_sc[qr_hi_s];
  }
  __syncthreads();

  const uint4* kv_packed_h = reinterpret_cast<const uint4*>(kv_packed_raw) +
                             ((long long)h * kv_tiles) * MLA_KV_PACKED_U4;
  const uint4* kr_packed = reinterpret_cast<const uint4*>(kr_packed_raw);

  // Ultra-clean flat branchless L1-bypassing cp.async.cg (11 insts/thread, zero swizzle math!).
  auto issue_load_stage = [&](int stage, int tile_idx) {
    const uint32_t st_base = smem_base + (stage ? STAGE_BYTES : 0u);
    const uint4* src_kv = kv_packed_h + (long long)tile_idx * MLA_KV_PACKED_U4;
    const uint4* src_kr = kr_packed + (long long)tile_idx * MLA_KR_PACKED_U4;
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      mla_cp_async_16_cg(st_base + ((p * 128 + tid) << 4), src_kv + p * 128 + tid);
    }
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      mla_cp_async_16_cg(st_base + 17408u + ((p * 128 + tid) << 4), src_kr + p * 128 + tid);
    }
    if (tid < 48) {
      mla_cp_async_16_cg(st_base + 16384u + (tid << 4), src_kv + 1024 + tid);
    } else if (tid >= 64 && tid < 80) {
      const int u = tid - 64;
      mla_cp_async_16_cg(st_base + 21504u + (u << 4), src_kr + 256 + u);
    }
    mla_cp_async_commit();
  };

  const int k_row0 = (lane & 7) + 8 * (lane >> 4);
  const int k_c16_0 = ((lane >> 3) & 1) ^ (k_row0 & 7);
  const int kr_c16_0 = ((lane >> 3) & 1) ^ ((k_row0 >> 1) & 3);
  const int v_mma_d0 = (lane & 7) + 8 * (lane >> 4);
  const int v_mma_t16 = ((lane >> 3) & 1) ^ ((v_mma_d0 >> 2) & 1);

  issue_load_stage(0, 0);
  if (num_iters > 1) {
    issue_load_stage(1, 1);
  }

  for (int iter = 0; iter < num_iters; ++iter) {
    const int kv_tile = iter * 64;
    const int cur = iter & 1;
    const uint32_t st_off = cur ? STAGE_BYTES : 0u;
    const uint32_t st_base = smem_base + st_off;
    const uint32_t sK_i8_base = st_base;
    const uint32_t sV_i8_base = st_base + 8192u;
    const uint32_t sK_rope_base = st_base + 17408u;
    const float* sK_sc = reinterpret_cast<const float*>(smem_i8 + st_off + 16384u);
    const float* sV_sc = reinterpret_cast<const float*>(smem_i8 + st_off + 16640u);
    const float* sKr_sc = reinterpret_cast<const float*>(smem_i8 + st_off + 21504u);

    if (iter + 1 < num_iters) mla_cp_async_wait<1>();
    else mla_cp_async_wait<0>();
    __syncthreads();

    // 1. QK: software-pipelined ldmatrix + 32 nope + 16 rope s8xs8 IMMA bursts!
    int32_t s_i32[8][4] = {
        {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0},
        {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0},
    };
    int32_t r_i32[8][4] = {
        {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0},
        {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0},
    };
    uint32_t b_cur[4], b_nxt[4];
    mla_ldmatrix_x4(b_cur, sK_i8_base + ((k_row0 * 8 + k_c16_0) << 4));
#pragma unroll
    for (int step = 0; step < 24; ++step) {
      const int next = step + 1;
      if (next < 16) {
        const int ks_n = next >> 2;
        const int n16_n = next & 3;
        mla_ldmatrix_x4(b_nxt, sK_i8_base + ((((n16_n * 16 + k_row0) * 8) + (k_c16_0 ^ (2 * ks_n))) << 4));
      } else if (next < 24) {
        const int ks_n = (next - 16) >> 2;
        const int n16_n = (next - 16) & 3;
        mla_ldmatrix_x4(b_nxt, sK_rope_base + ((((n16_n * 16 + k_row0) * 4) + (kr_c16_0 ^ (2 * ks_n))) << 4));
      }
      if (step < 16) {
        const int ks = step >> 2;
        const int n16 = step & 3;
        mla_mma_m16n8k32_s8s8(s_i32[2 * n16 + 0], q_nope_i8[ks], b_cur[0], b_cur[1]);
        mla_mma_m16n8k32_s8s8(s_i32[2 * n16 + 1], q_nope_i8[ks], b_cur[2], b_cur[3]);
      } else {
        const int ks = (step - 16) >> 2;
        const int n16 = (step - 16) & 3;
        mla_mma_m16n8k32_s8s8(r_i32[2 * n16 + 0], q_rope_i8[ks], b_cur[0], b_cur[1]);
        mla_mma_m16n8k32_s8s8(r_i32[2 * n16 + 1], q_rope_i8[ks], b_cur[2], b_cur[3]);
      }
      if (next < 24) {
        b_cur[0] = b_nxt[0]; b_cur[1] = b_nxt[1]; b_cur[2] = b_nxt[2]; b_cur[3] = b_nxt[3];
      }
    }

    float s_acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const float2 ksc = *reinterpret_cast<const float2*>(&sK_sc[nt * 8 + 2 * tq_mma]);
      const float2 rsc = *reinterpret_cast<const float2*>(&sKr_sc[nt * 8 + 2 * tq_mma]);
      s_acc[nt][0] = fmaf(static_cast<float>(r_i32[nt][0]), sc_qr_lo * rsc.x,
                          static_cast<float>(s_i32[nt][0]) * (sc_q_lo * ksc.x));
      s_acc[nt][1] = fmaf(static_cast<float>(r_i32[nt][1]), sc_qr_lo * rsc.y,
                          static_cast<float>(s_i32[nt][1]) * (sc_q_lo * ksc.y));
      s_acc[nt][2] = fmaf(static_cast<float>(r_i32[nt][2]), sc_qr_hi * rsc.x,
                          static_cast<float>(s_i32[nt][2]) * (sc_q_hi * ksc.x));
      s_acc[nt][3] = fmaf(static_cast<float>(r_i32[nt][3]), sc_qr_hi * rsc.y,
                          static_cast<float>(s_i32[nt][3]) * (sc_q_hi * ksc.y));
    }

    // 2. Log2(255)-folded softmax + ZERO-shfl/prmt u8 pack!
    uint32_t p_u8[2][4];
    float sc_p_lo, sc_p_hi;
    mla_unabs_softmax_64_u8_noperm(
        s_acc, o_acc, m_lo, l_lo, m_hi, l_hi, p_u8, sc_p_lo, sc_p_hi,
        kv_tile, kv_start, kv_len_c, pos_min_warp, pos_lo, pos_hi, tq_mma);

    // 3. PV: software-pipelined ldmatrix across all 16 V tiles (32 u8xs8 IMMAs)!
    mla_ldmatrix_x4(b_cur, sV_i8_base + ((v_mma_d0 * 2 + v_mma_t16) << 4));
#pragma unroll
    for (int d32 = 0; d32 < 4; ++d32) {
      int32_t t[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
      const int nt0 = d32 * 4;
      const float2 vs0 = *reinterpret_cast<const float2*>(&sV_sc[(nt0 + 0) * 8 + 2 * tq_mma]);
      const float2 vs1 = *reinterpret_cast<const float2*>(&sV_sc[(nt0 + 1) * 8 + 2 * tq_mma]);
      const float2 vs2 = *reinterpret_cast<const float2*>(&sV_sc[(nt0 + 2) * 8 + 2 * tq_mma]);
      const float2 vs3 = *reinterpret_cast<const float2*>(&sV_sc[(nt0 + 3) * 8 + 2 * tq_mma]);
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const int hh = s >> 1;
        const int d16 = s & 1;
        const int g_nxt = d32 * 4 + s + 1;
        if (g_nxt < 16) {
          const int d32_n = g_nxt >> 2;
          const int hh_n = (g_nxt >> 1) & 1;
          const int d16_n = g_nxt & 1;
          const int dd_n = (d32_n * 2 + d16_n) * 16 + v_mma_d0;
          mla_ldmatrix_x4(b_nxt, sV_i8_base + (((hh_n * 128 + dd_n) * 2 + v_mma_t16) << 4));
        }
        mla_mma_m16n8k32_u8s8(t[2 * d16 + 0], p_u8[hh], b_cur[0], b_cur[1]);
        mla_mma_m16n8k32_u8s8(t[2 * d16 + 1], p_u8[hh], b_cur[2], b_cur[3]);
        if (g_nxt < 16) {
          b_cur[0] = b_nxt[0]; b_cur[1] = b_nxt[1]; b_cur[2] = b_nxt[2]; b_cur[3] = b_nxt[3];
        }
      }
      const float2 vs_arr[4] = {vs0, vs1, vs2, vs3};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        o_acc[nt0 + j][0] = fmaf(static_cast<float>(t[j][0]), sc_p_lo * vs_arr[j].x, o_acc[nt0 + j][0]);
        o_acc[nt0 + j][1] = fmaf(static_cast<float>(t[j][1]), sc_p_lo * vs_arr[j].y, o_acc[nt0 + j][1]);
        o_acc[nt0 + j][2] = fmaf(static_cast<float>(t[j][2]), sc_p_hi * vs_arr[j].x, o_acc[nt0 + j][2]);
        o_acc[nt0 + j][3] = fmaf(static_cast<float>(t[j][3]), sc_p_hi * vs_arr[j].y, o_acc[nt0 + j][3]);
      }
    }

    if (iter + 2 < num_iters) {
      __syncthreads();
      issue_load_stage(cur, iter + 2);
    }
  }

  mla_unabs_epilogue_row(
      o_acc, 0, m_lo, l_lo, r_lo, pos_lo, h, tokens, kv_start, kv_len_c, is_last,
      tq_mma, g_raw, o_acc_buf, ml_acc_buf, out);
  mla_unabs_epilogue_row(
      o_acc, 2, m_hi, l_hi, r_hi, pos_hi, h, tokens, kv_start, kv_len_c, is_last,
      tq_mma, g_raw, o_acc_buf, ml_acc_buf, out);
}
