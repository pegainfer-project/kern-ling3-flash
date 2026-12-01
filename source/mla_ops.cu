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
