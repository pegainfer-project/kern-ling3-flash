// SPDX-License-Identifier: Apache-2.0
// MTP (num_nextn_predict_layers = 1, generalized k = rows - 1 speculative round)
// device glue kernels for Ling-3.0-flash-fp4.
//
// Per-sequence state `mtp_carry`: bytes_per_seq = 5120 bytes (2560 bf16 = last committed
// target post-model.norm hidden state h_{P-1}).
// Line table `mtp_lines`: [1, max_seqs] i32, stride = 5120.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

using bf16 = __nv_bfloat16;

static constexpr int MTP_H = 2560;
static constexpr int MTP_PAGE = 16;

__device__ __forceinline__ long long lookup_kv_slot(
    const int* __restrict__ bt_row,
    long long pos) {
  if (pos < 0) return -1LL;
  const long long page = static_cast<long long>(bt_row[pos >> 4]);
  return (page << 4) | (pos & 15LL);
}

// ----------------------------------------------------------------------------
// 1. Prefill MTP KV preparation (single seq, rows = T):
//    - If positions[0] == 0:
//        rows i in 0..T-2: mtp_tok[i]=token_ids[i+1], mtp_h[i]=h_final[i],
//                          mtp_pos[i]=positions[i], mtp_slot[i]=slots[i]
//        row T-1:          mtp_tok[T-1]=0, mtp_h[T-1]=0, mtp_pos[T-1]=0, mtp_slot[T-1]=-1 (skip KV write)
//    - If positions[0] > 0 (continuation chunk):
//        row 0:            mtp_tok[0]=token_ids[0], mtp_h[0]=mtp_carry[seq0],
//                          mtp_pos[0]=positions[0]-1, mtp_slot[0]=lookup_kv_slot(bt, positions[0]-1)
//        rows i in 1..T-1: mtp_tok[i]=token_ids[i], mtp_h[i]=h_final[i-1],
//                          mtp_pos[i]=positions[i-1], mtp_slot[i]=slots[i-1]
//    - Always saves h_final[T-1] into mtp_carry[seq0] (at the end, after row 0 reads old mtp_carry!).
// Grid: [T, 1, 1], Block: [256, 1, 1] -> wait: race if block T-1 writes mtp_carry before block 0 reads it!
// So split into 2 tiny kernels: mtp_prefill_build_inputs (reads mtp_carry) + mtp_prefill_save_carry (writes mtp_carry).
// ----------------------------------------------------------------------------
// Grid: [T, 1, 1], Block: [256, 1, 1]
extern "C" __global__ void mtp_prefill_build_inputs(
    const long long* __restrict__ token_ids,  // [T]
    const long long* __restrict__ positions,  // [T]
    const long long* __restrict__ slots,      // [T]
    const int* __restrict__ block_table,      // [seqs, max_blocks] (seq 0)
    const bf16* __restrict__ h_final,         // [T, 2560]
    const void* __restrict__ mtp_carry,       // per-seq state
    const int* __restrict__ mtp_lines,        // [1, max_seqs]
    long long* __restrict__ mtp_tok,          // [T]
    long long* __restrict__ mtp_pos,          // [T]
    long long* __restrict__ mtp_slot,         // [T]
    bf16* __restrict__ mtp_h,                 // [T, 2560]
    int T) {
  const int row = blockIdx.x;
  if (row >= T) return;

  const bool is_start = (positions[0] == 0);
  const bf16* h_src = nullptr;

  if (is_start) {
    if (row < T - 1) {
      if (threadIdx.x == 0) {
        mtp_tok[row] = token_ids[row + 1];
        mtp_pos[row] = positions[row];
        mtp_slot[row] = slots[row];
      }
      h_src = h_final + (long long)row * MTP_H;
    } else {
      if (threadIdx.x == 0) {
        mtp_tok[row] = 0;
        mtp_pos[row] = 0;
        mtp_slot[row] = -1;
      }
      h_src = nullptr;
    }
  } else {
    if (row == 0) {
      if (threadIdx.x == 0) {
        const long long prev_p = positions[0] - 1;
        mtp_tok[0] = token_ids[0];
        mtp_pos[0] = prev_p;
        mtp_slot[0] = lookup_kv_slot(block_table, prev_p);
      }
      const int line = mtp_lines[0];
      h_src = reinterpret_cast<const bf16*>(
          reinterpret_cast<const char*>(mtp_carry) + (long long)line * (MTP_H * 2LL));
    } else {
      if (threadIdx.x == 0) {
        mtp_tok[row] = token_ids[row];
        mtp_pos[row] = positions[row - 1];
        mtp_slot[row] = slots[row - 1];
      }
      h_src = h_final + (long long)(row - 1) * MTP_H;
    }
  }

  bf16* h_dst = mtp_h + (long long)row * MTP_H;
  if (h_src != nullptr) {
    for (int i = threadIdx.x; i < MTP_H; i += blockDim.x) h_dst[i] = h_src[i];
  } else {
    for (int i = threadIdx.x; i < MTP_H; i += blockDim.x) h_dst[i] = __float2bfloat16_rn(0.0f);
  }
}

// Grid: [1, 1, 1], Block: [256, 1, 1]
extern "C" __global__ void mtp_prefill_save_carry(
    const bf16* __restrict__ h_final,  // [T, 2560]
    void* __restrict__ mtp_carry,
    const int* __restrict__ mtp_lines, // [1, max_seqs]
    int T) {
  const int line = mtp_lines[0];
  bf16* dst = reinterpret_cast<bf16*>(
      reinterpret_cast<char*>(mtp_carry) + (long long)line * (MTP_H * 2LL));
  const bf16* src = h_final + (long long)(T - 1) * MTP_H;
  for (int i = threadIdx.x; i < MTP_H; i += blockDim.x) {
    dst[i] = src[i];
  }
}

// ----------------------------------------------------------------------------
// 2. Plain decode MTP KV catch-up + carry update (rows = 1, seqs = 1..16):
//    Builds (token_ids[seq], mtp_carry[seq]) at pos = positions[seq] - 1,
//    then after reading mtp_carry, saves h_final[seq] into mtp_carry[seq].
// ----------------------------------------------------------------------------
// Grid: [seqs, 1, 1], Block: [256, 1, 1]
extern "C" __global__ void mtp_decode_prep(
    const long long* __restrict__ token_ids,  // [seqs]
    const long long* __restrict__ positions,  // [seqs]
    const int* __restrict__ block_table,      // [seqs, max_blocks]
    const void* __restrict__ mtp_carry,
    const int* __restrict__ mtp_lines,        // [1, max_seqs]
    long long* __restrict__ mtp_tok,          // [seqs]
    long long* __restrict__ mtp_pos,          // [seqs]
    long long* __restrict__ mtp_slot,         // [seqs]
    bf16* __restrict__ mtp_h,                 // [seqs, 2560]
    int seqs,
    int max_blocks) {
  const int seq = blockIdx.x;
  if (seq >= seqs) return;
  if (threadIdx.x == 0) {
    const long long prev_p = positions[seq] - 1;
    mtp_tok[seq] = token_ids[seq];
    mtp_pos[seq] = (prev_p >= 0) ? prev_p : 0;
    mtp_slot[seq] = lookup_kv_slot(block_table + (long long)seq * max_blocks, prev_p);
  }
  const int line = mtp_lines[seq];
  const bf16* src = reinterpret_cast<const bf16*>(
      reinterpret_cast<const char*>(mtp_carry) + (long long)line * (MTP_H * 2LL));
  bf16* dst = mtp_h + (long long)seq * MTP_H;
  for (int i = threadIdx.x; i < MTP_H; i += blockDim.x) dst[i] = src[i];
}

// Grid: [seqs, 1, 1], Block: [256, 1, 1]
extern "C" __global__ void mtp_decode_save_carry(
    const bf16* __restrict__ h_final,  // [seqs, 2560]
    void* __restrict__ mtp_carry,
    const int* __restrict__ mtp_lines, // [1, max_seqs]
    int seqs) {
  const int seq = blockIdx.x;
  if (seq >= seqs) return;
  const int line = mtp_lines[seq];
  bf16* dst = reinterpret_cast<bf16*>(
      reinterpret_cast<char*>(mtp_carry) + (long long)line * (MTP_H * 2LL));
  const bf16* src = h_final + (long long)seq * MTP_H;
  for (int i = threadIdx.x; i < MTP_H; i += blockDim.x) dst[i] = src[i];
}

// ----------------------------------------------------------------------------
// 3. Speculative round (generalized k = rows - 1, rows >= 2 per seq):
//    (a) mtp_round_draft_prep: prepares draft step 0 from anchor = token_ids[seq*rows],
//        pos = positions[seq*rows] - 1, slot = lookup(block_table[seq], pos), h = mtp_carry[seq].
//    (b) mtp_round_draft_next: for multi-step draft step in [1 .. k-1], stores previous
//        draft_tok into mtp_draft_toks[seq*k + (step - 1)] and stages next step's
//        (tok = draft_tok_prev, h = mtp_final_prev, pos = positions[seq*rows + step - 1],
//         slot = slots[seq*rows + step - 1]).
//    (c) mtp_splice_verify: stores final draft_tok into mtp_draft_toks[seq*k + k - 1]
//        and builds verify_ids[seq*rows + 0..k] = [anchor, draft_0, ..., draft_{k-1}].
//    (d) mtp_expand_sampling: expands [seqs] sampling params & seq_lens -> [seqs * rows].
//    (e) mtp_spec_count_and_commit: longest-prefix match of verified_tokens vs mtp_draft_toks,
//        writes nacc[seq] in [1 .. rows], updates mtp_carry[seq] = h_verify[seq*rows + (nacc - 1)],
//        and stages `catchup_stride` rows per seq (1 for k=1, rows for k>1) for MTP KV catch-up
//        with slot = -1 for skipped rows (r >= nacc - 1).
// ----------------------------------------------------------------------------
// Grid: [seqs, 1, 1], Block: [256, 1, 1]
extern "C" __global__ void mtp_round_draft_prep(
    const long long* __restrict__ token_ids,  // [seqs * rows]
    const long long* __restrict__ positions,  // [seqs * rows]
    const int* __restrict__ block_table,      // [seqs, max_blocks]
    const void* __restrict__ mtp_carry,
    const int* __restrict__ mtp_lines,        // [1, max_seqs]
    long long* __restrict__ mtp_tok,          // [seqs]
    long long* __restrict__ mtp_pos,          // [seqs]
    long long* __restrict__ mtp_slot,         // [seqs]
    bf16* __restrict__ mtp_h,                 // [seqs, 2560]
    int seqs,
    int rows,
    int max_blocks) {
  const int seq = blockIdx.x;
  if (seq >= seqs) return;
  if (threadIdx.x == 0) {
    const long long prev_p = positions[(long long)seq * rows] - 1;
    mtp_tok[seq] = token_ids[(long long)seq * rows];
    mtp_pos[seq] = (prev_p >= 0) ? prev_p : 0;
    mtp_slot[seq] = lookup_kv_slot(block_table + (long long)seq * max_blocks, prev_p);
  }
  const int line = mtp_lines[seq];
  const bf16* src = reinterpret_cast<const bf16*>(
      reinterpret_cast<const char*>(mtp_carry) + (long long)line * (MTP_H * 2LL));
  bf16* dst = mtp_h + (long long)seq * MTP_H;
  for (int i = threadIdx.x; i < MTP_H; i += blockDim.x) dst[i] = src[i];
}

// Grid: [seqs, 1, 1], Block: [256, 1, 1]
extern "C" __global__ void mtp_round_draft_next(
    const long long* __restrict__ draft_tok_prev, // [seqs]
    const bf16* __restrict__ mtp_final_prev,      // [seqs, 2560]
    const long long* __restrict__ positions,      // [seqs * rows]
    const long long* __restrict__ slots,          // [seqs * rows]
    long long* __restrict__ mtp_draft_toks,       // [seqs * (rows - 1)]
    long long* __restrict__ mtp_tok,              // [seqs]
    long long* __restrict__ mtp_pos,              // [seqs]
    long long* __restrict__ mtp_slot,             // [seqs]
    bf16* __restrict__ mtp_h,                     // [seqs, 2560]
    int seqs,
    int rows,
    int step) {
  const int seq = blockIdx.x;
  if (seq >= seqs) return;
  const int k = rows - 1;
  if (threadIdx.x == 0) {
    const long long dprev = draft_tok_prev[seq];
    mtp_draft_toks[(long long)seq * k + (step - 1)] = dprev;
    mtp_tok[seq] = dprev;
    const long long pos_idx = (long long)seq * rows + (step - 1);
    mtp_pos[seq] = positions[pos_idx];
    mtp_slot[seq] = slots[pos_idx];
  }
  const bf16* src = mtp_final_prev + (long long)seq * MTP_H;
  bf16* dst = mtp_h + (long long)seq * MTP_H;
  for (int i = threadIdx.x; i < MTP_H; i += blockDim.x) dst[i] = src[i];
}

// Grid: [seqs, 1, 1], Block: [32, 1, 1]
extern "C" __global__ void mtp_splice_verify(
    const long long* __restrict__ token_ids,      // [seqs * rows]
    const long long* __restrict__ draft_tok_last, // [seqs]
    long long* __restrict__ mtp_draft_toks,       // [seqs * (rows - 1)]
    long long* __restrict__ verify_ids,           // [seqs * rows]
    int seqs,
    int rows) {
  const int seq = blockIdx.x;
  const int j = threadIdx.x;
  if (seq >= seqs || j >= rows) return;
  const int k = rows - 1;
  if (j == 0) {
    verify_ids[(long long)seq * rows] = token_ids[(long long)seq * rows];
  } else if (j < k) {
    verify_ids[(long long)seq * rows + j] = mtp_draft_toks[(long long)seq * k + (j - 1)];
  } else {
    const long long dlast = draft_tok_last[seq];
    mtp_draft_toks[(long long)seq * k + (k - 1)] = dlast;
    verify_ids[(long long)seq * rows + k] = dlast;
  }
}

// Grid: [seqs, 1, 1], Block: [32, 1, 1]
extern "C" __global__ void mtp_expand_sampling(
    const float* __restrict__ temperature,
    const int* __restrict__ top_k,
    const float* __restrict__ top_p,
    const float* __restrict__ min_p,
    const long long* __restrict__ seed,
    const int* __restrict__ seq_lens,
    float* __restrict__ row_temperature,
    int* __restrict__ row_top_k,
    float* __restrict__ row_top_p,
    float* __restrict__ row_min_p,
    long long* __restrict__ row_seed,
    int* __restrict__ row_seq_lens,
    int seqs,
    int rows) {
  const int seq = blockIdx.x;
  const int j = threadIdx.x;
  if (seq >= seqs || j >= rows) return;
  const int row = seq * rows + j;
  row_temperature[row] = temperature[seq];
  row_top_k[row] = top_k[seq];
  row_top_p[row] = top_p[seq];
  row_min_p[row] = min_p[seq];
  row_seed[row] = seed[seq];
  // kern stages seq_lens[seq] = pos + rows; row j is at length pos + 1 + j.
  row_seq_lens[row] = seq_lens[seq] - (rows - 1) + j;
}

// Grid: [seqs, 1, 1], Block: [256, 1, 1]
extern "C" __global__ void mtp_spec_count_and_commit(
    const long long* __restrict__ draft_toks,      // [seqs * (rows - 1)]
    const long long* __restrict__ verified_tokens, // [seqs * rows]
    const long long* __restrict__ positions,       // [seqs * rows]
    const long long* __restrict__ slots,           // [seqs * rows]
    const bf16* __restrict__ h_verify,             // [seqs * rows, 2560]
    void* __restrict__ mtp_carry,
    const int* __restrict__ mtp_lines,             // [1, max_seqs]
    int* __restrict__ nacc,                        // [seqs]
    long long* __restrict__ catchup_tok,           // [seqs * catchup_stride]
    long long* __restrict__ catchup_pos,           // [seqs * catchup_stride]
    long long* __restrict__ catchup_slot,          // [seqs * catchup_stride]
    bf16* __restrict__ catchup_h,                  // [seqs * catchup_stride, 2560]
    int seqs,
    int rows,
    int catchup_stride) {
  const int seq = blockIdx.x;
  if (seq >= seqs) return;
  const int k = rows - 1;

  int a = 0;
  while (a < k && verified_tokens[(long long)seq * rows + a] == draft_toks[(long long)seq * k + a]) {
    ++a;
  }
  const int acc = a + 1;

  if (threadIdx.x == 0) {
    nacc[seq] = acc;
  }

  const int line = mtp_lines[seq];
  bf16* carry_dst = reinterpret_cast<bf16*>(
      reinterpret_cast<char*>(mtp_carry) + (long long)line * (MTP_H * 2LL));
  const bf16* carry_src = h_verify + ((long long)seq * rows + a) * MTP_H;
  for (int i = threadIdx.x; i < MTP_H; i += blockDim.x) {
    carry_dst[i] = carry_src[i];
  }

  for (int r = 0; r < catchup_stride; ++r) {
    const long long out_row = (long long)seq * catchup_stride + r;
    const bool valid = (r < a);
    if (threadIdx.x == 0) {
      if (valid) {
        const long long src_row = (long long)seq * rows + r;
        catchup_tok[out_row] = verified_tokens[src_row];
        catchup_pos[out_row] = positions[src_row];
        catchup_slot[out_row] = slots[src_row];
      } else {
        catchup_tok[out_row] = 0;
        catchup_pos[out_row] = 0;
        catchup_slot[out_row] = -1;
      }
    }
    bf16* ch_dst = catchup_h + out_row * MTP_H;
    if (valid) {
      const bf16* ch_src = h_verify + ((long long)seq * rows + r) * MTP_H;
      for (int i = threadIdx.x; i < MTP_H; i += blockDim.x) ch_dst[i] = ch_src[i];
    } else {
      for (int i = threadIdx.x; i < MTP_H; i += blockDim.x) ch_dst[i] = __float2bfloat16_rn(0.0f);
    }
  }
}
