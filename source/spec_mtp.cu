// SPDX-License-Identifier: Apache-2.0
// MTP (num_nextn_predict_layers = 1, k = 1 speculative round) device glue kernels
// for Ling-3.0-flash-fp4.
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
// 3. Speculative round (k = 1, rows = 2 per seq):
//    (a) mtp_round_draft_prep: reads anchor = token_ids[seq*2], pos = positions[seq*2] - 1,
//        slot = lookup(block_table[seq], pos), h = mtp_carry[seq].
//    (b) mtp_splice_verify: verify_ids[seq*2 + 0] = anchor, verify_ids[seq*2 + 1] = draft_tok[seq].
//    (c) mtp_expand_sampling: expands [seqs] sampling params & seq_lens -> [seqs * 2].
//    (d) mtp_spec_count_and_commit: compares verified_tokens[seq*2 + 0] == draft_tok[seq],
//        writes nacc[seq] in {1, 2}, updates mtp_carry[seq] = h_verify[seq*2 + (nacc - 1)],
//        and stages MTP KV catch-up at (verified_tokens[seq*2 + 0], h_verify[seq*2 + 0], pos_0, slot_0).
// ----------------------------------------------------------------------------
// Grid: [seqs, 1, 1], Block: [256, 1, 1]
extern "C" __global__ void mtp_round_draft_prep(
    const long long* __restrict__ token_ids,  // [seqs * 2]
    const long long* __restrict__ positions,  // [seqs * 2]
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
    const long long prev_p = positions[seq * 2] - 1;
    mtp_tok[seq] = token_ids[seq * 2];
    mtp_pos[seq] = (prev_p >= 0) ? prev_p : 0;
    mtp_slot[seq] = lookup_kv_slot(block_table + (long long)seq * max_blocks, prev_p);
  }
  const int line = mtp_lines[seq];
  const bf16* src = reinterpret_cast<const bf16*>(
      reinterpret_cast<const char*>(mtp_carry) + (long long)line * (MTP_H * 2LL));
  bf16* dst = mtp_h + (long long)seq * MTP_H;
  for (int i = threadIdx.x; i < MTP_H; i += blockDim.x) dst[i] = src[i];
}

// Grid: [seqs, 1, 1], Block: [32, 1, 1]
extern "C" __global__ void mtp_splice_verify(
    const long long* __restrict__ token_ids,   // [seqs * 2]
    const long long* __restrict__ draft_tok,   // [seqs]
    long long* __restrict__ verify_ids,        // [seqs * 2]
    int seqs) {
  const int seq = blockIdx.x;
  if (seq >= seqs) return;
  if (threadIdx.x == 0) {
    verify_ids[seq * 2 + 0] = token_ids[seq * 2 + 0];
    verify_ids[seq * 2 + 1] = draft_tok[seq];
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
    int seqs) {
  const int seq = blockIdx.x;
  const int j = threadIdx.x;
  if (seq >= seqs || j >= 2) return;
  const int row = seq * 2 + j;
  row_temperature[row] = temperature[seq];
  row_top_k[row] = top_k[seq];
  row_top_p[row] = top_p[seq];
  row_min_p[row] = min_p[seq];
  row_seed[row] = seed[seq];
  // kern stages seq_lens[seq] = pos + 2; row 0 is at length pos + 1, row 1 is at pos + 2.
  row_seq_lens[row] = seq_lens[seq] - 1 + j;
}

// Grid: [seqs, 1, 1], Block: [256, 1, 1]
extern "C" __global__ void mtp_spec_count_and_commit(
    const long long* __restrict__ draft_tok,       // [seqs]
    const long long* __restrict__ verified_tokens, // [seqs * 2]
    const long long* __restrict__ positions,       // [seqs * 2]
    const long long* __restrict__ slots,           // [seqs * 2]
    const bf16* __restrict__ h_verify,             // [seqs * 2, 2560]
    void* __restrict__ mtp_carry,
    const int* __restrict__ mtp_lines,             // [1, max_seqs]
    int* __restrict__ nacc,                        // [seqs]
    long long* __restrict__ catchup_tok,           // [seqs]
    long long* __restrict__ catchup_pos,           // [seqs]
    long long* __restrict__ catchup_slot,          // [seqs]
    bf16* __restrict__ catchup_h,                  // [seqs, 2560]
    int seqs) {
  const int seq = blockIdx.x;
  if (seq >= seqs) return;

  const long long v0 = verified_tokens[seq * 2 + 0];
  const int acc = (v0 == draft_tok[seq]) ? 2 : 1;
  if (threadIdx.x == 0) {
    nacc[seq] = acc;
    catchup_tok[seq] = v0;
    catchup_pos[seq] = positions[seq * 2 + 0];
    catchup_slot[seq] = slots[seq * 2 + 0];
  }

  const int line = mtp_lines[seq];
  bf16* carry_dst = reinterpret_cast<bf16*>(
      reinterpret_cast<char*>(mtp_carry) + (long long)line * (MTP_H * 2LL));
  const bf16* h0 = h_verify + (long long)(seq * 2 + 0) * MTP_H;
  const bf16* h1 = h_verify + (long long)(seq * 2 + 1) * MTP_H;
  const bf16* carry_src = (acc == 2) ? h1 : h0;
  bf16* ch_dst = catchup_h + (long long)seq * MTP_H;

  for (int i = threadIdx.x; i < MTP_H; i += blockDim.x) {
    carry_dst[i] = carry_src[i];
    ch_dst[i] = h0[i];
  }
}
