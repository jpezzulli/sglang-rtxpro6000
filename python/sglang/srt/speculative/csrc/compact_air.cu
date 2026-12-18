/*
 * Copyright (c) 2026 by FlashInfer team.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
// Private W4 sampling experiment: AIR top-p with a sparse-support apply,
// plus the pr_air_w4 launcher that preserves fully unrestricted rows in place.
//
// Everything up to and including the AIR radix passes is FlashInfer's
// data/include/flashinfer/air_top_p.cuh (itself adapted from TensorRT-LLM's AIR
// Top-P, samplingAirTopPKernels.cu), used as-is: same Counter / histogram types,
// same workspace layout, same CalcAirTopPBlockNum, same init + radix kernels in
// the same launch order. Only the dense final apply is replaced, here, by
//   (1) prAirMaskKernel - writes the positive-support bitmap (masks/pages) and
//       zeroes the dense output it scans, 8 blocks per row; a row whose top_p is
//       exactly 1.0f is the identity, so it copies the input bits instead, and
//       pr_air_w4's fully unrestricted rows (top_p == 1.0f and top_k disabled)
//       are the identity of the unmodified row, so they are left in place and
//       only the bitmap is written, from the out bits themselves,
//   (2) prAirNormKernel - sums the support, then scatters only the survivors,
//       and returns for an identity row before touching it again.
// The launcher below is AirTopPRenormProb<false, float> with that one launch
// swapped, so pr_air's dense output is bit-identical to the native path on every
// row except a top_p == 1.0f identity row, where top-p cannot change the support
// and the native renorm is the only difference measured. pr_air_w4 is pr_air for
// a caller whose out buffer already holds the original pre-top-k softmax: its
// fully unrestricted rows need neither the threshold nor the bit copy, so their
// out stays untouched and every mask / pages bit comes from the row's own
// original (pre-k) bits. Capped identity rows keep the exact post-k bit copy.
// An optional reference buffer is produced by the untouched
// AirTopPRenormApplyKernel<float> on the same counters for comparison, on all
// rows including those identity rows.
//
// Build (no framework, no new dependency): the tested binary uses
// --use_fast_math (its rcp.approx.ftz.f32 and add.ftz.f32 are what the
// qualification compares);
//   nvcc -O3 -arch=sm_120a --expt-relaxed-constexpr --extended-lambda -shared
//        -Xcompiler -fPIC --use_fast_math -I<flashinfer/data/include> compact_air.cu
//
// Fixed problem size: V = 248320, rows = 4 * batch, one row per AIR "batch" item.

#include <cuda_runtime.h>

#include <climits>
#include <cstdint>

#include <flashinfer/air_top_p.cuh>

namespace air = flashinfer::sampling::air_top_p;

namespace {

constexpr int kV = 248320;            // vocab size, row stride in floats
constexpr int kIdsPerPage = 1024;     // one page = 1024 ids
constexpr int kPagesPerGroup = 32;    // one uint32 covers 32 pages
constexpr int kGroups = 8;            // ABI: masks[rows][8][1024], pages[rows][8]
constexpr int kBlockDim = kIdsPerPage;

constexpr int kPages = (kV + kIdsPerPage - 1) / kIdsPerPage;  // 243 full-or-partial pages
static_assert(kPages <= kGroups * kPagesPerGroup, "mask tiling must cover a whole row");
static_assert(kV % kIdsPerPage == kIdsPerPage / 2, "the last page holds half its ids");

// Caller-supplied AIR workspace: 128 KiB per row, >= 128B aligned. The section
// sizes below are the ones AirTopPRenormProb derives for batch_size = rows, and
// pr_air bounds-checks their sum against this promise before using them.
constexpr size_t kWsPerRow = size_t(128) << 10;
constexpr size_t alignUp256(size_t x) { return (x + 255) & ~size_t(255); }

// Id of the j-th page of group g handled by lane t; monotonically increasing in
// (g, j), which is what keeps the renorm sum in the native FP32 order.
__device__ __forceinline__ int prAirId(int g, int j, int t) {
  return (kPagesPerGroup * g + j) * kIdsPerPage + t;
}

// top_p is exactly 1.0f, tested on the bits so the flag is set for 0x3F800000
// only and not for nextafter(1.0f, 0.0f). counters[row].p is the immutable copy
// AirTopPRenormInitKernel made of top_p[row], so no CPU-side readback is needed.
__device__ __forceinline__ bool prAirPisOne(float p) { return __float_as_uint(p) == 0x3F800000u; }

// The request's own sentinel for "top_k disabled" (srt TOP_K_ALL), so a request
// that capped no draft slot needs no threshold and no renorm at all.
constexpr int32_t kTopKAll = 1 << 30;
__device__ __forceinline__ bool prAirKDisabled(const int32_t* top_ks, int row) {
  return top_ks[row / 4] == kTopKAll;  // 4 draft slots per request, W
}

// Positive probability, tested on the bits so --use_fast_math's flush-to-zero
// cannot drop a subnormal: sign bit clear and value bits nonzero, so the FP32
// range 0x00000001..0x7FFFFFFF qualifies and both +0.0f and -0.0f do not.
__device__ __forceinline__ bool prAirPositiveBits(float val) {
  return static_cast<int32_t>(__float_as_uint(val)) > 0;
}

// Pass 1: 8 blocks of 1024 threads per row. Lane t resolves the 32 ids
// (32*g + j) * 1024 + t, j = 0..31, against the AIR threshold, writes one mask
// word and zeroes the same ids in out, so the dense output sweep runs at 8
// blocks per row rather than one. A row whose top_p is exactly 1.0f is the
// identity: it is not thresholded or renormalized, so the same ids get their
// input bits copied into out and the mask bit comes from the bitwise positivity
// test alone (that row's cutoff is unused); when pr_air_w4 also finds that
// request's top_k disabled, the row was never modified at all, so out — which
// the caller filled with the original pre-top-k softmax — is left exactly as it
// is and the mask bit comes from those original bits. The page word is the
// block-wide OR of those mask words, so every mask / pages entry is written
// exactly once per call, on every path, and every out entry is written once or
// deliberately left untouched: stale bits from a previous replay cannot survive
// and no atomic is needed. The path is row-uniform, so no block diverges.
__global__ void __launch_bounds__(kBlockDim) prAirMaskKernel(const float* __restrict__ probs,
                                                             float* __restrict__ out,
                                                             const air::Counter<float>* counters,
                                                             uint32_t* __restrict__ masks,
                                                             uint32_t* __restrict__ pages,
                                                             const int32_t* __restrict__ top_ks) {
  int const g = blockIdx.x;
  int const row = blockIdx.y;
  int const t = threadIdx.x;
  bool const identity = prAirPisOne(counters[row].p);
  // pr_air passes a null top_ks (no request can be k-disabled there), so the
  // array is only read when the caller actually supplied one.
  bool const unrestricted = identity && top_ks != nullptr && prAirKDisabled(top_ks, row);
  float const threshold = air::twiddleOut<float>(counters[row].kthValueBits, false);
  // An unrestricted row is masked from out's own original bits; every other row
  // reads the post-top-k probs.
  float const* row_src = (unrestricted ? out : probs) + static_cast<size_t>(row) * kV;
  float* row_out = out + static_cast<size_t>(row) * kV;

  uint32_t word = 0;
#pragma unroll
  for (int j = 0; j < kPagesPerGroup; ++j) {
    int const id = prAirId(g, j, t);
    if (id < kV) {  // only the last group reaches past V
      float const val = row_src[id];
      if (unrestricted) {
        // The whole original row survives untouched: no write, no threshold.
        if (prAirPositiveBits(val)) word |= (1u << j);
      } else if (identity) {
        // Every positive-probability id of an identity row is a survivor.
        if (prAirPositiveBits(val)) word |= (1u << j);
        row_out[id] = val;  // post-top-k bits, neither thresholded nor renormalized
      } else {
        // Support means positive probability: a zero-probability id is never a
        // survivor, and dropping it cannot move the sum (x + 0.0f == x exactly).
        if (val > 0.0f && val >= threshold) word |= (1u << j);
        row_out[id] = 0.0f;
      }
    }
  }
  masks[(static_cast<size_t>(row) * kGroups + g) * kIdsPerPage + t] = word;

  __shared__ uint32_t warp_or[kPagesPerGroup];
  uint32_t red = word;
#pragma unroll
  for (int m = 16; m; m >>= 1) red |= __shfl_xor_sync(0xffffffffu, red, m);
  if ((t & 31) == 0) warp_or[t >> 5] = red;
  __syncthreads();
  if (t == 0) {
    uint32_t page_word = warp_or[0];
#pragma unroll
    for (int i = 1; i < kPagesPerGroup; ++i) page_word |= warp_or[i];
    pages[static_cast<size_t>(row) * kGroups + g] = page_word;
  }
}

// Pass 2: one block of 1024 threads per row. A row whose top_p is exactly 1.0f
// is returned whole, before any block operation or scatter: pass 1 already wrote
// (or, for a pr_air_w4 unrestricted row, deliberately left) its dense output
// and mask, and its support must not be renormalized. Lane t walks the eight
// mask words of its column in increasing g and increasing set-bit
// order, i.e. in the same increasing-id order in which the native apply kernel
// accumulated its thread sum, so the BlockReduce below sees exactly the native
// per-thread partials and the renormalized values are bit-identical. Nothing else
// is visited: pass 1 already zeroed every id, and mask bits are never set past V,
// which is what lets both walks stop at the support instead of scanning the row.
__global__ void __launch_bounds__(kBlockDim) prAirNormKernel(const float* __restrict__ probs,
                                                             float* __restrict__ out,
                                                             const air::Counter<float>* counters,
                                                             const uint32_t* __restrict__ masks) {
  int const row = blockIdx.x;
  int const t = threadIdx.x;
  // Row-uniform test, so the whole block takes the same exit. p == 1 covers
  // every identity row, capped and unrestricted alike; a k-disabled row with
  // p < 1 still takes the thresholded, renormalized path.
  if (prAirPisOne(counters[row].p)) return;
  float const* row_probs = probs + static_cast<size_t>(row) * kV;
  // masks[row][g][t] for g = 0..7: one word per group, strided by one page.
  uint32_t const* row_masks = masks + (static_cast<size_t>(row) * kGroups) * kIdsPerPage + t;
  uint32_t w[kGroups];
#pragma unroll
  for (int g = 0; g < kGroups; ++g) w[g] = row_masks[g * kIdsPerPage];

  float threadSum = 0.0f;
#pragma unroll
  for (int g = 0; g < kGroups; ++g) {
    int const base = prAirId(g, 0, t);
    uint32_t word = w[g];
    while (word != 0) {           // survivors only, lowest page bit first
      int const j = __ffs(word) - 1;
      threadSum += row_probs[base + j * kIdsPerPage];
      word &= word - 1;
    }
  }

  typedef cub::BlockReduce<float, kBlockDim> BlockReduce;
  __shared__ typename BlockReduce::TempStorage temp;
  float totalSum = BlockReduce(temp).Sum(threadSum);
  __shared__ float sharedNorm;
  if (t == 0) sharedNorm = (totalSum > 1e-8f) ? (1.0f / totalSum) : 1.0f;
  __syncthreads();
  float const norm = sharedNorm;

  float* row_out = out + static_cast<size_t>(row) * kV;
#pragma unroll
  for (int g = 0; g < kGroups; ++g) {  // support only, ascending ids
    int const base = prAirId(g, 0, t);
    uint32_t word = w[g];
    while (word != 0) {
      int const j = __ffs(word) - 1;
      int const id = base + j * kIdsPerPage;
      row_out[id] = row_probs[id] * norm;
      word &= word - 1;
    }
  }
}

inline bool prAirBad(void const* p, size_t align) {
  return (reinterpret_cast<uintptr_t>(p) & (align - 1)) != 0;
}

}  // namespace

// Blocks per row for the AIR radix grid; call once, outside the graph, on the
// current device. Positive on success, negative on failure.
extern "C" int pr_air_blocks(int rows) {
  if (rows <= 0 || rows > 65535) return -1;  // grid.y limit
  int dev, smCnt, activeBlocks;
  if (cudaGetDevice(&dev) != cudaSuccess) return -2;
  if (cudaDeviceGetAttribute(&smCnt, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess)
    return -3;
  // CalcAirTopPBlockNum divides by activeBlocks and loops while the tail-wave
  // penalty does not improve, so a failed occupancy query must not reach it.
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &activeBlocks, air::AirTopPRenormRadixKernel<false, float>, air::BLOCK_SIZE, 0) !=
      cudaSuccess)
    return -4;
  if (smCnt <= 0 || activeBlocks <= 0) return -5;
  uint32_t const blocks = air::CalcAirTopPBlockNum<false, float>(rows, kV, smCnt);
  if (blocks == 0 || blocks > static_cast<uint32_t>(INT_MAX)) return -6;
  return static_cast<int>(blocks);
}

// Shared body of pr_air / pr_air_w4 (see the wrappers for the ABI contract:
// probs [rows,V] FP32 read-only; top_p [rows] FP32; out [rows,V] FP32 dense,
// a separate buffer from probs; masks [rows,8,1024] / pages [rows,8] uint32;
// workspace the caller's 128 KiB per row holding the native AIR layout;
// ref_or_null may be null, otherwise the native apply result for comparison;
// fully asynchronous on stream, cudaError_t as int, 0 on success).
// top_ks may be null: pr_air passes null ("no request is k-disabled", every
// row takes the original threshold-or-bit-copy path, so pr_air's behavior and
// ABI are unchanged); pr_air_w4 rejects null at its own entry.
static int prAirLaunch(const float* probs, const float* top_p, float* out, void* workspace,
                       uint32_t* masks, uint32_t* pages, float* ref_or_null,
                       const int32_t* top_ks, int rows, int blocks, cudaStream_t stream) {
  using HisT_ = air::HisT<false, float>;
  size_t const r = static_cast<size_t>(rows);
  if (rows <= 0 || rows > 65535 || blocks <= 0 ||  // rows: grid.y limit
      probs == nullptr || top_p == nullptr || out == nullptr || workspace == nullptr ||
      masks == nullptr || pages == nullptr ||
      prAirBad(workspace, alignof(air::Counter<float>)) || prAirBad(masks, sizeof(uint32_t)) ||
      prAirBad(pages, sizeof(uint32_t)) || prAirBad(top_ks, sizeof(int32_t)))
    return static_cast<int>(cudaErrorInvalidValue);

  air::IdxT const bufLen = air::calcBufLen<float>(kV);
  size_t const countersSize = alignUp256(sizeof(air::Counter<float>) * r);
  size_t const histSize = alignUp256(sizeof(HisT_) * air::NUM_BUCKETS * r);
  size_t const countHistSize = alignUp256(sizeof(air::IdxT) * air::NUM_BUCKETS * r);
  size_t const buf1Size = alignUp256(sizeof(float) * bufLen * r);
  // counters + histograms + count histograms + buf1 + buf2 must fit the promised
  // 128 KiB per row (80256 * rows + 255 bytes, so it fits for any row count).
  if (countersSize + histSize + countHistSize + 2 * buf1Size > kWsPerRow * r)
    return static_cast<int>(cudaErrorInvalidValue);

  uint8_t* ws = static_cast<uint8_t*>(workspace);
  air::Counter<float>* counters = reinterpret_cast<air::Counter<float>*>(ws);
  HisT_* histograms = reinterpret_cast<HisT_*>(ws + countersSize);
  air::IdxT* countHistograms = reinterpret_cast<air::IdxT*>(ws + countersSize + histSize);
  float* buf1 = reinterpret_cast<float*>(ws + countersSize + histSize + countHistSize);
  float* buf2 = reinterpret_cast<float*>(ws + countersSize + histSize + countHistSize + buf1Size);

  air::AirTopPRenormInitKernel<float, HisT_><<<rows, 256, 0, stream>>>(
      counters, kV, probs, const_cast<float*>(top_p), 0.0f, histograms, countHistograms);

  dim3 grid(blocks, rows);
  constexpr int numPasses = air::NUM_PASSES<float>;
  for (int pass = 0; pass < numPasses; ++pass) {
    air::AirTopPRenormRadixKernel<false, float>
        <<<grid, air::BLOCK_SIZE, 0, stream>>>(counters, histograms, countHistograms, pass, buf1,
                                              buf2);
  }

  dim3 maskGrid(kGroups, rows);
  prAirMaskKernel<<<maskGrid, kBlockDim, 0, stream>>>(probs, out, counters, masks, pages,
                                                      top_ks);
  prAirNormKernel<<<rows, kBlockDim, 0, stream>>>(probs, out, counters, masks);
  if (ref_or_null != nullptr) {
    air::AirTopPRenormApplyKernel<float>
        <<<rows, 1024, 0, stream>>>(probs, ref_or_null, counters, kV);
  }
  return static_cast<int>(cudaGetLastError());
}

// probs / top_p / workspace / masks / pages / ref_or_null / rows / blocks /
// stream exactly as below; out is fully written on every call; the null top_k
// array is accepted here, so no row is treated as k-disabled. Identical to the
// previous pr_air, comparator included.
extern "C" int pr_air(const float* probs, const float* top_p, float* out, void* workspace,
                      uint32_t* masks, uint32_t* pages, float* ref_or_null, int rows, int blocks,
                      cudaStream_t stream) {
  return prAirLaunch(probs, top_p, out, workspace, masks, pages, ref_or_null, nullptr, rows,
                     blocks, stream);
}

// The W4 verify launcher: same argument order as pr_air with const int32_t*
// top_ks (one per request, bs = rows / 4) inserted after ref_or_null.
//   probs:   [rows,V] FP32 read-only, the POST-top-k matrix; never modified.
//   out:     [rows,V] FP32 dense, distinct from probs, pre-filled by the
//            caller with the ORIGINAL PRE-top-k softmax of the same logits.
//            A fully unrestricted row (top_p[row] == 1.0f exactly and
//            top_ks[row/4] == 1<<30) is left exactly as the caller wrote it —
//            its original bits ARE the answer — and its mask / pages bits are
//            built from those out bits. A capped row with top_p == 1.0f gets
//            the bit-exact post-k copy, as before. All other rows are the
//            thresholded, renormalized post-k result, as before, including
//            k-disabled rows with top_p < 1.0f. rows % 4 == 0 is required so
//            every row's request index resolves; out and probs are separate
//            buffers, as always. top_ks is required: null fails at this w4
//            entry, not in the shared launcher, so the old pr_air ABI still
//            dispatches.
// The optional same-pass native comparator is unchanged: it is based on the
// post-k probs and, unlike out, does not see unrestricted rows' original bits.
// Fully asynchronous on stream: no sync, no allocation, no readback.
// Returns cudaError_t as int, 0 on success.
extern "C" int pr_air_w4(const float* probs, const float* top_p, float* out, void* workspace,
                         uint32_t* masks, uint32_t* pages, float* ref_or_null,
                         const int32_t* top_ks, int rows, int blocks, cudaStream_t stream) {
  if (rows % 4 != 0 || top_ks == nullptr) return static_cast<int>(cudaErrorInvalidValue);
  return prAirLaunch(probs, top_p, out, workspace, masks, pages, ref_or_null, top_ks, rows,
                     blocks, stream);
}
