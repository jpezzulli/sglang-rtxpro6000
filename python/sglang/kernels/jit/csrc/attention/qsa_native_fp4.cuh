// SPDX-License-Identifier: Apache-2.0
// Modified from ZenCompute/ZenQSA@bf89d02 (wrencanfly, SGLang #55960).
// Keep ZenMargin two-limb Q, native QK and Exact-V, replace the 8x8 union
// with one 12-head group per warp, direct slot lookup and row-wise split-K.
// Global scales follow Lesilva/quasar@d4aeb2b (Copyright 2026 Lesilva).
#pragma once

#ifndef __CUDACC_RTC__
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#else
using uint8_t = unsigned char;
using uint16_t = unsigned short;
using uint32_t = unsigned int;
using int64_t = long long;
#endif
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>

namespace sglang {
namespace qsa_sm120_fp4 {

constexpr int kHD = 256;
constexpr int kHKV = 2;
constexpr int kGRP = 12;
constexpr int kHQ = kHKV * kGRP;
constexpr int kKVRow = 144;  // 128 B FP4 codes + 16 B UE4M3 scales (9 * 16 B -> 0-conflict ldmatrix)
constexpr int kVTile = 64;
constexpr int kVBStrideFP16 = kVTile + 8;  // 144 B, bank-skewed for ldmatrix.trans

// ---------------------------------------------------------------------------
// Low-level SM120 PTX primitives
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void
mma_fp4(const uint32_t (&a)[4], uint32_t b0, uint32_t b1, uint32_t sa, uint32_t sb, float (&d)[4]) {
  const uint16_t zero = 0;
  asm("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X"
      ".f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%11, %12};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sa), "h"(zero), "h"(zero), "r"(sb));
}

// Unnormalized tile sums can reach 32 * 448 * 6, above FP16's finite range.
__device__ __forceinline__ void mma_pv(const uint32_t (&a)[4], uint32_t b0, uint32_t b1, float (&d)[4]) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}

__device__ __forceinline__ void ldsm_x4_trans(uint32_t addr, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}

__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&v);
}

__device__ __forceinline__ uint32_t pack_f16(float lo, float hi) {
  __half2 v = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&v);
}

__device__ __forceinline__ float e2m1_val(uint32_t nib) {
  const uint32_t m = nib & 7u;
  const float mf = static_cast<float>(m);
  const float mag = m < 4 ? mf * 0.5f : (m < 6 ? mf - 2.0f : mf * 2.0f - 8.0f);
  return (nib & 8u) ? -mag : mag;
}

__device__ __forceinline__ uint32_t e4m3x2_to_f16x2(uint16_t two_bytes) {
  uint32_t out;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(two_bytes));
  return out;
}

__device__ __forceinline__ uint32_t f32x2_to_e2m1x2(float lo, float hi) {
  uint32_t out;
  asm("{\n\t.reg .b8 t;\n\tcvt.rn.satfinite.e2m1x2.f32 t, %2, %1;\n\tcvt.u32.u8 %0, t;\n\t}"
      : "=r"(out)
      : "f"(lo), "f"(hi));
  return out;
}

__device__ __forceinline__ void e2m1x8_to_f16x8(uint32_t word, uint32_t (&h)[4]) {
  asm("{\n\t.reg .b8 b0, b1, b2, b3;\n\tmov.b32 {b0, b1, b2, b3}, %4;\n\t"
      "cvt.rn.f16x2.e2m1x2 %0, b0;\n\t"
      "cvt.rn.f16x2.e2m1x2 %1, b1;\n\t"
      "cvt.rn.f16x2.e2m1x2 %2, b2;\n\t"
      "cvt.rn.f16x2.e2m1x2 %3, b3;\n\t}"
      : "=r"(h[0]), "=r"(h[1]), "=r"(h[2]), "=r"(h[3])
      : "r"(word));
}

__device__ __forceinline__ void pack_q(const __nv_bfloat16* __restrict__ q_ptr, uint8_t* __restrict__ smem, int lane) {
  uint8_t* qc_s = smem;
  uint8_t* qs_s = smem + 4096;
  float* qg_s = reinterpret_cast<float*>(smem + 4608);
  const int blk = lane & 15;
  const int row_base = lane >> 4;
#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int r_loc = it * 2 + row_base;
    if (r_loc < kGRP) {
      const int grow = r_loc;
      float x[16];
      const uint4* src = reinterpret_cast<const uint4*>(q_ptr + grow * kHD + blk * 16);
      const uint4 u0 = src[0], u1 = src[1];
      const uint32_t w[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[i]));
        x[2 * i] = f.x;
        x[2 * i + 1] = f.y;
      }
      float am = 0.f;
#pragma unroll
      for (int i = 0; i < 16; ++i)
        am = fmaxf(am, fabsf(x[i]));
#pragma unroll
      for (int o = 1; o < 16; o <<= 1)
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
      const float g = fmaxf(am * (1.0f / (6.0f * 448.0f)), 1e-30f);
      const float ig = 1.0f / g;
#pragma unroll
      for (int i = 0; i < 16; ++i)
        x[i] *= ig;
#pragma unroll
      for (int limb = 0; limb < 2; ++limb) {
        float bm = 0.f;
#pragma unroll
        for (int i = 0; i < 16; ++i)
          bm = fmaxf(bm, fabsf(x[i]));
        const __nv_fp8_e4m3 sc8(fminf(bm * (1.0f / 6.0f), 448.0f));
        const float sc = static_cast<float>(sc8);
        const float is = sc > 0.f ? 1.0f / sc : 0.f;
        uint32_t code[8];
#pragma unroll
        for (int i = 0; i < 8; ++i)
          code[i] = f32x2_to_e2m1x2(x[2 * i] * is, x[2 * i + 1] * is);
        uint8_t* dc = qc_s + r_loc * 256 + limb * 128 + blk * 8;
        *reinterpret_cast<uint2*>(dc) = make_uint2(
            code[0] | (code[1] << 8) | (code[2] << 16) | (code[3] << 24),
            code[4] | (code[5] << 8) | (code[6] << 16) | (code[7] << 24));
        qs_s[r_loc * 32 + limb * 16 + blk] = *reinterpret_cast<const uint8_t*>(&sc8);
        if (limb == 0) {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            x[2 * i] -= e2m1_val(code[i] & 15u) * sc;
            x[2 * i + 1] -= e2m1_val(code[i] >> 4) * sc;
          }
        }
      }
      if (blk == 0) qg_s[r_loc] = g;
    } else {
      *reinterpret_cast<uint2*>(qc_s + r_loc * 256 + blk * 8) = make_uint2(0u, 0u);
      *reinterpret_cast<uint2*>(qc_s + r_loc * 256 + 128 + blk * 8) = make_uint2(0u, 0u);
      qs_s[r_loc * 32 + blk] = 0u;
      qs_s[r_loc * 32 + 16 + blk] = 0u;
      if (blk == 0) qg_s[r_loc] = 0.f;
    }
  }
}

__device__ __forceinline__ void load_q_frags(
    const uint8_t* __restrict__ smem,
    int rU,
    int rL,
    int tq,
    uint32_t (&qf)[2][4][4],
    uint32_t (&qsc)[2][4],
    float& sU,
    float& sL,
    float qk_scale) {
  const uint8_t* qc_s = smem;
  const uint8_t* qs_s = smem + 4096;
#pragma unroll
  for (int limb = 0; limb < 2; ++limb)
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      const uint8_t* pu = qc_s + rU * 256 + limb * 128 + kb * 32 + tq * 4;
      const uint8_t* pl = qc_s + rL * 256 + limb * 128 + kb * 32 + tq * 4;
      qf[limb][kb][0] = *reinterpret_cast<const uint32_t*>(pu);
      qf[limb][kb][1] = *reinterpret_cast<const uint32_t*>(pl);
      qf[limb][kb][2] = *reinterpret_cast<const uint32_t*>(pu + 16);
      qf[limb][kb][3] = *reinterpret_cast<const uint32_t*>(pl + 16);
      const uint8_t* su = qs_s + rU * 32 + limb * 16 + kb * 4;
      const uint8_t* sl = qs_s + rL * 32 + limb * 16 + kb * 4;
      qsc[limb][kb] = tq == 0   ? *reinterpret_cast<const uint32_t*>(su)
                      : tq == 1 ? *reinterpret_cast<const uint32_t*>(sl)
                                : 0u;
    }
  const float* qg_s = reinterpret_cast<const float*>(smem + 4608);
  sU = qg_s[rU] * qk_scale;
  sL = qg_s[rL] * qk_scale;
}

template <int N_NT>
__device__ __forceinline__ void qk_ldsm(
    const uint32_t (&qf)[2][4][4],
    const uint32_t (&qsc)[2][4],
    const uint8_t* __restrict__ raw_k_buf,
    uint32_t valid,
    float sU,
    float sL,
    int lane,
    float (&s)[N_NT][4],
    float& mxU,
    float& mxL) {
  const int g = lane >> 2, tq = lane & 3;
  const uint32_t k_base = smem_u32(raw_k_buf) + (lane & 7) * kKVRow + (lane >> 3) * 16;
#pragma unroll
  for (int nt = 0; nt < N_NT; ++nt) {
    uint32_t kf[4];
    const uint4 cur_sc = *reinterpret_cast<const uint4*>(raw_k_buf + (nt * 8 + g) * kKVRow + 128);
    ldsm_x4(k_base + nt * (8 * kKVRow), kf);
    s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
    mma_fp4(qf[0][0], kf[0], kf[1], qsc[0][0], cur_sc.x, s[nt]);
    mma_fp4(qf[1][0], kf[0], kf[1], qsc[1][0], cur_sc.x, s[nt]);
    mma_fp4(qf[0][1], kf[2], kf[3], qsc[0][1], cur_sc.y, s[nt]);
    mma_fp4(qf[1][1], kf[2], kf[3], qsc[1][1], cur_sc.y, s[nt]);
    ldsm_x4(k_base + nt * (8 * kKVRow) + 64u, kf);
    mma_fp4(qf[0][2], kf[0], kf[1], qsc[0][2], cur_sc.z, s[nt]);
    mma_fp4(qf[1][2], kf[0], kf[1], qsc[1][2], cur_sc.z, s[nt]);
    mma_fp4(qf[0][3], kf[2], kf[3], qsc[0][3], cur_sc.w, s[nt]);
    mma_fp4(qf[1][3], kf[2], kf[3], qsc[1][3], cur_sc.w, s[nt]);

    const uint32_t bits = valid >> (nt * 8 + 2 * tq);
    s[nt][0] = (bits & 1u) ? s[nt][0] * sU : -CUDART_INF_F;
    s[nt][1] = (bits & 2u) ? s[nt][1] * sU : -CUDART_INF_F;
    s[nt][2] = (bits & 1u) ? s[nt][2] * sL : -CUDART_INF_F;
    s[nt][3] = (bits & 2u) ? s[nt][3] * sL : -CUDART_INF_F;
    mxU = fmaxf(mxU, fmaxf(s[nt][0], s[nt][1]));
    mxL = fmaxf(mxL, fmaxf(s[nt][2], s[nt][3]));
  }
}

// Invalid lanes zero-fill both codes and scales: the cache may contain NaNs
// in unallocated slots, and a zero attention weight cannot mask a NaN V.
__device__ __forceinline__ void stage(uint8_t* dst, const uint8_t* src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(smem_u32(dst)), "l"(src), "r"(valid ? 16 : 0)
               : "memory");
}

constexpr int BN = 32, NT = kHD / 8;
constexpr int kPart = kHD + 2;

// Expand only the 64 channels consumed by the next eight PV instructions
// per 16 keys. Eight lanes cover eight tokens, four groups cover 16 channels each.
__device__ __forceinline__ void unpack_v_tile(const uint8_t* raw_v, __half* vb, int tile, int lane) {
  const int blk = lane >> 3;
  const int b = tile * (kVTile / 16) + blk;
#pragma unroll
  for (int w = 0; w < BN / 8; ++w) {
    const int i = w * 8 + (lane & 7);
    const uint8_t* vr = raw_v + i * kKVRow;
    __half* dst = vb + i * kVBStrideFP16 + blk * 16;
    const uint8_t sb = vr[128 + b];
    const uint32_t sc_pair = e4m3x2_to_f16x2(static_cast<uint16_t>(sb) * 257u);
    const __half2 sc2 = *reinterpret_cast<const __half2*>(&sc_pair);
    const uint2 wv = *reinterpret_cast<const uint2*>(vr + b * 8);
    uint32_t h0[4], h1[4];
    e2m1x8_to_f16x8(wv.x, h0);
    e2m1x8_to_f16x8(wv.y, h1);
    uint32_t o0[4], o1[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      __half2 r0 = __hmul2(*reinterpret_cast<__half2*>(&h0[j]), sc2);
      __half2 r1 = __hmul2(*reinterpret_cast<__half2*>(&h1[j]), sc2);
      o0[j] = *reinterpret_cast<uint32_t*>(&r0);
      o1[j] = *reinterpret_cast<uint32_t*>(&r1);
    }
    *reinterpret_cast<uint4*>(dst) = make_uint4(o0[0], o0[1], o0[2], o0[3]);
    *reinterpret_cast<uint4*>(dst + 8) = make_uint4(o1[0], o1[1], o1[2], o1[3]);
  }
}

__global__ void attend(
    const __nv_bfloat16* q,
    const uint8_t* kc,
    const uint8_t* vc,
    const uint8_t* ks,
    const uint8_t* vs,
    const float* kg,
    const float* vg,
    const int* idx,
    const int* mapping,
    const int* req,
    const int* lens,
    const int* cu,
    __nv_bfloat16* out,
    float* partial,
    int nreq,
    int width,
    int stride,
    int slots,
    double scale) {
  const int row = blockIdx.x, kvh = blockIdx.y, sp = blockIdx.z, splits = gridDim.z;
  const int lane = threadIdx.x, g = lane >> 2, tq = lane & 3;
  int b = row, trim = 0;
  if (nreq) {
    b = 0;
    while (b + 1 < nreq && row >= cu[b + 1])
      ++b;
    trim = cu[b + 1] - row - 1;
  }
  const int length = min(lens[b] - trim, stride);
  const int64_t base = static_cast<int64_t>(row) * kHQ + kvh * kGRP;
  __shared__ __align__(16) uint8_t smem[2 * BN * kKVRow + BN * kVBStrideFP16 * 2];
  pack_q(q + base * kHD, smem, lane);
  __syncwarp();
  uint32_t qf[2][4][4], qsc[2][4];
  float sU, sL;
  load_q_frags(smem, g, g + 8, tq, qf, qsc, sU, sL, float(scale) * 1.44269504f * *kg);
  __syncwarp();
  uint8_t* raw_k = smem;
  uint8_t* raw_v = raw_k + BN * kKVRow;
  __half* vb = reinterpret_cast<__half*>(raw_v + BN * kKVRow);
  float acc[NT][4] = {};
  float mU = -1.0e30f, mL = -1.0e30f, lU = 0.f, lL = 0.f;
  const int mi = lane >> 3, r_ld = lane & 7;
  const __half* vbase = vb + ((mi & 1) * 8 + r_ld) * kVBStrideFP16 + (mi >> 1) * 8;
  // Quasar's resolve_tile lookahead, specialized for one warp. Keep one
  // slot per lane instead of allocating a second shared K/V buffer.
  const int step = splits * BN;
  auto resolve_slot = [&](int col) {
    const int pos = col + lane < width ? idx[int64_t(row) * width + col + lane] : -1;
    return pos >= 0 && pos < length ? mapping[int64_t(req[b]) * stride + pos] : -1;
  };
  int slot = resolve_slot(sp * BN);
  for (int col = sp * BN; col < width; col += step) {
    const bool ok = unsigned(slot) < unsigned(slots);
    const uint32_t valid = __ballot_sync(0xffffffffu, ok);
    if (!valid) {
      slot = resolve_slot(col + step);
      continue;
    }
    const int64_t src = int64_t(ok ? slot : 0) * kHKV + kvh;
    stage(raw_k + lane * kKVRow + 128, ks + src * 16, ok);
    stage(raw_v + lane * kKVRow + 128, vs + src * 16, ok);
#pragma unroll
    for (int i = 0; i < BN; i += 4) {
      const int r = i + (lane >> 3), off = (lane & 7) * 16;
      const int64_t p = __shfl_sync(0xffffffffu, src, r) * 128 + off;
      stage(raw_k + r * kKVRow + off, kc + p, (valid >> r) & 1);
      stage(raw_v + r * kKVRow + off, vc + p, (valid >> r) & 1);
      if (i == 12) cp_async_commit();
    }
    cp_async_commit();
    slot = resolve_slot(col + step);
    cp_async_wait<0>();
    __syncwarp();

    float s[4][4];
    float mxU = -1.0e30f, mxL = -1.0e30f;
    qk_ldsm<4>(qf, qsc, raw_k, valid, sU, sL, lane, s, mxU, mxL);
    mxU = fmaxf(mxU, __shfl_xor_sync(0xffffffffu, mxU, 1));
    mxU = fmaxf(mxU, __shfl_xor_sync(0xffffffffu, mxU, 2));
    mxL = fmaxf(mxL, __shfl_xor_sync(0xffffffffu, mxL, 1));
    mxL = fmaxf(mxL, __shfl_xor_sync(0xffffffffu, mxL, 2));
    const float nmU = fmaxf(mU, mxU), nmL = fmaxf(mL, mxL);
    const float alU = exp2f(mU - nmU), alL = exp2f(mL - nmL);
    mU = nmU;
    mL = nmL;
    float psU = 0.f, psL = 0.f;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      s[nt][0] = exp2f(s[nt][0] - mU);
      s[nt][1] = exp2f(s[nt][1] - mU);
      s[nt][2] = exp2f(s[nt][2] - mL);
      s[nt][3] = exp2f(s[nt][3] - mL);
      psU += s[nt][0] + s[nt][1];
      psL += s[nt][2] + s[nt][3];
    }
    lU = lU * alU + psU;
    lL = lL * alL + psL;
    if (__any_sync(0xffffffffu, alU != 1.f)) {
#pragma unroll
      for (int n = 0; n < NT; ++n) {
        acc[n][0] *= alU;
        acc[n][1] *= alU;
      }
    }
    if (__any_sync(0xffffffffu, alL != 1.f)) {
#pragma unroll
      for (int n = 0; n < NT; ++n) {
        acc[n][2] *= alL;
        acc[n][3] *= alL;
      }
    }
    uint32_t pa[2][4];
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      pa[kk][0] = pack_f16(s[2 * kk][0], s[2 * kk][1]);
      pa[kk][1] = pack_f16(s[2 * kk][2], s[2 * kk][3]);
      pa[kk][2] = pack_f16(s[2 * kk + 1][0], s[2 * kk + 1][1]);
      pa[kk][3] = pack_f16(s[2 * kk + 1][2], s[2 * kk + 1][3]);
    }
#pragma unroll
    for (int tile = 0; tile < kHD / kVTile; ++tile) {
      unpack_v_tile(raw_v, vb, tile, lane);
      __syncwarp();
#pragma unroll
      for (int jp = 0; jp < kVTile / 16; ++jp) {
        const int j = tile * (kVTile / 8) + 2 * jp;
        uint32_t vf0[4], vf1[4];
        ldsm_x4_trans(smem_u32(vbase + jp * 16), vf0);
        ldsm_x4_trans(smem_u32(vbase + 16 * kVBStrideFP16 + jp * 16), vf1);
        mma_pv(pa[0], vf0[0], vf0[1], acc[j]);
        mma_pv(pa[0], vf0[2], vf0[3], acc[j + 1]);
        mma_pv(pa[1], vf1[0], vf1[1], acc[j]);
        mma_pv(pa[1], vf1[2], vf1[3], acc[j + 1]);
      }
      __syncwarp();
    }
  }

  lU += __shfl_xor_sync(0xffffffffu, lU, 1);
  lU += __shfl_xor_sync(0xffffffffu, lU, 2);
  lL += __shfl_xor_sync(0xffffffffu, lL, 1);
  lL += __shfl_xor_sync(0xffffffffu, lL, 2);
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int h = g + 8 * half;
    if (h >= kGRP) continue;
    const float l = half ? lL : lU;
    const int64_t off = ((base + h) * splits + sp) * kPart;
    if (splits > 1 && tq == 0) {
      partial[off + kHD] = half ? mL : mU;
      partial[off + kHD + 1] = l;
    }
    const float inv = l > 0.f ? *vg / l : 0.f;
#pragma unroll
    for (int i = 0; i < NT; ++i) {
      const int ch = i * 8 + 2 * tq;
      const float x = acc[i][2 * half], y = acc[i][2 * half + 1];
      if (splits > 1) {
        *reinterpret_cast<float2*>(partial + off + ch) = make_float2(x, y);
      } else {
        *reinterpret_cast<uint32_t*>(out + (base + h) * kHD + ch) = pack_bf16(x * inv, y * inv);
      }
    }
  }
}

__global__ void merge(const float* partial, const float* vg, __nv_bfloat16* out, int splits) {
  const int64_t h = blockIdx.x;
  const int d = threadIdx.x;
  const float* p = partial + h * splits * kPart;
  float m = -1.e30f, sum = 0.f, v = 0.f;
  for (int s = 0; s < splits; ++s)
    m = fmaxf(m, p[s * kPart + kHD]);
  for (int s = 0; s < splits; ++s) {
    const float w = exp2f(p[s * kPart + kHD] - m);
    sum += w * p[s * kPart + kHD + 1];
    v += w * p[s * kPart + d];
  }
  out[h * kHD + d] = __float2bfloat16(sum > 0.f ? v * (*vg / sum) : 0.f);
}
#ifndef __CUDACC_RTC__
using tvm::ffi::TensorView;
inline void
run(TensorView q,
    TensorView kc,
    TensorView vc,
    TensorView ks,
    TensorView vs,
    TensorView kg,
    TensorView vg,
    TensorView idx,
    TensorView mapping,
    TensorView req,
    TensorView lens,
    TensorView cu,
    TensorView out,
    TensorView partial,
    int64_t splits,
    double scale) {
  using namespace host;
  auto stream = LaunchKernel::resolve_device(q.device());
  const int rows = q.size(0);
  const int nreq = cu.numel() ? req.numel() : 0;
  RuntimeCheck(
      splits > 0 && splits <= 32 && (splits == 1 || partial.numel() >= rows * int64_t(kHQ) * splits * kPart),
      "Invalid QSA split workspace");
  auto* dst = static_cast<__nv_bfloat16*>(out.data_ptr());
  auto* scratch = static_cast<float*>(partial.data_ptr());
  auto* vscale = static_cast<const float*>(vg.data_ptr());
  attend<<<dim3(rows, kHKV, splits), 32, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(q.data_ptr()),
      static_cast<const uint8_t*>(kc.data_ptr()),
      static_cast<const uint8_t*>(vc.data_ptr()),
      static_cast<const uint8_t*>(ks.data_ptr()),
      static_cast<const uint8_t*>(vs.data_ptr()),
      static_cast<const float*>(kg.data_ptr()),
      vscale,
      static_cast<const int*>(idx.data_ptr()),
      static_cast<const int*>(mapping.data_ptr()),
      static_cast<const int*>(req.data_ptr()),
      static_cast<const int*>(lens.data_ptr()),
      static_cast<const int*>(cu.data_ptr()),
      dst,
      scratch,
      nreq,
      idx.size(1),
      mapping.size(1),
      kc.size(0),
      scale);
  if (splits > 1) merge<<<rows * kHQ, kHD, 0, stream>>>(scratch, vscale, dst, splits);
  RuntimeCheck(cudaGetLastError() == cudaSuccess, "Native SM120 QSA launch failed");
}
#endif
}  // namespace qsa_sm120_fp4
}  // namespace sglang
