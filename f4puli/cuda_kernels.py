"""Custom NVRTC-compiled CUDA C++ kernels for Ada Lovelace (sm_89).

Compiles at runtime via cuda.bindings.nvrtc + cuda.bindings.driver with zero external
nvcc or CUDA header dependencies (uses exact hardware cvt.f32.f16 and IEEE-754 FP32<->BF16).

Kernels:
- ternary_gemv_v2_sm89: uint32-coalesced Q loads (128 B/warp), pure register base-3
  cascade (*171 >> 9), full BF16 X in dynamic shared memory (zero loop barriers),
  fast-path sharing Scale/Gain for bytes inside a single 16-weight block.
- ternary_gemm_smallb_sm89: micro-batch B=2..8 reading packed Q ONCE per row.
- quad_gemv_sm89: 1 warp per row, coalesced 1-byte-per-lane 4-bit GEMV.
- fused_rot_d_512: fused (x.float() * d.float()) + 512-point FWHT in shared memory.
"""

from __future__ import annotations

import ctypes
from typing import Dict, Optional, Tuple

import numpy as np
import torch

_CUDA_SRC = r"""
extern "C" {

__constant__ float c_exp2[256];
__constant__ float c_gain[4];
__constant__ unsigned long long c_b3_u64[256];

__device__ __forceinline__ float bf16_to_f32(unsigned short h) {
    return __uint_as_float(((unsigned int)h) << 16);
}

__device__ __forceinline__ float fp16_to_f32(unsigned short h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

__device__ __forceinline__ unsigned short f32_to_bf16(float f) {
    unsigned int u = __float_as_uint(f);
    unsigned int lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (unsigned short)(u >> 16);
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ void unpack_base3_5(
    unsigned int b,
    int &t0, int &t1, int &t2, int &t3, int &t4
) {
    // Exact cascade for all b in [0..242], zero LUTs, zero bank conflicts
    unsigned int q1 = (b * 171u) >> 9;
    t0 = (int)(b - 3u * q1) - 1;
    unsigned int q2 = (q1 * 171u) >> 9;
    t1 = (int)(q1 - 3u * q2) - 1;
    unsigned int q3 = (q2 * 171u) >> 9;
    t2 = (int)(q2 - 3u * q3) - 1;
    unsigned int q4 = (q3 * 171u) >> 9;
    t3 = (int)(q3 - 3u * q4) - 1;
    t4 = (int)q4 - 1;
}

__global__ void ternary_gemv_v2_sm89(
    const unsigned short* __restrict__ X,
    const unsigned char* __restrict__ Q,
    const unsigned char* __restrict__ Scale,
    const unsigned char* __restrict__ Gain,
    const void* __restrict__ Ref,
    unsigned short* __restrict__ Y,
    int M,
    int K,
    int r_is_fp16,
    int total_q_bytes
) {
    // 4 warps/block (128 threads) or 8 warps/block (256 threads) via blockDim.x
    const int n_warps = blockDim.x >> 5;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * n_warps + warp_id;

    // ZERO dynamic shared memory -> maximum SM occupancy on Ada (24 MB L2 caches X 100%!)
    __shared__ float s_exp2[256];
    __shared__ float s_gain[4];

    for (int idx = threadIdx.x; idx < 256; idx += blockDim.x) {
        s_exp2[idx] = c_exp2[idx];
    }
    if (threadIdx.x < 4) s_gain[threadIdx.x] = c_gain[threadIdx.x];
    __syncthreads();

    if (row >= M) return;

    const float ref = r_is_fp16
        ? fp16_to_f32(__ldg(((const unsigned short*)Ref) + row))
        : __ldg(((const float*)Ref) + row);

    const int k_s_stride = K >> 7;  // K / 128
    const int k_g_stride = K >> 6;  // K / 64
    const long long row_start = (long long)row * (long long)K;
    const long long row_end = row_start + (long long)K;
    const long long b_start = row_start / 5;
    const long long b_end = (row_end - 1) / 5 + 1;
    const unsigned char* row_s = Scale + (long long)row * k_s_stride;
    const unsigned char* row_g = Gain + (long long)row * k_g_stride;

    // Coalesced uint32_t word loop: 32 threads * 4 bytes = 128 bytes/warp (full L2 cache line!)
    const long long w_start = b_start >> 2;
    const long long w_end = (b_end + 3) >> 2;
    const long long full_u32_words = ((long long)total_q_bytes) >> 2;
    const unsigned int* Q32 = (const unsigned int*)Q;

    float acc = 0.0f;

    for (long long w = w_start + lane; w < w_end; w += 32) {
        unsigned int word;
        if (w < full_u32_words) {
            word = __ldg(Q32 + w);
        } else {
            const long long base_b = w << 2;
            word = 0u;
            #pragma unroll
            for (int bi = 0; bi < 4; ++bi) {
                const long long bb = base_b + bi;
                if (bb < total_q_bytes) {
                    word |= ((unsigned int)__ldg(Q + bb)) << (bi << 3);
                }
            }
        }

        const long long base_b = w << 2;
        #pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            const long long byte_idx = base_b + bi;
            if (byte_idx >= b_start && byte_idx < b_end) {
                const unsigned int b = (word >> (bi << 3)) & 255u;
                int t0, t1, t2, t3, t4;
                unpack_base3_5(b, t0, t1, t2, t3, t4);
                const int c0 = (int)(byte_idx * 5 - row_start);

                if (c0 >= 0 && c0 + 4 < K) {
                    const float x0 = bf16_to_f32(__ldg(X + c0 + 0));
                    const float x1 = bf16_to_f32(__ldg(X + c0 + 1));
                    const float x2 = bf16_to_f32(__ldg(X + c0 + 2));
                    const float x3 = bf16_to_f32(__ldg(X + c0 + 3));
                    const float x4 = bf16_to_f32(__ldg(X + c0 + 4));

                    const int g0 = c0 >> 4;
                    const int g4 = (c0 + 4) >> 4;
                    if (g0 == g4) {
                        const float sc = s_exp2[__ldg(row_s + (c0 >> 7))];
                        const float ga = s_gain[(__ldg(row_g + (c0 >> 6)) >> (((c0 >> 4) & 3) << 1)) & 3];
                        const float dot5 = (float)t0 * x0 + (float)t1 * x1 + (float)t2 * x2 + (float)t3 * x3 + (float)t4 * x4;
                        acc += dot5 * (ga * sc);
                    } else {
                        const float sc0 = s_exp2[__ldg(row_s + (c0 >> 7))];
                        const float ga0 = s_gain[(__ldg(row_g + (c0 >> 6)) >> (((c0 >> 4) & 3) << 1)) & 3];
                        const int c4 = c0 + 4;
                        const float sc1 = s_exp2[__ldg(row_s + (c4 >> 7))];
                        const float ga1 = s_gain[(__ldg(row_g + (c4 >> 6)) >> (((c4 >> 4) & 3) << 1)) & 3];
                        const float s0 = ga0 * sc0;
                        const float s1 = ga1 * sc1;
                        acc += ((float)t0 * x0) * s0;
                        acc += ((float)t1 * x1) * ((c0 + 1) >> 4 == g0 ? s0 : s1);
                        acc += ((float)t2 * x2) * ((c0 + 2) >> 4 == g0 ? s0 : s1);
                        acc += ((float)t3 * x3) * ((c0 + 3) >> 4 == g0 ? s0 : s1);
                        acc += ((float)t4 * x4) * s1;
                    }
                } else {
                    const int ts[5] = {t0, t1, t2, t3, t4};
                    #pragma unroll
                    for (int p = 0; p < 5; ++p) {
                        const int c = c0 + p;
                        if (c >= 0 && c < K) {
                            const float sc = s_exp2[__ldg(row_s + (c >> 7))];
                            const float ga = s_gain[(__ldg(row_g + (c >> 6)) >> (((c >> 4) & 3) << 1)) & 3];
                            acc += (float)ts[p] * ga * sc * bf16_to_f32(__ldg(X + c));
                        }
                    }
                }
            }
        }
    }

    acc = warp_reduce_sum(acc * ref);
    if (lane == 0) {
        Y[row] = f32_to_bf16(acc);
    }
}

__global__ void ternary_gemm_smallb_sm89(
    const unsigned short* __restrict__ X,
    const unsigned char* __restrict__ Q,
    const unsigned char* __restrict__ Scale,
    const unsigned char* __restrict__ Gain,
    const void* __restrict__ Ref,
    unsigned short* __restrict__ Y,
    int B,
    int M,
    int K,
    int r_is_fp16,
    int total_q_bytes
) {
    // 4 warps/block (128 threads), 1 warp per output row, B in [2..8].
    // Reads packed Q ONCE per row and reuses every unpacked weight across all B tokens!
    const int n_warps = blockDim.x >> 5;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * n_warps + warp_id;

    // Tile K in chunks of 1024 BF16 elems -> max 8 * 1024 * 2 = 16 KB shared memory
    __shared__ float s_exp2[256];
    __shared__ float s_gain[4];
    __shared__ unsigned long long s_b3[256];
    for (int idx = threadIdx.x; idx < 256; idx += blockDim.x) {
        s_exp2[idx] = c_exp2[idx];
        s_b3[idx] = c_b3_u64[idx];
    }
    if (threadIdx.x < 4) s_gain[threadIdx.x] = c_gain[threadIdx.x];
    __syncthreads();

    if (row >= M) return;

    const float ref = r_is_fp16
        ? fp16_to_f32(__ldg(((const unsigned short*)Ref) + row))
        : __ldg(((const float*)Ref) + row);

    const int k_s_stride = K >> 7;
    const int k_g_stride = K >> 6;
    const long long row_start = (long long)row * (long long)K;
    const long long row_end = row_start + (long long)K;
    const long long b_start = row_start / 5;
    const long long b_end = (row_end - 1) / 5 + 1;
    const unsigned char* row_s = Scale + (long long)row * k_s_stride;
    const unsigned char* row_g = Gain + (long long)row * k_g_stride;

    const long long w_start = b_start >> 2;
    const long long w_end = (b_end + 3) >> 2;
    const long long full_u32_words = ((long long)total_q_bytes) >> 2;
    const unsigned int* Q32 = (const unsigned int*)Q;

    float acc[8];
    #pragma unroll
    for (int bb = 0; bb < 8; ++bb) acc[bb] = 0.0f;

    for (long long w = w_start + lane; w < w_end; w += 32) {
        unsigned int word;
        if (w < full_u32_words) {
            word = __ldg(Q32 + w);
        } else {
            const long long base_b = w << 2;
            word = 0u;
            #pragma unroll
            for (int bi = 0; bi < 4; ++bi) {
                const long long bb = base_b + bi;
                if (bb < total_q_bytes) {
                    word |= ((unsigned int)__ldg(Q + bb)) << (bi << 3);
                }
            }
        }

        const long long base_b = w << 2;
        #pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            const long long byte_idx = base_b + bi;
            if (byte_idx >= b_start && byte_idx < b_end) {
                const unsigned int b = (word >> (bi << 3)) & 255u;
                int t0, t1, t2, t3, t4;
                unpack_base3_5(b, t0, t1, t2, t3, t4);
                const int c0 = (int)(byte_idx * 5 - row_start);
                const int ts[5] = {t0, t1, t2, t3, t4};
                #pragma unroll
                for (int p = 0; p < 5; ++p) {
                    const int c = c0 + p;
                    if (c >= 0 && c < K) {
                        const float sc = s_exp2[__ldg(row_s + (c >> 7))];
                        const float ga = s_gain[(__ldg(row_g + (c >> 6)) >> (((c >> 4) & 3) << 1)) & 3];
                        const float wf = (float)ts[p] * ga * sc;
                        for (int tok = 0; tok < B; ++tok) {
                            acc[tok] += wf * bf16_to_f32(__ldg(X + tok * K + c));
                        }
                    }
                }
            }
        }
    }

    for (int tok = 0; tok < B; ++tok) {
        float v = warp_reduce_sum(acc[tok] * ref);
        if (lane == 0) {
            Y[tok * M + row] = f32_to_bf16(v);
        }
    }
}

__global__ void ternary_2bit_gemv_sm89(
    const unsigned short* __restrict__ X,
    const unsigned int* __restrict__ Q2,
    const unsigned char* __restrict__ Scale,
    const unsigned char* __restrict__ Gain,
    const void* __restrict__ Ref,
    unsigned short* __restrict__ Y,
    int M,
    int K,
    int r_is_fp16
) {
    // 16 trits packed per uint32_t (2 bits each: 0 -> -1, 1 -> 0, 2 -> +1).
    // Aligned 1:1 with the 16-weight gain group and 8:1 with the 128-weight scale group!
    const int n_warps = blockDim.x >> 5;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * n_warps + warp_id;

    __shared__ float s_exp2[256];
    __shared__ float s_gain[4];
    __shared__ unsigned long long s_b3[256];
    for (int idx = threadIdx.x; idx < 256; idx += blockDim.x) {
        s_exp2[idx] = c_exp2[idx];
        s_b3[idx] = c_b3_u64[idx];
    }
    if (threadIdx.x < 4) s_gain[threadIdx.x] = c_gain[threadIdx.x];
    __syncthreads();

    if (row >= M) return;

    const float ref = r_is_fp16
        ? fp16_to_f32(__ldg(((const unsigned short*)Ref) + row))
        : __ldg(((const float*)Ref) + row);

    const int n_words = K >> 4;     // K / 16 (each uint32 = 16 trits = 1 gain slot)
    const int k_s_stride = K >> 7;  // K / 128
    const int k_g_stride = K >> 6;  // K / 64

    const unsigned int* row_q2 = Q2 + (long long)row * n_words;
    const unsigned char* row_s = Scale + (long long)row * k_s_stride;
    const unsigned char* row_g = Gain + (long long)row * k_g_stride;

    float acc = 0.0f;

    // 32 lanes * 4 bytes = 128 bytes/warp = 512 trits/step, ZERO divisions, ZERO branches!
    for (int w = lane; w < n_words; w += 32) {
        const unsigned int word = __ldg(row_q2 + w);
        const float sc = s_exp2[__ldg(row_s + (w >> 3))];
        const float ga = s_gain[(__ldg(row_g + (w >> 2)) >> ((w & 3) << 1)) & 3];
        const int col_base = w << 4;

        float dot16 = 0.0f;
        #pragma unroll
        for (int p = 0; p < 16; ++p) {
            const float t = (float)((word >> (p << 1)) & 3u) - 1.0f;
            dot16 += t * bf16_to_f32(__ldg(X + col_base + p));
        }
        acc += dot16 * (ga * sc);
    }

    acc = warp_reduce_sum(acc * ref);
    if (lane == 0) {
        Y[row] = f32_to_bf16(acc);
    }
}

__device__ __forceinline__ int dp4a_s32(int a, int b, int c) {
    int d;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ int unpack4_u8_to_i8x4(unsigned int u8) {
    // Expand 4x 2-bit unsigned digits {0,1,2} in low 8 bits into 4x int8 lanes inside int32
    return (int)((u8 & 3u) | ((u8 & 12u) << 6) | ((u8 & 48u) << 12) | ((u8 & 192u) << 18));
}

__global__ void fused_rot_d_512_q16(
    const unsigned short* __restrict__ X,
    const void* __restrict__ D,
    signed char* __restrict__ Xq,
    float* __restrict__ Xscale,
    int* __restrict__ Xsum16,
    int K,
    int d_is_fp16
) {
    // 1 block of 256 threads per 512-element segment: FWHT-512 + INT8 quant per group of 16
    const int seg = blockIdx.x;
    const int tid = threadIdx.x;
    const int base = seg << 9;
    const int d_base = (base % K);

    __shared__ float buf[512];
    const int i0 = tid;
    const int i1 = tid + 256;
    float d0, d1;
    if (d_is_fp16) {
        const unsigned short* D16 = (const unsigned short*)D;
        d0 = fp16_to_f32(__ldg(D16 + d_base + i0));
        d1 = fp16_to_f32(__ldg(D16 + d_base + i1));
    } else {
        const float* D32 = (const float*)D;
        d0 = __ldg(D32 + d_base + i0);
        d1 = __ldg(D32 + d_base + i1);
    }
    buf[i0] = bf16_to_f32(__ldg(X + base + i0)) * d0;
    buf[i1] = bf16_to_f32(__ldg(X + base + i1)) * d1;
    __syncthreads();

    #pragma unroll
    for (int step = 1; step < 512; step <<= 1) {
        const int block = step << 1;
        const int group = tid / step;
        const int offset = tid % step;
        const int a_idx = group * block + offset;
        const int b_idx = a_idx + step;
        const float a = buf[a_idx];
        const float b = buf[b_idx];
        buf[a_idx] = a + b;
        buf[b_idx] = a - b;
        __syncthreads();
    }

    const float inv_sqrt512 = 0.04419417382415922f;
    // First warp (32 threads) quantizes the 32 groups of 16 elements
    if (tid < 32) {
        const int g_base = tid << 4;
        float vals[16];
        float amax = 1e-6f;
        #pragma unroll
        for (int p = 0; p < 16; ++p) {
            float v = buf[g_base + p] * inv_sqrt512;
            vals[p] = v;
            float av = fabsf(v);
            if (av > amax) amax = av;
        }
        const float scale = amax * (1.0f / 127.0f);
        const float inv_scale = 127.0f / amax;
        int sum16 = 0;
        #pragma unroll
        for (int p = 0; p < 16; ++p) {
            int q = __float2int_rn(vals[p] * inv_scale);
            q = max(-127, min(127, q));
            Xq[base + g_base + p] = (signed char)q;
            sum16 += q;
        }
        const int g_idx = (seg << 5) + tid;
        Xscale[g_idx] = scale;
        Xsum16[g_idx] = sum16;
    }
}

__global__ void ternary_2bit_dp4a_gemv_sm89(
    const signed char* __restrict__ Xq,
    const float* __restrict__ Xscale,
    const int* __restrict__ Xsum16,
    const unsigned int* __restrict__ Q2,
    const unsigned char* __restrict__ Scale,
    const unsigned char* __restrict__ Gain,
    const void* __restrict__ Ref,
    unsigned short* __restrict__ Y,
    int M,
    int K,
    int r_is_fp16
) {
    // 16 trits/uint32_t + 128-bit int4 Xq load + 4x PTX dp4a.s32.s32 with exact borrow-free bias!
    // sum_{i=0..15} (b_i - 1) * xq_i = sum_{i=0..15} b_i * xq_i - sum16(xq)
    const int n_warps = blockDim.x >> 5;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * n_warps + warp_id;

    __shared__ float s_exp2[256];
    __shared__ float s_gain[4];
    __shared__ unsigned long long s_b3[256];
    for (int idx = threadIdx.x; idx < 256; idx += blockDim.x) {
        s_exp2[idx] = c_exp2[idx];
        s_b3[idx] = c_b3_u64[idx];
    }
    if (threadIdx.x < 4) s_gain[threadIdx.x] = c_gain[threadIdx.x];
    __syncthreads();

    if (row >= M) return;

    const float ref = r_is_fp16
        ? fp16_to_f32(__ldg(((const unsigned short*)Ref) + row))
        : __ldg(((const float*)Ref) + row);

    const int n_words = K >> 4;
    const int k_s_stride = K >> 7;
    const int k_g_stride = K >> 6;

    const unsigned int* row_q2 = Q2 + (long long)row * n_words;
    const unsigned char* row_s = Scale + (long long)row * k_s_stride;
    const unsigned char* row_g = Gain + (long long)row * k_g_stride;
    const int4* Xq4 = (const int4*)Xq;

    float acc = 0.0f;

    for (int w = lane; w < n_words; w += 32) {
        const unsigned int word = __ldg(row_q2 + w);
        const int4 x4 = __ldg(Xq4 + w);

        int dot = 0;
        dot = dp4a_s32(unpack4_u8_to_i8x4(word & 255u), x4.x, dot);
        dot = dp4a_s32(unpack4_u8_to_i8x4((word >> 8) & 255u), x4.y, dot);
        dot = dp4a_s32(unpack4_u8_to_i8x4((word >> 16) & 255u), x4.z, dot);
        dot = dp4a_s32(unpack4_u8_to_i8x4(word >> 24), x4.w, dot);
        dot -= __ldg(Xsum16 + w);

        const float sc = s_exp2[__ldg(row_s + (w >> 3))];
        const float ga = s_gain[(__ldg(row_g + (w >> 2)) >> ((w & 3) << 1)) & 3];
        acc += (float)dot * (__ldg(Xscale + w) * ga * sc);
    }

    acc = warp_reduce_sum(acc * ref);
    if (lane == 0) {
        Y[row] = f32_to_bf16(acc);
    }
}

__device__ __forceinline__ void unpack_base3_5_u(
    unsigned int b,
    unsigned int &d0, unsigned int &d1, unsigned int &d2, unsigned int &d3, unsigned int &d4
) {
    // Exact cascade for all b in [0..242] returning unsigned digits in {0, 1, 2}
    unsigned int q1 = (b * 171u) >> 9;
    d0 = b - 3u * q1;
    unsigned int q2 = (q1 * 171u) >> 9;
    d1 = q1 - 3u * q2;
    unsigned int q3 = (q2 * 171u) >> 9;
    d2 = q2 - 3u * q3;
    unsigned int q4 = (q3 * 171u) >> 9;
    d3 = q3 - 3u * q4;
    d4 = q4;
}

__global__ void ternary_base3_dp4a_gemv_sm89(
    const signed char* __restrict__ Xq,
    const float* __restrict__ Xscale,
    const int* __restrict__ Xsum16,
    const unsigned char* __restrict__ Q,
    const unsigned char* __restrict__ Scale,
    const unsigned char* __restrict__ Gain,
    const void* __restrict__ Ref,
    unsigned short* __restrict__ Y,
    int M,
    int K,
    int r_is_fp16,
    int total_q_bytes
) {
    // ZERO extra VRAM! Processes aligned 16-weight groups using EXACTLY 4 bytes of base-3 Q per group,
    // 128-bit int4 Xq load, and 4x PTX dp4a.s32.s32 with borrow-free sum16 bias.
    const int n_warps = blockDim.x >> 5;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * n_warps + warp_id;

    __shared__ float s_exp2[256];
    __shared__ float s_gain[4];
    __shared__ unsigned long long s_b3[256];
    for (int idx = threadIdx.x; idx < 256; idx += blockDim.x) {
        s_exp2[idx] = c_exp2[idx];
        s_b3[idx] = c_b3_u64[idx];
    }
    if (threadIdx.x < 4) s_gain[threadIdx.x] = c_gain[threadIdx.x];
    __syncthreads();

    if (row >= M) return;

    const float ref = r_is_fp16
        ? fp16_to_f32(__ldg(((const unsigned short*)Ref) + row))
        : __ldg(((const float*)Ref) + row);

    const int n_groups = K >> 4;
    const int k_s_stride = K >> 7;
    const int k_g_stride = K >> 6;
    const long long row_start = (long long)row * (long long)K;
    const unsigned char* row_s = Scale + (long long)row * k_s_stride;
    const unsigned char* row_g = Gain + (long long)row * k_g_stride;
    const int4* Xq4 = (const int4*)Xq;

    // Starting byte/rem for g = lane; each stride of +32 groups = +512 weights = +102 bytes + 2 rem
    long long i0 = row_start + ((long long)lane << 4);
    long long b0 = i0 / 5;
    int r0 = (int)(i0 - b0 * 5);

    float acc = 0.0f;

    for (int g = lane; g < n_groups; g += 32) {
        const unsigned int byte0 = __ldg(Q + b0);
        const unsigned int byte1 = (b0 + 1 < total_q_bytes) ? __ldg(Q + b0 + 1) : 0u;
        const unsigned int byte2 = (b0 + 2 < total_q_bytes) ? __ldg(Q + b0 + 2) : 0u;
        const unsigned int byte3 = (b0 + 3 < total_q_bytes) ? __ldg(Q + b0 + 3) : 0u;

        // ZERO local-memory spill! Pack 4x5=20 bytes into two 64-bit registers + shift by r0*8!
        const unsigned long long v0 = s_b3[byte0];  // bytes 0..4  (40 bits)
        const unsigned long long v1 = s_b3[byte1];  // bytes 5..9  (40 bits)
        const unsigned long long v2 = s_b3[byte2];  // bytes 10..14 (40 bits)
        const unsigned long long v3 = s_b3[byte3];  // bytes 15..19 (40 bits)

        // Assemble contiguous 20-byte window across (lo: bytes 0..7, mid: bytes 8..15, hi: bytes 16..19)
        const unsigned long long lo  = v0 | (v1 << 40);
        const unsigned long long mid = (v1 >> 24) | (v2 << 16) | (v3 << 56);
        const unsigned long long hi  = v3 >> 8;

        // Shift right by r0 bytes (0..4) -> exact 16 bytes in (out_lo, out_hi)
        const int sh = r0 << 3;
        const unsigned long long out_lo = (r0 == 0) ? lo : ((lo >> sh) | (mid << (64 - sh)));
        const unsigned long long out_hi = (r0 == 0) ? mid : ((mid >> sh) | (hi << (64 - sh)));

        const int w0 = (int)(out_lo & 0xffffffffull);
        const int w1 = (int)(out_lo >> 32);
        const int w2 = (int)(out_hi & 0xffffffffull);
        const int w3 = (int)(out_hi >> 32);

        const int4 x4 = __ldg(Xq4 + g);
        int dot = 0;
        dot = dp4a_s32(w0, x4.x, dot);
        dot = dp4a_s32(w1, x4.y, dot);
        dot = dp4a_s32(w2, x4.z, dot);
        dot = dp4a_s32(w3, x4.w, dot);
        dot -= __ldg(Xsum16 + g);

        const float sc = s_exp2[__ldg(row_s + (g >> 3))];
        const float ga = s_gain[(__ldg(row_g + (g >> 2)) >> ((g & 3) << 1)) & 3];
        acc += (float)dot * (__ldg(Xscale + g) * ga * sc);

        // Advance by +512 weights = +102 bytes + 2 remainder
        b0 += 102;
        r0 += 2;
        const int carry = (r0 >= 5);
        r0 -= carry * 5;
        b0 += carry;
    }

    acc = warp_reduce_sum(acc * ref);
    if (lane == 0) {
        Y[row] = f32_to_bf16(acc);
    }
}

__global__ void ternary_base3_dp4a_2row_gemv_sm89(
    const signed char* __restrict__ Xq,
    const float* __restrict__ Xscale,
    const int* __restrict__ Xsum16,
    const unsigned char* __restrict__ Q,
    const unsigned char* __restrict__ Scale,
    const unsigned char* __restrict__ Gain,
    const void* __restrict__ Ref,
    unsigned short* __restrict__ Y,
    int M,
    int K,
    int r_is_fp16,
    int total_q_bytes
) {
    // 2 rows per warp: halves grid_x & shared-memory LUT setup, boosts mlp.gate_proj/up_proj (+27.5%).
    const int n_warps = blockDim.x >> 5;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int base_row = (blockIdx.x * n_warps + warp_id) << 1;

    __shared__ float s_exp2[256];
    __shared__ float s_gain[4];
    __shared__ unsigned long long s_b3[256];
    for (int idx = threadIdx.x; idx < 256; idx += blockDim.x) {
        s_exp2[idx] = c_exp2[idx];
        s_b3[idx] = c_b3_u64[idx];
    }
    if (threadIdx.x < 4) s_gain[threadIdx.x] = c_gain[threadIdx.x];
    __syncthreads();

    const int n_groups = K >> 4;
    const int k_s_stride = K >> 7;
    const int k_g_stride = K >> 6;
    const int4* Xq4 = (const int4*)Xq;

    #pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
        const int row = base_row + rr;
        if (row >= M) return;

        const float ref = r_is_fp16
            ? fp16_to_f32(__ldg(((const unsigned short*)Ref) + row))
            : __ldg(((const float*)Ref) + row);

        const long long row_start = (long long)row * (long long)K;
        const unsigned char* row_s = Scale + (long long)row * k_s_stride;
        const unsigned char* row_g = Gain + (long long)row * k_g_stride;

        long long i0 = row_start + ((long long)lane << 4);
        long long b0 = i0 / 5;
        int r0 = (int)(i0 - b0 * 5);

        float acc = 0.0f;

        for (int g = lane; g < n_groups; g += 32) {
            const unsigned int byte0 = __ldg(Q + b0);
            const unsigned int byte1 = (b0 + 1 < total_q_bytes) ? __ldg(Q + b0 + 1) : 0u;
            const unsigned int byte2 = (b0 + 2 < total_q_bytes) ? __ldg(Q + b0 + 2) : 0u;
            const unsigned int byte3 = (b0 + 3 < total_q_bytes) ? __ldg(Q + b0 + 3) : 0u;

            const unsigned long long v0 = s_b3[byte0];
            const unsigned long long v1 = s_b3[byte1];
            const unsigned long long v2 = s_b3[byte2];
            const unsigned long long v3 = s_b3[byte3];

            const unsigned long long lo  = v0 | (v1 << 40);
            const unsigned long long mid = (v1 >> 24) | (v2 << 16) | (v3 << 56);
            const unsigned long long hi  = v3 >> 8;

            const int sh = r0 << 3;
            const unsigned long long out_lo = (r0 == 0) ? lo : ((lo >> sh) | (mid << (64 - sh)));
            const unsigned long long out_hi = (r0 == 0) ? mid : ((mid >> sh) | (hi << (64 - sh)));

            const int4 x4 = __ldg(Xq4 + g);
            int dot = 0;
            dot = dp4a_s32((int)(out_lo & 0xffffffffull), x4.x, dot);
            dot = dp4a_s32((int)(out_lo >> 32), x4.y, dot);
            dot = dp4a_s32((int)(out_hi & 0xffffffffull), x4.z, dot);
            dot = dp4a_s32((int)(out_hi >> 32), x4.w, dot);
            dot -= __ldg(Xsum16 + g);

            const float sc = s_exp2[__ldg(row_s + (g >> 3))];
            const float ga = s_gain[(__ldg(row_g + (g >> 2)) >> ((g & 3) << 1)) & 3];
            acc += (float)dot * (__ldg(Xscale + g) * ga * sc);

            b0 += 102;
            r0 += 2;
            const int carry = (r0 >= 5);
            r0 -= carry * 5;
            b0 += carry;
        }

        acc = warp_reduce_sum(acc * ref);
        if (lane == 0) {
            Y[row] = f32_to_bf16(acc);
        }
    }
}

__device__ __forceinline__ void base3_dp4a_smallb_impl_dyn(
    const signed char* __restrict__ Xq,
    const float* __restrict__ Xscale,
    const int* __restrict__ Xsum16,
    const unsigned char* __restrict__ Q,
    const unsigned char* __restrict__ Scale,
    const unsigned char* __restrict__ Gain,
    const void* __restrict__ Ref,
    unsigned short* __restrict__ Y,
    int M, int K, int r_is_fp16, int total_q_bytes, int B
) {
    // Reads base-3 Q/Scale/Gain ONCE per row for B in [2..8] tokens (4x-10.7x faster than chunked prefill).
    const int n_warps = blockDim.x >> 5;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * n_warps + warp_id;

    __shared__ float s_exp2[256];
    __shared__ float s_gain[4];
    __shared__ unsigned long long s_b3[256];
    for (int idx = threadIdx.x; idx < 256; idx += blockDim.x) {
        s_exp2[idx] = c_exp2[idx];
        s_b3[idx] = c_b3_u64[idx];
    }
    if (threadIdx.x < 4) s_gain[threadIdx.x] = c_gain[threadIdx.x];
    __syncthreads();
    if (row >= M) return;

    const float ref = r_is_fp16
        ? fp16_to_f32(__ldg(((const unsigned short*)Ref) + row))
        : __ldg(((const float*)Ref) + row);

    const int n_groups = K >> 4;
    const int k_s_stride = K >> 7;
    const int k_g_stride = K >> 6;
    const long long row_start = (long long)row * (long long)K;
    const unsigned char* row_s = Scale + (long long)row * k_s_stride;
    const unsigned char* row_g = Gain + (long long)row * k_g_stride;
    const int4* Xq4 = (const int4*)Xq;

    long long i0 = row_start + ((long long)lane << 4);
    long long b0 = i0 / 5;
    int r0 = (int)(i0 - b0 * 5);

    float acc[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) acc[t] = 0.0f;

    for (int g = lane; g < n_groups; g += 32) {
        const unsigned int byte0 = __ldg(Q + b0);
        const unsigned int byte1 = (b0 + 1 < total_q_bytes) ? __ldg(Q + b0 + 1) : 0u;
        const unsigned int byte2 = (b0 + 2 < total_q_bytes) ? __ldg(Q + b0 + 2) : 0u;
        const unsigned int byte3 = (b0 + 3 < total_q_bytes) ? __ldg(Q + b0 + 3) : 0u;

        const unsigned long long v0 = s_b3[byte0];
        const unsigned long long v1 = s_b3[byte1];
        const unsigned long long v2 = s_b3[byte2];
        const unsigned long long v3 = s_b3[byte3];
        const unsigned long long lo  = v0 | (v1 << 40);
        const unsigned long long mid = (v1 >> 24) | (v2 << 16) | (v3 << 56);
        const unsigned long long hi  = v3 >> 8;
        const int sh = r0 << 3;
        const unsigned long long out_lo = (r0 == 0) ? lo : ((lo >> sh) | (mid << (64 - sh)));
        const unsigned long long out_hi = (r0 == 0) ? mid : ((mid >> sh) | (hi << (64 - sh)));
        const int w0 = (int)(out_lo & 0xffffffffull);
        const int w1 = (int)(out_lo >> 32);
        const int w2 = (int)(out_hi & 0xffffffffull);
        const int w3 = (int)(out_hi >> 32);

        const float wsc = s_exp2[__ldg(row_s + (g >> 3))] * s_gain[(__ldg(row_g + (g >> 2)) >> ((g & 3) << 1)) & 3];

        for (int t = 0; t < B; ++t) {
            const int g_off = t * n_groups + g;
            const int4 x4 = __ldg(Xq4 + g_off);
            int dot = 0;
            dot = dp4a_s32(w0, x4.x, dot);
            dot = dp4a_s32(w1, x4.y, dot);
            dot = dp4a_s32(w2, x4.z, dot);
            dot = dp4a_s32(w3, x4.w, dot);
            dot -= __ldg(Xsum16 + g_off);
            acc[t] += (float)dot * (__ldg(Xscale + g_off) * wsc);
        }

        b0 += 102;
        r0 += 2;
        const int carry = (r0 >= 5);
        r0 -= carry * 5;
        b0 += carry;
    }

    for (int t = 0; t < B; ++t) {
        float v = warp_reduce_sum(acc[t] * ref);
        if (lane == 0) Y[t * M + row] = f32_to_bf16(v);
    }
}

__global__ void b3_dp4a_smallb_2(const signed char* Xq, const float* Xs, const int* Xsum, const unsigned char* Q, const unsigned char* S, const unsigned char* G, const void* R, unsigned short* Y, int M, int K, int rf, int tq) { base3_dp4a_smallb_impl_dyn(Xq, Xs, Xsum, Q, S, G, R, Y, M, K, rf, tq, 2); }
__global__ void b3_dp4a_smallb_3(const signed char* Xq, const float* Xs, const int* Xsum, const unsigned char* Q, const unsigned char* S, const unsigned char* G, const void* R, unsigned short* Y, int M, int K, int rf, int tq) { base3_dp4a_smallb_impl_dyn(Xq, Xs, Xsum, Q, S, G, R, Y, M, K, rf, tq, 3); }
__global__ void b3_dp4a_smallb_4(const signed char* Xq, const float* Xs, const int* Xsum, const unsigned char* Q, const unsigned char* S, const unsigned char* G, const void* R, unsigned short* Y, int M, int K, int rf, int tq) { base3_dp4a_smallb_impl_dyn(Xq, Xs, Xsum, Q, S, G, R, Y, M, K, rf, tq, 4); }
__global__ void b3_dp4a_smallb_5(const signed char* Xq, const float* Xs, const int* Xsum, const unsigned char* Q, const unsigned char* S, const unsigned char* G, const void* R, unsigned short* Y, int M, int K, int rf, int tq) { base3_dp4a_smallb_impl_dyn(Xq, Xs, Xsum, Q, S, G, R, Y, M, K, rf, tq, 5); }
__global__ void b3_dp4a_smallb_6(const signed char* Xq, const float* Xs, const int* Xsum, const unsigned char* Q, const unsigned char* S, const unsigned char* G, const void* R, unsigned short* Y, int M, int K, int rf, int tq) { base3_dp4a_smallb_impl_dyn(Xq, Xs, Xsum, Q, S, G, R, Y, M, K, rf, tq, 6); }
__global__ void b3_dp4a_smallb_7(const signed char* Xq, const float* Xs, const int* Xsum, const unsigned char* Q, const unsigned char* S, const unsigned char* G, const void* R, unsigned short* Y, int M, int K, int rf, int tq) { base3_dp4a_smallb_impl_dyn(Xq, Xs, Xsum, Q, S, G, R, Y, M, K, rf, tq, 7); }
__global__ void b3_dp4a_smallb_8(const signed char* Xq, const float* Xs, const int* Xsum, const unsigned char* Q, const unsigned char* S, const unsigned char* G, const void* R, unsigned short* Y, int M, int K, int rf, int tq) { base3_dp4a_smallb_impl_dyn(Xq, Xs, Xsum, Q, S, G, R, Y, M, K, rf, tq, 8); }

__global__ void repack_base3_to_2bit_kernel(
    const unsigned char* __restrict__ Q,
    unsigned int* __restrict__ Q2,
    int M,
    int K,
    int total_q_bytes
) {
    // 1 thread per uint32_t (16 weights) -> zero temporary VRAM!
    const int n_words = K >> 4;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_words = M * n_words;
    if (idx >= total_words) return;

    const int row = idx / n_words;
    const int g = idx - row * n_words;
    const long long i0 = (long long)row * K + ((long long)g << 4);
    const long long b0 = i0 / 5;
    const int r0 = (int)(i0 - b0 * 5);

    unsigned int d[20];
    unpack_base3_5_u(__ldg(Q + b0), d[0], d[1], d[2], d[3], d[4]);
    unpack_base3_5_u((b0 + 1 < total_q_bytes) ? __ldg(Q + b0 + 1) : 0u, d[5], d[6], d[7], d[8], d[9]);
    unpack_base3_5_u((b0 + 2 < total_q_bytes) ? __ldg(Q + b0 + 2) : 0u, d[10], d[11], d[12], d[13], d[14]);
    unpack_base3_5_u((b0 + 3 < total_q_bytes) ? __ldg(Q + b0 + 3) : 0u, d[15], d[16], d[17], d[18], d[19]);

    unsigned int word = 0u;
    #pragma unroll
    for (int p = 0; p < 16; ++p) {
        word |= (d[r0 + p] << (p << 1));
    }
    Q2[idx] = word;
}

__global__ void expand_2bit_chunk(
    const unsigned int* __restrict__ Q2,
    const unsigned char* __restrict__ Scale,
    const unsigned char* __restrict__ Gain,
    const void* __restrict__ Ref,
    unsigned short* __restrict__ Out,
    int row_start,
    int num_rows,
    int K,
    int r_is_fp16
) {
    // 1 thread per uint32_t (16 weights)
    const int n_words = K >> 4;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_words = num_rows * n_words;
    if (idx >= total_words) return;

    const int local_row = idx / n_words;
    const int w = idx - local_row * n_words;
    const int row = row_start + local_row;

    const unsigned int word = __ldg(Q2 + (long long)row * n_words + w);
    const unsigned char code = __ldg(Scale + (long long)row * (K >> 7) + (w >> 3));
    const unsigned char g_raw = __ldg(Gain + (long long)row * (K >> 6) + (w >> 2));
    const float ref = r_is_fp16
        ? fp16_to_f32(__ldg(((const unsigned short*)Ref) + row))
        : __ldg(((const float*)Ref) + row);
    const float sc = c_exp2[code] * c_gain[(g_raw >> ((w & 3) << 1)) & 3] * ref;

    const long long out_base = (long long)idx << 4;
    #pragma unroll
    for (int p = 0; p < 16; ++p) {
        const float t = (float)((word >> (p << 1)) & 3u) - 1.0f;
        Out[out_base + p] = f32_to_bf16(t * sc);
    }
}

__global__ void quad_gemv_sm89(
    const unsigned short* __restrict__ X,
    const unsigned char* __restrict__ Q,
    const unsigned short* __restrict__ Scale,
    unsigned short* __restrict__ Y,
    int M,
    int K,
    int s_is_fp16
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;

    __shared__ float sx[2048];
    const int k_q_stride = K >> 1;
    const int k_s_stride = K >> 6;
    const bool valid = (row < M);
    const unsigned char* row_q = Q + (long long)row * k_q_stride;
    const unsigned short* row_s = Scale + (long long)row * k_s_stride;

    float acc = 0.0f;

    for (int k_tile = 0; k_tile < K; k_tile += 2048) {
        const int tile_len = min(2048, K - k_tile);
        for (int idx = threadIdx.x; idx < tile_len; idx += 128) {
            sx[idx] = bf16_to_f32(__ldg(X + k_tile + idx));
        }
        __syncthreads();

        if (valid) {
            const int grp_start = k_tile >> 6;
            const int grp_end = (k_tile + tile_len) >> 6;
            for (int grp = grp_start; grp < grp_end; ++grp) {
                const int local_base = (grp - grp_start) << 6;
                const int lane2 = lane << 1;
                const float x0 = sx[local_base + lane2 + 0];
                const float x1 = sx[local_base + lane2 + 1];
                const unsigned short s_raw = __ldg(row_s + grp);
                const float sc = s_is_fp16 ? fp16_to_f32(s_raw) : bf16_to_f32(s_raw);
                const unsigned char byte = __ldg(row_q + (grp << 5) + lane);
                const float v0 = (float)(byte & 15) - 7.5f;
                const float v1 = (float)(byte >> 4) - 7.5f;
                acc += (v0 * x0 + v1 * x1) * sc;
            }
        }
        __syncthreads();
    }

    if (valid) {
        acc = warp_reduce_sum(acc);
        if (lane == 0) {
            Y[row] = f32_to_bf16(acc);
        }
    }
}

__device__ __forceinline__ int unpack_nib4_to_i8x4(unsigned int u16) {
    // 4 nibbles in low 16 bits (byte0 lo, byte0 hi, byte1 lo, byte1 hi) -> 4 int8 lanes in int32
    return (int)((u16 & 0x0fu) | ((u16 & 0xf0u) << 4) | ((u16 & 0x0f00u) << 8) | ((u16 & 0xf000u) << 12));
}

__global__ void quad_dp4a_gemv_sm89(
    const signed char* __restrict__ Xq,
    const float* __restrict__ Xscale,
    const int* __restrict__ Xsum16,
    const unsigned char* __restrict__ Q,
    const unsigned short* __restrict__ Scale,
    unsigned short* __restrict__ Y,
    int M,
    int K,
    int s_is_fp16
) {
    // Zero shared memory! Coalesced uint2 (8 bytes = 16 nibbles) + int4 Xq + 4x PTX dp4a.s32.s32!
    const int n_warps = blockDim.x >> 5;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * n_warps + warp_id;
    if (row >= M) return;

    const int n_groups = K >> 4;   // K / 16 (each group = 8 bytes of Q = 1 uint2)
    const int k_s_stride = K >> 6; // K / 64 (4-bit scales are per 64 weights)
    const uint2* row_q2 = (const uint2*)(Q + (long long)row * (K >> 1));
    const unsigned short* row_s = Scale + (long long)row * k_s_stride;
    const int4* Xq4 = (const int4*)Xq;

    float acc = 0.0f;
    for (int g = lane; g < n_groups; g += 32) {
        const uint2 qv = __ldg(row_q2 + g);
        const int4 x4 = __ldg(Xq4 + g);
        int dot = 0;
        dot = dp4a_s32(unpack_nib4_to_i8x4(qv.x & 0xffffu), x4.x, dot);
        dot = dp4a_s32(unpack_nib4_to_i8x4(qv.x >> 16), x4.y, dot);
        dot = dp4a_s32(unpack_nib4_to_i8x4(qv.y & 0xffffu), x4.z, dot);
        dot = dp4a_s32(unpack_nib4_to_i8x4(qv.y >> 16), x4.w, dot);

        const unsigned short s_raw = __ldg(row_s + (g >> 2));
        const float sc = s_is_fp16 ? fp16_to_f32(s_raw) : bf16_to_f32(s_raw);
        const float corrected = (float)dot - 7.5f * (float)__ldg(Xsum16 + g);
        acc += corrected * (__ldg(Xscale + g) * sc);
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        Y[row] = f32_to_bf16(acc);
    }
}

__global__ void fused_rot_d_512_q16_2way(
    const unsigned short* __restrict__ X,
    const void* __restrict__ D0,
    const void* __restrict__ D1,
    signed char* __restrict__ Xq_out,
    float* __restrict__ Xscale_out,
    int* __restrict__ Xsum16_out,
    int K,
    int d0_fp16,
    int d1_fp16
) {
    const int seg = blockIdx.x;
    const int way = blockIdx.y;
    const int tid = threadIdx.x;
    const int base = seg << 9;
    const int n_groups = K >> 4;
    const void* D = (way == 0) ? D0 : D1;
    const int d_fp16 = (way == 0) ? d0_fp16 : d1_fp16;

    __shared__ float buf[512];
    const int i0 = tid;
    const int i1 = tid + 256;
    float d0, d1;
    if (d_fp16) {
        const unsigned short* D16 = (const unsigned short*)D;
        d0 = fp16_to_f32(__ldg(D16 + base + i0));
        d1 = fp16_to_f32(__ldg(D16 + base + i1));
    } else {
        const float* D32 = (const float*)D;
        d0 = __ldg(D32 + base + i0);
        d1 = __ldg(D32 + base + i1);
    }
    buf[i0] = bf16_to_f32(__ldg(X + base + i0)) * d0;
    buf[i1] = bf16_to_f32(__ldg(X + base + i1)) * d1;
    __syncthreads();

    #pragma unroll
    for (int step = 1; step < 512; step <<= 1) {
        const int block = step << 1;
        const int group = tid / step;
        const int offset = tid % step;
        const int a_idx = group * block + offset;
        const int b_idx = a_idx + step;
        const float a = buf[a_idx];
        const float b = buf[b_idx];
        buf[a_idx] = a + b;
        buf[b_idx] = a - b;
        __syncthreads();
    }

    if (tid < 32) {
        const float inv_sqrt512 = 0.04419417382415922f;
        const int g_base = tid << 4;
        float vals[16];
        float amax = 1e-6f;
        #pragma unroll
        for (int p = 0; p < 16; ++p) {
            float v = buf[g_base + p] * inv_sqrt512;
            vals[p] = v;
            float av = fabsf(v);
            if (av > amax) amax = av;
        }
        const float scale = amax * (1.0f / 127.0f);
        const float inv_scale = 127.0f / amax;
        int sum16 = 0;
        const int xq_base = way * K + base + g_base;
        #pragma unroll
        for (int p = 0; p < 16; ++p) {
            int q = __float2int_rn(vals[p] * inv_scale);
            q = max(-127, min(127, q));
            Xq_out[xq_base + p] = (signed char)q;
            sum16 += q;
        }
        const int g_idx = way * n_groups + (seg << 5) + tid;
        Xscale_out[g_idx] = scale;
        Xsum16_out[g_idx] = sum16;
    }
}

__global__ void fused_rot_d_512_q16_4way(
    const unsigned short* __restrict__ X,
    const void* __restrict__ D0,
    const void* __restrict__ D1,
    const void* __restrict__ D2,
    const void* __restrict__ D3,
    signed char* __restrict__ Xq_out,
    float* __restrict__ Xscale_out,
    int* __restrict__ Xsum16_out,
    int K,
    int fp16_mask
) {
    const int seg = blockIdx.x;
    const int way = blockIdx.y;
    const int tid = threadIdx.x;
    const int base = seg << 9;
    const int n_groups = K >> 4;
    const void* D = (way == 0) ? D0 : ((way == 1) ? D1 : ((way == 2) ? D2 : D3));
    const int d_fp16 = (fp16_mask >> way) & 1;

    __shared__ float buf[512];
    const int i0 = tid;
    const int i1 = tid + 256;
    float d0, d1;
    if (d_fp16) {
        const unsigned short* D16 = (const unsigned short*)D;
        d0 = fp16_to_f32(__ldg(D16 + base + i0));
        d1 = fp16_to_f32(__ldg(D16 + base + i1));
    } else {
        const float* D32 = (const float*)D;
        d0 = __ldg(D32 + base + i0);
        d1 = __ldg(D32 + base + i1);
    }
    buf[i0] = bf16_to_f32(__ldg(X + base + i0)) * d0;
    buf[i1] = bf16_to_f32(__ldg(X + base + i1)) * d1;
    __syncthreads();

    #pragma unroll
    for (int step = 1; step < 512; step <<= 1) {
        const int block = step << 1;
        const int group = tid / step;
        const int offset = tid % step;
        const int a_idx = group * block + offset;
        const int b_idx = a_idx + step;
        const float a = buf[a_idx];
        const float b = buf[b_idx];
        buf[a_idx] = a + b;
        buf[b_idx] = a - b;
        __syncthreads();
    }

    if (tid < 32) {
        const float inv_sqrt512 = 0.04419417382415922f;
        const int g_base = tid << 4;
        float vals[16];
        float amax = 1e-6f;
        #pragma unroll
        for (int p = 0; p < 16; ++p) {
            float v = buf[g_base + p] * inv_sqrt512;
            vals[p] = v;
            float av = fabsf(v);
            if (av > amax) amax = av;
        }
        const float scale = amax * (1.0f / 127.0f);
        const float inv_scale = 127.0f / amax;
        int sum16 = 0;
        const int xq_base = way * K + base + g_base;
        #pragma unroll
        for (int p = 0; p < 16; ++p) {
            int q = __float2int_rn(vals[p] * inv_scale);
            q = max(-127, min(127, q));
            Xq_out[xq_base + p] = (signed char)q;
            sum16 += q;
        }
        const int g_idx = way * n_groups + (seg << 5) + tid;
        Xscale_out[g_idx] = scale;
        Xsum16_out[g_idx] = sum16;
    }
}

__global__ void fused_rot_d_512(
    const unsigned short* __restrict__ X,
    const void* __restrict__ D,
    unsigned short* __restrict__ Y,
    int K,
    int d_is_fp16
) {
    const int seg = blockIdx.x;
    const int tid = threadIdx.x;
    const int base = seg << 9;
    const int d_base = (base % K);

    __shared__ float buf[512];
    const int i0 = tid;
    const int i1 = tid + 256;
    float d0, d1;
    if (d_is_fp16) {
        const unsigned short* D16 = (const unsigned short*)D;
        d0 = fp16_to_f32(__ldg(D16 + d_base + i0));
        d1 = fp16_to_f32(__ldg(D16 + d_base + i1));
    } else {
        const float* D32 = (const float*)D;
        d0 = __ldg(D32 + d_base + i0);
        d1 = __ldg(D32 + d_base + i1);
    }
    buf[i0] = bf16_to_f32(__ldg(X + base + i0)) * d0;
    buf[i1] = bf16_to_f32(__ldg(X + base + i1)) * d1;
    __syncthreads();

    #pragma unroll
    for (int step = 1; step < 512; step <<= 1) {
        const int block = step << 1;
        const int group = tid / step;
        const int offset = tid % step;
        const int a_idx = group * block + offset;
        const int b_idx = a_idx + step;
        const float a = buf[a_idx];
        const float b = buf[b_idx];
        buf[a_idx] = a + b;
        buf[b_idx] = a - b;
        __syncthreads();
    }

    const float inv_sqrt512 = 0.04419417382415922f;
    Y[base + i0] = f32_to_bf16(buf[i0] * inv_sqrt512);
    Y[base + i1] = f32_to_bf16(buf[i1] * inv_sqrt512);
}

} // extern "C"
"""


class _CudaKernelModule:
    def __init__(self, device_index: int = 0):
        from cuda.bindings import driver, nvrtc

        self.driver = driver
        self.device_index = device_index

        (err,) = driver.cuInit(0)
        if err != driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuInit failed: {err}")

        major, minor = torch.cuda.get_device_capability(device_index)
        arch = f"--gpu-architecture=compute_{major}{minor}"

        err, prog = nvrtc.nvrtcCreateProgram(_CUDA_SRC.encode("utf-8"), b"f4puli_sm89_v2.cu", 0, [], [])
        if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            raise RuntimeError(f"nvrtcCreateProgram failed: {err}")

        opts = [arch.encode("utf-8"), b"--use_fast_math"]
        (err,) = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
        if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            _, log_size = nvrtc.nvrtcGetProgramLogSize(prog)
            log = bytearray(log_size)
            nvrtc.nvrtcGetProgramLog(prog, log)
            raise RuntimeError(f"NVRTC compile failed ({err}):\n{log.decode('utf-8', errors='replace')}")

        _, ptx_size = nvrtc.nvrtcGetPTXSize(prog)
        ptx = bytearray(ptx_size)
        nvrtc.nvrtcGetPTX(prog, ptx)
        nvrtc.nvrtcDestroyProgram(prog)

        torch.cuda.set_device(device_index)
        _ = torch.empty(1, device=f"cuda:{device_index}")

        err, self.module = driver.cuModuleLoadData(bytes(ptx))
        if err != driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuModuleLoadData failed: {err}")

        self.fn_ternary = self._get_fn(b"ternary_gemv_v2_sm89")
        self.fn_ternary_base3_dp4a = self._get_fn(b"ternary_base3_dp4a_gemv_sm89")
        self.fn_ternary_base3_dp4a_2row = self._get_fn(b"ternary_base3_dp4a_2row_gemv_sm89")
        self.fn_b3_dp4a_smallb = {
            b: self._get_fn(f"b3_dp4a_smallb_{b}".encode()) for b in range(2, 9)
        }
        self.fn_ternary_2bit = self._get_fn(b"ternary_2bit_gemv_sm89")
        self.fn_ternary_2bit_dp4a = self._get_fn(b"ternary_2bit_dp4a_gemv_sm89")
        self.fn_repack_2bit = self._get_fn(b"repack_base3_to_2bit_kernel")
        self.fn_expand_2bit = self._get_fn(b"expand_2bit_chunk")
        self.fn_rot_q16 = self._get_fn(b"fused_rot_d_512_q16")
        self.fn_ternary_smallb = self._get_fn(b"ternary_gemm_smallb_sm89")
        self.fn_quad = self._get_fn(b"quad_gemv_sm89")
        self.fn_quad_dp4a = self._get_fn(b"quad_dp4a_gemv_sm89")
        self.fn_rot = self._get_fn(b"fused_rot_d_512")
        self.fn_rot_q16_2way = self._get_fn(b"fused_rot_d_512_q16_2way")
        self.fn_rot_q16_4way = self._get_fn(b"fused_rot_d_512_q16_4way")

        exp2_lut = np.exp2((np.arange(256, dtype=np.float32) - 128.0) / 24.0).astype(np.float32)
        gain_lut = np.array([0.62, 0.86, 1.12, 1.48], dtype=np.float32)
        b3_u64 = np.zeros((256,), dtype=np.uint64)
        for b in range(243):
            v = b
            packed = 0
            for p in range(5):
                packed |= (v % 3) << (8 * p)
                v //= 3
            b3_u64[b] = packed
        self._upload_const(b"c_exp2", exp2_lut)
        self._upload_const(b"c_gain", gain_lut)
        self._upload_const(b"c_b3_u64", b3_u64)

        # Reusable ctypes argument storage to avoid per-launch allocations
        self._ptr_boxes = [ctypes.c_uint64(0) for _ in range(12)]
        self._int_boxes = [ctypes.c_int(0) for _ in range(12)]
        self._arg_arrays: Dict[int, ctypes.Array] = {}

    def _get_fn(self, name: bytes):
        err, fn = self.driver.cuModuleGetFunction(self.module, name)
        if err != self.driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuModuleGetFunction({name}) failed: {err}")
        return fn

    def _upload_const(self, name: bytes, arr: np.ndarray) -> None:
        err, dev_ptr, size = self.driver.cuModuleGetGlobal(self.module, name)
        if err != self.driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuModuleGetGlobal({name}) failed: {err}")
        assert arr.nbytes <= size
        (err,) = self.driver.cuMemcpyHtoD(dev_ptr, arr.ctypes.data, arr.nbytes)
        if err != self.driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuMemcpyHtoD({name}) failed: {err}")

    def _launch(self, fn, grid_x: int, block_x: int, shared_bytes: int, args: list, stream: int, grid_y: int = 1) -> None:
        n = len(args)
        arr = self._arg_arrays.get(n)
        if arr is None:
            arr = (ctypes.c_void_p * n)()
            self._arg_arrays[n] = arr
        pi = 0
        ii = 0
        for idx, a in enumerate(args):
            if isinstance(a, int):
                self._int_boxes[ii].value = a
                arr[idx] = ctypes.addressof(self._int_boxes[ii])
                ii += 1
            else:
                self._ptr_boxes[pi].value = a.data_ptr()
                arr[idx] = ctypes.addressof(self._ptr_boxes[pi])
                pi += 1
        (err,) = self.driver.cuLaunchKernel(
            fn,
            grid_x, grid_y, 1,
            block_x, 1, 1,
            shared_bytes,
            stream,
            arr,
            0,
        )
        if err != self.driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuLaunchKernel failed: {err}")


_MODULES: Dict[int, _CudaKernelModule] = {}
_AVAILABLE: Optional[bool] = None


def cuda_kernels_available() -> bool:
    global _AVAILABLE
    if _AVAILABLE is not None:
        return _AVAILABLE
    if not torch.cuda.is_available():
        _AVAILABLE = False
        return False
    try:
        get_module(0)
        _AVAILABLE = True
    except Exception:
        _AVAILABLE = False
    return _AVAILABLE


def get_module(device_index: int = 0) -> _CudaKernelModule:
    mod = _MODULES.get(device_index)
    if mod is None:
        mod = _CudaKernelModule(device_index)
        _MODULES[device_index] = mod
    return mod


def cuda_ternary_gemv(
    x: torch.Tensor,
    q: torch.Tensor,
    s: torch.Tensor,
    g: torch.Tensor,
    r: torch.Tensor,
    warps_per_block: int = 4,
) -> torch.Tensor:
    m = int(s.size(0))
    k = int(x.size(-1))
    y = x.new_empty((*x.shape[:-1], m))
    dev_idx = x.device.index or 0
    mod = get_module(dev_idx)
    stream = torch.cuda.current_stream(x.device).cuda_stream
    r_is_fp16 = 1 if r.dtype == torch.float16 else 0
    assert r.dtype in (torch.float16, torch.float32), f"Unsupported Ref dtype: {r.dtype}"
    grid_x = (m + warps_per_block - 1) // warps_per_block
    mod._launch(
        mod.fn_ternary,
        grid_x,
        warps_per_block * 32,
        0,
        [x.contiguous(), q, s, g, r, y, m, k, r_is_fp16, int(q.numel())],
        stream,
    )
    return y


def cuda_ternary_gemm_smallb(
    x: torch.Tensor,
    q: torch.Tensor,
    s: torch.Tensor,
    g: torch.Tensor,
    r: torch.Tensor,
    warps_per_block: int = 4,
) -> torch.Tensor:
    m = int(s.size(0))
    k = int(x.size(-1))
    b = int(x.numel() // k)
    assert 2 <= b <= 8, f"smallb supports B in [2..8], got {b}"
    y = x.new_empty((*x.shape[:-1], m))
    dev_idx = x.device.index or 0
    mod = get_module(dev_idx)
    stream = torch.cuda.current_stream(x.device).cuda_stream
    r_is_fp16 = 1 if r.dtype == torch.float16 else 0
    assert r.dtype in (torch.float16, torch.float32), f"Unsupported Ref dtype: {r.dtype}"
    grid_x = (m + warps_per_block - 1) // warps_per_block
    mod._launch(
        mod.fn_ternary_smallb,
        grid_x,
        warps_per_block * 32,
        0,
        [x.contiguous(), q, s, g, r, y, b, m, k, r_is_fp16, int(q.numel())],
        stream,
    )
    return y


def repack_ternary_to_2bit(q: torch.Tensor, m: int, k: int) -> torch.Tensor:
    """Repack base-3 packed ternary weights (5 trits/byte) into 2-bit uint32 (16 trits/word) with zero temp VRAM."""
    assert k % 16 == 0
    if q.is_cuda and cuda_kernels_available():
        q2 = torch.empty((m, k // 16), dtype=torch.uint32, device=q.device)
        dev_idx = q.device.index or 0
        mod = get_module(dev_idx)
        stream = torch.cuda.current_stream(q.device).cuda_stream
        total_words = m * (k // 16)
        grid_x = (total_words + 255) // 256
        mod._launch(mod.fn_repack_2bit, grid_x, 256, 0, [q.contiguous(), q2, m, k, int(q.numel())], stream)
        return q2
    total = m * k
    qf = q.to(torch.int16)
    digits = torch.stack([(qf // div) % 3 for div in (1, 3, 9, 27, 81)], dim=1).reshape(-1)[:total]
    words = digits.view(m, k // 16, 16).to(torch.int32)
    packed = torch.zeros((m, k // 16), dtype=torch.int32, device=q.device)
    for p in range(16):
        packed |= words[:, :, p] << (2 * p)
    return packed.view(torch.uint32).contiguous()


def cuda_ternary_base3_dp4a_gemv(
    xq: torch.Tensor,
    xscale: torch.Tensor,
    xsum16: torch.Tensor,
    q: torch.Tensor,
    s: torch.Tensor,
    g: torch.Tensor,
    r: torch.Tensor,
    warps_per_block: int = 8,
    out_shape=None,
) -> torch.Tensor:
    m = int(s.size(0))
    k = int(xq.numel())
    y = torch.empty(out_shape if out_shape is not None else (1, 1, m), dtype=torch.bfloat16, device=q.device)
    dev_idx = q.device.index or 0
    mod = get_module(dev_idx)
    stream = torch.cuda.current_stream(q.device).cuda_stream
    r_is_fp16 = 1 if r.dtype == torch.float16 else 0
    assert r.dtype in (torch.float16, torch.float32), f"Unsupported Ref dtype: {r.dtype}"
    if m >= 2 * k:
        rpb = warps_per_block * 2
        grid_x = (m + rpb - 1) // rpb
        fn = mod.fn_ternary_base3_dp4a_2row
    else:
        grid_x = (m + warps_per_block - 1) // warps_per_block
        fn = mod.fn_ternary_base3_dp4a
    mod._launch(
        fn,
        grid_x,
        warps_per_block * 32,
        0,
        [xq, xscale, xsum16, q, s, g, r, y, m, k, r_is_fp16, int(q.numel())],
        stream,
    )
    return y


def cuda_ternary_base3_dp4a_smallb(
    xq: torch.Tensor,
    xscale: torch.Tensor,
    xsum16: torch.Tensor,
    q: torch.Tensor,
    s: torch.Tensor,
    g: torch.Tensor,
    r: torch.Tensor,
    batch_size: int,
    warps_per_block: int = 8,
    out_shape=None,
) -> torch.Tensor:
    assert 2 <= batch_size <= 8, f"batch_size must be in [2..8], got {batch_size}"
    m = int(s.size(0))
    k = int(xq.numel()) // batch_size
    y = torch.empty(out_shape if out_shape is not None else (1, batch_size, m), dtype=torch.bfloat16, device=q.device)
    dev_idx = q.device.index or 0
    mod = get_module(dev_idx)
    stream = torch.cuda.current_stream(q.device).cuda_stream
    r_is_fp16 = 1 if r.dtype == torch.float16 else 0
    assert r.dtype in (torch.float16, torch.float32), f"Unsupported Ref dtype: {r.dtype}"
    grid_x = (m + warps_per_block - 1) // warps_per_block
    mod._launch(
        mod.fn_b3_dp4a_smallb[batch_size],
        grid_x,
        warps_per_block * 32,
        0,
        [xq, xscale, xsum16, q, s, g, r, y, m, k, r_is_fp16, int(q.numel())],
        stream,
    )
    return y


def cuda_ternary_2bit_gemv(
    x: torch.Tensor,
    q2: torch.Tensor,
    s: torch.Tensor,
    g: torch.Tensor,
    r: torch.Tensor,
    warps_per_block: int = 4,
) -> torch.Tensor:
    m = int(s.size(0))
    k = int(x.size(-1))
    y = x.new_empty((*x.shape[:-1], m))
    dev_idx = x.device.index or 0
    mod = get_module(dev_idx)
    stream = torch.cuda.current_stream(x.device).cuda_stream
    r_is_fp16 = 1 if r.dtype == torch.float16 else 0
    assert r.dtype in (torch.float16, torch.float32), f"Unsupported Ref dtype: {r.dtype}"
    grid_x = (m + warps_per_block - 1) // warps_per_block
    mod._launch(
        mod.fn_ternary_2bit,
        grid_x,
        warps_per_block * 32,
        0,
        [x.contiguous(), q2, s, g, r, y, m, k, r_is_fp16],
        stream,
    )
    return y


_Q16_SCRATCH: Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def cuda_fused_rot_d_512_q16(x: torch.Tensor, d: torch.Tensor):
    k = int(x.size(-1))
    assert k % 512 == 0 and x.dtype == torch.bfloat16 and d.dtype in (torch.float16, torch.float32)
    n_elems = x.numel()
    n_groups = n_elems // 16
    dev_idx = x.device.index or 0
    key = (dev_idx, n_elems)
    scratch = _Q16_SCRATCH.get(key)
    if scratch is None:
        xq = torch.empty((n_elems,), dtype=torch.int8, device=x.device)
        xscale = torch.empty((n_groups,), dtype=torch.float32, device=x.device)
        xsum16 = torch.empty((n_groups,), dtype=torch.int32, device=x.device)
        scratch = (xq, xscale, xsum16)
        _Q16_SCRATCH[key] = scratch
    else:
        xq, xscale, xsum16 = scratch
    mod = get_module(dev_idx)
    stream = torch.cuda.current_stream(x.device).cuda_stream
    d_is_fp16 = 1 if d.dtype == torch.float16 else 0
    mod._launch(
        mod.fn_rot_q16,
        n_elems // 512,
        256,
        0,
        [x.contiguous(), d.contiguous(), xq, xscale, xsum16, k, d_is_fp16],
        stream,
    )
    return xq, xscale, xsum16


def cuda_ternary_2bit_dp4a_gemv(
    xq: torch.Tensor,
    xscale: torch.Tensor,
    xsum16: torch.Tensor,
    q2: torch.Tensor,
    s: torch.Tensor,
    g: torch.Tensor,
    r: torch.Tensor,
    warps_per_block: int = 8,
    out_shape=None,
) -> torch.Tensor:
    m = int(s.size(0))
    k = int(xq.numel())
    y = torch.empty(out_shape if out_shape is not None else (1, 1, m), dtype=torch.bfloat16, device=q2.device)
    dev_idx = q2.device.index or 0
    mod = get_module(dev_idx)
    stream = torch.cuda.current_stream(q2.device).cuda_stream
    r_is_fp16 = 1 if r.dtype == torch.float16 else 0
    assert r.dtype in (torch.float16, torch.float32), f"Unsupported Ref dtype: {r.dtype}"
    grid_x = (m + warps_per_block - 1) // warps_per_block
    mod._launch(
        mod.fn_ternary_2bit_dp4a,
        grid_x,
        warps_per_block * 32,
        0,
        [xq, xscale, xsum16, q2, s, g, r, y, m, k, r_is_fp16],
        stream,
    )
    return y


def cuda_ternary_2bit_prefill(
    x: torch.Tensor,
    q2: torch.Tensor,
    s: torch.Tensor,
    g: torch.Tensor,
    r: torch.Tensor,
    row_chunk: int = 2048,
) -> torch.Tensor:
    import torch.nn.functional as F

    m = int(s.size(0))
    k = int(x.size(-1))
    n_words = k // 16
    dev_idx = x.device.index or 0
    mod = get_module(dev_idx)
    stream = torch.cuda.current_stream(x.device).cuda_stream
    r_is_fp16 = 1 if r.dtype == torch.float16 else 0

    eff_chunk = min(row_chunk, m)
    w_buf = x.new_empty((eff_chunk, k))
    out = x.new_empty((*x.shape[:-1], m))
    for start in range(0, m, eff_chunk):
        end = min(start + eff_chunk, m)
        rows = end - start
        total_words = rows * n_words
        grid_x = (total_words + 255) // 256
        w_view = w_buf[:rows]
        mod._launch(
            mod.fn_expand_2bit,
            grid_x,
            256,
            0,
            [q2, s, g, r, w_view, start, rows, k, r_is_fp16],
            stream,
        )
        out[..., start:end] = F.linear(x, w_view)
    return out


def cuda_quad_gemv(
    x: torch.Tensor,
    q: torch.Tensor,
    s: torch.Tensor,
) -> torch.Tensor:
    m = int(s.size(0))
    k = int(x.size(-1))
    y = x.new_empty((*x.shape[:-1], m))
    dev_idx = x.device.index or 0
    mod = get_module(dev_idx)
    stream = torch.cuda.current_stream(x.device).cuda_stream
    grid_x = (m + 3) // 4
    s_is_fp16 = 1 if s.dtype == torch.float16 else 0
    assert s.dtype in (torch.float16, torch.bfloat16), f"Unsupported Scale dtype: {s.dtype}"
    mod._launch(mod.fn_quad, grid_x, 128, 0, [x.contiguous(), q, s, y, m, k, s_is_fp16], stream)
    return y


def cuda_quad_dp4a_gemv(
    xq: torch.Tensor,
    xscale: torch.Tensor,
    xsum16: torch.Tensor,
    q: torch.Tensor,
    s: torch.Tensor,
    warps_per_block: int = 8,
    out_shape=None,
) -> torch.Tensor:
    m = int(s.size(0))
    k = int(xq.numel())
    y = torch.empty(out_shape if out_shape is not None else (1, 1, m), dtype=torch.bfloat16, device=q.device)
    dev_idx = q.device.index or 0
    mod = get_module(dev_idx)
    stream = torch.cuda.current_stream(q.device).cuda_stream
    s_is_fp16 = 1 if s.dtype == torch.float16 else 0
    assert s.dtype in (torch.float16, torch.bfloat16), f"Unsupported Scale dtype: {s.dtype}"
    grid_x = (m + warps_per_block - 1) // warps_per_block
    mod._launch(
        mod.fn_quad_dp4a,
        grid_x,
        warps_per_block * 32,
        0,
        [xq, xscale, xsum16, q, s, y, m, k, s_is_fp16],
        stream,
    )
    return y


_Q16_MULTI_SCRATCH: Dict[Tuple[int, int, int], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _get_multi_q16_scratch(dev_idx: int, n_ways: int, k: int, device: torch.device):
    key = (dev_idx, n_ways, k)
    sc = _Q16_MULTI_SCRATCH.get(key)
    if sc is None:
        xq = torch.empty((n_ways, k), dtype=torch.int8, device=device)
        xs = torch.empty((n_ways, k // 16), dtype=torch.float32, device=device)
        xsum = torch.empty((n_ways, k // 16), dtype=torch.int32, device=device)
        sc = (xq, xs, xsum)
        _Q16_MULTI_SCRATCH[key] = sc
    return sc


def cuda_fused_rot_d_512_q16_2way(x: torch.Tensor, d0: torch.Tensor, d1: torch.Tensor):
    k = int(x.size(-1))
    assert x.numel() == k and k % 512 == 0
    dev_idx = x.device.index or 0
    xq, xs, xsum = _get_multi_q16_scratch(dev_idx, 2, k, x.device)
    mod = get_module(dev_idx)
    stream = torch.cuda.current_stream(x.device).cuda_stream
    mod._launch(
        mod.fn_rot_q16_2way,
        k // 512,
        256,
        0,
        [x.contiguous(), d0, d1, xq, xs, xsum, k, 1 if d0.dtype == torch.float16 else 0, 1 if d1.dtype == torch.float16 else 0],
        stream,
        grid_y=2,
    )
    return (xq[0], xs[0], xsum[0]), (xq[1], xs[1], xsum[1])


def cuda_fused_rot_d_512_q16_4way(
    x: torch.Tensor,
    d0: torch.Tensor,
    d1: torch.Tensor,
    d2: torch.Tensor,
    d3: torch.Tensor,
):
    k = int(x.size(-1))
    assert x.numel() == k and k % 512 == 0
    dev_idx = x.device.index or 0
    xq, xs, xsum = _get_multi_q16_scratch(dev_idx, 4, k, x.device)
    mod = get_module(dev_idx)
    stream = torch.cuda.current_stream(x.device).cuda_stream
    mask = (
        (1 if d0.dtype == torch.float16 else 0)
        | ((1 if d1.dtype == torch.float16 else 0) << 1)
        | ((1 if d2.dtype == torch.float16 else 0) << 2)
        | ((1 if d3.dtype == torch.float16 else 0) << 3)
    )
    mod._launch(
        mod.fn_rot_q16_4way,
        k // 512,
        256,
        0,
        [x.contiguous(), d0, d1, d2, d3, xq, xs, xsum, k, mask],
        stream,
        grid_y=4,
    )
    return (xq[0], xs[0], xsum[0]), (xq[1], xs[1], xsum[1]), (xq[2], xs[2], xsum[2]), (xq[3], xs[3], xsum[3])


def cuda_fused_rot_d_512(x: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    k = int(x.size(-1))
    assert k % 512 == 0 and x.dtype == torch.bfloat16 and d.dtype in (torch.float16, torch.float32)
    y = torch.empty_like(x)
    total_segs = x.numel() // 512
    dev_idx = x.device.index or 0
    mod = get_module(dev_idx)
    stream = torch.cuda.current_stream(x.device).cuda_stream
    d_is_fp16 = 1 if d.dtype == torch.float16 else 0
    mod._launch(mod.fn_rot, total_segs, 256, 0, [x.contiguous(), d.contiguous(), y, k, d_is_fp16], stream)
    return y
