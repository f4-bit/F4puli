"""Custom NVRTC-compiled CUDA C++ kernels for Ada Lovelace (sm_89).

Compiles at runtime via cuda.bindings.nvrtc + cuda.bindings.driver with zero external
nvcc or CUDA header dependencies (uses exact pure-FP32 <-> BF16 round-to-nearest-even).

Kernels:
- ternary_gemv_sm89: 1 warp per row, 4 rows per block, tiled X in shared memory,
  constant-cache EXP2/GAIN/TRIT5 tables, 4 consecutive weights per lane.
- quad_gemv_sm89: 1 warp per row, coalesced 1-byte-per-lane 4-bit GEMV.
- fused_rot_d_512: fused (x.float() * d.float()) + 512-point FWHT in shared memory.
"""

from __future__ import annotations

import ctypes
import math
from typing import Dict, Optional, Tuple

import numpy as np
import torch

_CUDA_SRC = r"""
extern "C" {

__constant__ float c_exp2[256];
__constant__ float c_gain[4];
__constant__ signed char c_trit5[256 * 5];

__device__ __forceinline__ float bf16_to_f32(unsigned short h) {
    return __uint_as_float(((unsigned int)h) << 16);
}

__device__ __forceinline__ float fp16_to_f32(unsigned short h) {
    // Exact hardware PTX IEEE-754 fp16 -> fp32 conversion (zero headers needed)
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

__device__ __forceinline__ int extract_trit(int byte, int p) {
    // Exact for byte in [0..242] using magic multipliers (zero constant-cache serialization!)
    int d;
    if (p == 0) d = byte;
    else if (p == 1) d = (byte * 171) >> 9;
    else if (p == 2) d = (byte * 57) >> 9;
    else if (p == 3) d = (byte * 19) >> 9;
    else d = (byte * 810) >> 16;
    return d - 3 * ((d * 171) >> 9) - 1;
}

__global__ void ternary_gemv_sm89(
    const unsigned short* __restrict__ X,
    const unsigned char* __restrict__ Q,
    const unsigned char* __restrict__ Scale,
    const unsigned char* __restrict__ Gain,
    const void* __restrict__ Ref,
    unsigned short* __restrict__ Y,
    int M,
    int K,
    int r_is_fp16
) {
    // 8 warps per block = 256 threads, 1 warp per output row
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp_id;

    // Shared memory: tiled X (2048 floats = 8 KB) + padded trit table (256 * 8 int8 = 2 KB) + exp2 (1 KB)
    __shared__ float sx[2048];
    __shared__ float s_exp2[256];
    __shared__ float s_gain[4];
    __shared__ signed char s_trit[256 * 8];

    // Load LUTs once per block cooperatively
    for (int idx = threadIdx.x; idx < 256; idx += 256) {
        s_exp2[idx] = c_exp2[idx];
        const int dst = idx << 3;
        const int src = idx * 5;
        s_trit[dst + 0] = c_trit5[src + 0];
        s_trit[dst + 1] = c_trit5[src + 1];
        s_trit[dst + 2] = c_trit5[src + 2];
        s_trit[dst + 3] = c_trit5[src + 3];
        s_trit[dst + 4] = c_trit5[src + 4];
        s_trit[dst + 5] = 0;
        s_trit[dst + 6] = 0;
        s_trit[dst + 7] = 0;
    }
    if (threadIdx.x < 4) s_gain[threadIdx.x] = c_gain[threadIdx.x];

    const int k_s_stride = K >> 7;  // K / 128
    const int k_g_stride = K >> 6;  // K / 64
    const bool valid = (row < M);
    float ref = 0.0f;
    if (valid) {
        if (r_is_fp16) {
            ref = fp16_to_f32(__ldg(((const unsigned short*)Ref) + row));
        } else {
            ref = __ldg(((const float*)Ref) + row);
        }
    }
    const long long row_k = (long long)row * (long long)K;
    const unsigned char* row_s = Scale + (long long)row * k_s_stride;
    const unsigned char* row_g = Gain + (long long)row * k_g_stride;

    // Compute starting (b0, r0) ONCE per thread — zero 64-bit divisions in the inner loop!
    const int lane4 = lane << 2;
    long long i0 = row_k + lane4;
    long long b0 = valid ? (i0 / 5) : 0;
    int r0 = valid ? (int)(i0 - b0 * 5) : 0;

    float acc = 0.0f;

    for (int k_tile = 0; k_tile < K; k_tile += 2048) {
        const int tile_len = min(2048, K - k_tile);
        for (int idx = threadIdx.x; idx < tile_len; idx += 256) {
            sx[idx] = bf16_to_f32(__ldg(X + k_tile + idx));
        }
        __syncthreads();

        if (valid) {
            const int grp_start = k_tile >> 7;
            const int grp_end = (k_tile + tile_len) >> 7;
            for (int grp = grp_start; grp < grp_end; ++grp) {
                const int local_base = (grp - grp_start) << 7;

                const float x0 = sx[local_base + lane4 + 0];
                const float x1 = sx[local_base + lane4 + 1];
                const float x2 = sx[local_base + lane4 + 2];
                const float x3 = sx[local_base + lane4 + 3];

                const float sc = s_exp2[__ldg(row_s + grp)] * ref;
                const int g_byte_idx = (grp << 1) + (lane >> 4);
                const int g_shift = ((lane >> 2) & 3) << 1;
                const float ga = s_gain[(__ldg(row_g + g_byte_idx) >> g_shift) & 3];

                // Branchless extraction across at most 1 byte boundary
                const int byte0 = (int)__ldg(Q + b0);
                const int byte1 = (r0 >= 2) ? (int)__ldg(Q + b0 + 1) : 0;
                const int off0 = byte0 << 3;
                const int off1 = byte1 << 3;
                // Read 5 from byte0 and 3 from byte1 using small register shift-free select
                const int t0 = s_trit[off0 + r0];
                const int t1 = (r0 + 1 < 5) ? s_trit[off0 + r0 + 1] : s_trit[off1 + r0 - 4];
                const int t2 = (r0 + 2 < 5) ? s_trit[off0 + r0 + 2] : s_trit[off1 + r0 - 3];
                const int t3 = (r0 + 3 < 5) ? s_trit[off0 + r0 + 3] : s_trit[off1 + r0 - 2];

                // Advance by +128 weights = +25 bytes + 3 remainder
                b0 += 25;
                r0 += 3;
                const int carry = (r0 >= 5);
                r0 -= carry * 5;
                b0 += carry;

                const float dot4 = (float)t0 * x0 + (float)t1 * x1 + (float)t2 * x2 + (float)t3 * x3;
                acc += dot4 * (ga * sc);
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

__global__ void quad_gemv_sm89(
    const unsigned short* __restrict__ X,
    const unsigned char* __restrict__ Q,
    const unsigned short* __restrict__ Scale,
    unsigned short* __restrict__ Y,
    int M,
    int K,
    int s_is_fp16
) {
    // 4 warps per block = 128 threads, 1 warp per output row
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;

    __shared__ float sx[2048];
    const int k_q_stride = K >> 1;  // K / 2
    const int k_s_stride = K >> 6;  // K / 64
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

__global__ void fused_rot_d_512(
    const unsigned short* __restrict__ X,
    const void* __restrict__ D,
    unsigned short* __restrict__ Y,
    int K,
    int d_is_fp16
) {
    // 1 block of 256 threads per 512-element segment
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

    // 9-stage natural-order FWHT matching recursive [[H,H],[H,-H]] / sqrt(512)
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

        err, prog = nvrtc.nvrtcCreateProgram(_CUDA_SRC.encode("utf-8"), b"f4puli_sm89.cu", 0, [], [])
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

        # Ensure PyTorch CUDA context is initialized on this device
        torch.cuda.set_device(device_index)
        _ = torch.empty(1, device=f"cuda:{device_index}")

        err, self.module = driver.cuModuleLoadData(bytes(ptx))
        if err != driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuModuleLoadData failed: {err}")

        self.fn_ternary = self._get_fn(b"ternary_gemv_sm89")
        self.fn_quad = self._get_fn(b"quad_gemv_sm89")
        self.fn_rot = self._get_fn(b"fused_rot_d_512")

        # Upload constant LUTs
        exp2_lut = np.exp2((np.arange(256, dtype=np.float32) - 128.0) / 24.0).astype(np.float32)
        gain_lut = np.array([0.62, 0.86, 1.12, 1.48], dtype=np.float32)
        trit5 = np.zeros((256, 5), dtype=np.int8)
        for b in range(243):
            v = b
            for p in range(5):
                trit5[b, p] = (v % 3) - 1
                v //= 3

        self._upload_const(b"c_exp2", exp2_lut)
        self._upload_const(b"c_gain", gain_lut)
        self._upload_const(b"c_trit5", trit5.reshape(-1))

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

    def _launch(self, fn, grid_x: int, block_x: int, args: list, stream: int) -> None:
        # Pack pointers and scalars via ctypes
        c_args = []
        keep = []
        for a in args:
            if isinstance(a, int):
                box = ctypes.c_int(a)
            elif isinstance(a, ctypes.c_uint64):
                box = a
            else:
                box = ctypes.c_uint64(a.data_ptr())
            keep.append(box)
            c_args.append(ctypes.addressof(box))
        arr = (ctypes.c_void_p * len(c_args))(*c_args)
        (err,) = self.driver.cuLaunchKernel(
            fn,
            grid_x, 1, 1,
            block_x, 1, 1,
            0,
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
) -> torch.Tensor:
    m = int(s.size(0))
    k = int(x.size(-1))
    y = x.new_empty((*x.shape[:-1], m))
    dev_idx = x.device.index or 0
    mod = get_module(dev_idx)
    stream = torch.cuda.current_stream(x.device).cuda_stream
    grid_x = (m + 7) // 8
    r_is_fp16 = 1 if r.dtype == torch.float16 else 0
    assert r.dtype in (torch.float16, torch.float32), f"Unsupported Ref dtype: {r.dtype}"
    mod._launch(mod.fn_ternary, grid_x, 256, [x.contiguous(), q, s, g, r, y, m, k, r_is_fp16], stream)
    return y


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
    mod._launch(mod.fn_quad, grid_x, 128, [x.contiguous(), q, s, y, m, k, s_is_fp16], stream)
    return y


def cuda_fused_rot_d_512(x: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    k = int(x.size(-1))
    assert k % 512 == 0 and x.dtype == torch.bfloat16 and d.dtype in (torch.float16, torch.float32)
    y = torch.empty_like(x)
    total_segs = x.numel() // 512
    dev_idx = x.device.index or 0
    mod = get_module(dev_idx)
    stream = torch.cuda.current_stream(x.device).cuda_stream
    d_is_fp16 = 1 if d.dtype == torch.float16 else 0
    mod._launch(mod.fn_rot, total_segs, 256, [x.contiguous(), d.contiguous(), y, k, d_is_fp16], stream)
    return y
