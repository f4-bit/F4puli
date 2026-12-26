"""C/OpenMP multi-threaded page gather for ShadowKV (compiled on-the-fly with gcc)."""

from __future__ import annotations

import ctypes
from pathlib import Path
import shutil
import subprocess
from typing import Optional

import torch

_C_SRC = r"""
#include <stdint.h>
#include <string.h>
#include <stddef.h>

void gather_pages_omp(
    const uint8_t* src,
    uint8_t* dst,
    const int64_t* ids,
    int n_sel,
    size_t page_bytes
) {
    #pragma omp parallel for schedule(static) if(n_sel >= 8)
    for (int i = 0; i < n_sel; ++i) {
        int64_t p = ids[i];
        memcpy(dst + (size_t)i * page_bytes, src + (size_t)p * page_bytes, page_bytes);
    }
}
"""

_LIB_PATH = Path("/tmp/libf4puli_gather.so")
_LIB_LOADED = False
_GATHER_FN = None


def _load_gather_fn():
    global _LIB_LOADED, _GATHER_FN
    if _LIB_LOADED:
        return _GATHER_FN
    _LIB_LOADED = True
    if shutil.which("gcc") is None:
        return None
    try:
        if not _LIB_PATH.is_file():
            c_path = Path("/tmp/f4puli_gather.c")
            c_path.write_text(_C_SRC, encoding="utf-8")
            subprocess.run(
                ["gcc", "-O3", "-fopenmp", "-shared", "-fPIC", str(c_path), "-o", str(_LIB_PATH)],
                check=True,
                capture_output=True,
            )
        lib = ctypes.CDLL(str(_LIB_PATH))
        fn = lib.gather_pages_omp
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_size_t,
        ]
        fn.restype = None
        _GATHER_FN = fn
    except Exception:
        _GATHER_FN = None
    return _GATHER_FN


def omp_gather_available() -> bool:
    return _load_gather_fn() is not None


def fast_gather_pages(src: torch.Tensor, page_ids: torch.Tensor, out: torch.Tensor) -> None:
    """Gather selected dim-0 pages from contiguous CPU src into preallocated contiguous CPU out."""
    n_sel = int(page_ids.numel())
    if n_sel == 0:
        return
    fn = _load_gather_fn()
    if (
        fn is not None
        and src.device.type == "cpu"
        and out.device.type == "cpu"
        and page_ids.device.type == "cpu"
        and page_ids.dtype == torch.int64
        and src.is_contiguous()
        and out.is_contiguous()
        and page_ids.is_contiguous()
    ):
        page_bytes = int(src[0].numel() * src.element_size())
        fn(
            ctypes.c_void_p(src.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            ctypes.c_void_p(page_ids.data_ptr()),
            n_sel,
            page_bytes,
        )
        return
    torch.index_select(src, 0, page_ids, out=out[:n_sel])
