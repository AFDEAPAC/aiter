# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""BF16 two-source paged attention with optional GPT-J inverse RoPE on gfx942."""

import ctypes
from functools import cache

import torch

from ..jit.core import build_ctypes_module


@cache
def _library():
    lib = ctypes.CDLL(build_ctypes_module("module_sparse_attn_v4_gfx942"))
    ptr, i32, i64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_longlong
    lib.sparse_attn_v4_gfx942_splits.argtypes = [i32] * 4
    lib.sparse_attn_v4_gfx942_splits.restype = i32
    lib.sparse_attn_v4_gfx942_workspace_bytes.argtypes = [i32] * 3
    lib.sparse_attn_v4_gfx942_workspace_bytes.restype = i64
    lib.sparse_attn_v4_gfx942_launch.argtypes = (
        [ptr] * 9
        + [i64] * 6
        + [i32] * 3
        + [ctypes.c_float]
        + [ptr] * 4
        + [i64, i32, i32, ptr]
    )
    lib.sparse_attn_v4_gfx942_launch.restype = i32
    return lib


def sparse_attn_v4_gfx942(
    q: torch.Tensor,
    prefix_kv: torch.Tensor,
    prefix_indices: torch.Tensor,
    prefix_indptr: torch.Tensor,
    extend_kv: torch.Tensor,
    extend_indices: torch.Tensor,
    extend_indptr: torch.Tensor,
    sink: torch.Tensor,
    scale: float,
    *,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
    positions: torch.Tensor | None = None,
    decode: bool = False,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Attend to the union of compressed and sliding-window KV for each query.

    Q is [T, H, 512], both KV pools are [slots, 512] BF16 and sink is [H]
    FP32. Each pool has a contiguous int32 CSR slot array and [T+1] indptr.
    Negative slots are masked. Callers provide valid CSR offsets and in-range
    nonnegative slots. The optional inverse rotation takes [P, 32] BF16
    cosine/sine tables and [T] int64 positions within those tables. A supplied
    output must be disjoint from the inputs. The call runs on Q's current
    stream and requires an eager warmup before the first graph capture.
    """
    if not (
        q.ndim == 3
        and q.shape[2] == 512
        and q.is_cuda
        and q.dtype == torch.bfloat16
        and q.is_contiguous()
        and q.data_ptr() % 8 == 0
    ):
        raise ValueError("expected contiguous BF16 Q [T, H, 512] on gfx942")
    props = torch.cuda.get_device_properties(q.device)
    if props.gcnArchName.split(":")[0] != "gfx942":
        raise ValueError("sparse_attn_v4_gfx942 requires gfx942")

    tokens, heads, _ = q.shape
    for kv in (prefix_kv, extend_kv):
        if not (
            kv.ndim == 2
            and kv.shape[1] == 512
            and kv.dtype == q.dtype
            and kv.device == q.device
            and kv.stride(1) == 1
            and kv.stride(0) % 8 == 0
            and kv.data_ptr() % 16 == 0
        ):
            raise ValueError(
                "expected aligned BF16 KV pools [slots, 512] on Q's device"
            )
    csr = (prefix_indices, prefix_indptr, extend_indices, extend_indptr)
    if not all(
        x.ndim == 1
        and x.dtype == torch.int32
        and x.device == q.device
        and x.is_contiguous()
        for x in csr
    ) or not (prefix_indptr.numel() == extend_indptr.numel() == tokens + 1):
        raise ValueError(
            "expected int32 CSR slot arrays and [T+1] indptr on Q's device"
        )
    if not (
        sink.shape == (heads,)
        and sink.dtype == torch.float32
        and sink.device == q.device
        and sink.is_contiguous()
    ):
        raise ValueError("expected contiguous FP32 sink [H] on Q's device")

    cos_ptr = sin_ptr = pos_ptr = stride = width = 0
    if cos is not None or sin is not None or positions is not None:
        if not (
            cos is not None
            and sin is not None
            and positions is not None
            and cos.ndim == 2
            and cos.shape == sin.shape
            and cos.shape[1] == 32
            and cos.dtype == sin.dtype == q.dtype
            and cos.device == sin.device == q.device
            and cos.is_contiguous()
            and sin.is_contiguous()
            and positions.shape == (tokens,)
            and positions.dtype == torch.int64
            and positions.device == q.device
            and positions.is_contiguous()
        ):
            raise ValueError(
                "expected BF16 RoPE tables [P, 32] and int64 positions [T]"
            )
        cos_ptr, sin_ptr, pos_ptr = cos.data_ptr(), sin.data_ptr(), positions.data_ptr()
        stride, width = cos.stride(0), 64
    if out is None:
        out = torch.empty_like(q)
    else:
        inputs = (q, prefix_kv, extend_kv, *csr, sink, cos, sin, positions)
        if not (
            out.shape == q.shape
            and out.dtype == q.dtype
            and out.device == q.device
            and out.is_contiguous()
            and out.data_ptr() % 8 == 0
        ) or any(torch._C._overlaps(out, x) for x in inputs if x is not None):
            raise ValueError("expected a distinct contiguous BF16 output matching Q")
    if tokens == 0 or heads == 0:
        return out

    with torch.cuda.device(q.device):
        lib = _library()
        # Capacity selects the split plan without reading any CSR row on the host.
        # Both device kernels use the actual CSR offsets when accessing the pools.
        avg_keys = (prefix_indices.numel() + extend_indices.numel()) // tokens
        splits = lib.sparse_attn_v4_gfx942_splits(
            tokens, heads, avg_keys, props.multi_processor_count
        )
        workspace = None
        if splits > 1:
            size = lib.sparse_attn_v4_gfx942_workspace_bytes(tokens, heads, splits)
            workspace = torch.empty(size, dtype=torch.uint8, device=q.device)
        status = lib.sparse_attn_v4_gfx942_launch(
            q.data_ptr(),
            prefix_kv.data_ptr(),
            prefix_indices.data_ptr(),
            prefix_indptr.data_ptr(),
            extend_kv.data_ptr(),
            extend_indices.data_ptr(),
            extend_indptr.data_ptr(),
            sink.data_ptr(),
            out.data_ptr(),
            q.stride(0),
            q.stride(1),
            prefix_kv.stride(0),
            extend_kv.stride(0),
            out.stride(0),
            out.stride(1),
            tokens,
            heads,
            splits,
            scale,
            None if workspace is None else workspace.data_ptr(),
            cos_ptr,
            sin_ptr,
            pos_ptr,
            stride,
            width,
            decode,
            torch.cuda.current_stream(q.device).cuda_stream,
        )
        if status:
            raise RuntimeError(
                f"gfx942 sparse attention HIP launch failed (status {status})"
            )
    return out
