"""a16wmix fp8 stage-2 activation quant for prefill-sized batches (AITER_A16WMIX_S2_QUANT_TRITON=1, patch_moe_s2q.py).

aiter's dynamic_per_token_scaled_quant runs one 256-thread block per sorted row; a row of the MoE intermediate is only
288-640 values (TP8 / TP4 inter), so most lanes idle behind a full block reduction (8-11% of the bandwidth bound in
the SESSION 11 profiles). Here one program quantizes BLOCK_R rows. The arithmetic is aiter's: scale = amax * f32(1/240),
q = fp8_e4m3fnuz(clamp(x * v_rcp_f32(scale), +-240)) (the same hardware reciprocal; NaN -> -240 as aiter's convert),
rows >= num_valid untouched.
"""
import torch
import triton
import triton.language as tl

_FP8_MAX_INV = 1.0 / 240.0  # f32(1 / 240), as aiter's inverted_DTYPE_MAX


@triton.jit
def _rcp(x):
    return tl.inline_asm_elementwise("v_rcp_f32 $0, $1", "=v,v", [x], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _s2_quant_kernel(x_ptr, q_ptr, s_ptr, nv_ptr, n_rows, cols, sx, sq, BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr,
                     INV_MAX: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    live = tl.minimum(n_rows, tl.load(nv_ptr))
    rmask = rows < live
    c = tl.arange(0, BLOCK_C)
    m = rmask[:, None] & (c < cols)[None, :]
    x = tl.load(x_ptr + rows[:, None].to(tl.int64) * sx + c[None, :], mask=m, other=0.0).to(tl.float32)
    # aiter's amax is an fmaxf chain, which drops NaN operands
    scale = tl.max(tl.where(x == x, tl.abs(x), 0.0), axis=1) * INV_MAX
    v = x * _rcp(scale)[:, None]
    # aiter's convert saturates to +-240 and turns NaN (0 * rcp(0) on an all-zero row) into -240
    v = tl.where(v != v, -240.0, tl.minimum(tl.maximum(v, -240.0), 240.0))
    q = v.to(tl.float8e4b8)
    tl.store(q_ptr + rows[:, None].to(tl.int64) * sq + c[None, :], q, mask=m)
    tl.store(s_ptr + rows, scale, mask=rmask)


def s2_quant(out: torch.Tensor, x: torch.Tensor, scale: torch.Tensor, num_valid: torch.Tensor) -> None:
    """out [R, C] fp8 e4m3fnuz, x [R, C] bf16, scale [R, 1] fp32, num_valid int32 [1] (device): rows < num_valid."""
    rows, cols = x.shape
    if rows == 0:
        return
    block_c = triton.next_power_of_2(cols)
    block_r = max(1, min(16, 8192 // block_c))
    _s2_quant_kernel[(triton.cdiv(rows, block_r),)](
        x, out, scale, num_valid, rows, cols, x.stride(0), out.stride(0),
        BLOCK_R=block_r, BLOCK_C=block_c, INV_MAX=_FP8_MAX_INV, num_warps=4)
