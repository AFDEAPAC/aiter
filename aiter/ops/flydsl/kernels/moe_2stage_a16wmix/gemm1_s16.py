# SPDX-License-Identifier: Apache-2.0
# [s16moe] SESSION 16: the a16wmix stage-1 kernel of gemm1.py (fp8 A x mxfp4 W1 + SwiGLU -> bf16 intermediate) with a
# deeper load pipeline for small batches (installed by patch_s16moe.py as
# aiter/ops/flydsl/kernels/moe_2stage_a16wmix/gemm1_s16.py; only a16wmix_s16.py imports it).
#
# Why: at the bounded-replay tail's 128-row batches every m-block holds 1..16 routes, so a CTA streams 2 x TILE_N
# columns of W1 over K = 5120 in 20 K tiles while its MFMA work is negligible; gemm1.py keeps one K tile of W1 in
# flight, decodes the e8m0 scale bytes (VALU on a just-loaded dword) at load time and copies the A tile
# global -> VGPR -> LDS inside the same step, so each K step waits a full memory round trip (~3 us measured).
# Here (PF > 1): the A tile is loaded two K tiles ahead into VGPRs and written to LDS one step ahead, the W1 tile and
# its scale dwords PF K tiles ahead, and the scale bytes / fp8 magnitude tables are formed only when the tile is
# consumed. The arithmetic is gemm1.py's, in the same order (same MFMA sequence per K tile, same epilogue), so the
# intermediate is bit-identical. PF = 1 is gemm1.py's pipeline. fp8 A, mxfp4 W, k_wave 1, gfx942 only.
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import arith, const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from aiter.ops.flydsl.kernels import buffer_ops
from aiter.ops.flydsl.kernels.layout_utils import crd2idx

from .gemm1 import _silu_mul_batch, _situ_mul_batch, gemm1_a16w4_grid
from .utils import (
    LGKMCNT_0,
    _a16w4_swizzle_xor16,
    _buffer_i32_scalar_read,
    _e8m0_byte_raw,
    _e8m0_byte_to_f32,
    _fp4_nibble_to_fp8x8_vec,
    _fp4_nibble_to_fp8x8_vec_kperm,
    fp8_kperm_regs,
    FP8_KPERM,
    _fp8_table_select,
    _global_f32_at,
    _global_i32_at,
    _global_u8_at,
    _global_i32_buffer_tiles,
    _global_i32_buffer_view,
    _raw,
    _udiv,
    _umod,
    a16wmix_use_k16,
    fp8_elem_type,
)

__all__ = ["compile_gemm1_s16", "gemm1_a16w4_grid"]


def _gemm1_body_s16(
    lds_raw_ptr,
    arg_x,
    arg_bq,
    arg_bscale,
    arg_eids,
    arg_mind,
    arg_a_scale,
    arg_sref,
    arg_out,
    bx_i32,
    lane,
    wave,
    i32_ntok,
    f32_situ_beta,
    f32_situ_beta_rcp,
    f32_situ_linbeta,
    f32_situ_linbeta_rcp,
    f32_swiglu_limit,
    *,
    BM,
    TILE_N,
    TILE_K,
    K,
    INTER,
    NE,
    act="silu",
    b_cache_mod=2,
    N_RUN=None,
    PF=2,
):
    _a_elem = fp8_elem_type()
    N_OUT = 2 * INTER
    a_elem_bytes = 1
    KH_TILE_BYTES = TILE_K
    LDS_STRIDE = TILE_K
    m_repeat = BM // 16
    k_unroll = TILE_K // 32
    _k0_count = TILE_K // 128
    _n_per_wave = TILE_N // 4
    num_acc_n = _n_per_wave // 16
    K_TILES_TOTAL = K // TILE_K
    a_load_threads = 256
    k_blocks16 = KH_TILE_BYTES // 16
    A_LDS_STAGES = 2 if K_TILES_TOTAL > 1 else 1
    A_SLOT_BYTES = BM * KH_TILE_BYTES
    NUM_N_BLOCKS = INTER // TILE_N if N_RUN is None else N_RUN

    K_HALF = K // 2
    bl_k0 = K_HALF // 64
    bl_stride_klane = 256
    bl_stride_k0 = 1024
    bl_stride_n0 = bl_k0 * bl_stride_k0
    layout_b = fx.make_layout(
        (N_OUT // 16, bl_k0, 4, 16, 16),
        (bl_stride_n0, bl_stride_k0, bl_stride_klane, 16, 1),
    )
    scale_k_padded = ((K + 255) // 256) * 256
    sc_k1 = ((scale_k_padded // 32) // 4) // 2
    sc_stride_klane = 16
    sc_stride_k0 = 64
    sc_stride_n0 = sc_k1 * sc_stride_k0

    lane_div_16 = lane // fx.Int32(16)
    lane_mod_16 = lane % fx.Int32(16)

    n_block_idx = bx_i32 % fx.Int32(NUM_N_BLOCKS)
    m_block_idx = bx_i32 // fx.Int32(NUM_N_BLOCKS)
    e = rocdl.readfirstlane(T.i32, _raw(_global_i32_at(arg_eids, m_block_idx)))
    bx_m = m_block_idx * fx.Int32(BM)
    by_n = n_block_idx * fx.Int32(TILE_N)
    expert_off = e * fx.Int32(N_OUT)
    inter_i32 = fx.Int32(INTER)

    _w_bytes = NE * N_OUT * K_HALF
    w_tiles = _global_i32_buffer_tiles(arg_bq, min(_w_bytes, 0xFFFFFFFF), 4)
    w_copy_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(b_cache_mod), fx.Int32)
    w_reg_lay = fx.make_layout(4, 1)
    _sw_bytes = NE * N_OUT * (scale_k_padded // 32)
    sw_tiles = _global_i32_buffer_tiles(arg_bscale, min(_sw_bytes, 0xFFFFFFFF), 1)
    sw_read_atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(0), fx.Int32)
    _max_m = fx.Int32(gpu.grid_dim.x) // fx.Int32(NUM_N_BLOCKS)
    _max_sorted = fx.Int64(_max_m) * fx.Int64(BM)
    out_rsrc = buffer_ops.create_buffer_resource_from_addr(
        _raw(fx.Int64(arg_out)),
        num_records_bytes=_raw(_max_sorted * fx.Int64(INTER * 2)),
    )

    # ---- A gather rows (per thread), as gemm1.py ------------------------------
    _a_tile_bytes = BM * TILE_K
    x_load_bytes = 16 if _a_tile_bytes >= a_load_threads * 16 else 8
    bytes_per_thread = _a_tile_bytes // a_load_threads
    num_x_loads = bytes_per_thread // x_load_bytes
    assert num_x_loads >= 1 and bytes_per_thread % x_load_bytes == 0
    tile_k_dwords = TILE_K // 4
    c_k_div4 = K // 4
    tx_i32 = fx.Int32(gpu.thread_id("x"))
    chunk_i32 = x_load_bytes // 4
    tx_base = tx_i32 * fx.Int32(chunk_i32)
    x_row_local = []
    x_col_dw = []
    x_row_base_div4 = []
    for i in range_constexpr(num_x_loads):
        tile_idx = tx_base + fx.Int32(i * a_load_threads * chunk_i32)
        row_local = tile_idx // fx.Int32(tile_k_dwords)
        col_dw = tile_idx % fx.Int32(tile_k_dwords)
        x_row_local.append(row_local)
        x_col_dw.append(col_dw)
        sorted_row = bx_m + row_local
        fused = fx.Int32(_global_i32_at(arg_mind, sorted_row))
        t_i32 = fused & fx.Int32(0x00FFFFFF)
        x_row_base_div4.append(t_i32 * fx.Int32(c_k_div4))

    x_buf = _global_i32_buffer_view(arg_x, fx.Int64(i32_ntok) * fx.Int64(c_k_div4) * fx.Int64(4))
    x_dma_tiles4 = fx.logical_divide(x_buf, fx.make_layout(chunk_i32, 1))
    if const_expr(x_load_bytes == 16):
        _buf_copy, _uni_copy = fx.rocdl.BufferCopy128b, fx.UniversalCopy128b
    else:
        _buf_copy, _uni_copy = fx.rocdl.BufferCopy64b, fx.UniversalCopy64b
    x_dma_atom = fx.make_copy_atom(_buf_copy(2), fx.Int32)
    x_lds_store_atom = fx.make_copy_atom(_uni_copy(), fx.Int32)

    s_x_i32_flat = fx.make_view(
        fx.recast_iter(fx.Int32, lds_raw_ptr),
        fx.make_layout(A_LDS_STAGES * BM * LDS_STRIDE // 4, 1),
    )
    s_x_dma_tiles = fx.logical_divide(s_x_i32_flat, fx.make_layout(chunk_i32, 1))
    _a_read_bytes = 8
    _a_read_dwords = 2
    s_x_read_tiles = (
        s_x_dma_tiles
        if const_expr(_a_read_dwords == chunk_i32)
        else fx.logical_divide(s_x_i32_flat, fx.make_layout(_a_read_dwords, 1))
    )
    a_copy_atom = fx.make_copy_atom(fx.UniversalCopy64b(), fx.Int32)

    def load_x_regs(base_k):
        """A tile -> VGPRs (gemm1.py's dma_x_tile_to_lds, first half)."""
        regs = []
        base_k_div4 = base_k // fx.Int32(4)
        for i in range_constexpr(num_x_loads):
            col_bytes = x_col_dw[i] * fx.Int32(4)
            row_k_dw = x_row_base_div4[i] + base_k_div4
            global_byte = row_k_dw * fx.Int32(4) + col_bytes
            g_tile = global_byte // fx.Int32(x_load_bytes)
            r = fx.make_rmem_tensor(fx.make_layout(chunk_i32, 1), fx.Int32)
            fx.copy(x_dma_atom, fx.slice(x_dma_tiles4, (None, g_tile)), r)
            regs.append(r)
        return regs

    def store_x_lds(regs, slot):
        """VGPRs -> A-LDS slot (second half; same swizzle / KPERM restage as gemm1.py)."""
        slot_byte = fx.Int32(slot * A_SLOT_BYTES)
        for i in range_constexpr(num_x_loads):
            col_bytes = x_col_dw[i] * fx.Int32(4)
            col_sw = _a16w4_swizzle_xor16(x_row_local[i], col_bytes, fx.Int32(k_blocks16))
            lds_byte = slot_byte + x_row_local[i] * fx.Int32(KH_TILE_BYTES) + col_sw
            l_tile = lds_byte // fx.Int32(x_load_bytes)
            r = regs[i]
            if const_expr(FP8_KPERM):
                r = fp8_kperm_regs(r, chunk_i32)
            fx.copy(x_lds_store_atom, r, fx.slice(s_x_dma_tiles, (None, l_tile)))

    row_a_lds = lane_mod_16
    col_base_bytes_L = lane_div_16 * fx.Int32(32)

    def _a_col_bytes_for_ku(ku):
        _k0_blk = ku // 4
        _ku_in = ku % 4
        return col_base_bytes_L + fx.Int32(_ku_in * 8 + _k0_blk * 128)

    def lds_load_a(mi, ku, slot=0):
        row = row_a_lds + fx.Int32(mi * 16)
        col_swz_bytes = _a16w4_swizzle_xor16(row, _a_col_bytes_for_ku(ku), fx.Int32(k_blocks16))
        byte_off = fx.Int32(slot * A_SLOT_BYTES) + row * fx.Int32(KH_TILE_BYTES) + col_swz_bytes
        r = fx.make_rmem_tensor(fx.make_layout(_a_read_dwords, 1), fx.Int32)
        fx.copy_atom_call(a_copy_atom, fx.slice(s_x_read_tiles, (None, byte_off // fx.Int32(_a_read_bytes))), r)
        return fx.Vector(fx.memref_load_vec(r)).bitcast(_a_elem)

    def load_b_raw(base_k, n_blk, n_intra):
        raw = []
        for k0i in range_constexpr(_k0_count):
            k0 = (base_k + fx.Int32(k0i * 128)) // fx.Int32(128)
            idx_pack = fx.Int32(
                crd2idx(
                    [fx.Int64(n_blk), fx.Int64(k0), fx.Int64(lane_div_16), fx.Int64(n_intra), fx.Int64(0)],
                    layout_b,
                )
            )
            r = fx.make_rmem_tensor(w_reg_lay, fx.Int32)
            fx.copy(w_copy_atom, fx.slice(w_tiles, (None, idx_pack // fx.Int32(16))), r)
            raw.append(r)
        return raw

    def load_b_scale_packed(base_k, mni):
        """gemm1.py's load_b_scale_byte without the byte extraction: the dword per k0-block + its byte offset."""
        out = {}
        for ku in range_constexpr(k_unroll):
            _k0_blk = ku // 4
            if _k0_blk in out:
                continue
            adj_ku = base_k // fx.Int32(32) + fx.Int32(_k0_blk * 4) + lane_div_16
            k_pack_sub = (adj_ku // fx.Int32(4)) % fx.Int32(2)
            s_ku = adj_ku // fx.Int32(8)
            idx = (
                mni * fx.Int32(sc_stride_n0)
                + s_ku * fx.Int32(sc_stride_k0)
                + lane_div_16 * fx.Int32(sc_stride_klane)
                + lane_mod_16
            )
            out[_k0_blk] = (_buffer_i32_scalar_read(sw_tiles, idx, sw_read_atom), k_pack_sub * fx.Int32(2))
        return out

    def tables_from_packed(pk, n_pack, sref_byte):
        tabs = {}
        for blk, (packed, byte_even) in pk.items():
            be = _e8m0_byte_raw(packed, byte_even)
            bo = _e8m0_byte_raw(packed, byte_even + fx.Int32(1))
            tabs[blk] = _fp8_table_select(sref_byte - (n_pack == fx.Int32(0)).select(be, bo))
        return tabs

    def upconvert_b_fp8(raw4, ku, tab):
        v4 = fx.Vector(fx.memref_load_vec(raw4[ku // 4]))
        return (_fp4_nibble_to_fp8x8_vec_kperm if FP8_KPERM else _fp4_nibble_to_fp8x8_vec)(
            fx.Int32(v4[ku % 4]), *tab
        )

    n_tile_base = wave * fx.Int32(_n_per_wave)
    col_g_list = []
    n_blk_gate, n_intra_gate, n_blk_up, n_intra_up = [], [], [], []
    scale_mni_gate, scale_np_gate, scale_mni_up, scale_np_up = [], [], [], []
    for ni in range_constexpr(num_acc_n):
        col_g = by_n + n_tile_base + fx.Int32(ni * 16) + lane_mod_16
        col_g_list.append(col_g)
        row_gate = expert_off + col_g
        row_up = row_gate + inter_i32
        n_blk_gate.append(row_gate // fx.Int32(16))
        n_intra_gate.append(row_gate % fx.Int32(16))
        n_blk_up.append(row_up // fx.Int32(16))
        n_intra_up.append(row_up % fx.Int32(16))
        ng = expert_off + by_n + n_tile_base + fx.Int32(ni * 16)
        scale_mni_gate.append(ng // fx.Int32(32))
        scale_np_gate.append((ng // fx.Int32(16)) % fx.Int32(2))
        nu = ng + inter_i32
        scale_mni_up.append(nu // fx.Int32(32))
        scale_np_up.append((nu // fx.Int32(16)) % fx.Int32(2))

    sref_gate = [_global_u8_at(arg_sref, expert_off + col_g_list[ni]) for ni in range_constexpr(num_acc_n)]
    sref_up = [_global_u8_at(arg_sref, expert_off + col_g_list[ni] + inter_i32) for ni in range_constexpr(num_acc_n)]

    acc_layout = fx.make_layout(4, 1)
    acc_gate = [[fx.make_rmem_tensor(acc_layout, fx.Float32) for _ in range(num_acc_n)] for _ in range(m_repeat)]
    acc_up = [[fx.make_rmem_tensor(acc_layout, fx.Float32) for _ in range(num_acc_n)] for _ in range(m_repeat)]
    zero4 = fx.Vector.filled(4, 0.0, fx.Float32)
    for mi in range_constexpr(m_repeat):
        for ni in range_constexpr(num_acc_n):
            acc_gate[mi][ni].store(zero4)
            acc_up[mi][ni].store(zero4)

    mma_atom = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 32, _a_elem))

    def _mma(acc, a8, b8):
        t = fx.make_rmem_tensor(fx.make_layout(8, 1), _a_elem)
        t.store(b8)
        ta = fx.make_rmem_tensor(fx.make_layout(8, 1), _a_elem)
        ta.store(a8)
        fx.gemm(mma_atom, acc, ta, t, acc)

    def load_b_tile(base_k):
        """Issue a K tile's scale dwords and W1 dwordx4s; nothing is consumed here."""
        g_pk = [load_b_scale_packed(base_k, scale_mni_gate[ni]) for ni in range_constexpr(num_acc_n)]
        u_pk = [load_b_scale_packed(base_k, scale_mni_up[ni]) for ni in range_constexpr(num_acc_n)]
        g_raw = [load_b_raw(base_k, n_blk_gate[ni], n_intra_gate[ni]) for ni in range_constexpr(num_acc_n)]
        u_raw = [load_b_raw(base_k, n_blk_up[ni], n_intra_up[ni]) for ni in range_constexpr(num_acc_n)]
        return g_raw, u_raw, g_pk, u_pk

    def preload_a(read_slot):
        return [
            [lds_load_a(mi, ku, slot=read_slot) for ku in range_constexpr(k_unroll)] for mi in range_constexpr(m_repeat)
        ]

    def compute_tile(b_tile, a_frags):
        g_raw, u_raw, g_pk, u_pk = b_tile
        for ni in range_constexpr(num_acc_n):
            g_tab = tables_from_packed(g_pk[ni], scale_np_gate[ni], sref_gate[ni])
            u_tab = tables_from_packed(u_pk[ni], scale_np_up[ni], sref_up[ni])
            for ku in range_constexpr(k_unroll):
                _blk = ku // 4
                gb = upconvert_b_fp8(g_raw[ni], ku, g_tab[_blk])
                ub = upconvert_b_fp8(u_raw[ni], ku, u_tab[_blk])
                for mi in range_constexpr(m_repeat):
                    a8 = a_frags[mi][ku]
                    _mma(acc_gate[mi][ni], a8, gb)
                    _mma(acc_up[mi][ni], a8, ub)

    def _kb(t):
        return fx.Int32(t * TILE_K)

    # ---- main K loop ------------------------------------------------------------
    if const_expr(K_TILES_TOTAL == 1):
        store_x_lds(load_x_regs(_kb(0)), slot=0)
        b0 = load_b_tile(_kb(0))
        rocdl.s_waitcnt(LGKMCNT_0)
        gpu.barrier()
        compute_tile(b0, preload_a(0))
    else:
        a_q = {0: load_x_regs(_kb(0)), 1: load_x_regs(_kb(1))}
        b_q = {}
        for t in range_constexpr(min(PF, K_TILES_TOTAL)):
            b_q[t] = load_b_tile(_kb(t))
        store_x_lds(a_q.pop(0), slot=0)
        for kt in range_constexpr(K_TILES_TOTAL):
            rocdl.s_waitcnt(LGKMCNT_0)
            gpu.barrier()  # A(kt) visible; every wave is past step kt-1, so slot (kt+1)%2 is free
            a_frags = preload_a(kt % A_LDS_STAGES)
            if const_expr(kt + 1 < K_TILES_TOTAL):
                store_x_lds(a_q.pop(kt + 1), slot=(kt + 1) % A_LDS_STAGES)
            if const_expr(kt + 2 < K_TILES_TOTAL):
                a_q[kt + 2] = load_x_regs(_kb(kt + 2))
            if const_expr(kt + PF < K_TILES_TOTAL):
                b_q[kt + PF] = load_b_tile(_kb(kt + PF))
            compute_tile(b_q.pop(kt), a_frags)

    # ---- epilogue: gemm1.py's, fp8 A ---------------------------------------------
    sref_g_f32 = [_e8m0_byte_to_f32(sref_gate[ni], fx.Int32(0)) for ni in range_constexpr(num_acc_n)]
    sref_u_f32 = [_e8m0_byte_to_f32(sref_up[ni], fx.Int32(0)) for ni in range_constexpr(num_acc_n)]
    for mi in range_constexpr(m_repeat):
        for ii in range_constexpr(4):
            row_in_tile = fx.Int32(mi * 16) + lane_div_16 * fx.Int32(4) + fx.Int32(ii)
            sorted_row = bx_m + row_in_tile
            fused = fx.Int32(_global_i32_at(arg_mind, sorted_row))
            token = fused & fx.Int32(0x00FFFFFF)
            valid = token < i32_ntok
            safe_token = valid.select(token, fx.Int32(0))
            a_scale_row = valid.select(fx.Float32(_global_f32_at(arg_a_scale, safe_token)), fx.Float32(0.0))
            for ni in range_constexpr(num_acc_n):
                g = fx.Float32(fx.Vector(fx.memref_load_vec(acc_gate[mi][ni]))[ii])
                u = fx.Float32(fx.Vector(fx.memref_load_vec(acc_up[mi][ni]))[ii])
                g = g * a_scale_row * sref_g_f32[ni]
                u = u * a_scale_row * sref_u_f32[ni]
                if const_expr(act == "situv2"):
                    y = _situ_mul_batch(
                        [g],
                        [u],
                        fx.Float32(f32_situ_beta),
                        fx.Float32(f32_situ_beta_rcp),
                        fx.Float32(f32_situ_linbeta),
                        fx.Float32(f32_situ_linbeta_rcp),
                        -fx.Float32(f32_swiglu_limit),
                    )[0]
                else:
                    neg_lim = -fx.Float32(f32_swiglu_limit)
                    g = -((-g).maximumf(neg_lim))
                    u = (-((-u).maximumf(neg_lim))).maximumf(neg_lim)
                    y = _silu_mul_batch([g], [u])[0]
                yb = y.to(fx.BFloat16)
                out_idx = sorted_row * inter_i32 + col_g_list[ni]
                buffer_ops.buffer_store(yb, _raw(out_rsrc), _raw(out_idx), mask=valid)


def compile_gemm1_s16(
    BM=16,
    *,
    D_HIDDEN,
    D_INTER,
    NE,
    TOPK,
    TILE_N=64,
    TILE_K=256,
    act="silu",
    b_cache_mod=2,
    xcd_swizzle=0,
    waves_per_eu=None,
    n_run=None,
    pf=2,
):
    """gemm1.compile_gemm1_a16w4_port restricted to fp8 A x mxfp4 W1, k_wave 1, standard layout, with the PF-deep
    pipeline of _gemm1_body_s16. Same launch signature as gemm1.py's launcher."""
    assert a16wmix_use_k16(), "gemm1_s16 is the gfx942 (K16 / VGPR-staged A) variant"
    _K = D_HIDDEN
    _INTER = D_INTER
    assert _K % TILE_K == 0 and (2 * _INTER) % 256 == 0 and _INTER % TILE_N == 0 and BM % 16 == 0
    assert TILE_N % 64 == 0 and TILE_K % 128 == 0 and pf >= 1
    NUM_N_BLOCKS = _INTER // TILE_N
    if n_run is not None:
        assert 0 < int(n_run) <= NUM_N_BLOCKS
        NUM_N_BLOCKS = int(n_run)
    _a_lds_stages = 2 if (_K // TILE_K) > 1 else 1
    lds_bytes = _a_lds_stages * BM * TILE_K
    assert act in ("silu", "situv2")
    _act_tag = "" if act == "silu" else f"_{act}"
    _bcm_tag = "" if b_cache_mod == 2 else f"_bcm{b_cache_mod}"
    _xcd_tag = f"_xcd{xcd_swizzle}" if xcd_swizzle > 0 else ""
    _wpe_tag = f"_w{waves_per_eu}" if waves_per_eu else ""
    _nr_tag = f"_nr{NUM_N_BLOCKS}" if NUM_N_BLOCKS != _INTER // TILE_N else ""
    name_suffix = (
        f"pf{pf}_afp8{'_kp' if FP8_KPERM else ''}_h{_K}_i{_INTER}_ne{NE}_bm{BM}_tn{TILE_N}_tk{TILE_K}"
        f"{_act_tag}{_bcm_tag}{_xcd_tag}{_wpe_tag}{_nr_tag}"
    )

    @fx.struct
    class SharedStorage:
        raw: fx.Array[fx.Uint8, lds_bytes, 16]

    SharedStorage.__qualname__ += f"_s16g1_{lds_bytes}"

    @flyc.kernel(name=f"gemm1s16_{name_suffix}", known_block_size=[256, 1, 1])
    def gemm1_kernel(
        arg_x: fx.Int64,
        arg_bq: fx.Int64,
        arg_bscale: fx.Int64,
        arg_eids: fx.Int64,
        arg_cumsum: fx.Int64,
        arg_mind: fx.Int64,
        i32_ntok: fx.Int32,
        f32_situ_beta: fx.Float32,
        f32_situ_beta_rcp: fx.Float32,
        f32_situ_linbeta: fx.Float32,
        f32_situ_linbeta_rcp: fx.Float32,
        f32_swiglu_limit: fx.Float32,
        arg_a_scale: fx.Int64,
        arg_sref: fx.Int64,
        arg_out: fx.Int64,
    ):
        lds_raw_ptr = fx.SharedAllocator().allocate(SharedStorage).peek().raw.ptr
        tx_i32 = fx.Int32(gpu.thread_id("x"))
        bx_i32 = fx.Int32(gpu.block_id("x"))
        lane = tx_i32 % fx.Int32(64)
        wave = rocdl.readfirstlane(T.i32, tx_i32 // fx.Int32(64))
        cumsum0 = _global_i32_at(arg_cumsum, fx.Int32(0))
        total_m_blocks = cumsum0 // fx.Int32(BM)
        _max_m = fx.Int32(gpu.grid_dim.x) // fx.Int32(NUM_N_BLOCKS)
        total_m_blocks = fx.Int32(arith.minsi(_raw(total_m_blocks), _raw(_max_m)))
        bound = total_m_blocks * fx.Int32(NUM_N_BLOCKS)
        _NXCD = 8
        _xq = _udiv(bound, _NXCD)
        _xr = _umod(bound, _NXCD)
        _SW = xcd_swizzle

        def _xcd(pid):
            xc = _umod(pid, _NXCD)
            wgid = xc * _xq + fx.Int32(arith.minsi(_raw(xc), _raw(_xr))) + _udiv(pid, _NXCD)
            _ng = fx.Int32(_SW * NUM_N_BLOCKS)
            group_id = wgid // _ng
            first_pid_m = group_id * fx.Int32(_SW)
            remaining_m = total_m_blocks - first_pid_m
            group_size_m = fx.Int32(arith.minsi(_raw(remaining_m), _raw(fx.Int32(_SW))))
            wig = wgid % _ng
            m_block = first_pid_m + (wig % group_size_m)
            n_block = wig // group_size_m
            return m_block * fx.Int32(NUM_N_BLOCKS) + n_block

        if bx_i32 < bound:
            if const_expr(_SW > 0):
                _tile = _xcd(bx_i32)
            else:
                _tile = bx_i32
            _gemm1_body_s16(
                lds_raw_ptr,
                arg_x,
                arg_bq,
                arg_bscale,
                arg_eids,
                arg_mind,
                arg_a_scale,
                arg_sref,
                arg_out,
                _tile,
                lane,
                wave,
                i32_ntok,
                f32_situ_beta,
                f32_situ_beta_rcp,
                f32_situ_linbeta,
                f32_situ_linbeta_rcp,
                f32_swiglu_limit,
                BM=BM,
                TILE_N=TILE_N,
                TILE_K=TILE_K,
                K=_K,
                INTER=_INTER,
                NE=NE,
                act=act,
                b_cache_mod=b_cache_mod,
                N_RUN=NUM_N_BLOCKS,
                PF=pf,
            )

    @flyc.jit
    def launch_gemm1(
        arg_x: fx.Int64,
        arg_bq: fx.Int64,
        arg_bscale: fx.Int64,
        arg_eids: fx.Int64,
        arg_cumsum: fx.Int64,
        arg_mind: fx.Int64,
        i32_ntok: fx.Int32,
        i32_grid: fx.Int32,
        f32_situ_beta: fx.Float32,
        f32_situ_beta_rcp: fx.Float32,
        f32_situ_linbeta: fx.Float32,
        f32_situ_linbeta_rcp: fx.Float32,
        f32_swiglu_limit: fx.Float32,
        arg_a_scale: fx.Int64,
        arg_sref: fx.Int64,
        arg_out: fx.Int64,
        stream: fx.Stream,
    ):
        grid_x = fx.Int64(i32_grid)
        gemm1_kernel(
            arg_x,
            arg_bq,
            arg_bscale,
            arg_eids,
            arg_cumsum,
            arg_mind,
            i32_ntok,
            f32_situ_beta,
            f32_situ_beta_rcp,
            f32_situ_linbeta,
            f32_situ_linbeta_rcp,
            f32_swiglu_limit,
            arg_a_scale,
            arg_sref,
            arg_out,
            value_attrs={"rocdl.waves_per_eu": waves_per_eu} if waves_per_eu else None,
        ).launch(grid=(grid_x, 1, 1), block=(256, 1, 1), stream=stream)

    return launch_gemm1
