# SPDX-License-Identifier: Apache-2.0
# [s16moe] SESSION 16: the a16wmix stage-2 kernel of gemm2.py (fp8 intermediate x mxfp4 W2, routing-weighted atomic bf16
# scatter) for small batches, one CTA per (m-block, group of NG consecutive n-blocks) instead of one per (m-block, n-block)
# (installed by patch_s16moe.py as aiter/ops/flydsl/kernels/moe_2stage_a16wmix/gemm2_s16.py; only a16wmix_s16.py uses it).
#
# Why: at the bounded-replay tail's 128-row batches gemm2.py runs ~6000 CTAs of one 128/256-column tile over K = 288 /
# 576 each; every CTA pays the A-tile gather + barrier, the sorted-row / scale loads and the epilogue around ~2 K steps
# of work. Here the m-block's A rows (the main K tiles and the [kskip] tail) go to LDS once and from there into VGPRs
# once, and the CTA then walks NG n-blocks: the next n-block's W2 dwords and scale dwords are issued before the current
# one is computed, and the e8m0 bytes / fp8 magnitude tables are formed only when a tile is consumed.
# Arithmetic and order per (row, column) = gemm2.py's (main K tiles in order, ku within a tile, then the tail chunks;
# then the a-scale x sref rescale and the same _atomic_bf16_epilog), so only the atomic scatter order differs.
# fp8 A, mxfp4 W2, gfx942 only. LDS = max(A rows, epilogue staging): the A rows are dead once copied to VGPRs.
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import arith, const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec
from aiter.ops.flydsl.kernels.layout_utils import crd2idx

from .gemm2 import _atomic_bf16_epilog
from .utils import (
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
    _global_i32_buffer_tiles,
    _global_i32_buffer_view,
    _global_u8_at,
    _raw,
    a16wmix_use_k16,
    fp8_elem_type,
    lds_acc_bytes_for,
)

__all__ = ["compile_gemm2_s16", "gemm2_s16_grid"]
LDS_LIMIT_BYTES = 64 * 1024


def _gemm2_body_s16(
    lds_raw_ptr,
    arg_a,
    arg_bq,
    arg_bscale,
    arg_eids,
    arg_stids,
    arg_sweights,
    arg_out,
    m_block_idx,
    n_group_idx,
    lane,
    wave,
    i32_M,
    arg_a_scale,
    arg_sref,
    *,
    BM,
    TILE_N,
    TILE_K,
    N_OUT,
    INTER,
    NE,
    NG,
    b_cache_mod=2,
    INTER_VALID=None,
):
    _a_elem = fp8_elem_type()
    KH_TILE_BYTES = TILE_K
    K = INTER
    K_HALF = K // 2
    K_TILES_TOTAL = K // TILE_K if INTER_VALID is None else -(-K // TILE_K)
    m_repeat = BM // 16
    k_unroll = TILE_K // 32
    _k0_count = TILE_K // 128
    _n_per_wave = TILE_N // 4
    num_acc_n = _n_per_wave // 16
    k_blocks16 = KH_TILE_BYTES // 16
    A_SLOT = BM * KH_TILE_BYTES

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
    e = rocdl.readfirstlane(T.i32, _raw(_global_i32_at(arg_eids, m_block_idx)))
    m_row = m_block_idx * fx.Int32(BM)
    expert_off = e * fx.Int32(N_OUT)

    _w_bytes = NE * N_OUT * K_HALF
    w_tiles = _global_i32_buffer_tiles(arg_bq, min(_w_bytes, 0xFFFFFFFF), 4)
    w_copy_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(b_cache_mod), fx.Int32)
    w_reg_lay = fx.make_layout(4, 1)
    _sw_bytes = NE * N_OUT * (scale_k_padded // 32)
    sw_tiles = _global_i32_buffer_tiles(arg_bscale, min(_sw_bytes, 0xFFFFFFFF), 1)
    sw_read_atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(0), fx.Int32)

    _kv = INTER if INTER_VALID is None else INTER_VALID
    _k_tiles_main = K_TILES_TOTAL if _kv == INTER else _kv // TILE_K
    _tail_chunks = 0 if _kv == INTER else (_kv - _k_tiles_main * TILE_K) // 32
    _tail_k = _k_tiles_main * TILE_K

    # ---- A rows -> LDS (gemm2.py's dma_a_tile_to_lds per main K tile, tile kt at kt * A_SLOT) --------------------
    total_threads = 256
    _a_tile_bytes = BM * TILE_K
    x_load_bytes = 16 if _a_tile_bytes >= total_threads * 16 else 8
    bytes_per_thread = _a_tile_bytes // total_threads
    num_x_loads = bytes_per_thread // x_load_bytes
    assert num_x_loads >= 1 and bytes_per_thread % x_load_bytes == 0
    tile_k_dwords = TILE_K // 4
    c_k_div4 = K // 4
    tx_i32 = fx.Int32(gpu.thread_id("x"))
    chunk_i32 = x_load_bytes // 4
    tx_base = tx_i32 * fx.Int32(chunk_i32)
    x_row_local, x_col_dw, x_row_base_div4 = [], [], []
    for i in range_constexpr(num_x_loads):
        tile_idx = tx_base + fx.Int32(i * total_threads * chunk_i32)
        row_local = tile_idx // fx.Int32(tile_k_dwords)
        x_row_local.append(row_local)
        x_col_dw.append(tile_idx % fx.Int32(tile_k_dwords))
        x_row_base_div4.append((m_row + row_local) * fx.Int32(c_k_div4))
    x_buf = _global_i32_buffer_view(arg_a, fx.Int64(0xFFFFFFFF))
    x_dma_tiles4 = fx.logical_divide(x_buf, fx.make_layout(chunk_i32, 1))
    if const_expr(x_load_bytes == 16):
        _buf_copy, _uni_copy = fx.rocdl.BufferCopy128b, fx.UniversalCopy128b
    else:
        _buf_copy, _uni_copy = fx.rocdl.BufferCopy64b, fx.UniversalCopy64b
    x_dma_atom = fx.make_copy_atom(_buf_copy(b_cache_mod), fx.Int32)
    x_lds_store_atom = fx.make_copy_atom(_uni_copy(), fx.Int32)
    _ta_off = _k_tiles_main * A_SLOT
    _ta_row = _tail_chunks * 32
    _a_bytes = _ta_off + BM * _ta_row
    s_x_i32_flat = fx.make_view(fx.recast_iter(fx.Int32, lds_raw_ptr), fx.make_layout(max(_a_bytes, 16) // 4, 1))
    s_x_dma_tiles = fx.logical_divide(s_x_i32_flat, fx.make_layout(chunk_i32, 1))
    s_x_rd_tiles = (
        s_x_dma_tiles if const_expr(chunk_i32 == 2) else fx.logical_divide(s_x_i32_flat, fx.make_layout(2, 1))
    )
    a_copy_atom = fx.make_copy_atom(fx.UniversalCopy64b(), fx.Int32)

    def dma_a_tile_to_lds(kt):
        base_k_div4 = fx.Int32(kt * TILE_K) // fx.Int32(4)
        for i in range_constexpr(num_x_loads):
            col_bytes = x_col_dw[i] * fx.Int32(4)
            col_sw = _a16w4_swizzle_xor16(x_row_local[i], col_bytes, fx.Int32(k_blocks16), enable=True)
            global_byte = (x_row_base_div4[i] + base_k_div4) * fx.Int32(4) + col_sw
            lds_byte = fx.Int32(kt * A_SLOT) + x_row_local[i] * fx.Int32(KH_TILE_BYTES) + col_bytes
            r = fx.make_rmem_tensor(fx.make_layout(chunk_i32, 1), fx.Int32)
            fx.copy(x_dma_atom, fx.slice(x_dma_tiles4, (None, global_byte // fx.Int32(x_load_bytes))), r)
            if const_expr(FP8_KPERM):
                r = fp8_kperm_regs(r, chunk_i32)
            fx.copy(x_lds_store_atom, r, fx.slice(s_x_dma_tiles, (None, lds_byte // fx.Int32(x_load_bytes))))

    row_a_lds = lane_mod_16
    col_base_bytes_L = lane_div_16 * fx.Int32(32)

    def lds_load_a(mi, kt, ku):
        row = row_a_lds + fx.Int32(mi * 16)
        col = col_base_bytes_L + fx.Int32((ku % 4) * 8 + (ku // 4) * 128)
        col_swz = _a16w4_swizzle_xor16(row, col, fx.Int32(k_blocks16), enable=True)
        byte_off = fx.Int32(kt * A_SLOT) + row * fx.Int32(KH_TILE_BYTES) + col_swz
        r = fx.make_rmem_tensor(fx.make_layout(2, 1), fx.Int32)
        fx.copy_atom_call(a_copy_atom, fx.slice(s_x_rd_tiles, (None, byte_off // fx.Int32(8))), r)
        return fx.Vector(fx.memref_load_vec(r)).bitcast(_a_elem)

    if const_expr(_tail_chunks > 0):
        _ta_pieces = max(1, BM * _ta_row // 8)
        x_tiles8 = fx.logical_divide(x_buf, fx.make_layout(2, 1))
        x_copy64 = fx.make_copy_atom(fx.rocdl.BufferCopy64b(b_cache_mod), fx.Int32)
        lds_store64 = fx.make_copy_atom(fx.UniversalCopy64b(), fx.Int32)
        s_ta_tiles8 = fx.logical_divide(s_x_i32_flat, fx.make_layout(2, 1))
        wq_tiles1 = _global_i32_buffer_tiles(arg_bq, min(NE * N_OUT * K_HALF, 0xFFFFFFFF), 1)

    def dma_a_tail_to_lds():
        for i in range_constexpr((_ta_pieces + 255) // 256):
            piece = (tx_i32 + fx.Int32(i * 256)) % fx.Int32(_ta_pieces)
            row = piece // fx.Int32(_ta_row // 8)
            colb = (piece % fx.Int32(_ta_row // 8)) * fx.Int32(8)
            g = (m_row + row) * fx.Int32(K) + fx.Int32(_tail_k) + colb
            r = fx.make_rmem_tensor(fx.make_layout(2, 1), fx.Int32)
            fx.copy(x_copy64, fx.slice(x_tiles8, (None, g // fx.Int32(8))), r)
            if const_expr(FP8_KPERM):
                r = fp8_kperm_regs(r, 2)
            fx.copy(lds_store64, r,
                    fx.slice(s_ta_tiles8, (None, (fx.Int32(_ta_off) + row * fx.Int32(_ta_row) + colb) // fx.Int32(8))))

    def lds_load_a_tail(mi, c):
        row = row_a_lds + fx.Int32(mi * 16)
        byte = fx.Int32(_ta_off + c * 32) + row * fx.Int32(_ta_row) + lane_div_16 * fx.Int32(8)
        r = fx.make_rmem_tensor(fx.make_layout(2, 1), fx.Int32)
        fx.copy_atom_call(a_copy_atom, fx.slice(s_ta_tiles8, (None, byte // fx.Int32(8))), r)
        return fx.Vector(fx.memref_load_vec(r)).bitcast(_a_elem)

    # ---- W2 loads (issued per n-block, consumed later) -------------------------------------------------------------
    def load_b_raw(base_k, n_blk, n_intra):
        raw = []
        for k0i in range_constexpr(_k0_count):
            k0 = (base_k + fx.Int32(k0i * 128)) // fx.Int32(128)
            idx_pack = fx.Int32(
                crd2idx([fx.Int64(n_blk), fx.Int64(k0), fx.Int64(lane_div_16), fx.Int64(n_intra), fx.Int64(0)], layout_b)
            )
            r = fx.make_rmem_tensor(w_reg_lay, fx.Int32)
            fx.copy(w_copy_atom, fx.slice(w_tiles, (None, idx_pack // fx.Int32(16))), r)
            raw.append(r)
        return raw

    def load_b_scale_packed(base_k, mni):
        out = {}
        for ku in range_constexpr(k_unroll):
            _k0_blk = ku // 4
            if _k0_blk in out:
                continue
            adj_ku = base_k // fx.Int32(32) + fx.Int32(_k0_blk * 4) + lane_div_16
            k_pack_sub = (adj_ku // fx.Int32(4)) % fx.Int32(2)
            s_ku = adj_ku // fx.Int32(8)
            idx = (mni * fx.Int32(sc_stride_n0) + s_ku * fx.Int32(sc_stride_k0)
                   + lane_div_16 * fx.Int32(sc_stride_klane) + lane_mod_16)
            out[_k0_blk] = (_buffer_i32_scalar_read(sw_tiles, idx, sw_read_atom), k_pack_sub * fx.Int32(2))
        return out

    def load_b_tail(c, n_blk, n_intra):
        k0 = fx.Int32(_tail_k + (c // 4) * 128) // fx.Int32(128)
        idx_pack = fx.Int32(
            crd2idx([fx.Int64(n_blk), fx.Int64(k0), fx.Int64(c % 4), fx.Int64(n_intra), fx.Int64(0)], layout_b)
        )
        return _buffer_i32_scalar_read(wq_tiles1, idx_pack // fx.Int32(4) + lane_div_16, sw_read_atom)

    def load_b_scale_tail_packed(c, mni):
        g = fx.Int32(_tail_k // 32 + c)
        k_pack_sub = (g // fx.Int32(4)) % fx.Int32(2)
        idx = (mni * fx.Int32(sc_stride_n0) + (g // fx.Int32(8)) * fx.Int32(sc_stride_k0)
               + (g % fx.Int32(4)) * fx.Int32(sc_stride_klane) + lane_mod_16)
        return _buffer_i32_scalar_read(sw_tiles, idx, sw_read_atom), k_pack_sub * fx.Int32(2)

    def scale_byte(pk, n_pack):
        packed, byte_even = pk
        return (n_pack == fx.Int32(0)).select(_e8m0_byte_raw(packed, byte_even),
                                              _e8m0_byte_raw(packed, byte_even + fx.Int32(1)))

    def upconvert_b_fp8(raw_i32, tab):
        return (_fp4_nibble_to_fp8x8_vec_kperm if FP8_KPERM else _fp4_nibble_to_fp8x8_vec)(fx.Int32(raw_i32), *tab)

    def nblock_addr(j):
        by_n = (n_group_idx * fx.Int32(NG) + fx.Int32(j)) * fx.Int32(TILE_N)
        n_tile_base = wave * fx.Int32(_n_per_wave)
        cols, nblk, nintra, mni, npk = [], [], [], [], []
        for ni in range_constexpr(num_acc_n):
            col_g = by_n + n_tile_base + fx.Int32(ni * 16) + lane_mod_16
            cols.append(col_g)
            row_w = expert_off + col_g
            nblk.append(row_w // fx.Int32(16))
            nintra.append(row_w % fx.Int32(16))
            ng = expert_off + by_n + n_tile_base + fx.Int32(ni * 16)
            mni.append(ng // fx.Int32(32))
            npk.append((ng // fx.Int32(16)) % fx.Int32(2))
        return cols, nblk, nintra, mni, npk

    def issue_nblock(j):
        cols, nblk, nintra, mni, npk = nblock_addr(j)
        sref = [_global_u8_at(arg_sref, expert_off + cols[ni]) for ni in range_constexpr(num_acc_n)]
        pk = [[load_b_scale_packed(fx.Int32(kt * TILE_K), mni[ni]) for kt in range_constexpr(_k_tiles_main)]
              for ni in range_constexpr(num_acc_n)]
        raw = [[load_b_raw(fx.Int32(kt * TILE_K), nblk[ni], nintra[ni]) for kt in range_constexpr(_k_tiles_main)]
               for ni in range_constexpr(num_acc_n)]
        t_pk = [[load_b_scale_tail_packed(c, mni[ni]) for c in range_constexpr(_tail_chunks)]
                for ni in range_constexpr(num_acc_n)]
        t_raw = [[load_b_tail(c, nblk[ni], nintra[ni]) for c in range_constexpr(_tail_chunks)]
                 for ni in range_constexpr(num_acc_n)]
        return dict(j=j, npk=npk, sref=sref, pk=pk, raw=raw, t_pk=t_pk, t_raw=t_raw)

    # ---- prologue: the m-block's A rows -> LDS -> VGPRs; first n-block's W2 in flight ------------------------------
    first = issue_nblock(0)
    for kt in range_constexpr(_k_tiles_main):
        dma_a_tile_to_lds(kt)
    if const_expr(_tail_chunks > 0):
        dma_a_tail_to_lds()
    gpu.barrier()
    a_frags = [[[lds_load_a(mi, kt, ku) for ku in range_constexpr(k_unroll)] for kt in range_constexpr(_k_tiles_main)]
               for mi in range_constexpr(m_repeat)]
    a_tail = [[lds_load_a_tail(mi, c) for c in range_constexpr(_tail_chunks)] for mi in range_constexpr(m_repeat)]
    # A-scale of this m-block's rows (per sorted row, like gemm2.py's rescale)
    a_sc = []
    for mi in range_constexpr(m_repeat):
        row_base = m_row + fx.Int32(mi * 16) + lane_div_16 * fx.Int32(4)
        a_sc.append([fx.Float32(_global_f32_at(arg_a_scale, row_base + fx.Int32(v))) for v in range_constexpr(4)])

    mma_atom = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 32, _a_elem))

    def _mma(acc, a8, b8):
        tb = fx.make_rmem_tensor(fx.make_layout(8, 1), _a_elem)
        tb.store(b8)
        ta = fx.make_rmem_tensor(fx.make_layout(8, 1), _a_elem)
        ta.store(a8)
        fx.gemm(mma_atom, acc, ta, tb, acc)

    acc_layout = fx.make_layout(4, 1)
    zero4 = Vec.filled(4, 0.0, fx.Float32)
    lds_acc_base_i32 = fx.Int32(fx.ptrtoint(lds_raw_ptr))
    cur = first
    for j in range_constexpr(NG):
        nxt = issue_nblock(j + 1) if const_expr(j + 1 < NG) else None
        accm = [[fx.make_rmem_tensor(acc_layout, fx.Float32) for _ in range(num_acc_n)] for _ in range(m_repeat)]
        for mi in range_constexpr(m_repeat):
            for ni in range_constexpr(num_acc_n):
                accm[mi][ni].store(zero4)
        for kt in range_constexpr(_k_tiles_main):
            for ni in range_constexpr(num_acc_n):
                tabs = {blk: _fp8_table_select(cur["sref"][ni] - scale_byte(p, cur["npk"][ni]))
                        for blk, p in cur["pk"][ni][kt].items()}
                for ku in range_constexpr(k_unroll):
                    v4 = fx.Vector(fx.memref_load_vec(cur["raw"][ni][kt][ku // 4]))
                    bb = upconvert_b_fp8(v4[ku % 4], tabs[ku // 4])
                    for mi in range_constexpr(m_repeat):
                        _mma(accm[mi][ni], a_frags[mi][kt][ku], bb)
        for ni in range_constexpr(num_acc_n):
            for c in range_constexpr(_tail_chunks):
                tab = _fp8_table_select(cur["sref"][ni] - scale_byte(cur["t_pk"][ni][c], cur["npk"][ni]))
                bb = upconvert_b_fp8(cur["t_raw"][ni][c], tab)
                for mi in range_constexpr(m_repeat):
                    _mma(accm[mi][ni], a_tail[mi][c], bb)
        sref_f32 = [_e8m0_byte_to_f32(cur["sref"][ni], fx.Int32(0)) for ni in range_constexpr(num_acc_n)]
        for mi in range_constexpr(m_repeat):
            for ni in range_constexpr(num_acc_n):
                va = Vec(fx.memref_load_vec(accm[mi][ni]))
                accm[mi][ni].store(
                    Vec.from_elements([va[v] * a_sc[mi][v] * sref_f32[ni] for v in range_constexpr(4)], fx.Float32)
                )
        # LDS: every wave is done with the A rows (j == 0) / with the previous n-block's staged accumulators (j > 0)
        gpu.barrier()
        accm_v = [[accm[i][J].load().ir_value() for J in range(num_acc_n)] for i in range(m_repeat)]
        _atomic_bf16_epilog(
            lds_acc_base_i32, accm_v, arg_out, arg_stids, arg_sweights, m_row,
            n_group_idx * fx.Int32(NG) + fx.Int32(j), wave, lane, i32_M, BM, N_OUT, TILE_N,
        )
        if const_expr(nxt is not None):
            cur = nxt


def gemm2_s16_grid(*, N_OUT, TILE_N, NG, max_m_blocks):
    return int(max_m_blocks) * (N_OUT // TILE_N // NG)


def compile_gemm2_s16(BM=16, *, NE, N_OUT, D_INTER, TILE_N=128, TILE_K=256, NG=4, b_cache_mod=2, waves_per_eu=None,
                      D_INTER_VALID=None):
    """gemm2.compile_gemm2_a16w4_port restricted to fp8 A x mxfp4 W2 (gfx942), NG n-blocks per CTA. Launch signature:
    (a, w2, w2_scale, sorted_expert_ids, cumsum, sorted_token_ids, sorted_weights, M, max_m_blocks, grid, out, a_scale,
    w2_sref, stream) = gemm2.py's."""
    assert a16wmix_use_k16(), "gemm2_s16 is the gfx942 variant"
    _K = D_INTER
    assert N_OUT % (TILE_N * NG) == 0 and BM % 16 == 0 and TILE_N % 64 == 0 and TILE_K % 128 == 0
    _KV = None
    if D_INTER_VALID is not None and 0 < int(D_INTER_VALID) < _K:
        _KV = int(D_INTER_VALID)
        assert _KV % 32 == 0
    else:
        assert _K % TILE_K == 0
    _kv = _K if _KV is None else _KV
    _k_tiles_main = _kv // TILE_K
    _tail = (_kv - _k_tiles_main * TILE_K) // 32
    _a_bytes = _k_tiles_main * BM * TILE_K + BM * _tail * 32
    _lds_bytes = max(_a_bytes, lds_acc_bytes_for(BM, TILE_N), 16)
    if _lds_bytes > LDS_LIMIT_BYTES:
        raise NotImplementedError(f"gemm2_s16 needs {_lds_bytes} B of LDS")
    _num_n_groups = N_OUT // TILE_N // NG
    _name = (f"gemm2s16_ng{NG}_afp8{'_kp' if FP8_KPERM else ''}_ne{NE}_h{N_OUT}_i{_K}_bm{BM}_tn{TILE_N}_tk{TILE_K}"
             + (f"_bcm{b_cache_mod}" if b_cache_mod != 2 else "") + (f"_w{waves_per_eu}" if waves_per_eu else "")
             + (f"_kv{_KV}" if _KV is not None else ""))

    @fx.struct
    class SharedStorage:
        raw: fx.Array[fx.Uint8, _lds_bytes, 16]

    SharedStorage.__qualname__ += f"_s16g2_{_lds_bytes}"

    @flyc.kernel(name=_name, known_block_size=[256, 1, 1])
    def gemm2_kernel(
        arg_a: fx.Int64,
        arg_bq: fx.Int64,
        arg_bscale: fx.Int64,
        arg_eids: fx.Int64,
        arg_cumsum: fx.Int64,
        arg_stids: fx.Int64,
        arg_sweights: fx.Int64,
        i32_M: fx.Int32,
        i32_max_m_blocks: fx.Int32,
        arg_out: fx.Int64,
        arg_a_scale: fx.Int64,
        arg_sref: fx.Int64,
    ):
        lds_raw_ptr = fx.SharedAllocator().allocate(SharedStorage).peek().raw.ptr
        tx_i32 = fx.Int32(gpu.thread_id("x"))
        bx_i32 = fx.Int32(gpu.block_id("x"))
        lane = tx_i32 % fx.Int32(64)
        wave = rocdl.readfirstlane(T.i32, tx_i32 // fx.Int32(64))
        cumsum0 = _global_i32_at(arg_cumsum, fx.Int32(0))
        total_m_blocks = cumsum0 // fx.Int32(BM)
        total_m_blocks = fx.Int32(arith.minsi(_raw(total_m_blocks), _raw(i32_max_m_blocks)))
        bound = total_m_blocks * fx.Int32(_num_n_groups)
        if bx_i32 < bound:
            _gemm2_body_s16(
                lds_raw_ptr, arg_a, arg_bq, arg_bscale, arg_eids, arg_stids, arg_sweights, arg_out,
                bx_i32 // fx.Int32(_num_n_groups), bx_i32 % fx.Int32(_num_n_groups), lane, wave, i32_M,
                arg_a_scale, arg_sref,
                BM=BM, TILE_N=TILE_N, TILE_K=TILE_K, N_OUT=N_OUT, INTER=_K, NE=NE, NG=NG, b_cache_mod=b_cache_mod,
                INTER_VALID=_KV,
            )

    @flyc.jit
    def launch_gemm2(
        arg_a: fx.Int64,
        arg_bq: fx.Int64,
        arg_bscale: fx.Int64,
        arg_eids: fx.Int64,
        arg_cumsum: fx.Int64,
        arg_stids: fx.Int64,
        arg_sweights: fx.Int64,
        i32_M: fx.Int32,
        i32_max_m_blocks: fx.Int32,
        i32_grid: fx.Int32,
        arg_out: fx.Int64,
        arg_a_scale: fx.Int64,
        arg_sref: fx.Int64,
        stream: fx.Stream,
    ):
        grid_x = fx.Int64(i32_grid)
        gemm2_kernel(
            arg_a, arg_bq, arg_bscale, arg_eids, arg_cumsum, arg_stids, arg_sweights, i32_M, i32_max_m_blocks, arg_out,
            arg_a_scale, arg_sref,
            value_attrs={"rocdl.waves_per_eu": waves_per_eu} if waves_per_eu else None,
        ).launch(grid=(grid_x, 1, 1), block=(256, 1, 1), stream=stream)

    return launch_gemm2
