# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# ruff: noqa: B023, I001
"""MegaMoEV2 Stage2 + combine with the transfer done by the SDMA copy engines, for gfx942.

Port of ROCm/aiter#7196 (``stage2_sdma.py`` at 813e428), itself ported from mori's
``examples/cco/python/11_flydsl_mega_moe_sdma``. The protocol is the PR's: a plan kernel gives
every sorted row a slot in a local send buffer ``S`` grouped by origin rank, GEMM2 writes its
weighted rows there instead of into the peers' ``comb_inp``, finished chunks of each rank's run
are put with SDMA into that rank's landing buffer ``R``, and a combine kernel reduces the top-k
rows. What differs on gfx942:

* Rows are bf16 (``row_bytes = 2 * hidden``): gfx942 Stage2 runs ``p2p_quant_type="none"``
  (the fp8 1x32 encode uses the gfx950-only ``cvt_scalef32_pk_fp8_f32``).
* GEMM2 is the instance's own gfx942 Stage2 kernel (same config, same main loop, same
  weighting and bf16 rounding); only the epilogue's destination changes. The 8-wave mxfp8
  GEMM2 of the PR is gfx950-only. Each finished (M-block, N-block) unit bumps its chunk's
  completion counter.
* There is no comm workgroup. The GEMM2 workgroup whose count completes a chunk puts it to
  the peers after its epilogue, the one that ships the call's last chunk sends the signal and
  flag, and the plan pushes the peers' inv entries. A workgroup held for the whole kernel (the
  PR's workgroup 0) slows the persistent gfx942 GEMM2 far beyond its share of slots, and a comm
  kernel on another stream can deadlock: streams can share a hardware queue, and GEMM2 would
  then wait behind a comm kernel that waits for GEMM2.
* Placement: ``S|R``, ``inv`` and the control words live in the mori-shmem symmetric heap
  (IPC-mapped peer VRAM), not in a cco window. On a host kernel built without
  CONFIG_DMABUF_MOVE_NOTIFY a cco window (HIP VMM) shared with peers is pinned into host DRAM
  (mori known issue 1); the shmem heap is not. cco is used only for its SDMA queues and their
  completion signal counters: GEMM2 writes the queue packets itself (``sdma_put``, mori's
  single-lane put inline), and the combine waits with cco's ``wait_signal``.

Three kernels per call on the caller's stream::

    1. plan     out_row per sorted row, idx_send, tile_base, cursor, own inv and the peers'
                inv entries for the rows sent to them; zeroes cdone
    2. gemm2    rows -> S[out_row] (written through); +1 on cdone[chunk] per unit; the unit
                completing a chunk puts it to every peer; after the last chunk, a signal-only
                put and flags[me] on every peer
    3. combine  wait for the peers' flags and SDMA signals, reduce, publish done, counter++

Rows past the end of ``S`` (``OUT_ROW_P2P``) are stored by GEMM2 straight into the origin
rank's ``comb_inp[slot]`` as the default Stage2 does, and that rank's ``inv[slot]`` is set to
``INV_P2P``.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import Int8, T
from flydsl.runtime.device import get_rocm_arch

from .. import communication_ops_utils as comm_ops
from ..mxfp4_gemm_common import global_typed_ptr, lds_typed_ptr, lds_vec_load
from ..tensor_shim import (
    _preload_compiled,
    _run_compiled,
    buf_copy_load,
    buf_copy_store,
    ptr_buf_tensor,
)
from . import envs as _envs
from .gemm2 import (
    _resolve_g2_knobs,
    _spart_output_tile_index,
    gemm2_compute_v2,
    issue_a_load_lds_dt,
    kStages,
)
from .gemm_util import a2_fp8_enabled
from .mega_moe_stage2 import _BUFFER_OFFSET_ABI_BYTES, _stage2_lds_bytes

__all__ = ["MegaMoESdmaStage2", "sdma_stage2_unsupported_reason"]

#: i32 slots between consecutive chunk-completion counters (one 128 B line each).
CDONE_STRIDE = 32
#: ``out_row`` of a valid row past the end of ``S``: written through ``comb_inp``.
OUT_ROW_P2P = -2
#: ``inv`` of a slot whose row is in this rank's ``comb_inp``.
INV_P2P = -2
#: Send-buffer and direct-row stores: sc0|sc1, written through to memory, so a retired
#: store is visible to the copy engine and to the peer without a system-scope release.
SEND_CM = 1 | 16

BLOCK = 256
WAVE = 64
BAR_STRIDE = 16  # i64 slots per tree_barrier counter: one 128 B cache line
BAR_GROUP = 32  # blocks per tree_barrier group
MIN_SBM = 16
_ALIGN = 128

#: i64 control words in the shmem heap, per rank: flags[src] (src's rows for call n have
#: landed here), done[dst] (dst has read call n), the call counter, and signal scratch.
CTL_FLAGS = 0
CTL_DONE = 16
CTL_COUNTER = 32
CTL_SIG = 48
CTL_WORDS = 64

#: i64 slots of the per-instance context table GEMM2 reads its SDMA pointers from (one kernel
#: argument instead of eleven: arguments live across the K loop cost SGPRs).
CTX_OUT_ROW, CTX_SR, CTX_CDONE, CTX_INV_P2P, CTX_CURSOR, CTX_TILE_BASE = 0, 1, 2, 3, 4, 5
CTX_IDX, CTX_SR_P2P, CTX_CTL, CTX_CTL_P2P, CTX_DEV_COMM = 6, 7, 8, 9, 10
#: Per peer: the address of its SDMA queue's device handle, and of this rank's signal slot in its pool.
CTX_QH, CTX_SIGT = 11, 15
CTX_SLOTS = 20

# mori v1.2.5 layouts (include/mori/cco/cco.hpp), for putting without a call into mori: ccoDevComm has
# lsaRank at 12 and its ccoSdmaContext at 168 = {u32 sdmaNumQueue; handle** deviceHandles @ +8;
# u64* signalBuf @ +16; u64** peerSignalPtrs @ +24}. A queue handle is {u32* queueBuf @0; u64* rptr @8;
# u64* wptr @16; u64* doorbell @24; u64* cachedWptr @32; u64* committedWptr @40; u64 cachedHwReadIndex
# @48}. A put is one 32 B COPY_LINEAR unit, plus one 32 B ATOMIC unit (add 1) when it signals.
DEVCOMM_SDMA_OFF = 168
SDMA_QUEUE_BYTES = 256 * 1024
SDMA_UNIT = 32


def _align(n):
    return (n + _ALIGN - 1) // _ALIGN * _ALIGN


def arena_rows(*, max_tok, topk, hidden, send_slack):
    """``(send_rows, recv_rows, row_bytes)`` of the ``S|R`` buffer; raises RuntimeError when
    they do not fit. ``R`` holds what one rank gets back (at most its own routes) and never
    overflows; ``S`` is ``send_slack`` times the even share, capped so that ``S|R`` stays
    inside the 32-bit buffer-resource offset GEMM2 and the combine address it through."""
    row_bytes = 2 * hidden
    recv_rows = _align(max_tok * topk)
    fit = ((1 << 31) - 1 - recv_rows * row_bytes) // row_bytes // _ALIGN * _ALIGN
    send_rows = min(_align(int(max_tok * topk * send_slack)), fit)
    if send_rows < _ALIGN:
        raise RuntimeError(
            f"max_tok_per_rank={max_tok}: the landing buffer alone "
            f"({recv_rows * row_bytes} B) leaves no 32-bit room for a send buffer"
        )
    return send_rows, recv_rows, row_bytes


def _device_trap():
    # s_trap 2 is what llvm.trap lowers to on AMDGPU; it aborts the dispatch.
    llvm.InlineAsmOp(None, [], "s_trap 2", "", has_side_effects=True)


def _store_i64_global(addr_i64, val):
    fx.ptr_store(fx.Int64(val), comm_ops._to_ptr_global(addr_i64, fx.Int64, 8))


def resolve_sdma_targets(dev_comm, rank, npes):
    """Per peer, (address of its queue-0 device handle, address of this rank's signal slot in its
    pool), read from the devComm in device memory. Raises unless the fields it can check match."""
    import ctypes
    import struct

    path = next(ln.split()[-1] for ln in open("/proc/self/maps") if "libamdhip64.so" in ln)
    hip = ctypes.CDLL(path)

    def read(addr, n):
        buf = (ctypes.c_uint8 * n)()
        rc = hip.hipMemcpy(buf, ctypes.c_void_p(addr), ctypes.c_size_t(n), 2)  # device to host
        if rc != 0:
            raise RuntimeError(f"hipMemcpy of the devComm failed: {rc}")
        return bytes(buf)

    raw = read(dev_comm.ptr, DEVCOMM_SDMA_OFF + 32)
    _rank, world, lsa_size, lsa_rank = struct.unpack_from("<iiii", raw, 0)
    nq = struct.unpack_from("<I", raw, DEVCOMM_SDMA_OFF)[0]
    handles_at, _sig, peer_sig_at = struct.unpack_from("<QQQ", raw, DEVCOMM_SDMA_OFF + 8)
    want = (dev_comm.world_size, dev_comm.lsa_size, dev_comm.lsa_rank, dev_comm.sdma_num_queue)
    got = (world, lsa_size, lsa_rank, nq)
    if got != want or lsa_size != npes or lsa_rank != rank or not handles_at or not peer_sig_at:
        raise RuntimeError(f"unexpected mori devComm layout: {got}, expected {want}")
    handles = struct.unpack_from(f"<{lsa_size * nq}Q", read(handles_at, 8 * lsa_size * nq))
    peer_sig = struct.unpack_from(f"<{lsa_size}Q", read(peer_sig_at, 8 * lsa_size))
    targets = []
    for peer in range(npes):
        if peer == rank:
            targets.append((0, 0))
            continue
        if not all(struct.unpack_from("<7Q", read(handles[peer * nq], 56))[:6]):
            raise RuntimeError(f"peer {peer}: SDMA queue handle with a null pointer")
        targets.append((handles[peer * nq], peer_sig[peer] + 8 * lsa_rank * nq))
    return targets


def _load_plain_i64(addr):
    return fx.Int64(global_typed_ptr(addr, T.i64, align=8)[0])


def _store_plain_i32(addr, val):
    fx.ptr_store(fx.Int32(val), comm_ops._to_ptr_global(addr, fx.Int32, 4))


def _store_relaxed_i64(addr, val, scope):
    fx.generic_store(comm_ops._to_ptr_global(addr, fx.Int64, 8), fx.Int64(val),
                     memory_order=fx.AtomicOrdering.Monotonic, syncscope=scope)


def sdma_put(handle, src, dst, nbytes, signal=None):
    """mori's single-lane put (``ccoSdmaPutThread``) inline: reserve a run on the queue, write a
    COPY_LINEAR unit (and an ATOMIC unit adding 1 at ``signal``), wait for the in-order commit, then
    publish wptr, the doorbell and committedWptr. A call into mori's bitcode instead makes GEMM2
    spill ~60 SGPRs around its call sites. One active lane only."""
    run = SDMA_UNIT * (2 if signal is not None else 1)
    queue_buf = _load_plain_i64(handle)
    rptr = _load_plain_i64(handle + fx.Int64(8))
    wptr = _load_plain_i64(handle + fx.Int64(16))
    doorbell = _load_plain_i64(handle + fx.Int64(24))
    reserve = _load_plain_i64(handle + fx.Int64(32))
    committed = _load_plain_i64(handle + fx.Int64(40))
    read_index = _load_plain_i64(handle + fx.Int64(48))
    base = fx.Int64(comm_ops.atomic_add_agent(reserve, fx.Int64(run)))
    end = base + fx.Int64(run)

    @flyc.jit
    def wait_for_room():
        # The ring is never filled completely: wptr == rptr reads as empty to the engine.
        if end - read_index >= fx.Int64(SDMA_QUEUE_BYTES):
            seen = load_i64(rptr, scope=SYS)
            while end - seen >= fx.Int64(SDMA_QUEUE_BYTES):
                seen = load_i64(rptr, scope=SYS)
            _store_relaxed_i64(handle + fx.Int64(48), seen, AGENT)

    wait_for_room()
    ring_mask = fx.Int64(SDMA_QUEUE_BYTES // 4 - 1)
    at = queue_buf + ((base >> fx.Int64(2)) & ring_mask) * fx.Int64(4)
    src, dst = fx.Int64(src), fx.Int64(dst)
    copy = [fx.Int32(1), fx.Int32(fx.Int64(nbytes) - fx.Int64(1)), fx.Int32(0), fx.Int32(src),
            fx.Int32(src >> fx.Int64(32)), fx.Int32(dst), fx.Int32(dst >> fx.Int64(32)), fx.Int32(0)]
    for i in range_constexpr(8):
        _store_plain_i32(at + fx.Int64(4 * i), copy[i])
    if signal is not None:
        at = queue_buf + (((base + fx.Int64(SDMA_UNIT)) >> fx.Int64(2)) & ring_mask) * fx.Int64(4)
        signal = fx.Int64(signal)
        atomic = [fx.Int32(0x5E00000A), fx.Int32(signal), fx.Int32(signal >> fx.Int64(32)), fx.Int32(1),
                  fx.Int32(0), fx.Int32(0), fx.Int32(0), fx.Int32(0)]
        for i in range_constexpr(8):
            _store_plain_i32(at + fx.Int64(4 * i), atomic[i])

    @flyc.jit
    def commit():
        cur = load_i64(committed, scope=AGENT)
        while cur != base:
            rocdl.s_sleep(1)
            cur = load_i64(committed, scope=AGENT)
        rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
        _store_relaxed_i64(wptr, end, AGENT)
        _store_relaxed_i64(doorbell, end, SYS)
        _store_relaxed_i64(committed, end, AGENT)

    commit()


def _uniform_i64(x):
    """A wave-uniform i64 (SGPR) copy of ``x``, as a buffer-resource base needs."""
    return fx.Int64(rocdl.readfirstlane(T.i64, fx.Int64(x).ir_value()))


def _decode(p, *, log2_max_tok, recv_cap, topk, npes):
    """Packed srcmap word -> (valid, dest_pe, dest_lid, slot_k), as the Stage2 epilogue does."""
    t = p & fx.Int32(0x00FFFFFF)
    s = p.shrui(fx.Int32(24)) & fx.Int32(0xFF)
    dest_pe = t >> fx.Int32(log2_max_tok)
    dest_lid = t & fx.Int32((1 << log2_max_tok) - 1)
    valid = (t < fx.Int32(recv_cap)) & (s < fx.Int32(topk)) & (dest_pe < fx.Int32(npes))
    return valid, dest_pe, dest_lid, s


# --- Cross-rank waits -----------------------------------------------------------

#: Polls before a cross-rank wait traps instead of hanging (0: wait forever). Read when a
#: kernel is compiled; a trap aborts the dispatch with the wait's location.
SPIN_POLLS = int(_envs.AITER_MEGA_SDMA_SPIN_POLLS)
SYS = fx.rocdl.SyncScope.OneAs
AGENT = fx.rocdl.SyncScope.AgentOneAs


def load_i64(addr, *, scope, acquire=False):
    """Volatile i64 load at ``addr`` with ``scope`` visibility, for a spin-wait."""
    return fx.Int64(
        fx.generic_load(
            comm_ops._to_ptr_global(addr, fx.Int64, 8),
            volatile=True,
            memory_order=(
                fx.AtomicOrdering.Acquire if acquire else fx.AtomicOrdering.Monotonic
            ),
            syncscope=scope,
        )
    )


@flyc.jit
def spin_until_ge_i64(addr, val, *, scope, acquire=False):
    """Spin until the i64 at ``addr`` reaches ``val``; traps after ``SPIN_POLLS`` polls when set."""
    cur = load_i64(addr, scope=scope, acquire=acquire)
    if const_expr(SPIN_POLLS > 0):
        polls = fx.Int32(0)
        while cur < fx.Int64(val):
            polls = polls + fx.Int32(1)
            if polls >= fx.Int32(SPIN_POLLS):
                _device_trap()
            rocdl.s_sleep(1)
            cur = load_i64(addr, scope=scope, acquire=acquire)
    else:
        while cur < fx.Int64(val):
            rocdl.s_sleep(1)
            cur = load_i64(addr, scope=scope, acquire=acquire)
    return cur


def _ctx(ctx, slot):
    """Slot ``slot`` of the context table at ``ctx``, as a wave-uniform i64."""
    return _uniform_i64(global_typed_ptr(ctx, T.i64, align=8)[slot])


def _peer_addr(table, peer):
    """``table[peer]`` (an i64 array of addresses), as a wave-uniform value."""
    return _uniform_i64(global_typed_ptr(table, T.i64, align=8)[peer])


# --- Kernel 1: plan (ROCm/aiter#7196, unchanged apart from raw done/counter addresses) -----


def tree_barrier(bar_addr, nblocks, tid, bid):
    """All blocks of a resident grid rendezvous with two levels of small atomics; the
    counters are never reset and are i64 (an i32 group counter goes negative after 2^26
    launches)."""
    group = bid // fx.Int32(BAR_GROUP)
    n_groups = (nblocks + fx.Int32(BAR_GROUP - 1)) // fx.Int32(BAR_GROUP)
    size = nblocks - group * fx.Int32(BAR_GROUP)
    size = fx.Int64((size < fx.Int32(BAR_GROUP)).select(size, fx.Int32(BAR_GROUP)))
    fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
    fx.barrier()

    @flyc.jit
    def arrive_and_wait():
        if tid == fx.Int32(0):
            top = bar_addr + fx.Int64(n_groups) * fx.Int64(BAR_STRIDE * 8)
            comm_ops.fence_agent_release()
            old = fx.Int64(
                comm_ops.atomic_add_agent(
                    bar_addr + fx.Int64(group) * fx.Int64(BAR_STRIDE * 8), fx.Int64(1)
                )
            )
            launch = old // size
            if old - launch * size == size - fx.Int64(1):
                comm_ops.atomic_add_agent(top, fx.Int64(1))
            spin_until_ge_i64(
                top, (launch + fx.Int64(1)) * fx.Int64(n_groups), scope=AGENT
            )
            comm_ops.fence_agent_acquire()

    arrive_and_wait()
    fx.barrier()


def build_plan(
    *, SBM, topk, log2_max_tok, recv_cap, npes, rank, epr, total_segments, send_rows
):
    """Kernel 1: give every valid sorted row a stable index in its rank's run; see
    ROCm/aiter#7196 ``build_plan``. ``cursor`` = [rows in the run | send_base | land_off |
    avail] per pe, then a counter of pes whose counted rows differ from ``bigcnt``'s (must
    stay 0). A row sent to a peer also gets its landing row written into that peer's ``inv``.
    Before writing anything it waits until every peer has consumed the previous call
    (``done``), which also covers this rank's previous puts."""
    dec = {
        "log2_max_tok": log2_max_tok,
        "recv_cap": recv_cap,
        "topk": topk,
        "npes": npes,
    }
    if SBM > BLOCK:
        raise ValueError(
            f"plan needs one thread per row of a sort tile: SBM={SBM} > {BLOCK}"
        )
    if BLOCK % npes:
        raise ValueError(f"plan needs npes to divide {BLOCK}, got {npes}")
    GROUPS = BLOCK // npes
    WAVES = BLOCK // WAVE
    OFF_PART = WAVES * npes
    OFF_PREF = OFF_PART + BLOCK
    OFF_NSEND = OFF_PREF + npes
    OFF_SBASE = OFF_NSEND + npes
    OFF_AVAIL = OFF_SBASE + npes
    OFF_LAND = OFF_AVAIL + npes
    lds_bytes = (OFF_LAND + npes) * 4

    @fx.struct
    class PlanShared:
        buf: fx.Array[Int8, lds_bytes, 16]

    # fmt: off
    @flyc.kernel(name=f"mega_moe_sdma942_plan_sbm{SBM}_k{topk}_p{npes}_s{send_rows}_e{epr}x{total_segments}"
                      f"_r{rank}", known_block_size=[BLOCK, 1, 1])
    def plan(arg_stids: fx.Int64, arg_trb: fx.Int64, arg_num_valid: fx.Int64,
        arg_tile_cnt: fx.Int64, arg_tile_base: fx.Int64, arg_cursor: fx.Int64,
        arg_out_row: fx.Int64, arg_idx: fx.Int64, arg_inv: fx.Int64, arg_inv_p2p: fx.Int64,
        arg_cdone: fx.Int64, arg_bar: fx.Int64, arg_over: fx.Int64, arg_done: fx.Int64,
        arg_counter: fx.Int64, arg_bigcnt: fx.Int64, arg_pair_cfg: fx.Int64, arg_parity: fx.Int64,
        i32_nblocks: fx.Int32, i32_cdone_n: fx.Int32):
    # fmt: on
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        gid = bid * fx.Int32(BLOCK) + tid
        stride = i32_nblocks * fx.Int32(BLOCK)
        num_valid = global_typed_ptr(arg_num_valid, T.i32)[0]
        tiles = (num_valid + fx.Int32(SBM - 1)) // fx.Int32(SBM)
        trb = ptr_buf_tensor(arg_trb, fx.Int32)
        stids = ptr_buf_tensor(arg_stids, fx.Int32)
        tile_cnt = ptr_buf_tensor(arg_tile_cnt, fx.Int32)
        tile_base = ptr_buf_tensor(arg_tile_base, fx.Int32)
        out_buf = ptr_buf_tensor(arg_out_row, fx.Int32)
        cdone = ptr_buf_tensor(arg_cdone, fx.Int32)

        lds = fx.SharedAllocator().allocate(PlanShared).peek()
        lds_i32 = fx.Int32(fx.ptrtoint(lds.buf.ptr))

        def lw(i):
            return lds_typed_ptr(lds_i32 + i * fx.Int32(4), T.i32, align=4)

        consumed = load_i64(arg_counter, scope=SYS)
        if (tid < fx.Int32(npes)) & (tid != fx.Int32(rank)):
            spin_until_ge_i64(
                fx.Int64(arg_done) + fx.Int64(tid) * fx.Int64(8),
                consumed,
                scope=SYS,
                acquire=True,
            )
        fx.barrier()

        for g in range(gid, i32_cdone_n, stride):
            cdone[g] = fx.Int32(0)

        cursor_buf = ptr_buf_tensor(arg_cursor, fx.Int32)
        bc = ptr_buf_tensor(arg_bigcnt, fx.Int32)
        parity = fx.Int32(comm_ops.load_i32_system(arg_parity, fx.Int32(0)))
        if tid < fx.Int32(npes):
            row = tid * fx.Int32(total_segments)
            n_send = fx.Int32(0)
            below = fx.Int32(0)
            for dst in range_constexpr(npes):
                if const_expr(dst <= rank):
                    rows = fx.Int32(0)
                    for e in range(fx.Int32(dst * epr), fx.Int32(dst * epr + epr), fx.Int32(1)):
                        rows = rows + fx.Int32(bc[row + e])
                    packed = fx.Int32(comm_ops.load_i32_system(arg_pair_cfg, parity * fx.Int32(npes) + fx.Int32(dst)))
                    enabled = (packed & fx.Int32(1 << 16)) != fx.Int32(0)
                    same = (packed & fx.Int32(0xFF)) == ((packed >> fx.Int32(8)) & fx.Int32(0xFF))
                    members = enabled.select(same.select(fx.Int32(1), fx.Int32(2)), fx.Int32(0))
                    rows = rows + members * fx.Int32(bc[row + fx.Int32(total_segments - npes + dst)])
                    if const_expr(dst == rank):
                        n_send = rows
                    else:
                        below = below + (tid != fx.Int32(dst)).select(rows, fx.Int32(0))
            fx.ptr_store(n_send, lw(fx.Int32(OFF_NSEND) + tid))
            fx.ptr_store(below, lw(fx.Int32(OFF_LAND) + tid))
        fx.barrier()
        if tid == fx.Int32(0):
            sbase = fx.Int32(0)
            for p in range_constexpr(npes):
                n_p = fx.Int32(fx.ptr_load(lw(fx.Int32(OFF_NSEND + p))))
                room = fx.Int32(send_rows) - sbase
                room = (room > fx.Int32(0)).select(room, fx.Int32(0))
                fx.ptr_store(sbase, lw(fx.Int32(OFF_SBASE + p)))
                fx.ptr_store((n_p < room).select(n_p, room), lw(fx.Int32(OFF_AVAIL + p)))
                sbase = sbase + n_p
        fx.barrier()
        if (bid == fx.Int32(0)) & (tid < fx.Int32(npes)):
            cursor_buf[fx.Int32(npes) + tid] = fx.Int32(fx.ptr_load(lw(fx.Int32(OFF_SBASE) + tid)))
            cursor_buf[fx.Int32(2 * npes) + tid] = fx.Int32(fx.ptr_load(lw(fx.Int32(OFF_LAND) + tid)))
            cursor_buf[fx.Int32(3 * npes) + tid] = fx.Int32(fx.ptr_load(lw(fx.Int32(OFF_AVAIL) + tid)))

        lane = tid % fx.Int32(WAVE)
        wave = tid // fx.Int32(WAVE)
        row_ok = tid < fx.Int32(SBM)

        def tile_masks(tile):
            base = trb[tile]
            valid, dest_pe, dest_lid, s = _decode(
                stids[base + row_ok.select(tid, fx.Int32(0))], **dec
            )
            valid = valid & row_ok
            masks = [
                fx.Int64(rocdl.ballot(T.i64, valid & (dest_pe == fx.Int32(p))))
                for p in range_constexpr(npes)
            ]
            if lane == fx.Int32(0):
                for p in range_constexpr(npes):
                    fx.ptr_store(
                        fx.Int32(fx.math.ctpop(masks[p])), lw(wave * fx.Int32(npes) + fx.Int32(p))
                    )
            fx.barrier()
            return valid, dest_pe, dest_lid, s, masks

        for tile in range(bid, tiles, i32_nblocks):
            tile_masks(tile)
            if tid < fx.Int32(npes):
                total = fx.Int32(0)
                for w in range_constexpr(WAVES):
                    total = total + fx.Int32(fx.ptr_load(lw(fx.Int32(w * npes) + tid)))
                tile_cnt[tile * fx.Int32(npes) + tid] = total
            fx.barrier()
        tree_barrier(arg_bar, i32_nblocks, tid, bid)

        if (tiles == fx.Int32(0)) & (bid == fx.Int32(0)) & (tid < fx.Int32(npes)):
            tile_base[tid] = fx.Int32(0)
            cursor_buf[tid] = fx.Int32(0)
            if fx.Int32(fx.ptr_load(lw(fx.Int32(OFF_NSEND) + tid))) != fx.Int32(0):
                comm_ops.atomic_add_agent(fx.Int64(arg_cursor) + fx.Int64(16 * npes), fx.Int32(1))

        idx_buf = ptr_buf_tensor(arg_idx, fx.Int32)
        inv_buf = ptr_buf_tensor(arg_inv, fx.Int32)
        lane_lt = (fx.Int64(1) << fx.Int64(lane)) - fx.Int64(1)
        for tile in range(bid, tiles, i32_nblocks):
            part = fx.Int32(0)
            for e in range(tid, tile * fx.Int32(npes), fx.Int32(BLOCK)):
                part = part + tile_cnt[e]
            fx.ptr_store(part, lw(fx.Int32(OFF_PART) + tid))
            fx.barrier()
            if tid < fx.Int32(npes):
                pre = fx.Int32(0)
                for k in range_constexpr(GROUPS):
                    pre = pre + fx.Int32(fx.ptr_load(lw(fx.Int32(OFF_PART + k * npes) + tid)))
                fx.ptr_store(pre, lw(fx.Int32(OFF_PREF) + tid))
                avail = fx.Int32(fx.ptr_load(lw(fx.Int32(OFF_AVAIL) + tid)))
                tile_base[tile * fx.Int32(npes) + tid] = (pre < avail).select(pre, avail)
                if tile == tiles - fx.Int32(1):
                    total = pre + tile_cnt[tile * fx.Int32(npes) + tid]
                    capped = (total < avail).select(total, avail)
                    tile_base[tiles * fx.Int32(npes) + tid] = capped
                    cursor_buf[tid] = capped
                    if total != fx.Int32(fx.ptr_load(lw(fx.Int32(OFF_NSEND) + tid))):
                        comm_ops.atomic_add_agent(
                            fx.Int64(arg_cursor) + fx.Int64(16 * npes), fx.Int32(1)
                        )
            fx.barrier()

            valid, dest_pe, dest_lid, s, masks = tile_masks(tile)
            g = tile * fx.Int32(SBM) + tid
            if row_ok:
                out_buf[g] = fx.Int32(-1)
            if valid:
                mine = masks[0]
                for p in range_constexpr(1, npes):
                    mine = (dest_pe == fx.Int32(p)).select(masks[p], mine)
                within = fx.Int32(fx.math.ctpop(mine & lane_lt))
                for w in range_constexpr(WAVES):
                    within = within + (fx.Int32(w) < wave).select(
                        fx.Int32(fx.ptr_load(lw(fx.Int32(w * npes) + dest_pe))), fx.Int32(0)
                    )
                place = fx.Int32(fx.ptr_load(lw(fx.Int32(OFF_PREF) + dest_pe))) + within
                if place >= fx.Int32(fx.ptr_load(lw(fx.Int32(OFF_AVAIL) + dest_pe))):
                    out_buf[g] = fx.Int32(OUT_ROW_P2P)
                    comm_ops.atomic_add_agent(arg_over, fx.Int32(1))
                else:
                    out_row = fx.Int32(fx.ptr_load(lw(fx.Int32(OFF_SBASE) + dest_pe))) + place
                    out_buf[g] = out_row
                    slot = dest_lid * fx.Int32(topk) + s
                    idx_buf[out_row] = slot
                    if dest_pe == fx.Int32(rank):
                        inv_buf[slot] = out_row
                    else:
                        inv_peer = fx.Int64(global_typed_ptr(arg_inv_p2p, T.i64, align=8)[dest_pe])
                        land = fx.Int32(fx.ptr_load(lw(fx.Int32(OFF_LAND) + dest_pe)))
                        comm_ops.store_i32_global_system_monotonic(
                            inv_peer + fx.Int64(slot) * fx.Int64(4), fx.Int32(send_rows) + land + place
                        )
            fx.barrier()
        # The peers read these inv entries after this rank's flag; let them land first.
        rocdl.s_waitcnt(vmcnt=0)

    # fmt: off
    @flyc.jit
    def launch(arg_stids: fx.Int64, arg_trb: fx.Int64, arg_num_valid: fx.Int64,
        arg_tile_cnt: fx.Int64, arg_tile_base: fx.Int64, arg_cursor: fx.Int64,
        arg_out_row: fx.Int64, arg_idx: fx.Int64, arg_inv: fx.Int64, arg_inv_p2p: fx.Int64,
        arg_cdone: fx.Int64, arg_bar: fx.Int64, arg_over: fx.Int64, arg_done: fx.Int64,
        arg_counter: fx.Int64, arg_bigcnt: fx.Int64, arg_pair_cfg: fx.Int64, arg_parity: fx.Int64,
        i32_nblocks: fx.Int32, i32_cdone_n: fx.Int32, stream: fx.Stream):
    # fmt: on
        plan(arg_stids, arg_trb, arg_num_valid, arg_tile_cnt, arg_tile_base, arg_cursor,
             arg_out_row, arg_idx, arg_inv, arg_inv_p2p, arg_cdone, arg_bar, arg_over, arg_done,
             arg_counter, arg_bigcnt, arg_pair_cfg, arg_parity, i32_nblocks, i32_cdone_n).launch(
            grid=(i32_nblocks, 1, 1), block=(BLOCK, 1, 1), stream=stream)

    return launch


# --- Kernel 2: the gfx942 Stage2 GEMM2 with its epilogue writing S ----------------------


# fmt: off
def send_epilog(lds_acc_base, accm, n_block_idx, wave, lane, *, BM, BN, npes, topk, log2_max_tok,
    mask_max_tok, recv_cap, comb_inp_nbytes, sr_nbytes, row_bytes, lds_packed_off, lds_weight_off,
    lds_peer_off, lds_orow_off, ctx, scatter_vec):
# fmt: on
    """``p2p_scatter_epilog`` (bf16, f32 CShuffle) with the row going to ``S[out_row]``.

    The weighting and the bf16 rounding are the default epilogue's, so ``S`` holds the bytes
    the default Stage2 stores into the origin rank's ``comb_inp``. ``out_row == OUT_ROW_P2P``
    keeps the default destination and marks the origin rank's ``inv[slot]``; invalid rows and
    ``out_row == -1`` store out of bounds (dropped)."""
    kMChunks = BM // 16
    numAccN = (BN // 4) // 16
    wave_n = BN // 4
    lane_div_16 = lane // 16
    lane_mod_16 = lane % 16
    lds_base_fptr = lds_typed_ptr(lds_acc_base, T.f32)
    fx.barrier()
    for i in range_constexpr(kMChunks):
        row_base = fx.Int32(i * 16) + lane_div_16 * 4
        for J in range_constexpr(numAccN):
            col = wave * fx.Int32(wave_n) + J * 16 + lane_mod_16
            vec = fx.Vector(accm[i][J])
            for v in range_constexpr(4):
                idx = (row_base + v) * BN + col
                lds_base_fptr[idx] = fx.Float32(vec[v])
    fx.barrier()
    s_buf = ptr_buf_tensor(_ctx(ctx, CTX_SR), fx.BFloat16, unit_elems=scatter_vec, num_records_bytes=sr_nbytes)
    for row_iter in range_constexpr(BM // 4):
        row = wave + fx.Int32(row_iter * 4)
        row_byte_off = row * fx.Int32(4)
        p = fx.ptr_load(lds_typed_ptr(fx.Int32(lds_packed_off) + row_byte_off, T.i32, align=4))
        weight = fx.ptr_load(lds_typed_ptr(fx.Int32(lds_weight_off) + row_byte_off, T.f32, align=4))
        orow = fx.ptr_load(lds_typed_ptr(fx.Int32(lds_orow_off) + row_byte_off, T.i32, align=4))
        p = rocdl.readfirstlane(T.i32, p.ir_value())
        weight = rocdl.readfirstlane(T.f32, weight.ir_value())
        orow = fx.Int32(rocdl.readfirstlane(T.i32, orow.ir_value()))
        t = p & fx.Int32(0x00FFFFFF)
        if const_expr(topk <= 8):
            s = p >> fx.Int32(24)
        else:
            s = p.shrui(fx.Int32(24)) & fx.Int32(0xFF)
        dest_pe = t >> fx.Int32(log2_max_tok)
        dest_lid = t & fx.Int32(mask_max_tok)
        valid = (t < fx.Int32(recv_cap)) & (s < fx.Int32(topk)) & (dest_pe < fx.Int32(npes))
        dest_pe_safe = valid.select(dest_pe, fx.Int32(0))
        peer_base = fx.ptr_load(
            lds_typed_ptr(fx.Int32(lds_peer_off) + dest_pe_safe * fx.Int32(8), T.i64, align=8)
        )
        peer_base = rocdl.readfirstlane(T.i64, peer_base.ir_value())
        slot = dest_lid * fx.Int32(topk) + s
        active = lane < fx.Int32(BN // scatter_vec)
        col = active.select(lane * fx.Int32(scatter_vec), fx.Int32(0))
        idx0 = row * fx.Int32(BN) + col
        v8 = fx.Vector(
            lds_vec_load(
                lds_acc_base,
                idx0 * fx.Int32(4),
                fx.Vector.make_type(scatter_vec, fx.Float32),
                fx.Float32,
                align=16,
            )
        )
        weighted_v8 = fx.Vector.from_elements(
            [v8[i] * weight for i in range_constexpr(scatter_vec)],
            fx.Float32,
        )
        pk = weighted_v8.to(fx.BFloat16)
        col_off = n_block_idx * fx.Int32(BN * 2) + col * fx.Int32(2)
        # The row's destination is wave-uniform (one row per wave), so each store is issued only
        # on its own branch; inactive lanes store out of bounds.
        row_s = valid & (orow >= fx.Int32(0))
        row_p2p = valid & (orow == fx.Int32(OUT_ROW_P2P))

        @flyc.jit
        def store_row():
            if row_s:
                s_off = active.select(orow * fx.Int32(row_bytes) + col_off, fx.Int32(sr_nbytes))
                buf_copy_store(s_buf, s_off // fx.Int32(scatter_vec * 2), pk, fx.BFloat16,
                               unit_elems=scatter_vec, cache_modifier=SEND_CM)
            if row_p2p:
                p_off = active.select(slot * fx.Int32(row_bytes) + col_off, fx.Int32(comb_inp_nbytes))
                p_buf = ptr_buf_tensor(peer_base, fx.BFloat16, unit_elems=scatter_vec,
                                       num_records_bytes=comb_inp_nbytes)
                buf_copy_store(p_buf, p_off // fx.Int32(scatter_vec * 2), pk, fx.BFloat16,
                               unit_elems=scatter_vec, cache_modifier=SEND_CM)
                if (n_block_idx == fx.Int32(0)) & (lane == fx.Int32(0)):
                    comm_ops.store_i32_global_system_monotonic(
                        _peer_addr(_ctx(ctx, CTX_INV_P2P), dest_pe_safe) + fx.Int64(slot) * fx.Int64(4),
                        fx.Int32(INV_P2P),
                    )

        store_row()


# fmt: off
def compile_stage2_sdma(*, model_dim: int, inter_dim: int, experts: int, topk: int, rank: int, npes: int,
    max_tok: int, recv_cap: int, comb_inp_nbytes: int, BM: int, BN: int, BK: int, use_nt: bool,
    HIDDEN_MAX: int, INTER_MAX: int, a_dtype: str, SBM: int, persist: bool, cu_num: int, g2_bhoist,
    g2_b2stage: bool, g2_ascale_pf, g2_spart, g2_deep_a_pipeline: bool, persist_strided: bool,
    scatter_vec: int, chunk_tiles: int, sr_nbytes: int, row_bytes: int, send_rows: int,
    ship_word: int, has_pad: bool = False):
# fmt: on
    """The gfx942 fused Stage2 kernel (``compile_mega_moe_stage2``) with ``send_epilog`` and a
    per-unit chunk count. The workgroup whose count completes a chunk puts it to every peer after
    its epilogue; the one that ships the call's last chunk sends the signals and flags. There is
    no comm workgroup: a block held for the whole kernel slows the persistent GEMM2 by far more
    than its share of slots (0.16-0.73 ms at 2048-8192 tokens/rank, EP4 on MI308X). Supports the
    schedules gfx942 configs use: plain, spatial partition, persistent (not skewed); no fixed-slot
    dispatch, no runtime pair skip, f32 CShuffle."""
    arch = str(get_rocm_arch() or "")
    if not arch.startswith("gfx942"):
        raise RuntimeError(f"the gfx942 SDMA Stage2 needs gfx942, got {arch or 'unknown'}")
    assert max_tok > 0 and (max_tok & (max_tok - 1)) == 0, "max_tok must be power of two"
    assert model_dim % BN == 0 and HIDDEN_MAX % BN == 0
    assert INTER_MAX % BK == 0
    if BM not in (16, 32, 64, 128) or SBM % BM:
        raise AssertionError(f"BM={BM} SBM={SBM}")
    if scatter_vec not in (8, 16) or BN % scatter_vec:
        raise ValueError("Stage2 scatter_vec must be 8 or 16 and divide BN")
    if persist and cu_num <= 0:
        raise AssertionError(f"persist=True requires cu_num>0, got {cu_num}")
    if g2_deep_a_pipeline and not g2_b2stage:
        raise AssertionError("g2_deep_a_pipeline requires g2_b2stage=True")
    if not 0 < comb_inp_nbytes < _BUFFER_OFFSET_ABI_BYTES or not 0 < sr_nbytes < _BUFFER_OFFSET_ABI_BYTES:
        raise ValueError("SDMA Stage2 buffers exceed the 32-bit buffer-resource ABI")
    if npes > 4:
        raise ValueError(f"the SDMA Stage2 is validated for at most 4 ranks, got npes={npes}")
    log2_max_tok = max_tok.bit_length() - 1
    mask_max_tok = max_tok - 1
    g2_bhoist, g2_ascale_pf, g2_spart, g2_group_num, g2_m01, _ = _resolve_g2_knobs(
        g2_bhoist, g2_ascale_pf, g2_spart, False, False
    )
    is_f8 = a_dtype == "fp8"
    aStages = 4 if g2_deep_a_pipeline else kStages + 1
    KH_TILE_A = BK // (1 if is_f8 else 2)
    compute_lds_bytes = _stage2_lds_bytes(BM, BN, BK, a_dtype, aStages, False)
    lds_packed_off = compute_lds_bytes
    lds_weight_off = lds_packed_off + BM * 4
    lds_peer_off = lds_weight_off + BM * 4
    lds_orow_off = lds_peer_off + npes * 8
    lds_prev_off = lds_orow_off + BM * 4  # chunk of the unit whose count is still pending, or -1
    lds_ship_off = lds_prev_off + 4  # chunk this workgroup completed and has yet to put, or -1
    lds_bytes = lds_prev_off + 16
    if lds_bytes > 64 * 1024:
        raise ValueError(f"Stage2 LDS use {lds_bytes} exceeds 64 KiB")
    _expert_offset = rank * experts
    MB_PER_CHUNK_ROWS = SBM * chunk_tiles
    MB_PER_TILE = SBM // BM
    @fx.struct
    class SharedStorage:
        buf: fx.Array[Int8, lds_bytes, 16]

    A2_FP8 = a2_fp8_enabled() and is_f8
    kernel_name = (
        f"megamoe_stage2_sdma942gs"
        f"_t{BM}x{BN}x{BK}_sbm{SBM}_{a_dtype}_nt{int(use_nt)}"
        f"_p{int(persist)}cu{cu_num}s{int(persist_strided)}_pad{int(has_pad)}"
        f"_bh{int(g2_bhoist)}b2{int(g2_b2stage)}apf{int(g2_ascale_pf)}"
        f"da{int(g2_deep_a_pipeline)}sp{g2_group_num}x{g2_m01}_sv{scatter_vec}"
        f"_ct{chunk_tiles}_rb{row_bytes}_s{send_rows}_p{npes}_r{rank}{'_a2f8' if A2_FP8 else ''}"
    )

    # fmt: off
    @flyc.kernel(name=kernel_name, known_block_size=[256, 1, 1])
    def kernel_sdma(arg_aq: fx.Int64, arg_ascale: fx.Int64, arg_bq: fx.Int64, arg_bscale: fx.Int64,
        arg_eids: fx.Int64, arg_cumsum: fx.Int64, arg_stids: fx.Int64,
        arg_sweights: fx.Int64, arg_trb: fx.Int64, arg_p2p_comb_inp: fx.Int64,
        i32_max_m_blocks: fx.Int32, i32_inter: fx.Int32, i32_hidden: fx.Int32, i32_kpad: fx.Int32,
        i32_npad: fx.Int32, arg_w2_sref: fx.Int64, arg_ctx: fx.Int64):
    # fmt: on
        tx_i32 = fx.thread_idx.x
        lane = tx_i32 % fx.Int32(64)
        wave = rocdl.readfirstlane(T.i32, tx_i32 // fx.Int32(64))
        num_n_blocks = fx.Int32(i32_hidden) // fx.Int32(BN)
        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        lds_base_i32 = fx.Int32(fx.ptrtoint(lds.buf.ptr))

        bx_i32 = fx.block_idx.x
        k_bytes = fx.Int32(i32_inter) // fx.Int32(1 if is_f8 else 2)
        trb_buf = ptr_buf_tensor(arg_trb, fx.Int32)
        stids_buf = ptr_buf_tensor(arg_stids, fx.Int32)
        sweights_buf = ptr_buf_tensor(arg_sweights, fx.Float32)
        p2p_table = ptr_buf_tensor(arg_p2p_comb_inp, fx.Int64)
        if tx_i32 < fx.Int32(npes):
            peer_base = p2p_table[tx_i32]
            fx.ptr_store(
                peer_base,
                lds_typed_ptr(fx.Int32(lds_peer_off) + tx_i32 * fx.Int32(8), T.i64, align=8),
            )
        prev_ptr = lds_typed_ptr(fx.Int32(lds_prev_off), T.i32, align=4)
        ship_ptr = lds_typed_ptr(fx.Int32(lds_ship_off), T.i32, align=4)
        if tx_i32 == fx.Int32(0):
            fx.ptr_store(fx.Int32(-1), prev_ptr)
            fx.ptr_store(fx.Int32(-1), ship_ptr)
        cumsum0 = global_typed_ptr(arg_cumsum, T.i32)[0]
        total_tiles = (cumsum0 + fx.Int32(SBM - 1)) // fx.Int32(SBM)
        total_m_blocks = (cumsum0 + fx.Int32(BM - 1)) // fx.Int32(BM)
        n_chunks = (total_tiles + fx.Int32(chunk_tiles - 1)) // fx.Int32(chunk_tiles)

        def chunk_tile_range(ci):
            t0 = ci * fx.Int32(chunk_tiles)
            t1 = t0 + fx.Int32(chunk_tiles)
            return t0, (t1 < total_tiles).select(t1, total_tiles)

        def ship_final():
            """A signal-only put, then flags[me] = the call number, to every peer. Runs once every
            data put of the call is queued; a queue completes in order, so the signal follows them."""
            ctl = _ctx(arg_ctx, CTX_CTL)
            phase = load_i64(fx.Int64(ctl) + fx.Int64(CTL_COUNTER * 8), scope=SYS) + fx.Int64(1)
            for peer in range_constexpr(npes):
                if const_expr(peer != rank):
                    ctl_peer = _peer_addr(_ctx(arg_ctx, CTX_CTL_P2P), fx.Int32(peer))
                    sdma_put(_ctx(arg_ctx, CTX_QH + peer), fx.Int64(ctl) + fx.Int64((CTL_SIG + peer) * 8),
                             ctl_peer + fx.Int64((CTL_SIG + rank) * 8), fx.Int64(4),
                             signal=_ctx(arg_ctx, CTX_SIGT + peer))
                    comm_ops.store_i64_global_system(
                        ctl_peer + fx.Int64((CTL_FLAGS + rank) * 8), phase
                    )

        def ship_pending():
            """Thread 0: put the chunk this workgroup completed into every peer's R, count it as
            shipped, and send the signals and flags if it was the call's last."""
            if tx_i32 == fx.Int32(0):
                ci = fx.Int32(fx.ptr_load(ship_ptr))
                if ci >= fx.Int32(0):
                    fx.ptr_store(fx.Int32(-1), ship_ptr)
                    t0, t1 = chunk_tile_range(ci)
                    tile_base_buf = ptr_buf_tensor(_ctx(arg_ctx, CTX_TILE_BASE), fx.Int32)
                    cursor_buf = ptr_buf_tensor(_ctx(arg_ctx, CTX_CURSOR), fx.Int32)
                    sr_mine = _ctx(arg_ctx, CTX_SR)
                    rb = fx.Int64(row_bytes)
                    for peer in range_constexpr(npes):
                        if const_expr(peer != rank):
                            run0 = cursor_buf[fx.Int32(npes + peer)]
                            land0 = fx.Int32(send_rows) + cursor_buf[fx.Int32(2 * npes + peer)]
                            lo = tile_base_buf[t0 * fx.Int32(npes) + fx.Int32(peer)]
                            hi = tile_base_buf[t1 * fx.Int32(npes) + fx.Int32(peer)]
                            sr_peer = _peer_addr(_ctx(arg_ctx, CTX_SR_P2P), fx.Int32(peer))
                            if hi > lo:
                                sdma_put(_ctx(arg_ctx, CTX_QH + peer),
                                         sr_mine + (fx.Int64(run0) + fx.Int64(lo)) * rb,
                                         sr_peer + (fx.Int64(land0) + fx.Int64(lo)) * rb,
                                         fx.Int64(hi - lo) * rb)
                    shipped = fx.Int32(comm_ops.atomic_add_agent(
                        _ctx(arg_ctx, CTX_CDONE) + fx.Int64(ship_word * 4), fx.Int32(1)
                    ))
                    if shipped + fx.Int32(1) == n_chunks:
                        ship_final()

        def publish_prev():
            """Count the previous unit toward its chunk. Its stores are written through and have
            retired by now: the caller waited for vmcnt 0 after this unit's K loop. Returns, on
            thread 0, the chunk and the counter before the add; the caller tests for completion
            after the epilogue, so the atomic's round trip overlaps it."""
            pv = fx.Int32(-1)
            od = fx.Int32(-1)
            if tx_i32 == fx.Int32(0):
                prev = fx.Int32(fx.ptr_load(prev_ptr))
                if prev >= fx.Int32(0):
                    od = fx.Int32(comm_ops.atomic_add_agent(
                        _ctx(arg_ctx, CTX_CDONE) + fx.Int64(prev) * fx.Int64(CDONE_STRIDE * 4),
                        fx.Int32(1),
                    ))
                    pv = prev
            return pv, od

        def mark_if_complete(pv, od):
            if (tx_i32 == fx.Int32(0)) & (pv >= fx.Int32(0)):
                t0, t1 = chunk_tile_range(pv)
                mb_hi = t1 * fx.Int32(MB_PER_TILE)
                mb_hi = (mb_hi < total_m_blocks).select(mb_hi, total_m_blocks)
                if od + fx.Int32(1) == (mb_hi - t0 * fx.Int32(MB_PER_TILE)) * num_n_blocks:
                    fx.ptr_store(pv, ship_ptr)

        def issue_all_a_loads(m_row0):
            for slot in range_constexpr(kStages):
                issue_a_load_lds_dt(arg_aq, lds_base_i32, slot, slot, m_row0, wave, lane,
                    is_f8, KH_TILE_A, k_bytes, BM=BM)

        def run_unit(unit_bx, m_block_idx):
            m_row = m_block_idx * fx.Int32(BM)
            sort_block_idx = m_row // fx.Int32(SBM)
            row_in_sort_block = m_row - sort_block_idx * fx.Int32(SBM)
            srcmap_row_base = trb_buf[sort_block_idx] + row_in_sort_block
            if tx_i32 < fx.Int32(BM):
                sorted_pos = srcmap_row_base + tx_i32
                packed = stids_buf[sorted_pos]
                weight = sweights_buf[sorted_pos]
                orow = global_typed_ptr(_ctx(arg_ctx, CTX_OUT_ROW), T.i32)[m_row + tx_i32]
                fx.ptr_store(packed, lds_typed_ptr(fx.Int32(lds_packed_off) + tx_i32 * fx.Int32(4), T.i32, align=4))
                fx.ptr_store(weight, lds_typed_ptr(fx.Int32(lds_weight_off) + tx_i32 * fx.Int32(4), T.f32, align=4))
                fx.ptr_store(orow, lds_typed_ptr(fx.Int32(lds_orow_off) + tx_i32 * fx.Int32(4), T.i32, align=4))
            # fmt: off
            accm_vecs, m_row, n_block_idx, _n_out_rt = gemm2_compute_v2(lds_base_i32, arg_ascale, arg_bq,
                arg_bscale, arg_eids, arg_aq, i32_max_m_blocks, unit_bx, lane, wave, i32_inter, i32_hidden,
                i32_kpad, i32_npad, BM=BM, BN=BN, BK=BK, use_nt=use_nt, INTER_MAX=INTER_MAX, aStages=aStages,
                a_dtype=a_dtype, has_pad=has_pad, SBM=SBM, g2_bhoist=g2_bhoist, g2_b2stage=g2_b2stage,
                g2_ascale_pf=g2_ascale_pf, g2_deep_a_pipeline=g2_deep_a_pipeline,
                expert_offset=_expert_offset, w2_sref=arg_w2_sref if A2_FP8 else None)
            # The previous unit's stores drained during this unit's K loop: count it now
            # instead of stalling on them right after its epilogue.
            rocdl.s_waitcnt(vmcnt=0)
            fx.barrier()
            pub = publish_prev()
            send_epilog(lds_base_i32, accm_vecs, n_block_idx, wave, lane, BM=BM, BN=BN, npes=npes,
                topk=topk, log2_max_tok=log2_max_tok, mask_max_tok=mask_max_tok, recv_cap=recv_cap,
                comb_inp_nbytes=comb_inp_nbytes, sr_nbytes=sr_nbytes, row_bytes=row_bytes,
                lds_packed_off=lds_packed_off, lds_weight_off=lds_weight_off, lds_peer_off=lds_peer_off,
                lds_orow_off=lds_orow_off, ctx=arg_ctx, scatter_vec=scatter_vec)
            # fmt: on
            if tx_i32 == fx.Int32(0):
                fx.ptr_store((m_block_idx * fx.Int32(BM)) // fx.Int32(MB_PER_CHUNK_ROWS), prev_ptr)
            mark_if_complete(pub[0], pub[1])
            ship_pending()

        def run_any_unit(unit_bx, m_block_idx):
            issue_all_a_loads(m_block_idx * fx.Int32(BM))
            rocdl.sched_barrier(0)
            run_unit(unit_bx, m_block_idx)

        if const_expr(not persist and g2_spart <= 0):
            bound = total_m_blocks * fx.Int32(num_n_blocks)
            if fx.Int32(bx_i32) < bound:
                run_any_unit(bx_i32, bx_i32 // num_n_blocks)
        elif const_expr(not persist):
            bound = total_m_blocks * fx.Int32(num_n_blocks)
            if fx.Int32(bx_i32) < bound:
                m_block_idx, n_block_idx = _spart_output_tile_index(
                    bx_i32, total_m_blocks, num_n_blocks, g2_group_num, g2_m01
                )
                unit_bx = m_block_idx * fx.Int32(num_n_blocks) + n_block_idx
                run_any_unit(unit_bx, m_block_idx)
        else:
            m_slot = bx_i32 // fx.Int32(num_n_blocks)
            n_block = bx_i32 - m_slot * fx.Int32(num_n_blocks)
            if const_expr(persist_strided):
                diff = total_m_blocks - m_slot
                rem = (diff > fx.Int32(0)).select(diff, fx.Int32(0))
                n_iters = (rem + fx.Int32(cu_num - 1)) // fx.Int32(cu_num)
            else:
                tiles_per_slot = (total_m_blocks + fx.Int32(cu_num - 1)) // fx.Int32(cu_num)
                m_tile0 = m_slot * tiles_per_slot
                diff = total_m_blocks - m_tile0
                rem = (diff > fx.Int32(0)).select(diff, fx.Int32(0))
                n_iters = (rem < tiles_per_slot).select(rem, tiles_per_slot)
            for _it in range(fx.Int32(0), n_iters, fx.Int32(1)):
                if const_expr(persist_strided):
                    m_block = m_slot + fx.Int32(_it) * fx.Int32(cu_num)
                else:
                    m_block = m_tile0 + fx.Int32(_it)
                unit_bx = m_block * fx.Int32(num_n_blocks) + n_block
                fx.barrier()
                if fx.Int32(m_block) < total_m_blocks:
                    run_any_unit(unit_bx, m_block)
        rocdl.s_waitcnt(vmcnt=0)
        fx.barrier()
        pub = publish_prev()
        mark_if_complete(pub[0], pub[1])
        ship_pending()
        if (bx_i32 == fx.Int32(0)) & (tx_i32 == fx.Int32(0)) & (n_chunks <= fx.Int32(0)):
            ship_final()

    # fmt: off
    @flyc.jit
    def launch(arg_aq: fx.Int64, arg_ascale: fx.Int64, arg_bq: fx.Int64, arg_bscale: fx.Int64,
        arg_eids: fx.Int64, arg_cumsum: fx.Int64, arg_stids: fx.Int64,
        arg_sweights: fx.Int64, arg_trb: fx.Int64, arg_p2p_comb_inp: fx.Int64,
        i32_max_m_blocks: fx.Int32, i32_grid_blocks: fx.Int32, i32_inter: fx.Int32, i32_hidden: fx.Int32,
        i32_kpad: fx.Int32, i32_npad: fx.Int32, arg_w2_sref: fx.Int64, arg_ctx: fx.Int64,
        stream: fx.Stream):
    # fmt: on
        num_n_blocks = fx.Int32(i32_hidden) // fx.Int32(BN)
        grid_x = i32_grid_blocks * num_n_blocks
        kernel_sdma(
            arg_aq, arg_ascale, arg_bq, arg_bscale, arg_eids, arg_cumsum, arg_stids, arg_sweights,
            arg_trb, arg_p2p_comb_inp, i32_max_m_blocks, i32_inter, i32_hidden, i32_kpad, i32_npad,
            arg_w2_sref, arg_ctx,
        ).launch(grid=(grid_x, 1, 1), block=(256, 1, 1), stream=stream)

    return launch


# --- Kernel 3: combine (bf16 rows) -------------------------------------------------------


def build_combine(*, npes, rank, hidden, topk, send_rows, recv_rows, row_bytes, comb_inp_nbytes):
    """Wait for every peer's flag and SDMA completion signal, then ``out[t] = sum_k row(inv[
    t*topk+k])`` as the default bf16 combine computes it (f32 of slot 0, plus f32 of each
    further slot in k order, one bf16 rounding; a slot with no row adds +0), the row being
    a landing row of ``S|R`` or ``comb_inp[slot]`` for ``INV_P2P``. Read ``inv`` slots are
    reset to -1; the last block publishes ``done`` to every peer and advances the counter."""
    import mori.cco.device.flydsl as cco

    if hidden % 8:
        raise ValueError(f"bf16 rows need hidden % 8 == 0, got {hidden}")
    units = hidden // 8  # 16-byte units of a row
    chunks = (units + BLOCK - 1) // BLOCK
    sr_units = (send_rows + recv_rows) * row_bytes // 16
    ci_units = comb_inp_nbytes // 16
    row_units = row_bytes // 16

    # fmt: off
    @flyc.kernel(name=f"mega_moe_sdma942_combine_p{npes}_s{send_rows}r{recv_rows}_h{hidden}_k{topk}_r{rank}",
                 known_block_size=[BLOCK, 1, 1])
    def combine(arg_sr: fx.Int64, arg_inv: fx.Int64, arg_out: fx.Int64, arg_comb_inp: fx.Int64,
        arg_ctl: fx.Int64, arg_ctl_p2p: fx.Int64, arg_fin: fx.Int64, arg_dev_comm: fx.Int64,
        i32_nblocks: fx.Int32, i32_tokens: fx.Int32):
    # fmt: on
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        counter_addr = fx.Int64(arg_ctl) + fx.Int64(CTL_COUNTER * 8)
        phase = load_i64(counter_addr, scope=SYS) + fx.Int64(1)
        if (tid < fx.Int32(npes)) & (tid != fx.Int32(rank)):
            spin_until_ge_i64(
                fx.Int64(arg_ctl) + fx.Int64(CTL_FLAGS * 8) + fx.Int64(tid) * fx.Int64(8),
                phase, scope=SYS, acquire=True,
            )
            cco.DevComm(arg_dev_comm).sdma().wait_signal(tid, 0, phase)
            comm_ops.fence_system_acquire()
        fx.barrier()

        inv_buf = ptr_buf_tensor(arg_inv, fx.Int32)
        sr = ptr_buf_tensor(_uniform_i64(arg_sr), fx.Int32, unit_elems=4,
                            num_records_bytes=sr_units * 16)
        ci = ptr_buf_tensor(_uniform_i64(arg_comb_inp), fx.Int32, unit_elems=4,
                            num_records_bytes=ci_units * 16)
        out = ptr_buf_tensor(arg_out, fx.Int32, unit_elems=4)

        def to_f32(raw4):
            return fx.Vector(raw4).bitcast(fx.BFloat16).to(fx.Float32)

        for tok in range(bid, i32_tokens, i32_nblocks):
            slots = []
            for k in range_constexpr(topk):
                slots.append(inv_buf[tok * fx.Int32(topk) + fx.Int32(k)])
            for chunk in range_constexpr(chunks):
                u = fx.Int32(chunk * BLOCK) + tid
                if u < fx.Int32(units):
                    raws = []
                    for k in range_constexpr(topk):
                        landed = slots[k] >= fx.Int32(0)
                        direct = slots[k] == fx.Int32(INV_P2P)
                        # An out-of-range buffer load returns 0, so a slot with no row
                        # (or the source it does not use) contributes the bits +0.
                        i_sr = landed.select(slots[k] * fx.Int32(row_units) + u, fx.Int32(sr_units))
                        i_ci = direct.select(
                            (tok * fx.Int32(topk) + fx.Int32(k)) * fx.Int32(row_units) + u,
                            fx.Int32(ci_units),
                        )
                        a = fx.Vector(buf_copy_load(sr, i_sr, fx.Int32, unit_elems=4))
                        b = fx.Vector(buf_copy_load(ci, i_ci, fx.Int32, unit_elems=4))
                        raws.append(a | b)
                    acc = to_f32(raws[0])
                    for k in range_constexpr(1, topk):
                        acc = acc + to_f32(raws[k])
                    buf_copy_store(
                        out, tok * fx.Int32(units) + u,
                        acc.to(fx.BFloat16).bitcast(fx.Int32), fx.Int32, unit_elems=4,
                    )
            fx.barrier()
            if tid < fx.Int32(topk):
                inv_buf[tok * fx.Int32(topk) + tid] = fx.Int32(-1)

        fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
        fx.barrier()
        if tid == fx.Int32(0):
            comm_ops.fence_agent_release()
            old = fx.Int32(comm_ops.atomic_add_agent(arg_fin, fx.Int32(1)))
            if old + fx.Int32(1) == i32_nblocks:
                comm_ops.atomic_add_agent(arg_fin, fx.Int32(0) - i32_nblocks)
                comm_ops.fence_agent_acquire()
                _store_i64_global(counter_addr, phase)
                comm_ops.fence_system_release()
                for peer in range_constexpr(npes):
                    if peer != rank:
                        comm_ops.store_i64_global_system(
                            _peer_addr(arg_ctl_p2p, fx.Int32(peer))
                            + fx.Int64((CTL_DONE + rank) * 8),
                            phase,
                        )

    # fmt: off
    @flyc.jit
    def launch(arg_sr: fx.Int64, arg_inv: fx.Int64, arg_out: fx.Int64, arg_comb_inp: fx.Int64,
        arg_ctl: fx.Int64, arg_ctl_p2p: fx.Int64, arg_fin: fx.Int64, arg_dev_comm: fx.Int64,
        i32_nblocks: fx.Int32, i32_tokens: fx.Int32, stream: fx.Stream):
    # fmt: on
        combine(arg_sr, arg_inv, arg_out, arg_comb_inp, arg_ctl, arg_ctl_p2p, arg_fin, arg_dev_comm,
                i32_nblocks, i32_tokens).launch(
            grid=(i32_nblocks, 1, 1), block=(BLOCK, 1, 1), stream=stream)

    return launch


# --- The host side -----------------------------------------------------------------


def sdma_stage2_unsupported_reason(moe):
    """Why ``moe`` cannot run the gfx942 SDMA Stage2, or None. Static checks only; a mori
    without working SDMA queues is detected when the stage is built."""
    arch = torch.cuda.get_device_properties(moe.dev).gcnArchName.split(":")[0]
    if not arch.startswith("gfx942"):
        return f"this port needs gfx942, got {arch}"
    if moe._a_dtype != "fp8":
        return "needs a8w4 (fp8 activations)"
    if moe._s1_fixed_slot:
        return "needs the compact (indexed) Stage1 dispatch"
    if moe.world_size > 4:
        return f"validated for at most 4 ranks, got world_size={moe.world_size}"
    for e in moe._bundle_plan.entries:
        c = e.config
        if c.p2p_quant != "none":
            return "needs the bf16 Stage2 P2P format"
        if c.stage2.aligned_pair or c.stage2.skew_cu or c.stage2.bf16_lds:
            return "needs the plain fused Stage2 (no aligned pair, skew or bf16 CShuffle)"
        if c.stage1.sort_block_m < MIN_SBM:
            return f"sort_block_m below {MIN_SBM}"
    try:
        arena_rows(
            max_tok=moe.mtpr,
            topk=moe.topk,
            hidden=moe.model_dim,
            send_slack=float(_envs.AITER_MEGA_SDMA_SEND_SLACK),
        )
    except RuntimeError as exc:
        return str(exc)
    try:
        import mori.cco.device.flydsl  # noqa: F401
    except ImportError as exc:
        return f"mori cco device API unavailable: {exc}"
    return None


_G2S_LAUNCH_CACHE = {}


class MegaMoESdmaStage2:
    """Stage2 + combine of one gfx942 ``MegaMoEV2`` with the transfer on the SDMA engines.

    Owns the ``S|R`` buffer, ``inv`` and the control words in the shmem heap, and a cco
    communicator used only for its SDMA queues. ``run`` returns the combined
    ``[max_tok_per_rank, hidden]`` bf16 output. Needs ``MORI_ENABLE_SDMA=1``; construction
    raises RuntimeError on every rank when any rank's communicator connected no SDMA queue.
    """

    def __init__(self, moe, *, chunk_tiles=16, send_slack=4.0):
        import torch.distributed as dist

        if not dist.is_initialized():
            raise RuntimeError("the SDMA Stage2 needs an initialized torch.distributed group")
        if chunk_tiles < 1 or send_slack <= 0:
            raise ValueError(
                f"chunk_tiles={chunk_tiles} and send_slack={send_slack} must be positive"
            )
        self.moe = moe
        self.rank, self.npes = moe.rank, moe.world_size
        self.hidden, self.topk, self.max_tok = moe.model_dim, moe.topk, moe.mtpr
        self.chunk_tiles = int(chunk_tiles)
        self.block_m = None
        self.slot_cap = self.max_tok * self.topk
        self.send_rows, self.recv_rows, self.row_bytes = arena_rows(
            max_tok=self.max_tok, topk=self.topk, hidden=self.hidden, send_slack=send_slack
        )
        self.sr_nbytes = (self.send_rows + self.recv_rows) * self.row_bytes
        self.comb_inp_nbytes = self.max_tok * self.topk * self.row_bytes
        self.epr = moe.epr
        self.bigcnt = moe._s1_dispatch_workspace["bigcnt"]
        self.total_segments = self.bigcnt.numel() // self.npes
        self.comm = None

        import socket

        hosts = [None] * self.npes
        dist.all_gather_object(hosts, socket.gethostname())
        if len(set(hosts)) != 1:
            raise RuntimeError(f"needs every rank on one host, got {sorted(set(hosts))}")

        error = None
        try:
            self._connect()
        except Exception as exc:  # noqa: BLE001 - reported on every rank below
            error = f"rank {self.rank}: {type(exc).__name__}: {exc}"
        errors = [None] * self.npes
        dist.all_gather_object(errors, error)
        errors = [e for e in errors if e is not None]
        if errors:
            self._release()
            raise RuntimeError("; ".join(errors))
        self._build_state()
        torch.cuda.synchronize()
        self.comm.barrier()

    def _connect(self):
        """The cco communicator and its SDMA queues (one per peer). Raises if none connected:
        a put on a communicator without one moves no bytes."""
        import torch.distributed as dist
        from mori.cco import GDA_CONNECTION_NONE, CCODevCommRequirements, Communicator

        uid = [Communicator.get_unique_id() if self.rank == 0 else None]
        dist.broadcast_object_list(uid, src=0)
        self.comm = Communicator.init(self.npes, self.rank, uid[0])
        reqs = CCODevCommRequirements()
        reqs.gda_connection_type = GDA_CONNECTION_NONE
        reqs.gda_signal_count = 0
        reqs.gda_counter_count = 0
        reqs.sdma_queue_count = 1
        self.dev_comm = self.comm.create_dev_comm(reqs)
        queues = getattr(self.dev_comm, "sdma_num_queue", None)
        if queues is None or queues < 1:
            raise RuntimeError(
                "mori too old to report its SDMA queues"
                if queues is None
                else "cco connected no SDMA queue (mori built with BUILD_CCO_SDMA=OFF, "
                "MORI_ENABLE_SDMA unset, or no peer reports SDMA)"
            )
        self.sdma_targets = resolve_sdma_targets(self.dev_comm, self.rank, self.npes)

    def _release(self):
        if self.comm is not None:
            self.comm.close_all_resources()
            self.comm = None

    def _build_state(self):
        import mori.shmem as ms
        from ..flydsl_dispatch_combine_intranode_op import build_p2p_table, mori_shmem_create_tensor

        moe, dev = self.moe, self.moe.dev
        nvm = int(moe._s1_nvm)
        self.max_tiles = nvm // MIN_SBM + 2
        i32 = {"dtype": torch.int32, "device": dev}
        # Symmetric heap, allocated in the same order on every rank.
        self.sr = mori_shmem_create_tensor((self.sr_nbytes,), torch.int8)
        self.inv = mori_shmem_create_tensor((self.slot_cap,), torch.int32)
        self.ctl = mori_shmem_create_tensor((CTL_WORDS,), torch.int64)
        self.inv.fill_(-1)
        self.ctl.zero_()
        torch.cuda.synchronize()
        ms.shmem_barrier_all()
        self.sr_p2p = build_p2p_table(self.sr, self.rank, self.npes, dev)
        self.inv_p2p = build_p2p_table(self.inv, self.rank, self.npes, dev)
        self.ctl_p2p = build_p2p_table(self.ctl, self.rank, self.npes, dev)
        self.out_row = torch.full((nvm + 4 * 128,), -1, **i32)
        self.tile_cnt = torch.zeros(self.max_tiles * self.npes, **i32)
        self.tile_base = torch.zeros((self.max_tiles + 1) * self.npes, **i32)
        self.cursor = torch.zeros(4 * self.npes + 1, **i32)
        # One line per chunk counter, then the shipped-chunks counter; the plan zeroes them all.
        n_chunk_lines = (self.max_tiles + self.chunk_tiles - 1) // self.chunk_tiles + 1
        self.ship_word = n_chunk_lines * CDONE_STRIDE
        self.cdone = torch.zeros(self.ship_word + CDONE_STRIDE, **i32)
        n_cu = torch.cuda.get_device_properties(dev).multi_processor_count
        self.plan_bar = torch.zeros((n_cu // BAR_GROUP + 2) * BAR_STRIDE, dtype=torch.int64, device=dev)
        self.combine_fin = torch.zeros(1, **i32)
        self.overflow = torch.zeros(1, **i32)
        self.idx_send = torch.zeros(self.send_rows, **i32)
        self.out = torch.empty(self.max_tok, self.hidden, dtype=torch.bfloat16, device=dev)
        self.ctx = torch.tensor(
            [self.out_row.data_ptr(), self.sr.data_ptr(), self.cdone.data_ptr(), self.inv_p2p.data_ptr(),
             self.cursor.data_ptr(), self.tile_base.data_ptr(), self.idx_send.data_ptr(),
             self.sr_p2p.data_ptr(), self.ctl.data_ptr(), self.ctl_p2p.data_ptr(), int(self.dev_comm.ptr)]
            + [h for h, _ in self.sdma_targets] + [0] * (CTX_SIGT - CTX_QH - self.npes)
            + [s for _, s in self.sdma_targets] + [0] * (CTX_SLOTS - CTX_SIGT - self.npes),
            dtype=torch.int64, device=dev,
        )
        self.plan_blocks = n_cu
        self.comb_blocks = 2 * n_cu
        self._plans = {}
        self._combine = build_combine(
            npes=self.npes, rank=self.rank, hidden=self.hidden, topk=self.topk,
            send_rows=self.send_rows, recv_rows=self.recv_rows, row_bytes=self.row_bytes,
            comb_inp_nbytes=self.comb_inp_nbytes,
        )

    def _plan_for(self, sbm):
        if sbm < MIN_SBM:
            raise ValueError(f"sort_block_m={sbm} is below the supported minimum {MIN_SBM}")
        if sbm not in self._plans:
            self._plans[sbm] = build_plan(
                SBM=sbm,
                topk=self.topk,
                log2_max_tok=self.max_tok.bit_length() - 1,
                recv_cap=int(self.moe.max_recv),
                npes=self.npes,
                rank=self.rank,
                epr=self.epr,
                total_segments=self.total_segments,
                send_rows=self.send_rows,
            )
        return self._plans[sbm]

    def _plan_args(self, s_fx):
        moe, op = self.moe, self.moe._s1_op
        return (
            fx.Int64(op.srcmap_em.data_ptr()),
            fx.Int64(op.tile_row_base.data_ptr()),
            fx.Int64(op.num_valid.data_ptr()),
            fx.Int64(self.tile_cnt.data_ptr()),
            fx.Int64(self.tile_base.data_ptr()),
            fx.Int64(self.cursor.data_ptr()),
            fx.Int64(self.out_row.data_ptr()),
            fx.Int64(self.idx_send.data_ptr()),
            fx.Int64(self.inv.data_ptr()),
            fx.Int64(self.inv_p2p.data_ptr()),
            fx.Int64(self.cdone.data_ptr()),
            fx.Int64(self.plan_bar.data_ptr()),
            fx.Int64(self.overflow.data_ptr()),
            fx.Int64(self.ctl.data_ptr() + CTL_DONE * 8),
            fx.Int64(self.ctl.data_ptr() + CTL_COUNTER * 8),
            fx.Int64(self.bigcnt.data_ptr()),
            fx.Int64(moe._s1_dispatch_workspace["fanout_pair_config"].data_ptr()),
            fx.Int64(moe._s1_epoch_parity.data_ptr()),
            fx.Int32(self.plan_blocks),
            fx.Int32(self.cdone.numel()),
            s_fx,
        )

    def _combine_args(self, run_tokens, s_fx):
        return (
            fx.Int64(self.sr.data_ptr()),
            fx.Int64(self.inv.data_ptr()),
            fx.Int64(self.out.data_ptr()),
            fx.Int64(self.moe.comb_op.shmem_comb_inp_tok.data_ptr()),
            fx.Int64(self.ctl.data_ptr()),
            fx.Int64(self.ctl_p2p.data_ptr()),
            fx.Int64(self.combine_fin.data_ptr()),
            fx.Int64(self.dev_comm.ptr),
            fx.Int32(self.comb_blocks),
            fx.Int32(run_tokens),
            s_fx,
        )

    def _gemm2_launcher(self, preload):
        """A launcher with ``run_mega_moe_stage2``'s ABI, so ``MegaMoEV2._fused_stage2_call``
        drives the SDMA GEMM2 with exactly the default Stage2's config."""

        # fmt: off
        def launcher(arg_aq, arg_ascale, arg_bq, arg_bscale, arg_eids, arg_cumsum,
            arg_max_expert_tiles, arg_stids, arg_sweights, arg_trb, arg_expert_tile_end,
            arg_count_matrix, arg_pair_config, arg_parity, arg_p2p, row_capacity,
            i32_inter, i32_hidden, stream, *,
            model_dim, inter_dim, experts, topk, rank, npes, max_tok, recv_cap, comb_inp_nbytes, BM, SBM,
            HIDDEN_MAX, INTER_MAX, cu_num, BN=256, BK=256, use_nt=True, g2_bhoist=True, g2_b2stage=False,
            g2_ascale_pf=True, g2_spart=402, g2_deep_a_pipeline=False, persist=False, persist_cu=0,
            persist_strided=False, g2_bf16_lds=False, p2p_quant_type="none", fixed_slot_dispatch=False,
            skew_cu=0, runtime_pair_skip=False, scatter_vec=8, a_dtype="fp8", w2_sref_ptr=0):
        # fmt: on
            if g2_bf16_lds or p2p_quant_type != "none" or fixed_slot_dispatch or skew_cu or runtime_pair_skip:
                raise ValueError("the gfx942 SDMA Stage2 supports only the plain bf16 fused Stage2")
            # A chunk is shipped once all its units are counted, so units must finish in M order:
            # workgroups are dispatched in block order, and a strided persistent walk would leave
            # most chunks incomplete until the end of the kernel.
            persist_strided = False
            launch_cu_num = min(cu_num, persist_cu) if persist and persist_cu > 0 else cu_num
            kw = dict(
                model_dim=model_dim, inter_dim=inter_dim, experts=experts, topk=topk, rank=rank,
                npes=npes, max_tok=max_tok, recv_cap=recv_cap, comb_inp_nbytes=comb_inp_nbytes,
                BM=BM, BN=BN, BK=BK, use_nt=use_nt, HIDDEN_MAX=HIDDEN_MAX, INTER_MAX=INTER_MAX,
                a_dtype=a_dtype, SBM=SBM, persist=persist, cu_num=launch_cu_num, g2_bhoist=g2_bhoist,
                g2_b2stage=g2_b2stage, g2_ascale_pf=g2_ascale_pf, g2_spart=g2_spart,
                g2_deep_a_pipeline=g2_deep_a_pipeline, persist_strided=persist_strided,
                scatter_vec=scatter_vec, chunk_tiles=self.chunk_tiles, sr_nbytes=self.sr_nbytes,
                row_bytes=self.row_bytes, send_rows=self.send_rows, ship_word=self.ship_word,
            )
            key = tuple(sorted(kw.items()))
            launch = _G2S_LAUNCH_CACHE.get(key)
            if launch is None:
                launch = compile_stage2_sdma(**kw)
                _G2S_LAUNCH_CACHE[key] = launch
            max_m_blocks = (row_capacity + BM - 1) // BM
            grid_blocks = launch_cu_num if persist else max_m_blocks
            args = (
                launch, arg_aq, arg_ascale, arg_bq, arg_bscale, arg_eids, arg_cumsum, arg_stids,
                arg_sweights, arg_trb, arg_p2p, fx.Int32(max_m_blocks), fx.Int32(grid_blocks),
                fx.Int32(i32_inter), fx.Int32(i32_hidden), fx.Int32(0), fx.Int32(0),
                fx.Int64(w2_sref_ptr), fx.Int64(self.ctx.data_ptr()), stream,
            )
            return _preload_compiled(*args) if preload else _run_compiled(*args)

        return launcher

    def preload(self):
        """Compile every kernel this instance can launch without dispatching any: a compile
        on the first call reaching a sort block would stall serving at a time that differs
        per rank."""
        s_fx = fx.Stream(torch.cuda.current_stream().cuda_stream)
        seen = set()
        for e in self.moe._bundle_plan.entries:
            config = e.config
            sbm, bm = int(config.stage1.sort_block_m), int(config.stage2.block_m)
            if (sbm, bm, config.stage2) in seen:
                continue
            seen.add((sbm, bm, config.stage2))
            _preload_compiled(self._plan_for(sbm), *self._plan_args(s_fx))
            self.moe._fused_stage2_call(
                self._gemm2_launcher(preload=True), config, s_fx, runtime_pair_skip=False, scatter_vec=8
            )
        _preload_compiled(self._combine, *self._combine_args(self.max_tok, s_fx))

    def run(self, run_tokens, config, stream):
        """Plan, GEMM2 + SDMA (chunks put by the GEMM2 workgroups), combine, all on ``stream``. Returns
        the ``[max_tok_per_rank, hidden]`` output; rows ``[0, run_tokens)`` are valid."""
        bm = int(config.stage2.block_m)
        s_fx = fx.Stream(stream.cuda_stream)
        _run_compiled(self._plan_for(int(config.stage1.sort_block_m)), *self._plan_args(s_fx))
        self.moe._fused_stage2_call(
            self._gemm2_launcher(preload=False), config, s_fx, runtime_pair_skip=False, scatter_vec=8
        )
        _run_compiled(self._combine, *self._combine_args(run_tokens, s_fx))
        self.block_m = bm
        return self.out

    def take_overflow_rows(self):
        """Rows that took the ``comb_inp`` path since the last call (synchronizes). Raises if a
        plan found its row counts differ from the gathered ones."""
        torch.cuda.synchronize()
        rows = int(self.overflow.item())
        self.overflow.zero_()
        bad = int(self.cursor[4 * self.npes].item())
        if bad:
            raise RuntimeError(
                f"rank {self.rank}: {bad} per-rank row counts differ from the gathered route counts"
            )
        return rows

    def close(self):
        """Release the communicator once every peer has read what this rank last sent.
        Collective: every rank calls it after its last call."""
        import logging
        import time

        import torch.distributed as dist

        torch.cuda.synchronize()
        dist.barrier()
        calls = int(self.ctl[CTL_COUNTER].item())
        deadline = time.monotonic() + 30.0
        pending = []
        while True:
            done = self.ctl[CTL_DONE : CTL_DONE + self.npes].tolist()
            pending = [r for r, f in enumerate(done) if r != self.rank and f < calls]
            if not pending or time.monotonic() >= deadline:
                break
            time.sleep(0.001)
        if pending:
            logging.getLogger(__name__).warning(
                "MegaMoE SDMA Stage2 rank %d: peers %s have not read call %d after 30 s",
                self.rank, pending, calls,
            )
        self.comm.barrier()
        self._release()
