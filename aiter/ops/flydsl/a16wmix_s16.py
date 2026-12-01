"""[s16moe] SESSION 16 hook of the gfx942 a16wmix fused MoE (installed by patch_s16moe.py as aiter/ops/flydsl/a16wmix_s16.py;
imported only when AITER_A16WMIX_S16=1 or AITER_A16WMIX_S16_DUMP_DIR is set).

hook(...) returns None (the stock path runs) or the finished [tokens, model_dim] MoE output.

AITER_A16WMIX_S16=1  small-M path for batches of AITER_A16WMIX_S16_MIN_TOKENS..._MAX_TOKENS tokens (default 16..256, i.e. the
    bounded-replay tail's 128 gathered rows) inside an sglang extend forward (AITER_A16WMIX_S16_SCOPE=prefill, the default;
    "any" also takes decode batches -- for microbenchmarks only). The stock pipeline (sorting, stage-1 fp8 quant, gemm1,
    stage-2 fp8 quant, gemm2, the cp4 accumulate hook) with gemm2 on gemm2_s16 (AITER_A16WMIX_S16_G2=1, default: one CTA
    per m-block and ..._G2_NG consecutive n-blocks (default 4), A rows read once, the next n-block's W2 in flight; K tile
    ..._G2_TK, default 256) and optionally gemm1 on gemm1_s16 (..._G1=1: a deeper load pipeline, ..._G1_PF K tiles of W1
    in flight, default 2; measured neutral, off by default). Tile overrides: ..._G1_TN, ..._G2_TN. Both kernels keep the
    stock arithmetic and order, so the output differs from the stock path by the atomic scatter order only. Declines
    (stock path) for anything it does not cover: bf16 stage 1 or 2, an expert mask, the guinterleave layout,
    non-silu/situv2 activations, a non-gfx942 device.
AITER_A16WMIX_S16_CHECK=n  the first n calls also run the stock path (twice on the first) and log max / mean |d| and the
    relative error of the output next to stock vs stock (the bf16 atomic scatter is order-dependent).
AITER_A16WMIX_S16_DUMP_DIR=<dir>  routing dump of small batches: calls with ..._DUMP_MIN_TOKENS <= tokens <= ..._DUMP_MAX_TOKENS
    (default 128 / 128) on device 0, outside graph capture, up to ..._DUMP_COUNT calls (default 240) per process:
    <dir>/d<pid>_<n>.pt = {topk_ids int32, topk_weights fp32, E, inter_dim, intermediate_pad, model_dim, swiglu_limit, act,
    prefill} + hidden_states (bf16) for the first ..._DUMP_HID calls (20). Synchronizes: a diagnostic, not for timing runs.
"""
import functools
import importlib.util
import logging
import os
import sys

import torch

logger = logging.getLogger(__name__)

_ON = os.environ.get("AITER_A16WMIX_S16", "0") == "1"
_SCOPE = os.environ.get("AITER_A16WMIX_S16_SCOPE", "prefill")
_MIN_TOK = int(os.environ.get("AITER_A16WMIX_S16_MIN_TOKENS", "16"))
_MAX_TOK = int(os.environ.get("AITER_A16WMIX_S16_MAX_TOKENS", "256"))
_G1 = os.environ.get("AITER_A16WMIX_S16_G1", "0") == "1"
_G1_PF = int(os.environ.get("AITER_A16WMIX_S16_G1_PF", "2"))
_G1_TN = int(os.environ.get("AITER_A16WMIX_S16_G1_TN", "0") or 0)
_G2_TN = int(os.environ.get("AITER_A16WMIX_S16_G2_TN", "0") or 0)
_G2 = os.environ.get("AITER_A16WMIX_S16_G2", "1") == "1"
_G2_NG = int(os.environ.get("AITER_A16WMIX_S16_G2_NG", "4"))
_G2_TK = int(os.environ.get("AITER_A16WMIX_S16_G2_TK", "256"))
# the stage-2 quant over the real intermediate columns only (a16wmix_s2_quant, bitwise = aiter's on them) and no zero fill
# of the padded ones (gemm2's [kskip] K loop never reads them); needs both skip-pad switches
_S2REAL = os.environ.get("AITER_A16WMIX_S16_S2REAL", "1") == "1"
_SORT_POLICY = int(os.environ.get("AITER_A16WMIX_S16_SORT_POLICY", "-1"))
_CHECK = [int(os.environ.get("AITER_A16WMIX_S16_CHECK", "0") or 0)]
_DUMP_DIR = os.environ.get("AITER_A16WMIX_S16_DUMP_DIR", "")
_DUMP_MIN = int(os.environ.get("AITER_A16WMIX_S16_DUMP_MIN_TOKENS", "128"))
_DUMP_MAX = int(os.environ.get("AITER_A16WMIX_S16_DUMP_MAX_TOKENS", "128"))
_DUMP_COUNT = int(os.environ.get("AITER_A16WMIX_S16_DUMP_COUNT", "240"))
_DUMP_HID = int(os.environ.get("AITER_A16WMIX_S16_DUMP_HID", "20"))
_state = {"dumped": 0, "announced": False, "calls": 0, "declined": {}}
_KPKG = "aiter.ops.flydsl.kernels.moe_2stage_a16wmix"


def _kmod(name):
    """The SESSION 16 kernel module (installed next to gemm1.py; AITER_A16WMIX_S16_KDIR=<dir> loads <dir>/<name>.py under
    the same package for development)."""
    full = f"{_KPKG}.{name}"
    if full in sys.modules:
        return sys.modules[full]
    kdir = os.environ.get("AITER_A16WMIX_S16_KDIR")
    if kdir:
        import aiter.ops.flydsl.kernels.moe_2stage_a16wmix  # noqa: F401 (parent package)

        spec = importlib.util.spec_from_file_location(full, os.path.join(kdir, f"{name}.py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[full] = mod
        spec.loader.exec_module(mod)
        return mod
    return importlib.import_module(full)


def _in_prefill():
    """True inside an extend (prefill) forward of sglang; graph runners force the flag off around decode capture."""
    try:
        from sglang.srt.runtime_context import get_forward

        return bool(get_forward().is_extend_in_batch)
    except Exception:  # noqa: BLE001 - outside sglang (microbenchmarks)
        return False


def _dump(hidden_states, topk_weights, topk_ids, **kw):
    n = _state["dumped"]
    if n >= _DUMP_COUNT or torch.cuda.is_current_stream_capturing():
        return
    if torch.cuda.current_device() != 0:
        return
    tokens = hidden_states.shape[0]
    if not (_DUMP_MIN <= tokens <= _DUMP_MAX):
        return
    _state["dumped"] = n + 1
    rec = {
        "topk_ids": topk_ids.to(torch.int32).cpu(),
        "topk_weights": topk_weights.float().cpu(),
        "prefill": _in_prefill(),
        "model_dim": int(hidden_states.shape[1]),
    }
    for k in ("E", "inter_dim", "intermediate_pad", "swiglu_limit", "act", "block_m", "tile_m", "w1_layout"):
        if k in kw:
            rec[k] = kw[k]
    if n < _DUMP_HID:
        rec["hidden_states"] = hidden_states.to(torch.bfloat16).cpu()
    os.makedirs(_DUMP_DIR, exist_ok=True)
    torch.save(rec, os.path.join(_DUMP_DIR, f"d{os.getpid()}_{n:04d}.pt"))
    if n == 0:
        logger.warning("[s16moe] dumping small MoE batches (%d..%d tokens) to %s", _DUMP_MIN, _DUMP_MAX, _DUMP_DIR)


@functools.cache
def _gfx942():
    try:
        from aiter.jit.utils.chip_info import get_gfx

        return get_gfx() == "gfx942"
    except Exception:  # noqa: BLE001
        return False


def _decline(why):
    d = _state["declined"]
    d[why] = d.get(why, 0) + 1
    if d[why] == 1:
        logger.warning("[s16moe] small-M path declines (%s): stock path", why)
    return None


@functools.cache
def _g1_launcher(BM, D_HIDDEN, D_INTER, NE, topk, TILE_N, TILE_K, act, b_cache_mod, xcd_swizzle, n_run, pf):
    wpe = int(os.environ.get("AITER_A16WMIX_S16_G1_WPE", "0") or 0) or None
    return _kmod("gemm1_s16").compile_gemm1_s16(
        BM, D_HIDDEN=D_HIDDEN, D_INTER=D_INTER, NE=NE, TOPK=topk, TILE_N=TILE_N, TILE_K=TILE_K, act=act,
        b_cache_mod=b_cache_mod, xcd_swizzle=xcd_swizzle, n_run=n_run, pf=pf, waves_per_eu=wpe,
    )


def _gemm1(*, a_fp8, a_scale, w1_sref, w1, w1_scale, sorted_expert_ids, cumsum, m_indices, inter_sorted, tokens, E,
           model_dim, inter_dim, topk, bm, act, situ_beta, situ_linear_beta, swiglu_limit, inter_valid, pad_rows):
    """flydsl_a16w4_gemm1's host logic for fp8 A x mxfp4 W1 (same tile resolution), on gemm1_s16."""
    from .kernels.tensor_shim import _run_compiled
    from .moe_a16wmix_host import resolve_a16wmix_gemm1_config
    from .kernels.moe_2stage_a16wmix.gemm1 import gemm1_a16w4_grid

    o = resolve_a16wmix_gemm1_config(a_dtype="fp8", w_dtype="mxfp4", model_dim=model_dim, inter_dim=inter_dim,
                                     experts=E, topk=topk, tokens=int(tokens), tile_m=bm)
    if o["k_wave"] != 1:  # the stock kernel would sum K slices across waves: another accumulation order
        return False
    b_cache_mod = o["b_nt"]
    xcd = o["xcd_swizzle"]
    tile_k = o["tile_k"]
    tile_n = _G1_TN or o["tile_n"]
    if model_dim % tile_k or inter_dim % tile_n or tile_n % 64:
        return False
    n_run = None
    if inter_valid is not None and 0 < int(inter_valid) < inter_dim:
        n_run = -(-int(inter_valid) // tile_n)
        if n_run >= inter_dim // tile_n:
            n_run = None
    launch = _g1_launcher(bm, model_dim, inter_dim, E, topk, tile_n, tile_k, act, b_cache_mod, xcd, n_run, _G1_PF)
    max_m_blocks = min(int(sorted_expert_ids.numel()), int(m_indices.numel()) // bm)
    grid = gemm1_a16w4_grid(bm, INTER=inter_dim, TILE_N=tile_n, max_m_blocks=max_m_blocks, n_run=n_run)
    if n_run is not None:
        rows = inter_sorted.shape[0] if pad_rows is None else int(pad_rows)
        inter_sorted.view(-1, inter_dim)[:rows, n_run * tile_n:].zero_()
    beta, lbeta = float(situ_beta), float(situ_linear_beta)
    _run_compiled(
        launch, a_fp8.data_ptr(), w1.data_ptr(), w1_scale.data_ptr(), sorted_expert_ids.data_ptr(), cumsum.data_ptr(),
        m_indices.data_ptr(), int(tokens), int(grid), beta, 1.0 / beta, lbeta, 1.0 / lbeta, float(swiglu_limit),
        a_scale.data_ptr(), w1_sref.data_ptr(), inter_sorted.data_ptr(), torch.cuda.current_stream(),
    )
    return True


@functools.cache
def _g2_launcher(BM, NE, N_OUT, D_INTER, TILE_N, TILE_K, NG, b_cache_mod, kv):
    wpe = int(os.environ.get("AITER_A16WMIX_S16_G2_WPE", "0") or 0) or None
    return _kmod("gemm2_s16").compile_gemm2_s16(
        BM, NE=NE, N_OUT=N_OUT, D_INTER=D_INTER, TILE_N=TILE_N, TILE_K=TILE_K, NG=NG, b_cache_mod=b_cache_mod,
        D_INTER_VALID=kv, waves_per_eu=wpe,
    )


def _gemm2(*, inter_q, s2_scale, w2_sref, w2, w2_scale, sorted_expert_ids, cumsum, sorted_ids, sorted_weights, flat_out,
           tokens, E, model_dim, inter_dim, topk, bm, inter_valid):
    """flydsl_a16w4_gemm2's host logic for fp8 A x mxfp4 W2 on gemm2_s16 (NG n-blocks per CTA); False = not covered."""
    from .kernels.tensor_shim import _run_compiled
    from .moe_a16wmix_host import resolve_a16wmix_gemm2_config

    o = resolve_a16wmix_gemm2_config(a_dtype="fp8", w_dtype="mxfp4", model_dim=model_dim, inter_dim=inter_dim,
                                     experts=E, topk=topk, tokens=int(tokens), tile_m=bm)
    tile_n = _G2_TN or o["tile_n"]
    b_nt = o["b_nt"]
    b_cache_mod = (0 if (tokens <= 16 or tokens >= 2048) else 2) if b_nt is None else b_nt
    kv = int(inter_valid) if inter_valid is not None and 0 < int(inter_valid) < inter_dim else None
    tile_k = _G2_TK
    if kv is None and inter_dim % tile_k:
        return False
    if model_dim % (tile_n * _G2_NG) or tile_n % 64 or (kv is not None and kv % 32):
        return False
    try:
        launch = _g2_launcher(bm, E, model_dim, inter_dim, tile_n, tile_k, _G2_NG, b_cache_mod, kv)
    except NotImplementedError:
        return False
    max_m_blocks = min(int(sorted_expert_ids.numel()), int(sorted_ids.numel()) // bm)
    grid = _kmod("gemm2_s16").gemm2_s16_grid(N_OUT=model_dim, TILE_N=tile_n, NG=_G2_NG, max_m_blocks=max_m_blocks)
    _run_compiled(
        launch, inter_q.data_ptr(), w2.data_ptr(), w2_scale.data_ptr(), sorted_expert_ids.data_ptr(), cumsum.data_ptr(),
        sorted_ids.data_ptr(), sorted_weights.data_ptr(), int(tokens), int(max_m_blocks), int(grid), flat_out.data_ptr(),
        s2_scale.data_ptr(), w2_sref.data_ptr(), torch.cuda.current_stream(),
    )
    return True


def run_small_m(hidden_states, w1, w2, topk_weights, topk_ids, *, w1_scale, w2_scale, situ_beta=1.0,
                situ_linear_beta=1.0, swiglu_limit=float("inf"), act="situv2", block_m=32, w1_layout="standard",
                tile_m=None, out=None, expert_mask=None, intermediate_pad=0):
    """fused_moe_a16wmix (a16wmix_fused_moe.py) with gemm1 on gemm1_s16, or None when a precondition fails."""
    from aiter.fused_moe import moe_sorting
    from aiter import dtypes
    from aiter.ops.flydsl import a16wmix_fused_moe as fm
    from aiter.ops.flydsl.a16wmix_fp8_prep import get_sref_u8
    from aiter.ops.flydsl.moe_a16wmix_host import _resolve_ours_tuned, flydsl_a16w4_gemm2
    from aiter.ops.quant import dynamic_per_token_scaled_quant, per_token_quant_hip
    from aiter.ops.shuffle import shuffle_scale_a16w4
    from aiter.utility.fp4_utils import e8m0_shuffle

    if expert_mask is not None:
        return _decline("expert mask")
    if w1_layout != "standard":
        return _decline(f"w1_layout {w1_layout}")
    if act not in ("silu", "situv2"):
        return _decline(f"act {act}")
    if not (fm._fp8_enabled() and fm._fp8_s2_enabled()):
        return _decline("bf16 stage")
    if not _gfx942():
        return _decline("not gfx942")
    tokens, model_dim = hidden_states.shape
    experts = w1.shape[0]
    topk = topk_ids.shape[1]
    inter_dim = int(w2.view(torch.uint8).numel() * 2 // (experts * model_dim))
    bm = int(tile_m if tile_m is not None else block_m)
    _csv = _resolve_ours_tuned(w_dtype="mxfp4", model_dim=model_dim, inter_dim=inter_dim, experts=experts, topk=topk,
                               tokens=tokens, stage=1)
    if tile_m is None and _csv is not None:
        bm = int(_csv["tile_m"])
    sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids, moe_buf = moe_sorting(
        topk_ids.to(torch.int32), topk_weights.to(torch.float32), experts, model_dim, hidden_states.dtype, bm,
        expert_mask=None,
        dispatch_policy=_SORT_POLICY if _SORT_POLICY >= 0 else (2 if (fm._SORT_MP_SMALL and tokens < 32) else 0),
    )
    if num_valid_ids.numel() > 1:
        num_valid_ids = num_valid_ids[:1].contiguous()
    sorted_size = int(sorted_ids.numel())
    inter_sorted = torch.empty(sorted_size, inter_dim, dtype=torch.bfloat16, device=hidden_states.device)
    try:
        w1_sref = get_sref_u8(w1_scale.view(torch.uint8), experts=experts, n_out=2 * inter_dim,
                              k_groups=model_dim // 32, shuffle_fn=lambda t, e: shuffle_scale_a16w4(t, e, False))
        w2_sref = get_sref_u8(w2_scale.view(torch.uint8), experts=experts, n_out=model_dim, k_groups=inter_dim // 32,
                              shuffle_fn=lambda t, e: e8m0_shuffle(t))
    except ValueError:  # the stock path then degrades a stage to bf16
        return _decline("e8m0 residual outside the fp8 tables")
    pre = fm.prequant_provider(hidden_states) if fm.prequant_provider is not None else None
    if fm.prequant_provider is not None:
        fm._note_prequant(pre is not None)
    if pre is not None:
        a_fp8, a_scale = pre
    else:
        a_fp8, a_scale = per_token_quant_hip(fm._contiguous_bf16(hidden_states), quant_dtype=dtypes.fp8)
    cumsum = num_valid_ids.to(torch.int32).contiguous()
    m_indices = sorted_ids.to(torch.int32).contiguous()
    routes = int(topk_ids.numel())
    g1_valid = (inter_dim - int(intermediate_pad)
                if fm._SKIP_PAD_N and intermediate_pad and tokens >= fm._SKIP_PAD_N_MIN_TOKENS else None)
    g2_valid = (inter_dim - int(intermediate_pad)
                if fm._SKIP_PAD_K and intermediate_pad and tokens >= fm._SKIP_PAD_K_MIN_TOKENS else None)
    s2_real = _S2REAL and g1_valid is not None and g1_valid == g2_valid and g1_valid % 32 == 0
    g1_pad_rows = 0 if s2_real else min(routes + min(routes, experts) * (bm - 1), sorted_size)
    ok = _G1 and _gemm1(
        a_fp8=a_fp8.view(torch.uint8), a_scale=a_scale, w1_sref=w1_sref, w1=w1.view(torch.uint8),
        w1_scale=w1_scale.view(torch.uint8), sorted_expert_ids=sorted_expert_ids, cumsum=cumsum, m_indices=m_indices,
        inter_sorted=inter_sorted, tokens=tokens, E=experts, model_dim=model_dim, inter_dim=inter_dim, topk=topk, bm=bm,
        act=act, situ_beta=situ_beta, situ_linear_beta=situ_linear_beta, swiglu_limit=swiglu_limit,
        inter_valid=g1_valid, pad_rows=g1_pad_rows,
    )
    if not ok:  # the stock gemm1 (same tile resolution as fused_moe_a16wmix)
        from aiter.ops.flydsl.moe_a16wmix_host import flydsl_a16w4_gemm1

        flydsl_a16w4_gemm1(
            a_bf16=a_fp8.view(torch.uint8), a_dtype="fp8", a_scale=a_scale, w1_sref=w1_sref, w1_u8=w1.view(torch.uint8),
            w1_scale_u8=w1_scale.view(torch.uint8), sorted_expert_ids=sorted_expert_ids, cumsum_tensor=cumsum,
            m_indices=m_indices, inter_sorted_bf16=inter_sorted, n_tokens=tokens, NE=experts, D_HIDDEN=model_dim,
            D_INTER=inter_dim, topk=topk, tile_m=bm, tile_n=None, tile_k=256, act=act, situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta, swiglu_limit=swiglu_limit, w_dtype="mxfp4", w_layout="standard",
            use_csv_config=False, inter_valid=g1_valid, pad_rows=g1_pad_rows,
        )
    acc = fm.accum_out_provider(hidden_states) if fm.accum_out_provider is not None and out is None else None
    _state["last_acc"] = acc is not None
    if acc is not None:
        out = acc
    flat_out = moe_buf.view(-1) if out is None else out.view(-1)
    if not (fm._SKIP_BUF_ZERO and out is None) and acc is None:
        moe_buf[:tokens].zero_()
    live_max = min(routes + min(routes, experts) * (bm - 1), sorted_size)
    inter_q = torch.empty(sorted_size, inter_dim, dtype=dtypes.fp8, device=hidden_states.device)
    s2_scale = torch.empty(sorted_size, 1, dtype=torch.float32, device=hidden_states.device)
    if s2_real:  # rows < num_valid, columns < the real inter: the padded columns are never read
        from aiter.ops.flydsl.a16wmix_s2_quant import s2_quant

        s2_quant(inter_q[:live_max, :g1_valid], inter_sorted[:live_max, :g1_valid], s2_scale[:live_max], num_valid_ids)
    elif fm._S2Q and tokens >= fm._S2Q_MIN_TOKENS:
        from aiter.ops.flydsl.a16wmix_s2_quant import s2_quant

        s2_quant(inter_q[:live_max], inter_sorted[:live_max], s2_scale[:live_max], num_valid_ids)
    else:
        dynamic_per_token_scaled_quant(inter_q[:live_max], inter_sorted[:live_max], s2_scale[:live_max],
                                       num_rows=num_valid_ids)
    ok = _G2 and _gemm2(
        inter_q=inter_q.view(torch.uint8), s2_scale=s2_scale, w2_sref=w2_sref, w2=w2.view(torch.uint8),
        w2_scale=w2_scale.view(torch.uint8), sorted_expert_ids=sorted_expert_ids, cumsum=cumsum, sorted_ids=m_indices,
        sorted_weights=sorted_weights, flat_out=flat_out, tokens=tokens, E=experts, model_dim=model_dim,
        inter_dim=inter_dim, topk=topk, bm=bm, inter_valid=g2_valid,
    )
    if not ok:
        flydsl_a16w4_gemm2(
            inter_sorted_bf16=inter_q.view(torch.uint8), a_dtype="fp8", a_scale=s2_scale, w2_sref=w2_sref,
            w2_u8=w2.view(torch.uint8), w2_scale_u8=w2_scale.view(torch.uint8), sorted_expert_ids=sorted_expert_ids,
            cumsum_tensor=cumsum, sorted_token_ids=m_indices, sorted_weights=sorted_weights, flat_out=flat_out,
            M_logical=tokens, max_sorted=sorted_size, NE=experts, D_HIDDEN=model_dim, D_INTER=inter_dim, topk=topk,
            tile_m=bm, tile_n=(_G2_TN or None), tile_k=256, w_dtype="mxfp4", use_csv_config=False,
            inter_valid=g2_valid,
        )
    return flat_out.view(tokens, model_dim)


def _check(stock_fn, ours, tokens):
    ref = stock_fn().float()
    d = (ours.float() - ref).abs()
    rmax = ref.abs().max().clamp_min(1e-30)
    msg = (f"[s16moe] check {_state['checks']}: tokens {tokens} max|d| {d.max().item():.3e} rel "
           f"{(d.max() / rmax).item():.3e} mean|d| {d.mean().item():.3e} bitexact {(d == 0).float().mean().item():.4f} "
           f"finite {bool(torch.isfinite(ours).all().item())}")
    if _state["checks"] == 1:
        ref2 = stock_fn().float()
        d2 = (ref2 - ref).abs()
        msg += f" | stock vs stock rel {(d2.max() / rmax).item():.3e} bitexact {(d2 == 0).float().mean().item():.4f}"
    logger.warning(msg)


def hook(hidden_states, w1, w2, topk_weights, topk_ids, *, w1_scale, w2_scale, situ_beta, situ_linear_beta,
         swiglu_limit, act, block_m, w1_layout, tile_m, out, expert_mask, intermediate_pad, inter_dim):
    if _DUMP_DIR:
        _dump(hidden_states, topk_weights, topk_ids, E=int(w1.shape[0]), inter_dim=int(inter_dim),
              intermediate_pad=int(intermediate_pad), swiglu_limit=float(swiglu_limit), act=act, block_m=block_m,
              tile_m=tile_m, w1_layout=w1_layout)
    if not _ON:
        return None
    tokens = hidden_states.shape[0]
    if not (_MIN_TOK <= tokens <= _MAX_TOK):
        return None
    if _SCOPE != "any" and not _in_prefill():
        return None
    kw = dict(w1_scale=w1_scale, w2_scale=w2_scale, situ_beta=situ_beta, situ_linear_beta=situ_linear_beta,
              swiglu_limit=swiglu_limit, act=act, block_m=block_m, w1_layout=w1_layout, tile_m=tile_m,
              expert_mask=expert_mask, intermediate_pad=intermediate_pad)
    do_check = _CHECK[0] > 0 and not torch.cuda.is_current_stream_capturing() and out is None
    r = run_small_m(hidden_states, w1, w2, topk_weights, topk_ids, out=out, **kw)
    if r is None:
        return None
    _state["calls"] += 1
    if not _state["announced"]:
        _state["announced"] = True
        logger.warning("[s16moe] small-M MoE path on: tokens %d..%d scope %s, gemm1 %s (pf %d tile_n %s), gemm2 %s (ng %d "
                       "tile_k %d tile_n %s), check %d", _MIN_TOK, _MAX_TOK, _SCOPE, "s16" if _G1 else "stock", _G1_PF,
                       _G1_TN or "stock", "s16" if _G2 else "stock", _G2_NG, _G2_TK, _G2_TN or "stock", _CHECK[0])
    if do_check and not _state.get("last_acc"):  # never re-run into a cp4 accumulation buffer
        _CHECK[0] -= 1
        _state["checks"] = _state.get("checks", 0) + 1
        from aiter.ops.flydsl import a16wmix_fused_moe as fm

        saved = fm._s16
        fm._s16 = None  # the stock path, without re-entering this hook
        try:
            _check(lambda: fm.fused_moe_a16wmix(hidden_states, w1, w2, topk_weights, topk_ids, out=None, **kw).clone(),
                   r, tokens)
        finally:
            fm._s16 = saved
    return r
