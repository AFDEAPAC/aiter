# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

from aiter.ops.sparse_attn_v4_gfx942 import sparse_attn_v4_gfx942

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or getattr(torch.cuda.get_device_properties(0), "gcnArchName", "").split(":")[0]
    != "gfx942",
    reason="requires gfx942",
)


def _csr(rows):
    offsets = [0]
    for row in rows:
        offsets.append(offsets[-1] + len(row))
    indices = [slot for row in rows for slot in row]
    return tuple(
        torch.tensor(x, device="cuda", dtype=torch.int32) for x in (indices, offsets)
    )


@pytest.mark.parametrize(
    "tokens,heads,prefix_len,rotate",
    [
        (1, 16, 512, True),  # split CSA + SWA
        (1, 8, 0, False),  # split SWA, partial head tile
        (240, 16, 512, True),  # unsplit long Prefill, checked linear SWA
        (240, 8, 0, False),  # unsplit CSR fallback
    ],
)
def test_two_source_attention(tokens, heads, prefix_len, rotate):
    gen = torch.Generator(device="cuda").manual_seed(41)

    def randn(*shape):
        return torch.randn(*shape, device="cuda", generator=gen)

    q = randn(tokens, heads, 512).bfloat16()
    prefix = randn(1024 if prefix_len else 0, 512).bfloat16()
    extend = randn(1024, 512).bfloat16()
    sink = randn(heads)
    prefix_rows = [list(range(prefix_len)) for _ in range(tokens)]
    extend_rows = [list(range(i, i + 128)) for i in range(tokens)]
    if tokens > 1:
        # The exact check must reject a row with a hole, duplicate, or -1,
        # even when the first and last slot look contiguous.
        extend_rows[1][97] += 7
        extend_rows[2][65] = extend_rows[2][64]
        extend_rows[3][70] = -1
        extend_rows[4] = extend_rows[4][:65]
        prefix_rows[5] = extend_rows[5] = []
        extend_rows[6] = [-1] * 128
    pi, pp = _csr(prefix_rows)
    ei, ep = _csr(extend_rows)
    angle = randn(tokens, 32)
    cos, sin = angle.cos().bfloat16(), angle.sin().bfloat16()
    positions = torch.arange(tokens - 1, -1, -1, device="cuda")
    rope = dict(cos=cos, sin=sin, positions=positions) if rotate else {}
    scale = 512**-0.5
    args = (q, prefix, pi, pp, extend, ei, ep, sink, scale)
    # Caller-provided output and the allocating path agree.
    out = torch.empty_like(q)
    assert sparse_attn_v4_gfx942(*args, decode=tokens == 1, out=out, **rope) is out
    torch.testing.assert_close(
        sparse_attn_v4_gfx942(*args, decode=tokens == 1, **rope), out, rtol=0, atol=0
    )
    for i in sorted(set([*range(min(7, tokens)), tokens - 1])):
        kv = torch.cat(
            [prefix[prefix_rows[i]], extend[[s for s in extend_rows[i] if s >= 0]]]
        ).float()
        scores = (q[i].float() @ kv.T) * scale
        prob = torch.softmax(torch.cat((scores, sink[:, None]), dim=1), dim=1)
        ref = (prob[:, :-1] @ kv).bfloat16()
        if rotate:
            pairs = ref[:, -64:].float().reshape(heads, 32, 2)
            a, b = pairs.unbind(dim=-1)
            c, s = cos[positions[i]].float(), sin[positions[i]].float()
            ref[:, -64:] = torch.stack((a * c + b * s, b * c - a * s), dim=-1).flatten(
                1
            )
        torch.testing.assert_close(out[i], ref, atol=0.012, rtol=0.025)

    if tokens == 1:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = sparse_attn_v4_gfx942(*args, decode=True, **rope)
        q.neg_()
        graph.replay()
        eager = sparse_attn_v4_gfx942(*args, decode=True, **rope)
        torch.testing.assert_close(captured, eager, rtol=0, atol=0)

    with pytest.raises(ValueError, match="CSR"):
        sparse_attn_v4_gfx942(q, prefix, pi.long(), pp, extend, ei, ep, sink, scale)
    with pytest.raises(ValueError, match="distinct"):
        sparse_attn_v4_gfx942(*args, out=q)
    with pytest.raises(ValueError, match="RoPE"):
        sparse_attn_v4_gfx942(*args, cos=cos)
