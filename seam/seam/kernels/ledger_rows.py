"""Whole-row copies into and out of a scan's ledger state S [B, M, R]
(seam.attention._KvSparseScanFn, seam.kernels.kv_chan_cuda.KvChanScanFn):
S[b, rows[b, w], :] = src[b, w, :] and its gather. The boundary writes
and replays move W = C * kk rows of R = kv_cap words per batch element;
an elementwise scatter_ / gather with the row index expanded over R (and
index_copy_, which also lowers to an elementwise kernel) ran ~6x under
bandwidth there (B = 16, W = 16k, R = 128: 0.44 ms per call). Rows are
distinct except the dump row, which the callers reset after the write."""

from __future__ import annotations

import torch


try:
    import triton
    import triton.language as tl

    @triton.jit
    def _row_copy(dst_ptr, src_ptr, row_ptr, n, W, M_dst, M_src, sb_src,
                  R: tl.constexpr, BW: tl.constexpr, SCATTER: tl.constexpr):
        """Copy BW rows of R 4-byte words per program. SCATTER: src row
        p = (b, w) at b * sb_src + w * R -> dst row (b, rows[p]); else dst
        row p <- src row (b, rows[p])."""
        p = tl.program_id(0) * BW + tl.arange(0, BW)
        ok = p < n
        b = p // W
        r = tl.load(row_ptr + p, mask=ok, other=0).to(tl.int64)
        rr = tl.arange(0, R)
        if SCATTER:
            so = b.to(tl.int64) * sb_src + (p - b * W).to(tl.int64) * R
            do = (b.to(tl.int64) * M_dst + r) * R
        else:
            so = (b.to(tl.int64) * M_src + r) * R
            do = p.to(tl.int64) * R
        v = tl.load(src_ptr + so[:, None] + rr[None, :], mask=ok[:, None])
        tl.store(dst_ptr + do[:, None] + rr[None, :], v, mask=ok[:, None])
except ImportError:                                     # pragma: no cover
    _row_copy = None


def _words(x):
    return x.view(torch.int32) if x.element_size() == 4 else x


def rows_set(S, rows, src):
    """S[b, rows[b, w], :] = src[b, w, :] for a ledger state S [B, M, R].
    rows are distinct except the dump row, which the caller resets. A
    whole-row copy kernel: the elementwise scatter_ with the row index
    expanded over R (and index_copy_, which also lowers to an elementwise
    kernel) ran ~6x under bandwidth at B = 16, R = 128."""
    B, M, R = S.shape
    src = src.reshape(B, -1, R).to(S.dtype)
    if (_row_copy is None or not S.is_cuda or S.element_size() != 4
            or R & (R - 1)):
        S.scatter_(1, rows.long()[:, :, None].expand(-1, -1, R), src)
        return
    W = rows.shape[1]
    n = B * W
    BW = 8
    # rows contiguous within a batch element are read in place through the
    # batch stride (the boundary's [B, W * R + 1] buffers sliced to W * R:
    # a .contiguous() copy of them cost 0.11 ms per call at B = 16)
    if src.stride(2) != 1 or src.stride(1) != R:
        src = src.contiguous()
    _row_copy[(triton.cdiv(n, BW),)](
        _words(S), _words(src), rows.reshape(-1).contiguous(),
        n, W, M, 0, src.stride(0), R=R, BW=BW, SCATTER=True, num_warps=4)


def rows_get(S, rows):
    """S[b, rows[b, w], :] -> [B, W, R]."""
    B, M, R = S.shape
    if (_row_copy is None or not S.is_cuda or S.element_size() != 4
            or R & (R - 1)):
        return S.gather(1, rows.long()[:, :, None].expand(-1, -1, R))
    W = rows.shape[1]
    n = B * W
    out = torch.empty(B, W, R, dtype=S.dtype, device=S.device)
    BW = 8
    _row_copy[(triton.cdiv(n, BW),)](
        _words(out), _words(S.contiguous()), rows.reshape(-1).contiguous(),
        n, W, 0, M, 0, R=R, BW=BW, SCATTER=False, num_warps=4)
    return out
