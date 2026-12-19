"""JIT loader + the manual-backward scan Function for head-labelled
attention (seam/heads.py): seam.attention._KvSparseScanFn with the read
split by the query's key channel (cuda/kv_chan.cu) and separate query /
key widths. The state (writes, boundary eviction, its index maps) is
query-independent and built exactly as in the single-channel Function;
only the read side carries the channel axis.

Output Z [B, T, G, Nv]: the score of every value-ledger slot per key
channel. The reference (heads._chan_scan_ref: one single-channel
reference scan per channel) defines the semantics."""

from __future__ import annotations

import collections
import os

import torch

_ext = None
_err: Exception | None = None
# chunk_read's accumulator window (see _acc_window): per (chunk index, slot
# bound) the most value slots a sequence used in recently sampled calls
_CR_W: dict = {}


def _ev_records(ev_tok, ev_kc):
    """The stored key events as 8-byte records [B, nc, E, 2] int32 (token,
    the coefficient's bits): the match kernels read one record per match
    instead of two words from two arrays (cuda/kv_chan.cu intra_fwd_ch)."""
    return torch.stack((ev_tok, ev_kc.view(torch.int32)), -1)


def _acc_window(j: int, n1v: int, nused) -> int:
    """The accumulator window chunk_read is launched with, in value slots
    (0: the bound n1v). The kernel's speed follows the number of blocks an
    SM holds, which its shared memory sets (cuda/kv_chan.cu, W), and the
    accumulator at its bound is 8-16 KB of a 28-41 KB block while a
    sequence uses 350-860 of the 2,048 / 4,096 slots a few steps into
    training. The slot counts are on the GPU, so the window comes from
    EARLIER calls: every 7th call per chunk index copies its largest count
    to pinned host memory without waiting (7 is coprime to the layer count,
    so the samples cycle through the layers), and the window is the largest
    of the last 24 samples plus an eighth. A copy still in flight leaves the
    older value in place; a sequence above the window is read in several
    passes (the same Z, slower for that sequence). Z does not depend on the
    window. SEAM_CHUNK_READ_W=<slots> fixes it (0: the bound)."""
    env = os.environ.get("SEAM_CHUNK_READ_W", "auto")
    if env != "auto":
        return int(env)
    if torch.cuda.is_current_stream_capturing():
        return 0                      # a recording keeps its launch as is
    st = _CR_W.get((j, n1v))
    if st is None:
        st = _CR_W[(j, n1v)] = {
            "buf": torch.zeros(1, dtype=torch.int32).pin_memory(),
            "hist": collections.deque(maxlen=24), "n": 0, "pend": False}
    k = st["n"]
    st["n"] = k + 1
    if k % 7 == 0:
        if st["pend"]:
            v = int(st["buf"][0])
            if v > 0:
                st["hist"].append(v)
        st["buf"].copy_(nused.max().reshape(1), non_blocking=True)
        st["pend"] = True
    if not st["hist"]:
        return 0
    return max(st["hist"]) * 9 // 8 + 32


def _load():
    global _ext, _err
    if os.environ.get("SEAM_DISABLE_KV_CHAN_CUDA"):
        return None
    if _ext is not None or _err is not None:
        return _ext
    try:
        from torch.utils.cpp_extension import load
        d = os.path.join(os.path.dirname(__file__), "cuda")
        bdir = os.path.join(d, ".torch_ext_build_kvchan")
        os.makedirs(bdir, exist_ok=True)
        _ext = load(name="seam_kv_chan",
                    sources=[os.path.join(d, "kv_chan.cu")],
                    extra_cuda_cflags=["-O3"], verbose=False,
                    build_directory=bdir)
    except Exception as e:                              # pragma: no cover
        _err = e
    return _ext


from seam.kernels.ledger_rows import rows_get as _rows_get  # noqa: E402
from seam.kernels.ledger_rows import rows_set as _rows_set  # noqa: E402

DISABLE = False


def available() -> bool:
    if DISABLE or not torch.cuda.is_available():
        return False
    from seam.kernels import kv_carry_cuda
    return _load() is not None and kv_carry_cuda.available()


def _prep(qsid, qch, ksid, vsid, qc, kc, vc, winv, B, T):
    """kernels/kv_prep (the bookkeeping below as fused kernels), or None:
    int32 slot ids, one stream dtype, a per-sequence winv."""
    if not (vc.is_cuda and ksid.dtype == torch.int32
            and qsid.dtype == torch.int32 and vsid.dtype == torch.int32
            and qch.dtype == torch.int32 and kc.dtype == vc.dtype
            and qc.dtype == vc.dtype
            and vc.dtype in (torch.bfloat16, torch.float32)
            and winv.dtype == torch.float32 and winv.shape == (B, T)):
        return None
    from seam.kernels import kv_prep
    return kv_prep.ext()


def _boundary0(ks, colrow, canon, dep_row, dep_val, dep_c, W, R, Nk, Nv,
               grace_F):
    """The first boundary as a stage of its own (kernels/replay): it merges
    deposits only (Lb = 0), so the state is not read; the two tensors
    passed for it carry its batch size and dtypes."""
    from seam.attention import _kv_boundary_call
    B, dev = ks.shape[0], ks.device
    s_id = torch.empty(B, 1, 1, dtype=torch.int32, device=dev)
    s_c = torch.empty(B, 1, 1, dtype=torch.float32, device=dev)
    return _kv_boundary_call(s_id, s_c, ks, colrow, canon, dep_row, dep_val,
                             dep_c, W, R, Nk, Nv, grace_F, 0)


def _prep_call(pp, qsid, qch, ksid, vsid, qc, kc, vc, nc, C, Nk, Nv):
    """kv_prep.scan_prep's outputs (see cuda/kv_prep.cu): (ksm, kcf, qsAi,
    qcA, qs_cm, qc_cm, qch_cm, vs_cm, vc_cm, nused, wkey)."""
    B, T, kk = ksid.shape
    kq, nu = qsid.shape[2], vsid.shape[2]
    W = C * kk
    dev, gd = vc.device, vc.dtype
    i32, f32 = torch.int32, torch.float32
    ksm = torch.empty(B, nc, W, dtype=i32, device=dev)
    kcf = torch.empty(B, nc, W, dtype=f32, device=dev)
    qsAi = torch.empty(B, nc, C, kq, dtype=i32, device=dev)
    qcA = torch.empty(B, nc, C, kq, dtype=f32, device=dev)
    qs_cm = torch.empty(nc, B, C, kq, dtype=torch.int64, device=dev)
    qc_cm = torch.empty(nc, B, C, kq, dtype=f32, device=dev)
    qch_cm = torch.empty(nc, B, C, kq, dtype=i32, device=dev)
    vs_cm = torch.empty(nc, B, C, nu, dtype=i32, device=dev)
    vc_cm = torch.empty(nc, B, C, nu, dtype=gd, device=dev)
    nused = torch.zeros(nc, B, dtype=i32, device=dev)
    wkey = torch.empty(B, T * nu, dtype=i32, device=dev)
    pp.scan_prep(ksid.contiguous(), kc.contiguous(), qsid.contiguous(),
                 qc.contiguous(), qch.contiguous(), vsid.contiguous(),
                 vc.contiguous(), ksm, kcf, qsAi, qcA, qs_cm, qc_cm, qch_cm,
                 vs_cm, vc_cm, nused, wkey, C, Nk, Nv)
    return (ksm, kcf, qsAi, qcA, qs_cm, qc_cm, qch_cm, vs_cm, vc_cm, nused,
            wkey)


def _chan_forward(ctx, read, qsid, qch, ksid, vsid, qc, kc, vc, rscale,
                  winv, lread, lc, Nk, Nv, kq, kk, nu, R, grace_F, lag, G,
                  extra=(), use_prep=True, extra_fn=None, packed_ok=False):
    """The channel-split scan's forward without its read: the state
    (writes, boundary eviction, the saved index maps) and the intra-chunk
    match block A [B, nc, G, C, C], with read(j, t0, n1v, vs, vc_j, mk_vw,
    A_j, S_id, S_c, qs_j, qc_j, qch_j, rscale) called once per chunk (mk_vw()
    builds the dense value block [B, C, n1v] for reads that need it) while S is
    the state at the chunk's start. Saves what KvChanScanFn.backward
    needs, with the caller's extra tensors after the first 16 (ctx.n_extra
    of them).

    packed_ok (the caller's read and backward take the PACKED STATE, cuda/
    kv_prep.cu): with two chunks per sequence the state after the only
    boundary is never merged into again, so it is built packed (every key
    row's live entries contiguous: at most C * kk * nu entries per
    sequence, 4 MB for 8 sequences at the recipe) instead of dense [B, Nk +
    1, R] (268 MB filled, row-copied and rebuilt in the backward). The read
    then gets S_id / S_c = the packed ids / coefficients [B, W * nu], qs_j
    = the queries' entry offsets and pk = (entry counts [B, C, kq], R);
    the same entries in the same order. SEAM_KV_STATE_REF=1 keeps the
    dense state."""
    from seam.attention import _kv_boundary_call, _prefix_width
    B, T, _ = ksid.shape
    gd = vc.dtype
    acc = torch.float32
    dev = vc.device
    nc, C = lread.shape[1], lread.shape[2]
    W = C * kk
    ext = _load()
    pp = _prep(qsid, qch, ksid, vsid, qc, kc, vc, winv, B, T) \
        if use_prep else None
    if pp is not None:
        # one kernel for the sort keys, the casts and chunk-major copies of
        # what each chunk's read takes (kv_prep.cu); one after the sort
        i32, f32 = torch.int32, torch.float32
        ksid_c, kc_c, vsid_c, vc_c = (ksid.contiguous(), kc.contiguous(),
                                      vsid.contiguous(), vc.contiguous())
        winv_c = winv.contiguous()
        (ksm, kcf, qsAi, qcA, qs_cm, qc_cm, qch_cm, vs_cm, vc_cm, nused,
         wkey) = _prep_call(pp, qsid, qch, ksid, vsid, qc, kc, vc, nc, C,
                            Nk, Nv)
        runs = None
        if (os.environ.get("SEAM_CHUNK_READ_INTRA", "slices") == "slices"
                and C <= 32768 and Nv < 65535
                and (Nv + C) * 4 + (C * nu + 127) // 128 * 1024 <= 48 * 1024):
            # every chunk's value writes in (slot, token) order, for the
            # read's intra part (cuda/kv_chan.cu chunk_read "SLICES": equal
            # to the walk over the match row's nonzeros at fp32 rounding;
            # SEAM_CHUNK_READ_INTRA=walk keeps the walk)
            skey, sord = wkey.sort(dim=-1, stable=True)
            w_vs = torch.empty(B, T * nu, dtype=i32, device=dev)
            w_c = torch.empty(B, T * nu, dtype=f32, device=dev)
            pp.writes_by_slot(skey, sord, vc_c, w_vs, w_c, C, Nv)
            runs = (w_vs, w_c)
        # STABLE: within a key the events stay in token order, which the
        # match kernels rely on (cuda/kv_chan.cu causal_range)
        ev_key, order = ksm.sort(dim=-1, stable=True)
        ev_tok = torch.empty(B, nc, W, dtype=i32, device=dev)
        ev_kc = torch.empty(B, nc, W, dtype=f32, device=dev)
        pp.scan_post_sort(order, kcf, ev_tok, ev_kc, kk)
        qchA = qch.reshape(B, nc, C, kq).contiguous()
    else:
        ksm = ksid.reshape(B, nc, W).int()
        ksm = torch.where(ksm == Nk, torch.full_like(ksm, 2 ** 31 - 1), ksm)
        ev_key, order = ksm.sort(dim=-1, stable=True)   # see above
        ev_tok = (order // kk).int().contiguous()
        ev_kc = kc.reshape(B, nc, W).float().gather(2, order).contiguous()
        ev_key = ev_key.contiguous()
        qsA = qsid.long().clamp_max(Nk).reshape(B, nc, C, kq)
        qsAi = qsA.int().contiguous()
        qcA = qc.reshape(B, nc, C, kq).float().contiguous()
        qchA = qch.reshape(B, nc, C, kq).int().contiguous()
    A = torch.empty(B, nc, G, C, C, dtype=gd, device=dev)
    ext.intra_fwd_ch(qsAi, qcA, qchA, ev_key, ev_tok, ev_kc,
                     _ev_records(ev_tok, ev_kc),
                     lread.contiguous(), lc.contiguous(), A, G, lag)
    packed = (packed_ok and pp is not None and nc == 2 and vc.is_cuda
              and not os.environ.get("SEAM_KV_STATE_REF"))
    pk = None
    if packed:
        # chunk 0 reads no state; the packed one is built at the boundary
        S_id = torch.empty(B, 1, 1, dtype=torch.int32, device=dev)
        S_c = torch.empty(B, 1, 1, dtype=acc, device=dev)
    else:
        S_id = torch.full((B, Nk + 1, R), Nv, dtype=torch.int32, device=dev)
        S_c = torch.zeros(B, Nk + 1, R, dtype=acc, device=dev)
    rsc = rscale.float().expand(B, T).contiguous()
    ar = None if pp is not None else torch.arange(W, device=dev)
    bmaps = []
    for j in range(nc):
        t0, t1 = j * C, (j + 1) * C
        n1v = _prefix_width(t1, nu, Nv, 1)
        if pp is not None:
            vs, vcj = vs_cm[j], vc_cm[j]          # contiguous chunk tensors

            def mk_vw(vs=vs, vcj=vcj, n1v=n1v):
                return torch.zeros(B, C, n1v, dtype=gd, device=dev).scatter(
                    2, vs.long(), vcj)
            if pk is not None:
                read(j, t0, n1v, vs, vcj, mk_vw, A[:, j], pk[0], pk[1],
                     pk[2], qc_cm[j], qch_cm[j], rsc, nused=nused[j],
                     runs=None if runs is None else runs + (j,),
                     pk=(pk[3], R))
            else:
                read(j, t0, n1v, vs, vcj, mk_vw, A[:, j], S_id, S_c,
                     qs_cm[j], qc_cm[j], qch_cm[j], rsc, nused=nused[j],
                     runs=None if runs is None else runs + (j,))
        else:
            vs = vsid[:, t0:t1].long()
            vcj = vc[:, t0:t1].to(gd)

            def mk_vw(vs=vs, vcj=vcj, n1v=n1v):
                # the dense [B, C, n1v] value block, for the reads that
                # need it
                return torch.zeros(B, C, n1v, dtype=gd, device=dev).scatter(
                    2, vs, vcj)
            read(j, t0, n1v, vs, vcj, mk_vw, A[:, j], S_id, S_c,
                 qsA[:, j].contiguous(), qcA[:, j].contiguous(),
                 qchA[:, j].contiguous(), rsc)
        if j + 1 < nc:
            if pp is not None:
                # first position of every key row (atomicMin), the
                # canonical-column map and the chunk's deposits: two kernels
                i64 = torch.int64
                inv = torch.full((B, Nk + 1), W, dtype=i64, device=dev)
                ks = torch.empty(B, W, dtype=i64, device=dev)
                colrow = torch.empty(B, W, dtype=i64, device=dev)
                canon = torch.empty(B, W, dtype=torch.bool, device=dev)
                dep_row = torch.empty(B, W * nu, dtype=i64, device=dev)
                dep_val = torch.empty(B, W * nu, dtype=i64, device=dev)
                dep_c = torch.empty(B, W * nu, dtype=acc, device=dev)
                pp.bnd_prep(ksid_c, kc_c, vsid_c, vc_c, winv_c, inv, ks,
                            colrow, canon, dep_row, dep_val, dep_c, j, C, Nk)
            else:
                ks = ksid[:, t0:t1].reshape(B, W).long()
                inv = torch.full((B, Nk + 1), W, dtype=torch.int64,
                                 device=dev)
                inv.scatter_reduce_(1, ks, ar.expand(B, W), reduce="amin",
                                    include_self=True)
                inv[:, Nk] = W
                ksl = inv.gather(1, ks).reshape(B, C, kk)
                dep = (kc[:, t0:t1].to(acc)
                       * winv[:, t0:t1, None])[:, :, :, None] \
                    * vc[:, t0:t1].to(acc)[:, :, None, :]
                dep_row = ksl[:, :, :, None].expand_as(dep).reshape(B, -1)
                dep_val = vs[:, :, None, :].expand_as(dep).reshape(B, -1)
                dep_c = dep.reshape(B, -1)
                colrow = torch.full((B, W + 1), Nk, dtype=torch.int64,
                                    device=dev)
                colrow.scatter_(1, ksl.reshape(B, -1), ks)
                colrow = colrow[:, :W]
                canon = inv.gather(1, colrow) == ar.expand(B, W)
            Lb = min(W * R, j * (C * kk * nu))
            if Lb == 0 and vc.is_cuda and S_c.dtype == torch.float32:
                # the first boundary (~54 compiled launches) replayed from
                # one recording (kernels/replay); its replacement rows are
                # copied into the state at once, so they are borrowed
                from seam.kernels import replay
                rep_id, rep_c, wrow, dest, cpos = replay.call(
                    _boundary0, (ks, colrow, canon, dep_row, dep_val, dep_c),
                    (W, R, Nk, Nv, grace_F), borrow=(0, 1))
            else:
                rep_id, rep_c, wrow, dest, cpos = _kv_boundary_call(
                    S_id, S_c, ks, colrow, canon, dep_row, dep_val,
                    dep_c, W, R, Nk, Nv, grace_F, Lb)
            if packed:
                # the packed state (kv_prep.cu state_cnt / state_pack) and
                # the next chunk's queries resolved to their entries
                n_ent = W * nu
                cnt = torch.zeros(B, W, dtype=i32, device=dev)
                pp.state_cnt(dest, cnt, R)
                pend = torch.cumsum(cnt, 1, dtype=i32)
                P_id = torch.empty(B, n_ent, dtype=i32, device=dev)
                P_c = torch.empty(B, n_ent, dtype=f32, device=dev)
                pp.state_pack(dest, dep_val, rep_c, cnt, pend, P_id, P_c, R)
                qoff = torch.empty(B, C, kq, dtype=torch.int64, device=dev)
                qn = torch.empty(B, C, kq, dtype=i32, device=dev)
                pp.q_resolve(qs_cm[j + 1], inv, cnt, pend, qoff, qn)
                pk = (P_id, P_c, qoff, qn, cnt, pend)
            else:
                _rows_set(S_id, wrow, rep_id)
                _rows_set(S_c, wrow, rep_c)
                S_id[:, Nk] = Nv
                S_c[:, Nk] = 0
            bmaps += [dest, cpos, colrow, wrow]
    if extra_fn is not None:
        # computed from the finished reads (given the value slots in use
        # at each chunk's end [nc, B], when the bookkeeping kernel ran)
        extra = tuple(extra_fn(nused if pp is not None else None))
    # the bookkeeping kernel's outputs the backward takes as they are (it
    # ran scan_prep again for them: ~12 MB per layer kept instead); saved
    # with the rest, not as ctx attributes (kernels/replay records a
    # Function's saved tensors only)
    prep = (qsAi, qcA, qs_cm, qc_cm, qch_cm, vs_cm, vc_cm) \
        if pp is not None else ()
    ctx.save_for_backward(qsid, qch, ksid, vsid, qc, kc, vc, rscale,
                          winv, lread, lc, ev_key, ev_tok, ev_kc,
                          order, A, *extra, *bmaps,
                          *(pk if pk is not None else ()), *prep)
    ctx.n_extra = len(extra)
    ctx.packed = pk is not None       # its 6 tensors follow the maps
    ctx.n_prep = len(prep)            # ... and these come last
    ctx.meta = (Nk, Nv, kq, kk, nu, R, grace_F, nc, lag, G)


def _dense_scan(ctx, qsid, qch, ksid, vsid, qc, kc, vc, rscale, winv, lread,
                lc, Nk, Nv, kq, kk, nu, R, grace_F, lag, G, extra_fn=None,
                packed_ok=False, zmin=0):
    """The channel scan's forward: Z [B, T, G, Nv] (KvChanScanFn.forward;
    extra_fn(Z, nused) -> tensors saved after the scan's own, see
    _chan_forward; packed_ok: the caller's backward takes the packed
    state; zmin > 0: the caller reads Z only below max(slots in use, zmin)
    per token, and the read leaves the rest of Z unwritten)."""
    B, T, _ = ksid.shape
    Z = torch.empty(B, T, G, Nv, dtype=vc.dtype, device=vc.device)
    ext = _load()

    def read(j, t0, n1v, vs, vcj, mk_vw, A_j, S_id, S_c, qs_j, qc_j,
             qch_j, rsc, nused=None, runs=None, pk=None):
        C = vs.shape[1]
        fast = vcj.is_cuda and vcj.dtype != torch.float64 and \
            not os.environ.get("SEAM_CHAN_BMM_READ")
        # value slots written by this chunk's end, per sequence (slots
        # are first-write ordered; no host sync); kv_prep hands it over
        if nused is None and fast:
            nused = (vsid[:, :t0 + C].amax(dim=(1, 2)) + 1) \
                .to(torch.int32)
        if fast and not os.environ.get("SEAM_CHAN_GEMM_READ"):
            # both reads in one pass per (token, channel): the carry
            # (chunk 0 has none) and the intra read from the match
            # row's nonzeros, each Z row written once (chunk_read)
            # SEAM_CHUNK_READ_NB: carry rows loaded per step (default 0,
            # the row-at-a-time loop; 1..8 load that many rows ahead: the
            # same Z, and no faster on a trained state: 53-61 against 50-57
            # ms per micro-batch at step 23). runs: the chunk's writes
            # in (slot, token) order for the intra read (None: the walk).
            # The last argument is the accumulator's window (_acc_window).
            rr = (None, None, 0) if runs is None else runs
            ext.chunk_read(S_id, S_c, qs_j, qc_j, qch_j, A_j,
                           vs.int().contiguous(), vcj.contiguous(), rsc,
                           Z, n1v, G, t0, 1 if j else 0, nused,
                           int(os.environ.get("SEAM_CHUNK_READ_NB", "0")),
                           *rr, *((None, 0) if pk is None else pk), zmin,
                           _acc_window(j, n1v, nused))
            return
        assert pk is None, "the packed state needs chunk_read"
        Vw = mk_vw()
        if fast:
            # the intra read by a dense GEMM straight into Z (zeros
            # past n1v), then the carry added in place
            from seam.kernels.kv_chan_tri import intra_gemm_into
            intra_gemm_into(A_j, Vw, Z, t0, nused)
            if j:
                ext.carry_into(S_id, S_c, qs_j, qc_j, qch_j, Z, rsc, Z,
                               n1v, G, t0, 1, 1, nused)
            return
        if n1v < Nv:
            Z[:, t0:t0 + C, :, n1v:] = 0
        # the intra read in gd; the carry read, the read decay and the
        # write into Z in one kernel (carry_into)
        zin = torch.bmm(A_j.reshape(B, G * C, C).to(Vw.dtype), Vw)
        ext.carry_into(S_id, S_c, qs_j, qc_j, qch_j, zin, rsc, Z, n1v,
                       G, t0, 1 if j else 0, 0, None)

    # the packed state only where the read is chunk_read and the backward
    # the selected-slot kernels (see read above and _chan_backward)
    packed_ok = (packed_ok and vc.is_cuda and vc.dtype != torch.float64
                 and not os.environ.get("SEAM_CHAN_BMM_READ")
                 and not os.environ.get("SEAM_CHAN_GEMM_READ")
                 and not os.environ.get("SEAM_CHAN_DENSE_BWD"))
    _chan_forward(ctx, read, qsid, qch, ksid, vsid, qc, kc, vc, rscale,
                  winv, lread, lc, Nk, Nv, kq, kk, nu, R, grace_F, lag, G,
                  extra_fn=None if extra_fn is None
                  else (lambda nu_: extra_fn(Z, nu_)), packed_ok=packed_ok)
    return Z


def _chan_backward(ctx, dZ, sp=None):
    """The channel scan's backward from the dense score gradient dZ [B, T,
    G, Nv], or (sp) from the gradient at each token's selected slots: sp =
    (vsel [B, T, KV] int64, dzz [B, T, G, KV]); the dense dZ is then never
    built (KvChanScanOutFn)."""
    from seam.attention import _prefix_width
    st = ctx.saved_tensors
    (qsid, qch, ksid, vsid, qc, kc, vc, rscale, winv, lread, lc) = st[:11]
    Nk, Nv, kq, kk, nu, R, grace_F, nc_, lag_, G = ctx.meta
    B, T, _ = ksid.shape
    gd = vc.dtype
    acc = torch.float32
    dev = vc.device
    nc, C = lread.shape[1], lread.shape[2]
    W = C * kk
    ext = _load()
    from seam.kernels import kv_carry_cuda   # noqa: F401 (same toolchain)
    need_rs = ctx.needs_input_grad[7]
    need_wi = ctx.needs_input_grad[8]
    need_l = ctx.needs_input_grad[9] or ctx.needs_input_grad[10]
    dqc = torch.zeros(B, T, kq, dtype=acc, device=dev)
    dvc = torch.zeros(B, T, nu, dtype=acc, device=dev)
    drs = torch.zeros(rscale.shape, dtype=acc, device=dev) \
        if need_rs else None
    dwi = torch.zeros(winv.shape, dtype=acc, device=dev) \
        if need_wi else None
    ev_key, ev_tok, ev_kc, order, A = st[11:16]
    bm = st[16 + getattr(ctx, "n_extra", 0):]
    prep = None
    if getattr(ctx, "n_prep", 0):
        prep, bm = bm[-ctx.n_prep:], bm[:-ctx.n_prep]
    pk = None
    if getattr(ctx, "packed", False):
        # the forward's packed state (_chan_forward): ids, coefficients,
        # the last chunk's query offsets / counts, the rows' counts / ends
        pk, bm = bm[-6:], bm[:-6]
    maps = [tuple(bm[4 * i:4 * i + 4]) for i in range(len(bm) // 4)]
    pp = _prep(qsid, qch, ksid, vsid, qc, kc, vc, winv, B, T)
    if pp is not None:
        if prep is not None:
            # the forward's casts and chunk-major copies, kept
            qsAi, qcA, qs_cm, qc_cm, qch_cm, vs_cm, vc_cm = prep
        else:
            # ... or again, in one kernel (kv_prep.cu)
            (_ksm, _kcf, qsAi, qcA, qs_cm, qc_cm, qch_cm, vs_cm, vc_cm,
             _nu, _wk) = _prep_call(pp, qsid, qch, ksid, vsid, qc, kc, vc,
                                    nc, C, Nk, Nv)
        qchA = qch.reshape(B, nc, C, kq).contiguous()
        kc_c, vsid_c, vc_c = (kc.contiguous(), vsid.contiguous(),
                              vc.contiguous())
        winv_c = winv.contiguous()
    else:
        qsA = qsid.long().clamp_max(Nk).reshape(B, nc, C, kq)
        qsAi = qsA.int().contiguous()
        qcA = qc.reshape(B, nc, C, kq).float().contiguous()
        qchA = qch.reshape(B, nc, C, kq).int().contiguous()
    fast_bwd = (dev.type == "cuda" and gd != torch.float64
                and not os.environ.get("SEAM_CHAN_DENSE_BWD"))
    # the selected-slot backward of the intra read fused with the match
    # gradients (cuda/kv_chan.cu intra_bwd_sel: no dA buffer, 151 MB per
    # layer at the recipe; equal at fp32 rounding). SEAM_INTRA_BWD_REF=1
    # keeps the gather kernel + intra_bwd_ch.
    fuse = (sp is not None and fast_bwd and pp is not None and nu <= 8
            and A.dtype == gd and A.is_contiguous()
            and not os.environ.get("SEAM_INTRA_BWD_REF"))
    dA = None if fuse else torch.empty(B, nc, G, C, C, dtype=acc,
                                       device=dev)
    if sp is not None and not (fast_bwd and pp is not None):
        # the dense kernels' path: scatter the selected gradients
        vsel, dzz = sp
        dZ = torch.zeros(B, T, G, Nv, dtype=gd, device=dev)
        dZ.scatter_(3, vsel[:, :, None, :].expand(-1, -1, G, -1),
                    dzz.to(gd))
        sp = None
    if sp is not None:
        vsel, dzz = sp
        vsel = vsel.contiguous()
        dzz = dzz.contiguous()
        KV = vsel.shape[2]
        # a slot's position among its token's selected ones (-1: none)
        pos = torch.full((B, T, Nv), -1, dtype=torch.int16, device=dev)
        pos.scatter_(2, vsel, torch.arange(
            KV, dtype=torch.int16, device=dev).expand(B, T, KV))
        dZc = None
    else:
        dZc = dZ.to(gd).contiguous()
    assert pk is None or (sp is not None and pp is not None and nc == 2), \
        "the packed state needs the selected-slot backward"
    if pk is None:
        S_id = torch.full((B, Nk + 1, R), Nv, dtype=torch.int32, device=dev)
        S_c = torch.zeros(B, Nk + 1, R, dtype=acc, device=dev)
    snaps, bnd = [], []
    for j in range(nc):
        t0, t1 = j * C, (j + 1) * C
        n1v = _prefix_width(t1, nu, Nv, 1)
        if pp is not None:
            vs, vcg = vs_cm[j].long(), vc_cm[j]
        else:
            vs, vcg = vsid[:, t0:t1].long(), vc[:, t0:t1].to(gd)
        if fuse:
            pass                          # one kernel after the loop
        elif sp is not None:
            from seam.kernels.kv_chan_tri import intra_bwd_gather_sp
            dvc[:, t0:t1] += intra_bwd_gather_sp(
                pos, dzz, A[:, j], vs, vcg, dA[:, j], t0)
        elif fast_bwd:
            # the C * nu written slots only (kv_chan_tri): the dense
            # form below multiplies through the n1v - nu zeros of
            # every Vw row (two bmms, 1.05 ms per layer at B = 16)
            from seam.kernels.kv_chan_tri import intra_bwd_gather
            dvc[:, t0:t1] += intra_bwd_gather(
                dZc, A[:, j], vs, vcg, dA[:, j], t0)
        else:
            Vw = torch.zeros(B, C, n1v, dtype=gd, device=dev).scatter(
                2, vs, vcg)
            # dZ's chunk read in place as (t, g) rows (row stride Nv)
            dzt = dZ[:, t0:t1, :, :n1v].to(gd).reshape(B, C * G, n1v)
            dA[:, j] = torch.bmm(dzt, Vw.transpose(1, 2)) \
                .reshape(B, C, G, C).transpose(1, 2).to(acc)
            dVw = torch.bmm(A[:, j].transpose(1, 2)
                            .to(gd, memory_format=torch.contiguous_format)
                            .reshape(B, C * G, C).transpose(1, 2), dzt)
            dvc[:, t0:t1] += dVw.gather(2, vs).to(acc)
        if j + 1 < nc and pk is not None:
            # the forward's packed state is what the last chunk read
            dest, cpos, colrow, wrow = maps[j]
            bnd.append((dest, cpos, colrow, wrow, 0))
        elif j + 1 < nc and pp is not None and j == 0:
            # the first boundary merged deposits only into an empty
            # state: its replay writes the surviving slots straight
            # into the fresh rows (kv_prep.bnd_replay0)
            dest, cpos, colrow, wrow = maps[j]
            pp.bnd_replay0(kc_c, vsid_c, vc_c, winv_c, dest, wrow, S_id,
                           S_c, j, C)
            snaps.append((S_id, S_c) if j + 2 == nc
                         else (S_id.clone(), S_c.clone()))
            bnd.append((dest, cpos, colrow, wrow, 0))
        elif j + 1 < nc:
            dep = (kc[:, t0:t1].to(acc)
                   * winv[:, t0:t1, None])[:, :, :, None] \
                * vc[:, t0:t1].to(acc)[:, :, None, :]
            dep_val = vs[:, :, None, :].expand_as(dep).reshape(B, -1)
            dep_c = dep.reshape(B, -1)
            dest, cpos, colrow, wrow = maps[j]
            Lb = min(W * R, j * (C * kk * nu))
            if Lb > 0:
                # replay ids in the state's dtype (int32): the row
                # write then reads repi in place
                cid = _rows_get(S_id, colrow).reshape(B, -1)
                cc = _rows_get(S_c, colrow).reshape(B, -1)
                ccc = torch.zeros(B, Lb + 1, dtype=acc, device=dev)
                ccc.scatter_(1, cpos, cc)
                cidp = torch.full((B, Lb + 1), Nv, dtype=S_id.dtype,
                                  device=dev)
                cidp.scatter_(1, cpos, cid)
                allc = torch.cat([ccc[:, :Lb], dep_c], 1)
                allid = torch.cat([cidp[:, :Lb], dep_val.to(S_id.dtype)],
                                  1)
            else:
                allc, allid = dep_c, dep_val.to(S_id.dtype)
            repc = torch.zeros(B, W * R + 1, dtype=acc, device=dev)
            repc.scatter_add_(1, dest, allc)
            repi = torch.full((B, W * R + 1), Nv, dtype=S_id.dtype,
                              device=dev)
            repi.scatter_(1, dest, allid)
            _rows_set(S_id, wrow, repi[:, :W * R].reshape(B, W, R))
            _rows_set(S_c, wrow, repc[:, :W * R].reshape(B, W, R))
            S_id[:, Nk] = Nv
            S_c[:, Nk] = 0
            # the last boundary's state is never written again: keep
            # it rather than copy it (two [B, Nk+1, R] copies)
            snaps.append((S_id, S_c) if j + 2 == nc
                         else (S_id.clone(), S_c.clone()))
            bnd.append((dest, cpos, colrow, wrow, Lb))
    if pk is None:
        del S_id, S_c
    dqcA = torch.empty(B, nc, C, kq, dtype=acc, device=dev)
    dev_kc = torch.zeros(B, nc, W, dtype=acc, device=dev)
    dlr = torch.empty(B, nc, C, dtype=acc, device=dev)
    dlc_ = torch.zeros(B, nc, C, dtype=acc, device=dev)
    if fuse:
        # part[b, w, i, (j, u)]: token i's share of write (j, u)'s
        # gradient; summed over the chunk's tokens
        part = torch.empty(B, nc, C, C * nu, dtype=acc, device=dev)
        ext.intra_bwd_sel(qsAi, qcA, qchA, ev_key, ev_tok, ev_kc,
                          _ev_records(ev_tok, ev_kc),
                          lread.contiguous(), lc.contiguous(), pos,
                          dzz.to(gd), A, vs_cm, vc_cm, dqcA, dev_kc, dlr,
                          part, lag_)
        dvc += part.sum(2).reshape(B, T, nu)
        del part
    else:
        ext.intra_bwd_ch(qsAi, qcA, qchA, ev_key, ev_tok, ev_kc,
                         lread.contiguous(), lc.contiguous(),
                         dA.contiguous(), dqcA, dev_kc, dlr, dlc_, G, lag_)
    dqc += dqcA.reshape(B, T, kq)
    dkc = torch.zeros(B, nc, W, dtype=acc, device=dev)
    dkc.scatter_(2, order, dev_kc)
    # the kernel leaves dlc_ to us: d lc[j] = -sum over token j's key
    # events of kc_e * dev_kc[e] (cuda/kv_chan.cu intra_bwd_ch)
    if need_l:
        dlc_ = -(kc.reshape(B, nc, C, kk).to(acc)
                 * dkc.view(B, nc, C, kk)).sum(-1)
    dkc = dkc.reshape(B, T, kk)
    # the state's gradient: dense rows, or the packed entries'
    Gs = torch.zeros(B, W * nu, dtype=acc, device=dev) if pk is not None \
        else torch.zeros(B, Nk + 1, R, dtype=acc, device=dev)
    rsc = rscale.float().expand(B, T).contiguous()
    arR = zblk = None
    for j in range(nc - 1, 0, -1):
        t0, t1 = j * C, (j + 1) * C
        n1v = _prefix_width(t1, nu, Nv, 1)
        if pk is not None:
            # the packed state: one kernel for the carry's backward (its
            # queries address the entries), one for the boundary's
            qcf, qchf = qc_cm[j], qch_cm[j]
            dqc_c = torch.zeros_like(qcf)
            pp.carry_bwd_sp(pk[0], pk[1], pk[2], qcf, qchf, vsel, dzz, rsc,
                            dqc_c, Gs, n1v, G, t0, pk[3], R)
            dqc[:, t0:t1] += dqc_c
            if need_rs:
                dr = (qcf * dqc_c).sum(-1) / rscale[:, t0:t1]
                drs[:, t0:t1] += dr if rscale.shape[0] == B \
                    else dr.sum(0, keepdim=True)
            dest, cpos, colrow, wrow, Lb = bnd[j - 1]
            pp.bnd_ddep0(Gs, wrow, dest, kc_c, vc_c, winv_c, dkc, dvc,
                         dwi if need_wi else None, j - 1, C, pk[4], pk[5], R)
            continue
        sid_s, sc_s = snaps[j - 1]
        if pp is not None:
            qs, qcf, qchf = qs_cm[j], qc_cm[j], qch_cm[j]
        else:
            qs = qsid[:, t0:t1].long().clamp_max(Nk).contiguous()
            qcf = qc[:, t0:t1].float().contiguous()
            qchf = qch[:, t0:t1].int().contiguous()
        dqc_c = torch.zeros_like(qcf)
        if sp is not None:
            pp.carry_bwd_sp(sid_s, sc_s, qs, qcf, qchf, vsel, dzz, rsc,
                            dqc_c, Gs, n1v, G, t0, None, 0)
        else:
            ext.carry_bwd_dz(sid_s, sc_s, qs, qcf, qchf, dZc, rsc, dqc_c,
                             Gs, n1v, G, t0)
        dqc[:, t0:t1] += dqc_c
        if need_rs:
            dr = (qcf * dqc_c).sum(-1) / rscale[:, t0:t1]
            drs[:, t0:t1] += dr if rscale.shape[0] == B \
                else dr.sum(0, keepdim=True)
        dest, cpos, colrow, wrow, Lb = bnd[j - 1]
        p0, p1 = (j - 1) * C, j * C
        if pp is not None and j == 1:
            # the first boundary's transpose in one kernel
            # (kv_prep.bnd_ddep0); nothing reads Gs after it
            pp.bnd_ddep0(Gs, wrow, dest, kc_c, vc_c, winv_c, dkc, dvc,
                         dwi if need_wi else None, j - 1, C, None, None, 0)
            continue
        if zblk is None:
            arR = torch.arange(R, device=dev)
            zblk = torch.zeros(B, W, R, dtype=acc, device=dev)
        Grep = _rows_get(Gs, wrow)
        grf = torch.cat([Grep.reshape(B, W * R),
                         torch.zeros(B, 1, dtype=acc, device=dev)], 1)
        d_all = grf.gather(1, dest)
        ddep = d_all[:, Lb:].reshape(B, C, kk, nu)
        kcs = kc[:, p0:p1].to(acc)
        vcs = vc[:, p0:p1].to(acc)
        wis = winv[:, p0:p1]
        dv_sum = (ddep * vcs[:, :, None, :]).sum(-1)
        dkc[:, p0:p1] += dv_sum * wis[:, :, None]
        dvc[:, p0:p1] += (ddep * kcs[:, :, :, None]).sum(2) \
            * wis[:, :, None]
        if need_wi:
            dwj = (dv_sum * kcs).sum(-1)
            dwi[:, p0:p1] += dwj if winv.shape[0] == B \
                else dwj.sum(0, keepdim=True)
        _rows_set(Gs, wrow, zblk)
        if cpos.numel():
            dgrid = torch.cat(
                [d_all[:, :Lb],
                 torch.zeros(B, 1, dtype=acc, device=dev)],
                1).gather(1, cpos)
            idx = (colrow[:, :, None] * R + arR).reshape(B, -1)
            Gs.view(B, -1).scatter_add_(1, idx, dgrid)
    return (None, None, None, None, dqc.to(qc.dtype), dkc.to(kc.dtype),
            dvc.to(vc.dtype), drs, dwi,
            dlr if need_l else None, dlc_ if need_l else None,
            None, None, None, None, None, None, None, None, None)


class KvChanScanFn(torch.autograd.Function):

    @staticmethod
    def forward(ctx, qsid, qch, ksid, vsid, qc, kc, vc, rscale, winv,
                lread, lc, Nk, Nv, kq, kk, nu, R, grace_F, lag, G):
        return _dense_scan(ctx, qsid, qch, ksid, vsid, qc, kc, vc, rscale,
                           winv, lread, lc, Nk, Nv, kq, kk, nu, R, grace_F,
                           lag, G)

    @staticmethod
    def backward(ctx, dZ):
        return _chan_backward(ctx, dZ)


class KvChanScanOutFn(torch.autograd.Function):
    """The channel scan together with the decode's value selection:
    (vsel [B, T, KV] int64 ascending, zz [B, T, G, KV]) = the KV value
    slots of largest |sum_g Z| per token and their per-channel scores.

    The forward IS KvChanScanFn's (the same kernels write the same Z)
    followed by the operations heads.head_attention / head_outputs applied
    to Z (the selection key of cfg.out_sel, the row top-k, the gather), so
    vsel and zz are what that path produces, bit for bit. Z is not an output: the backward
    receives the gradient of the KV selected scores per token and never
    builds the dense dZ [B, T, G, Nv] (0.6 GB per layer at 8 sequences: a
    zero fill and a scatter, then read back through per-token rows of 74
    KB); its two kernels that read dZ take the selected slots instead
    (kv_chan_tri.intra_bwd_gather_sp, kv_prep.carry_bwd_sp): the same
    products and sums."""

    @staticmethod
    def forward(ctx, qsid, qch, ksid, vsid, qc, kc, vc, rscale, winv,
                lread, lc, Nk, Nv, kq, kk, nu, R, grace_F, lag, G, KV, mode,
                k16):
        from seam.heads import _top_idx, abs_sum_channels
        from seam.kernels import scan_select as _ss
        out = []
        # the selection fused into one kernel over the slots in use
        # (cuda/scan_select.cu); the read then writes Z only that far
        fused = _ss.usable(vc, Nv, KV, mode)
        C = lread.shape[2]

        def select(Z, nused):
            B, T = Z.shape[:2]
            if fused:
                if nused is None:
                    nused = torch.stack(
                        [(vsid[:, :t1].amax(dim=(1, 2)) + 1).to(torch.int32)
                         for t1 in range(C, T + 1, C)])
                vsel, zz = _ss._load().scan_select(
                    Z, nused.contiguous(), KV, C, bool(k16))
                out.extend((vsel, zz))
                return (vsel,)
            if mode == "abs_sum":
                # |sum_g z|: the single-channel read's magnitude
                tot = Z.sum(2, dtype=torch.float32).abs()
                if k16:
                    tot = tot.to(torch.bfloat16)
            else:
                tot = abs_sum_channels(Z, k16)           # sum_g |z|
            vsel = _top_idx(tot, KV)
            zz = Z.gather(-1, vsel.unsqueeze(2).expand(B, T, G, KV))
            out.extend((vsel, zz))
            return (vsel,)
        _dense_scan(ctx, qsid, qch, ksid, vsid, qc, kc, vc, rscale, winv,
                    lread, lc, Nk, Nv, kq, kk, nu, R, grace_F, lag, G,
                    extra_fn=select, packed_ok=True,
                    zmin=KV if fused else 0)
        vsel, zz = out
        ctx.mark_non_differentiable(vsel)
        return vsel, zz

    @staticmethod
    def backward(ctx, _dvsel, dzz):
        vsel = ctx.saved_tensors[16]
        return _chan_backward(ctx, None, sp=(vsel, dzz)) + (None, None,
                                                            None)
