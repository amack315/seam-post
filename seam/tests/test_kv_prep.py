"""kernels/kv_prep: the channel scan's index / dtype bookkeeping as fused
kernels. The scan's output must be bit-identical to the torch chains
(SEAM_KV_PREP_REF=1) and its gradients equal (the same kernels run on the
same saved tensors)."""

import pytest
import torch

from seam import heads

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _args(B, T, C, kq, kk, nu, G, m, cap, dtype, seed=0, hub=False):
    """hub=True: most tokens share one key, every token queries it on every
    channel and most write one value slot (a few more are shared by many):
    the match rows are dense and a few value slots collect a write from
    nearly every token of a chunk, as on text a few steps into training."""
    from seam.attention import _slot_ids, _slot_ids_pair, build_ledger
    torch.manual_seed(seed)
    dev = "cuda"
    mm = m - 3 if hub else m
    kid = torch.stack([torch.stack([torch.randperm(mm)[:kk].sort().values
                                    for _ in range(T)])
                       for _ in range(B)]).int().to(dev)
    qid = torch.randint(0, mm, (B, T, kq), device=dev).int()
    src = kid[:, torch.randint(0, T, (T,), device=dev)]
    qid[..., : kk // 2] = src[..., : kk // 2]
    qch = torch.randint(0, G, (B, T, kq), device=dev).int()
    vid = torch.stack([torch.stack([torch.randperm(mm)[:nu]
                                    for _ in range(T)])
                       for _ in range(B)]).int().to(dev)
    if hub:
        on = torch.rand(B, T, device=dev)
        kid[..., -1] = torch.where(on < 0.8, m - 1, kid[..., -1])
        qid[..., -G:] = m - 1                     # ... on every channel
        qch[..., -G:] = torch.arange(G, device=dev).int()
        vid[..., 0] = torch.where(on < 0.9, m - 1, vid[..., 0])
        vid[..., 1] = torch.where((on > 0.3) & (on < 0.7), m - 2,
                                  vid[..., 1])
        vid[..., 2] = torch.where(on < 0.2, m - 3, vid[..., 2])
    kc = torch.randn(B, T, kk, device=dev).to(dtype).requires_grad_(True)
    qc = torch.randn(B, T, kq, device=dev).to(dtype).requires_grad_(True)
    vc = torch.randn(B, T, nu, device=dev).to(dtype).requires_grad_(True)
    rho = (torch.rand(B, T, device=dev) * 0.02 + 0.975).requires_grad_(True)
    Nk = T * kk
    cand_k, tau_k = build_ledger(kid, Nk, T, m)
    ksid, qsid = _slot_ids_pair(cand_k, tau_k, kid, qid, m, T)
    Nv = T * nu
    cand_v, tau_v = build_ledger(vid, Nv, T, m)
    vsid = _slot_ids(cand_v, tau_v, vid, m, T)
    return (qsid, qc, qch, ksid, kc, vsid, vc, Nk, Nv, kq, kk, nu, rho, C,
            cap, 0.0, G), (qc, kc, vc, rho)


@cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("shape", [
    (2, 256, 128, 12, 8, 4, 4, 400, 16),      # 2 chunks, key rows repeat
    (3, 512, 128, 16, 8, 4, 5, 300, 32),      # 4 chunks: carries + evictions
    (2, 1024, 512, 64, 32, 4, 9, 4000, 128),  # the recipe's widths
])
def test_scan_with_fused_bookkeeping_is_bit_identical(shape, dtype,
                                                      monkeypatch):
    from seam.kernels import kv_chan_cuda, kv_prep
    if not kv_chan_cuda.available() or kv_prep._load() is None:
        pytest.skip(f"kv_chan / kv_prep unavailable: {kv_prep._err}")
    B, T, C, kq, kk, nu, G, m, cap = shape
    args, leaves = _args(B, T, C, kq, kk, nu, G, m, cap, dtype)
    # the read's intra part as the walk over the match row's nonzeros on
    # both sides: the torch chains have no sorted writes for the sliced
    # read, which equals the walk at rounding only (its own test below)
    monkeypatch.setenv("SEAM_CHUNK_READ_INTRA", "walk")
    monkeypatch.setenv("SEAM_KV_PREP_REF", "1")
    Zr = heads.chan_scan(*args)
    assert type(Zr.grad_fn).__name__ == "KvChanScanFnBackward"
    monkeypatch.delenv("SEAM_KV_PREP_REF")
    Zf = heads.chan_scan(*args)
    assert Zf.dtype == Zr.dtype and torch.equal(Zf, Zr), \
        (int((Zf != Zr).sum()), (Zf.float() - Zr.float()).abs().max().item())
    assert Zr.float().abs().max() > 0
    # ... and with the first boundary issued eagerly instead of replayed
    # from its recording (kernels/replay)
    from seam.kernels import replay
    n0 = replay.stats["replays"]
    replay.set_enabled(False)
    try:
        Ze = heads.chan_scan(*args)
    finally:
        replay.set_enabled(True)
    assert replay.stats["replays"] == n0
    assert torch.equal(Ze, Zr)
    Zf2 = heads.chan_scan(*args)                  # replayed again
    assert replay.stats["replays"] > n0 and torch.equal(Zf2, Zr)
    w = torch.randn(Zr.shape, device=Zr.device).to(Zr.dtype)
    gr = torch.autograd.grad((Zr.float() * w.float()).sum(), leaves)
    gf = torch.autograd.grad((Zf.float() * w.float()).sum(), leaves)
    for a, b, n in zip(gr, gf, ("qc", "kc", "vc", "rho")):
        den = a.float().abs().max().clamp_min(1e-9)
        tol = 2e-2 if dtype == torch.bfloat16 else 1e-4
        assert (a.float() - b.float()).abs().max() <= tol * den, n


@cuda
def test_prep_kernels_against_the_torch_chain():
    """scan_prep / scan_post_sort / bnd_prep, output by output."""
    from seam.kernels import kv_prep
    pp = kv_prep._load()
    if pp is None:
        pytest.skip(f"kv_prep unavailable: {kv_prep._err}")
    B, T, C, kq, kk, nu, G, m, cap = 3, 512, 128, 16, 8, 4, 5, 300, 32
    for dtype in (torch.float32, torch.bfloat16):
        args, _ = _args(B, T, C, kq, kk, nu, G, m, cap, dtype, seed=3)
        qsid, qc, qch, ksid, kc, vsid, vc, Nk, Nv = args[:9]
        qc, kc, vc = qc.detach(), kc.detach(), vc.detach()
        # absent keys / queries carry the pad slot Nk
        ksid = ksid.clone()
        ksid[:, ::5, -1] = Nk
        qsid = qsid.clone()
        qsid[:, ::3, 0] = Nk
        dev = vc.device
        nc, W = T // C, C * kk
        i32, f32, i64 = torch.int32, torch.float32, torch.int64
        ksm = torch.empty(B, nc, W, dtype=i32, device=dev)
        kcf = torch.empty(B, nc, W, dtype=f32, device=dev)
        qsAi = torch.empty(B, nc, C, kq, dtype=i32, device=dev)
        qcA = torch.empty(B, nc, C, kq, dtype=f32, device=dev)
        qs_cm = torch.empty(nc, B, C, kq, dtype=i64, device=dev)
        qc_cm = torch.empty(nc, B, C, kq, dtype=f32, device=dev)
        qch_cm = torch.empty(nc, B, C, kq, dtype=i32, device=dev)
        vs_cm = torch.empty(nc, B, C, nu, dtype=i32, device=dev)
        vc_cm = torch.empty(nc, B, C, nu, dtype=dtype, device=dev)
        nused = torch.zeros(nc, B, dtype=i32, device=dev)
        wkey = torch.empty(B, T * nu, dtype=i32, device=dev)
        pp.scan_prep(ksid.contiguous(), kc.contiguous(), qsid.contiguous(),
                     qc.contiguous(), qch.contiguous(), vsid.contiguous(),
                     vc.contiguous(), ksm, kcf, qsAi, qcA, qs_cm, qc_cm,
                     qch_cm, vs_cm, vc_cm, nused, wkey, C, Nk, Nv)
        # the value writes' sort key (chunk, slot) and, after the stable
        # sort, every chunk's writes in (slot, token) order
        tok = torch.arange(T, device=dev).view(1, T, 1).expand(B, T, nu)
        r_wkey = ((tok // C) * (Nv + 1) + vsid).reshape(B, T * nu).int()
        assert torch.equal(wkey, r_wkey)
        skey, sord = wkey.sort(dim=-1, stable=True)
        w_vs = torch.empty(B, T * nu, dtype=i32, device=dev)
        w_c = torch.empty(B, T * nu, dtype=f32, device=dev)
        pp.writes_by_slot(skey, sord, vc.contiguous(), w_vs, w_c, C, Nv)
        r_slot = vsid.reshape(B, T * nu).gather(1, sord)
        r_tok = tok.reshape(B, T * nu).gather(1, sord)
        assert torch.equal(w_vs >> 15, r_slot)
        assert torch.equal(w_vs & 32767, (r_tok % C).int())
        assert torch.equal(w_c, vc.reshape(B, T * nu).float().gather(1, sord))
        # a chunk's writes stay together, slots ascending, tokens ascending
        # within a slot
        assert torch.equal(r_tok // C, torch.arange(T * nu, device=dev)
                           .expand(B, -1) // (C * nu))
        wv = w_vs.view(B, nc, C * nu).long()
        assert (wv[..., 1:] > wv[..., :-1]).all()
        r_ksm = ksid.reshape(B, nc, W).int()
        r_ksm = torch.where(r_ksm == Nk, torch.full_like(r_ksm, 2 ** 31 - 1),
                            r_ksm)
        assert torch.equal(ksm, r_ksm)
        assert (ksid == Nk).any()                 # pads are exercised
        assert torch.equal(kcf, kc.reshape(B, nc, W).float())
        qsA = qsid.long().clamp_max(Nk).reshape(B, nc, C, kq)
        assert torch.equal(qsAi, qsA.int())
        assert torch.equal(qcA, qc.reshape(B, nc, C, kq).float())
        for j in range(nc):
            t0 = j * C
            assert torch.equal(qs_cm[j], qsA[:, j])
            assert torch.equal(qc_cm[j], qcA[:, j])
            assert torch.equal(qch_cm[j], qch.reshape(B, nc, C, kq)[:, j])
            assert torch.equal(vs_cm[j], vsid[:, t0:t0 + C])
            assert torch.equal(vc_cm[j], vc[:, t0:t0 + C])
            assert torch.equal(
                nused[j], (vsid[:, :t0 + C].amax(dim=(1, 2)) + 1).int())
        ev_key, order = ksm.sort(-1)
        ev_tok = torch.empty(B, nc, W, dtype=i32, device=dev)
        ev_kc = torch.empty(B, nc, W, dtype=f32, device=dev)
        pp.scan_post_sort(order, kcf, ev_tok, ev_kc, kk)
        assert torch.equal(ev_tok, (order // kk).int())
        assert torch.equal(ev_kc, kc.reshape(B, nc, W).float()
                           .gather(2, order))
        winv = torch.rand(B, T, device=dev) + 0.5
        ar = torch.arange(W, device=dev)
        for j in range(nc - 1):
            t0, t1 = j * C, (j + 1) * C
            inv = torch.full((B, Nk + 1), W, dtype=i64, device=dev)
            ks = torch.empty(B, W, dtype=i64, device=dev)
            colrow = torch.empty(B, W, dtype=i64, device=dev)
            canon = torch.empty(B, W, dtype=torch.bool, device=dev)
            dep_row = torch.empty(B, W * nu, dtype=i64, device=dev)
            dep_val = torch.empty(B, W * nu, dtype=i64, device=dev)
            dep_c = torch.empty(B, W * nu, dtype=f32, device=dev)
            pp.bnd_prep(ksid.contiguous(), kc.contiguous(), vsid.contiguous(),
                        vc.contiguous(), winv, inv, ks, colrow, canon,
                        dep_row, dep_val, dep_c, j, C, Nk)
            r_ks = ksid[:, t0:t1].reshape(B, W).long()
            r_inv = torch.full((B, Nk + 1), W, dtype=i64, device=dev)
            r_inv.scatter_reduce_(1, r_ks, ar.expand(B, W), reduce="amin",
                                  include_self=True)
            r_inv[:, Nk] = W
            ksl = r_inv.gather(1, r_ks).reshape(B, C, kk)
            vs = vsid[:, t0:t1].long()
            dep = (kc[:, t0:t1].float()
                   * winv[:, t0:t1, None])[:, :, :, None] \
                * vc[:, t0:t1].float()[:, :, None, :]
            r_colrow = torch.full((B, W + 1), Nk, dtype=i64, device=dev)
            r_colrow.scatter_(1, ksl.reshape(B, -1), r_ks)
            r_colrow = r_colrow[:, :W]
            assert torch.equal(ks, r_ks)
            assert torch.equal(inv, r_inv)
            assert torch.equal(colrow, r_colrow)
            assert torch.equal(canon, r_inv.gather(1, r_colrow)
                               == ar.expand(B, W))
            assert torch.equal(dep_row, ksl[:, :, :, None].expand_as(dep)
                               .reshape(B, -1))
            assert torch.equal(dep_val, vs[:, :, None, :].expand_as(dep)
                               .reshape(B, -1))
            assert torch.equal(dep_c, dep.reshape(B, -1))


@cuda
@pytest.mark.parametrize("mode", ["sum_abs", "abs_sum"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("shape,kv", [
    ((2, 256, 128, 12, 8, 4, 4, 400, 16), 16),
    ((3, 512, 128, 16, 8, 4, 5, 300, 32), 64),
    ((2, 1024, 512, 64, 32, 4, 9, 4000, 128), 64),
])
def test_scan_out_is_the_dense_scan_plus_selection(shape, kv, dtype, mode):
    """KvChanScanOutFn: vsel and zz are the dense scan's Z, selected and
    gathered as head_attention / head_outputs do, bit for bit; the
    gradients through the selected-slot backward equal those through the
    dense dZ (the same products; the state gradient's atomics differ in
    order)."""
    from seam.kernels import kv_chan_cuda, kv_prep
    if not kv_chan_cuda.available() or kv_prep._load() is None:
        pytest.skip("kv_chan / kv_prep unavailable")
    B, T, C, kq, kk, nu, G, m, cap = shape
    args, leaves = _args(B, T, C, kq, kk, nu, G, m, cap, dtype, seed=5)
    Z = heads.chan_scan(*args)
    if mode == "abs_sum":
        tot = Z.detach().sum(2, dtype=torch.float32).abs()
    else:
        tot = heads.abs_sum_channels(Z, False)
    vr = heads._top_idx(tot, kv)
    zr = Z.gather(-1, vr.unsqueeze(2).expand(B, T, G, kv))
    out = heads.chan_scan_out(*args, kv, mode, False)
    assert out is not None
    vsel, zz = out
    assert type(zz.grad_fn).__name__ == "KvChanScanOutFnBackward"
    assert torch.equal(vsel, vr)
    assert zz.dtype == zr.dtype and torch.equal(zz, zr)
    assert zr.float().abs().max() > 0
    w = torch.randn(zr.shape, device=zr.device)
    gr = torch.autograd.grad((zr.float() * w).sum(), leaves)
    gf = torch.autograd.grad((zz.float() * w).sum(), leaves)
    for a, b, n in zip(gr, gf, ("qc", "kc", "vc", "rho")):
        den = a.float().abs().max().clamp_min(1e-9)
        tol = 2e-2 if dtype == torch.bfloat16 else 1e-4
        assert (a.float() - b.float()).abs().max() <= tol * den, \
            (n, (a.float() - b.float()).abs().max().item(), den.item())


@cuda
@pytest.mark.parametrize("out_sel", ["sum_abs", "abs_sum"])
@pytest.mark.parametrize("dtype", ["fp32", "bf16"])
def test_head_model_scan_out_matches_dense_path(out_sel, dtype, monkeypatch):
    """The whole head model through KvChanScanOutFn against the dense scan
    + head_outputs (SEAM_SCAN_OUT_REF=1): the same loss to the bit (the
    decode receives the same vsel and zz), gradients at rounding."""
    from test_heads import _small_cfg
    from seam.model import SeamModel
    cfg = _small_cfg(backend="cuda", T=128, C_chunk=64, kv_evict_every=64,
                     dtype=dtype, K=128, K_core=64, m_core=8192, pool=32,
                     key_attn=8, nu=4, qk_k=64, qk_delta=16, pos_window=32,
                     pos_k=32, pos_out=64, out_kc=16, mlp_delta=8,
                     sm_delta=32, sm_d2=32, sm_nh=4096, sm_ncap=1024,
                     gate_track=32, out_sel=out_sel)
    torch.manual_seed(1)
    tok = torch.randint(0, cfg.vocab_size, (2, cfg.T), device="cuda")
    res = []
    for ref in (True, False):
        with monkeypatch.context() as mp:
            if ref:
                mp.setenv("SEAM_SCAN_OUT_REF", "1")
            torch.manual_seed(0)
            m = SeamModel(cfg).cuda()
            out = m(tok, targets=tok)
            out["loss"].backward()
            res.append((out["loss"].detach().clone(),
                        m.blocks[1].head_A.grad.clone(),
                        m.blocks[1].w_out.grad.clone(),
                        m.blocks[0].w_v.grad.clone()))
    (l0, a0, w0, v0), (l1, a1, w1, v1) = res
    assert torch.equal(l0, l1), (l0.item(), l1.item())
    tol = 5e-2 if dtype == "bf16" else 1e-3
    for x, y, n in ((a0, a1, "head_A"), (w0, w1, "w_out"), (v0, v1, "w_v")):
        assert (x.float() - y.float()).abs().max() \
            <= tol * x.float().abs().max().clamp_min(1e-9), n


@cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("shape", [
    (3, 512, 128, 16, 8, 4, 5, 300, 32),      # 4 chunks: 3 carry reads
    (2, 1024, 512, 64, 32, 4, 9, 4000, 128),  # the recipe's widths
])
def test_chunk_read_row_batches_are_bit_identical(shape, dtype, monkeypatch):
    """chunk_read loads the carry's state rows nb at a time and applies
    them in the same order: Z equals the row-at-a-time kernel's (nb = 0)
    to the bit, for every nb."""
    from seam.kernels import kv_chan_cuda
    if not kv_chan_cuda.available():
        pytest.skip("kv_chan extension unavailable")
    B, T, C, kq, kk, nu, G, m, cap = shape
    args, _ = _args(B, T, C, kq, kk, nu, G, m, cap, dtype, seed=9)
    monkeypatch.setenv("SEAM_CHUNK_READ_NB", "0")
    Z0 = heads.chan_scan(*args).detach()
    # the carry must do real work: later chunks differ from an intra-only
    # read (queries hit keys written in earlier chunks)
    assert Z0[:, C:].float().abs().sum() > 0
    for nb in ("1", "3", "8"):
        monkeypatch.setenv("SEAM_CHUNK_READ_NB", nb)
        Z = heads.chan_scan(*args).detach()
        assert torch.equal(Z, Z0), (nb, int((Z != Z0).sum()))


@cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("shape,hub", [
    ((3, 512, 128, 16, 8, 4, 5, 300, 32), False),
    ((3, 512, 128, 16, 8, 4, 5, 300, 32), True),      # 4-write slices
    ((2, 1024, 512, 64, 32, 4, 9, 4000, 128), True),  # the recipe's widths
    ((2, 384, 96, 12, 8, 3, 4, 300, 32), True),       # ragged last slice
])
def test_sliced_intra_read_is_the_walk_at_rounding(shape, hub, dtype,
                                                   monkeypatch):
    """chunk_read's intra read over the chunk's writes sorted by (slot,
    token), cut into per-thread slices and stitched in slice order
    (SEAM_CHUNK_READ_INTRA=slices, the default), against the walk over the
    match row's nonzeros (=walk): the same products summed in another
    order, so Z is equal at fp32 rounding, and the sliced read is
    deterministic (no atomics). hub: dense match rows and value slots
    written by most tokens of a chunk, so one slot's writes span many
    slices."""
    from seam.kernels import kv_chan_cuda, kv_prep
    if not kv_chan_cuda.available() or kv_prep._load() is None:
        pytest.skip(f"kv_chan / kv_prep unavailable: {kv_prep._err}")
    B, T, C, kq, kk, nu, G, m, cap = shape
    args, leaves = _args(B, T, C, kq, kk, nu, G, m, cap, dtype, seed=11,
                         hub=hub)
    if hub:
        # the inputs do what they are for: a slot written by most of a
        # chunk's tokens (longer than a slice) and dense match rows
        vsid = args[5]
        per = -(-C * nu // 128)
        longest = max(int(torch.bincount(vsid[b, :C].reshape(-1).long())
                          .max()) for b in range(B))
        assert longest > 4 * per, (longest, per)
    monkeypatch.setenv("SEAM_CHUNK_READ_INTRA", "walk")
    Zw = heads.chan_scan(*args)
    monkeypatch.setenv("SEAM_CHUNK_READ_INTRA", "slices")
    Zs = heads.chan_scan(*args)
    Zs2 = heads.chan_scan(*args)
    assert torch.equal(Zs, Zs2)                   # deterministic
    assert Zs.dtype == Zw.dtype
    a, b = Zs.detach().float(), Zw.detach().float()
    scale = b.abs().max()
    assert scale > 0
    if hub:
        # many-term sums: most (token, channel) rows are nonzero
        assert (b[:, C // 2:].abs().sum(-1) > 0).float().mean() > 0.5
    # fp32: a few ulps of the largest partial sum; bf16: one ulp of the
    # stored value (2^-8 relative) where the fp32 sums round differently
    tol = 2 ** -7 if dtype == torch.bfloat16 else 2e-5
    err = (a - b).abs()
    assert err.max() <= tol * scale, (err.max().item(), scale.item())
    frac = (err > 0).float().mean().item()
    assert frac < (1e-3 if dtype == torch.bfloat16 else 0.5), frac
    # the backward runs from the saved wiring and dZ alone
    w = torch.randn(Zw.shape, device=Zw.device).to(Zw.dtype)
    gw = torch.autograd.grad((Zw.float() * w.float()).sum(), leaves)
    gs = torch.autograd.grad((Zs.float() * w.float()).sum(), leaves)
    for x, y, n in zip(gw, gs, ("qc", "kc", "vc", "rho")):
        den = x.float().abs().max().clamp_min(1e-9)
        tol = 2e-2 if dtype == torch.bfloat16 else 1e-4
        assert (x.float() - y.float()).abs().max() <= tol * den, n


@cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("shape,kv,hub", [
    ((2, 256, 128, 12, 8, 4, 4, 400, 16), 16, False),
    ((3, 256, 128, 16, 8, 3, 5, 300, 8), 32, True),   # nu = 3
    ((2, 1024, 512, 64, 32, 4, 9, 4000, 128), 64, True),  # the recipe's
    ((2, 384, 96, 12, 8, 4, 4, 300, 32), 24, True),   # 4 chunks (dense state)
])
def test_selected_backward_fused_matches_two_kernels(shape, kv, hub, dtype,
                                                     monkeypatch):
    """The scan's backward at the selected value slots: one kernel per
    token computes the match gradient da from the selected score gradients,
    the value coefficients' share, and the match kernels' gradients from da
    (cuda/kv_chan.cu intra_bwd_sel), against the gather kernel that writes
    da to a [B, nc, G, C, C] buffer and intra_bwd_ch that reads it back
    (SEAM_INTRA_BWD_REF=1). The same sums in another order: every gradient
    equal at fp32 rounding."""
    from seam.kernels import kv_chan_cuda, kv_prep
    if not kv_chan_cuda.available() or kv_prep._load() is None:
        pytest.skip("kv_chan / kv_prep unavailable")
    B, T, C, kq, kk, nu, G, m, cap = shape
    args, leaves = _args(B, T, C, kq, kk, nu, G, m, cap, dtype, seed=29,
                         hub=hub)
    v, z = heads.chan_scan_out(*args, kv, "sum_abs", False)
    w = torch.randn(z.shape, device=z.device)
    monkeypatch.setenv("SEAM_INTRA_BWD_REF", "1")
    gr = torch.autograd.grad((z.float() * w).sum(), leaves,
                             retain_graph=True)
    monkeypatch.delenv("SEAM_INTRA_BWD_REF")
    gf = torch.autograd.grad((z.float() * w).sum(), leaves)
    for x, y, n in zip(gr, gf, ("qc", "kc", "vc", "rho")):
        assert x.dtype == y.dtype and x.shape == y.shape, n
        den = x.float().abs().max()
        assert den > 0, n
        err = (x.float() - y.float()).abs().max()
        # fp32 sums of up to C * G terms in another order; a bf16 gradient
        # is those sums rounded to bf16 (one ulp where they straddle)
        tol = 2 ** -7 if dtype == torch.bfloat16 else 2e-5
        assert err <= tol * den, (n, err.item(), den.item())


@cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("shape,hub", [
    ((3, 512, 128, 16, 8, 4, 5, 300, 32), False),     # 4 chunks, dense state
    ((3, 512, 128, 16, 8, 4, 5, 300, 32), True),
    ((2, 1024, 512, 64, 32, 4, 9, 4000, 128), True),  # the recipe's widths
    ((2, 384, 96, 12, 8, 3, 4, 300, 32), True),       # ragged last slice
])
def test_read_accumulator_window_is_bit_identical(shape, hub, dtype,
                                                  monkeypatch):
    """chunk_read's accumulator holds a window of W value slots
    (SEAM_CHUNK_READ_W; cuda/kv_chan.cu): a sequence that uses more takes
    each channel in several passes, each keeping its window's terms. Per
    slot the same terms in the same order, so Z is equal to the bit for
    every window: the bound (0), smaller than the slots in use (several
    passes, down to one group of four slots), and the window sized from
    earlier calls (auto, the default), for the scan and for the scan with
    the selection folded in (packed state, zeros written only below the
    selection's bound), with the sliced intra read and with the walk."""
    from seam.kernels import kv_chan_cuda, kv_prep
    if not kv_chan_cuda.available() or kv_prep._load() is None:
        pytest.skip("kv_chan / kv_prep unavailable")
    B, T, C, kq, kk, nu, G, m, cap = shape
    args, leaves = _args(B, T, C, kq, kk, nu, G, m, cap, dtype, seed=23,
                         hub=hub)
    kv = min(64, T * nu)
    nused = int(args[5].max()) + 1                # value slots in use
    assert nused > 64
    for intra in ("walk", "slices"):              # Z0 ends as the slices'
        monkeypatch.setenv("SEAM_CHUNK_READ_INTRA", intra)
        monkeypatch.setenv("SEAM_CHUNK_READ_W", "0")
        Z0 = heads.chan_scan(*args).detach()
        v0, z0 = heads.chan_scan_out(*args, kv, "sum_abs", False)
        assert Z0[:, C:].float().abs().sum() > 0  # the carry does real work
        for w in ("4", "36", str(nused // 2), str(nused - 1), str(nused),
                  str(4 * nused)):
            monkeypatch.setenv("SEAM_CHUNK_READ_W", w)
            Z = heads.chan_scan(*args).detach()
            assert torch.equal(Z, Z0), \
                (intra, w, int((Z != Z0).sum()),
                 (Z.float() - Z0.float()).abs().max().item())
            v, z = heads.chan_scan_out(*args, kv, "sum_abs", False)
            assert torch.equal(v, v0) and torch.equal(z, z0), (intra, w)
    # auto: the first calls run at the bound, later ones at a window sized
    # from the sampled slot counts; a sequence above it is still exact
    monkeypatch.setenv("SEAM_CHUNK_READ_INTRA", "slices")
    monkeypatch.delenv("SEAM_CHUNK_READ_W")
    kv_chan_cuda._CR_W.clear()
    for _ in range(3):
        assert torch.equal(heads.chan_scan(*args).detach(), Z0)
    torch.cuda.synchronize()
    for _ in range(10):
        assert torch.equal(heads.chan_scan(*args).detach(), Z0)
    wins = [max(st["hist"]) for st in kv_chan_cuda._CR_W.values()
            if st["hist"]]
    assert wins and max(wins) <= nused, (wins, nused)
    # a window learned on few slots, then a sequence with many more
    for st in kv_chan_cuda._CR_W.values():
        st["hist"].clear()
        st["hist"].append(8)
        st["pend"] = False
        st["n"] = 1
    assert torch.equal(heads.chan_scan(*args).detach(), Z0)
    kv_chan_cuda._CR_W.clear()


@cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("shape,hub", [
    ((2, 256, 128, 12, 8, 4, 4, 400, 16), False),
    ((3, 256, 128, 16, 8, 4, 5, 300, 8), True),       # rows truncated at R
    ((2, 1024, 512, 64, 32, 4, 9, 4000, 128), True),  # the recipe's widths
])
def test_packed_state_is_the_dense_state(shape, hub, dtype):
    """kv_prep.state_cnt / state_pack / q_resolve: the packed state after
    the first boundary holds, for every query of the next chunk, exactly
    its key row's live entries of the dense state [B, Nk + 1, R], in the
    row's order, and nothing else of that row is live."""
    from seam.attention import _kv_boundary
    from seam.kernels import kv_prep
    from seam.kernels.ledger_rows import rows_set
    pp = kv_prep._load()
    if pp is None:
        pytest.skip(f"kv_prep unavailable: {kv_prep._err}")
    B, T, C, kq, kk, nu, G, m, cap = shape
    args, _ = _args(B, T, C, kq, kk, nu, G, m, cap, dtype, seed=13, hub=hub)
    qsid, qc, qch, ksid, kc, vsid, vc, Nk, Nv = args[:9]
    R = cap
    dev = vc.device
    W = C * kk
    i32, f32, i64 = torch.int32, torch.float32, torch.int64
    winv = torch.rand(B, T, device=dev) + 0.5
    inv = torch.full((B, Nk + 1), W, dtype=i64, device=dev)
    ks = torch.empty(B, W, dtype=i64, device=dev)
    colrow = torch.empty(B, W, dtype=i64, device=dev)
    canon = torch.empty(B, W, dtype=torch.bool, device=dev)
    dep_row = torch.empty(B, W * nu, dtype=i64, device=dev)
    dep_val = torch.empty(B, W * nu, dtype=i64, device=dev)
    dep_c = torch.empty(B, W * nu, dtype=f32, device=dev)
    pp.bnd_prep(ksid.contiguous(), kc.detach().contiguous(),
                vsid.contiguous(), vc.detach().contiguous(), winv, inv, ks,
                colrow, canon, dep_row, dep_val, dep_c, 0, C, Nk)
    S_id = torch.full((B, Nk + 1, R), Nv, dtype=i32, device=dev)
    S_c = torch.zeros(B, Nk + 1, R, dtype=f32, device=dev)
    rep_id, rep_c, wrow, dest, _cpos = _kv_boundary(
        S_id, S_c, ks, colrow, canon, dep_row, dep_val, dep_c, W, R, Nk,
        Nv, 0, 0)
    rows_set(S_id, wrow, rep_id)
    rows_set(S_c, wrow, rep_c)
    S_id[:, Nk] = Nv
    S_c[:, Nk] = 0
    cnt = torch.zeros(B, W, dtype=i32, device=dev)
    pp.state_cnt(dest, cnt, R)
    pend = torch.cumsum(cnt, 1, dtype=i32)
    P_id = torch.full((B, W * nu), -7, dtype=i32, device=dev)
    P_c = torch.full((B, W * nu), float("nan"), dtype=f32, device=dev)
    pp.state_pack(dest, dep_val, rep_c, cnt, pend, P_id, P_c, R)
    # the next chunk's queries (pads carry the row Nk)
    qs = qsid[:, C:2 * C].long().clamp_max(Nk).contiguous()
    qs[:, ::7, 0] = Nk
    qoff = torch.empty(B, C, kq, dtype=i64, device=dev)
    qn = torch.empty(B, C, kq, dtype=i32, device=dev)
    pp.q_resolve(qs, inv, cnt, pend, qoff, qn)
    rows_id = S_id.gather(1, qs.reshape(B, -1, 1).expand(-1, -1, R))
    rows_c = S_c.gather(1, qs.reshape(B, -1, 1).expand(-1, -1, R))
    live = rows_id < Nv
    n = qn.reshape(B, -1).long()
    ar = torch.arange(R, device=dev)
    # live entries are the first qn of the row
    assert torch.equal(live, ar[None, None, :] < n[:, :, None])
    idx = (qoff.reshape(B, -1, 1) + ar[None, None, :]).clamp_max(W * nu - 1)
    got_id = P_id.gather(1, idx.reshape(B, -1)).reshape(B, -1, R)
    got_c = P_c.gather(1, idx.reshape(B, -1)).reshape(B, -1, R)
    assert torch.equal(got_id[live], rows_id[live])
    assert torch.equal(got_c[live], rows_c[live])
    # the inputs do what they are for: queries hit stored rows, some rows
    # are full (the boundary evicted), and the packing is tight
    assert int(n.max()) == R if hub else int(n.max()) > 0
    assert (n == 0).any() and (n > 0).any()
    assert torch.equal(pend[:, -1].long(), (S_id < Nv).sum((1, 2)))


@cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("shape,kv,hub", [
    ((2, 256, 128, 12, 8, 4, 4, 400, 16), 16, False),
    ((3, 256, 128, 16, 8, 4, 5, 300, 8), 32, True),
    ((2, 1024, 512, 64, 32, 4, 9, 4000, 128), 64, True),
])
def test_scan_out_packed_state_is_bit_identical(shape, kv, hub, dtype,
                                                monkeypatch):
    """KvChanScanOutFn with two chunks reads the carried state packed
    (kv_prep state_pack) and runs its backward on the packed entries:
    selection and selected scores bit-identical to the dense state's
    (SEAM_KV_STATE_REF=1), gradients equal (the state gradient's atomics
    differ in order; the dense backward rebuilds the state's coefficients
    by atomic adds where the packed one keeps the forward's)."""
    from seam.kernels import kv_chan_cuda, kv_prep
    if not kv_chan_cuda.available() or kv_prep._load() is None:
        pytest.skip("kv_chan / kv_prep unavailable")
    B, T, C, kq, kk, nu, G, m, cap = shape
    args, leaves = _args(B, T, C, kq, kk, nu, G, m, cap, dtype, seed=17,
                         hub=hub)
    monkeypatch.setenv("SEAM_KV_STATE_REF", "1")
    vr, zr = heads.chan_scan_out(*args, kv, "sum_abs", False)
    monkeypatch.delenv("SEAM_KV_STATE_REF")
    vp, zp = heads.chan_scan_out(*args, kv, "sum_abs", False)
    assert torch.equal(vp, vr)
    assert zp.dtype == zr.dtype and torch.equal(zp, zr), \
        (int((zp != zr).sum()), (zp.float() - zr.float()).abs().max().item())
    # the carry does real work in the second chunk
    assert zr[:, C:].float().abs().sum() > 0
    w = torch.randn(zr.shape, device=zr.device)
    gr = torch.autograd.grad((zr.float() * w).sum(), leaves)
    gp = torch.autograd.grad((zp.float() * w).sum(), leaves)
    for a, b, n in zip(gr, gp, ("qc", "kc", "vc", "rho")):
        den = a.float().abs().max().clamp_min(1e-9)
        tol = 2e-2 if dtype == torch.bfloat16 else 1e-4
        assert (a.float() - b.float()).abs().max() <= tol * den, \
            (n, ((a.float() - b.float()).abs().max() / den).item())


@cuda
@pytest.mark.parametrize("k16", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("shape,kv,hub", [
    ((2, 256, 128, 12, 8, 4, 4, 400, 16), 16, False),
    ((2, 256, 128, 12, 8, 4, 4, 40, 16), 64, False),  # fewer slots than kv
    ((3, 512, 128, 16, 8, 4, 5, 300, 32), 64, True),  # 4 chunks
    ((2, 1024, 512, 64, 32, 4, 9, 4000, 128), 64, True),
])
def test_scan_select_is_the_three_stages(shape, kv, hub, dtype, k16,
                                         monkeypatch):
    """cuda/scan_select.cu (the selection key, its top-kv and the selected
    scores in one kernel over the value slots in use, with the read
    leaving the rest of Z unwritten) against abs_sum_channels + _top_idx +
    gather on the fully written Z (SEAM_SCAN_SELECT_REF=1): the same slots
    and scores, bit for bit, also where fewer slots are in use than kv
    (the selection then takes the lowest unused slots, whose scores are
    zero) and with the bf16 key."""
    from seam.kernels import kv_chan_cuda, kv_prep, row_topk, scan_select
    if not kv_chan_cuda.available() or kv_prep._load() is None \
            or not row_topk.available() or scan_select._load() is None:
        pytest.skip("kv_chan / kv_prep / row_topk / scan_select unavailable")
    B, T, C, kq, kk, nu, G, m, cap = shape
    args, leaves = _args(B, T, C, kq, kk, nu, G, m, cap, dtype, seed=23,
                         hub=hub)
    vsid, Nv = args[5], args[8]
    monkeypatch.setenv("SEAM_SCAN_SELECT_REF", "1")
    vr, zr = heads.chan_scan_out(*args, kv, "sum_abs", k16)
    monkeypatch.delenv("SEAM_SCAN_SELECT_REF")
    assert scan_select.usable(args[6], Nv, kv, "sum_abs")
    vf, zf = heads.chan_scan_out(*args, kv, "sum_abs", k16)
    assert vf.dtype == vr.dtype and torch.equal(vf, vr)
    assert zf.dtype == zr.dtype and torch.equal(zf, zr)
    assert zr.float().abs().max() > 0
    nused = int(vsid.max()) + 1
    if m <= 40:
        # the case is what it claims: unused slots are selected
        assert nused < kv and int(vr.max()) >= nused
    w = torch.randn(zr.shape, device=zr.device)
    gr = torch.autograd.grad((zr.float() * w).sum(), leaves)
    gf = torch.autograd.grad((zf.float() * w).sum(), leaves)
    for a, b, n in zip(gr, gf, ("qc", "kc", "vc", "rho")):
        den = a.float().abs().max().clamp_min(1e-9)
        tol = 2e-2 if dtype == torch.bfloat16 else 1e-4
        assert (a.float() - b.float()).abs().max() <= tol * den, n

