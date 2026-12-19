"""heads._wq_ev_prep_call (one Triton program per token) against the torch
chain heads._wq_ev_prep: ids / rows / channels / coefficients / the
deduplicated targets exactly, the targets' summed factors at fp32 rounding
(the chain sums them by scatter_add_, the kernel in a fixed order)."""

import pytest
import torch

from seam import heads

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@cuda
@pytest.mark.parametrize("P,Q,G,mc,mh", [(32, 64, 9, 4096, 1024),
                                         (16, 32, 3, 512, 512),
                                         (32, 128, 9, 1 << 17, 1 << 16)])
def test_wq_prep_kernel_matches_chain(P, Q, G, mc, mh):
    if not heads._wq_prep_usable(torch.zeros(1, P, device="cuda"),
                                 torch.zeros(1, Q, device="cuda"),
                                 torch.zeros(G, G), max(mc, mh)):
        pytest.skip("kernel unavailable")
    g = torch.Generator().manual_seed(P + Q)
    B, T = 2, 50
    top = mc + (G - 1) * mh
    pool_id = torch.randint(0, top, (B, T, P), generator=g)
    pool_c = torch.randn(B, T, P, generator=g).to(torch.bfloat16)
    # query targets with many repeats of the same core feature, in and
    # across channels, and some padding ids
    core = torch.randint(0, 40, (B, T, Q), generator=g)
    ch = torch.randint(0, G, (B, T, Q), generator=g)
    q_ids = torch.where(ch == 0, core, mc + (ch - 1) * mh + core)
    q_ids[0, 0] = 7                                 # one target only
    dq = torch.randn(B, T, Q, generator=g)
    dq[0, 1, :5] = 0.0
    A = torch.randn(G, G, generator=g)
    args = [x.cuda() for x in (dq, pool_id, pool_c, q_ids, A)]
    ref = heads._wq_ev_prep(*args, mc, mh)
    out = heads._wq_ev_prep_call(*args, mc, mh)
    names = ("rows", "gin", "c", "acc", "uid")
    for nm, r, o in zip(names, ref, out):
        assert r.shape == o.shape, nm
        if nm == "acc":
            assert torch.allclose(o, r, rtol=1e-5, atol=1e-6), nm
            # exact where a target has one entry
        else:
            assert torch.equal(o.to(r.dtype), r), nm
    # deterministic
    out2 = heads._wq_ev_prep_call(*args, mc, mh)
    assert all(torch.equal(a, b) for a, b in zip(out, out2))


@cuda
@pytest.mark.parametrize("row_norm", [True, False])
def test_ev_group_matches_fp64(row_norm):
    """heads._ev_group_call (tokens grouped per block, contributions
    combined in shared memory) against an fp64 evaluation of the evidence
    increments, with hot addresses (few rows, many tokens): within the
    error of _ev_chan's own atomics."""
    if not heads._ev_group_usable(torch.zeros(1, 32, device="cuda"),
                                  torch.zeros(1, 64, device="cuda"),
                                  torch.zeros(1, device="cuda"),
                                  torch.zeros(1, device="cuda")):
        pytest.skip("ev_group extension unavailable")
    g = torch.Generator().manual_seed(5)
    N, K, KO, G, m, D = 300, 32, 64, 9, 200, 64
    rows = torch.stack([torch.randperm(m, generator=g)[:K] for _ in range(N)])
    rows[:, :4] = torch.arange(4)                # hot rows in every token
    rows = rows.int().cuda()
    c = torch.randn(N, K, generator=g).cuda()
    gin = torch.randint(0, G, (N, K), generator=g).int().cuda()
    tr = torch.randint(0, 400, (m, D), generator=g).int().cuda()
    uid = torch.stack([torch.randperm(400, generator=g)[:KO].sort().values
                       for _ in range(N)]).int().cuda()
    acc = torch.randn(N, KO, G, generator=g).cuda()
    ev0 = torch.randn(m, D, generator=g).cuda()
    outs = {}
    for name, fn in (("group", heads._ev_group_call),
                     ("chan", heads._ev_chan_call)):
        ev, ev2 = ev0.clone(), ev0.abs().clone()
        fn(rows, c, gin, tr, uid, acc, ev, ev2, row_norm)
        outs[name] = (ev - ev0, ev2 - ev0.abs())
    # fp64 reference
    vr = c.double()
    if row_norm:
        ss = (vr * vr).sum(1, keepdim=True).expand(N, K)
    else:
        same = gin[:, :, None] == gin[:, None, :]
        ss = (same * (vr * vr)[:, None, :]).sum(-1)
    xi = vr / (ss / K).clamp_min(1e-30).sqrt()
    tg = tr[rows.long()]
    pos = torch.searchsorted(uid.long(), tg.long().reshape(N, -1)) \
        .clamp(max=KO - 1).reshape(N, K, D)
    fnd = uid.long().gather(1, pos.reshape(N, -1)).reshape(N, K, D) \
        == tg.long()
    dg = acc.double()[torch.arange(N, device="cuda")[:, None, None], pos,
                      gin.long()[:, :, None].expand(N, K, D)]
    con = torch.where(fnd, dg * xi[:, :, None], torch.zeros(
        (), dtype=torch.float64, device="cuda"))
    off = (rows.long()[:, :, None] * D + torch.arange(D, device="cuda")) \
        .reshape(-1)
    f1 = torch.zeros(m * D, dtype=torch.float64, device="cuda") \
        .index_add_(0, off, con.reshape(-1)).view(m, D)
    f2 = torch.zeros(m * D, dtype=torch.float64, device="cuda") \
        .index_add_(0, off, (con * con).reshape(-1)).view(m, D)
    assert int(fnd.sum()) > 1000
    for name in ("group", "chan"):
        d1, d2 = outs[name]
        assert float((d1.double() - f1).abs().max()) <= \
            2e-4 * float(f1.abs().max()), name
        assert float((d2.double() - f2).abs().max()) <= \
            2e-4 * float(f2.abs().max()), name
