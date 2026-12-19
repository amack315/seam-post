"""The push MLP's kernels (seam/kernels/push_ops.py) against the torch path
of seam/push_mlp.py and fp64 dense forms (README.md "Correctness protocol"): selections
bitwise, values and gradients at fp32 rounding. GPU only.

  * pull_fwd / pull_bwd: against the fp64 dense W and the torch pull, with
    sentinel-padded kept lists, duplicate edges and an absent target;
  * select: against the torch select_general (gate_scores + the chunked
    scratch) and the per-token brute force of the rule, beta 0 / small /
    large, and at a production-like shape (m_out 2^17, 256 kept x 32);
  * the CSR cache: a write through push_b (as push_mlp.refresh does)
    misses it;
  * the fused site with the kernels against SEAM_PUSH_REF=1 (the torch
    path): selection, values, every gradient.
"""

import pytest
import torch

from seam import push_mlp
from tests.test_gated_sparse_mlp import _shapes, cuda_ext
from tests.test_push_mlp import _brute, _lists, _push_table


def _ops():
    from seam.kernels import push_ops
    if not torch.cuda.is_available() or push_ops.load_error() is not None:
        pytest.skip("needs the push_ops extension")
    return push_ops


@pytest.fixture(autouse=True)
def _pos_sel(monkeypatch):
    monkeypatch.setenv("SEAM_POS_SEL", "ncap,gate")
    monkeypatch.delenv("SEAM_PUSH_REF", raising=False)
    yield


@cuda_ext
@pytest.mark.parametrize("mode", ["auto", "push", "csr", "csr-ref"])
@pytest.mark.parametrize("shape", [(10, 12, 20, 96, 40, 5),
                                   (64, 64, 256, 8192, 4096, 32),
                                   (8, 16, 40, 64, 300, 40)])
def test_pull_kernels_match_dense(shape, mode, monkeypatch):
    po = _ops()
    monkeypatch.setenv("SEAM_PUSH_PULL", mode)
    N, KO, KN, m, Nh, C = shape
    oi, nidx, h = _lists(N, KO, KN, m, Nh, 1)
    pb, pw = _push_table(Nh, C, m, seed=2)
    pb[3, 1] = pb[3, 0]                       # a duplicate edge
    # make some selected targets have edges (random tables rarely hit)
    oi[:, 0] = pb[nidx[:, 0].clamp(max=Nh - 1).long(), 0].long()
    oi = oi.sort(1).values
    for r in range(N):                        # keep ids distinct per token
        u = torch.unique(oi[r])
        if u.numel() < KO:
            extra = torch.tensor([j for j in range(m) if j not in set(
                u.tolist())][:KO - u.numel()])
            oi[r] = torch.cat([u, extra]).sort().values
    hd = torch.zeros(N, Nh + 1, dtype=torch.float64).scatter_(1, nidx, h)
    W = torch.zeros(Nh * m, dtype=torch.float64).index_add_(
        0, torch.arange(Nh).repeat_interleave(C) * m + pb.long().reshape(-1),
        pw.double().reshape(-1)).view(Nh, m)
    zd = (hd[:, :Nh] @ W).gather(1, oi)
    dev = "cuda"
    z = po.pull_fwd(oi.int().to(dev), nidx.int().to(dev),
                    h.float().to(dev), pb.to(dev), pw.to(dev), m)
    sc = zd.abs().max().clamp_min(1e-9)
    assert ((z.double().cpu() - zd).abs().max() / sc) < 1e-5
    # deterministic: the same bits twice
    z2 = po.pull_fwd(oi.int().to(dev), nidx.int().to(dev),
                     h.float().to(dev), pb.to(dev), pw.to(dev), m)
    assert torch.equal(z, z2)
    dz = torch.randn(N, KO, dtype=torch.float64)
    dz[:, 1] = 0.0
    dw, dh = po.pull_bwd(oi.to(dev), nidx.to(dev), h.float().to(dev),
                         dz.float().to(dev), pb.to(dev), pw.to(dev), m)
    plan = push_mlp.pull_plan(oi, nidx, pb, Nh, m)
    dw_r, dh_r = push_mlp.pull_bwd(plan, pw.double(), h, dz)
    s1 = dw_r.abs().max().clamp_min(1e-9)
    s2 = dh_r.abs().max().clamp_min(1e-9)
    assert ((dw.double().cpu() - dw_r).abs().max() / s1) < 1e-5
    assert ((dh.double().cpu() - dh_r).abs().max() / s2) < 1e-5
    if mode == "push":
        # dh is deterministic in the push-side form (a fixed shuffle tree)
        _, dh2 = po.pull_bwd(oi.to(dev), nidx.to(dev), h.float().to(dev),
                             dz.float().to(dev), pb.to(dev), pw.to(dev), m)
        assert torch.equal(dh, dh2)


@cuda_ext
def test_pull_modes_match_skewed(monkeypatch):
    """A trained-like table: most push slots on a few popular targets (the
    in-degree the CSR walk's cost follows), duplicate ids in the selected
    lists (every member of a run gets the edges in both forms), sentinel
    kept slots. Every SEAM_PUSH_PULL mode against fp64 and each other."""
    po = _ops()
    N, KO, KN, m, Nh, C = 256, 64, 256, 1 << 17, 4096, 32
    g = torch.Generator().manual_seed(5)
    pop = torch.randint(0, m, (48,), generator=g)
    pb = torch.randint(0, m, (Nh, C), generator=g)
    hot = torch.rand(Nh, C, generator=g) < 0.6
    pb[hot] = pop[torch.randint(0, 48, (int(hot.sum()),), generator=g)]
    pb = pb.int()
    pw = torch.randn(Nh, C, generator=g) * 0.3
    nidx = torch.stack([torch.randperm(Nh, generator=g)[:KN].sort().values
                        for _ in range(N)])
    nidx[:, -7:] = Nh                          # sentinel padding
    h = torch.randn(N, KN, generator=g).abs()
    h[:, -7:] = 0.0
    oi = torch.cat([pop[torch.randint(0, 48, (N, 40), generator=g)],
                    torch.randint(0, m, (N, KO - 40), generator=g)], 1)
    oi = oi.sort(1).values                     # duplicates kept
    dz = torch.randn(N, KO, generator=g)
    d = "cuda"
    args = (oi.int().to(d), nidx.int().to(d), h.float().to(d))
    tabs = (pb.to(d), pw.float().to(d), m)
    outs = {}
    for mode in ("csr-ref", "csr", "push", "auto"):
        monkeypatch.setenv("SEAM_PUSH_PULL", mode)
        z = po.pull_fwd(*args, *tabs)
        dw, dh = po.pull_bwd(*args, dz.to(d), *tabs)
        assert torch.equal(z, po.pull_fwd(*args, *tabs))
        outs[mode] = (z, dw, dh)
    # the hybrid's CSR branch is the CSR-walk kernel's arithmetic
    assert torch.equal(outs["csr"][0], outs["csr-ref"][0])
    # this table's selected in-degree is far over kept x C: auto = push
    assert torch.equal(outs["auto"][0], outs["push"][0])
    assert torch.equal(outs["auto"][2], outs["push"][2])
    # fp64: every member of a run of equal ids gets the edges
    hd = torch.zeros(N, Nh + 1, dtype=torch.float64).scatter_(
        1, nidx, h.double())
    W = torch.zeros(Nh * m, dtype=torch.float64).index_add_(
        0, torch.arange(Nh).repeat_interleave(C) * m + pb.long().reshape(-1),
        pw.double().reshape(-1)).view(Nh, m)
    zd = (hd[:, :Nh] @ W).gather(1, oi)
    sc = zd.abs().max()
    for z, _, _ in outs.values():
        assert ((z.double().cpu() - zd).abs().max() / sc) < 1e-5
    dWd = hd[:, :Nh].T @ torch.zeros(N, m, dtype=torch.float64) \
        .scatter_add_(1, oi, dz.double())
    dwd = dWd.gather(1, pb.long())             # [Nh, C]
    dhd = (torch.zeros(N, m, dtype=torch.float64).scatter_add_(
        1, oi, dz.double()) @ W.T)             # [N, Nh]
    dhd = torch.cat([dhd, torch.zeros(N, 1, dtype=torch.float64)], 1) \
        .gather(1, nidx)
    for _, dw, dh in outs.values():
        assert ((dw.double().cpu() - dwd).abs().max()
                / dwd.abs().max()) < 1e-5
        assert ((dh.double().cpu() - dhd).abs().max()
                / dhd.abs().max()) < 1e-5


@cuda_ext
def test_csr_cache_follows_writes():
    po = _ops()
    pb, _ = _push_table(64, 4, 100, seed=1, dev="cuda")
    o1, s1 = po.csr(pb, 100)
    o2, s2 = po.csr(pb, 100)
    assert o1 is o2
    pb[[3, 7]] = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], device="cuda",
                              dtype=torch.int32)
    o3, s3 = po.csr(pb, 100)
    assert o3 is not o1
    tb = pb.reshape(-1).long().cpu()
    assert torch.equal(o3.long().cpu(), torch.argsort(tb, stable=True))
    cnt = torch.bincount(tb, minlength=101)
    assert torch.equal(s3.long().cpu(),
                       torch.cat([torch.zeros(1, dtype=torch.long),
                                  cnt.cumsum(0)[:100]]))


def _sel_inputs(N, K, m, Nh, Dg, C, KN, seed):
    parts = _shapes(N, K, m, Nh, Dg, 4, 2, seed=seed, dev="cpu")
    idx, val, gain, adj_g, gadj = parts[:5]
    _, nidx, h = _lists(N, 1, KN, m, Nh, seed + 1)
    h = h.abs() * 2
    pb, pw = _push_table(Nh, C, m, seed=seed + 2)
    return idx, val, gain, adj_g, gadj, nidx, h.float(), pb, pw


@cuda_ext
@pytest.mark.parametrize("beta", [0.0, 0.05, 0.7, 5.0])
@pytest.mark.parametrize("shape", [(9, 16, 128, 48, 4, 6, 24, 8),
                                   (16, 64, 1 << 17, 4096, 8, 32, 256, 64)])
def test_select_matches_torch_and_brute(beta, shape):
    po = _ops()
    N, K, m, Nh, Dg, C, KN, KO = shape
    idx, val, gain, adj_g, gadj, nidx, h, pb, pw = _sel_inputs(
        N, K, m, Nh, Dg, C, KN, seed=8)
    bt = torch.tensor(beta)
    d = "cuda"
    args = [t.to(d) for t in (idx, val, gain, adj_g, gadj)]
    oi_t, og_t, ores_t, key_t = push_mlp.select_general(
        *args, 0.0, nidx.to(d), h.to(d), pb.to(d), pw.to(d), bt.to(d), KO,
        Nh, m)
    oi_f, og_f, ores_f, key_f = po.select(
        *args, 0.0, nidx.to(d), h.to(d), pb.to(d), pw.to(d), bt.to(d), KO,
        m)
    assert torch.equal(oi_t, oi_f)
    assert torch.equal(ores_t, ores_f)
    assert (og_t - og_f).abs().max() <= 1e-5 * og_t.abs().max() + 1e-6
    assert (key_t - key_f).abs().max() <= 1e-5 * key_t.abs().max() + 1e-6
    # deterministic: the same bits twice
    again = po.select(*args, 0.0, nidx.to(d), h.to(d), pb.to(d), pw.to(d),
                      bt.to(d), KO, m)
    assert all(torch.equal(a, b) for a, b in
               zip((oi_f, og_f, ores_f, key_f), again))
    if beta > 0 and m <= 4096:
        hd = torch.zeros(N, Nh + 1).scatter_(1, nidx, h)[:, :Nh]
        bf = _brute(idx, val.double(), gain.double(), adj_g, gadj.double(),
                    hd.double(), pb, pw.double(), beta, KO, m)
        assert torch.equal(oi_f.long().cpu(), bf)
    if beta > 0:
        # some outputs entered by pushes alone (og = 0 there)
        assert ((og_f == 0) & (key_f > 0)).any() or beta < 0.1


@cuda_ext
@pytest.mark.parametrize("mode", ["static0", "beta0", "beta"])
@pytest.mark.parametrize("ncap", [0, 256])
def test_fused_kernels_match_torch_path(mode, ncap, monkeypatch):
    _ops()
    from seam.kernels.gated_sparse_mlp import sparse_mlp2_site as fused
    N, K, m, Nh, Dg, D1, C = 32, 128, 8192, 4096, 8, 16, 16
    parts = _shapes(N, K, m, Nh, Dg, D1, 2, seed=3)
    idx, val, gain, adj_g, gadj, a1, g1, _a2, _g2, gam, gp = parts
    pb, pw = _push_table(Nh, C, m, seed=4, dev="cuda")
    beta = {"static0": None, "beta0": torch.tensor(0.0),
            "beta": torch.tensor(1.5)}[mode]
    learn = [val, gain, gadj, g1, gam, gp, pw]
    if beta is not None:
        learn.append(beta.cuda())

    def run(ref):
        if ref:
            monkeypatch.setenv("SEAM_PUSH_REF", "1")
        else:
            monkeypatch.delenv("SEAM_PUSH_REF", raising=False)
        L = [t.clone().requires_grad_(True) for t in learn]
        oi, y = fused(idx, L[0], L[1], adj_g, L[2], a1, L[3], None, None,
                      L[4], L[5], n_h=Nh, n_cap=ncap, gate=True, k_out=64,
                      push_b=pb, push_w=L[6],
                      beta=L[7] if beta is not None else None, m_out=m)
        gr = torch.randn(y.shape, generator=torch.Generator().manual_seed(5)
                         ).cuda()
        (y * gr).sum().backward()
        return oi, y, [t.grad for t in L]

    oi_r, y_r, g_r = run(True)
    oi_f, y_f, g_f = run(False)
    assert torch.equal(oi_r, oi_f)
    assert (y_r - y_f).abs().max() <= 1e-5 * y_r.abs().max() + 1e-6
    names = ["val", "gain", "gadj", "g1", "gamma", "gamma_p", "push_w",
             "beta"]
    for nm, a, b in zip(names, g_r, g_f):
        s = a.abs().max().clamp_min(1e-9)
        rel = ((a - b).abs().max() / s).item()
        assert rel < 1e-4, (nm, rel)
