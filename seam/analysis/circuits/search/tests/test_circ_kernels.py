"""circ_kernels (the circuit search's fast path) against the torch ops of
circuit_lib.Circ.mlp's reference path (SEAM_CIRC_REF=1), in fp64 as the
oracle: values and gradients at fp32 rounding. GPU only."""
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(),
                                reason="Triton kernels need a GPU")


def _tables(m=3000, D=128, nh=4096, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    a1s = torch.randint(0, nh, (m, D), device="cuda", generator=g,
                        dtype=torch.int32)
    g1 = torch.randn(m, D, device="cuda", generator=g).to(torch.bfloat16)
    return a1s, g1


@pytest.mark.parametrize("mask", ["none", "dense", "rows"])
def test_drive(mask):
    import circ_kernels as CK
    N, K, nh = 300, 128, 4096
    a1s, g1 = _tables(nh=nh)
    m, D = a1s.shape
    ii = torch.randint(0, m, (N, K), device="cuda")
    ii[:, :5] = 7                      # repeated ids (Zipf-heavy rows)
    x = torch.randn(N, K, device="cuda", requires_grad=True)
    dm = row = None
    if mask == "dense":
        dm = (torch.rand(m, D, device="cuda") > 0.3).float().requires_grad_()
        row = ii
    elif mask == "rows":
        dm = (torch.rand(41, D, device="cuda") > 0.3).float().requires_grad_()
        row = torch.randint(0, 41, (N, K), device="cuda")
    u, drv = CK.DriveFn.apply(x, ii, a1s, g1, dm, row, nh)
    du = torch.randn(N, nh, device="cuda")
    gr = torch.autograd.grad(u, [x] + ([dm] if dm is not None else []), du)
    # the oracle: the reference's ops in fp64
    xd = x.detach().double().requires_grad_()
    w = g1.double()[ii].reshape(N, K * D)
    dmd = None
    if dm is not None:
        dmd = dm.detach().double().requires_grad_()
        w = w * dmd[row].reshape(N, K * D)
    tgt = a1s[ii].long().reshape(N, K * D)
    ur = torch.zeros(N, nh, dtype=torch.float64, device="cuda").scatter_add(
        1, tgt, w * xd.repeat_interleave(D, 1))
    drr = torch.zeros(N, nh, dtype=torch.bool, device="cuda").scatter_(
        1, tgt, True)
    grr = torch.autograd.grad(ur, [xd] + ([dmd] if dmd is not None else []),
                              du.double())
    assert torch.equal(drv, drr)
    tol = lambda r: 1e-5 * r.abs().max() + 1e-6
    assert (u.double() - ur).abs().max() <= tol(ur)
    for a, b in zip(gr, grr):
        assert (a.double() - b).abs().max() <= tol(b)


def test_push():
    import circ_kernels as CK
    N, KO, nh, mw, C = 300, 128, 4096, 5000, 32
    g = torch.Generator(device="cuda").manual_seed(1)
    push_b = torch.randint(0, mw, (nh, C), device="cuda", generator=g)
    push_b[0, :3] = 11                 # a neuron pushing twice onto one id
    push_w = torch.randn(nh, C, device="cuda", generator=g)
    # the push table by target (circuit_lib.Circ._push_in's construction)
    c = push_b.reshape(-1)
    r = torch.arange(nh, device="cuda").repeat_interleave(C)
    w = push_w.reshape(-1)
    o = torch.argsort(c, stable=True)
    c, r, w = c[o], r[o], w[o]
    deg = torch.bincount(c, minlength=mw)
    D = 1 << max(0, int(deg.max()) - 1).bit_length()
    slot = torch.arange(len(c), device="cuda") - (torch.cumsum(deg, 0)
                                                  - deg)[c]
    nin = torch.zeros(mw, D, dtype=torch.int32, device="cuda")
    win = torch.zeros(mw, D, device="cuda")
    nin[c, slot] = r.int()
    win[c, slot] = w
    h = torch.randn(N, nh, device="cuda", requires_grad=True)
    oi = torch.randint(0, mw + 300, (N, KO), device="cuda")  # some >= mw
    z = CK.PushFn.apply(h, oi, nin, win, mw)
    dz = torch.randn(N, KO, device="cuda")
    gh, = torch.autograd.grad(z, h, dz)
    # the oracle: push_z's sparse product in fp64, gathered
    Wt = torch.sparse_coo_tensor(
        torch.stack([push_b.reshape(-1), torch.arange(nh, device="cuda")
                     .repeat_interleave(C)]), push_w.reshape(-1).double(),
        (mw, nh)).coalesce()
    hd = h.detach().double().requires_grad_()
    zall = torch.sparse.mm(Wt, hd.t()).t()
    zr = zall.gather(1, oi.clamp_max(mw - 1))
    zr = torch.where(oi < mw, zr, torch.zeros_like(zr))
    ghr, = torch.autograd.grad(zr, hd, dz.double())
    assert (z.double() - zr).abs().max() <= 1e-5 * zr.abs().max()
    assert (gh.double() - ghr).abs().max() <= 1e-5 * ghr.abs().max()


def test_rowdot():
    import circ_kernels as CK
    g = torch.Generator(device="cuda").manual_seed(2)
    A = torch.randn(5000, 128, device="cuda", generator=g)
    idx = torch.randint(0, 5000, (300, 128), device="cuda", generator=g)
    v = torch.randn(300, 128, device="cuda", generator=g,
                    requires_grad=True)
    o = CK.RowDotFn.apply(A, idx, v)
    do = torch.randn_like(o)
    dv, = torch.autograd.grad(o, v, do)
    vd = v.detach().double().requires_grad_()
    orf = (A.double()[idx] * vd[:, None, :]).sum(-1)
    dvr, = torch.autograd.grad(orf, vd, do.double())
    assert (o.double() - orf).abs().max() <= 1e-5 * orf.abs().max()
    assert (dv.double() - dvr).abs().max() <= 1e-5 * dvr.abs().max()
