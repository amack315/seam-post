"""The two fused selection kernels against the torch references they replace.

`kernels/select.py` (decode gate + top-K_out) must agree on the selected SET
per token — `topk(sorted=False)` puts winners in an arbitrary slot order, so
slot-aligned comparison is meaningless.

`kernels/merge.py` (residual merge) must be BITWISE identical including ties,
because that selection's live keys are always distinct.
"""

from __future__ import annotations

import pytest
import torch

from seam.attention import build_ledger

CUDA = torch.cuda.is_available()
pytestmark = pytest.mark.skipif(not CUDA, reason="needs CUDA")


# ----------------------------------------------------------- decode selector

def _ref_decode(s, tau, cand, t0, mode, gate_c, sigma_fixed, k_out):
    """The torch gate + topk of spec §3.4 steps 3-4, in fp32."""
    B, C, W = s.shape
    t = torch.arange(t0, t0 + C, device=s.device, dtype=torch.int32)
    legal = tau[:, None, :] < t[None, :, None]
    sf = s.float()
    if mode == "rms":
        sigma = ((sf * sf * legal).sum(-1) / legal.sum(-1).clamp_min(1)).sqrt()
        thr = (gate_c * sigma).clamp_min(1e-30).unsqueeze(-1)
    elif mode == "fixed":
        thr = torch.full((1, 1, 1), max(gate_c * sigma_fixed, 1e-30), device=s.device)
    else:
        thr = torch.full((1, 1, 1), 1e-30, device=s.device)
    key = torch.where(legal & (sf.abs() > thr), sf.abs(), torch.full_like(sf, -1.0))
    top = torch.topk(key, k_out, dim=-1, sorted=False)
    al = top.values > 0
    feat = torch.gather(cand[:, None, :].expand(B, C, W), 2, top.indices)
    return feat, torch.gather(sf, 2, top.indices), al


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("mode,cap", [("rms", 512), ("rms", 0), ("fixed", 512),
                                      ("off", 0), ("off", 512)])
def test_decode_selector_matches_torch(dtype, mode, cap):
    from seam.kernels.select import gate_topk
    torch.manual_seed(0)
    B, C, W, T, nu, K = 3, 16, 2048, 256, 4, 32
    wid = torch.randint(0, 4096, (B, T, nu), device="cuda", dtype=torch.int32)
    cand, tau = build_ledger(wid, W, T)
    s = torch.randn(B, C, W, device="cuda", dtype=dtype)
    t0 = 64
    gi, gv, ga = gate_topk(s, tau, cand, t0, mode, 2.0, 0.03, K, cap)
    rf, rv, ra = _ref_decode(s, tau, cand, t0, mode, 2.0, 0.03, K)
    assert torch.equal(ga.sum(-1), ra.sum(-1)), "different survivor counts"
    for b in range(B):
        for c in range(C):
            got = {int(f): float(v) for f, v, a in zip(gi[b, c], gv[b, c], ga[b, c]) if a}
            want = {int(f): float(v) for f, v, a in zip(rf[b, c], rv[b, c], ra[b, c]) if a}
            assert got.keys() == want.keys(), (b, c)
            for f in got:
                assert got[f] == pytest.approx(want[f], abs=1e-6)


def test_decode_selector_never_passes_an_illegal_candidate():
    from seam.kernels.select import gate_topk
    torch.manual_seed(4)
    B, C, W, T, nu, K = 2, 8, 1024, 128, 4, 16
    wid = torch.randint(0, 4096, (B, T, nu), device="cuda", dtype=torch.int32)
    cand, tau = build_ledger(wid, W, T)
    s = torch.randn(B, C, W, device="cuda")
    t0 = 12
    wi, _, al = gate_topk(s, tau, cand, t0, "off", 0.0, 0.0, K, 0)
    first = {}
    for b in range(B):
        for j in range(W):
            first.setdefault((b, int(cand[b, j])), int(tau[b, j]))
    for b in range(B):
        for c in range(C):
            for f, a in zip(wi[b, c], al[b, c]):
                if a:
                    assert first[(b, int(f))] < t0 + c


def test_cap_overflow_falls_back_and_stays_exact():
    """A row whose gate passes more than `cap` candidates must be rescued by
    the full-width radix. gate_c=0 passes everything, so every row overflows."""
    from seam.kernels.select import gate_topk
    torch.manual_seed(7)
    B, C, W, T, nu, K = 2, 8, 2048, 256, 4, 32
    wid = torch.randint(0, 4096, (B, T, nu), device="cuda", dtype=torch.int32)
    cand, tau = build_ledger(wid, W, T)
    s = torch.randn(B, C, W, device="cuda")
    small = gate_topk(s, tau, cand, 64, "fixed", 0.0, 0.0, K, cap=64)
    exact = gate_topk(s, tau, cand, 64, "fixed", 0.0, 0.0, K, cap=0)
    assert torch.equal(small[2], exact[2])
    for b in range(B):
        for c in range(C):
            assert (set(small[0][b, c][small[2][b, c]].tolist())
                    == set(exact[0][b, c][exact[2][b, c]].tolist()))
