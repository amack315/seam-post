"""sm_rewire.accumulate_pair: a layer's a1 and a2 evidence in one launch
(cuda/sm_track.cu sm_ev_pair) against the two single calls it replaces
(SEAM_SM_EV_PAIR_REF=1): the same slots receive evidence, the values are
the same fp32 products summed by atomics (equal at rounding); with a race
pack the pair falls back to the two calls (reservoirs bit-identical)."""

import pytest
import torch

from seam import sm_rewire

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@gpu
@pytest.mark.parametrize("with_race", [False, True])
def test_pair_is_two_calls(monkeypatch, with_race):
    from seam.kernels import sm_track_cuda
    from tests.test_sm_rewire import _problem, _tiny
    if not sm_track_cuda.available():
        pytest.skip("sm_track ext")
    rows, rval, tgt, tval, trk, (N, R, T, m, nh, C, D, P) = _problem(3)
    g = torch.Generator().manual_seed(4)
    rows_b = torch.stack([torch.randperm(m, generator=g)[:64].sort().values
                          for _ in range(N)]).to(torch.int32).cuda()
    rval_b = torch.randn(N, 64, generator=g).cuda()
    tval_b = torch.randn(N, T, generator=g).cuda()
    trk_b = trk.clone()
    trk_b[:, :5] = trk[:, 10:15]
    cfg = _tiny(m=m)

    def packs():
        out = []
        for half, tr in (("a1", trk), ("a2", trk_b)):
            res = torch.zeros(m, P, dtype=torch.int64, device="cuda") \
                if with_race else None
            race = sm_rewire.race_args(cfg, 40, 2, half, 0, 0) \
                if with_race else None
            out.append((tr, torch.zeros(m, C, device="cuda"),
                        torch.zeros(m, C, device="cuda"), res, D, race, 1))
        return out
    outs = []
    for ref in (True, False):
        if ref:
            monkeypatch.setenv("SEAM_SM_EV_PAIR_REF", "1")
        else:
            monkeypatch.delenv("SEAM_SM_EV_PAIR_REF", raising=False)
        pa, pb = packs()
        sm_rewire.accumulate_pair(pa, rows, rval, tval, pb, rows_b, rval_b,
                                  tval_b, tgt, nh)
        outs.append((pa, pb))
    for x, y in zip(outs[0], outs[1]):
        for k in (1, 2):
            a, b = x[k], y[k]
            assert float(a.abs().max()) > 0
            assert torch.equal(a != 0, b != 0)
            assert float((a - b).abs().max()) <= 2e-6 * float(a.abs().max())
        if with_race:
            assert torch.equal(x[3], y[3])
