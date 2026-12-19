"""kernels/nominate.nominate: the restructured kernel (_nominate_t,
rolled target loop, transposed tile, read-before-atomic) against the
original (_nominate, SEAM_NOMINATE_REF=1): the reservoir bit for bit."""

import pytest
import torch

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _case(N, K, KO, P, m, seed):
    g = torch.Generator().manual_seed(seed)
    # rows from a small table: many tokens hit the same reservoir rows
    idx = torch.rand(N, m, generator=g).topk(K, -1).indices.int() \
        .sort(-1).values
    val = torch.randn(N, K, generator=g)
    val[:, ::7] = 0.0                                # empty pool lanes
    oi = torch.randint(0, 1 << 20, (N, KO), generator=g).int()
    ddg = torch.randn(N, KO, generator=g)
    ddg[torch.rand(N, KO, generator=g) < 0.6] = 0.0  # padding targets
    ddg[0] = 0.0                                     # a token with none
    gain = torch.rand(m, generator=g) + 0.5
    # a reservoir already holding keys (some above this batch's draws)
    res = torch.randint(0, 1 << 60, (m, P), generator=g)
    res[torch.rand(m, P, generator=g) < 0.5] = 0
    return [x.cuda() for x in (idx, val, gain, oi, ddg, res)]


@cuda
@pytest.mark.parametrize("N,K,KO,P,m", [(512, 32, 64, 32, 2048),
                                        (300, 64, 16, 32, 4096),
                                        (256, 32, 32, 8, 512),
                                        (128, 16, 8, 16, 256)])
def test_nominate_matches_reference(monkeypatch, N, K, KO, P, m):
    from seam.kernels.nominate import nominate
    # several cases: a 1-ulp difference in a key shows up in a few % of the
    # slots of one case (the transposed variant's did, see _nominate_t)
    for case in range(4):
        idx, val, gain, oi, ddg, res0 = _case(N, K, KO, P, m,
                                              seed=N + K + 1000 * case)
        outs = []
        for ref in (True, False):
            if ref:
                monkeypatch.setenv("SEAM_NOMINATE_REF", "1")
            else:
                monkeypatch.delenv("SEAM_NOMINATE_REF")
            res = res0.clone()
            nominate(idx, val, gain, oi, ddg, res, seed=1234 + case)
            nominate(idx, val, gain, oi, ddg * 3, res, seed=99)  # 2nd feed
            outs.append(res)
        assert not torch.equal(outs[0], res0)        # something was drawn
        assert torch.equal(outs[0], outs[1])


@cuda
def test_nominate_cuda_matches_triton(monkeypatch):
    """The CUDA nomination (K = 32, P = 32) against _nominate_t and
    _nominate on fp32-valued coefficients (where the lanes' sums of squares
    differ in the last bit) and on bf16-valued ones: bit for bit."""
    from seam.kernels import nominate as gbm
    if gbm._nom_load() is None:
        pytest.skip("nominate extension unavailable")
    for case in range(3):
        idx, val, gain, oi, ddg, res0 = _case(700, 32, 64, 32, 3000,
                                              seed=77 + case)
        if case == 2:
            val = val.bfloat16().float()
        outs = []
        for mode in ("", "SEAM_NOMINATE_TRITON", "SEAM_NOMINATE_REF"):
            for k in ("SEAM_NOMINATE_TRITON", "SEAM_NOMINATE_REF"):
                monkeypatch.delenv(k, raising=False)
            if mode:
                monkeypatch.setenv(mode, "1")
            res = res0.clone()
            gbm.nominate(idx, val, gain, oi, ddg, res, seed=4321 + case)
            outs.append(res)
        assert torch.equal(outs[0], outs[1]) and torch.equal(outs[0], outs[2])
