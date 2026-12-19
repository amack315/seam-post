"""kernels/cuda/sm_track.cu: the race's per-bucket top-L from registers (the
default) gives the same reservoirs bit for bit as the shared-memory loop it
replaced (built with -DST_TOPL_SHARED, the reference), for buckets of up to
64 entries (registers) and larger ones (the loop in both builds)."""

import os

import pytest
import torch

from seam import sm_rewire

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _ref_ext():
    from torch.utils.cpp_extension import load
    d = os.path.join(os.path.dirname(__file__), "..", "seam", "kernels",
                     "cuda")
    bd = os.path.join(d, ".torch_ext_build", "smt_topl_shared")
    os.makedirs(bd, exist_ok=True)
    return load(name="seam_sm_track_topl_shared",
                sources=[os.path.join(d, "sm_track.cu")],
                extra_cuda_cflags=["-O3", "-DST_TOPL_SHARED=1"],
                extra_include_paths=[d], build_directory=bd, verbose=False)


@gpu
@pytest.mark.parametrize("P", [32, 8])
@pytest.mark.parametrize("lookup", [0, 1])
def test_topl_registers_are_the_loop(P, lookup):
    from seam.kernels import sm_track_cuda
    from tests.test_sm_rewire import _problem, _tiny
    if not sm_track_cuda.available():
        pytest.skip("sm_track ext")
    ref = _ref_ext()
    rows, rval, tgt, tval, trk, (N, R, T, m, nh, C, D, _) = _problem(5)
    cfg = _tiny(m=m)
    race = sm_rewire.race_args(cfg, 40, 3, "a1", micro=0, rank=1)
    z = lambda: torch.zeros(m, C, device="cuda")
    outs = []
    for fn in (sm_track_cuda._load().sm_track, ref.sm_track):
        res = torch.zeros(m, P, dtype=torch.int64, device="cuda")
        fn(rows, rval, tgt, tval, trk, z(), z(), res, D, nh, race, lookup)
        outs.append(res)
    assert int((outs[0] != 0).sum()) > 0
    assert torch.equal(outs[0], outs[1])
