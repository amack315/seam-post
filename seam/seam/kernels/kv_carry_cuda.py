"""JIT loader + autograd Function for the fused kv_sparse carry read
(cuda/kv_carry.cu). Deterministic forward (rows barrier-serialized, one
writer per accumulator slot per row); backward's dS_c uses global
atomicAdd (gradient-only class). The read decay r is applied by the
caller in torch so hashed-rho keeps its gradient path."""

from __future__ import annotations

import os

import torch

_ext = None
_err: Exception | None = None


def _load():
    global _ext, _err
    if os.environ.get("SEAM_DISABLE_KV_CARRY_CUDA"):
        return None
    if _ext is not None or _err is not None:
        return _ext
    try:
        from torch.utils.cpp_extension import load
        d = os.path.join(os.path.dirname(__file__), "cuda")
        bdir = os.path.join(d, ".torch_ext_build_kvcarry")
        os.makedirs(bdir, exist_ok=True)
        _ext = load(name="seam_kv_carry",
                    sources=[os.path.join(d, "kv_carry.cu")],
                    extra_cuda_cflags=["-O3"], verbose=False,
                    build_directory=bdir)
    except Exception as e:                              # pragma: no cover
        _err = e
    return _ext


DISABLE = False    # tests/benches toggle this for A/B


def available() -> bool:
    return not DISABLE and _load() is not None


class KvCarryFn(torch.autograd.Function):
    """zc[b,t,:n1v] = sum_f qc[b,t,f] * (row qsid[b,t,f] of the entry
    state, scattered by value slot). sid/sc [B, Nk+1, R]; qsid int64 with
    dump row Nk for absent features; qc fp32."""

    @staticmethod
    def forward(ctx, sid, sc, qsid, qc, n1v, nv):
        out = torch.empty(qsid.shape[0], qsid.shape[1], n1v,
                          dtype=torch.float32, device=sc.device)
        _load().carry_fwd(sid, sc.contiguous(), qsid.contiguous(),
                          qc.contiguous(), out, n1v, nv)
        ctx.save_for_backward(sid, sc, qsid, qc)
        ctx.meta = (n1v, nv)
        return out

    @staticmethod
    def backward(ctx, dout):
        sid, sc, qsid, qc = ctx.saved_tensors
        n1v, nv = ctx.meta
        dqc = torch.empty_like(qc)
        dsc = torch.zeros_like(sc)
        _load().carry_bwd(sid, sc, qsid, qc, dout.contiguous(), dqc, dsc,
                          n1v, nv)
        return None, dsc, None, dqc, None, None
