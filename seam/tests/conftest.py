from __future__ import annotations

import pytest
import torch

from seam.config import SeamConfig

# torch.compile keeps at most cache_size_limit compiled versions of a
# function (8 by default) and runs it UNCOMPILED for any further input
# shape. The scan's boundary (attention._kv_boundary) is compiled per shape
# and its compiled and eager forms round differently (its merged sums are
# cumsum differences; inductor's sort orders equal keys in another way), so
# in a long test process the two code paths a test compares could land on
# different sides of the limit: bitwise scan tests then failed or passed
# depending on which test files ran before them (e.g. test_kv_prep
# after test_heads). Training calls it with one shape. Raised here so the
# suite does not depend on test order.
try:
    import torch._dynamo

    torch._dynamo.config.cache_size_limit = 256
    if hasattr(torch._dynamo.config, "accumulated_cache_size_limit"):
        torch._dynamo.config.accumulated_cache_size_limit = 4096
except Exception:                                        # pragma: no cover
    pass


@pytest.fixture(autouse=True)
def _determinism():
    torch.manual_seed(0)
    yield


def tiny_cfg(**kw) -> SeamConfig:
    """Small config whose fp64 oracles are cheap. m must stay a power of two
    for the parity codes to be exhaustively coherent-checkable."""
    base = dict(m=256, K=16, L=2, T=16, d=64, pool=8, nu=2, K_out=8,
                rho=0.9, vocab_size=97, vocab_size_padded=128,
                C_chunk=4, kv_evict_every=4, C_score=4, qk_delta=4, qk_k=4,
                kv_cap=4, mlp_delta=4, gate_track=8, sm_delta=4,
                embed_win=2, dtype="fp32", backend="reference",
                checkpoint_attention=False)
    base.update(kw)
    return SeamConfig(**base)


def make_stream(cfg: SeamConfig, B: int = 2, device="cpu", dtype=torch.float64):
    """A canonical random stream: ascending distinct indices, signed values."""
    g = torch.Generator(device="cpu").manual_seed(7)
    idx = torch.stack([
        torch.stack([torch.randperm(cfg.m, generator=g)[:cfg.K].sort().values
                     for _ in range(cfg.T)]) for _ in range(B)]).to(torch.int32)
    val = torch.randn(B, cfg.T, cfg.K, generator=g, dtype=dtype)
    return idx.to(device), val.to(device)


def make_table(cfg: SeamConfig, seed: int = 3, device="cpu", dtype=torch.float64):
    from seam import hash as seam_hash
    M = seam_hash.sample_M(seed, cfg.d, cfg.r, m=cfg.m)
    return seam_hash.sign_table(M, cfg.m, dtype=dtype, device=device)


def gains(cfg: SeamConfig, device="cpu", dtype=torch.float64):
    return torch.ones(cfg.m, dtype=dtype, device=device)
