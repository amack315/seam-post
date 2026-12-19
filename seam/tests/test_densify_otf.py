"""On-the-fly parity codes (kernels/densify.py HASH_MODE="otf"): the OTF
kernels regenerate sign bits from the packed seed-matrix rows [d] int32
instead of gathering the [m, d/32] packed table. The contract is BITWISE
equality with the packed path (same sign bits -> same XOR -> same fp32
additions in the same order), plus airtight fallback: a table that is not
exactly a parity code must be detected and routed to the packed path."""

from __future__ import annotations

import pytest
import torch

from seam import hash as seam_hash
from seam.kernels import densify as kd

CUDA = torch.cuda.is_available()
pytestmark = pytest.mark.skipif(not CUDA, reason="kernels need CUDA")


def _table(m: int, d: int, seed: int = 3, device="cuda"):
    r = max(1, (m - 1).bit_length())
    M = seam_hash.sample_M(seed, d, r, m=m)
    return M, seam_hash.sign_table(M, m, device=device)


def _stream(m, B, T, K, device="cuda", seed=11):
    g = torch.Generator(device="cpu").manual_seed(seed)
    idx = torch.randint(0, m, (B, T, K), generator=g).to(
        device=device, dtype=torch.int32)
    vh = torch.randn(B, T, K, generator=g).to(device, torch.bfloat16)
    return idx, vh


def _run_mode(mode, fn, *args):
    old = kd.HASH_MODE
    kd.HASH_MODE = mode
    try:
        return fn(*args)
    finally:
        kd.HASH_MODE = old


@pytest.mark.parametrize("m,d,K", [
    (256, 64, 16),          # tiny, m = 2^r
    (1000, 96, 8),          # m NOT a power of two
    (1 << 15, 1024, 32),    # the pool-hash shape class
    (1 << 15, 4096, 128),   # the unembed shape class (d_u)
])
def test_otf_bitwise_matches_packed(m, d, K):
    _, table = _table(m, d)
    idx, vh = _stream(m, 2, 64, K)
    a = _run_mode("packed", kd.densify_fwd, idx, vh, table)
    b = _run_mode("otf", kd.densify_fwd, idx, vh, table)
    assert torch.equal(a, b)
    dh = torch.randn(2, 64, d, device="cuda").to(torch.bfloat16)
    ga = _run_mode("packed", kd.densify_bwd, idx, dh, table)
    gb = _run_mode("otf", kd.densify_bwd, idx, dh, table)
    assert torch.equal(ga, gb)


def test_otf_matches_einsum_reference():
    """Same anchor the packed kernel is held to: the bf16-gather einsum."""
    m, d, K = 512, 64, 8
    _, table = _table(m, d)
    idx, vh = _stream(m, 2, 32, K)
    out = _run_mode("otf", kd.densify_fwd, idx, vh, table)
    blocks = table[idx.long()].to(vh.dtype)
    ref = torch.einsum("btkd,btk->btd", blocks, vh) * K ** -0.5
    assert torch.allclose(out.float(), ref.float(), atol=1e-2, rtol=1e-2)


def test_masks_from_M_equals_derived():
    m, d = 1 << 12, 128
    M, table = _table(m, d)
    assert torch.equal(kd.masks_from_M(M).cpu(),
                       kd.derive_masks(table).cpu())


def test_non_parity_table_falls_back():
    """A random sign table (what several suites build) must fail
    verification and take the packed path, still correct."""
    m, d, K = 512, 64, 8
    g = torch.Generator().manual_seed(5)
    rnd = (torch.randint(0, 2, (m, d), generator=g, dtype=torch.int8)
           * 2 - 1).to("cuda", torch.bfloat16)
    assert kd.derive_masks(rnd) is None
    idx, vh = _stream(m, 2, 32, K)
    out = _run_mode("otf", kd.densify_fwd, idx, vh, rnd)
    ref = _run_mode("packed", kd.densify_fwd, idx, vh, rnd)
    assert torch.equal(out, ref)


def test_corrupted_parity_table_rejected():
    """One flipped sign anywhere past the power-of-two rows must be caught
    by the exhaustive verification (the derivation itself only reads rows
    2^k, so this is exactly the case a lazy check would miss)."""
    m, d = 1 << 10, 64
    _, table = _table(m, d)
    bad = table.clone()
    bad[777, 3] = -bad[777, 3]
    assert kd.derive_masks(table) is not None
    assert kd.derive_masks(bad) is None


def test_autograd_path_end_to_end():
    """Through _Densify/_Score (the production entry): OTF vs packed,
    values and input gradients bitwise."""
    from seam.attention import _Densify, _Score
    m, d, K = 1 << 14, 256, 16
    _, table = _table(m, d)
    idx, vh0 = _stream(m, 2, 32, K)
    outs = []
    for mode in ("packed", "otf"):
        vh = vh0.clone().requires_grad_(True)
        h = _run_mode(mode, _Densify.apply, idx, vh, table, d ** -0.5)
        y = h.detach().clone().requires_grad_(True)
        s = _run_mode(mode, _Score.apply, idx, y, table, d ** -0.5)
        (h.float().square().sum() + s.float().square().sum()).backward()
        outs.append((h.detach(), s.detach(), vh.grad.clone(), y.grad.clone()))
    for a, b in zip(outs[0], outs[1]):
        assert torch.equal(a, b)
