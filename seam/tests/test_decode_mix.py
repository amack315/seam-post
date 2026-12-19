"""kernels/decode_mix against the torch.compile'd heads.decode_mix (the
stage it replaces in head_attention): ids and values bit for bit (equal
keys at both cuts included: zz quantized to a few values), gradients to zz
and W_out at fp32 rounding."""

import pytest
import torch

from seam import heads

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _case(zdt, seed, B=2, T=64, G=9, kv=64, n_h=8, Nc=512, m_core=4096,
          mh=1024):
    g = torch.Generator().manual_seed(seed)
    # few distinct magnitudes: many ties at the per-channel cut and in |o|
    zz = (torch.randint(-4, 5, (B, T, G, kv), generator=g).float() / 4)
    zz[:, :, :, :3] = 0.0                    # all-zero value slots
    zz = zz.to(zdt)
    vsel = torch.stack([torch.randperm(Nc, generator=g)[:kv]
                        for _ in range(B * T)]).reshape(B, T, kv)
    cand_v = torch.randint(0, mh + 200, (B, Nc), generator=g).int()
    w = torch.randint(-3, 4, (n_h, G), generator=g).float() / 2
    return [x.cuda() for x in (zz, vsel, cand_v, w)], m_core, mh


@cuda
@pytest.mark.parametrize("zdt", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("key16", [False, True])
def test_decode_mix_fused_matches_compiled(zdt, key16):
    from seam.kernels import decode_mix as dmf
    from seam.kernels import row_topk as rtk
    if not rtk.available():
        pytest.skip("row_topk unavailable")
    (zz0, vsel, cand_v, w0), m_core, mh = _case(zdt, 3 + int(key16))
    if not dmf.usable(zz0, w0, 16, 64):
        pytest.skip("decode_mix extension unavailable")
    heads._ON_CUDA[0] = True
    outs = []
    for fused in (False, True):
        zz = zz0.clone().requires_grad_(True)
        w = w0.clone().requires_grad_(True)
        f = dmf.decode_mix_fused if fused else heads._c(heads.decode_mix)
        i, v = f(zz, vsel, cand_v, w, m_core, 16, 64, mh, key16)
        cot = torch.randn(v.shape, device="cuda",
                          generator=torch.Generator(device="cuda")
                          .manual_seed(9))
        (v * cot).sum().backward()
        outs.append((i, v.detach(), zz.grad, w.grad))
    (i0, v0, z0, w0g), (i1, v1, z1, w1g) = outs
    assert torch.equal(i0, i1)
    assert torch.equal(v0, v1)
    assert torch.allclose(z1.float(), z0.float(), rtol=1e-5, atol=1e-6)
    assert torch.allclose(w1g, w0g, rtol=1e-5, atol=1e-5)
