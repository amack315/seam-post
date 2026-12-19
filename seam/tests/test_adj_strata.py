"""Stratified power-law adjacency init (cfg.adj_strata, init._strata_powerlaw):
both strata (embedded events [0, n_E), free features [n_E, m)) get their
share of the draws, a power law within, and the legacy draw is unchanged
when the knob is off."""

import torch

from seam import init
from seam.config import SeamConfig


def _cfg(**kw):
    base = dict(m=8192, K=8, L=1, T=32, d=32, pool=8, nu=2,
                mlp_delta=8, vocab_size=64, vocab_size_padded=64,
                embed_win=1, qk_delta=16, qk_k=4, C_chunk=32,
                kv_evict_every=32)
    base.update(kw)
    return SeamConfig(**base)


def test_off_is_legacy():
    a = init.init_adj(_cfg(), torch.Generator(), mode="powerlaw")
    b = init.init_adj(_cfg(embed_n_ids=6000), torch.Generator(),
                      mode="powerlaw")
    assert torch.equal(a, b)


def test_strata_shares_and_powerlaw():
    m, nE = 8192, 6144
    cfg = _cfg(adj_strata=True, embed_n_ids=nE)
    adj = init.init_adj(cfg, torch.Generator(), mode="powerlaw", D=16)
    tgt = adj[:, 1:].reshape(-1).long()          # non-identity slots
    deg = torch.bincount(tgt, minlength=m).double()
    free_share = float((tgt >= nE).double().mean())
    assert abs(free_share - (m - nE) / m) < 0.02  # size share (dedup redraws are uniform)
    # equal mean in-degree across strata, up to the dedup redraws (hub
    # collisions in a row are redrawn uniformly; ~7% at this small m, D=16)
    mE, mF = deg[:nE].mean(), deg[nE:].mean()
    assert abs(float(mE / mF) - 1) < 0.1
    # a hub core inside EACH stratum: the stratum's first ranks dominate
    assert deg[nE:nE + 16].mean() > 20 * deg[nE + 1024:].mean()
    assert deg[:16].mean() > 20 * deg[1024:nE].mean()
    # vs the global power law: free ids are no longer the tail
    g = init.init_adj(_cfg(), torch.Generator(), mode="powerlaw", D=16)
    gdeg = torch.bincount(g[:, 1:].reshape(-1).long(), minlength=m).double()
    assert float(gdeg[nE:].mean()) < 0.5 * float(deg[nE:].mean())


def test_explicit_share():
    m, nE = 8192, 6144
    cfg = _cfg(adj_strata=True, embed_n_ids=nE, adj_free_share=0.5)
    adj = init.init_adj(cfg, torch.Generator(), mode="powerlaw", D=16)
    tgt = adj[:, 1:].reshape(-1).long()
    # dedup redraws are uniform, so the share sits a little under 0.5
    assert 0.44 < float((tgt >= nE).double().mean()) < 0.51
