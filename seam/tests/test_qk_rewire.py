"""QK rewiring (seam/qk_rewire.py): invariants + determinism.

The heavy machinery (evidence kernel, reservoir, admission) is the gate
stack's, already pinned by its own suites; these tests pin the QK
instantiation: tied-slot swaps by the swap test (seam/swap_test.py),
identity immortality, sorted-shadow maintenance, rank-determinism of
refresh decisions, and the buffers' checkpoint persistence wiring."""

import pytest
import torch

from seam import init, qk_rewire
from seam.config import SeamConfig

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(),
                                reason="needs CUDA")


def _cfg(m=4096):
    return SeamConfig(m=m, L=1, unembed_d=4096, qk_rewire=True,
                      vocab_size=512, vocab_size_padded=512,
                     qk_delta=8, qk_k=8, qk_track=16, qk_rewire_every=2,
                     seed_init=7)


class _Blk:
    """Minimal stand-in carrying the buffers refresh_block touches."""

    def __init__(self, cfg, dev="cuda"):
        g = torch.Generator().manual_seed(3)
        self.adj_qk = init.init_qk_adj(cfg, 0).to(dev)
        self.g_q = init.init_qk_gains(cfg, g).to(dev)
        self.g_k = init.init_qk_gains(cfg, g).to(dev)
        self._dev = dev

        class _Reg:
            pass
        self._bufs = {}

    def register_buffer(self, name, t, persistent=True):
        setattr(self, name, t)
        self._bufs[name] = persistent


def _mk(cfg):
    b = _Blk(cfg)
    g = torch.Generator().manual_seed(11)
    qk_rewire.init_buffers(b, cfg, g)
    # synthesize evidence: strong consistent signal on a few shadow slots
    ge = torch.Generator(device="cuda").manual_seed(5)
    b.qk_ev = torch.randn(b.qk_ev.shape, generator=ge, device="cuda") * 0.01
    b.qk_ev[:, cfg.qk_delta:cfg.qk_delta + 2] = 1.0
    b.qk_ev2 = b.qk_ev.abs() * 0.5 + 0.01
    b.qk_ev2[:, cfg.qk_delta:cfg.qk_delta + 2] = 0.1    # significant
    b.qk_age.fill_(5.0)                                  # out of trial
    return b


def test_swap_invariants_and_determinism():
    cfg = _cfg()
    b1, b2 = _mk(cfg), _mk(cfg)
    n1 = qk_rewire.refresh_block(b1, cfg, step=4, total_steps=1000)
    n2 = qk_rewire.refresh_block(b2, cfg, step=4, total_steps=1000)
    assert n1 == n2 and n1 > 0
    for name in ("adj_qk", "qk_adj_track", "qk_ev", "qk_ev2", "qk_age",
                 "qk_grace"):
        assert torch.equal(getattr(b1, name), getattr(b2, name)), name
    m = cfg.m
    # identity slot immortal
    assert (b1.adj_qk[:, 0].long() == torch.arange(m, device="cuda")).all()
    # sorted-shadow invariant restored after promotion + admission
    sh = b1.qk_adj_track[:, cfg.qk_delta:]
    assert (sh[:, 1:] >= sh[:, :-1]).all()
    # a swapped slot enters with EQUAL nonzero gains on both sides (the
    # tied direction g_q = g_k = w), opposite in sign to its evidence
    b0 = _mk(cfg)
    sw = b1.adj_qk != b0.adj_qk
    assert sw.any()
    assert torch.equal(b1.g_q[sw], b1.g_k[sw])
    assert bool((b1.g_q[sw] < 0).all())         # ev > 0 -> w < 0
    assert bool((b1.g_q[sw].abs() > 0).all())


def test_no_swap_outside_phase_rows():
    cfg = _cfg()
    b = _mk(cfg)
    before = b.adj_qk.clone()
    qk_rewire.refresh_block(b, cfg, step=1, total_steps=1000)  # phase 1
    rows_other = torch.arange(0, cfg.m, 2, device="cuda")      # phase-0 rows
    assert torch.equal(b.adj_qk[rows_other], before[rows_other])


def test_persistence_flags():
    cfg = _cfg()
    b = _mk(cfg)
    assert b._bufs["qk_adj_track"] and b._bufs["qk_ev"] \
        and b._bufs["qk_age"] and b._bufs["qk_res"] and b._bufs["qk_grace"]
    assert not b._bufs["_qk_ones"]
