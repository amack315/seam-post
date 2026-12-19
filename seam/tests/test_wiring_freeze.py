"""The wiring freeze (seam/wiring_freeze.py). CPU:

  * CPU, the tiny push model (gate, drive, push and K/Q tables rewired):
    a short loop whose swap allowance reaches 0 mid-run: with the freeze
    (tracking dropped at the first frozen step, as train.py does) every
    weight, the live wiring and the optimizers' state are bit for bit those
    of the reference loop that keeps tracking (SEAM_POSTFREEZE_REF=1), and
    the frozen model holds no tracking buffer; resumes from a state saved
    after the freeze (a fresh model, frozen by its load hook) and from one
    saved before it reproduce the uninterrupted run;
    SeamModel.from_state_dict of a frozen state keeps the gate wiring. The
    CPU reference collects NO evidence, so nothing swaps there: these check
    the mechanics only.
  * CUDA, a head-attention push model with the recipe's rewiring rules
    (gate, drive, push, W_Q; swaps happen before the freeze): see
    test_cuda_freeze_changes_nothing_but_the_bookkeeping (the CUDA step is
    not bitwise reproducible, so that test is not a bitwise trajectory
    comparison).
"""

import copy

import pytest
import torch

from seam import wiring_freeze as wf

N, END = 24, 0.5          # allowance 0 from step 12 of 24
FAST = dict(rw_t0=0.5, rw_trial=0.5, gate_admit_every=1,
            qk_rewire_every=2, rw_max_swaps=2)   # swaps early


@pytest.fixture(autouse=True)
def _pos_sel(monkeypatch):
    monkeypatch.setenv("SEAM_POS_SEL", "ncap,gate")
    yield


def _cfg(kind):
    from tests.conftest import tiny_cfg
    from seam.config import SeamConfig
    if kind == "tiny":
        return tiny_cfg(mlp="gated_sparse", mlp_out="push",
                        pos_sel="gate,ncap", sm_nh=64, sm_delta=8,
                        sm_track=16, sm_res_p=4, push_c=6, refresh_every=2,
                        rw_grace_steps=2, qk_rewire=True,
                        rw_swap_end=END, **FAST)
    # CUDA: head attention, the push MLP, every table rewired with the
    # recipe's rules (the evidence exists only in the CUDA kernels)
    return SeamConfig(
        attn_heads=3, m_core=8192, m_head=4096, K=128, K_core=64, L=2,
        T=128, d=64, vocab_size=300, vocab_size_padded=320, embed_win=1,
        pool=32, key_attn=8, nu=4, qk_k=64, qk_delta=16, pos_window=32,
        pos_k=32, pos_out=64, out_kc=16, C_chunk=64, kv_evict_every=64,
        kv_cap=16, mlp="gated_sparse", mlp_out="push", push_c=8,
        sm_nh=4096, sm_ncap=256, sm_delta=32, sm_track=64, sm_res_p=16,
        mlp_delta=8, gate_track=32, unembed_d=64, dtype="bf16",
        backend="cuda", rewire=True, qk_rewire=True, qk_track=32,
        qk_res_p=16, rw_race=True, refresh_every=2, rw_grace_steps=2,
        qk_refresh_batch=1, rw_swap_end=END, sm_agg="bitmap",
        sm_lookup="bitmap-fused", rw_price_kind="zipf", rw_price_beta=2,
        rw_price_tables="a1,gate,wq", gate_free_only=True,
        push_free_only=True, pos_sel="gate,ncap", **FAST)


def _build(kind):
    from seam.model import SeamModel
    from train.optim import EdgeAdam
    cfg = _cfg(kind)
    torch.manual_seed(0)
    model = SeamModel(cfg)
    if kind == "cuda":
        model = model.cuda()
    model._total_steps = N
    model._tok_scale = 1.0
    eopt = EdgeAdam([(b.g1s, b.a1s, cfg.sm_nh_eff) for b in model.blocks],
                    1e-2, 1, N)
    model._edge_mlp_opt = eopt
    rest = [p for n, p in model.named_parameters() if not n.endswith("g1s")]
    opt = torch.optim.Adam(rest, lr=1e-2)
    return model, eopt, opt


def _run(model, eopt, opt, start, stop):
    """train.py's order: freeze at the top of a frozen step, forward /
    backward, the optimizers, the between-steps rewiring."""
    cfg = model.cfg
    for step in range(start, stop):
        if not model.wiring_frozen and wf.frozen(step, N, cfg.rw_swap_end):
            wf.freeze_model(model)
        g = torch.Generator().manual_seed(100 + step)
        tok = torch.randint(0, cfg.vocab_size, (2, cfg.T), generator=g)
        tok = tok.to(model.blocks[0].gadj.device)
        opt.zero_grad(set_to_none=True)
        for b in model.blocks:
            b.g1s.grad = None
        model.train()
        model(tok, torch.roll(tok, -1, 1), step=step)["loss"].backward()
        eopt.step(step)
        opt.step()
        if cfg.qk_rewire:
            model.qk_rewire_step(step)
        model.rewire_step(step)


def _live(model):
    """Everything but the tracking state: the state dict minus TRACK_RE
    keys, plus each block's gate wiring `adj` (persistent only once
    frozen)."""
    out = {}
    for k, v in model.state_dict().items():
        if not wf.TRACK_RE.match(k.split(".")[-1]):
            out[k] = v.detach().clone()
    for i, b in enumerate(model.blocks):
        out[f"blocks.{i}.adj"] = b.adj.detach().clone()
    return out


def _assert_same(a, b):
    assert a.keys() == b.keys()
    for k in a:
        assert torch.equal(a[k], b[k]), k


def _reference(kind, monkeypatch):
    monkeypatch.setenv("SEAM_POSTFREEZE_REF", "1")
    m, e, o = _build(kind)
    _run(m, e, o, 0, N)
    monkeypatch.delenv("SEAM_POSTFREEZE_REF")
    assert not m.wiring_frozen
    return m, e, o


CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def test_freeze_is_exact(monkeypatch):
    kind = "tiny"
    ref, re_, ro = _reference(kind, monkeypatch)
    m, e, o = _build(kind)
    _run(m, e, o, 0, N)
    assert m.wiring_frozen
    names = {k.split(".")[-1] for k in m.state_dict()}
    assert not any(wf.TRACK_RE.match(n) for n in names)
    dropped = {k.split(".")[-1] for k in ref.state_dict()
               if wf.TRACK_RE.match(k.split(".")[-1])}
    # the four tables' tracked sets were there to drop
    assert {"adj_track", "a1_track", "push_track"} <= dropped
    assert any(n.startswith("qk_adj_track") for n in dropped)
    _assert_same(_live(ref), _live(m))
    for x, y in zip(re_.mom, e.mom):
        assert torch.equal(x, y)


@pytest.mark.parametrize("cut", [16, 5])
def test_resume_across_the_freeze(cut, monkeypatch):
    from seam.model import SeamModel
    kind = "tiny"
    full, fe, fo = _build(kind)
    _run(full, fe, fo, 0, N)
    m1, e1, o1 = _build(kind)
    _run(m1, e1, o1, 0, cut)
    assert m1.wiring_frozen == (cut > 12)
    sd = copy.deepcopy(m1.state_dict())
    esd, osd = copy.deepcopy(e1.state_dict()), copy.deepcopy(o1.state_dict())
    assert wf.ckpt_frozen(sd) == (cut > 12)
    m2, e2, o2 = _build(kind)
    m2.load_state_dict(sd)              # strict: the hook drops the keys
    assert m2.wiring_frozen == (cut > 12)
    e2.load_state_dict(esd)
    o2.load_state_dict(osd)
    _run(m2, e2, o2, cut, N)
    _assert_same(_live(full), _live(m2))
    if cut > 12:
        m3 = SeamModel.from_state_dict(m1.cfg, {k: v.cpu()
                                                 for k, v in sd.items()})
        assert m3.wiring_frozen
        for a, b in zip(m1.blocks, m3.blocks):
            assert torch.equal(a.adj.cpu(), b.adj)


WIRING = ("adj", "a1s", "push_b", "wq_adj")


@CUDA
def test_cuda_freeze_changes_nothing_but_the_bookkeeping(monkeypatch):
    """On CUDA the training step is not bitwise reproducible (the
    backward's atomics: two copies of one model differ from step 0 at
    ~1e-8, the loss readout too), so the freeze is checked where it can
    act: from one state with swaps behind it, (1) every block's output
    stream is bitwise the same with and without the bookkeeping; (2) every
    gradient lies within the run-to-run spread of the reference (MEASURED
    on 2x H200, 5 samples each: cross / within <= 1.17); (3)
    after the freeze, steps leave the wiring unchanged and the model holds
    no tracking buffer; (4) its state dict loads into a fresh model as a
    frozen one with the same wiring."""
    import itertools
    from seam.model import SeamModel
    monkeypatch.setenv("SEAM_POSTFREEZE_REF", "1")
    m, e, o = _build("cuda")
    m0 = copy.deepcopy(m)
    S = 11                         # the last step with a swap allowance
    _run(m, e, o, 0, S)
    monkeypatch.delenv("SEAM_POSTFREEZE_REF")
    assert any(not torch.equal(getattr(a, w), getattr(b, w))
               for a, b in zip(m0.blocks, m.blocks) for w in WIRING)
    cfg = m.cfg
    tok = torch.randint(0, cfg.vocab_size, (2, cfg.T),
                        generator=torch.Generator().manual_seed(9)).cuda()

    def one(model):
        rec = []
        hs = [b.register_forward_hook(
            lambda mod, i, out: rec.append(
                [x.detach().clone() for x in out if torch.is_tensor(x)]))
              for b in model.blocks]
        for p in model.parameters():
            p.grad = None
        model.train()
        model(tok, torch.roll(tok, -1, 1), step=S)["loss"].backward()
        for h in hs:
            h.remove()
        return rec, {n: p.grad.detach().double().clone()
                     for n, p in model.named_parameters()
                     if p.grad is not None}

    def frozen_copy():
        mf = copy.deepcopy(m)
        wf.freeze_model(mf)
        return mf

    R = [one(copy.deepcopy(m)) for _ in range(3)]
    F = [one(frozen_copy()) for _ in range(3)]
    for (ra, _), (fa, _) in zip(R, F):
        for la, lb in zip(ra, fa):
            for x, y in zip(la, lb):
                assert torch.equal(x, y)
    assert R[0][1].keys() == F[0][1].keys()

    def gap(xs, ys, k):
        return max((a[1][k] - b[1][k]).abs().max().item()
                   for a, b in xs)
    for k in R[0][1]:
        within = max(gap(itertools.combinations(R, 2), None, k),
                     gap(itertools.combinations(F, 2), None, k))
        cross = gap(itertools.product(R, F), None, k)
        scale = R[0][1][k].abs().max().item()
        assert cross <= 2 * within + 1e-6 * scale + 1e-12, \
            (k, cross, within)
    # (3) frozen steps leave the wiring as it was
    mf, ef, of = m, e, o
    wiring = [[getattr(b, w).clone() for w in WIRING] for b in mf.blocks]
    _run(mf, ef, of, S + 1, S + 4)     # step 12 on: allowance 0, freeze
    assert mf.wiring_frozen
    assert not any(wf.TRACK_RE.match(k.split(".")[-1])
                   for k in mf.state_dict())
    for b, ws in zip(mf.blocks, wiring):
        for w, x in zip(WIRING, ws):
            assert torch.equal(getattr(b, w), x), w
    # (4) a frozen state dict into a fresh model
    sd = {k: v.cpu() for k, v in mf.state_dict().items()}
    assert wf.ckpt_frozen(sd)
    m2 = SeamModel.from_state_dict(cfg, sd)
    assert m2.wiring_frozen
    for a, b in zip(mf.blocks, m2.blocks):
        for w in WIRING:
            assert torch.equal(getattr(a, w).cpu(), getattr(b, w)), w
