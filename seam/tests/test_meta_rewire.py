"""Learned token -> meta memberships (seam/meta_rewire.py) on the
reference path: the evidence tables against brute force, and the check's
bookkeeping (supports stay valid, values positive, moments reset)."""
import torch

from seam import hash as seam_hash
from seam.config import SeamConfig
from seam.meta_rewire import MetaRewire, nnls_small, seed_metas
from seam.model import SeamModel
from train.optim import MasterAdamW


def _cfg(**kw):
    base = dict(attn_heads=3, m_core=2048, K=32, K_core=16, L=2, T=48, d=64,
                vocab_size=300, vocab_size_padded=320, embed_win=1, pool=8,
                key_attn=2, nu=2, qk_k=16, qk_delta=4, pos_window=6, pos_k=8,
                pos_out=8, out_kc=4, C_chunk=16, kv_evict_every=16,
                kv_cap=16, mlp="gated_sparse", sm_nh=256, sm_delta=4,
                sm_d2=4, mlp_delta=4, gate_track=8, unembed_d=64,
                dtype="fp32", rewire=False, evict_dump=True,
                embed_metas=40, embed_meta_k=6, meta_rewire=True,
                meta_src="abc", meta_cap=32, meta_size_cap=0,
                meta_every=1, meta_grace=0, meta_min_cnt=1.0, meta_start=0)
    base.update(kw)
    return SeamConfig(**base)


def _model(**kw):
    torch.manual_seed(0)
    cfg = _cfg(**kw)
    m = SeamModel(cfg)
    if cfg.meta_init == "seed":
        seed_metas(m, torch.arange(cfg.embed_metas))
    m._tok_scale = 1.0
    m.meta_rw.total_steps = 1000
    return m, cfg


def test_layout():
    m, cfg = _model()
    sup = m.embed_supports.long()
    assert sup.shape == (cfg.vocab_size, 1 + cfg.embed_meta_k)
    ids = torch.cat([sup[:, 0], m.meta_ids])
    assert ids.unique().numel() == cfg.vocab_size + cfg.embed_metas
    assert int(ids.max()) < cfg.embed_n_ids == cfg.vocab_size + cfg.embed_metas
    assert int((sup[:, 1:] >= 0).sum()) == cfg.embed_metas     # the seeds
    mr = _model(meta_init="random")[0]
    s2 = mr.embed_supports.long()[:, 1:]
    assert bool((s2 >= 0).all())
    assert all(r.unique().numel() == r.numel() for r in s2[:20])


def test_tables_match_bruteforce():
    m, cfg = _model(meta_init="random")
    mr: MetaRewire = m.meta_rw
    cap = {}
    acc_r, acc_c = mr._acc_r, mr._acc_c

    def spy_r():
        cap["r"] = torch.cat([mr._z[k] for k in sorted(mr._z)], 1).clone()
        acc_r()

    def spy_c(pid, g, tok):
        cap["c"] = (pid.clone(), g.clone())
        acc_c(pid, g, tok)
    mr._acc_r, mr._acc_c = spy_r, spy_c
    g = torch.Generator().manual_seed(3)
    B, T = 2, cfg.T
    tok = torch.randint(0, cfg.vocab_size, (B, T), generator=g)
    m.train()
    out = m(tok, torch.roll(tok, -1, 1), step=1)
    out["loss"].backward()
    r = cap["r"].double()
    V, M, H, S = cfg.vocab_size, cfg.embed_metas, cfg.attn_heads, cfg.pos_window
    phiA, phiB = mr._codes(tok.device)
    w = m.blocks[0].w_pos.detach().double()
    GA = torch.zeros(V, M, dtype=torch.float64)
    GB = torch.zeros(V, M, dtype=torch.float64)
    for b in range(B):
        for t in range(T):
            v = int(tok[b, t])
            GA[v] += phiA.double() @ r[b, t]
            for s in range(1, S + 1):
                if t + s < T:
                    for h in range(H):
                        GB[v] += w[h, s - 1] * (phiB[h].double() @ r[b, t + s])
    got_A = mr.GA.view(V, M).double()
    got_B = mr.GB.view(V, M).double()
    assert torch.allclose(got_A, GA, rtol=1e-4, atol=1e-6 * float(GA.abs().max()))
    assert torch.allclose(got_B, GB, rtol=1e-4, atol=1e-5 * float(GB.abs().max()))
    assert float(GA.abs().max()) > 0 and float(GB.abs().max()) > 0
    # counts and the variance proxy
    assert torch.equal(mr.cnt, torch.bincount(tok.flatten(), minlength=V).float())
    # C: every live positional proposal of a meta's head copy gives the
    # window's tokens W_pos[h, s] * delta
    pid, gp = cap["c"]
    mc, mh = cfg.m_core, cfg.m_head or cfg.m_core
    GC = torch.zeros(V, M, dtype=torch.float64)
    n_live = 0
    for b in range(B):
        for t in range(T):
            for k in range(pid.shape[-1]):
                i = int(pid[b, t, k])
                if i < mc or float(gp[b, t, k]) == 0:
                    continue
                a = int(mr.meta_of_core[(i - mc) % mh])
                if a < 0:
                    continue
                h = (i - mc) // mh
                n_live += 1
                for s in range(1, S + 1):
                    if t - s >= 0:
                        GC[int(tok[b, t - s]), a] += w[h, s - 1] * float(gp[b, t, k])
    assert n_live > 0
    assert torch.allclose(mr.GC.view(V, M).double(), GC, rtol=1e-4,
                          atol=1e-6 * float(GC.abs().max()))
    # the codes are the readout's own
    assert torch.equal(phiA, seam_hash.signs(m.hash_M, m.meta_ids.long()).float())


def test_check_keeps_the_tables_valid():
    m, cfg = _model(meta_z0=1.0, meta_zswap=1.5, meta_admit=2)
    mr: MetaRewire = m.meta_rw
    opt = MasterAdamW(m, 1e-2, 2, 1000)
    g = torch.Generator().manual_seed(5)
    m.train()
    seen_adm = 0
    for step in range(1, 9):
        tok = torch.randint(0, cfg.vocab_size, (4, cfg.T), generator=g)
        out = m(tok, torch.roll(tok, -1, 1), step=step)
        out["loss"].backward()
        mr.note_grad()
        opt.step(step)
        opt.clamp_min_(m.embed_values, 0.0)
        opt.zero_grad()
        for blk in m.blocks:
            blk.gadj.grad = None
        st = mr.check(step, opt)
        assert st
        seen_adm += st["meta/admit"] + st["meta/swap"]
        assert st["meta/admit"] + st["meta/swap"] <= cfg.meta_cap * cfg.embed_metas
        sup = m.embed_supports.long()
        meta = sup[:, 1:]
        for row in meta[(meta >= 0).sum(1) > 1][:50]:
            live = row[row >= 0]
            assert live.unique().numel() == live.numel()      # no duplicate
        assert bool((m.meta_rw.midx()[:, 1:][meta >= 0] >= 0).all())
        val = m.embed_values.detach()
        assert bool((val >= 0).all())
        assert bool((val[:, 1:][meta < 0] == 0).all())
        # the master copy follows (the next step() must not revert it)
        mp, _ = opt._find(m.embed_values)
        assert torch.equal(mp, val.float())
        assert st["meta/members"] == int((meta >= 0).sum())
    assert seen_adm > 0
    # the change log: with the tokens' corpus shares set, a check reports
    # the share of positions it touched and lists the changes
    mr.freq = torch.full((cfg.vocab_size,), 1.0 / cfg.vocab_size)
    tok = torch.randint(0, cfg.vocab_size, (4, cfg.T), generator=g)
    m(tok, torch.roll(tok, -1, 1), step=9)["loss"].backward()
    mr.note_grad()
    opt.step(9)
    opt.zero_grad()
    st = mr.check(9, opt)
    n = st["meta/admit"] + st["meta/swap"] + st["meta/dead"]
    assert len(mr.last_changes) == n
    mass = st["meta/mass_admit"] + st["meta/mass_swap"] + st["meta/mass_drop"]
    assert abs(mass - n / cfg.vocab_size) < 1e-6
    for kind, tk, mo, vo, zt_, mi_, zi in mr.last_changes:
        if kind != "drop":
            assert int(m.meta_rw.midx()[tk].eq(mi_).sum()) == 1
    # frozen: no check and no evidence from the given step on
    cfg.meta_freeze_at = 10
    assert not mr.due(10) and not mr.tapping(10) and mr.due(8)
    cfg.meta_freeze_at = 0
    # a forward still runs on the edited tables, eval included
    m.eval()
    with torch.no_grad():
        assert torch.isfinite(m(tok, torch.roll(tok, -1, 1))["loss"])


def test_observe_mode_changes_nothing():
    m, cfg = _model(meta_init="random", meta_hide=1, meta_rewire=False)
    mr: MetaRewire = m.meta_rw
    n = mr.hide(1)
    assert n == cfg.vocab_size
    sup0 = m.embed_supports.clone()
    assert int((sup0[:, 1:] >= 0).sum()) == cfg.vocab_size * (cfg.embed_meta_k - 1)
    g = torch.Generator().manual_seed(5)
    m.train()
    tok = torch.randint(0, cfg.vocab_size, (4, cfg.T), generator=g)
    m(tok, torch.roll(tok, -1, 1), step=1)["loss"].backward()
    mr.note_grad()
    st = mr.check(1, None)
    assert torch.equal(m.embed_supports, sup0)
    assert "meta/hid_all_med" in st and 0 <= st["meta/hid_a_top16"] <= 1


def test_source_s_finds_planted_twins():
    """Tokens 2k and 2k+1 always have the same next token: their readout
    gradients align, so with token 2k seeded in a meta the alignment
    source must rank that meta first for token 2k+1."""
    m, cfg = _model(meta_src="as", meta_init="none", meta_rewire=True,
                    embed_metas=40, vocab_size=300)
    mr: MetaRewire = m.meta_rw
    n = 40
    seed_metas(m, torch.arange(n) * 2)             # meta k <- token 2k
    g = torch.Generator().manual_seed(1)
    m.train()
    for step in range(1, 4):
        ctx = torch.randint(0, 2 * n, (8, cfg.T), generator=g)
        nxt = 100 + ctx // 2                       # the twin's shared successor
        tok = ctx.clone()
        tok[:, 1::2] = nxt[:, 0::2]
        tgt = torch.roll(tok, -1, 1)
        m(tok, tgt, step=step)["loss"].backward()
        m.zero_grad(set_to_none=True)
    comp = mr._components(tok.device, mr.midx())
    z = mr._combine(comp, [0, 0, 0], use="s")
    twins = torch.arange(n) * 2 + 1
    best = z[twins].argmax(1)
    assert (best == torch.arange(n)).float().mean() > 0.8


def test_nnls_small():
    g = torch.Generator().manual_seed(0)
    X = torch.randn(500, 3, generator=g)
    y = X @ torch.tensor([2.0, 0.0, 0.5]) + 0.01 * torch.randn(500, generator=g)
    k, r2 = nnls_small(X, y, torch.ones(500))
    assert torch.allclose(k, torch.tensor([2.0, 0.0, 0.5]), atol=0.02)
    assert r2 > 0.99
    k, _ = nnls_small(X, X @ torch.tensor([1.0, -1.0, 0.0]), torch.ones(500))
    assert bool((k >= 0).all()) and float(k[1]) == 0.0


def test_state_resumes_exactly():
    """A run resumed from (model, optimizer, MetaRewire.state()) makes the
    same memberships as the run that kept going."""
    kw = dict(meta_z0=1.0, meta_zswap=1.5, meta_admit=2, meta_src="acs",
              meta_every=2)
    g = torch.Generator().manual_seed(7)
    toks = [torch.randint(0, 300, (4, 48), generator=g) for _ in range(9)]

    def steps(m, opt, rng):
        mr = m.meta_rw
        m.train()
        for step in rng:
            tok = toks[step]
            m(tok, torch.roll(tok, -1, 1), step=step)["loss"].backward()
            mr.note_grad()
            opt.step(step)
            opt.clamp_min_(m.embed_values, 0.0)
            opt.zero_grad()
            for blk in m.blocks:
                blk.gadj.grad = None
            mr.check(step, opt)

    m1, cfg = _model(**kw)
    o1 = MasterAdamW(m1, 1e-2, 2, 1000)
    steps(m1, o1, range(1, 5))
    import copy
    sd = copy.deepcopy({"model": m1.state_dict(), "optim": o1.state_dict(),
                        "meta": m1.meta_rw.state()})
    sup_mid = m1.embed_supports.clone()
    steps(m1, o1, range(5, 9))
    assert not torch.equal(m1.embed_supports, sup_mid)   # it kept rewiring

    m2, _ = _model(**kw)
    o2 = MasterAdamW(m2, 1e-2, 2, 1000)
    m2.load_state_dict(sd["model"], strict=False)
    o2.load_state_dict(sd["optim"])
    m2.meta_rw.load_state(sd["meta"])
    steps(m2, o2, range(5, 9))
    assert torch.equal(m2.embed_supports, m1.embed_supports)
    assert torch.equal(m2.embed_values, m1.embed_values)
    for k in ("GA", "GC", "RS", "cnt", "gtrue", "gtrue2", "birth"):
        assert torch.equal(getattr(m2.meta_rw, k), getattr(m1.meta_rw, k)), k
    # without the evidence the resumed run decides differently
    m3, _ = _model(**kw)
    o3 = MasterAdamW(m3, 1e-2, 2, 1000)
    m3.load_state_dict(sd["model"], strict=False)
    o3.load_state_dict(sd["optim"])
    steps(m3, o3, range(5, 9))
    assert not torch.equal(m3.embed_supports, m1.embed_supports)


def test_gradual_removal_and_guarded_swap():
    """meta_fade: a member the gradient wants gone is scaled down and keeps
    its slot until it is small; meta_zswap_out: a full row's member is
    only replaced when its own gradient z reaches the bar."""
    def run(**kw):
        m, cfg = _model(meta_init="random", meta_z0=1.0, meta_zswap=1.0,
                        meta_zdrop=0.5, meta_admit=1, **kw)
        mr = m.meta_rw
        opt = MasterAdamW(m, 1e-2, 2, 1000)
        g = torch.Generator().manual_seed(11)
        m.train()
        tot = {"fade": 0, "drop": 0, "swap": 0}
        for step in range(1, 9):
            tok = torch.randint(0, cfg.vocab_size, (4, cfg.T), generator=g)
            m(tok, torch.roll(tok, -1, 1), step=step)["loss"].backward()
            mr.note_grad()
            opt.step(step)
            opt.clamp_min_(m.embed_values, 0.0)
            opt.zero_grad()
            before = m.embed_values.detach().clone()
            sup0 = m.embed_supports.clone()
            st = mr.check(step, opt)
            fd = mr._faded
            if st["meta/fade"]:
                # the slot is kept, the value is exactly halved, the
                # master copy follows
                assert torch.equal(m.embed_supports[fd], sup0[fd])
                assert torch.allclose(m.embed_values.detach()[fd],
                                      0.5 * before[fd])
                assert bool((mr.birth[fd] == step).all())
            assert torch.equal(opt._find(m.embed_values)[0],
                               m.embed_values.detach().float())
            tot["fade"] += st["meta/fade"]
            tot["drop"] += st["meta/drop"]
            tot["swap"] += st["meta/swap"]
        return tot
    plain = run()
    faded = run(meta_fade=0.5)
    assert plain["fade"] == 0 and plain["drop"] > 0 and plain["swap"] > 0
    assert faded["fade"] > 0 and faded["drop"] < plain["drop"]
    assert run(meta_zswap_out=50.0)["swap"] == 0


def test_source_q_matches_bruteforce_and_finds_context_twins():
    """Source q sums, per token, the readout-input gradients of the next
    meta_q_win positions. Planted structure: tokens 2k and 2k+1 are
    followed TWO positions later by the same token, so their q vectors
    align and q must rank the twin's meta first."""
    m, cfg = _model(meta_src="aq", meta_init="none", meta_q_win=3)
    mr: MetaRewire = m.meta_rw
    n = 40
    seed_metas(m, torch.arange(n) * 2)
    cap = {}
    acc_r = mr._acc_r

    def spy():
        cap["r"] = torch.cat([mr._z[k] for k in sorted(mr._z)], 1).clone()
        acc_r()
    mr._acc_r = spy
    g = torch.Generator().manual_seed(2)
    m.train()
    V, T, W = cfg.vocab_size, cfg.T, 3
    want = torch.zeros(V, mr.d, dtype=torch.float64)
    for step in range(1, 4):
        tok = torch.randint(200, 300, (8, T), generator=g)   # filler
        ctx = torch.randint(0, 2 * n, (8, T // 3), generator=g)
        tok[:, 0::3] = ctx[:, : tok[:, 0::3].shape[1]]
        tok[:, 2::3] = (100 + ctx // 2)[:, : tok[:, 2::3].shape[1]]
        m(tok, torch.roll(tok, -1, 1), step=step)["loss"].backward()
        m.zero_grad(set_to_none=True)
        r = cap["r"].double()
        for b in range(tok.shape[0]):
            for t in range(T):
                want[int(tok[b, t])] += r[b, t + 1:t + 1 + W].sum(0)
    got = mr.RQ.double()
    assert torch.allclose(got, want, rtol=1e-4,
                          atol=1e-6 * float(want.abs().max()))
    comp = mr._components(tok.device, mr.midx())
    z = mr._combine(comp, [0, 0, 0], use="q")
    twins = torch.arange(n) * 2 + 1
    assert (z[twins].argmax(1) == torch.arange(n)).float().mean() > 0.8


def test_deflation_scores_the_residual():
    """A token already in meta 0 must stop scoring for meta 1, a copy of
    meta 0 (same member direction), and keep scoring for meta 2, which
    explains an independent part of its vector."""
    m, cfg = _model(meta_src="as", meta_init="none", meta_deflate=1.0)
    mr: MetaRewire = m.meta_rw
    mr._alloc(m.embed_supports.device)
    g = torch.Generator().manual_seed(0)
    d = mr.d
    e0, e2 = torch.randn(d, generator=g), torch.randn(d, generator=g)
    C = torch.stack([e0, e0 + 0.05 * torch.randn(d, generator=g), e2]
                    + [torch.randn(d, generator=g) for _ in range(mr.M - 3)])
    C = C / C.norm(dim=1, keepdim=True)
    u = (e0 / e0.norm() + e2 / e2.norm())
    Un = (u / u.norm())[None, :].repeat(mr.V, 1)
    G = Un @ C.t()
    midx = torch.full((mr.V, mr.E), -1, dtype=torch.long)
    midx[:, 1] = 0                               # every token has meta 0
    Gd = mr._deflate(G, C, midx)
    assert float(G[0, 1]) > 0.6 and float(G[0, 2]) > 0.6
    assert abs(float(Gd[0, 1])) < 0.1            # the copy: explained
    assert float(Gd[0, 2]) > 0.6                 # the independent one stays
    assert abs(float(Gd[0, 0])) < 0.1            # the member itself
    # no members: nothing is subtracted
    assert torch.allclose(mr._deflate(G, C, torch.full_like(midx, -1)), G)


# ----------------------------------------------------------------------
# the worth rule (cfg.meta_keep > 0)
# ----------------------------------------------------------------------
def test_occurrence_curvature_matches_the_hooked_gradient():
    """gocc2 is the per-(token, slot) sum of squared per-occurrence
    gradients, and those per-occurrence gradients add up to the
    parameter's own gradient (what gtrue accumulates)."""
    m, cfg = _model(meta_init="random", meta_keep=4)
    mr: MetaRewire = m.meta_rw
    cap = {}
    acc = mr._acc_occ

    def spy(lag, g):
        cap["lag"], cap["g"] = lag.clone(), g.detach().clone()
        acc(lag, g)
    mr._acc_occ = spy
    g_ = torch.Generator().manual_seed(3)
    tok = torch.randint(0, cfg.vocab_size, (3, cfg.T), generator=g_)
    m.train()
    m(tok, torch.roll(tok, -1, 1), step=1)["loss"].backward()
    V, E = mr.V, mr.E
    flat = (cap["lag"].long() * E + torch.arange(E)).reshape(-1)
    s1 = torch.zeros(V * E).index_add_(0, flat, cap["g"].float().reshape(-1))
    s2 = torch.zeros(V * E).index_add_(
        0, flat, cap["g"].float().square().reshape(-1))
    assert torch.allclose(s1.view(V, E), m.embed_values.grad.float(),
                          atol=1e-6, rtol=1e-4)
    assert torch.allclose(s2.view(V, E), mr.gocc2, atol=1e-10, rtol=1e-4)
    assert float(mr.gocc2.sum()) > 0
    # off by default: no table, no hook
    m0, _ = _model(meta_init="random")
    assert not m0.meta_rw.want_occ
    m0.train()
    m0(tok, torch.roll(tok, -1, 1), step=1)["loss"].backward()
    assert not hasattr(m0.meta_rw, "gocc2")


def _planted(mr, m, row, G, F, v, age=4.0):
    """Give row `row`'s member slots the gradient sums G, curvatures F and
    values v (lists over the E - 1 member slots)."""
    E = mr.E
    mr.gtrue[row, 1:] = torch.tensor(G)
    mr.gocc2[row, 1:] = torch.tensor(F)
    mr.gage[row, 1:] = age
    m.embed_values.data[row, 1:] = torch.tensor(v)
    return slice(1, E)


def test_worth_is_the_swap_tests_quadratic_model():
    m, cfg = _model(meta_init="random", meta_keep=4)
    mr: MetaRewire = m.meta_rw
    mr._alloc(m.embed_supports.device)
    #        rest   grows(capped) wants 0   free      halfway  rest
    G = [0.0, -100.0, 5.0, 0.0, 1.0, 0.0]
    F = [2.0, 1.0, 1.0, 0.0, 4.0, 8.0]
    v = [1.0, 0.5, 1.0, 1.0, 1.0, 0.5]
    _planted(mr, m, 7, G, F, v)
    w, wst, Gs, Fs = mr.worth(m.embed_values.detach().float())
    w, wst = w[7, 1:] * 4.0, wst[7, 1:]          # x age (tok scale is 1)
    wbar = sum(v) / 6
    # at rest: the saliency v^2 F / 2, best value = the value
    assert abs(float(w[0]) - 1.0) < 1e-6 and float(wst[0]) == 1.0
    assert abs(float(w[5]) - 1.0) < 1e-6
    # wants to grow without bound: capped at max(v, wbar)
    cap = max(0.5, wbar)
    assert abs(float(wst[1]) - cap) < 1e-6
    exp = (100.0 * 0.5 + 0.5 * 0.25) - (-100.0 * (cap - 0.5)
                                         + 0.5 * (cap - 0.5) ** 2)
    assert abs(float(w[1]) - exp) < 1e-4
    # the Newton step reaches zero: best value 0, worth 0
    assert float(wst[2]) == 0.0 and float(w[2]) == 0.0
    # no evidence: no worth
    assert float(w[3]) == 0.0
    # in between: w* = v - G/F = 0.75; worth = L(0) - L(w*)
    assert abs(float(wst[4]) - 0.75) < 1e-6
    exp = (-1.0 + 2.0) - (1.0 * -0.25 + 0.5 * 4.0 * 0.0625)
    assert abs(float(w[4]) - exp) < 1e-6


def test_worth_rule_prunes_the_cheapest_after_the_trial():
    """A row over its capacity loses its lowest-worth member past the
    trial; members on trial are untouched; a member whose best value is
    zero goes; nobody is replaced at admission."""
    m, cfg = _model(meta_init="random", meta_keep=4, meta_grace=3,
                    meta_z0=50.0)                     # no admissions
    mr: MetaRewire = m.meta_rw
    mr._alloc(m.embed_supports.device)
    opt = MasterAdamW(m, 1e-2, 2, 1000)
    step = 10
    mr.birth[:] = 0
    mr.gocc2[:] = 0
    # row 7: six members past the trial, capacity 4 -> the two cheapest go
    G = [0.0] * 6
    F = [2.0, 8.0, 0.5, 4.0, 1.0, 6.0]
    v = [1.0] * 6
    _planted(mr, m, 7, G, F, v)
    # row 9: six members, two still on trial (cheap ones): nothing to prune
    _planted(mr, m, 9, G, F, v)
    mr.birth[9, 3] = step - 1
    mr.birth[9, 5] = step - 2
    # row 11: at capacity after one significant "best value is zero"
    _planted(mr, m, 11, [0.0, 0.0, 9.0, 0.0, 0.0, 0.0],
             [1.0, 1.0, 1.0, 1.0, 0.0, 0.0], [1.0] * 6)
    m.embed_supports[11, 5:] = -1
    m.embed_values.data[11, 5:] = 0
    opt.poke(m.embed_values, m.embed_values.detach().float())
    sup0 = m.embed_supports.clone()
    st = mr.check(step, opt)
    sup = m.embed_supports
    gone7 = (sup[7] < 0).nonzero().flatten().tolist()
    assert gone7 == [3, 5]                      # F = 0.5 and 1.0
    assert torch.equal(sup[9], sup0[9])
    gone11 = ((sup[11] < 0) & (sup0[11] >= 0)).nonzero().flatten().tolist()
    assert gone11 == [3]                        # G = 9 > 2 sqrt(F), w* = 0
    assert st["meta/swap"] == 0 and st["meta/prune"] == 2
    assert float(m.embed_values[7, 3]) == 0.0
    assert bool((mr.gocc2[7, [3, 5]] == 0).all())


def test_worth_rule_runs_and_keeps_the_capacity():
    m, cfg = _model(meta_keep=4, meta_grace=2, meta_z0=1.0, meta_admit=1,
                    meta_src="acs")
    mr: MetaRewire = m.meta_rw
    opt = MasterAdamW(m, 1e-2, 2, 1000)
    g = torch.Generator().manual_seed(5)
    m.train()
    tot = {"admit": 0, "prune": 0, "swap": 0}
    for step in range(1, 25):
        tok = torch.randint(0, 60, (4, cfg.T), generator=g)
        m(tok, torch.roll(tok, -1, 1), step=step)["loss"].backward()
        mr.note_grad()
        opt.step(step)
        opt.clamp_min_(m.embed_values, 0.0)
        opt.zero_grad()
        for blk in m.blocks:
            blk.gadj.grad = None
        sup0 = m.embed_supports.clone()
        age0 = step - mr.birth
        st = mr.check(step, opt)
        sup = m.embed_supports
        removed = (sup0 >= 0) & (sup < 0)
        # nobody leaves during the trial (a slot freed by the rule may be
        # refilled by an admission in the same check)
        moved = (sup0 >= 0) & (sup0 != sup)
        assert not bool((moved & (age0 < cfg.meta_grace)).any())
        # rows the data reached hold at most meta_keep past the trial
        old = (sup[:, 1:] >= 0) & ((step - mr.birth)[:, 1:] >= cfg.meta_grace)
        seen = mr.gocc2[:, 1:] > 0
        assert int((old & seen).sum(1).max()) <= cfg.meta_keep \
            or int((old & ~seen).sum()) > 0
        for k in tot:
            tot[k] += st[f"meta/{k}"]
    assert tot["admit"] > 0 and tot["prune"] > 0 and tot["swap"] == 0
    groups = mr.ablate_groups(24, 5)
    names = [n for n, *_ in groups]
    assert names[0] == "random" and "worth_lo" in names and "zt_hi" in names
    assert len([n for n in names if n.startswith(("worth", "sal", "zt", "val"))
                ]) == 4 * 11


def test_worth_weighted_directions():
    """meta_wsum: a meta's direction in source s is its members' vectors
    weighted by their worth; a meta with no proven member keeps the plain
    sum; weight 0 members do not move it."""
    m, cfg = _model(meta_init="random", meta_keep=4, meta_src="acs",
                    meta_wsum=0.5)
    mr: MetaRewire = m.meta_rw
    mr._alloc(m.embed_supports.device)
    g = torch.Generator().manual_seed(2)
    mr.RS.copy_(torch.randn(mr.RS.shape, generator=g))
    mr.cnt[:] = 10.0
    midx = mr.midx()
    plain = mr._components(m.embed_supports.device, midx)["s"][0]
    # all weights equal -> the plain sum
    mr._wt = torch.ones(mr.V, mr.E)
    same = mr._components(m.embed_supports.device, midx)["s"][0]
    assert torch.allclose(plain, same, atol=1e-5)
    # meta a keeps only one member's vector: every token's score against
    # a is its cosine with that member (up to the sign convention)
    a = int(midx[5, 1])
    wt = torch.ones(mr.V, mr.E)
    r_, c_ = (midx == a).nonzero(as_tuple=True)
    wt[r_, c_] = 0.0
    wt[5, 1] = 1.0
    mr._wt = wt
    one = mr._components(m.embed_supports.device, midx)["s"][0]
    frac = mr.cnt / mr.cnt.sum()
    Rc = mr.RS - frac[:, None] * mr.RS.sum(0)[None, :]
    cos = torch.nn.functional.cosine_similarity(Rc, Rc[5:6], dim=1)
    assert torch.allclose(-one[:, a], cos, atol=1e-4)
    # a meta whose members all have weight 0 keeps the plain sum
    wt[5, 1] = 0.0
    mr._wt = wt
    back = mr._components(m.embed_supports.device, midx)["s"][0]
    assert torch.allclose(back[:, a], plain[:, a], atol=1e-5)
    mr._wt = None


# ----------------------------------------------------------------------
# tenure: the swap test on memberships (cfg.meta_tenure)
# ----------------------------------------------------------------------
def test_tenure_is_the_swap_test():
    """A member on trial is promoted only if its gradient says "larger" at
    t0 standard errors and its first-order gain beats the weakest tenured
    member's saliency (or the row has room); it is installed at the
    quadratic model's best value; a weak trial member leaves; tenured
    members leave only by a swap."""
    m, cfg = _model(meta_init="random", meta_keep=4, meta_tenure=True,
                    meta_grace=3, meta_z0=50.0, meta_t0=2.0)
    mr: MetaRewire = m.meta_rw
    mr._alloc(m.embed_supports.device)
    opt = MasterAdamW(m, 1e-2, 2, 1000)
    step = 10
    mr.birth[:] = 0
    mr.gocc2[:] = 0
    mr.gtrue[:] = 0
    mr.ten[:] = False
    # row 7: slots 1-4 tenured (saliency v^2 F / 2 = 1, 4, 0.25, 2), slot 5
    # on trial with G = -6, F = 4 (z = 3; gain >= |G| v = 6 > 0.25), slot 6
    # on trial with G = -0.5, F = 4 (z = 0.25: weak)
    _planted(mr, m, 7, [0.0, 0.0, 0.0, 0.0, -6.0, -0.5],
             [2.0, 8.0, 0.5, 4.0, 4.0, 4.0], [1.0] * 6)
    mr.ten[7, 1:5] = True
    # row 9: the same trial member, but the weakest tenured one is worth more
    _planted(mr, m, 9, [0.0, 0.0, 0.0, 0.0, -6.0, 0.0],
             [200.0, 800.0, 50.0, 400.0, 4.0, 0.0], [1.0] * 6)
    mr.ten[9, 1:5] = True
    # row 11: room (2 tenured): a significant trial member is promoted and
    # nobody leaves; one whose gradient says "smaller" leaves
    _planted(mr, m, 11, [0.0, 0.0, -6.0, 6.0, 0.0, 0.0],
             [2.0, 8.0, 4.0, 4.0, 0.0, 0.0], [1.0, 1.0, 0.5, 0.5, 0.0, 0.0])
    m.embed_supports[11, 5:] = -1
    mr.ten[11, 1:3] = True
    opt.poke(m.embed_values, m.embed_values.detach().float())
    sup0 = m.embed_supports.clone()
    st = mr.check(step, opt)
    sup, val = m.embed_supports, m.embed_values.detach()
    gone = lambda r: ((sup[r] < 0) & (sup0[r] >= 0)).nonzero().flatten().tolist()
    assert gone(7) == [3]             # weakest tenured swapped out; the weak
    #                                   trial member stays (no nominee)
    assert bool(mr.ten[7, 5]) and not bool(mr.ten[7, 3])
    # installed at w* = v - G / F = 2.5, capped at max(v, row mean value)
    assert abs(float(val[7, 5]) - 1.0) < 1e-6
    assert int(mr.birth[7, 5]) == step and float(mr.gocc2[7, 5]) == 0.0
    assert gone(9) == [] and not bool(mr.ten[9, 5])   # gain 6 < saliency 25
    assert gone(11) == [4]            # "smaller": leaves
    assert bool(mr.ten[11, 3])
    # w* = 0.5 + 6 / 4 = 2, capped at the row's mean member value
    wbar = float((1.0 + 1.0 + 0.5 + 0.5) / 4)
    assert abs(float(val[11, 3]) - max(0.5, wbar)) < 1e-6
    assert st["meta/promoted"] == 2 and st["meta/swapped_out"] == 1
    assert st["meta/weak"] == 1
    # --meta-no-remove: the member whose gradient says "smaller" stays
    m2, _ = _model(meta_init="random", meta_keep=4, meta_tenure=True,
                   meta_grace=3, meta_z0=50.0, meta_t0=2.0, meta_remove=False)
    mr2 = m2.meta_rw
    mr2._alloc(m2.embed_supports.device)
    o2 = MasterAdamW(m2, 1e-2, 2, 1000)
    mr2.birth[:] = 0
    mr2.gocc2[:] = 0
    mr2.gtrue[:] = 0
    mr2.ten[:] = False
    _planted(mr2, m2, 11, [0.0, 0.0, -6.0, 6.0, 0.0, 0.0],
             [2.0, 8.0, 4.0, 4.0, 0.0, 0.0], [1.0, 1.0, 0.5, 0.5, 0.0, 0.0])
    m2.embed_supports[11, 5:] = -1
    mr2.ten[11, 1:3] = True
    o2.poke(m2.embed_values, m2.embed_values.detach().float())
    s20 = m2.embed_supports.clone()
    st2 = mr2.check(step, o2)
    assert torch.equal(m2.embed_supports[11], s20[11])
    assert st2["meta/weak"] == 0 and bool(mr2.ten[11, 3])


def test_tenure_rule_runs():
    m, cfg = _model(meta_keep=4, meta_tenure=True, meta_grace=2, meta_z0=1.0,
                    meta_admit=1, meta_src="acs", meta_t0=1.0, meta_wsum=0.5)
    mr: MetaRewire = m.meta_rw
    opt = MasterAdamW(m, 1e-2, 2, 1000)
    g = torch.Generator().manual_seed(5)
    m.train()
    tot = {"admit": 0, "promoted": 0, "weak": 0}
    for step in range(1, 30):
        tok = torch.randint(0, 60, (4, cfg.T), generator=g)
        m(tok, torch.roll(tok, -1, 1), step=step)["loss"].backward()
        mr.note_grad()
        opt.step(step)
        opt.clamp_min_(m.embed_values, 0.0)
        opt.zero_grad()
        for blk in m.blocks:
            blk.gadj.grad = None
        st = mr.check(step, opt)
        mem = m.embed_supports >= 0
        mem[:, 0] = False
        assert not bool((mr.ten & ~mem).any())            # tenure needs a member
        assert int(mr.ten.sum(1).max()) <= cfg.meta_keep
        assert torch.equal(opt._find(m.embed_values)[0],
                           m.embed_values.detach().float())
        for k in tot:
            tot[k] += st[f"meta/{k}"]
    assert tot["admit"] > 0 and tot["promoted"] > 0


def test_rollback_takes_a_discarded_step_out_of_the_sums():
    """train.py --skip-gnorm-x: a discarded step leaves no trace in the
    rule's sums (snapshot before the backward, rollback in the skip
    branch), bitwise."""
    m, cfg = _model(meta_keep=4, meta_tenure=True, meta_grace=2, meta_z0=1.0,
                    meta_admit=1, meta_src="acs", meta_t0=1.0)
    mr: MetaRewire = m.meta_rw
    opt = MasterAdamW(m, 1e-2, 2, 1000)
    g = torch.Generator().manual_seed(7)
    m.train()

    def backward(step):
        tok = torch.randint(0, 60, (4, cfg.T), generator=g)
        m(tok, torch.roll(tok, -1, 1), step=step)["loss"].backward()
        mr.note_grad()

    def clear():
        opt.zero_grad()
        for blk in m.blocks:
            blk.gadj.grad = None

    for step in range(1, 12):
        mr.snapshot()
        backward(step)
        opt.step(step)
        opt.clamp_min_(m.embed_values, 0.0)
        clear()
        mr.check(step, opt)
    mr.snapshot()
    before = {k: getattr(mr, k).clone() for k in mr._STEP_SUMS
              if hasattr(mr, k)}
    backward(12)                                   # the step to discard
    moved = [k for k, v in before.items() if not torch.equal(getattr(mr, k), v)]
    assert "gtrue" in moved and "gtrue2" in moved and "gocc2" in moved
    mr.rollback()
    clear()
    for k, v in before.items():
        assert torch.equal(getattr(mr, k), v), k


# ----------------------------------------------------------------------
# the what-if probe (model.embed "_probe")
# ----------------------------------------------------------------------
def test_whatif_probe_equals_the_edited_table():
    """Switching a candidate on at every position in the probe pass gives
    the loss of the model whose table holds that membership; switching a
    member off gives the loss of the table without it; the per-position
    losses average to the loss."""
    m, cfg = _model(meta_init="random", meta_hide=1, meta_src="acs")
    mr: MetaRewire = m.meta_rw
    assert mr.hide(1) > 0
    g = torch.Generator().manual_seed(9)
    tok = torch.randint(0, cfg.vocab_size, (3, cfg.T), generator=g)
    tgt = torch.roll(tok, -1, 1)
    m.eval()
    V = cfg.vocab_size
    with torch.no_grad():
        m.__dict__["_per_token"] = True
        out = m(tok, tgt)
        assert abs(float(out["loss_tok"].mean()) - float(out["loss"])) < 1e-5
        base = float(out["loss"])
        cands, z = mr.whatif_candidates(1)
        assert set(cands) == {"hid", "rnd", "top"} and z.shape == (V, mr.M)
        sup = m.embed_supports
        held = mr.midx()
        for k in ("rnd", "top"):
            ck = cands[k]
            assert not bool(((held == ck[:, None]) & (ck >= 0)[:, None]).any())
            assert not bool(((ck == cands["hid"]) & (ck >= 0)).any())
        assert bool((cands["rnd"] >= 0).all())
        mids = m.meta_ids
        cid = mids[cands["hid"].clamp_min(0)].long()
        cid[cands["hid"] < 0] = -1
        own = m.embed_values.detach().float()[:, 0]
        cval = 0.4 * own
        on = torch.ones_like(tok, dtype=torch.bool)
        m.__dict__["_probe"] = (on, cid, cval, None, None)
        probed = float(m(tok, tgt)["loss"])
        m.__dict__["_probe"] = None
        # the same edit made in the table itself
        free = (sup < 0)
        free[:, 0] = False
        col = free.float().argmax(1)
        ar = torch.arange(V)
        ok = cid >= 0
        s0, v0 = sup.clone(), m.embed_values.data.clone()
        sup[ar[ok], col[ok]] = cid[ok].to(sup.dtype)
        m.embed_values.data[ar[ok], col[ok]] = cval[ok]
        edited = float(m(tok, tgt)["loss"])
        assert abs(probed - edited) < 1e-5 and abs(probed - base) > 1e-6
        # switching that member off again in a probe gives the base loss
        ocol = torch.where(ok, col, torch.zeros_like(col))
        m.__dict__["_probe"] = (None, None, None, on, ocol)
        assert abs(float(m(tok, tgt)["loss"]) - base) < 1e-5
        m.__dict__["_probe"] = None
        sup.copy_(s0)
        m.embed_values.data.copy_(v0)
        m.__dict__["_per_token"] = False
        assert abs(float(m(tok, tgt)["loss"]) - base) < 1e-6
