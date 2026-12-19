"""EdgeAdam (train/optim.py): the node-factored optimizer for every edge
table -- second moment factored over the edge's endpoints, per-edge momentum
on the activation clock, row micro-steps for the tiers."""

import torch


def test_edge_adam_step_contracts():
    from train.optim import EdgeAdam
    torch.manual_seed(0)
    R, T, D = 50, 30, 4
    p = torch.nn.Parameter(torch.randn(R, D) * 0.3)
    adj = torch.randint(0, T, (R, D), dtype=torch.int32)
    opt = EdgeAdam([(p, adj, T)], peak_lr=1e-2, warmup=1, total_steps=100)
    target = torch.randn(R, D)
    fired = torch.zeros(R, dtype=torch.bool); fired[:20] = True
    p0 = p.detach().clone()
    for step in range(5):
        loss = ((p - target)[fired] ** 2).sum()
        loss.backward()
        opt.step(step + 1)
        assert p.grad is None                       # consumed
    # only fired rows moved; they moved toward the target
    assert torch.equal(p.detach()[~fired], p0[~fired])
    assert ((p.detach() - target)[fired].abs().sum()
            < (p0 - target)[fired].abs().sum())
    assert (opt.n_src[0][:20] == 5).all() and (opt.n_src[0][20:] == 0).all()
    # targets hit by fired rows have stats; others do not
    hit = torch.zeros(T, dtype=torch.bool); hit[adj[:20].reshape(-1).long()] = True
    assert (opt.C[0][hit] > 0).all() and (opt.C[0][~hit] == 0).all()
    # self-normalized: per-coordinate step bounded ~ lr * O(1)
    # zero_slots clears momentum only
    opt.mom[0][0, 0] = 5.0
    assert opt.zero_slots(p, torch.tensor([0]), torch.tensor([0]))
    assert opt.mom[0][0, 0] == 0 and opt.R[0][0] > 0
    sd = opt.state_dict()
    opt2 = EdgeAdam([(torch.nn.Parameter(p.detach().clone()), adj, T)], 1e-2, 1, 100)
    opt2.load_state_dict(sd)
    assert torch.equal(opt2.R[0], opt.R[0]) and opt2.t == opt.t


def test_edge_adam_step_rows_contracts():
    from train.optim import EdgeAdam
    torch.manual_seed(1)
    R, T, D = 40, 20, 4
    p = torch.nn.Parameter(torch.randn(R, D) * 0.3)
    adj = torch.randint(0, T, (R, D), dtype=torch.int32)
    opt = EdgeAdam([(p, adj, T)], peak_lr=1e-2, warmup=1, total_steps=100)
    p.grad = torch.randn(R, D)
    rows = torch.tensor([3, 7, 11])
    p0 = p.detach().clone()
    assert opt.step_rows(rows, 1, substep=1)
    moved = (p.detach() != p0).any(dim=1)
    assert moved[rows].all() and not moved[[i for i in range(R) if i not in rows.tolist()]].any()
    assert (p.grad[rows] == 0).all() and (p.grad[0] != 0).any()   # rows zeroed only
    assert (opt.n_src[0][rows] == 1).all()
    assert (opt.C[0] == 0).all()                                   # targets frozen in micro-steps
    # magnitude guard: huge grad -> no-op, grads intact
    p.grad[5] = 1e7
    p1 = p.detach().clone()
    assert not opt.step_rows(torch.tensor([5]), 1, substep=2)
    assert torch.equal(p.detach(), p1) and p.grad[5, 0] == 1e7


class _RefEdgeAdam:
    """The round-trip implementation the sync-free one replaced (bincount +
    nonzero per table, `if float(G) <= 0`), kept here as the reference:
    the two must agree bit for bit."""

    @staticmethod
    def v_hat(self, k, F, adj_F):
        b2 = self.b2
        R_hat = self.R[k][F] / (1 - b2 ** self.n_src[k][F].clamp_min(1))
        if float(self.G[k]) <= 0:
            return R_hat.unsqueeze(1).expand_as(adj_F).contiguous()
        C_hat = (self.C[k] / (1 - b2 ** self.n_tgt[k].clamp_min(1)))[
            adj_F.long()]
        G_hat = self.G[k] / (1 - b2 ** self.t)
        return R_hat.unsqueeze(1) * C_hat / G_hat.clamp_min(1e-30)

    @staticmethod
    @torch.no_grad()
    def update_rows(self, k, F, gF, lr, update_targets, s_n=None):
        p, adj, nt = self.tables[k]
        b1, b2 = self.b1, self.b2
        adj_F = adj[F]
        g2 = gF * gF
        fired = (gF != 0).any(dim=1)
        self.n_src[k][F] += fired.float()
        self.R[k][F] = torch.where(
            fired, b2 * self.R[k][F] + (1 - b2) * g2.mean(1), self.R[k][F])
        if update_targets:
            tgt = adj_F.reshape(-1).long()
            if s_n is None:
                s_n = self._target_sum(tgt, g2, nt)
            c_n = torch.bincount(tgt, minlength=nt).float()
            H = (c_n > 0).nonzero(as_tuple=True)[0]
            self.n_tgt[k][H] += 1
            self.C[k][H] = b2 * self.C[k][H] + (1 - b2) * (s_n[H] / c_n[H])
            self.G[k] = b2 * self.G[k] + (1 - b2) * g2.mean()
        self.mom[k][F] = torch.where(fired.unsqueeze(1),
                                     b1 * self.mom[k][F] + (1 - b1) * gF,
                                     self.mom[k][F])
        v_hat = self._v_hat(k, F, adj_F)
        m_hat = self.mom[k][F] / (
            1 - b1 ** self.n_src[k][F].clamp_min(1)).unsqueeze(1)
        upd = m_hat / (v_hat.sqrt() + self.eps)
        upd = torch.where(fired.unsqueeze(1), upd, torch.zeros_like(upd))
        if self.upd_clip > 0:
            a = upd.abs()
            self.upd_stats[k] = (a.amax(), (a > self.upd_clip).float().mean())
            upd = upd.clamp(-self.upd_clip, self.upd_clip)
        p[F] -= lr * upd.to(p.dtype)

    @staticmethod
    @torch.no_grad()
    def step(self, step_idx):
        from train.optim import lr_at, rank_mean_
        lr = lr_at(step_idx, self.peak_lr, self.warmup, self.total)
        self.t += 1
        work = []
        for k, (p, adj, nt) in enumerate(self.tables):
            if p.grad is None:
                continue
            g = p.grad.float()
            F = (g != 0).any(dim=1).nonzero(as_tuple=True)[0]
            if F.numel():
                gF = g[F]
                tgt = adj[F].reshape(-1).long()
                work.append((k, F, gF, self._target_sum(tgt, gF * gF, nt)))
            p.grad = None
        rank_mean_([w[3] for w in work])
        for k, F, gF, s_n in work:
            self._update_rows(k, F, gF, lr, update_targets=True, s_n=s_n)
        return lr


def _edge_adam_pair(dev, seed):
    """Two optimizers over identical tables, one patched to the reference
    implementation. _target_sum is an fp32 atomic scatter (order differs
    between calls on CUDA; rank_mean_ handles that across ranks): both
    sides take an fp64 sum here so the comparison can be exact."""
    import types
    from train.optim import EdgeAdam
    g = torch.Generator().manual_seed(seed)
    shapes = [(300, 8, 64), (300, 4, 300), (40, 8, 4096), (120, 16, 32),
              (64, 32, 500), (50, 40, 100)]

    def tsum(tgt, g2, nt):
        return torch.zeros(nt, dtype=torch.float64, device=g2.device) \
            .index_add_(0, tgt, g2.reshape(-1).double()).float()
    pair = []
    for ref in (False, True):
        g.manual_seed(seed)
        tabs = []
        for R, D, T in shapes:
            p = torch.nn.Parameter((torch.randn(R, D, generator=g) * 0.3)
                                   .to(dev))
            adj = torch.randint(0, T, (R, D), generator=g,
                                dtype=torch.int32).to(dev)
            tabs.append((p, adj, T))
        opt = EdgeAdam(tabs, peak_lr=1e-2, warmup=2, total_steps=100,
                       upd_clip=5.0)
        opt._target_sum = tsum
        if ref:
            opt._v_hat = types.MethodType(_RefEdgeAdam.v_hat, opt)
            opt._update_rows = types.MethodType(_RefEdgeAdam.update_rows, opt)
            opt.step = types.MethodType(_RefEdgeAdam.step, opt)
            # the reference is the torch chain everywhere: no kernels
            # (cuda/edge_adam.cu), also in step_rows
            opt._kern = lambda: None
        pair.append(opt)
    return pair


def _edge_state(opt):
    out = [p.detach() for p in opt.params]
    for name in ("mom", "R", "C", "n_src", "n_tgt", "G"):
        out += list(getattr(opt, name))
    return out


def _run_edge_schedule(dev, seed=0):
    new, ref = _edge_adam_pair(dev, seed)
    g = torch.Generator().manual_seed(seed + 100)
    for it in range(9):
        grads = []
        for ti, p in enumerate(new.params):
            gr = torch.randn(p.shape, generator=g) \
                * torch.randint(-8, 4, p.shape, generator=g).float().exp2()
            # most rows silent (every row of one table fired on two
            # steps); whole tables silent now and then; one table with no
            # grad at all on one step
            if not (it in (1, 8) and ti == 0):
                gr[torch.rand(p.shape[0], generator=g) < 0.6] = 0
            if it % 4 == 3 and ti == 2:
                gr.zero_()
            grads.append(gr.to(dev))
        rows = torch.randperm(40, generator=g)[:9].sort().values.to(dev)
        # the tiers' tail accumulator: given gradient rows, none zeroed
        acc = [(torch.randn(9, p.shape[1], generator=g)
                * (torch.rand(9, 1, generator=g) < 0.7)).to(dev)
               for p in new.params]
        for opt in (new, ref):
            for ti, p in enumerate(opt.params):
                p.grad = None if (it == 5 and ti == 1) else grads[ti].clone()
            if it in (0, 4, 6):
                # tier micro-step first (it == 0: before any full step,
                # the G == 0 fallback), on rows that include silent ones
                assert opt.step_rows(rows, it + 1, substep=1)
            if it in (2, 7):
                g0 = [None if p.grad is None else p.grad.clone()
                      for p in opt.params]
                assert opt.step_rows(rows, it + 1, substep=99,
                                     g_override=[a.clone() for a in acc])
                for p, q in zip(opt.params, g0):
                    assert torch.equal(p.grad, q)
            opt.step(it + 1)
            assert all(p.grad is None for p in opt.params)
        for a, b in zip(_edge_state(new), _edge_state(ref)):
            assert torch.equal(a, b), (it, a.shape)
        for sa, sb in zip(new.upd_stats, ref.upd_stats):
            assert (sa is None) == (sb is None)
            if sa is not None:
                assert torch.equal(sa[0], sb[0]) and torch.equal(sa[1], sb[1])
    assert new.t == ref.t == 9
    if dev == "cuda":
        # ... and on CUDA `new` ran the kernels, `ref` the torch chain
        from seam.kernels import edge_adam_ext
        if edge_adam_ext.ext() is not None:
            assert new._stat is not None and ref._stat is None
            assert type(new.upd_stats[0]).__name__ == "_ClipStats"
            assert isinstance(ref.upd_stats[0], tuple)
    # the schedule exercised what it claims
    assert any((c > 0).any() and (c == 0).any() for c in new.C)
    assert all(float(gk) > 0 for gk in new.G)


def test_edge_adam_matches_the_round_trip_reference_bit_for_bit_cpu():
    _run_edge_schedule("cpu")


def test_edge_adam_matches_the_round_trip_reference_bit_for_bit_cuda():
    import pytest
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    _run_edge_schedule("cuda", seed=3)


def test_edge_adam_full_step_reads_back_once():
    """One host round trip per full step (the fired-row counts of all
    tables), none per table; a tier micro-step keeps only its magnitude
    guard's."""
    import warnings

    import pytest
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    new, _ = _edge_adam_pair("cuda", 0)
    for p in new.params:
        p.grad = torch.randn_like(p)
    new.step(1)
    for p in new.params:
        p.grad = torch.randn_like(p)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("warn")
    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            rows = torch.arange(5, device="cuda")
            assert new.step_rows(rows, 2)
            n_micro = sum("synchroniz" in str(x.message) for x in w)
            new.step(2)
            n_all = sum("synchroniz" in str(x.message) for x in w)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert n_micro <= 1, n_micro
    assert n_all - n_micro <= 1, n_all - n_micro


def test_edge_adam_targets_kernel_counts_and_sums():
    """cuda/edge_adam.cu ea_targets: in-edge counts of the fired rows per
    target equal bincount's exactly; the g^2 sums are an fp32 atomic
    scatter like index_add_ (order-dependent in the last bits: the full
    step averages them across ranks), equal to an fp64 sum at rounding."""
    import pytest
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    from seam.kernels import edge_adam_ext
    ext = edge_adam_ext.ext()
    if ext is None:
        pytest.skip(f"edge_adam extension unavailable: {edge_adam_ext._err}")
    g = torch.Generator().manual_seed(4)
    for R, D, T, n in ((5000, 32, 4096, 1700), (300, 8, 64, 300),
                       (64, 16, 100000, 1)):
        adj = torch.randint(0, T, (R, D), generator=g,
                            dtype=torch.int32).cuda()
        F = torch.randperm(R, generator=g)[:n].sort().values.cuda()
        g2 = torch.rand(n, D, generator=g).cuda() ** 2
        tgt = adj[F].reshape(-1).long()
        s_n = torch.zeros(T, device="cuda")
        c_i = torch.zeros(T, dtype=torch.int32, device="cuda")
        ext.ea_targets(adj, F, g2, s_n, c_i)
        assert torch.equal(c_i.long(), torch.bincount(tgt, minlength=T))
        ref = torch.zeros(T, dtype=torch.float64, device="cuda") \
            .index_add_(0, tgt, g2.reshape(-1).double())
        assert (s_n.double() - ref).abs().max() <= 1e-5 * ref.max()
        c2 = torch.zeros(T, dtype=torch.int32, device="cuda")
        ext.ea_targets(adj, F, g2, None, c2)          # counts only
        assert torch.equal(c2, c_i)


def test_edge_adam_targets_shared_histograms_are_the_global_atomics(
        monkeypatch):
    """ea_targets with nt <= 32,768 adds into per-block shared histograms;
    SEAM_EA_TARGETS_REF=1 is the one-atomic-per-edge kernel.
    Counts equal exactly, sums at fp32 rounding (no further from an fp64
    sum than the global atomics' own), also with hub targets
    that collect most edges and with every row fired (millions of edges:
    many blocks, each capped at 65,535 edges)."""
    import pytest
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    from seam.kernels import edge_adam_ext
    ext = edge_adam_ext.ext()
    if ext is None:
        pytest.skip(f"edge_adam extension unavailable: {edge_adam_ext._err}")
    g = torch.Generator().manual_seed(5)
    for R, D, T, n in ((200000, 32, 32768, 200000), (7000, 8, 32767, 3000)):
        adj = torch.randint(0, T, (R, D), generator=g, dtype=torch.int32)
        hub = torch.rand(R, D, generator=g) < 0.3
        adj[hub] = torch.randint(0, 4, (int(hub.sum()),), generator=g,
                                 dtype=torch.int32)
        adj = adj.cuda()
        F = torch.randperm(R, generator=g)[:n].sort().values.cuda()
        g2 = torch.rand(n, D, generator=g).cuda() ** 2
        outs = []
        for ref in (True, False):
            if ref:
                monkeypatch.setenv("SEAM_EA_TARGETS_REF", "1")
            else:
                monkeypatch.delenv("SEAM_EA_TARGETS_REF", raising=False)
            s_n = torch.zeros(T, device="cuda")
            c_i = torch.zeros(T, dtype=torch.int32, device="cuda")
            ext.ea_targets(adj, F, g2, s_n, c_i)
            outs.append((s_n, c_i))
        (s0, c0), (s1, c1) = outs
        assert torch.equal(c0, c1)
        assert int(c1.max()) > 65535 or n < 100000
        # a hub's sum of ~10^6 fp32 terms is order-dependent well above
        # 1e-5 in EITHER kernel: measure both against an fp64 sum
        tgt = adj[F].reshape(-1).long()
        ref = torch.zeros(T, dtype=torch.float64, device="cuda") \
            .index_add_(0, tgt, g2.reshape(-1).double())
        e0 = float((s0.double() - ref).abs().max())
        e1 = float((s1.double() - ref).abs().max())
        assert e1 <= max(1.5 * e0, 1e-6 * float(ref.max())), (e0, e1)


def test_edge_adam_kernels_keep_the_guard_and_the_reference_switch(
        monkeypatch):
    """The fused micro-step returns False and changes nothing on a huge
    gradient; SEAM_EDGE_ADAM_REF=1 runs the torch chain."""
    import pytest
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    from seam.kernels import edge_adam_ext
    if edge_adam_ext.ext() is None:
        pytest.skip("edge_adam extension unavailable")
    new, _ = _edge_adam_pair("cuda", 1)
    for p in new.params:
        p.grad = torch.randn_like(p)
    new.step(1)
    for p in new.params:
        p.grad = torch.randn_like(p)
    new.params[2].grad[5, 0] = 1e7
    before = [t.clone() for t in _edge_state(new)]
    grads = [p.grad.clone() for p in new.params]
    rows = torch.tensor([3, 5, 11], device="cuda")
    assert not new.step_rows(rows, 2, substep=1)
    for a, b in zip(_edge_state(new), before):
        assert torch.equal(a, b)
    for p, q in zip(new.params, grads):
        assert torch.equal(p.grad, q)
    new.params[2].grad[5, 0] = 1.0
    assert new.step_rows(rows, 2, substep=1)
    assert all((p.grad[rows] == 0).all() for p in new.params)
    assert new._kern() is not None
    monkeypatch.setenv("SEAM_EDGE_ADAM_REF", "1")
    assert new._kern() is None


def test_edge_adam_fired_and_gather_kernels():
    """cuda/edge_adam.cu ea_fired: the flags and counts of
    (g != 0).any(1) (a NaN row fired, a -0.0 row did not). ea_slices: the
    rows index_select takes, their squares as torch's s * s, and max |g|
    (a NaN stays one), also for given slices (rows None)."""
    import pytest
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    from seam.kernels import edge_adam_ext
    ext = edge_adam_ext.ext()
    if ext is None:
        pytest.skip(f"edge_adam extension unavailable: {edge_adam_ext._err}")
    g = torch.Generator().manual_seed(7)
    tabs = []
    for R, D in ((5000, 32), (333, 8), (1, 16), (4097, 1)):
        t = torch.randn(R, D, generator=g)
        t[torch.rand(R, generator=g) < 0.5] = 0
        tabs.append(t)
    tabs[0][7] = -0.0
    tabs[0][11] = 0
    tabs[0][11, 31] = float("nan")
    tabs.append(torch.randn(700, 32, generator=g))        # every row fired
    tabs.append(torch.zeros(90, 8))                       # none
    tabs = [t.cuda() for t in tabs]
    fl, cnt = ext.ea_fired(tabs)
    for t, f in zip(tabs, fl):
        assert f.dtype == torch.bool
        assert torch.equal(f, (t != 0).any(dim=1))
    assert cnt.tolist() == [int(f.sum()) for f in fl]
    assert bool(fl[0][11]) and not bool(fl[0][7])
    assert cnt[4] == 700 and cnt[5] == 0

    tabs[0][11, 31] = 0.5
    for sel in (torch.tensor([0, 3, 4, 250, 332]), torch.arange(1)):
        rows = sel.cuda()
        use = [t for t in tabs if t.shape[0] > int(rows.max())]
        sl, g2, mx = ext.ea_slices(use, rows)
        ref = [t.index_select(0, rows) for t in use]
        for a, b, r in zip(sl, g2, ref):
            assert torch.equal(a, r) and torch.equal(b, r * r)
        assert mx.view(torch.float32)[0] == max(float(r.abs().amax())
                                                for r in ref)
    given = [t[:9].clone() for t in tabs[:2]]
    sl, g2, mx = ext.ea_slices(given, None)
    for a, b, r in zip(sl, g2, given):
        assert a.data_ptr() == r.data_ptr() and torch.equal(b, r * r)
    assert mx.view(torch.float32)[0] == max(float(r.abs().amax())
                                            for r in given)
    given[1][2, 3] = float("nan")
    _, _, mx = ext.ea_slices(given, None)
    assert not bool(mx.view(torch.float32)[0] < 1e6)
    given[1][2, 3] = float("-inf")
    _, _, mx = ext.ea_slices(given, None)
    assert not bool(mx.view(torch.float32)[0] < 1e6)
