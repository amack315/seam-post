"""Last-hop edges of GPT-2 small and of the weight-sparse baseline (edges_common.Edges): every edge ends at an
output logit, and a cut set can delete such edges or SWAP two of a source's logit entries.

    E = Gpt2Edges(m)        m = models.load_model("gpt2", val)
    E = WsparseEdges(m)     m = models.load_model("wsparse:<dir>", val)

WHAT AN EDGE IS HERE. A source node's contribution to one logit v, through stages that are linear and not
privileged, each normalization frozen at the forward's own scale and at most one attention head with its pattern
frozen at the forward's own weights. Cutting it subtracts exactly that contribution from logit v wherever the
source acts; a SWAP "sw:<et>" (key = the edge's key + (v_new,)) exchanges the source's contributions to v_old (the
key's logit) and v_new: logit[v_old] += c(v_new) - c(v_old), logit[v_new] += c(v_old) - c(v_new).

GPT-2 SMALL. Its residual is not a privileged basis, so a source is an input token or an MLP neuron (l, n), whose
value is the post-GELU a_n. The frozen contribution of a vector u to a LayerNorm's output is gamma * (u - mean u) /
sigma, sigma = the forward's own sqrt(var + eps); beta and every bias belong to no edge. Etypes and keys:
  tl (t, v)                  token embedding wte[t] -> ln_f -> logit v (the unembedding is wte, tied); acts at the
                             positions whose input is t
  nl (l, n, v)               a_n * c_proj_mlp[l] row n -> ln_f -> logit v
  hd (sk, sa, sb, lh, h, v)  head h of layer lh carries a source at position s (token sa: sk 0, sb -1; neuron
                             (sa, sb), sa < lh: sk 1) through ln_1 of lh (frozen at s), W_V^h, the attention weight
                             A^h[t, s] and W_O^h to the residual at t, then through ln_f to logit v
The contribution to logit v at position t is coef x value(t) / sigma_f(t), with coef = u . centered(gamma_f * wte[v])
for tl / nl (u = wte[t] or the neuron's c_proj row) and coef = (centered(u) * gamma_1) W_V^h W_O^h .
centered(gamma_f * wte[v]) for hd, whose value(t) = sum_s A^h[t, s] value(s) / sigma_1(s). The position embedding
is no node.

THE WEIGHT-SPARSE MODEL (seam/baselines/wsparse.py). Every top-k'd site is privileged, so its last hop is stored
weights: lm_head W[v, j] (channel j of the final norm's output -> logit v) and the bigram table T[r, v] (bigram row r
of the input token -> logit v). Key (param index into self.plist, flat index); a swap exchanges W[v_old, j] with
W[v_new, j] or T[r, v_old] with T[r, v_new] and is exactly that exchange of stored entries.

WHY IT IS CHEAP. No edge ends inside the model, so no cut changes any activation: one forward per input serves every
cut set, and each cut set only adds a correction to the logits. A forward records what the plan's edges read (the
final-norm output and scales, the neuron columns and attention rows of the plan's sources); every evaluation is then
base logits + per-cut-set corrections, in chunks of cut sets.

ATTRIBUTION (first order, edges_common): score = -(contribution x dLoss/dlogit) summed over positions, for the
first-token multiple-choice CE, whose gradient lives only at the prompts' last positions and the candidates' first
tokens and is computed in closed form (softmax - one-hot), so no backward pass. Every etype is scored over its whole
active space: tl over the prompts' last tokens x candidates, nl over every neuron x candidate, hd over every
(source, head, candidate) with sources = the prompts' tokens and every neuron of an earlier layer; weight-sparse
lm_head / bigram over every nonzero entry in a candidate's column. attribute_groups(groups, keys) scores many item
groups from one forward. Swaps get no score of their own (the driver uses the deletion scores).

EVALUATION. first_token_p: logits only at the last position and only for the candidates' first tokens. score (whole
answer): the first answer token's log-prob of EVERY candidate comes from the prompt's last position; only candidates
of 2+ tokens add a sequence prompt + answer[:-1] (shared between candidates whose answer[:-1] is a prefix of
another's). token_loss: full-vocabulary logits at the masked positions. GPT-2 takes at most 1,024 positions (start
token included).

MEASURED: see tests/test_edges_dense.py (numbers in its docstring).
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from countries import ENC, EOT  # noqa: E402
from edges_common import Edges  # noqa: E402
from models import SeamModel, _mc  # noqa: E402

DEV = "cuda"


def _pad8(T):
    return -(-T // 8) * 8


def _center(w, dim=0):
    return w - w.mean(dim, keepdim=True)


class _Top:
    """Running top-k of (score, key) over many blocks; a threshold filter avoids a top-k per block once full."""

    def __init__(self, k, width):
        self.k, self.w = k, width
        self.v, self.kk = [], []
        self.n, self.thr = 0, -math.inf

    def add(self, s, keyfn):
        s = s.reshape(-1)
        if self.thr > -math.inf:
            idx = (s > self.thr).nonzero()[:, 0]
            if idx.numel() > self.k:
                idx = idx[s[idx].topk(self.k).indices]
        else:
            idx = s.topk(min(self.k, s.numel())).indices
        if idx.numel() == 0:
            return
        self.v.append(s[idx].float())
        self.kk.append(keyfn(idx))
        self.n += idx.numel()
        if self.n >= 2 * self.k:
            self._merge()

    def _merge(self):
        v, kk = torch.cat(self.v), torch.cat(self.kk)
        if v.numel() > self.k:
            t = v.topk(self.k)
            v, kk = t.values, kk[t.indices]
            self.thr = float(v[-1])
        self.v, self.kk, self.n = [v], [kk], v.numel()

    def result(self):
        if not self.v:
            return torch.zeros(0, self.w, dtype=torch.long), torch.zeros(0)
        self._merge()
        v, kk = self.v[0], self.kk[0]
        fin = torch.isfinite(v)
        v, kk = v[fin], kk[fin]
        o = v.argsort(descending=True)
        return kk[o].long().cpu(), v[o].float().cpu()


def _cut_lists(cutsets):
    """{etype: (keys LongTensor [E, w], cut-set index [E])}, edges grouped by etype."""
    per = {}
    for s, cs in enumerate(cutsets):
        for et, key in cs:
            per.setdefault(et, ([], []))
            per[et][0].append(tuple(int(k) for k in key))
            per[et][1].append(s)
    return {et: (torch.tensor(k, dtype=torch.long), torch.tensor(c, dtype=torch.long)) for et, (k, c) in per.items()}


def _swap_split(cl, ncols):
    """{base etype: [(keys, cs, kind)]}: a plain edge is one correction (kind 0); a swap "sw:<et>" becomes its edge
    at v_old (kind 1) and the same edge at v_new (kind 2). ncols[et]: the key width of the plain etype."""
    out = {}
    for et, (K, cs) in cl.items():
        if et.startswith("sw:"):
            b = et[3:]
            assert K.shape[1] == ncols[b] + 1, (et, K.shape)
            Kn = K[:, :-1].clone()
            out.setdefault(b, []).append((K[:, :-1], cs, 1))
            out[b].append((Kn, cs, 2, K[:, -1]))
        else:
            assert K.shape[1] == ncols[et], (et, K.shape)
            out.setdefault(et, []).append((K, cs, 0))
    return out


def _swap_coefs(c, kind, partner):
    """Correction weights (subtracted from the target logit): plain c; swap v_old c_old - c_new, v_new c_new -
    c_old. partner[i] = index of the other half of a swap (-1 for plain)."""
    w = c.clone()
    sw = partner >= 0
    w[sw] = c[sw] - c[partner[sw]]
    return w


class _LogitEdges(Edges):
    """Shared evaluation: one forward per input, then base logits + per-cut-set corrections. Subclasses give the
    tokenization, the plan (per correction: cut set, target token, weight, source description), the forward that
    records what the plan reads, and the per-position source signal."""

    row_budget = 1 << 16          # tokens per forward
    logit_budget = 1 << 28        # floats of [cut sets x positions x vocabulary] logits at once

    def _enc(self, prompt):
        raise NotImplementedError

    def _ft(self, it):
        raise NotImplementedError

    def _ans(self, prompt, c):
        raise NotImplementedError

    def _plan(self, cutsets):
        raise NotImplementedError

    def _base(self, x, plan):
        """Forward of x [B, T] (no cut), recording what the plan reads; returns a state."""
        raise NotImplementedError

    def _logits(self, st, qrow, qpos, ids):
        raise NotImplementedError

    def _signal(self, st, plan, qrow, qpos):
        """[E, Q]: correction e's amount at position q (subtracted from logit plan["tok"][e])."""
        raise NotImplementedError

    # ------------------------------------------------------------ inputs
    def _batch(self, seqs):
        T = _pad8(max(len(s) for s in seqs))
        x = torch.full((len(seqs), T), EOT, dtype=torch.long)
        for i, s in enumerate(seqs):
            x[i, :len(s)] = torch.tensor(s)
        return x.to(DEV)

    def _cand_cols(self, items):
        fts = [self._ft(it) for it in items]
        ids = sorted({t for f, _ in fts for t in f})
        col = {t: j for j, t in enumerate(ids)}
        mask = torch.zeros(len(items), len(ids), dtype=torch.bool)
        ia = torch.zeros(len(items), dtype=torch.long)
        for k, (f, a) in enumerate(fts):
            mask[k, [col[t] for t in f]] = True
            ia[k] = col[f[a]]
        return torch.tensor(ids, device=DEV), mask.to(DEV), ia.to(DEV)

    def target_token(self, et, keys):
        """[n] the output token each edge ends at (for a swap: v_old)."""
        raise NotImplementedError

    # ------------------------------------------------------------ the core
    def _eval(self, x, plan, qrow, qpos, ids, consume):
        """For chunks of cut sets: consume(s0, L) with L [Sc, Q, C] = the logits at (qrow, qpos), vocabulary ids
        (None = all), under cut sets s0 .. s0 + Sc - 1."""
        st = self._base(x, plan)
        base = self._logits(st, qrow, qpos, ids)
        Q, C = base.shape
        S = plan["S"]
        Sc = max(1, min(S, self.logit_budget // max(1, Q * C)))
        if plan["n"]:
            f = plan["f"]
            vals = self._signal(st, plan, qrow, qpos) * f["w"][:, None]               # [E, Q]
            if ids is None:
                col = f["tok"]
            else:
                cm = torch.full((self.V,), -1, dtype=torch.long, device=DEV)
                cm[ids] = torch.arange(ids.numel(), device=DEV)
                col = cm[f["tok"]]
            ar = torch.arange(Q, device=DEV)
        for s0 in range(0, S, Sc):
            n_ = min(Sc, S - s0)
            L = base.unsqueeze(0).repeat(n_, 1, 1)
            if plan["n"]:
                m = (f["cs"] >= s0) & (f["cs"] < s0 + n_) & (col >= 0)
                if m.any():
                    L.index_put_(((f["cs"][m] - s0)[:, None], ar[None, :], col[m][:, None]), -vals[m],
                                 accumulate=True)
            consume(s0, L)

    def _row_chunks(self, lens):
        """Row ranges with at most row_budget tokens each (rows sorted by length by the caller)."""
        out, r0 = [], 0
        while r0 < len(lens):
            r1, mx = r0 + 1, lens[r0]
            while r1 < len(lens) and (r1 + 1 - r0) * _pad8(max(mx, lens[r1])) <= self.row_budget:
                mx = max(mx, lens[r1])
                r1 += 1
            out.append((r0, r1))
            r0 = r1
        return out

    # ------------------------------------------------------------ evaluation
    @torch.no_grad()
    def first_token_p(self, items, cutsets):
        S, n = len(cutsets), len(items)
        plan = self._plan(cutsets)
        pres = [self._enc(it["prompt"]) for it in items]
        ids, mask, ia = self._cand_cols(items)
        out = torch.empty(S, n, device=DEV)
        for r0, r1 in self._row_chunks([len(p) for p in pres]):
            x = self._batch(pres[r0:r1])
            last = torch.tensor([len(p) - 1 for p in pres[r0:r1]], device=DEV)
            ar = torch.arange(r1 - r0, device=DEV)

            def consume(s0, L):
                z = L.masked_fill(~mask[r0:r1][None], -float("inf"))
                out[s0:s0 + len(L), r0:r1] = z.softmax(-1).gather(-1, ia[r0:r1][None, :, None].expand(len(L), -1, 1))[..., 0]
            self._eval(x, plan, ar, last, ids, consume)
        return out.double().cpu().numpy()

    def _score_jobs(self, items):
        """Per item: prompt ids, first-token id per candidate, and the extra sequences of multi-token candidates:
        [(seq ids, [(cand j, position, token)])]."""
        out = []
        for it in items:
            pre = self._enc(it["prompt"])
            first, need = [], {}
            for j, c in enumerate(it["cands"]):
                p, a = self._ans(it["prompt"], c)
                assert p == pre
                first.append(a[0])
                if len(a) > 1:
                    need[j] = tuple(a)
            seqs = []
            for pref in sorted({a[:-1] for a in need.values()}, key=len, reverse=True):
                if not any(s[:len(pref)] == pref for s in seqs):
                    seqs.append(pref)
            ent = [[] for _ in seqs]
            for j, a in need.items():
                si = next(i for i, s in enumerate(seqs) if s[:len(a) - 1] == a[:-1])
                for m in range(1, len(a)):
                    ent[si].append((j, len(pre) - 1 + m, a[m]))
            out.append((pre, first, [(pre + list(s), e) for s, e in zip(seqs, ent)]))
        return out

    @torch.no_grad()
    def score(self, items, cutsets):
        """(pn [S, n], ok [S, n]): whole-answer multiple choice (models.py score) under every cut set."""
        S, n = len(cutsets), len(items)
        plan = self._plan(cutsets)
        jobs = self._score_jobs(items)
        C = max(len(it["cands"]) for it in items)
        tot = torch.zeros(S, n, C, device=DEV, dtype=torch.float64)
        # 1. prompts: every candidate's first token
        fid = torch.zeros(n, C, dtype=torch.long)
        for k, j in enumerate(jobs):
            fid[k, :len(j[1])] = torch.tensor(j[1])
        fid = fid.to(DEV)
        for r0, r1 in self._row_chunks([len(j[0]) for j in jobs]):
            x = self._batch([j[0] for j in jobs[r0:r1]])
            last = torch.tensor([len(j[0]) - 1 for j in jobs[r0:r1]], device=DEV)

            def consume(s0, L):
                lp = L.log_softmax(-1).gather(-1, fid[r0:r1][None].expand(len(L), -1, -1))
                tot[s0:s0 + len(L), r0:r1] += lp.double()
            self._eval(x, plan, torch.arange(r1 - r0, device=DEV), last, None, consume)
        # 2. the extra sequences of the multi-token candidates, sorted by length
        ex = sorted([(k, s, e) for k, j in enumerate(jobs) for s, e in j[2]], key=lambda t: len(t[1]))
        for r0, r1 in self._row_chunks([len(s) for _, s, _ in ex]):
            ch = ex[r0:r1]
            x = self._batch([s for _, s, _ in ch])
            T = x.shape[1]
            ent = [(i, k, j, p, t) for i, (k, _, e) in enumerate(ch) for j, p, t in e]
            row = torch.tensor([e[0] for e in ent], device=DEV)
            key = row * T + torch.tensor([e[3] for e in ent], device=DEV)
            uq, inv = torch.unique(key, return_inverse=True)
            flat = torch.tensor([e[1] * C + e[2] for e in ent], device=DEV)
            tok = torch.tensor([e[4] for e in ent], device=DEV)

            def consume(s0, L):
                lp = L.log_softmax(-1)[:, inv, tok].double()                               # [Sc, entries]
                for i in range(len(L)):
                    tot[s0 + i].view(-1).index_add_(0, flat, lp[i])
            self._eval(x, plan, uq // T, uq % T, None, consume)
        tot = tot.cpu().numpy()
        pn, ok = np.zeros((S, n)), np.zeros((S, n), dtype=bool)
        for si in range(S):
            sc = {(k, c): tot[si, k, j] for k, it in enumerate(items) for j, c in enumerate(it["cands"])}
            pn[si], ok[si] = _mc(items, sc)
        return pn, ok

    @torch.no_grad()
    def token_loss(self, seqs, masks, cutsets):
        S = len(cutsets)
        plan = self._plan(cutsets)
        tot = torch.zeros(S, dtype=torch.float64, device=DEV)
        cnt = 0
        for r0, r1 in self._row_chunks([len(s) for s in seqs]):
            x = self._batch(seqs[r0:r1])
            Mk = torch.zeros(x.shape, dtype=torch.bool)
            for i, m in enumerate(masks[r0:r1]):
                Mk[i, :len(m)] = torch.tensor(m, dtype=torch.bool)
            Mk[:, 0] = False
            qrow, qt = Mk.to(DEV).nonzero(as_tuple=True)
            cnt += qrow.numel()
            y = x[qrow, qt]

            def consume(s0, L):
                ce = torch.logsumexp(L, -1) - L.gather(-1, y[None, :, None].expand(len(L), -1, 1))[..., 0]
                tot[s0:s0 + len(L)] += ce.double().sum(1)
            self._eval(x, plan, qrow, qt - 1, None, consume)
        return (tot / cnt).cpu().numpy()

    # ------------------------------------------------------------ attribution plumbing
    def _loss_grad(self, groups):
        """One forward over every group's items; the closed-form gradient of the per-group first-token CE (summed
        over the group's items / its size) at the last positions: G [B, C] over candidate columns ids."""
        items = [it for g in groups for it in g]
        gid = torch.tensor([i for i, g in enumerate(groups) for _ in g], device=DEV)
        wrow = torch.tensor([1.0 / len(g) for g in groups for _ in g], device=DEV)
        pres = [self._enc(it["prompt"]) for it in items]
        x = self._batch(pres)
        last = torch.tensor([len(p) - 1 for p in pres], device=DEV)
        ids, mask, ia = self._cand_cols(items)
        return x, last, ids, mask, ia, gid, wrow

    @staticmethod
    def _G(z, mask, ia, wrow):
        p = z.masked_fill(~mask, -float("inf")).softmax(1)
        return (p - F.one_hot(ia, p.shape[1]).float()) * wrow[:, None]

    @staticmethod
    def _gsum(Frows, gid, G):
        """[E, B] per-row sums -> [E, G] per-group sums."""
        Ind = torch.zeros(G, gid.numel(), device=DEV)
        Ind[gid, torch.arange(gid.numel(), device=DEV)] = 1.0
        return Frows @ Ind.T

    def attribute(self, items, keys=None, pool=2000):
        return self.attribute_groups([items], keys, pool)[0]


# =====================================================================================================================
# GPT-2 small
# =====================================================================================================================

class Gpt2Edges(_LogitEdges):
    kind = "gpt2"
    NCOL = {"tl": 2, "nl": 3, "hd": 6}

    def __init__(self, m):
        super().__init__(m)
        tr = m.model.transformer
        self.L, self.H, self.D, self.dh = len(tr.h), 12, 768, 64
        self.eps = tr.h[0].ln_1.eps
        self.wte, self.wpe = tr.wte.weight, tr.wpe.weight
        self.V = self.wte.shape[0]
        self.blocks = tr.h
        self.gf, self.bf = tr.ln_f.weight, tr.ln_f.bias
        with torch.no_grad():
            self.Wp = torch.stack([b.mlp.c_proj.weight for b in tr.h])                                      # [L,3072,768]
            self.g1 = torch.stack([b.ln_1.weight for b in tr.h])
            self.WV = torch.stack([b.attn.c_attn.weight[:, 1536:] for b in tr.h])                           # [L,768,768]
            self.WO = torch.stack([b.attn.c_proj.weight for b in tr.h])                                     # [L,768,768]

    # ------------------------------------------------------------ tokenization (models.DenseModel's, cached)
    def _enc(self, prompt):
        return self.m.enc(prompt)

    def _ft(self, it):
        return self.m._ft(it)

    def _ans(self, prompt, c):
        return self.m.answer_ids(prompt, c)

    def target_token(self, et, keys):
        k = keys.long()
        return k[:, self.NCOL[et.removeprefix("sw:")] - 1]

    def describe(self, et, key):
        k = [int(x) for x in key]
        d = lambda t: repr(ENC.decode([t]))
        if et.startswith("sw:"):
            return f"{self.describe(et[3:], k[:-1])} SWAPPED with {d(k[-1])}"
        if et == "tl":
            return f"token {d(k[0])} -> logit {d(k[1])}"
        if et == "nl":
            return f"L{k[0]} neuron {k[1]} -> logit {d(k[2])}"
        src = f"token {d(k[1])}" if k[0] == 0 else f"L{k[1]} neuron {k[2]}"
        return f"{src} -> L{k[3]} head {k[4]} -> logit {d(k[5])}"

    def _weffF(self, v):
        """[n, 768] centered(gamma_f * wte[v])."""
        return _center(self.gf[None] * self.wte[v], 1)

    # ------------------------------------------------------------ plans
    @torch.no_grad()
    def _fields(self, cl):
        """Per correction: cs, sk (0 token / 1 neuron), st, sl, sn, lh (-1 direct), hh, tok, w (coefficient, swaps
        combined); in the order of cl's etypes, plain edges first within an etype."""
        parts = []
        for et, lst in _swap_split(cl, self.NCOL).items():
            for item in lst:
                K, cs, kind = item[0], item[1], item[2]
                n = len(K)
                m1 = torch.full((n,), -1, dtype=torch.long)
                if et == "tl":
                    f = (torch.zeros(n, dtype=torch.long), K[:, 0], m1, m1, m1, m1, K[:, 1])
                elif et == "nl":
                    f = (torch.ones(n, dtype=torch.long), m1, K[:, 0], K[:, 1], m1, m1, K[:, 2])
                elif et == "hd":
                    sk = K[:, 0]
                    assert bool(((sk == 0) | (K[:, 1] < K[:, 3])).all()), "hd source must precede the head's layer"
                    f = (sk, torch.where(sk == 0, K[:, 1], -1), torch.where(sk == 1, K[:, 1], -1),
                         torch.where(sk == 1, K[:, 2], -1), K[:, 3], K[:, 4], K[:, 5])
                else:
                    raise KeyError(et)
                if kind == 2:
                    f = f[:-1] + (item[3],)
                parts.append((cs,) + f + (torch.full((n,), kind),))
        names = ("cs", "sk", "st", "sl", "sn", "lh", "hh", "tok", "kind")
        f = {k: torch.cat([p[i] for p in parts]).to(DEV) for i, k in enumerate(names)}
        # a swap's halves: kind 1 entries and kind 2 entries appear as consecutive blocks of equal length
        partner = torch.full_like(f["cs"], -1)
        o = 0
        idx = []
        for p in parts:
            idx.append((o, len(p[0]), int(p[-1][0]) if len(p[0]) else 0))
            o += len(p[0])
        for a, b in zip(idx, idx[1:]):
            if a[2] == 1 and b[2] == 2:
                partner[a[0]:a[0] + a[1]] = torch.arange(b[0], b[0] + b[1], device=DEV)
                partner[b[0]:b[0] + b[1]] = torch.arange(a[0], a[0] + a[1], device=DEV)
        f["w"] = _swap_coefs(self._coef(f), f["kind"], partner)
        return f

    def _coef(self, f):
        cl0 = lambda t: t.clamp(min=0)
        u = torch.where((f["sk"] == 0)[:, None], self.wte[cl0(f["st"])], self.Wp[cl0(f["sl"]), cl0(f["sn"])])
        weff = self._weffF(f["tok"])
        coef = (u * weff).sum(1)
        hd = (f["lh"] >= 0).nonzero()[:, 0]
        if hd.numel():
            lh, hh = f["lh"][hd], f["hh"][hd]
            for key in (lh * 16 + hh).unique().tolist():
                L_, h_ = divmod(key, 16)
                e = hd[(lh == L_) & (hh == h_)]
                uc = _center(u[e], 1) * self.g1[L_]
                zv = (uc @ self.WV[L_][:, h_ * 64:(h_ + 1) * 64]) @ self.WO[L_][h_ * 64:(h_ + 1) * 64]
                coef[e] = (zv * weff[e]).sum(1)
        return coef

    def _plan(self, cutsets):
        cl = _cut_lists(cutsets)
        if not cl:
            return dict(n=0, S=len(cutsets))
        f = self._fields(cl)
        need_n = sorted({(int(a), int(b)) for a, b in zip(f["sl"].tolist(), f["sn"].tolist()) if a >= 0})
        need_h = sorted({(int(a), int(b)) for a, b in zip(f["lh"].tolist(), f["hh"].tolist()) if a >= 0})
        return dict(n=len(f["cs"]), S=len(cutsets), f=f, need_n=need_n, need_h=need_h)

    # ------------------------------------------------------------ the forward
    def _ln(self, h, g, b):
        mu = h.mean(-1, keepdim=True)
        sig = ((h - mu).pow(2).mean(-1, keepdim=True) + self.eps).sqrt()
        return (h - mu) / sig * g + b, sig[..., 0]

    def _base(self, x, plan, full=False):
        """GPT-2's forward on x (no cut). Records the final norm's output and scale, and the neuron columns /
        attention rows / ln_1 scales the plan's sources read (full: every layer's neurons, attention and scales)."""
        B, T = x.shape
        H, dh = self.H, self.dh
        need_n = set(plan.get("need_n", [])) if plan else set()
        need_h = set(plan.get("need_h", [])) if plan else set()
        st = dict(x=x, a={}, A={}, sig1={})
        causal = torch.ones(T, T, dtype=torch.bool, device=DEV).tril()
        h = self.wte[x] + self.wpe[:T]
        for l, b in enumerate(self.blocks):
            z1, sig1 = self._ln(h, b.ln_1.weight, b.ln_1.bias)
            qkv = z1 @ b.attn.c_attn.weight + b.attn.c_attn.bias
            q, k, v = (t.view(B, T, H, dh).transpose(1, 2) for t in qkv.split(self.D, 2))
            heads = list(range(H)) if full else [hh for (lh, hh) in need_h if lh == l]
            if heads:
                hs = torch.tensor(heads, device=DEV)
                s = (q[:, hs] @ k[:, hs].transpose(-1, -2)) / math.sqrt(dh)
                A = s.masked_fill(~causal, -float("inf")).softmax(-1)
                for j, hh in enumerate(heads):
                    st["A"][(l, hh)] = A[:, j]
                st["sig1"][l] = sig1
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, self.D)
            h = h + y @ b.attn.c_proj.weight + b.attn.c_proj.bias
            z2, _ = self._ln(h, b.ln_2.weight, b.ln_2.bias)
            a = F.gelu(z2 @ b.mlp.c_fc.weight + b.mlp.c_fc.bias, approximate="tanh")
            if full:
                st["a"][l] = a
            else:
                for (ll, n) in need_n:
                    if ll == l:
                        st["a"][(l, n)] = a[:, :, n]
            h = h + a @ b.mlp.c_proj.weight + b.mlp.c_proj.bias
        st["zf"], st["sigf"] = self._ln(h, self.gf, self.bf)
        return st

    def _logits(self, st, qrow, qpos, ids):
        Wout = self.wte if ids is None else self.wte[ids]
        return st["zf"][qrow, qpos] @ Wout.T

    def _src(self, st, f, e):
        """[len(e), B, T] the source value of corrections e at every position (token indicator or a_n)."""
        x = st["x"]
        out = torch.empty(len(e), *x.shape, device=DEV)
        tokm = f["sk"][e] == 0
        if tokm.any():
            out[tokm] = (x[None] == f["st"][e][tokm][:, None, None]).float()
        for j in (~tokm).nonzero()[:, 0].tolist():
            out[j] = st["a"][(int(f["sl"][e][j]), int(f["sn"][e][j]))]
        return out

    def _signal(self, st, plan, qrow, qpos):
        f = plan["f"]
        E = len(f["cs"])
        sig = torch.empty(E, qrow.numel(), device=DEV)
        sigf = st["sigf"][qrow, qpos]
        direct = (f["lh"] < 0).nonzero()[:, 0]
        for c0 in range(0, direct.numel(), 1024):
            e = direct[c0:c0 + 1024]
            sig[e] = self._src(st, f, e)[:, qrow, qpos] / sigf
        hd = (f["lh"] >= 0).nonzero()[:, 0]
        if hd.numel():
            g = f["lh"][hd] * 16 + f["hh"][hd]
            for key in g.unique().tolist():
                lh, hh = divmod(key, 16)
                eg = hd[g == key]
                Aq = st["A"][(lh, hh)][qrow, qpos]                                             # [Q, T]
                ch = max(1, (1 << 26) // (qrow.numel() * Aq.shape[1]))
                for c0 in range(0, eg.numel(), ch):
                    e = eg[c0:c0 + ch]
                    Sp = self._src(st, f, e) / st["sig1"][lh][None]                           # [e, B, T]
                    sig[e] = (Sp[:, qrow] * Aq[None]).sum(-1) / sigf
        return sig

    # ------------------------------------------------------------ attribution
    @torch.no_grad()
    def attribute_groups(self, groups, keys=None, pool=2000):
        """{etype: (keys, scores)} per group (see Edges), from one forward over every group's items."""
        x, last, ids, mask, ia, gid, wrow = self._loss_grad(groups)
        B, T = x.shape
        ar = torch.arange(B, device=DEV)
        st = self._base(x, None, full=True)
        Gl = self._G(self._logits(st, ar, last, ids), mask, ia, wrow)                          # [B, C]
        Mf = Gl / st["sigf"][ar, last][:, None]                                                # dL/dlogit / sigma_f
        WeffF = self._weffF(ids).T                                                             # [768, C]
        C = ids.numel()
        G_n = len(groups)
        if keys is not None:
            return self._attr_keys(keys, st, x, last, ids, Mf, gid, G_n)
        assert G_n == 1
        out = {}
        # tl: the token at each last position
        xl = x[ar, last]
        tok_u = xl.unique()
        tid = torch.searchsorted(tok_u, xl)
        Mtok = torch.zeros(tok_u.numel(), C, device=DEV).index_add_(0, tid, Mf)
        top = _Top(pool, 2)
        top.add(-(self.wte[tok_u] @ WeffF) * Mtok, lambda i: torch.stack([tok_u[i // C], ids[i % C]], 1))
        out["tl"] = top.result()
        # nl
        top = _Top(pool, 3)
        for l in range(self.L):
            s = -(self.Wp[l] @ WeffF) * (st["a"][l][ar, last].T @ Mf)
            top.add(s, lambda i, l=l: torch.stack([torch.full_like(i, l), i // C, ids[i % C]], 1))
        out["nl"] = top.result()
        # hd: every (source, head, candidate)
        top = _Top(pool, 6)
        H = self.H
        valid = torch.arange(T, device=DEV)[None] <= last[:, None]
        tok_all = x[valid].unique()
        OH = torch.zeros(B, T, tok_all.numel(), device=DEV)
        OH[valid] = F.one_hot(torch.searchsorted(tok_all, x[valid]), tok_all.numel()).float()
        for lh in range(self.L):
            Al = torch.stack([st["A"][(lh, hh)][ar, last] for hh in range(H)], 1)              # [B, H, T]
            OT = self.WO[lh].view(H, 64, 768) @ WeffF                                           # [H, 64, C]
            sig1 = st["sig1"][lh]
            for sk, sl, U, Sv in [(0, -1, self.wte[tok_all], OH)] + \
                    [(1, l, self.Wp[l], st["a"][l]) for l in range(lh)]:
                ns = U.shape[0]
                SV = ((_center(U, 1) * self.g1[lh]) @ self.WV[lh]).view(ns, H, 64).transpose(0, 1)   # [H, ns, 64]
                Y = Al @ (Sv / sig1[..., None])                                                 # [B, H, ns]
                s = -torch.bmm(SV, OT) * torch.einsum("bhn,bc->hnc", Y, Mf)

                def keyfn(i, sk=sk, sl=sl, ns=ns, lh=lh):
                    hh, rem = i // (ns * C), i % (ns * C)
                    js, jc = rem // C, rem % C
                    f1 = lambda v: torch.full_like(i, v)
                    sa, sb = (tok_all[js], f1(-1)) if sk == 0 else (f1(sl), js)
                    return torch.stack([f1(sk), sa, sb, f1(lh), hh, ids[jc]], 1)
                top.add(s, keyfn)
        out["hd"] = top.result()
        return [out]

    def _attr_keys(self, keys, st, x, last, ids, Mf, gid, G_n):
        B, T = x.shape
        ar = torch.arange(B, device=DEV)
        res = [dict() for _ in range(G_n)]
        cl = {}
        for et, K in keys.items():
            if et.startswith("sw:") or not len(K):          # swaps take the deletion scores (the driver's)
                for gi in range(G_n):
                    res[gi][et] = (K.cpu(), torch.zeros(len(K)))
            else:
                cl[et] = (K.long(), torch.zeros(len(K), dtype=torch.long))
        if not cl:
            return res
        f = self._fields(cl)
        cm = torch.full((self.V,), -1, dtype=torch.long, device=DEV)
        cm[ids] = torch.arange(ids.numel(), device=DEV)
        col = cm[f["tok"]]
        Mt = Mf[:, col.clamp(min=0)].T * (col >= 0).float()[:, None]                       # [E, B]
        E = len(f["cs"])
        Y = torch.empty(E, B, device=DEV)
        a_st = torch.stack([st["a"][l] for l in range(self.L)])                             # [L, B, T, 3072]
        A_st = torch.stack([torch.stack([st["A"][(l, h)][ar, last] for h in range(self.H)])
                            for l in range(self.L)])                                         # [L, H, B, T]
        s1_st = torch.stack([st["sig1"][l] for l in range(self.L)])                         # [L, B, T]
        cl0 = lambda t: t.clamp(min=0)
        for c0 in range(0, E, 1024):
            e = torch.arange(c0, min(E, c0 + 1024), device=DEV)
            tokm = (f["sk"][e] == 0)[:, None, None]
            src = torch.where(tokm, (x[None] == f["st"][e][:, None, None]).float(),
                              a_st[cl0(f["sl"][e]), :, :, cl0(f["sn"][e])])                  # [e, B, T]
            lh, hh = cl0(f["lh"][e]), cl0(f["hh"][e])
            Yh = (A_st[lh, hh] * src / s1_st[lh]).sum(-1)
            Y[e] = torch.where((f["lh"][e] < 0)[:, None], src[:, ar, last], Yh)
        sc = -f["w"][:, None] * self._gsum(Y * Mt, gid, G_n)
        o = 0
        for et, (K, _) in cl.items():
            for gi in range(G_n):
                res[gi][et] = (K.cpu(), sc[o:o + len(K), gi].cpu())
            o += len(K)
        return res


# =====================================================================================================================
# the weight-sparse model
# =====================================================================================================================

class WsparseEdges(_LogitEdges):
    kind = "wsparse"

    def __init__(self, m):
        super().__init__(m)
        net = m.model.net
        self.net, self.c = net, net.c
        self.plist = [("lm_head.weight", net.lm_head.weight), ("bigram_table", net.bigram_table)]
        self.P_LM, self.P_BG = 0, 1
        self.V = self.c.vocab_size
        self.d = net.lm_head.weight.shape[1]

    def _enc(self, prompt):
        return [EOT] + ENC.encode_ordinary(prompt)

    def _ft(self, it):
        return SeamModel._first_tokens(it)

    def _ans(self, prompt, c):
        return self._enc(prompt), ENC.encode_ordinary(" " + c)

    def target_token(self, et, keys):
        k = keys.long()
        return k[:, 1] // self.d if et.removeprefix("sw:") == "lm_head" else k[:, 1] % self.V

    def describe(self, et, key):
        if et.startswith("sw:"):
            return f"{self.describe(et[3:], key[:2])} SWAPPED with {ENC.decode([int(key[2])])!r}"
        p, fl = int(key[0]), int(key[1])
        if p == self.P_LM:
            return f"channel {fl % self.d} -> logit {ENC.decode([fl // self.d])!r}"
        return f"bigram row {fl // self.V} -> logit {ENC.decode([fl % self.V])!r}"

    def _plan(self, cutsets):
        """Per correction: cs, kind (0 lm_head / 1 bigram), i (channel j / bigram row r), tok (logit v), w (the
        stored value; swaps: w_old - w_new at v_old, w_new - w_old at v_new)."""
        cl = _cut_lists(cutsets)
        S = len(cutsets)
        if not cl:
            return dict(n=0, S=S)
        parts = []
        for et, (K, cs) in cl.items():
            b = et.removeprefix("sw:")
            p = {"lm_head": self.P_LM, "bigram": self.P_BG}[b]
            assert bool((K[:, 0] == p).all()) and K.shape[1] == (3 if et.startswith("sw:") else 2), (et, K[:1])
            P = self.plist[p][1].detach().reshape(-1)
            fl = K[:, 1].to(DEV)
            if p == self.P_LM:
                i, v, fl2 = fl % self.d, fl // self.d, None
            else:
                i, v = fl // self.V, fl % self.V
            w = P[fl].float()
            kind = torch.full_like(fl, p)
            if et.startswith("sw:"):
                vn = K[:, 2].to(DEV)
                fl2 = vn * self.d + i if p == self.P_LM else i * self.V + vn
                w2 = P[fl2].float()
                parts += [(cs.to(DEV), kind, i, v, w - w2), (cs.to(DEV), kind, i, vn, w2 - w)]
            else:
                parts.append((cs.to(DEV), kind, i, v, w))
        f = {k: torch.cat([q[j] for q in parts]) for j, k in enumerate(("cs", "kind", "i", "tok", "w"))}
        return dict(n=len(f["cs"]), S=S, f=f)

    def _base(self, x, plan):
        """The model's own trunk (WSGPT.forward up to the final norm)."""
        net = self.net
        tr = net.transformer
        B, T = x.shape
        h = tr.wte(x)
        p = tr.wpe.weight[:T].unsqueeze(0).expand(B, T, -1)
        for blk in tr.h:
            h = blk(h, p)
        return dict(x=x, hf=tr.ln_f(h), brow=net.bigram_row[x])

    def _logits(self, st, qrow, qpos, ids):
        net = self.net
        Wl = net.lm_head.weight if ids is None else net.lm_head.weight[ids]
        bq = st["brow"][qrow, qpos]
        bg = net.bigram_table[bq] if ids is None else net.bigram_table[bq][:, ids]
        return st["hf"][qrow, qpos] @ Wl.T + bg

    def _signal(self, st, plan, qrow, qpos):
        f = plan["f"]
        hq, bq = st["hf"][qrow, qpos], st["brow"][qrow, qpos]                                 # [Q, d], [Q]
        lm = f["kind"] == self.P_LM
        return torch.where(lm[:, None], hq.T[f["i"].clamp(max=self.d - 1)],
                           (bq[None] == f["i"][:, None]).float())

    @torch.no_grad()
    def attribute_groups(self, groups, keys=None, pool=2000):
        x, last, ids, mask, ia, gid, wrow = self._loss_grad(groups)
        B = x.shape[0]
        ar = torch.arange(B, device=DEV)
        st = self._base(x, None)
        G = self._G(self._logits(st, ar, last, ids), mask, ia, wrow)                        # [B, C]
        hq, bq = st["hf"][ar, last], st["brow"][ar, last]
        Wl, Tb = self.net.lm_head.weight, self.net.bigram_table
        C, G_n = ids.numel(), len(groups)
        if keys is None:
            assert G_n == 1
            out = {}
            top = _Top(pool, 2)
            Wc = Wl[ids]                                                                         # [C, d]
            s = (-(Wc * (G.T @ hq))).masked_fill(Wc == 0, -float("inf"))
            top.add(s, lambda i: torch.stack([torch.full_like(i, self.P_LM), ids[i // self.d] * self.d + i % self.d], 1))
            out["lm_head"] = top.result()
            top = _Top(pool, 2)
            Tc = Tb[:, ids]                                                                      # [R, C]
            g = torch.zeros_like(Tc).index_add_(0, bq, G)
            s = (-(Tc * g)).masked_fill(Tc == 0, -float("inf"))
            top.add(s, lambda i: torch.stack([torch.full_like(i, self.P_BG), (i // C) * self.V + ids[i % C]], 1))
            out["bigram"] = top.result()
            return [out]
        res = [dict() for _ in range(G_n)]
        cm = torch.full((self.V,), -1, dtype=torch.long, device=DEV)
        cm[ids] = torch.arange(C, device=DEV)
        for et, K in keys.items():
            if et.startswith("sw:") or not len(K):
                for gi in range(G_n):
                    res[gi][et] = (K.cpu(), torch.zeros(len(K)))
                continue
            f = self._plan([[(et, tuple(k)) for k in K.tolist()]])["f"]
            col = cm[f["tok"]]
            Gk = G[:, col.clamp(min=0)].T * (col >= 0).float()[:, None]                        # [E, B]
            sgl = torch.where((f["kind"] == self.P_LM)[:, None], hq.T[f["i"].clamp(max=self.d - 1)],
                              (bq[None] == f["i"][:, None]).float())                            # [E, B]
            sc = -f["w"][:, None] * self._gsum(sgl * Gk, gid, G_n)
            for gi in range(G_n):
                res[gi][et] = (K.cpu(), sc[:, gi].cpu())
        return res
