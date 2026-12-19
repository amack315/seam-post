"""SEAM's readout edges (edges_common.Edges), cut or swapped per batch row.

NODES. SEAM's final stream is a list of (feature id, value) pairs per position: core features (ids < m_core) and
attention features (packed id m_core + h * m_head + i = core feature i as retrieved by head h; seam/heads.py). The
readout maps it to the logits linearly:

    logit_v = sum_f c(f -> v),   c(f -> v) = (x_hat_f + dep_f) K^-1/2 <sign_f, w_u[v]> + copy(f -> v)

where x_hat_f is f's RMS-normalised value in the final stream (with final_gain; zero where f is absent), dep_f the
sum of the values f deposited at that position when merges evicted it (all merge sites; seam/kernels/evict_dense.py),
sign_f f's +-1 row of the readout's hash table, w_u the unembedding, and copy(f -> v) = beta_h |x_hat_f| when f is
head h's copy of the core feature that is token v's own embedding event (the copy readout), else 0.

ETYPES (key = tuple of ints).
  ro    (f, v)                readout edge from feature f to logit v. Cut = c(f -> v) removed from logit v at every
                              position of the row where f is present.
  sw:ro (f, v_old, v_new)     swap of f's readout entries at v_old and v_new: wherever f is present, its whole term
                              for v_old goes to v_new and vice versa,
                                  logit[v_old] += c(f -> v_new) - c(f -> v_old)
                                  logit[v_new] += c(f -> v_old) - c(f -> v_new).
Both are applied the same way: the forward runs unchanged, and the logits of row r are corrected afterwards for the
edges of row r's cut set, from the final stream and the deposits captured during that forward. The correction is
exact up to the logits' bf16 rounding (they are corrected in fp32 after the model rounds them). A cut set may hold any
mix of ro and sw:ro edges; every row of a batch may carry its own, so one forward evaluates many cut sets.

ATTRIBUTION (Edges.attribute, for ro). The loss is the first-token multiple-choice cross-entropy of models.py
(the right answer's first token against the candidates' first tokens, at the prompt's last position, summed over
items / n). Its gradient at the candidates' logits is closed form, (softmax - one-hot) / n, so one forward without
autograd gives every score:
    score(f, v) = -c(f -> v) dL/dlogit_v     at the answer position,
for every f present there (stream or deposit) and v a candidate's first token. Positive = cutting the edge raises
the loss.

MEASURED (one H200, the 2.43B checkpoint at step 38146, tests/test_edges_seam.py; a SEAM forward is not bitwise
reproducible run to run: two runs differ by up to one bf16 step of a logit, 0.125 at |logit| ~ 29):
  no cuts                    first_token_p == models.SeamModel exactly; score: max |p_norm| diff 5e-4, same argmax;
                             control text loss 3.56173 vs 3.56178.
  ro cut, all edges of f     vs the model's own readout with f's value, deposits and copy vote removed: max |dlogit|
                             0.26 (two bf16 steps) against an effect of 3.4.
  ro cut, all edges into v   |logit v| 28.9 -> 0.06.
  sw:ro vs its formula       (built from ro cuts) max |dlogit| over the full vocab 1.9e-6, effect 1.54; one swap per
                             row of a batch == each alone (0.0); prompts where f is absent: 0.125 = the rerun spread.
  attribution                Pearson r 0.84 and sign agreement 50/50 against the measured single-cut CE change (top
                             30 of France's pool + 20 spread over the rest).
  timings (warm)             attribute 3 prompts 0.016 s, 78 prompts 0.064 s; first_token_p 257 single-swap cut
                             sets x 28 prompts 1.56 s; token_loss 16 cut sets x 4 x 1,024 tokens 0.60 s; score 15
                             nested cut sets x 100 prompts x 71 candidates 9.96 s. Each new input shape compiles
                             SEAM's attention stages once per process (30-55 s).
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from countries import ENC, EOT  # noqa: E402
from edges_common import Edges  # noqa: E402
from models import ROW_BUCKETS, SeamModel, _mc, padded_len  # noqa: E402

TOK_BUDGET = 32768          # tokens per forward (rows x padded length); fits with room on one H200


class _State:
    """The readout hooks' shared state (one model per process)."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.pos = None         # [B, P] readout positions, or None = every position
        self.cap = False        # capture the final stream and the deposits
        self.final = None       # (idx, val) of the final stream at the readout positions
        self.dep = None         # (ids, values) of the eviction deposits at the readout positions


_S = _State()
_INSTALLED = {}


def _install(model):
    """Wrap the model's readout (instance attributes; idempotent): logits at chosen positions only, and capture of
    the final stream and the deposits that feed it."""
    if _INSTALLED.get("model") is model:
        return
    orig_un = type(model)._unembed.__get__(model)
    orig_ev = type(model)._fused_evict_densify.__get__(model)

    def _gpos(t):
        P = _S.pos
        return t.gather(1, P[..., None].expand(-1, -1, t.shape[-1]))

    def _unembed(idx, val, sl=None, z_hook=None):
        if _S.pos is not None and sl is None:
            idx, val = _gpos(idx), _gpos(val)
            E = model._evict_E
            if E is not None:
                model._evict_E = _gpos(E)
            try:
                lg = orig_un(idx, val)
            finally:
                model._evict_E = E
        else:
            lg = orig_un(idx, val, sl, z_hook)
        if _S.cap:
            _S.final = (idx, val)
        return lg

    def _fused_evict_densify():
        if _S.cap and model._evict_dep:
            ic = torch.cat([d[0] for d in model._evict_dep], -1)
            ec = torch.cat([d[1] for d in model._evict_dep], -1)
            if _S.pos is not None:
                ic, ec = _gpos(ic), _gpos(ec)
            _S.dep = (ic, ec)
        return orig_ev()
    model._unembed = _unembed
    model._fused_evict_densify = _fused_evict_densify
    _INSTALLED["model"] = model


def _unpack_signs(words):
    """[n, d/32] int32 packed sign words -> [n, d] float32 +-1 (bit j of word w = dim 32w + j, 1 = negative)."""
    lanes = torch.arange(32, device=words.device, dtype=torch.int32)
    bits = (words[..., None] >> lanes) & 1
    return (1.0 - 2.0 * bits.float()).reshape(words.shape[0], -1)


class SeamEdges(Edges):
    kind = "seam"

    def __init__(self, m):
        self.m = m
        self.model = mod = m.model
        cfg = self.cfg = mod.cfg
        assert cfg.attn_heads
        assert (not cfg.evict_dump) or cfg.evict_fused, "deposit capture needs evict_fused"
        assert getattr(mod.blocks[0], "head_vmap", None) is None, "copy readout under a value map: not handled"
        _install(mod)
        self.MM = int(cfg.m)                          # packed-id range (keys: cut set * MM + id)
        self.mc, self.mh = int(cfg.m_core), int(cfg.m_head)
        self.K = int(cfg.K)
        self.V = int(mod.w_u.shape[0])

    # ------------------------------------------------------------------ names
    def describe(self, etype, key):
        key = tuple(int(k) for k in key)
        if etype == "ro":
            return f"{self._fname(key[0])} -> logit {ENC.decode([key[1]])!r}"
        if etype == "sw:ro":
            return (f"{self._fname(key[0])} -> logit {ENC.decode([key[1]])!r} SWAPPED with "
                    f"{ENC.decode([key[2]])!r}")
        raise ValueError(etype)

    def target_token(self, etype, keys):
        """[n] the output token each edge ends at (ro: v; sw:ro: v_old)."""
        if etype not in ("ro", "sw:ro"):
            raise ValueError(etype)
        return torch.as_tensor(keys).long().reshape(-1, 2 if etype == "ro" else 3)[:, 1]

    def _fname(self, f):
        if f < self.mc:
            return f"core {f}"
        return f"head{(f - self.mc) // self.mh} {(f - self.mc) % self.mh}"

    # ------------------------------------------------------------------ readout terms
    def _chan_core(self, f):
        ch = torch.where(f < self.mc, torch.zeros_like(f), (f - self.mc).clamp_min(0) // self.mh + 1)
        core = torch.where(f < self.mc, f, (f - self.mc).clamp_min(0) % self.mh)
        return ch, core

    def _dots(self, f, v):
        """K^-1/2 <sign_f, w_u[v]> (fp32) for paired lists f, v [E]."""
        out = torch.empty(f.numel(), device="cuda")
        wu = self.model.w_u.detach().float()
        tab = self.model.sign_table
        for a in range(0, f.numel(), 4096):
            s = _unpack_signs(tab[f[a:a + 4096]])
            out[a:a + 4096] = (s * wu[v[a:a + 4096]]).sum(-1)
        return out * self.K ** -0.5

    def _copyw(self, f, v):
        """beta_h if f is head h's copy of v's own core event, else 0 (the copy readout's vote is beta_h |x_hat_f|)."""
        mod = self.model
        beta = getattr(mod, "copy_beta", None)
        if beta is None:
            return torch.zeros(f.numel(), device="cuda")
        ch, core = self._chan_core(f)
        tok = mod.tok_of_core.to(f.device)[core]
        ok = (ch > 0) & (tok == v)
        return torch.where(ok, beta.detach().float()[(ch - 1).clamp_min(0)], torch.zeros(f.numel(), device="cuda"))

    def _prep(self, cutsets):
        """The correction table of these cut sets (cut set id = position in the list), or None: entries
        (cut set, f, target v, v_a, v_b) meaning logit[v] -= c(f -> v_a) - c(f -> v_b) (v_b = -1: no second term),
        sorted by key = cut set * MM + f, as (keys, target v, dot coefficient, copy-vote coefficient)."""
        ro = []
        for s, cset in enumerate(cutsets):
            for e, k in cset:
                k = tuple(int(x) for x in k)
                if e == "ro":
                    ro.append((s, k[0], k[1], k[1], -1))
                elif e == "sw:ro":
                    ro.append((s, k[0], k[1], k[1], k[2]))
                    ro.append((s, k[0], k[2], k[2], k[1]))
                else:
                    raise ValueError(e)
        if not ro:
            return None
        a = torch.tensor(ro, dtype=torch.long, device="cuda")
        key, o_ = (a[:, 0] * self.MM + a[:, 1]).sort()
        a = a[o_]
        b = a[:, 4] >= 0
        vb = a[:, 4].clamp_min(0)
        dots = self._dots(a[:, 1], a[:, 3]) - torch.where(b, self._dots(a[:, 1], vb), 0.0)
        cw = self._copyw(a[:, 1], a[:, 3]) - torch.where(b, self._copyw(a[:, 1], vb), 0.0)
        return key, a[:, 2], dots, cw

    # ------------------------------------------------------------------ the forward
    def _forward(self, x, row_cs, tr, pos=None, cap=False):
        """Float logits [R, P, V] (P = pos.shape[1], or T) of rows x [R, T] (EOT-padded), row r corrected for cut
        set row_cs[r] of the table tr from _prep (-1 / None: no correction). Rows padded to ROW_BUCKETS (each new
        row count recompiles SEAM's compiled stages); inputs shorter than the eviction period run at chunk width =
        eviction period = T (models.SeamModel._logits). cap: keep the final stream and deposits in self._last."""
        mod, cfg = self.model, self.cfg
        n, T = x.shape
        R = next((b for b in ROW_BUCKETS if n <= b), n)
        if R > n:
            x = torch.cat([x, x.new_full((R - n, T), EOT)])
            row_cs = torch.cat([row_cs, row_cs.new_full((R - n,), -1)])
            if pos is not None:
                pos = torch.cat([pos, pos.new_zeros((R - n, pos.shape[1]))])
        _S.reset()
        _S.pos, _S.cap = pos, tr is not None or cap
        E, C = cfg.kv_evict_every, cfg.C_chunk
        if T < E:
            cfg.kv_evict_every = cfg.C_chunk = T
        try:
            lg = mod(x)["logits"]
            fin, dep = _S.final, _S.dep
        finally:
            cfg.kv_evict_every, cfg.C_chunk = E, C
            _S.reset()
        lg = lg.float()
        if cap:
            self._last = (fin, dep)
        if tr is not None:
            self._correct(lg, row_cs, fin, dep, tr)
        return lg[:n]

    def _correct(self, lg, row_cs, fin, dep, tr):
        """lg[r, p, v] -= (x_hat_f + dep_f) * dot + copy coefficient * |x_hat_f| for every table entry of row r's
        cut set whose f is present at (r, p): one searchsorted of (cut set, id) keys over the stream and deposits."""
        from seam.sparse import rms_normalize
        mod, cfg = self.model, self.cfg
        key, vv, dots, cw = tr
        idx, val = fin
        vhat = rms_normalize(idx, val, mod.final_gain, cfg.norm_eps).float()
        B, P, K = idx.shape
        srcs = [(idx.reshape(B * P, K).long(), vhat.reshape(B * P, K), True)]
        if dep is not None:
            ic, ec = dep
            srcs.append((ic.reshape(B * P, -1).long(), ec.reshape(B * P, -1).float(), False))
        rc = row_cs.repeat_interleave(P)
        for ids, coef, stream in srcs:
            W = ids.shape[1]
            kk = torch.where(rc[:, None] >= 0, rc[:, None] * self.MM + ids, torch.full_like(ids, -1)).reshape(-1)
            lo = torch.searchsorted(key, kk)
            cnt = torch.searchsorted(key, kk, right=True) - lo
            hit = cnt.nonzero()[:, 0]
            if hit.numel() == 0:
                continue
            c = cnt[hit]
            rep = torch.repeat_interleave(torch.arange(hit.numel(), device=hit.device), c)
            off = torch.arange(rep.numel(), device=hit.device) - torch.repeat_interleave(c.cumsum(0) - c, c)
            ent = lo[hit][rep] + off
            flat = hit[rep]
            bp, slot = flat // W, flat % W
            cv = coef[bp, slot]
            d = cv * dots[ent]
            if stream:
                d = d + cw[ent] * cv.abs()
            lg.view(B * P, -1).index_put_((bp, vv[ent]), -d, accumulate=True)

    def _rows(self, seqs, cs, pos, cutsets, consume):
        """Run every row (token list seqs[i], cut set cs[i], readout positions pos[i] or None = all) under its
        cut set, sorted by length, in forwards of <= TOK_BUDGET tokens; consume(rows [r] np, logits [r, P, V])."""
        cs = np.asarray(cs)
        rows = np.argsort([len(s) for s in seqs], kind="stable")
        tr = self._prep(cutsets)
        i = 0
        while i < rows.size:
            T = padded_len(len(seqs[rows[i]]))
            cap = max(b for b in ROW_BUCKETS if b * T <= TOK_BUDGET or b == ROW_BUCKETS[0])
            same = [r for r in rows[i:i + cap] if padded_len(len(seqs[r])) == T]
            # a bucket-sized chunk: the bucket that holds them all if it wastes < 25%, else the largest they fill
            up = next(b for b in ROW_BUCKETS if b >= len(same)) if len(same) <= ROW_BUCKETS[-1] else cap
            take = len(same) if up * 0.75 <= len(same) or up == ROW_BUCKETS[0] else \
                max(b for b in ROW_BUCKETS if b <= len(same))
            ch = same[:take]
            i += len(ch)
            x = torch.full((len(ch), T), EOT, dtype=torch.long)
            for j, r in enumerate(ch):
                x[j, :len(seqs[r])] = torch.tensor(seqs[r])
            rcs = torch.tensor([int(cs[r]) for r in ch], device="cuda")
            pp = None
            if pos is not None:
                Pm = max(len(pos[r]) for r in ch)
                pp = torch.zeros(len(ch), Pm, dtype=torch.long)
                for j, r in enumerate(ch):
                    pp[j, :len(pos[r])] = torch.tensor(pos[r])
                    pp[j, len(pos[r]):] = pos[r][-1]
                pp = pp.cuda()
            consume(np.asarray(ch), self._forward(x.cuda(), rcs, tr, pp))

    # ------------------------------------------------------------------ evaluation
    @torch.no_grad()
    def first_token_p(self, items, cutsets):
        n, S = len(items), len(cutsets)
        pre = [[EOT] + ENC.encode_ordinary(it["prompt"]) for it in items]
        ids, mask, ia = SeamModel._ft_tensors(items)
        out = torch.zeros(S * n)
        seqs = pre * S
        cs = np.repeat(np.arange(S), n)
        pos = [[len(p) - 1] for p in pre] * S

        def consume(rows, lg):
            it = torch.as_tensor(rows % n, device="cuda")
            z = lg[:, 0].gather(1, ids[it]).masked_fill(~mask[it], -float("inf"))
            out[torch.as_tensor(rows)] = z.softmax(1).gather(1, ia[it][:, None])[:, 0].cpu()
        self._rows(seqs, cs, pos, cutsets, consume)
        return out.view(S, n).double().numpy()

    @torch.no_grad()
    def score(self, items, cutsets):
        """Whole-answer multiple choice (models.py score): a candidate's first token's log-prob from its prompt's
        own forward (the prompt row), its later tokens from a prompt + candidate row (only candidates of 2+ tokens
        have one)."""
        n, S = len(items), len(cutsets)
        pre = [[EOT] + ENC.encode_ordinary(it["prompt"]) for it in items]
        cands = [it["cands"] for it in items]
        ctok = {c: ENC.encode_ordinary(" " + c) for cl in cands for c in cl}
        C = max(len(cl) for cl in cands)
        first = torch.zeros(n, C, dtype=torch.long)
        for i, cl in enumerate(cands):
            first[i, :len(cl)] = torch.tensor([ctok[c][0] for c in cl])
        first = first.cuda()
        tot = torch.zeros(S, n, C, dtype=torch.float64)
        seqs, cs, pos, meta = [], [], [], []
        for s in range(S):
            for i in range(n):
                seqs.append(pre[i]); cs.append(s); pos.append([len(pre[i]) - 1]); meta.append((s, i, -1))
        for s in range(S):
            for i in range(n):
                for c, cn in enumerate(cands[i]):
                    t = ctok[cn]
                    if len(t) > 1:
                        seqs.append(pre[i] + t); cs.append(s)
                        pos.append(list(range(len(pre[i]), len(pre[i]) + len(t) - 1))); meta.append((s, i, c))

        def consume(rows, lg):
            lsm = lg.log_softmax(-1)
            pr = [r for r, row in enumerate(rows) if meta[row][2] < 0]
            if pr:
                pr_t = torch.tensor(pr, device="cuda")
                it = torch.tensor([meta[rows[r]][1] for r in pr], device="cuda")
                lp = lsm[pr_t, 0].gather(1, first[it]).double().cpu()
                for j, r in enumerate(pr):
                    s, i, _ = meta[rows[r]]
                    tot[s, i, :len(cands[i])] += lp[j, :len(cands[i])]
            jr = [r for r, row in enumerate(rows) if meta[row][2] >= 0]
            if jr:
                P = lg.shape[1]
                tg = torch.zeros(len(jr), P, dtype=torch.long)
                mk = torch.zeros(len(jr), P)
                for j, r in enumerate(jr):
                    sq, pp = seqs[rows[r]], pos[rows[r]]
                    tg[j, :len(pp)] = torch.tensor([sq[t + 1] for t in pp])
                    mk[j, :len(pp)] = 1
                lp = (lsm[torch.tensor(jr, device="cuda")].gather(2, tg.cuda()[..., None])[..., 0]
                      * mk.cuda()).sum(1).double().cpu()
                for j, r in enumerate(jr):
                    s, i, c = meta[rows[r]]
                    tot[s, i, c] += lp[j]
        self._rows(seqs, cs, pos, cutsets, consume)
        pn, ok = np.zeros((S, n)), np.zeros((S, n), dtype=bool)
        for s in range(S):
            sc = {(i, c): float(tot[s, i, j]) for i in range(n) for j, c in enumerate(cands[i])}
            pn[s], ok[s] = _mc(items, sc)
        return pn, ok

    @torch.no_grad()
    def token_loss(self, seqs, masks, cutsets):
        S, n = len(cutsets), len(seqs)
        num = torch.zeros(S, dtype=torch.float64)
        den = float(sum(int(np.sum(np.asarray(mk)[1:])) for mk in masks))
        inp = [list(s[:-1]) for s in seqs] * S
        cs = np.repeat(np.arange(S), n)

        def consume(rows, lg):
            T = lg.shape[1]
            tg = torch.zeros(len(rows), T, dtype=torch.long)
            mk = torch.zeros(len(rows), T)
            for j, r in enumerate(rows):
                sq, m_ = seqs[r % n], np.asarray(masks[r % n])
                tg[j, :len(sq) - 1] = torch.tensor(sq[1:])
                mk[j, :len(sq) - 1] = torch.tensor(m_[1:], dtype=torch.float32)
            ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tg.cuda().reshape(-1),
                                 reduction="none").view(len(rows), T)
            per = (ce * mk.cuda()).sum(1).double().cpu()
            for j, r in enumerate(rows):
                num[r // n] += per[j]
        self._rows(inp, cs, None, cutsets, consume)
        return (num / den).numpy()

    # ------------------------------------------------------------------ attribution
    @torch.no_grad()
    def attribute(self, items, keys=None, pool=2000, bs=256):
        """ro scores (module docstring): one forward per `bs` prompts, logits at the answer positions only."""
        n = len(items)
        ks, vs = [], []
        for a in range(0, n, bs):
            ch = items[a:a + bs]
            x, last = SeamModel._prompts([it["prompt"] for it in ch])
            ids, mask, ia = SeamModel._ft_tensors(ch)
            nb = len(ch)
            pos = torch.tensor(last, device="cuda")[:, None]
            lg = self._forward(x, torch.full((nb,), -1, device="cuda"), None, pos, cap=True)[:, 0]
            fin, dep = self._last
            fin = (fin[0][:nb], fin[1][:nb])
            dep = None if dep is None else (dep[0][:nb], dep[1][:nb])
            zm = lg.gather(1, ids).masked_fill(~mask, -float("inf"))
            g = zm.softmax(1)
            g = (g - F.one_hot(ia, g.shape[1]).float()).masked_fill(~mask, 0.0) / n    # dL/dlogit at the candidates
            k_, v_ = self._ro_scores(fin, dep, ids, mask, g)
            ks.append(k_), vs.append(v_)
        kk, vv = torch.cat(ks), torch.cat(vs)
        u, inv = torch.unique(kk[:, 0] * self.V + kk[:, 1], return_inverse=True)
        agg = torch.zeros(u.numel(), dtype=torch.float64, device="cuda").index_add_(0, inv, vv.double())
        if keys is not None:
            q = keys["ro"].cuda().long() if "ro" in keys else torch.zeros(0, 2, dtype=torch.long, device="cuda")
            qc = q[:, 0] * self.V + q[:, 1]
            s = torch.zeros(qc.numel(), dtype=torch.float64, device="cuda")
            if u.numel():
                j = torch.searchsorted(u, qc).clamp(max=u.numel() - 1)
                s = torch.where(u[j] == qc, agg[j], s)
            return {"ro": (q.cpu(), s.float().cpu())}
        tv = agg.topk(min(pool, agg.numel()))
        c = u[tv.indices]
        return {"ro": (torch.stack([c // self.V, c % self.V], 1).cpu(), tv.values.float().cpu())}

    def _ro_scores(self, fin, dep, ids, mask, g):
        """((f, v) keys [E, 2], scores [E]) at the answer positions: -c(f -> v) dL/dlogit_v for every f present
        (stream or deposit) and every candidate first token v."""
        from seam.sparse import rms_normalize
        mod, cfg = self.model, self.cfg
        idx, val = fin                                                # [n, 1, K]
        vhat = rms_normalize(idx, val, mod.final_gain, cfg.norm_eps).float()
        n = idx.shape[0]
        f = [idx[:, 0].long()]
        cv = [vhat[:, 0]]
        st = [torch.ones_like(f[0], dtype=torch.bool)]
        if dep is not None:
            ic, ec = dep[0][:, 0].long(), dep[1][:, 0].float()
            f.append(ic), cv.append(ec), st.append(torch.zeros_like(ic, dtype=torch.bool))
        f, cv, st = torch.cat(f, 1), torch.cat(cv, 1), torch.cat(st, 1)
        row = torch.arange(n, device="cuda")[:, None].expand_as(f)
        keep = cv != 0
        f, cv, st, row = f[keep], cv[keep], st[keep], row[keep]
        uf, finv = torch.unique(f, return_inverse=True)
        uv, vinv = torch.unique(ids[mask], return_inverse=True)
        vcol = torch.zeros_like(ids)
        vcol[mask] = vinv
        wu = mod.w_u.detach().float()[uv]                             # [Cu, d]
        D = torch.empty(uf.numel(), uv.numel(), device="cuda")
        for a in range(0, uf.numel(), 4096):
            D[a:a + 4096] = _unpack_signs(mod.sign_table[uf[a:a + 4096]]) @ wu.t()
        D *= self.K ** -0.5
        C = ids.shape[1]
        contrib = cv[:, None] * D[finv[:, None], vcol[row]]            # [E, C]
        ff = f[:, None].expand(-1, C)
        vv = ids[row]
        cw = self._copyw(ff.reshape(-1), vv.reshape(-1)).view(-1, C) * st[:, None]
        contrib = contrib + cw * cv.abs()[:, None]
        sc = -(contrib * g[row])
        ok = mask[row] & (sc != 0)
        return torch.stack([ff[ok], vv[ok]], 1), sc[ok]
