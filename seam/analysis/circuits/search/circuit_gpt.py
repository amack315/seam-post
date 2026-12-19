"""Node-pruning circuit search for GPT-style weight-sparse transformers: our
baseline (baselines/wsparse.py, WSGPT) and OpenAI's released models
(circuit_sparsity/inference/gpt.py, e.g. csp_yolo2), with the method of
Gao et al. 2025 ("Weight-sparse transformers have interpretable circuits",
arXiv 2511.13653) and the flow and JSON fields of SEAM's circuit tool
(circuit_run.py / circuit_lib.py), so the two kinds of model are compared
on the same tasks with the same pruning code.

    # a WSGPT checkpoint (a directory written by baselines/wsparse.py save())
    python circuit_gpt.py --model wsparse --ckpt RUN/final --tag wsparse \
        --task-file fit.jsonl --tasks if_ternary_beeg --train train.bin \
        --out DIR [options as in ../pipeline/run_task.sh]
    # csp_yolo2 (needs a circuit_sparsity checkout on PYTHONPATH)
    PYTHONPATH=<circuit_sparsity checkout> python circuit_gpt.py \
        --model csp --ckpt csp_yolo2 --tag csp --cal docs --eot-prefix 0 ...

ONE FORWARD FOR BOTH MODELS. WSGPT and their GPT have the same module tree
and state-dict names (transformer.wte / wpe / h[l].{ln_1, ln_2, ln_p1,
ln_p2, attn.c_attn, attn.c_proj, attn.attn_imp.sink_logit, mlp.c_fc,
mlp.c_proj} / ln_f, lm_head, bigram_table, final_logits_bias). GPTAdapter
re-runs the forward from those modules with a hook at every node location;
what differs per model type is read off the model: its config (afrac, the
AbsTopK sites, sink, residual activation), its attention call (WSGPT: the
fused sink attention on CUDA, wsparse.sink_attention_ref on CPU; theirs:
the block's own attn_imp, i.e. SDPAWithSink), its MLP activation and
whether final_logits_bias is added (theirs adds it; WSGPT's forward does
not). The adapter's logits are checked against the model's own forward on
every task (sanity_model_maxabs; 0 or fp32 rounding).

NODES (their definition; the location names of their released circuits):
one node = one channel at one location, per layer L:
  L.attn.act_in     the attention input after its AbsTopK (site attn_in):
                    the RMS-normed residual (d_model channels) concatenated
                    with the RMS-normed position vector (d_pos_emb
                    channels), i.e. d_model + d_pos_emb nodes; channels
                    >= d_model are POSITION channels. Their released
                    num_total_nodes for csp_yolo2 is 182,784 = 8 x (2 x
                    2080 + 3 x 2048 + 2 x 2048 + 8192) + 2048, which counts
                    the 32 position channels at both act_in locations (no
                    released circuit happens to keep one: every act_in
                    index there is < 2048).
  L.attn.q / k / v  channel of q / k / v (n_head x d_head each) after their
                    AbsTopK. q and k are separate nodes (their released
                    circuits list identical q and k sets in 17 of 20 tasks
                    but not in class_init, set_or_string_beeg2, with_as).
  L.attn.resid_delta  attention's write to the residual (d_model), after
                    its AbsTopK (attn_out).
  L.mlp.act_in      as attn.act_in, for the MLP (d_model + d_pos_emb).
  L.mlp.post_act    neuron activation after gelu and its AbsTopK (d_mlp).
  L.mlp.resid_delta the MLP's write (d_model), after its AbsTopK.
  final_resid       the residual before ln_f (d_model).
Each mask sits exactly where their hook_save sits: AFTER the AbsTopK of
its site, so the mask acts on the post-selection value and every later
AbsTopK selects on the ablated values (an ablated act_in channel changes
which q channels survive). Not nodes, as in theirs: the token embedding
(it reaches the nodes only through act_in), the position table (through
the position channels of act_in) and the bigram table (added to the
logits; always on).

ABLATION AND MASKS. A pruned node is MEAN-ABLATED: x -> m x + (1 - m) mu
at every position, mu = the node's mean over calibration positions of
--train (--cal windows: n_cal windows of the model's block size at seeded
random offsets, circuit_lib.token_set, as for SEAM; --cal docs: 10 x n_cal
documents from their start), cached in <out>/<tag>_means_gpt[_docs].pt.
Means are computed on our data, not loaded from OpenAI's released mean
files. m = H(tau) forward, d sigmoid(tau) backward (straight-through,
circuit_lib.ste); tau starts at --tau0 (every node kept).

THE SEARCH is SEAM's (circuit_run.py docstring): prompts the full model
gets wrong are dropped, a seeded 70 / 30 split; per step --group-k fitting
prompts of every kind, the --group-p power mean of the kinds' mean losses
plus k x (kept nodes), ramped over --anneal and GATED on the power mean <=
the node target, Adam, tau clamped to [-1, 1]; every --snap-every steps
the snapshot (the smallest kept set whose worst kind meets the node
target; here without a margin); then the top-n nodes by score (or a
bisection), the exact clean-up (circuit_opt.polish) and the second
clean-up of the best circuit when the first hit its time cap. Target =
max(--target, the full model's worst kind + 0.05); node target = full +
--node-budget x (target - full).

TASK LOSS, from the logits at the last prompt position: softplus(-(logit_
right - logit_wrong)), averaged within each kind of prompt.

EDGES between kept nodes (nonzero weights): act_in -> q / k / v through
c_attn, v -> attn.resid_delta through c_proj (channel j of the head output
is head(j)'s attention-weighted v_j), mlp.act_in -> post_act through c_fc,
post_act -> mlp.resid_delta through mlp.c_proj; and, counted separately
("resid"), a kept resid_delta channel o of an earlier sublayer -> a kept
act_in channel o of a later sublayer or final_resid o (the residual
identity; position channels have no writer). "qk_pairs": channels kept at
both q and k.

OUTPUT: <out>/<tag>_<task>.json with circuit_run.py's fields
(full_train / full_test, n_cand, sanity_ones_maxabs, sanity_ones_train,
all_ablated, target, runs[k]: hist, n_tau_pos, n, circuit_train /
circuit_test, deleted_train / deleted_test, size, edges, edges_per_layer,
best_k) plus sanity_model_maxabs, n_nodes_total, and for the task's best
run "circuit": the kept channels per location in their circuit_data format
({"0.attn.act_in": [...], ..., "final_resid": [...]}).

Numerics: fp32 throughout (WSGPT trains under bf16 autocast; the circuit
search runs it in fp32). Prompts longer than the block size are cut from
the left (their left_truncate_to_len); all task prompts are right-padded
to one length (one attention shape; pads come after the last position and
are never read).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import random
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", ".."))  # the tree root (seam/)
sys.path.insert(0, HERE)
import circuit_lib as CL  # noqa: E402
import circuit_opt as CO  # noqa: E402

LOCS = ("attn.act_in", "attn.q", "attn.k", "attn.v", "attn.resid_delta",
        "mlp.act_in", "mlp.post_act", "mlp.resid_delta")
FINAL = "final_resid"


def log(*a):
    print(*a, flush=True)


def abstopk(x, frac):
    """Their keep_abstopk: the int(frac * width) largest |x| per row (same
    values as their scatter form; gradient to the kept entries only)."""
    k = int(frac * x.shape[-1])
    idx = torch.topk(x.abs(), k, dim=-1, sorted=False).indices
    return x * torch.zeros_like(x, dtype=torch.bool).scatter_(-1, idx, True)


# ---------------------------------------------------------------- model
class GPTAdapter:
    """The forward of WSGPT / their GPT with a hook at every node location.
    Flat node layout: for each layer the 8 LOCS in order, then
    final_resid; slc[(layer, loc)] = (offset, width)."""

    def __init__(self, model, kind, attn="auto"):
        self.model, self.kind, self.attn_mode = model, kind, attn
        if kind == "wsparse":
            c = model.c
            self.L, self.d, self.dp = c.n_layer, c.d_model, c.d_pos_emb
            self.H, self.dh, self.dm = c.n_head, c.d_head, c.d_mlp
            self.T, self.V = c.block_size, c.vocab_size
            self.afrac = c.afrac if (c.afrac and c.afrac < 1) else None
            self.sites = set(c.afrac_loctypes.split(","))
            self.sink = c.sink
            self.resid_relu = False
            self.final_bias = None
            self.bigram = model.bigram_table
            self.scale = c.d_head ** -0.5
        elif kind == "csp":
            c = model.config
            if not c.cat_pos_emb:
                raise NotImplementedError("their GPT without cat_pos_emb")
            self.L, self.d, self.dp = c.n_layer, c.d_model, c.d_pos_emb
            self.H, self.dh, self.dm = c.n_head, c.d_head, c.d_mlp
            self.T, self.V = c.block_size, c.vocab_size
            self.afrac = c.afrac
            self.sites = set(c.afrac_loctypes.split(","))
            self.sink = c.sink
            self.resid_relu = c.residual_activation_type == "relu"
            self.final_bias = model.final_logits_bias
            self.bigram = (model.bigram_table if c.enable_bigram_table
                           else None)
            self.scale = 1.0 / math.sqrt(c.d_head)
        else:
            raise ValueError(kind)
        self.W = self.H * self.dh
        self.d_in = self.d + self.dp
        self.width = {"attn.act_in": self.d_in, "attn.q": self.W,
                      "attn.k": self.W, "attn.v": self.W,
                      "attn.resid_delta": self.d, "mlp.act_in": self.d_in,
                      "mlp.post_act": self.dm, "mlp.resid_delta": self.d}
        self.slc, o = {}, 0
        for li in range(self.L):
            for loc in LOCS:
                self.slc[(li, loc)] = (o, self.width[loc])
                o += self.width[loc]
        self.slc[(self.L, FINAL)] = (o, self.d)
        self.N = o + self.d
        self.dev = next(model.parameters()).device

    # -- pieces that differ per model type
    def sp(self, x, site):
        if self.afrac is not None and site in self.sites:
            return abstopk(x, self.afrac)
        return x

    def attend(self, blk, q, k, v):
        if self.kind == "csp":
            a = blk.attn
            if a.flash:
                return a.attn_imp(q, k, v, dropout_p=0.0, is_causal=True,
                                  scale=self.scale)
            T = q.shape[2]
            att = (q @ k.transpose(-2, -1)) * self.scale
            att = att.masked_fill(a.bias[:, :, :T, :T] == 0,
                                  torch.finfo(att.dtype).min)
            return F.softmax(att, dim=-1) @ v
        from baselines import wsparse as WS
        if not self.sink:
            return F.scaled_dot_product_attention(q, k, v, is_causal=True)
        ref = self.attn_mode == "ref" or not q.is_cuda
        fn = WS.sink_attention_ref if ref else WS.sink_attention
        return fn(q, k, v, blk.attn.attn_imp.sink_logit, self.scale)

    def own_logits(self, X, last):
        """The model's own forward, logits at `last` [B, V] fp32. WSGPT on
        CPU: its fused sink attention swapped for the reference."""
        ar = torch.arange(len(last), device=X.device)
        if self.kind == "csp":
            return self.model(X)[0][ar, last].float()
        from baselines import wsparse as WS
        fa = WS.sink_attention
        if not X.is_cuda or self.attn_mode == "ref":
            WS.sink_attention = WS.sink_attention_ref
        try:
            return self.model(X)[ar, last].float()
        finally:
            WS.sink_attention = fa

    def lin(self, li, name, mod, x):
        """The block's linear maps (c_attn, attn_proj, c_fc, mlp_proj), one
        place for edge_stage_gpt.py to swap in masked weights. Dense fp32
        matmuls: deterministic, so the same circuit always gets the same
        verdict (these models' AbsTopK selections turn rounding
        differences into margin changes of up to ~5%)."""
        return mod(x)

    # -- the shared forward
    def forward(self, idx, hook=None, last=None):
        """hook(layer, loc, x) -> x at every node location. Returns the
        logits at `last` [B, V] fp32, or None when last is None."""
        hook = hook or (lambda li, loc, x: x)
        tr = self.model.transformer
        B, T = idx.shape
        x = tr.wte(idx)
        p = tr.wpe.weight[:T].unsqueeze(0).expand(B, T, -1)
        for li, blk in enumerate(tr.h):
            h = torch.cat([blk.ln_1(x), blk.ln_p1(p)], -1)
            h = hook(li, "attn.act_in", self.sp(h, "attn_in"))
            q, k, v = self.lin(li, "c_attn", blk.attn.c_attn, h).split(
                self.W, dim=2)
            k = self.sp(k, "attn_k")
            q = self.sp(q, "attn_q")
            v = self.sp(v, "attn_v")
            q = hook(li, "attn.q", q)
            k = hook(li, "attn.k", k)
            v = hook(li, "attn.v", v)
            q, k, v = (t.view(B, T, self.H, self.dh).transpose(1, 2)
                       for t in (q, k, v))
            y = self.attend(blk, q, k, v)
            y = y.transpose(1, 2).reshape(B, T, self.W)
            y = self.sp(self.lin(li, "attn_proj", blk.attn.c_proj, y),
                        "attn_out")
            x = x + hook(li, "attn.resid_delta", y)
            if self.resid_relu:
                x = torch.relu(x)
            x = self.sp(x, "resid_post_attn")
            h = torch.cat([blk.ln_2(x), blk.ln_p2(p)], -1)
            h = hook(li, "mlp.act_in", self.sp(h, "mlp_in"))
            act = getattr(blk.mlp, "act_fn", F.gelu)
            a = hook(li, "mlp.post_act",
                     self.sp(act(self.lin(li, "c_fc", blk.mlp.c_fc, h)),
                             "mlp_neuron"))
            o = self.sp(self.lin(li, "mlp_proj", blk.mlp.c_proj, a),
                        "mlp_out")
            x = x + hook(li, "mlp.resid_delta", o)
            if self.resid_relu:
                x = torch.relu(x)
            x = self.sp(x, "resid_post_mlp")
        x = hook(self.L, FINAL, x)
        if last is None:
            return None
        ar = torch.arange(B, device=idx.device)
        lg = self.model.lm_head(tr.ln_f(x[ar, last])).float()
        if self.final_bias is not None:
            lg = lg + self.final_bias
        if self.bigram is not None:
            prev = idx[ar, last]
            row = getattr(self.model, "bigram_row", None)   # wsparse --bigram-rows
            lg = lg + F.embedding(prev if row is None else row[prev],
                                  self.bigram)
        return lg

    # -- hooks
    def record_hook(self, acc):
        def h(li, loc, x):
            o, n = self.slc[(li, loc)]
            acc[o:o + n] += x.detach().double().sum((0, 1))
            return x
        return h

    def mask_hook(self, m, mu):
        def h(li, loc, x):
            o, n = self.slc[(li, loc)]
            mk = m[o:o + n].to(x.dtype)
            return mk * x + (1 - mk) * mu[o:o + n].to(x.dtype)
        return h

    @torch.no_grad()
    def calibrate(self, XY, bs=4):
        """Flat node means over every position of XY[:, :-1]."""
        acc = torch.zeros(self.N, dtype=torch.float64, device=self.dev)
        npos = 0
        hk = self.record_hook(acc)
        for i in range(0, XY.shape[0], bs):
            X = XY[i:i + bs, :-1].to(self.dev)
            self.forward(X, hk)
            npos += X.numel()
        return (acc / npos).float(), npos

    @torch.no_grad()
    def calibrate_docs(self, X, M, bs=8):
        """Flat node means over the positions of X [n, T] where M is 1."""
        acc = torch.zeros(self.N, dtype=torch.float64, device=self.dev)
        npos = 0.0
        for i in range(0, X.shape[0], bs):
            m = M[i:i + bs].to(self.dev).double()

            def hk(li, loc, x):
                o, n = self.slc[(li, loc)]
                acc[o:o + n] += (x.detach().double() * m[..., None]).sum((0, 1))
                return x
            self.forward(X[i:i + bs].to(self.dev), hk)
            npos += float(m.sum())
        return (acc / npos).float(), int(npos)

    def loc_slices(self):
        """[(name, layer, loc, offset, width)] in flat order."""
        return [(f"{li}.{loc}" if loc != FINAL else FINAL, li, loc, o, n)
                for (li, loc), (o, n) in self.slc.items()]


def load_model(kind, ckpt, device):
    """(model, step). wsparse: a directory with beeg_config.json +
    final_model.pt (baselines/wsparse.py save()); csp: a model name under
    OpenAI's blob store (or a full URL), via csp_tasks.load_csp."""
    if kind == "wsparse":
        from baselines import wsparse as WS
        cfg = json.load(open(os.path.join(ckpt, "beeg_config.json")))
        known = {f.name for f in dataclasses.fields(WS.WSConfig)}
        model = WS.WSGPT(WS.WSConfig(**{k: v for k, v in cfg.items()
                                        if k in known}))
        sd = torch.load(os.path.join(ckpt, "final_model.pt"),
                        map_location="cpu", weights_only=True)
        model.load_state_dict(sd)
        step = cfg.get("step")
    else:
        import csp_tasks
        url = ckpt if "://" in ckpt else f"{csp_tasks.BASE}/models/{ckpt}"
        # CSP_SAFETENSORS: a local copy of the weights (HF
        # openai/circuit-sparsity model.safetensors); the blob store serves
        # them at ~1 MB/s
        model = csp_tasks.load_csp(
            url, sd_path=os.environ.get("CSP_SAFETENSORS") or None)
        step = None
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, step


def doc_set(path, n, T, eot, seed=777, span=40_000_000):
    """n documents of a uint16 token file from their START (the token after
    an end-of-text id), cut at T tokens: (X [n, T] zero-padded, M [n, T] 1
    on real positions). The first `span` tokens of the file are scanned."""
    import numpy as np
    seg = np.asarray(np.memmap(path, dtype=np.uint16, mode="r")[:span])
    st = np.nonzero(seg == eot)[0]
    pick = np.random.default_rng(seed).choice(len(st) - 1, n, replace=False)
    X = torch.zeros(n, T, dtype=torch.long)
    M = torch.zeros(n, T)
    for j, i in enumerate(pick):
        a, b = st[i] + 1, min(st[i + 1], st[i] + 1 + T)
        X[j, :b - a] = torch.from_numpy(seg[a:b].astype(np.int64))
        M[j, :b - a] = 1
    return X, M


# ---------------------------------------------------------------- tasks
def task_items(path, task, eot, T, eot_prefix=True):
    """[(ids, right, wrong, idx, truncated)] of one task in file order; EOT
    prepended unless first (eot_prefix; Gao et al.'s own prompts carry
    none: csp_yolo2's activations on them equal the released ones only
    without it); cut from the left to T tokens."""
    out = []
    for line in open(path):
        r = json.loads(line)
        if r["task"] != task:
            continue
        ids = r["ids"] if (r["ids"][:1] == [eot] or not eot_prefix) \
            else [eot] + r["ids"]
        out.append((ids[-T:], r["right"], r["wrong"], r.get("idx", len(out)),
                    len(ids) > T, r.get("group", "all")))
    if not out:
        raise SystemExit(f"task {task!r} not in {path}")
    return out


def split(items):
    """70 / 30 train / test (seeded, as circuit_run.py)."""
    rng = random.Random(2)
    idx = list(range(len(items)))
    rng.shuffle(idx)
    ntr = int(0.7 * len(items))
    return [items[i] for i in idx[:ntr]], [items[i] for i in idx[ntr:]]


def task_loss(d):
    return F.softplus(-d).mean()


def logit_diff(ad, items, Tp, hook=None, bs=64):
    """d = logit(right) - logit(wrong) at the last position [n] fp32, in
    the order of `items`.

    The prompts are run in chunks of bs, shortest first, each chunk
    right-padded with 0 only to its own longest prompt (rounded up to a
    multiple of 32, which bounds the attention kernel's compiled shapes).
    Positions after a prompt's last token never reach its last position
    (causal attention; every other operation acts per position), so this
    equals padding every prompt to Tp up to fp32 rounding (matmuls of
    other shapes), and runs ~0.6x the tokens on the varied prompts.
    SEAM_CIRC_GPT_PAD_REF=1: every prompt padded to Tp, chunks in the
    given order (the path this replaces)."""
    n = len(items)
    import torch._dynamo as _dyn
    # chunk shapes vary (batch bucket x length / 32): room for all compiles
    _dyn.config.recompile_limit = max(256, _dyn.config.recompile_limit)
    if os.environ.get("SEAM_CIRC_GPT_PAD_REF") == "1":
        order, mult = list(range(n)), None
    else:
        order, mult = sorted(range(n), key=lambda j: len(items[j][0])), 32
    out = []
    for i in range(0, n, bs):
        ch = [items[j] for j in order[i:i + bs]]
        T = Tp if mult is None else min(
            Tp, -(-max(len(it[0]) for it in ch) // mult) * mult)
        X = torch.zeros(len(ch), T, dtype=torch.long)
        last = torch.zeros(len(ch), dtype=torch.long)
        for j, it in enumerate(ch):
            X[j, :len(it[0])] = torch.tensor(it[0])
            last[j] = len(it[0]) - 1
        R = torch.tensor([it[1] for it in ch], device=ad.dev)
        Wr = torch.tensor([it[2] for it in ch], device=ad.dev)
        lg = ad.forward(X.to(ad.dev), hook, last.to(ad.dev))
        out.append(lg.gather(1, R[:, None])[:, 0] -
                   lg.gather(1, Wr[:, None])[:, 0])
    d = torch.cat(out)
    if mult is None:
        return d
    inv = torch.empty(n, dtype=torch.long)
    inv[torch.tensor(order)] = torch.arange(n)
    return d[inv.to(d.device)]


def summarize(d):
    """Task loss / accuracy of logit differences d."""
    out = {"d_mean": float(d.mean())}
    out["loss"] = float(task_loss(d))
    out["loss_binary"] = float(F.softplus(-d).mean())
    out["acc"] = float((d > 0).float().mean())
    return out


# ---------------------------------------------------------------- circuit
def sizes(ad, keep):
    size = {"total": int(keep.sum())}
    for loc in LOCS:
        per = [int(keep[ad.slc[(li, loc)][0]:sum(ad.slc[(li, loc)])].sum())
               for li in range(ad.L)]
        size[loc] = sum(per)
        size[loc + "_per_layer"] = per
    for loc in ("attn.act_in", "mlp.act_in"):
        size[loc + "_pos"] = sum(
            int(keep[ad.slc[(li, loc)][0] + ad.d:sum(ad.slc[(li, loc)])].sum())
            for li in range(ad.L))
    o, n = ad.slc[(ad.L, FINAL)]
    size[FINAL] = int(keep[o:o + n].sum())
    return size


def circuit_dict(ad, keep):
    return {name: keep[o:o + n].nonzero()[:, 0].tolist()
            for name, _, _, o, n in ad.loc_slices()}


@torch.no_grad()
def edges(ad, keep):
    """Edges between kept nodes: nonzero weights (see the docstring) and
    residual-identity edges ("resid"), totals and per layer."""
    K = lambda li, loc: keep[ad.slc[(li, loc)][0]:sum(ad.slc[(li, loc)])] \
        .nonzero()[:, 0]
    nz = lambda Wt, rows, cols: int((Wt[rows][:, cols] != 0).sum())
    keys = ("q", "k", "v", "v_out", "mlp_in", "mlp_out", "resid", "qk_pairs")
    E = dict.fromkeys(keys, 0)
    per = []
    written = torch.zeros(ad.d, dtype=torch.long, device=keep.device)

    def read(ch):
        ch = ch[ch < ad.d]
        return int(written[ch].sum())
    for li, blk in enumerate(ad.model.transformer.h):
        e = dict.fromkeys(keys, 0)
        Wa = blk.attn.c_attn.weight
        ai = K(li, "attn.act_in")
        e["resid"] += read(ai)
        qkv = [K(li, f"attn.{x}") for x in "qkv"]
        for j, (nm, o) in enumerate(zip("qkv", qkv)):
            e[nm] = nz(Wa, j * ad.W + o, ai)
        ard = K(li, "attn.resid_delta")
        e["v_out"] = nz(blk.attn.c_proj.weight, ard, qkv[2])
        e["qk_pairs"] = int(torch.isin(qkv[0], qkv[1]).sum())
        written[ard] += 1
        mi = K(li, "mlp.act_in")
        e["resid"] += read(mi)
        pa = K(li, "mlp.post_act")
        e["mlp_in"] = nz(blk.mlp.c_fc.weight, pa, mi)
        mrd = K(li, "mlp.resid_delta")
        e["mlp_out"] = nz(blk.mlp.c_proj.weight, mrd, pa)
        written[mrd] += 1
        per.append(e)
    fin = read(K(ad.L, FINAL))
    per.append({"resid": fin})
    for e in per:
        for k_, v_ in e.items():
            E[k_] += v_
    E["weight"] = sum(E[k_] for k_ in ("q", "k", "v", "v_out", "mlp_in",
                                       "mlp_out"))
    E["total"] = E["weight"] + E["resid"]
    return E, per


# ---------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["wsparse", "csp"])
    ap.add_argument("--ckpt", required=True,
                    help="wsparse: directory with beeg_config.json + "
                         "final_model.pt; csp: model name (csp_yolo2) or URL")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--task-file", required=True,
                    help="jsonl of {task, idx, ids, right, wrong, group} "
                         "items (the fitting prompts)")
    ap.add_argument("--tasks", default="all")
    ap.add_argument("--out", required=True)
    ap.add_argument("--train", required=True,
                    help="uint16 .bin of the model's pretraining distribution")
    ap.add_argument("--n-cal", type=int, default=200)
    ap.add_argument("--cal-bs", type=int, default=4)
    ap.add_argument("--ks", default="1e-3",
                    help="size penalty per kept node (comma list: one run "
                         "each, the best kept)")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--tau0", type=float, default=1.0)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--group-p", type=float, default=4.0,
                    help="as circuit_run.py: training loss and gate = the "
                    "power mean of the kinds' losses")
    ap.add_argument("--group-k", type=int, default=16,
                    help="as circuit_run.py: prompts per kind per step, "
                    "gradient in chunks of --bs")
    ap.add_argument("--snap-every", type=int, default=10,
                    help="as circuit_run.py: snapshot from every train item "
                    "every n steps")
    ap.add_argument("--target", type=float, default=0.15)
    ap.add_argument("--node-budget", type=float, default=0.75,
                    help="as circuit_run.py: < 1, the node search's target is "
                    "full_loss + b x (target - full_loss); the rest of the "
                    "allowance is left for the edge stage (edge_stage_gpt.py)")
    ap.add_argument("--anneal", type=float, default=0.5,
                    help="ramp k linearly from 0 over this share of steps")
    ap.add_argument("--polish-secs", type=float, default=90.0,
                    help="time limit of each run's exact clean-up")
    ap.add_argument("--final-polish-secs", type=float, default=900.0,
                    help="time limit of the second clean-up, run on the "
                         "task's best circuit when its first pass hit "
                         "--polish-secs (0: none)")
    ap.add_argument("--cal", default="windows", choices=["windows", "docs"],
                    help="positions the node means are taken over: windows "
                         "of the block size at random offsets of --train "
                         "(what our own models train on), or documents of "
                         "--train from their start (csp_yolo2: its released "
                         "circuits work at 73%% accuracy under these means "
                         "and at chance under windows)")
    ap.add_argument("--eot-prefix", type=int, default=1,
                    help="0: prompts as stored, no end-of-text id in front "
                         "(csp_yolo2's own presentation)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available()
                    else "cpu")
    ap.add_argument("--attn", default="auto", choices=["auto", "ref"],
                    help="wsparse: ref = the reference sink attention "
                         "(always on CPU)")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    model, step = load_model(a.model, a.ckpt, a.device)
    ad = GPTAdapter(model, a.model, a.attn)
    eot = 2047 if ad.V == 2048 else 50256
    if a.tasks == "all":
        a.tasks = ",".join(sorted({json.loads(x)["task"]
                                   for x in open(a.task_file)}))
    tasks = a.tasks.split(",")
    all_items = {t: task_items(a.task_file, t, eot, ad.T, bool(a.eot_prefix))
                 for t in tasks}
    Tp = max(len(it[0]) for v in all_items.values() for it in v)
    log(f"[{a.tag}] {a.model} loaded {time.time()-t0:.0f}s | L {ad.L} d "
        f"{ad.d} (+{ad.dp} pos) heads {ad.H}x{ad.dh} d_mlp {ad.dm} | "
        f"{ad.N} nodes | prompts padded to {Tp}")
    mp = os.path.join(a.out, f"{a.tag}_means_gpt"
                      f"{'_docs' if a.cal == 'docs' else ''}.pt")
    if os.path.exists(mp):
        mu = torch.load(mp)["mu"].to(ad.dev)
        assert mu.numel() == ad.N, "means file of another model"
    elif a.cal == "docs":
        t1 = time.time()
        Xd, Md = doc_set(a.train, 10 * a.n_cal, ad.T, eot)
        mu, npos = ad.calibrate_docs(Xd, Md)
        torch.save({"mu": mu.cpu(), "npos": npos, "T": ad.T,
                    "n_cal": 10 * a.n_cal, "cal": "docs"}, mp)
        log(f"[{a.tag}] calibration over {10 * a.n_cal} documents, {npos} "
            f"pos {time.time()-t1:.0f}s")
    else:
        XY = CL.token_set(a.train, a.n_cal, T=ad.T, random_offsets=True,
                          seed=777)
        t1 = time.time()
        mu, npos = ad.calibrate(XY, a.cal_bs)
        torch.save({"mu": mu.cpu(), "npos": npos, "T": ad.T,
                    "n_cal": a.n_cal}, mp)
        log(f"[{a.tag}] calibration {npos} pos {time.time()-t1:.0f}s")
    ones = torch.ones(ad.N, device=ad.dev)
    zeros = torch.zeros(ad.N, device=ad.dev)

    def run(items, m):
        with torch.no_grad():
            return logit_diff(ad, items, Tp, ad.mask_hook(m, mu), a.bs)

    for task in tasks:
        items = all_items[task]
        # the prompts the full model gets wrong are dropped
        with torch.no_grad():
            d_all = logit_diff(ad, items, Tp, None, a.bs)
        n0 = len(items)
        items = [x for x, o in zip(items, (d_all > 0).tolist()) if o]
        n_dropped = n0 - len(items)
        tr, te = split(items)
        g_tr = [it[5] for it in tr]
        gnames = sorted(set(g_tr))
        gid_tr = torch.tensor([gnames.index(g) for g in g_tr], device=ad.dev)
        n_g = torch.bincount(gid_tr, minlength=len(gnames)).double()
        w_tr = (1.0 / (len(gnames) * n_g[gid_tr])).float()
        by_g = {}
        for j, g in enumerate(g_tr):
            by_g.setdefault(g, []).append(j)

        def group_losses(d, gid):
            lo = F.softplus(-d.float())
            G = int(gid.max()) + 1
            s_ = torch.zeros(G, device=d.device).index_add(0, gid, lo)
            c_ = torch.zeros(G, device=d.device).index_add(
                0, gid, torch.ones_like(lo))
            return s_[c_ > 0] / c_[c_ > 0]

        def crit(d_tr):
            """The pass-mark statistic: the worst kind's mean loss."""
            return float(group_losses(d_tr, gid_tr).max())
        R = {"tag": a.tag, "model": a.model, "step": step, "task": task,
             "ablate": "mean", "cal": a.cal,
             "loss_kind": "binary", "n_train": len(tr), "n_test": len(te),
             "n_truncated": sum(x[4] for x in items),
             "args": vars(a), "n_nodes_total": ad.N,
             "n_dropped_model_wrong": n_dropped,
             "groups_train": {g: g_tr.count(g) for g in gnames}}
        with torch.no_grad():
            dtr = logit_diff(ad, tr, Tp, None, a.bs)
            dte = logit_diff(ad, te, Tp, None, a.bs)
            # the adapter's forward against the model's own
            X = torch.zeros(len(tr), Tp, dtype=torch.long)
            last = torch.tensor([len(it[0]) - 1 for it in tr])
            for j, it in enumerate(tr):
                X[j, :len(it[0])] = torch.tensor(it[0])
            mine = ad.forward(X.to(ad.dev), None, last.to(ad.dev))
            own = ad.own_logits(X.to(ad.dev), last.to(ad.dev))
            R["sanity_model_maxabs"] = float((mine - own).abs().max())
        R["full_train"], R["full_test"] = summarize(dtr), summarize(dte)
        log(f"[{a.tag}/{task}] full: train loss {R['full_train']['loss']:.3f}"
            f" acc {R['full_train']['acc']:.3f} | test loss "
            f"{R['full_test']['loss']:.3f} acc {R['full_test']['acc']:.3f} | "
            f"model check max|dlogit| {R['sanity_model_maxabs']:.2e}")
        R["n_cand"] = {loc: ad.L * ad.width[loc] for loc in LOCS}
        R["n_cand"][FINAL] = ad.d
        d1 = run(tr, ones)
        R["sanity_ones_maxabs"] = float((d1 - dtr).abs().max())
        R["sanity_ones_train"] = summarize(d1)
        R["all_ablated"] = summarize(run(tr, zeros))
        log(f"[{a.tag}/{task}] masks=1 max|dd| {R['sanity_ones_maxabs']:.2e}"
            f" | all ablated loss {R['all_ablated']['loss']:.3f}")
        path = os.path.join(a.out, f"{a.tag}_{task}.json")
        json.dump(R, open(path, "w"), indent=1)
        full_loss = crit(dtr)
        R["full_train_group_max"] = full_loss
        target = max(a.target, full_loss + 0.05)
        # --node-budget b < 1 (circuit_run.py): the node search, its
        # snapshot, bisection and clean-up work to full_loss + b x (target -
        # full_loss); the edge stage (edge_stage_gpt.py) prunes the edges
        # between the kept nodes up to the full target. R["target"] stays
        # the final target, R["node_target"] is the node search's.
        target_final = target
        if a.node_budget < 1:
            target = full_loss + a.node_budget * (target_final - full_loss)
        R["target"], R["node_target"] = target_final, target
        R["runs"] = []
        best = best_kf = None

        def loss_of(kp):
            return crit(run(tr, kp.float()))

        def grad_of(kp):
            m = kp.float().requires_grad_(True)
            # the kinds' average loss, in chunks of --bs items
            gs = None
            o = list(range(len(tr)))
            if os.environ.get("SEAM_CIRC_GPT_PAD_REF") != "1":
                o.sort(key=lambda j: len(tr[j][0]))     # see logit_diff
            for c0 in range(0, len(tr), a.bs):
                ix = o[c0:c0 + a.bs]
                d = logit_diff(ad, [tr[j] for j in ix], Tp,
                               ad.mask_hook(m, mu), a.bs)
                g = torch.autograd.grad(
                    (F.softplus(-d) * w_tr[ix]).sum(), m)[0]
                gs = g if gs is None else gs + g
            return gs

        def rank(r):
            # the smallest circuit that still answers the held-out prompts
            # (>= 0.8) is the task's result; a smaller one that does not
            # only if none does
            return (r["circuit_test"]["acc"] < 0.8, r["n"])

        def entry(kf, base, lab, t1):
            """The run record of circuit `kf` (bool [N]); appended to R."""
            def evk(items_, invert=False):
                return run(items_, (~kf if invert else kf).float())
            pol = base.get("polish")
            rr = dict(base, n=int(kf.sum()),
                      circuit_train=summarize(evk(tr)),
                      circuit_test=summarize(evk(te)),
                      deleted_test=summarize(evk(te, True)),
                      deleted_train=summarize(evk(tr, True)),
                      secs=time.time() - t1)
            rr["size"] = sizes(ad, kf)
            rr["edges"], rr["edges_per_layer"] = edges(ad, kf)
            rr["circuit"] = circuit_dict(ad, kf)
            R["runs"].append(rr)
            sz = rr["size"]
            log(f"[{a.tag}/{task} {lab}] n={rr['n']} (tau>0 "
                f"{base['n_tau_pos']}"
                + (f", before polish {pol['n_before']}, {pol['end']}"
                   if pol else "") + ") | " +
                " ".join(f"{loc.replace('attn.', 'a.').replace('mlp.', 'm.')}"
                         f" {sz[loc]}" for loc in LOCS) +
                f" final {sz[FINAL]} | edges {rr['edges']['weight']} + resid "
                f"{rr['edges']['resid']} | circuit test loss "
                f"{rr['circuit_test']['loss']:.3f} acc "
                f"{rr['circuit_test']['acc']:.3f} | deleted test loss "
                f"{rr['deleted_test']['loss']:.3f} acc "
                f"{rr['deleted_test']['acc']:.3f} ({rr['secs']:.0f}s)")
            return rr
        for k in (float(x) for x in a.ks.split(",")):
            t1 = time.time()
            hist = []
            tau = torch.full((ad.N,), a.tau0, device=ad.dev,
                             requires_grad=True)
            opt = torch.optim.Adam([tau], lr=a.lr)
            lab = f"k={k:g} gated"
            snap = None
            for s in range(a.steps):
                # GROUP STEP (circuit_run.py): even sample of the kinds,
                # their losses without gradient, then the power mean's
                # gradient in chunks
                rs = random.Random(s)
                bj = [j for g_ in gnames for j in
                      rs.sample(by_g[g_], min(a.group_k, len(by_g[g_])))]
                if os.environ.get("SEAM_CIRC_GPT_PAD_REF") != "1":
                    # shortest first, so the gradient chunks below are
                    # padded to similar lengths (logit_diff)
                    bj.sort(key=lambda j: len(tr[j][0]))
                b = [tr[j] for j in bj]
                bg = torch.tensor([gnames.index(g_tr[j]) for j in bj],
                                  device=ad.dev)
                G = len(gnames)
                with torch.no_grad():
                    m0 = CL.ste(tau)
                    d0 = logit_diff(ad, b, Tp, ad.mask_hook(m0, mu), a.bs)
                    lo0 = F.softplus(-d0.float())
                    cnt = torch.zeros(G, device=ad.dev).index_add(
                        0, bg, torch.ones_like(lo0))
                    Lg = torch.zeros(G, device=ad.dev).index_add(
                        0, bg, lo0) / cnt.clamp_min(1)
                    pr = a.group_p
                    P = Lg.clamp_min(1e-12).pow(pr).mean().pow(1 / pr)
                    wg = Lg.clamp_min(1e-12).pow(pr - 1) / (
                        G * P.pow(pr - 1))
                    wi = wg[bg] / cnt[bg]
                tl = P
                kk = k * min(1.0, s / max(1, a.anneal * a.steps)) \
                    if a.anneal > 0 else k
                # GATE: no size penalty at a step above the node target;
                # with the CLAMP a pruned node can come back
                if float(P) > target:
                    kk = 0.0
                opt.zero_grad()
                for c0 in range(0, len(b), a.bs):
                    m = CL.ste(tau)
                    dc = logit_diff(ad, b[c0:c0 + a.bs], Tp,
                                    ad.mask_hook(m, mu), a.bs)
                    (F.softplus(-dc) * wi[c0:c0 + a.bs]).sum().backward()
                m = CL.ste(tau)
                nk = m.sum()
                if kk > 0:
                    (kk * nk).backward()
                opt.step()
                with torch.no_grad():
                    tau.clamp_(-1.0, 1.0)
                if a.snap_every and (s % a.snap_every == 0
                                     or s == a.steps - 1):
                    with torch.no_grad():
                        mh = (tau > 0).float()
                        nk_h = float(mh.sum())
                        if snap is None or nk_h < snap[0]:
                            df = logit_diff(ad, tr, Tp,
                                            ad.mask_hook(mh, mu), a.bs)
                            if crit(df) <= target:
                                snap = (nk_h, tau.detach().clone(), s)
                if s % 50 == 0 or s == a.steps - 1:
                    hist.append((s, float(tl), float(nk)))
                    log(f"[{a.tag}/{task} {lab}] step {s} power mean "
                        f"{float(P):.3f} worst {float(Lg.max()):.3f} "
                        f"kept {float(nk):.0f} snap "
                        f"{None if snap is None else int(snap[0])} "
                        f"({time.time()-t1:.0f}s)")
            score = snap[1] if snap is not None else tau.detach()
            order = score.argsort(descending=True)
            ntot = ad.N

            def keep_n(n, invert=False):
                kf = torch.zeros(ntot, dtype=torch.bool, device=ad.dev)
                kf[order[:n]] = True
                return ~kf if invert else kf

            def ev(n, items_, invert=False):
                return run(items_, keep_n(n, invert).float())
            n_pos = int((score > 0).sum())
            if n_pos >= 1 and crit(ev(n_pos, tr)) <= target:
                # the kept set already meets the target: the clean-up
                # trims it in attribution order, which uses the slack
                # better than a bisection in tau order
                n = n_pos
            else:
                lo, hi = 0, max(1, n_pos)
                while crit(ev(hi, tr)) > target and hi < ntot:
                    hi = min(ntot, hi * 2)
                while hi - lo > max(1, hi // 50):
                    mid = (lo + hi) // 2
                    if crit(ev(mid, tr)) <= target:
                        hi = mid
                    else:
                        lo = mid
                n = hi
            kf = keep_n(n)
            kf, pol = CO.polish(kf, loss_of, grad_of, target,
                                max_secs=a.polish_secs)
            rr = entry(kf, {"k": k, "hp": None, "hist": hist,
                            "n_tau_pos": n_pos, "polish": pol,
                            "gate": 1,
                            "snap_step": snap[2] if snap else None,
                            "n_end": int((tau.detach() > 0).sum())},
                       lab, t1)
            if best is None or rank(rr) < rank(best):
                best, best_kf = rr, kf
            else:
                rr.pop("circuit", None)       # keep the files small
            R["best_k"] = best["k"]
            R["best"] = {"n": best["n"], "edges": best["edges"]["total"],
                         "hp": best["hp"],
                         "test_acc": best["circuit_test"]["acc"]}
            json.dump(R, open(path, "w"), indent=1)
            del tau
        if a.final_polish_secs > 0 and best is not None and \
                (best.get("polish") or {}).get("end") == "time":
            # the task's best circuit, cleaned up until nothing more can go
            # (the per-run pass is time-limited; a limit that binds would
            # favour the models whose forward is cheap)
            t1 = time.time()
            kf, pol = CO.polish(best_kf, loss_of, grad_of, target,
                                max_secs=a.final_polish_secs)
            rr = entry(kf, {"k": best["k"], "hp": best["hp"], "hist": [],
                            "n_tau_pos": best["n_tau_pos"], "polish": pol,
                            "final_polish": True}, "final polish", t1)
            if rank(rr) < rank(best):
                best, best_kf = rr, kf
            else:
                rr.pop("circuit", None)
            R["best_k"] = best["k"]
            R["best"] = {"n": best["n"], "edges": best["edges"]["total"],
                         "hp": best["hp"],
                         "test_acc": best["circuit_test"]["acc"]}
            json.dump(R, open(path, "w"), indent=1)
    log(f"[{a.tag}] done {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
