"""One interface over SEAM, the weight-sparse baseline and GPT-2 small.

    m = load_model("seam:<ckpt>" | "wsparse:<dir>" | "gpt2", val_path)
    m.score(items)            -> (p_norm [n], correct [n]): multiple choice over the whole answer string
    m.first_token_p(items)    -> [n] probability of the right answer's first token among the candidates' first tokens
    m.ctrl_loss()             -> text loss on 4 windows of 1,024 validation tokens (GPT-2: 8 of 512)

Items are dicts (prompt, answer, cands). Every model runs in fp32 except SEAM (its own kernels, bf16 activations).
The swap experiment evaluates its edits through edges_seam.py / edges_dense.py; score, first_token_p and ctrl_loss
here are the plain references those are tested against (tests/).
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))      # the seam/ tree (train.eval_ckpt, seam.*, baselines.*)
from countries import ENC, EOT, val_windows, window_texts  # noqa: E402


def padded_len(T):
    """Right-pad SEAM inputs to a few fixed lengths: every new length recompiles the attention's compiled stages."""
    for b in (32, 64, 128, 256, 512):          # the capital questions are under 32 tokens
        if T <= b:
            return b
    return 1024


ROW_BUCKETS = (4, 16, 32, 64, 256, 1024)


class SeamModel:
    kind = "seam"

    def __init__(self, ckpt, val_path):
        from train.eval_ckpt import load
        import torch._dynamo
        torch._dynamo.config.recompile_limit = 64      # a few row x length buckets, all compiled
        self.model, self.ck = load(ckpt)
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.w_ctrl = val_windows(val_path, 4)

    # ------------------------------------------------------------ inputs
    def _logits(self, x):
        """Logits of x [n, T], the batch padded to a few fixed row counts (ROW_BUCKETS) with end-of-text rows: SEAM's
        compiled attention stages recompile for every new input shape and fall back to eager past the limit."""
        n, T = x.shape
        R = next((b for b in ROW_BUCKETS if n <= b), n)
        if R > n:
            x = torch.cat([x, x.new_full((R - n, T), EOT)])
        cfg = getattr(self.model, "cfg", None)
        if cfg is None or T >= cfg.kv_evict_every:
            return self.model(x)["logits"][:n]
        # SEAM's fused attention scan needs T to be a multiple of its chunk width (512); shorter inputs fall back to
        # the reference scan, 58% of the forward at T = 72. An input shorter than the eviction period lies inside one
        # chunk, where rows are exact and uncapped whatever the period, so running it with chunk width = eviction
        # period = T computes the same thing (measured: top token equal at 99.99% of positions, logit differences at
        # the kernel-vs-reference bf16 level) at 2.1x the speed.
        E, C = cfg.kv_evict_every, cfg.C_chunk
        cfg.kv_evict_every = cfg.C_chunk = T
        try:
            return self.model(x)["logits"][:n]
        finally:
            cfg.kv_evict_every, cfg.C_chunk = E, C

    @staticmethod
    def _prompts(prompts):
        pre = [[EOT] + ENC.encode_ordinary(p) for p in prompts]
        x = torch.full((len(pre), padded_len(max(len(s) for s in pre))), EOT, dtype=torch.long)
        for j, s in enumerate(pre):
            x[j, :len(s)] = torch.tensor(s)
        return x.cuda(), [len(s) - 1 for s in pre]

    _ftc: dict = {}
    _jobc: dict = {}

    @classmethod
    def _first_tokens(cls, it):
        """(sorted first-token ids of the candidates, index of the right answer's), cached per (answer, candidates)."""
        key = (it["answer"], tuple(it["cands"]))
        if key not in cls._ftc:
            ft = sorted({ENC.encode_ordinary(" " + c)[0] for c in it["cands"]})
            cls._ftc[key] = (ft, ft.index(ENC.encode_ordinary(" " + it["answer"])[0]))
        return cls._ftc[key]

    @classmethod
    def _ft_tensors(cls, items):
        """Padded [n, C] candidate first-token ids, mask, right-answer column: one gather scores a whole batch."""
        fts = [cls._first_tokens(it) for it in items]
        C = max(len(f) for f, _ in fts)
        ids = torch.zeros(len(items), C, dtype=torch.long)
        mask = torch.zeros(len(items), C, dtype=torch.bool)
        for j, (f, _) in enumerate(fts):
            ids[j, :len(f)] = torch.tensor(f)
            mask[j, :len(f)] = True
        return ids.cuda(), mask.cuda(), torch.tensor([ia for _, ia in fts], device="cuda")

    @staticmethod
    def _ft_logits(lg_last, ids, mask):
        z = lg_last.float().gather(1, ids)
        return z.masked_fill(~mask, -float("inf"))

    def _seq_jobs(self, items):
        """[(item, candidate, ids, answer start, answer end)] for whole-answer scoring, cached per (prompt, cand)."""
        jobs = []
        for k, it in enumerate(items):
            for c in it["cands"]:
                key = (it["prompt"], c)
                if key not in self._jobc:
                    pre = [EOT] + ENC.encode_ordinary(it["prompt"])
                    ct = ENC.encode_ordinary(" " + c)
                    self._jobc[key] = (pre + ct, len(pre), len(pre) + len(ct))
                jobs.append((k, c) + self._jobc[key])
        return jobs

    # ----------------------------------------------------------- scoring
    @torch.no_grad()
    def score(self, items, bs=256):
        """Whole-answer multiple choice. Sequences sorted by length and batched; the answer tokens' log-probs
        gathered at once (only the answer positions' logits are cast to fp32)."""
        jobs = sorted(self._seq_jobs(items), key=lambda j: len(j[2]))
        sc = {}
        for i in range(0, len(jobs), bs):
            ch = jobs[i:i + bs]
            x = torch.full((len(ch), padded_len(max(len(j[2]) for j in ch))), EOT, dtype=torch.long)
            rows, pos, jid = [], [], []
            for r, j in enumerate(ch):
                x[r, :len(j[2])] = torch.tensor(j[2])
                for t in range(j[3], j[4]):
                    rows.append(r), pos.append(t), jid.append(r)
            x = x.cuda()
            rows, pos = torch.tensor(rows, device="cuda"), torch.tensor(pos, device="cuda")
            lg = self._logits(x)
            lp = lg[rows, pos - 1].float().log_softmax(-1).gather(1, x[rows, pos][:, None])[:, 0]
            tot = torch.zeros(len(ch), dtype=torch.float32, device="cuda").index_add_(
                0, torch.tensor(jid, device="cuda"), lp).tolist()
            for r, j in enumerate(ch):
                sc[(j[0], j[1])] = tot[r]
            del lg
        return _mc(items, sc)

    @torch.no_grad()
    def first_token_p(self, items, bs=256):
        out = []
        for i in range(0, len(items), bs):
            ch = items[i:i + bs]
            x, last = self._prompts([it["prompt"] for it in ch])
            ids, mask, ia = self._ft_tensors(ch)
            lg = self._logits(x)
            z = self._ft_logits(lg[torch.arange(len(ch), device="cuda"), torch.tensor(last, device="cuda")], ids, mask)
            out.append(z.softmax(1).gather(1, ia[:, None])[:, 0].cpu())
            del lg
        return torch.cat(out).double().numpy()

    @torch.no_grad()
    def _text_loss(self, W, bs=8):
        tot = []
        for i in range(0, W.shape[0], bs):
            xy = W[i:i + bs].cuda()
            tot.append(float(self.model(xy[:, :-1], xy[:, 1:])["loss"]) * xy.shape[0])
        return sum(tot) / W.shape[0]

    def ctrl_loss(self):
        return self._text_loss(self.w_ctrl)


class DenseModel:
    """GPT-2 small from Hugging Face (transformers), fp32."""
    kind = "dense"

    def __init__(self, name, val_path):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
        self.model = self.model.cuda().eval()
        for q in self.model.parameters():
            q.requires_grad_(False)
        self.start = EOT                                       # every input starts with GPT-2's end-of-text token
        self._encc, self._aic, self._ftc = {}, {}, {}
        self.w_ctrl = self._windows(val_path, 8)               # 8 x 512 tokens ~ SEAM's 4 x 1024

    # ------------------------------------------------------------ inputs
    def enc(self, text):
        if text not in self._encc:
            self._encc[text] = [self.start] + self.tok(text, add_special_tokens=False)["input_ids"]
        return self._encc[text]

    def _windows(self, path, n, skip=0, T=512):
        return [self.enc(t)[:T] for t in window_texts(path, n, skip)]

    def answer_ids(self, prompt, cand):
        """(prompt ids, answer ids), tokenized jointly where the join is clean; cached per (prompt, candidate)."""
        key = (prompt, cand)
        if key not in self._aic:
            p, f = self.enc(prompt), self.enc(prompt + " " + cand)
            self._aic[key] = (p, f[len(p):]) if f[:len(p)] == p else \
                (p, self.tok(" " + cand, add_special_tokens=False)["input_ids"])
        return self._aic[key]

    def batch(self, seqs):
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
        x = torch.full((len(seqs), max(len(s) for s in seqs)), pad, dtype=torch.long)
        m = torch.zeros_like(x)
        for i, s in enumerate(seqs):
            x[i, :len(s)] = torch.tensor(s)
            m[i, :len(s)] = 1
        return x.cuda(), m.cuda()

    def logits(self, x, m):
        return self.model(input_ids=x, attention_mask=m).logits

    # ----------------------------------------------------------- scoring
    @torch.no_grad()
    def score(self, items, bs=256):
        jobs = []
        for k, it in enumerate(items):
            for c in it["cands"]:
                pre, ans = self.answer_ids(it["prompt"], c)
                jobs.append((k, c, pre + ans, len(pre), len(pre) + len(ans)))
        jobs.sort(key=lambda j: len(j[2]))
        sc = {}
        for i in range(0, len(jobs), bs):
            ch = jobs[i:i + bs]
            x, m = self.batch([j[2] for j in ch])
            rows = [r for r, j in enumerate(ch) for _ in range(j[3], j[4])]
            pos = [t for j in ch for t in range(j[3], j[4])]
            rows, pos = torch.tensor(rows, device="cuda"), torch.tensor(pos, device="cuda")
            lg = self.logits(x, m)
            lp = lg[rows, pos - 1].float().log_softmax(-1).gather(1, x[rows, pos][:, None])[:, 0]
            tot = torch.zeros(len(ch), device="cuda").index_add_(0, rows, lp).tolist()
            for r, j in enumerate(ch):
                sc[(j[0], j[1])] = tot[r]
            del lg
        return _mc(items, sc)

    def _ft(self, it):
        """(sorted candidate first-token ids, right answer's index), cached per (prompt, answer, candidates)."""
        key = (it["prompt"], it["answer"], tuple(it["cands"]))
        if key not in self._ftc:
            ft = sorted({self.answer_ids(it["prompt"], c)[1][0] for c in it["cands"]})
            self._ftc[key] = (ft, ft.index(self.answer_ids(it["prompt"], it["answer"])[1][0]))
        return self._ftc[key]

    @torch.no_grad()
    def first_token_p(self, items, bs=256):
        out = []
        for i in range(0, len(items), bs):
            ch = items[i:i + bs]
            pres = [self.enc(it["prompt"]) for it in ch]
            x, m = self.batch(pres)
            fts = [self._ft(it) for it in ch]
            C = max(len(f) for f, _ in fts)
            ids = torch.zeros(len(ch), C, dtype=torch.long)
            mask = torch.zeros(len(ch), C, dtype=torch.bool)
            for j, (f, _) in enumerate(fts):
                ids[j, :len(f)] = torch.tensor(f)
                mask[j, :len(f)] = True
            ids, mask = ids.cuda(), mask.cuda()
            ia = torch.tensor([a for _, a in fts], device="cuda")
            last = torch.tensor([len(p) - 1 for p in pres], device="cuda")
            lg = self.logits(x, m)
            z = lg[torch.arange(len(ch), device="cuda"), last].float().gather(1, ids).masked_fill(~mask, -float("inf"))
            out.append(z.softmax(1).gather(1, ia[:, None])[:, 0].cpu())
            del lg
        return torch.cat(out).double().numpy()

    @torch.no_grad()
    def text_loss(self, W, bs=4):
        tot, n = 0.0, 0
        for i in range(0, len(W), bs):
            x, m = self.batch(W[i:i + bs])
            lg = self.logits(x, m).float()
            l = torch.nn.functional.cross_entropy(lg[:, :-1].reshape(-1, lg.shape[-1]), x[:, 1:].reshape(-1),
                                                  reduction="none").reshape(x.shape[0], -1)
            tot += float((l * m[:, 1:]).sum())
            n += int(m[:, 1:].sum())
        return tot / n

    def ctrl_loss(self):
        return self.text_loss(self.w_ctrl)


def _mc(items, sc):
    """Per item: the right answer's share of the probability over the candidates, and whether it scores highest."""
    pn, ok = [], []
    for k, it in enumerate(items):
        s = np.array([sc[(k, c)] for c in it["cands"]])
        ia = it["cands"].index(it["answer"])
        e = np.exp(s - s.max())
        pn.append(float(e[ia] / e.sum()))
        ok.append(bool(s.argmax() == ia))
    return np.array(pn), np.array(ok)


def load_model(spec, val_path):
    """spec = "seam:<checkpoint>" | "wsparse:<dir with final_model.pt and beeg_config.json>" | "gpt2"."""
    if spec.startswith("seam:"):
        return SeamModel(spec[5:], val_path)
    if spec.startswith("wsparse:"):                    # the weight-sparse baseline (wsparse_model.py)
        from wsparse_model import WSparseModel
        return WSparseModel(spec[8:], val_path)
    if spec != "gpt2":
        raise ValueError(f"unknown model {spec!r}: seam:<ckpt>, wsparse:<dir> or gpt2")
    return DenseModel(spec, val_path)
