"""Visit-tiered update cadence for the row optimizers: EdgeAdam on the
edge tables. Rows of every table are FEATURES (the MLP input stream), so
one tier map serves all of them (the push table, whose rows are neurons,
has a tier map of its own).

The frame: one optimizer step averages gradients over the full batch, a
horizon set by the NOISIEST rows. A head feature's per-step gradient
averages 1e4-1e5 token-visits (far above its critical batch — pure waste);
a tail row's averages a handful (at or below critical). So make the
accumulation horizon a PER-ROW quantity: constant VISITS-per-update instead
of constant tokens-per-update.

HORIZONS ARE IN MICRO-BATCHES, so the micro-batch size (world x batch x T
tokens) and the accumulation count are hyperparameters of a tiered run:
the same tokens/step split 8 ways updates the fast rows twice as often on
half-size gradients as split 4 ways, and gives the 2*accum tail tier half
the horizon. Changing the GPU count and letting the launcher rescale
--grad-accum changes the run (docs/TRAINING.md "The recipe").

Mechanics (accum = 4 micro-batches per step; the loop DDP-syncs grads at
every micro-batch backward, so interior grads are already global):
  horizon 1: step after every micro-batch          (4x cadence -- the head)
  horizon 2: step after micros {1, final}          (2x)
  horizon 4: step at the full step                 (1x -- today's behavior)
  horizon 8: accumulate ACROSS two steps in an external fp32 buffer, step
             on odd steps (the tail; each update now well-averaged). The
             8 is also the staleness age cap: no row waits longer.
Rows are assigned the smallest horizon h with visits_per_micro * h >= nmin
(the SNR floor), re-derived from an occurrence EMA every `every` steps and
rank-0-broadcast (the codebase's derived-layout convention). Between
re-tiers everything is static: fixed row lists, no host syncs in the hot
path beyond the per-micro-step magnitude guard.

Interaction ledger:
  * EdgeAdam was built for irregular per-row cadences (activation clock,
    per-row visit counters, n-based bias correction); micro-steps just run
    a row's clock faster. Pooled statistics (EdgeAdam's target moments)
    stay on the full-step clock
    (step_rows reads, never writes them).
  * Micro-steps run BEFORE the loop's skip guard: step_rows carries its own
    v3 magnitude guard and leaves grads intact on a trip.
  * nan-skip steps discard grads before the h8 stash, so the tail
    accumulator never ingests a spiked step.
  * Occurrence counts sum over layers (tiers are global across layers);
    nmin is therefore a PER-LAYER per-update visit floor.
"""

from __future__ import annotations

import torch
import torch.distributed as dist


def _same_rows(ts) -> bool:
    """fp32 CUDA [rows, D] tensors of one shape (rows_io's fast case)."""
    return (len(ts) > 0 and all(t is not None and t.is_cuda
                                and t.dtype == torch.float32
                                and t.is_contiguous() and t.dim() == 2
                                and t.shape == ts[0].shape for t in ts))


def _rows_flat(grads, rows):
    """torch.cat([g[rows] for g in grads]) in one launch (kernels/rows_io;
    the same bytes), or None when the tables do not share one fp32 shape.
    The tier steps gathered and zeroed every table's due rows with one
    index_select and one index_fill_ per table: 2 x 48 launches per micro
    step for the MLP edge tables."""
    if not _same_rows(grads) or not rows.is_cuda or not rows.numel():
        return None
    from seam.kernels import rows_io
    return rows_io.cat(grads, rows)


def _zero_rows(grads, rows):
    """g.index_fill_(0, rows, 0) for every g (rows distinct): one put of
    zeros when the tables share one fp32 shape."""
    if not rows.numel():
        return
    if _same_rows(grads) and rows.is_cuda:
        from seam.kernels import rows_io
        z = torch.zeros(len(grads) * rows.numel(), grads[0].shape[1],
                        dtype=torch.float32, device=grads[0].device)
        rows_io.put(grads, rows, z)
        return
    for g in grads:
        g.index_fill_(0, rows, 0)


class VisitTiers:
    def __init__(self, m: int, accum: int, nmin: float, every: int,
                 cap: int, layers: int, device, allowed=(1, 2, 4, 8),
                 head_lrmult: float = 1.0):
        for h in allowed:
            assert (h == 2 * accum or h == accum
                    or (h < accum and accum % h == 0)), \
                f"horizon {h} incompatible with accum {accum}"
        assert accum in allowed, "the legacy horizon (accum) must be allowed"
        self.m, self.accum, self.nmin = m, accum, float(nmin)
        self.every, self.cap, self.layers = every, cap, layers
        self.allowed = tuple(sorted(allowed))
        self.fast = tuple(h for h in self.allowed if h < accum)
        # hetero-LR knob: interior micro-steps of the fast
        # tiers run at lr * head_lrmult. APPROXIMATION: the final window of a
        # fast row steps inside opt.step at base lr, so a horizon-1 row's
        # effective multiplier is (3*mult + 1)/4, not mult.
        self.head_lrmult = float(head_lrmult)
        self.counts = torch.zeros(m, device=device)   # this step's visits
        self.occ = torch.zeros(m, device=device)      # EMA of per-step visits
        self.hmap = torch.full((m,), accum, dtype=torch.uint8, device=device)
        self.fast_rows = {}                           # horizon -> row list
        self.r_tail = None                            # 2*accum tier rows
        self.tail_acc = {}                            # id(opt) -> tail grad
        self.tail_buf = {}           # id(opt) -> [tables, rows, D] behind it
                                                      # accumulators (several
                                                      # optimizers share one
                                                      # tier map: row ids are
                                                      # feature ids in all)
        self._tocc_flag = True                        # block hook gate
        self.stats = {}
        self._cuts = {}       # (tier, n) -> the tier's rows below n

    # ---- stats: Block.forward calls this via the tier_ref hook -----------
    def observe(self, idx2: torch.Tensor, val2: torch.Tensor):
        """Count the stream's NONZERO entries: a zero-valued entry (the
        widening merge's fill, sequence-start offsets) is an absent feature
        and never trains its row."""
        # index_add_, not bincount: CUDA bincount reads the ids' min and
        # max back to the host (two syncs per layer per micro-batch). The
        # weights are 0 / 1 and a row's count stays far below 2^24, so the
        # fp32 sums are exact and equal bincount's.
        self.counts.index_add_(0, idx2.reshape(-1),
                               (val2.reshape(-1) != 0).float())

    def end_step(self):
        """EMA update from this step's raw counts (rank-local; the re-tier
        all-reduces)."""
        self.occ.mul_(0.9).add_(self.counts, alpha=0.1)
        self.counts.zero_()

    # ---- re-tier (era boundary) ------------------------------------------
    @torch.no_grad()
    def retier(self, opt, world: int) -> dict:
        occ = self.occ.clone()
        if world > 1:
            dist.all_reduce(occ)                      # global per-step visits
        # per-layer, per-micro-batch visits of each row
        v = occ / (self.accum * self.layers)
        h = torch.full_like(self.hmap, max(self.allowed))
        for tier in sorted(self.allowed, reverse=True):
            h[v >= self.nmin / tier] = tier
        # collective/step-cost budget: keep the fast tiers to the top-`cap`
        # rows by occurrence; overflow demotes to the next ALLOWED horizon
        fast = [t for t in self.allowed if t < self.accum]
        for tier in fast:
            nxt = min(t for t in self.allowed if t > tier)
            sel = (h == tier).nonzero(as_tuple=True)[0]
            if sel.numel() > self.cap:
                keep = sel[occ[sel].argsort(descending=True)[:self.cap]]
                h[sel] = nxt                          # demote overflow
                h[keep] = tier
        if world > 1:
            dist.broadcast(h, 0)                      # derived-layout rule
        changed = int((h != self.hmap).sum())
        self.hmap = h
        self.fast_rows = {t: self._rows(t) for t in self.fast}
        self.r_tail = self._rows(2 * self.accum)
        # membership may have changed: drop stale partial accumulation (at
        # most one step's worth of gradient for rows that moved tiers)
        self.tail_acc = {}
        self.tail_buf = {}
        self._cuts = {}
        r1 = self.fast_rows.get(min(self.fast), None) if self.fast else None
        n1 = 0 if r1 is None else r1.numel()
        share = float(occ[r1].sum() / occ.sum().clamp_min(1)) if n1 else 0.0
        self.stats = {"t1": n1,
                      "t2": sum(0 if r is None else r.numel()
                                for t, r in self.fast_rows.items()
                                if t != (min(self.fast) if self.fast else 0)),
                      "t8": 0 if self.r_tail is None else self.r_tail.numel(),
                      "t1_share": share, "changed": changed}
        return self.stats

    def _rows(self, tier):
        r = (self.hmap == tier).nonzero(as_tuple=True)[0]
        return r if r.numel() else None

    # ---- checkpointing (resume fidelity by default) -----------------------
    def state(self) -> dict:
        """occ EMA + tier map. tail_acc is deliberately excluded: retier
        drops it too, so a resume loses at most one step of tail gradient."""
        return {"occ": self.occ.cpu(), "hmap": self.hmap.cpu()}

    @torch.no_grad()
    def load_state(self, sd: dict) -> None:
        self.occ.copy_(sd["occ"].to(self.occ.device))
        self.hmap.copy_(sd["hmap"].to(self.hmap.device))
        self.fast_rows = {t: self._rows(t) for t in self.fast}
        self.r_tail = self._rows(2 * self.accum)
        self.tail_acc = {}
        self.tail_buf = {}
        self._cuts = {}

    # ---- short tables (the read table on core rows, seam/sm_read.py) ----
    @staticmethod
    def _short(opt):
        """The row count of opt's shorter tables, or None."""
        f = getattr(opt, "short_rows", None)
        return f() if f is not None else None

    def _cut(self, tier, n):
        """The rows of `tier` (a fast horizon, or "tail") below n: the rows
        a table of n rows holds. Cached until the next re-tier (one host
        sync per tier and re-tier)."""
        key = (tier, n)
        r = self._cuts.get(key)
        if r is None:
            full = self.r_tail if tier == "tail" else self.fast_rows[tier]
            r = self._cuts[key] = full[full < n]
        return r

    @staticmethod
    def _groups(opt, n):
        """[(table indices, short?)]: the full-length tables, then the
        n-row ones."""
        ks = [k for k, p in enumerate(opt.params) if p.shape[0] != n]
        ks2 = [k for k, p in enumerate(opt.params) if p.shape[0] == n]
        return [(ks, False), (ks2, True)]

    # ---- hot path ---------------------------------------------------------
    def micro_step(self, opt, step: int, micro: int, sync: bool = False):
        """After an interior micro-batch backward (micro < accum-1): every
        fast horizon h with (micro+1) % h == 0 is due.

        sync: the interior backward passes did not sum the gradients across
        the GPUs (train.py sums them once per step); the due rows' gradient
        rows are then averaged across the ranks here, in one collective, so
        every rank steps them on the same global gradient as when every
        backward summed everything (the same average of the same sums,
        taken in another order: fp32 rounding)."""
        due_h = [h for h in self.fast if (micro + 1) % h == 0
                 and self.fast_rows.get(h) is not None]
        due = [self.fast_rows[h] for h in due_h]
        if not due:
            return
        rows = due[0] if len(due) == 1 else torch.cat(due)
        ns = self._short(opt)
        if ns is not None:
            cuts = [self._cut(h, ns) for h in due_h]
            rows_s = cuts[0] if len(cuts) == 1 else torch.cat(cuts)
            self._micro_split(opt, step, micro, sync, rows, rows_s, ns)
            return
        if not sync:
            opt.step_rows(rows, step, substep=micro + 1,
                          lr_mult=self.head_lrmult)
            return
        from train.optim import rank_mean_
        ps = opt.params
        if any(p.grad is None for p in ps):
            return
        grads = [p.grad for p in ps]
        flat = _rows_flat(grads, rows)
        if flat is not None:
            # every table's due rows in one launch (kernels/rows_io: the
            # same bytes as the index_selects), averaged as one tensor (the
            # same flat buffer rank_mean_ builds from the list)
            rank_mean_([flat])
            gs = list(flat.view(len(grads), rows.numel(), -1))
        else:
            gs = [g.index_select(0, rows).float() for g in grads]
            rank_mean_(gs)                # every rank gets the same bits
        if opt.step_rows(rows, step, substep=micro + 1, g_override=gs,
                         lr_mult=self.head_lrmult):
            # as the row step does on its own gradients; left in place when
            # its magnitude guard trips (the full step then sees the spike)
            _zero_rows(grads, rows)

    def _micro_split(self, opt, step, micro, sync, rows, rows_s, ns):
        """micro_step for an optimizer with short tables: those step (and
        average) the due rows they hold, rows_s."""
        if not sync:
            opt.step_rows(rows, step, substep=micro + 1,
                          lr_mult=self.head_lrmult, rows_short=rows_s)
            return
        from train.optim import rank_mean_
        ps = opt.params
        if any(p.grad is None for p in ps):
            return
        grads = [p.grad for p in ps]
        gs = [None] * len(grads)
        flats, plain = [], []
        for ks, short in self._groups(opt, ns):
            r = rows_s if short else rows
            sub = [grads[k] for k in ks]
            flat = _rows_flat(sub, r)
            if flat is not None:
                flats.append(flat)
                for k, v in zip(ks, flat.view(len(ks), r.numel(), -1)):
                    gs[k] = v
            else:
                for k in ks:
                    gs[k] = grads[k].index_select(0, r).float()
                    plain.append(gs[k])
        rank_mean_(flats + plain)
        if opt.step_rows(rows, step, substep=micro + 1, g_override=gs,
                         lr_mult=self.head_lrmult, rows_short=rows_s):
            for ks, short in self._groups(opt, ns):
                _zero_rows([grads[k] for k in ks], rows_s if short else rows)

    def _tail_split(self, opt, step, ns):
        """full_step_pre for an optimizer with short tables."""
        groups = [(ks, self._cut("tail", ns) if short else self.r_tail)
                  for ks, short in self._groups(opt, ns)]
        acc = self.tail_acc.get(id(opt))
        if acc is None:
            acc = [None] * len(opt.params)
            bufs = []
            for ks, r in groups:
                ps = [opt.params[k] for k in ks]
                if _same_rows(ps):
                    buf = torch.zeros(len(ks), r.numel(), ps[0].shape[1],
                                      dtype=torch.float32,
                                      device=ps[0].device)
                    for k, v in zip(ks, buf):
                        acc[k] = v
                    bufs.append(buf)
                else:
                    for k, p in zip(ks, ps):
                        acc[k] = torch.zeros(r.numel(), p.shape[1],
                                             dtype=torch.float32,
                                             device=p.device)
                    bufs.append(None)
            self.tail_acc[id(opt)] = acc
            self.tail_buf[id(opt)] = bufs
        bufs = self.tail_buf[id(opt)]
        grads = [p.grad for p in opt.params]
        for (ks, r), buf in zip(groups, bufs):
            sub = [grads[k] for k in ks]
            flat = (_rows_flat(sub, r)
                    if buf is not None and all(g is not None for g in sub)
                    else None)
            if flat is not None:
                buf.view(-1, buf.shape[-1]).add_(flat)
                _zero_rows(sub, r)
                continue
            for k in ks:
                if grads[k] is None:
                    continue
                acc[k] += grads[k].index_select(0, r).float()
                grads[k].index_fill_(0, r, 0)
        if step % 2 == 1:
            opt.step_rows(self.r_tail, step, substep=99, g_override=acc,
                          rows_short=groups[1][1])
            for t in acc:
                t.zero_()

    def full_step_pre(self, opt, step: int):
        """At the full step, AFTER the skip guard, BEFORE opt.step(): move
        the h8 tier's grads into the cross-step accumulator (so opt.step
        skips them) and step them on odd steps."""
        if self.r_tail is None:
            return
        ns = self._short(opt)
        if ns is not None:
            self._tail_split(opt, step, ns)
            return
        acc = self.tail_acc.get(id(opt))
        if acc is None:
            if _same_rows(opt.params):
                # one [tables, rows, D] buffer: its slices are the list
                buf = torch.zeros(len(opt.params), self.r_tail.numel(),
                                  opt.params[0].shape[1],
                                  dtype=torch.float32,
                                  device=opt.params[0].device)
                acc = list(buf)
                self.tail_buf[id(opt)] = buf
            else:
                acc = [torch.zeros(self.r_tail.numel(), p.shape[1],
                                   dtype=torch.float32, device=p.device)
                       for p in opt.params]
            self.tail_acc[id(opt)] = acc
        grads = [p.grad for p in opt.params]
        buf = self.tail_buf.get(id(opt))
        flat = (_rows_flat(grads, self.r_tail)
                if buf is not None and all(g is not None for g in grads)
                else None)
        if flat is not None:
            # every table in one gather, one add and one zeroing
            buf.view(-1, buf.shape[-1]).add_(flat)
            _zero_rows(grads, self.r_tail)
        else:
            for pi, p in enumerate(opt.params):
                if p.grad is None:
                    continue
                acc[pi] += p.grad.index_select(0, self.r_tail).float()
                p.grad.index_fill_(0, self.r_tail, 0)   # no host upload
        if step % 2 == 1:
            opt.step_rows(self.r_tail, step, substep=99, g_override=acc)
            buf = self.tail_buf.get(id(opt))
            if buf is not None:
                buf.zero_()
            else:
                for t in acc:
                    t.zero_()
