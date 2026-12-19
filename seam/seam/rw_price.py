"""Wiring balance by PRICES: one rule that shapes the in-degree profile of
any tracked edge table (the drive table a1, the read table a2, the gate),
used by the second-order swap test (seam/swap_test.py decide(price=...)).

An ARCHITECTURE change, OFF by default (cfg.rw_price_kind =
""): with it off nothing here runs in a refresh except the logged profile
readout (profile_stats), and every table's refresh is bit for bit the one
without it.

WHY. The rewiring is rich-get-richer: a would-be edge i -> n earns
nomination and evidence only where target n is already driven, in
proportion to n's in-degree, so the tables collapse onto hubs (a1: the
1,024 most-targeted neurons held 97.8% of the edges after 26,000 steps of
the recipe at 24 layers; the gate: the top 100 targets 65-68%). The hard
in-degree cap (cfg.sm_indeg_cap, sm_rewire.refresh) stops that but forces
a FLAT profile, which is a pathology too (val 0.045 worse at 24 layers,
step 1,300). The owner's prior is a profile near ZIPF'S LAW: in-degree
~ rank^-s with s near 1.

WHAT. Every target t of a table (a neuron for a1 / a2, a feature for the
gate) carries a price lam_t, a function of the table's integer in-degree
counts. The swap test compares a shadow's predicted gain per evidence
window with the saliency per window of the live edge it would replace;
with prices a swap that moves an edge from target o to target n needs

    log(gain_n / window) - log(saliency_o / window) > lam_n - lam_o

instead of > 0, i.e. gain and saliency are each multiplied by exp(-lam) of
their target before the row picks its best shadow, its weakest live edge
and compares them. UNITS: lam is in nats of the gain / saliency RATIO,
which is dimensionless (both are losses of the same row over the same
tokens), so one price means the same thing in a row of a frequent feature
and of a rare one, and in every table. (An additive shift of the gain,
the textbook dual of a linear program, is in loss units, which differ by
orders of magnitude between rows; a shift of the significance threshold
t0 acts on a per-shadow filter, not on the exchange, and cannot make an
edge INTO an over-used target cheaper to drop.) Only price DIFFERENCES
enter a decision. Significance (G^2 > t0^2 F) is not touched: a price
re-orders and re-thresholds significant shadows, it never promotes an
insignificant one. The hard cap is the limit lam = +inf on targets over
the cap.

The prices are the dual variables of a load-balancing program: maximise
the summed predicted gain subject to in-degree constraints deg_t <=
target_t (kind "zipf" with rw_price_eta: dual ascent, the price of an
over-used target rises until the constraint holds), or the marginal cost
of a convex penalty on the degrees (rw_price_beta: lam_t = beta x
d/d deg_t of KL(deg || target) = beta log(deg_t / target_t) + const; with
a flat target that penalty is deg log deg, kind "util", which needs no
target profile). With e_t = log((deg_t + 1) / (target_t + 1)):

    lam_t = beta e_t + I_t,     I_t <- clip(I_t + (eta / R) e_t)

per refresh step (R = refresh_every steps = one sweep over the table's
rows, so eta is the integral gain per sweep), both clipped to
[0, rw_price_max] (only over-use is priced), or to [-max, max] with
rw_price_neg (under-used targets are subsidised).

  kind "zipf": target_t = total x r_t^-s / Z, r_t the MID-RANK of t by
    current in-degree (1 + #targets with a larger count + half the ties)
    and Z = sum_{r=1..n} r^-s. s = rw_price_s: 0 = flat, 1 = Zipf. The
    target is a function of the SHAPE of the sorted profile only: the
    model stays free to choose WHICH targets are the big ones, and a
    profile that already has the shape is priced at 0 everywhere.
    Stability of a rank-based target: ranks move, but the target is
    smooth in the rank (r^-s), exact ties share one mid-rank (equal
    counts get equal prices, independent of sort order), and a target
    that falls in rank sees a smaller target, hence a HIGHER price at
    the same degree -- the feedback is toward the shape, and among the
    first few ranks it breaks symmetry in favour of the incumbent (the
    second of two near-equal hubs is charged log 2^s more).
  kind "util": target_t = the mean in-degree for every t, signed prices,
    no state: lam_t = beta log((deg_t + 1) / (mean + 1)), the marginal
    cost of beta x sum deg log deg. No profile is asked for; beta sets
    how concave the value of one more edge into a target is.

STATE. beta alone is STATELESS (a function of the table). eta > 0 keeps
I_t in a persistent per-block buffer ({a1,a2,gate}_price, in the
checkpoint).

THE ABSORBING STATE. A target that is never driven is never nominated,
and a negative price cannot help it: prices act on significant shadows,
and a shadow on a target that never fires earns no evidence.
rw_price_seed = k > 0 reserves up to k EMPTY reservoir buckets per due row
at each admission for under-used targets, drawn with probability
proportional to max(0, floor(target_t) - deg_t) by a hash of (row, step,
table, bucket) (seed_nominees). They carry the smallest sampling key, so
they only take shadow slots the race's own nominees leave, and are
promoted only by their own evidence through the unchanged test.

RANK IDENTITY (every rank must hold the same wiring; bench/rank_check.py). Everything a decision reads is a
function of (a) the integer in-degree counts of the table itself, taken
by an integer index_add (order-independent) once per refresh BEFORE its
swaps, (b) the state I, which is updated from (a) alone by elementwise
float64 / fp32 arithmetic (no reduction over a GPU-ordered set: the
normaliser Z is a host constant of (n, s), the total is an integer sum),
and (c) hashes of (row, step). No rank-local statistic enters, and
nothing is drawn from RNG state, so every rank computes the same prices
from the same wiring without a broadcast. As with the cap, all swaps of
one refresh are priced against the counts before it; wiring changes only
there, between steps.

MEASURED: the docstring of sm_rewire.refresh carries the fast-loop
results.
"""

from __future__ import annotations

import math

import torch

KINDS = ("", "zipf", "util")
TABLES = ("a1", "a2", "gate", "wq")


def on(cfg, table: str) -> bool:
    """Is table `table` priced under cfg?"""
    tabs = str(getattr(cfg, "rw_price_tables", "")).split(",")
    return bool(getattr(cfg, "rw_price_kind", "")) and table in tabs


def stateful(cfg) -> bool:
    return (getattr(cfg, "rw_price_kind", "") == "zipf"
            and float(getattr(cfg, "rw_price_eta", 0.0)) > 0)


def init_state(block, cfg, table: str, n_targets: int, device) -> None:
    """The integral term's buffer {table}_price [n_targets] fp32
    (persistent: in the checkpoint), only where the rule keeps state."""
    if on(cfg, table) and stateful(cfg):
        block.register_buffer(table + "_price", torch.zeros(
            n_targets, dtype=torch.float32, device=device), persistent=True)


@torch.no_grad()
def indegree(tables, n_targets: int, first: int = 0) -> torch.Tensor:
    """[L, n_targets] int64: per table, the live edges into each target
    (slots >= `first`: the gate's identity slot is not an edge). Integer
    counts of the adjacency itself by index_add_ (not torch.bincount: on
    CUDA it reads the ids' min / max back to the host), so bitwise the
    same on every rank and independent of summation order."""
    out = []
    for adj in tables:
        if (adj.is_cuda and adj.dtype == torch.int32 and adj.dim() == 2
                and n_targets <= 12288):
            # the same integer counts by a shared-memory histogram
            # (kernels/cuda/rewire_ops.cu id_hist; SEAM_REWIRE_OPS_REF=1
            # keeps index_add_): ~3.5 ms -> well under 1 per [1.18M, 128]
            # table, every step for the priced drive table
            from seam.kernels import rewire_ops
            e = rewire_ops.ext()
            if e is not None:
                out.append(e.id_hist(adj.contiguous(), int(first),
                                     int(n_targets)))
                continue
        t = adj[:, first:].reshape(-1).long()
        out.append(torch.zeros(n_targets, device=t.device, dtype=torch.int64)
                   .index_add_(0, t, torch.ones_like(t)))
    return torch.stack(out)


@torch.no_grad()
def midrank(cnt: torch.Tensor) -> torch.Tensor:
    """[L, n] float64: each target's rank by count, largest first, 1-based,
    exact ties sharing the mean of their ranks. A function of the integer
    counts alone (two binary searches in the sorted counts): no dependence
    on how a sort orders ties."""
    asc = cnt.sort(dim=1).values
    n = cnt.shape[1]
    hi = torch.searchsorted(asc, cnt, right=True)        # #(<= c)
    lo = torch.searchsorted(asc, cnt, right=False)       # #(< c)
    return (n - hi).double() + ((hi - lo).double() + 1.0) * 0.5


_ZNORM = {}


def zipf_norm(n: int, s: float) -> float:
    """Z = sum_{r=1..n} r^-s, on the host in fp64 (a constant of (n, s))."""
    key = (int(n), float(s))
    z = _ZNORM.get(key)
    if z is None:
        z = float(torch.arange(1, n + 1, dtype=torch.float64)
                  .pow(-float(s)).sum()) if s != 0 else float(n)
        _ZNORM[key] = z
    return z


@torch.no_grad()
def target(cnt: torch.Tensor, kind: str, s: float) -> torch.Tensor:
    """[L, n] float64 target in-degree per target (module docstring)."""
    tot = cnt.sum(1, keepdim=True).double()
    n = cnt.shape[1]
    if kind == "util" or s == 0:
        return (tot / n).expand(-1, n)
    return tot * midrank(cnt).pow(-float(s)) / zipf_norm(n, s)


@torch.no_grad()
def prices(cnt: torch.Tensor, cfg, state=None, step_frac: float = 1.0):
    """(lam [L, n] fp32, tgt [L, n] float64) from the counts; `state`: the
    per-layer integral buffers (updated in place) or None. step_frac =
    1 / refresh_every: the share of a sweep one refresh step is."""
    kind = cfg.rw_price_kind
    beta, eta = float(cfg.rw_price_beta), float(cfg.rw_price_eta)
    pmax = float(cfg.rw_price_max)
    signed = kind == "util" or bool(cfg.rw_price_neg)
    lo = -pmax if signed else 0.0
    tgt = target(cnt, kind, float(cfg.rw_price_s))
    e = torch.log((cnt.double() + 1.0) / (tgt + 1.0))
    lam = (beta * e).float()
    if state is not None and kind == "zipf" and eta > 0:
        de = (eta * step_frac * e).float()
        for li, buf in enumerate(state):
            buf.add_(de[li]).clamp_(lo, pmax)
        lam = lam + torch.stack(list(state))
    return lam.clamp_(lo, pmax), tgt


_SLOPE_R = {}


def _slope_ranks(n: int, device) -> torch.Tensor:
    key = (n, str(device))
    r = _SLOPE_R.get(key)
    if r is None:
        k = torch.arange(0, int(4 * math.log2(max(2, n))) + 1,
                         dtype=torch.float64)
        r = torch.unique(torch.round(2.0 ** (k / 4)).long().clamp_(1, n))
        r = r.to(device)
        _SLOPE_R[key] = r
    return r


@torch.no_grad()
def profile_stats(cnt: torch.Tensor, stats: dict) -> None:
    """In-degree profile readout into `stats` (0-dim tensors):
    indeg_top1pct = the share of edges on the 1% most-targeted targets
    (mean over layers; 0.01 = flat; Zipf s = 1 over 32,768 targets: 0.58),
    indeg_max_x = the largest in-degree over the mean (max over layers),
    indeg_zero = the share of targets with no in-edge, indeg_slope = the
    least-squares slope of log in-degree against log rank over
    log-spaced ranks (4 per octave, so every decade of rank weighs the
    same) among targets with an in-edge (mean over layers; -1 = Zipf,
    0 = flat, more negative = more concentrated)."""
    n = cnt.shape[1]
    k = max(1, n // 100)
    tot = cnt.sum(1).double().clamp_min(1.0)
    srt = cnt.sort(dim=1, descending=True).values
    stats["indeg_top1pct"] = (srt[:, :k].sum(1).double() / tot).mean()
    stats["indeg_max_x"] = (srt[:, 0].double() * n / tot).max()
    stats["indeg_zero"] = (cnt == 0).double().mean()
    r = _slope_ranks(n, cnt.device)
    y = srt[:, r - 1].double()
    w = (y > 0).double()
    x = torch.log(r.double())[None, :].expand_as(y)
    y = torch.log(y.clamp_min(1.0))
    sw = w.sum(1).clamp_min(1.0)
    mx, my = (w * x).sum(1) / sw, (w * y).sum(1) / sw
    cov = (w * (x - mx[:, None]) * (y - my[:, None])).sum(1)
    var = (w * (x - mx[:, None]) ** 2).sum(1).clamp_min(1e-12)
    stats["indeg_slope"] = (cov / var).mean()


@torch.no_grad()
def price_stats(lam: torch.Tensor, cnt: torch.Tensor, stats: dict) -> None:
    """price_abs = mean |price| over targets, price_edge = mean |price|
    over live edges (count-weighted), price_top = the largest price."""
    a = lam.double().abs()
    stats["price_abs"] = a.mean()
    stats["price_edge"] = ((a * cnt.double()).sum()
                           / cnt.sum().double().clamp_min(1.0))
    stats["price_top"] = lam.max().double()


def _mix(h: torch.Tensor) -> torch.Tensor:
    h = (h ^ (h >> 31)) * 0x7FB5D329728EA185
    h = (h ^ (h >> 27)) * 0x1B03738712FAD5C9
    return (h ^ (h >> 33)) & ((1 << 40) - 1)


_SEED_KEY = 1 << 31        # the smallest positive pack key (fp32 bits = 1)


@torch.no_grad()
def seed_nominees(res: torch.Tensor, cnt: torch.Tensor, tgt: torch.Tensor,
                  k: int, step: int, salt: int, stats=None) -> None:
    """Reserve up to k EMPTY reservoir buckets per row for under-used
    targets (module docstring, THE ABSORBING STATE). res [L * nr, P] int64
    (rows of layer l in block l), cnt / tgt [L, n]. A bucket's target is
    the one whose cumulative integer weight w_t = max(0, floor(tgt_t) -
    cnt_t) first exceeds hash(row, step, salt, bucket) mod sum w: integer
    arithmetic on the counts and a hash, so identical on every rank. The
    pack carries the smallest positive key, so admission ranks every
    raced nominee first."""
    L, n = cnt.shape
    nrow, P = res.shape
    nr = nrow // L
    w = (tgt.floor().long() - cnt).clamp_min(0)
    # one 1-D cumulative weight over every layer's targets (exact int64;
    # a per-row [n] table would be rows x n): layer l owns the interval
    # [base_l, base_l + tot_l)
    cw = w.reshape(-1).cumsum(0)
    end = cw.view(L, n)[:, -1]
    base = end - w.sum(1)
    tot = w.sum(1)
    empty = res == 0
    take = empty & (empty.long().cumsum(1) <= int(k))
    idx = torch.arange(nrow * P, device=res.device,
                       dtype=torch.int64).view(nrow, P)
    h = _mix(idx * 2654435761 + int(step) * 805459861
             + (int(salt) + 1) * 0x2545F491)
    lay = torch.arange(nrow, device=res.device) // nr
    u = base[lay][:, None] + torch.remainder(h, tot[lay].clamp_min(1)[:, None])
    ids = (torch.searchsorted(cw, u, right=True)
           - lay[:, None] * n).clamp_(0, n - 1)
    take &= (tot[lay] > 0)[:, None]
    res.copy_(torch.where(take, _SEED_KEY | ids, res))
    if stats is not None:
        stats["seeded"] = stats.get("seeded", 0) + take.sum()


class Pricer:
    """One table's prices for one refresh: built from the table's counts
    BEFORE the refresh's swaps, then gathered per (row, slot)."""

    def __init__(self, cfg, table: str, blocks, adjs, n_targets: int,
                 nr: int, first: int = 0, stats=None,
                 need_cnt: bool = False, extra_cnt=None):
        """extra_cnt: None, or [L, n_targets] int64 in-edges of rows the
        tables no longer hold (the read table's inert rows under
        cfg.sm_read_core_rows, seam/sm_read.py), added to the counts."""
        self.cfg, self.table, self.n, self.nr = cfg, table, n_targets, nr
        self.active = on(cfg, table)
        self.lam = self.tgt = self.cnt = None
        if self.active or stats is not None or need_cnt:
            self.cnt = indegree(adjs, n_targets, first)
            if extra_cnt is not None:
                self.cnt = self.cnt + extra_cnt
        if stats is not None:
            profile_stats(self.cnt, stats)
        if self.active:
            state = ([getattr(b, table + "_price") for b in blocks]
                     if stateful(cfg) else None)
            self.lam, self.tgt = prices(
                self.cnt, cfg, state, 1.0 / max(1, cfg.refresh_every))
            if stats is not None:
                price_stats(self.lam, self.cnt, stats)
            L = self.cnt.shape[0]
            self._lay = (torch.arange(L * nr, device=self.cnt.device)
                         // nr)[:, None] * n_targets
            self._flat = self.lam.reshape(-1)

    def at(self, ids: torch.Tensor) -> torch.Tensor:
        """Prices of the targets `ids` [L * nr, k] (row r is layer
        r // nr)."""
        return self._flat[self._lay + ids.long()]

    def refuse(self, res, live_ids, step: int, salt: int,
               stats=None) -> None:
        """PRICED ADMISSION (cfg.rw_price_adm): a raced nominee on target
        n is discarded with probability 1 - exp(-max(0, lam_n - lam_o)),
        lam_o the lowest price among the row's live targets (the best
        case of the swap it could ever make), by a hash of (row, bucket,
        step, table): the soft form of the cap's refusal of nominees
        into capped neurons. Without it a priced table's shadow slots
        fill with candidates the test will not promote and its swap rate
        collapses (sm_rewire.refresh, MEASURED). Rank-identical: prices
        and a hash."""
        if not (self.active and res is not None
                and getattr(self.cfg, "rw_price_adm", False)):
            return
        nrow, P = res.shape
        nid = (res & ((1 << 30) - 1)).clamp_max(self.n - 1)
        dl = (self.at(nid) - self.at(live_ids).min(1, keepdim=True).values) \
            .clamp_min(0)
        idx = torch.arange(nrow * P, device=res.device,
                           dtype=torch.int64).view(nrow, P)
        u = _mix(idx * 2654435761 + int(step) * 805459861
                 + (int(salt) + 101) * 0x2545F491).float() * 2.0 ** -40
        out = (res > 0) & (u >= torch.exp(-dl))
        if stats is not None:
            stats["adm_priced_out"] = stats.get("adm_priced_out", 0) \
                + out.sum()
        res.masked_fill_(out, 0)

    def seed(self, res, step: int, salt: int, stats=None) -> None:
        k = int(getattr(self.cfg, "rw_price_seed", 0) or 0)
        if self.active and k > 0 and res is not None:
            seed_nominees(res, self.cnt, self.tgt, k, step, salt, stats)
