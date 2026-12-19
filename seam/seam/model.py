"""Model assembly. Startup asserts the analytic parameter count exactly.

Two parity-code tables are held as non-persistent buffers in packed form
([m, d/32] int32 bits, the only representation the kernels read):
`phi_table` for attention (shared by every layer) and `sign_table` for the
readout densify, sampled from different seeds so unembed crosstalk is
independent of attention crosstalk. Their seed matrices (`hash_M*`) are
persisted so a checkpoint pins its codes.
"""

from __future__ import annotations


import torch
import torch.nn.functional as F
from torch import nn

from seam import hash as seam_hash
from seam import embedding, init
from seam.config import SeamConfig
from seam.reference.block import DIAG_NAMES, Block
from seam.reference.unembed import ce_loss, unembed_logits
from seam.heads import VMAP_STATS


def _expected_active(cnt: torch.Tensor, K: int, m: int) -> torch.Tensor:
    """E[active inputs | >= 1 active] for in-degrees cnt (fp64), under
    equal firing rates K / m: lambda / (1 - exp(-lambda)) (the hub
    readout's prediction of a driven neuron's active fan-in)."""
    lam = cnt.double() * (float(K) / float(m))
    return torch.where(lam > 1e-9,
                       lam / (-torch.expm1(-lam)).clamp_min(1e-300),
                       torch.ones_like(lam))

def _rw_stats(stats: dict, prefix: str, layers: int = 1) -> dict:
    """Admission / promotion counters (gate_rewire._stat_add) -> logged
    ratios, one host sync. ins_per_adm_row: shadows refilled per admitting
    row (the legacy cap is 2); tracked_share: reservoir winners discarded
    as already tracked (6.1); t_lt1 / t_eq0: shadow slots with t < 1 / t == 0
    (worthless / no evidence); swap_rate / sig_rows: swaps and rows with a
    significant shadow per due row; pairs / pairs_ge2 / pairs_ge4: swaps a
due row would make without the per-refresh limit (mean, share of rows
with >= 2, >= 4; swap_test.decide); gain: mean predicted gain per window
    of the swaps made, wnew: their mean install |w| (seam/swap_test.py).
    The a1, a2 and gate tables (rw_price.profile_stats, one readout for
    every table): indeg_top1pct, the share of the table's edges on its 1%
    most-targeted targets, indeg_max_x, the largest in-degree over the
    mean, indeg_zero, the share of targets with no in-edge, and
    indeg_slope, the log-log slope of in-degree against rank (-1 = Zipf's
    law); with prices, price_abs / price_edge / price_top and price_veto /
    price_shift / price_new = swaps stopped / re-directed / added by the
    prices per swap of the unpriced test; seeded: reserved nominees per
    admitting row); a1 only, with cfg.sm_indeg_cap also icap_neurons
    (neurons at or over the cap, per layer), icap_veto (significant
    shadows the cap vetoed / significant shadows) and icap_adm_refused
    (nominees discarded per admitting row)."""
    v = {k: float(x) for k, x in stats.items()}
    g = lambda k: v.get(k, 0.0)
    out = {f"{prefix}_rw/swaps": g("swaps")}
    if g("adm_rows"):
        out[f"{prefix}_rw/ins_per_adm_row"] = g("adm_inserted") / g("adm_rows")
        out[f"{prefix}_rw/winners_per_row"] = g("adm_winners") / g("adm_rows")
    if g("adm_winners"):
        out[f"{prefix}_rw/tracked_share"] = g("adm_tracked") / g("adm_winners")
    if g("sh_slots"):
        out[f"{prefix}_rw/t_lt1"] = g("sh_t_lt1") / g("sh_slots")
        out[f"{prefix}_rw/t_eq0"] = g("sh_t_eq0") / g("sh_slots")
    if g("test_rows"):
        out[f"{prefix}_rw/swap_rate"] = g("swaps") / g("test_rows")
        out[f"{prefix}_rw/sig_rows"] = g("sig_rows") / g("test_rows")
        out[f"{prefix}_rw/pairs"] = g("pairs_sum") / g("test_rows")
        out[f"{prefix}_rw/pairs_ge2"] = g("pairs_ge2") / g("test_rows")
        out[f"{prefix}_rw/pairs_ge4"] = g("pairs_ge4") / g("test_rows")
    if g("swaps"):
        out[f"{prefix}_rw/gain"] = g("gain_sum") / g("swaps")
        out[f"{prefix}_rw/wnew"] = g("wnew_sum") / g("swaps")
    for k in ("indeg_top1pct", "indeg_max_x", "indeg_zero", "indeg_slope",
              "price_abs", "price_edge", "price_top"):
        if k in v:
            out[f"{prefix}_rw/{k}"] = v[k]
    if "price_base" in v:
        b = max(1.0, g("price_base"))
        out[f"{prefix}_rw/price_veto"] = g("price_veto") / b
        out[f"{prefix}_rw/price_shift"] = g("price_shift") / b
        out[f"{prefix}_rw/price_new"] = g("price_new") / b
    if "adm_priced_out" in v and g("adm_rows"):
        out[f"{prefix}_rw/adm_priced_out"] = (g("adm_priced_out")
                                              / g("adm_rows"))
    if "floored" in v and g("test_rows"):
        # live slots whose curvature the floor raised, per due row
        # (cfg.rw_sal_floor; swap_test.decide)
        out[f"{prefix}_rw/floored"] = g("floored") / g("test_rows")
    if "racew_top" in v:
        out[f"{prefix}_rw/racew_top"] = v["racew_top"]
    if "seeded" in v and g("adm_rows"):
        out[f"{prefix}_rw/seeded"] = g("seeded") / g("adm_rows")
    if "icap_neurons" in v:
        out[f"{prefix}_rw/icap_neurons"] = v["icap_neurons"] / max(
            1.0, float(layers))
        if g("sig_slots"):
            out[f"{prefix}_rw/icap_veto"] = g("veto_slots") / g("sig_slots")
        if g("adm_rows"):
            out[f"{prefix}_rw/icap_adm_refused"] = (g("adm_refused")
                                                    / g("adm_rows"))
    return {k: round(x, 5) for k, x in out.items()}



def _nom_stats(nid):
    """Hub statistics of the gate's nomination field (reservoir ids, -1 =
    empty): {n, uniq_frac, top16_share}, or None when it is empty. The
    same numbers as the masked select + unique(return_counts) + topk of
    the counts, from fixed-size tensors with ONE read-back (those would
    be ~5 host syncs every step): sorted ids, run starts among the
    valid ones, run lengths by index_add."""
    s_ = nid.reshape(-1).sort().values
    ok = s_ >= 0
    start = ok.clone()
    start[1:] &= s_[1:] != s_[:-1]
    run = (start.long().cumsum(0) - 1).clamp_min(0)
    cnt = torch.zeros(s_.numel(), device=s_.device,
                      dtype=torch.long).index_add_(0, run, ok.long())
    kk = min(16, s_.numel())
    nv, nu, t16 = torch.stack([ok.sum(), start.sum(),
                               cnt.topk(kk).values.sum()]).tolist()
    if not nv:
        return None
    return {"n": int(nv), "uniq_frac": round(nu / nv, 4),
            "top16_share": round(t16 / nv, 4)}

class SeamModel(nn.Module):
    def __init__(self, cfg: SeamConfig):
        """cfg.embed_n_ids (and, with learned meta-latents, cfg.embed_width)
        are filled from the embedding tables."""
        super().__init__()
        self.cfg = cfg
        from seam.kernels import selmode
        import os as _os
        if cfg.pos_sel:                 # before any kernel is built
            selmode.set_mode(cfg.pos_sel)
        elif _os.environ.get("SEAM_POS_SEL"):
            # a mode forced from the environment (tests/test_pos_sel.py)
            cfg.pos_sel = _os.environ["SEAM_POS_SEL"]
        if cfg.pos_ste:
            _os.environ["SEAM_POS_STE"] = "1"
        tables = embedding.build_tables(cfg)
        E = tables.supports.shape[1]
        cfg.embed_n_ids = int(tables.n_ids)
        if cfg.embed_width == 0 and cfg.embed_metas:
            cfg.embed_width = E
        if E != cfg.embed_width_eff or not E < (cfg.K_core if cfg.attn_heads
                                                 else cfg.K):
            raise ValueError(f"embedding width {E}: cfg.embed_width = "
                             f"{cfg.embed_width}, K = {cfg.K}")
        M = seam_hash.sample_M(cfg.seed_unembed_hash, cfg.unembed_d_eff,
                              cfg.r, m=cfg.m)
        self.register_buffer("hash_M", M, persistent=True)
        Mp = seam_hash.sample_M(cfg.seed_phi, cfg.d, cfg.r, m=cfg.m)
        self.register_buffer("hash_M_phi", Mp, persistent=True)
        self.register_buffer("sign_table", seam_hash.packed_table(M, cfg.m),
                             persistent=False)
        self.register_buffer("phi_table", seam_hash.packed_table(Mp, cfg.m),
                             persistent=False)
        self.register_buffer("embed_supports", tables.supports,
                             persistent=True)
        self.register_buffer("embed_slot_offset", tables.slot_offset,
                             persistent=False)
        if tables.meta_ids is not None:
            # the meta features' ids (seam/meta_rewire.py's candidates)
            self.register_buffer("meta_ids", tables.meta_ids,
                                 persistent=True)

        g = torch.Generator().manual_seed(cfg.seed_init)
        self.embed_values = nn.Parameter(
            init.init_embed_values(cfg, g) if tables.values is None
            else init._cast(tables.values, cfg))
        self.blocks = nn.ModuleList(Block(cfg, g, layer=i)
                                    for i in range(cfg.L))
        if cfg.evict_dump:
            self._evict_E = None
            self._evict_dep = None    # cfg.evict_fused deposit list
            for b in self.blocks:
                # __dict__ assignment dodges nn.Module.__setattr__'s
                # submodule registration (a model<->block cycle would
                # recurse in state_dict)
                b.__dict__["evict_ref"] = self
        self.final_gain = nn.Parameter(init.init_gain(cfg))
        self.w_u = nn.Parameter(init.init_wu(cfg, g))
        if cfg.attn_heads and cfg.copy_readout:
            # copy readout (seam/heads.py): logit(v) += beta_h x_hat of
            # the attention feature (own event of v, head h)
            from seam.heads import tok_of_core
            self.copy_beta = nn.Parameter(torch.zeros(cfg.attn_heads))
            self.register_buffer("tok_of_core",
                                 tok_of_core(tables.supports, cfg.m_core),
                                 persistent=False)

        if cfg.ws_rank:
            # the linear workspace (seam/workspace.py): E, R, s shared by
            # every layer (each block's A_l is its own); drawn from a
            # generator of their own, after every other parameter
            from seam import workspace as _ws
            E_, R_, s_ = _ws.init_params(cfg)
            self.ws_E = nn.Parameter(E_)
            self.ws_R = nn.Parameter(R_)
            if s_ is not None:
                self.ws_s = nn.Parameter(s_)
            for b in self.blocks:
                b.__dict__["ws_ref"] = self

        if cfg.meta_rewire or cfg.meta_hide:
            # learned token -> meta memberships (seam/meta_rewire.py); a
            # plain object: its evidence tables are not checkpointed
            from seam.meta_rewire import MetaRewire
            if tables.meta_ids is None or not cfg.attn_heads:
                raise ValueError("meta_rewire needs meta features at a "
                                 "1-token window and head attention")
            self.__dict__["meta_rw"] = MetaRewire(self, cfg)

        n_params = sum(p.numel() for p in self.parameters())
        expected = cfg.analytic_param_count()
        assert n_params == expected, \
            f"param count {n_params} != analytic {expected}"

        # canonical gate-tracking form, at construction AND after any load
        self._canonicalize_gate_tracking()

        def _post_load(module, keys):
            missing = getattr(keys, "missing_keys", [])
            if any(k.endswith("hash_M") for k in missing):
                raise RuntimeError("checkpoint has no seed matrix (hash_M): "
                                   "its codes cannot be reproduced")
            # LOAD direction: restore adj from the loaded mirror -- only if
            # the checkpoint actually carried adj_track (an inference-slim
            # export without it keeps this process's init). Exact-suffix
            # match: endswith("adj_track") would also match the QK stacks'
            # "qk_adj_track(_q)" keys.
            loaded_tr = not any(k.split(".")[-1] == "adj_track"
                                for k in missing)
            module._canonicalize_gate_tracking(restore_adj=loaded_tr)
        self.register_load_state_dict_post_hook(_post_load)

    @property
    def wiring_frozen(self) -> bool:
        """The rewiring bookkeeping has been dropped (seam/wiring_freeze.py;
        set by train.py at the first step whose swap allowance is 0, or by
        loading a checkpoint written after it)."""
        from seam.wiring_freeze import is_frozen
        return len(self.blocks) > 0 and is_frozen(self.blocks[0])

    @classmethod
    def from_state_dict(cls, cfg: SeamConfig, sd: dict) -> "SeamModel":
        """Build from a checkpoint's config + model state and load it."""
        model = cls(cfg)
        model.load_state_dict(sd, strict=False)
        return model

    # ------------------------------------------------------------------
    # gate wiring
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _canonicalize_gate_tracking(self, restore_adj: bool = False):
        """Establish the two adj_track invariants the fused CUDA backward
        relies on (kernels/cuda/gate_bwd.cu):

        1. LIVE MIRROR: adj_track[:, :D] == adj, column-for-column.
        2. SORTED SHADOW: adj_track[:, D:] ascending (gate_rewire.sort_shadow),
           which is what makes tracked evidence cost log(C) per survivor.

        restore_adj (LOAD DIRECTION): `adj` is a NON-PERSISTENT buffer; the
        checkpoint carries the trained wiring ONLY as the adj_track live
        mirror, so on load the copy runs tr[:, :D] -> adj. (The init
        direction on load would silently re-randomize the MLP wiring of
        every resumed run -- measured 18.11 vs 3.21 val on one 10B
        checkpoint before this was fixed.) For frozen wiring the mirror
        equals the seeded init, so the copy is a no-op.
        """
        from seam.gate_rewire import sort_shadow
        D = self.cfg.mlp_delta
        for b in self.blocks:
            tr = getattr(b, "adj_track", None)
            if tr is None:
                continue
            if restore_adj:
                b.adj.copy_(tr[:, :D])
            else:
                tr[:, :D] = b.adj
            sort_shadow(D, tr, b.ev_track, b.ev2_track,
                        getattr(b, "grace", None),
                        age=getattr(b, "age_track", None))
            b._filt_fresh = False   # rebuilt lazily on the next forward

    def _gate_rewire_step(self, step: int) -> dict:
        """Gate Adam step + tracked-set refresh, BATCHED across layers.

        Per-layer refresh math cost 18% of throughput in collectives and
        launches; all layers' phase-row slices are flattened into ONE
        tensor per buffer kind: <= 3 collectives per step, one refresh call
        over [L*nrows, .] (row-parallel math, so layers batch as extra rows,
        which also hands each layer an independent swap coin). Admission
        fires every gate_admit_every-th refresh event so the reservoir
        observes a longer window per decision.
        """
        import torch.distributed as dist
        from seam.gate_rewire import refresh
        cfg = self.cfg
        out = {}
        t = step + 1
        lr_eff = cfg.gate_lr * getattr(self, "_lr_ratio", 1.0)
        # FOREACH gate Adam: multi-tensor ops run the same elementwise
        # arithmetic per tensor (bitwise) in ~7 fused launches total
        live = [blk for blk in self.blocks if blk.gadj.grad is not None]
        if live:
            with torch.no_grad():
                gfs = [blk.gadj.grad.float() for blk in live]
                ms = [blk.gadj_m for blk in live]
                vs = [blk.gadj_v for blk in live]
                torch._foreach_mul_(ms, 0.9)
                torch._foreach_add_(ms, gfs, alpha=0.1)
                torch._foreach_mul_(vs, 0.95)
                torch._foreach_addcmul_(vs, gfs, gfs, value=0.05)
                mh = torch._foreach_div(ms, 1 - 0.9 ** t)
                vh = torch._foreach_div(vs, 1 - 0.95 ** t)
                den = torch._foreach_sqrt(vh)
                torch._foreach_add_(den, 1e-8)
                upd = torch._foreach_div(mh, den)
                torch._foreach_add_([blk.gadj.data for blk in live], upd,
                                    alpha=-lr_eff)
            for blk in live:
                blk.gadj.grad = None
        if not cfg.rewire:
            return out          # frozen wiring: no tracked set exists
        blocks = [b for b in self.blocks
                  if getattr(b, "adj_track", None) is not None]
        if not blocks:
            return out
        R = max(1, cfg.refresh_every)
        m = cfg.m
        dev = blocks[0].gadj.device
        from seam.swap_test import due_rows
        rows = due_rows(m, R, step, dev)         # (cached; no host sync)
        if rows.numel() == 0:
            return out
        admit_now = (step // R) % max(1, cfg.gate_admit_every) == 0
        world = (dist.get_world_size()
                 if dist.is_available() and dist.is_initialized() else 1)

        from seam.kernels import rows_io
        # the due rows of every layer's buffers in one launch each
        # (kernels/rows_io: the same bytes as torch.cat of the gathers)
        cat = lambda nm: rows_io.cat([getattr(b, nm) for b in blocks], rows)
        with torch.no_grad():
            ev = cat("ev_track")
            ev2 = cat("ev2_track")
            if world > 1:
                dist.all_reduce(ev); dist.all_reduce(ev2)
                ev /= world; ev2 /= world
            ev.clamp_(-1e30, 1e30); ev2.clamp_(0, 1e30)
            adj = cat("adj")
            gadj = rows_io.cat([b.gadj.data for b in blocks], rows)
            tr = cat("adj_track")
            age = cat("age_track").float()
            nr = rows.numel()
            # each shadow target's mean live |gadj| (non-identity in-edges,
            # the layer's whole table): the swap test's install cap
            from seam.swap_test import cached_mean_abs
            D = cfg.mlp_delta
            wbs = []
            for li, b in enumerate(blocks):
                wb = cached_mean_abs(b, "gate", b.adj, b.gadj.data, m, 1,
                                     step, R)
                # tr's slice li is this layer's adj_track[rows]
                wbs.append(wb[tr[li * nr:(li + 1) * nr, D:].long()])
            wbar_shadow = torch.cat(wbs)
            mm = cat("gadj_m")
            mv = cat("gadj_v")
            res = grace = None
            if admit_now and getattr(blocks[0], "res_track", None) is not None:
                res = cat("res_track")
                if world > 1:
                    dist.all_reduce(res, op=dist.ReduceOp.MAX)
                grace = cat("grace")
                # hub statistics of the nomination field (what admission
                # argmaxes), logged at every admission
                from seam.kernels.nominate import unpack_reservoir
                nid, _ = unpack_reservoir(res)
                ns_ = _nom_stats(nid)
                if ns_ is not None:
                    out["nom_stats"] = ns_
            se = cfg.rw_stats_every
            stats = {} if se and step % se == 0 else None
            # the gate's in-degree profile readout and prices
            # (seam/rw_price.py): counts of adj before this refresh
            from seam import rw_price
            pr = rw_price.Pricer(cfg, "gate", blocks,
                                 [b.adj for b in blocks], m, nr, first=1,
                                 stats=stats)
            nE_ = int(getattr(cfg, "embed_n_ids", 0) or 0)
            if res is not None and getattr(cfg, "gate_free_only", False) \
                    and nE_:
                # cfg.gate_free_only: nominees on token / category ids are
                # discarded (an empty bucket is 0); after the rank MAX, so
                # every rank discards the same ones
                nid = res & ((1 << 30) - 1)
                res.masked_fill_((res > 0) & (nid < nE_), 0)
            pr.refuse(res, tr[:, 1:D], step, 0, stats)
            pr.seed(res, step, 0, stats)
            eg = getattr(self, "_edge_gate_opt", None)
            adj0 = adj.clone() if eg is not None else None
            ns, _ = refresh(adj, gadj, tr, ev, ev2, age, wbar_shadow, cfg,
                            step, getattr(self, "_total_steps", 10000),
                            world=world,
                            scale=float(getattr(self, "_tok_scale", 1.0)),
                            opt_state=(None if eg is not None else
                                       {"exp_avg": mm, "exp_avg_sq": mv}),
                            res=res, grace=grace, admit=admit_now,
                            stats=stats, price=pr if pr.active else None)
            if eg is not None:
                # --gate-opt edge: a swapped slot's EdgeAdam momentum is
                # zeroed (its second moment is the row x target prior, as
                # for every EdgeAdam table: zero_slots' contract)
                sw = adj != adj0
                for li in range(len(blocks)):
                    swl = sw[li * nr:(li + 1) * nr]
                    mom = eg.mom[li]
                    mr = mom[rows]
                    mr[swl] = 0
                    mom[rows] = mr
            if stats:
                out.update(_rw_stats(stats, "gate"))
            put = lambda nm, src: rows_io.put(
                [getattr(b, nm) for b in blocks], rows, src)
            put("adj", adj)
            rows_io.put([b.gadj.data for b in blocks], rows, gadj)
            put("adj_track", tr)
            put("ev_track", ev)
            put("ev2_track", ev2)
            put("age_track", age.to(blocks[0].age_track.dtype))
            put("gadj_m", mm)
            put("gadj_v", mv)
            if res is not None:
                put("res_track", res)
                put("grace", grace)
            for b in blocks:
                # bloom prefilter: rebuild only the rows this refresh
                # touched (the build kernel overwrites whole rows)
                if getattr(b, "_filt_fresh", False):
                    from seam.kernels import gate_cuda
                    gate_cuda.filter_build(b.adj_track, b.track_filter,
                                           rows=rows, D=cfg.mlp_delta)
        if ns:
            out["gate_swapped"] = ns
        return out

    # ------------------------------------------------------------------
    # K/Q wiring
    # ------------------------------------------------------------------

    def qk_rewire_step(self, step: int, qk_opt=None) -> dict:
        """K/Q adjacency rewiring pass (seam/qk_rewire.py), BETWEEN steps
        only (same contract as rewire_step). `qk_opt` is the g_q/g_k
        optimizer (EdgeAdam) and supplies the per-edge momentum tensors
        `.mom` for warm-started entries, ordered blocks.<l>.g_q,
        blocks.<l>.g_k (mom[2l], mom[2l+1]).

        Refresh events are processed every qk_refresh_batch steps in one
        pass (per-step calls cost ~0.9 s/step in host syncs and launches);
        each row keeps its phase cadence, decisions are at most that many
        steps staler."""
        if not self.cfg.qk_rewire:
            return {}
        if self.wiring_frozen:
            return {"qk_swapped": 0}    # seam/wiring_freeze.py
        every = max(1, self.cfg.qk_refresh_batch)
        if (step + 1) % every:
            return {"qk_swapped": 0}
        import torch.distributed as dist
        from seam import qk_rewire as _qkr
        world = (dist.get_world_size() if dist.is_available()
                 and dist.is_initialized() else 1)
        total = getattr(self, "_total_steps", 10000)
        n = 0
        se = self.cfg.rw_stats_every
        stats = ({} if se and ((step + 1) // every)
                 % max(1, se // every) == 0 else None)
        tsc = float(getattr(self, "_tok_scale", 1.0))
        ccfg = None
        if self.cfg.attn_heads:
            import dataclasses
            ccfg = dataclasses.replace(self.cfg, attn_heads=0,
                                       m=self.cfg.m_core)
        with torch.no_grad():
            for li, b in enumerate(self.blocks):
                if ccfg is not None:
                    # head attention: one W_Q table per block (EdgeAdam
                    # mom[l]); the pool is never shrunk, so layer >= 1
                    n += _qkr.refresh_block(
                        b, ccfg, step, total,
                        mom_q=None if qk_opt is None else qk_opt.mom[li],
                        world=world, phase_span=every, side="wq",
                        layer=max(li, 1), scale=tsc, stats=stats)
                    continue
                mq = mk = None
                if qk_opt is not None:
                    mq = qk_opt.mom[2 * li]
                    mk = qk_opt.mom[2 * li + 1]
                if self.cfg.qk_tied:
                    n += _qkr.refresh_block(b, self.cfg, step, total,
                                            mom_q=mq, mom_k=mk, world=world,
                                            phase_span=every, layer=li,
                                            scale=tsc, stats=stats)
                else:
                    n += _qkr.refresh_block(b, self.cfg, step, total,
                                            mom_k=mk, world=world,
                                            phase_span=every, side="k",
                                            layer=li, scale=tsc, stats=stats)
                    n += _qkr.refresh_block(b, self.cfg, step, total,
                                            mom_q=mq, world=world,
                                            phase_span=every, side="q",
                                            layer=li, scale=tsc, stats=stats)
        if stats is not None and ccfg is not None:
            # W_Q's in-degree profile over all layers (rw_price
            # profile_stats; slot 0, the identity, is not an edge)
            from seam import rw_price
            rw_price.profile_stats(rw_price.indegree(
                [b.wq_adj for b in self.blocks], self.cfg.m_core, 1), stats)
        out = {"qk_swapped": n}
        if stats:
            out.update(_rw_stats(stats, "qk"))
        return out

    # ------------------------------------------------------------------
    # MLP wiring
    # ------------------------------------------------------------------

    def rewire_step(self, step: int) -> dict:
        """Advance the MLP's wiring BETWEEN training steps (call after
        opt.step()): the gate's Adam step + tracked-set refresh, and for
        GatedSparseMLP the a1s / a2s refresh (seam/sm_rewire.py); every
        table swaps by the second-order test (seam/swap_test.py).

        Must not be called mid-step: an adjacency has to stay frozen for a
        whole forward AND backward, because activation checkpointing
        replays the forward and a one-bit difference is a different model.
        """
        n = 0
        diag_rows = []
        sm_stats = None
        n, diag_rows, sm_stats = self._sm_track_rewire(step)
        out = self._gate_rewire_step(step)
        if sm_stats:
            for half, st in sm_stats.items():
                if st:
                    out.update(_rw_stats(st, half, len(self.blocks)))
        if diag_rows:
            keys = diag_rows[0].keys()

            def _mean(k):
                xs = [r[k] for r in diag_rows if r[k] == r[k]]  # skip NaN
                return round(sum(xs) / len(xs), 4) if xs else None
            self._sm_last_diag = {f"sm_{k}": _mean(k) for k in keys}
            self._sm_last_diag["sm_layers"] = {
                k: [round(r[k], 4) for r in diag_rows] for k in keys}
        if n:
            out["sm_swapped"] = n
        return out

    def _sm_track_rewire(self, step: int):
        """a1s / a2s (seam/sm_rewire.py): the evidence and race already
        rode every backward; here only the stash release (always: a frozen
        run would otherwise keep one step's backward tensors alive), the
        between-steps refresh (and the log-cadence diagnostics from the
        last backward's stash)."""
        import torch.distributed as dist
        from seam import sm_rewire
        cfg = self.cfg
        de = getattr(self, "_sm_diag_every", 0)
        diag_now = bool(de) and step % de == 0
        diag_rows = []
        with torch.no_grad():
            for b in self.blocks:
                st = getattr(b, "_sm_stash", None)
                b._sm_stash = None
                if st is not None and diag_now:
                    diag_rows.append(self._sm_diag_layer(b, st))
            if diag_rows:
                # every layer's instruments in ONE read-back (instead of
                # ~8 host syncs per layer at the log cadence)
                keys = list(diag_rows[0].keys())
                vals = torch.stack([torch.stack([r[k].float().reshape(())
                                                 for k in keys])
                                    for r in diag_rows]).tolist()
                diag_rows = [dict(zip(keys, v)) for v in vals]
        world = (dist.get_world_size() if dist.is_available()
                 and dist.is_initialized() else 1)
        se = cfg.rw_stats_every
        stats = {} if se and step % se == 0 else None
        n = 0
        # after the wiring freeze (seam/wiring_freeze.py) the tables have
        # no tracked sets and no refresh can swap
        live = cfg.rewire and not self.wiring_frozen
        if live:
            n = sm_rewire.refresh(self, step,
                                  edge_opt=getattr(self, "_edge_mlp_opt",
                                                   None),
                                  world=world, stats=stats)
        if getattr(cfg, "mlp_out", "read") == "push":
            # the push table (seam/push_mlp.py): its refresh, beta's floor
            from seam import push_mlp
            if live:
                n += push_mlp.refresh(self, step,
                                      edge_opt=getattr(self, "_edge_push_opt",
                                                       None),
                                      world=world, stats=stats)
            push_mlp.clamp_beta(self)
            te = int(getattr(cfg, "push_tie_every", 0) or 0)
            if diag_rows and te and step % te == 0:
                for b, r in zip(self.blocks, diag_rows):
                    r["tie_rate"] = float(push_mlp.tie_rate(b))
        return n, diag_rows, stats

    def _sm_diag_layer(self, b, st, n_tok: int = 512) -> dict:
        """GatedSparseMLP instruments from the backward stash (log cadence).
        driven: live neurons per token; integ: fraction of driven neurons
        with >= 2 active inputs (two-feature interactions); cover/dead over
        neurons (EMA); lin_share: |gamma_p p| / (|gamma_p p| + |gamma z|) at
        the selected outputs (how much of the value is still the linear
        proposal); read_hit: fraction of the selected outputs' fan-in
        neurons that were driven this token."""
        cfg = self.cfg
        nh = cfg.sm_nh_eff
        nidx = st["nidx"][:n_tok].long()
        live = nidx < nh
        Nn = nidx.shape[0]
        driven = live.sum(1).float()
        idx = st["idx"][:n_tok].long()
        tgt = b.a1s[idx].reshape(Nn, -1).long()
        tgt_s = tgt.sort(dim=1).values
        same = tgt_s[:, 1:] == tgt_s[:, :-1]
        # neurons with >= 2 inputs = runs with >= 1 flag = distinct
        # flagged targets
        first_flag = same.clone()
        first_flag[:, 1:] &= ~same[:, :-1]
        n_multi = first_flag.sum(1).float()
        integ = (n_multi / driven.clamp_min(1)).mean()
        # (the live ids' counts by index_add: bincount of a masked select
        # read two sizes back to the host; the same counts)
        nl_ids = nidx.clamp(max=nh).reshape(-1)
        cnt = torch.zeros(nh + 1, device=nidx.device).index_add_(
            0, nl_ids, live.reshape(-1).float())[:nh]
        occ = getattr(b, "_sm_occ", None)
        if occ is None:
            occ = torch.zeros(nh, device=cnt.device)
        occ.mul_(0.9).add_(cnt / max(1, Nn), alpha=0.1)
        b._sm_occ = occ
        dead = (occ < 1e-6).float().mean()
        cover = (cnt > 0).float().mean()
        gp = b.gamma_p.detach().float().abs().reshape(())
        gam = b.gamma_mlp.detach().float().abs().reshape(())
        lin = (st["og"][:n_tok].float().abs() * gp)
        nl = (st["z"][:n_tok].float().abs() * gam)
        lin_share = (lin / (lin + nl).clamp_min(1e-30)).mean()
        oi = st["oi"][:n_tok].long()
        if getattr(b, "a2s", None) is not None:
            rt = b.a2s[oi].reshape(Nn, -1).long()
            nl_ = nidx.contiguous()
            pos = torch.searchsorted(nl_, rt).clamp_(max=nl_.shape[1] - 1)
            hit = nl_.gather(1, pos) == rt
            read_hit = hit.float().mean()
        else:
            # the push table has no read list (push_hit below instead)
            read_hit = torch.full((), float("nan"), device=nidx.device)
        # ACTIVE FAN-IN, hubs against the rest (readout only).
        # hub = the 1% of neurons with the largest table in-degree. Per
        # (token, driven neuron): the number of the token's active inputs
        # with an edge to it (fan_*), what equal firing rates would
        # predict from the in-degree (fanp_*, _expected_active), the
        # share of driven neurons that made the kept list (keep_*), the
        # hubs' share of the kept list (kshare_hub), mean |u| on the kept
        # list (u_*), and the hubs' mean |du| over the others' (du_hub_x;
        # du is what the rewiring evidence of a would-be edge is
        # multiplied by).
        from seam.sm_rewire import a1_indegree
        dev_ = nidx.device
        deg = a1_indegree([b], nh)[0]
        hub = torch.zeros(nh + 1, dtype=torch.bool, device=dev_)
        hub[deg.topk(max(1, nh // 100)).indices] = True
        af = torch.zeros(Nn, nh + 1, device=dev_).scatter_add_(
            1, tgt, torch.ones(tgt.shape, device=dev_))
        drv = af > 0
        nk = nidx.clamp(max=nh)
        kept = torch.zeros(Nn, nh + 1, dtype=torch.bool,
                           device=dev_).scatter_(1, nk, True)
        kept[:, nh] = False
        hubm = hub[None].expand_as(drv)
        pred = torch.cat([_expected_active(deg, idx.shape[1], cfg.m)
                          .float(), torch.ones(1, device=dev_)])[None]

        def _mo(x, mk):
            return (x * mk).sum() / mk.sum().clamp_min(1)
        dh_, do_ = drv & hubm, drv & ~hubm
        hk = hub[nk] & live
        ok_ = live & ~hk
        ua = st["u"][:n_tok].float().abs()
        da = st["du"][:n_tok].float().abs()
        fan = {"fan_hub": _mo(af, dh_), "fan_ord": _mo(af, do_),
               "fanp_hub": _mo(pred, dh_), "fanp_ord": _mo(pred, do_),
               "keep_hub": (kept & hubm).sum() / dh_.sum().clamp_min(1),
               "keep_ord": (kept & ~hubm).sum() / do_.sum().clamp_min(1),
               "kshare_hub": hk.sum() / live.sum().clamp_min(1),
               "drv_all": drv.sum(1).float().mean(),
               "u_hub": _mo(ua, hk), "u_ord": _mo(ua, ok_),
               "du_hub_x": _mo(da, hk) / _mo(da, ok_).clamp_min(1e-30)}
        # fire_top1: the share of the firing (the occupancy EMA above) held
        # by the 1% most-firing neurons (readout only)
        fire_top1 = occ.topk(max(1, nh // 100)).values.sum() \
            / occ.sum().clamp_min(1e-30)
        extra = {"fire_top1": fire_top1}
        if "z_ws" in st:
            # the linear workspace's share of the MLP's read term
            # (seam/workspace.py): sum |p z_ws| / (sum |p z_ws| + sum |p
            # z_neurons|) over the selected outputs
            ogf = st["og"][:n_tok].float().abs()
            zw = st["z_ws"][:n_tok].float()
            zn = st["z"][:n_tok].float() - zw
            aw, an = (ogf * zw.abs()).sum(), (ogf * zn.abs()).sum()
            extra["ws_share"] = aw / (aw + an).clamp_min(1e-30)
        if "push_plan" in st:
            # the push table's readouts (seam/push_mlp.py site_readouts)
            from seam import push_mlp
            extra.update(push_mlp.site_readouts(b, st))
        # 0-dim tensors: _sm_track_rewire reads every layer's back at once
        return {"driven": driven.mean(), "integ": integ, "cover": cover,
                "dead": dead, "lin_share": lin_share, "read_hit": read_hit,
                "gamma_p": gp, "gamma_mlp": gam, **fan, **extra}

    def rewire_diag(self) -> dict:
        """Log-time wiring health (the last _sm_diag_layer means)."""
        d = dict(getattr(self, "_sm_last_diag", {}))
        vs = [b.__dict__.get("_vmap_stats") for b in self.blocks]
        if vs and all(v is not None for v in vs):
            # the value map's readouts (heads.vmap_readout), layer means
            # and per layer, from the last log-step micro-batch
            a = torch.stack(vs).tolist()
            for j, k in enumerate(VMAP_STATS):
                col = [r[j] for r in a]
                d[f"vmap/{k}"] = sum(col) / len(col)
                d[f"vmap_l/{k}"] = [round(x, 4) for x in col]
        return d

    # ------------------------------------------------------------------
    # forward
    # ------------------------------------------------------------------

    def embed(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """[B, T] token ids -> the embed_width-wide layer-0 stream: slot j of
        the tables belongs to offset s_j, and holds the feature/value of
        token x_{t-s_j}'s j-th event (seam/embedding.py). Offsets before the
        sequence start keep x_0's (distinct) events with value 0; empty (pad)
        slots become value-0 entries under the ids m - E + j (distinct per
        slot, above every embedded id). A zero is an absent feature: the
        widening merge treats it as an empty slot. Sorted per position
        (canonical support)."""
        cfg = self.cfg
        B, T = tokens.shape
        s_off = self.embed_slot_offset
        E = s_off.numel()
        m_emb = cfg.m_core if cfg.attn_heads else cfg.m
        slot = torch.arange(E, device=tokens.device)
        src = (torch.arange(T, device=tokens.device)[:, None]
               - s_off[None, :])                          # [T, E]
        lag = tokens[:, src.clamp_min(0)]                 # [B, T, E]
        idx = self.embed_supports[lag, slot]
        val = self.embed_values[lag, slot]
        occ = self.__dict__.get("_meta_occ")
        if occ is not None and val.requires_grad:
            # learned memberships, worth rule: the gradient of every
            # OCCURRENCE's value, for the curvature (meta_rewire._acc_occ)
            val.register_hook(lambda g, lag=lag: occ._acc_occ(lag, g))
        pr = self.__dict__.get("_probe")
        if pr is not None:
            # WHAT-IF PROBE (train.py meta_whatif; evaluation only): at the
            # positions `on`, the token's candidate feature cid[token] is
            # switched on with value cval[token] in the row's first free
            # slot; at the positions `off`, the member in slot ocol[token]
            # is switched off. Nothing else changes.
            on, cid, cval, off, ocol = pr
            idx, val = idx.clone(), val.clone()
            if on is not None:
                free = idx < 0
                ok = on & free.any(-1) & (cid[tokens] >= 0)
                b_, t_ = ok.nonzero(as_tuple=True)
                c_ = free.float().argmax(-1)[b_, t_]
                idx[b_, t_, c_] = cid[tokens[b_, t_]].to(idx.dtype)
                val[b_, t_, c_] = cval[tokens[b_, t_]].to(val.dtype)
            if off is not None:
                ok = off & (ocol[tokens] > 0)
                b_, t_ = ok.nonzero(as_tuple=True)
                c_ = ocol[tokens[b_, t_]]
                idx[b_, t_, c_] = -1
                val[b_, t_, c_] = 0
        pad = idx < 0
        idx = torch.where(pad, (m_emb - E + slot).to(idx.dtype), idx)
        val = val * ((src >= 0)[None] & ~pad).to(val.dtype)
        idx, order = idx.long().sort(dim=-1)
        val = torch.gather(val, -1, order)
        if cfg.attn_heads:
            return self._head_stream(idx.to(torch.int32), val)
        return idx.to(torch.int32), val

    def _head_stream(self, idx, val):
        """The E-wide embedding -> the two-channel layer-0 stream: core
        slots padded to K_core with zero-valued entries (distinct core ids
        from the top of the core range, attention.fill_dead), K_attn
        zero-valued attention slots."""
        from seam.attention import fill_dead
        cfg = self.cfg
        B, T, E = idx.shape
        Kc, Ka = cfg.K_core, cfg.K_attn
        ci = torch.cat([idx, torch.zeros(B, T, Kc - E, dtype=idx.dtype,
                                         device=idx.device)], -1)
        cv = torch.cat([val, torch.zeros(B, T, Kc - E, dtype=val.dtype,
                                         device=val.device)], -1)
        dead = torch.zeros(B, T, Kc, dtype=torch.bool, device=idx.device)
        dead[..., E:] = True
        ci, cv = fill_dead(ci, cv, dead, cfg.m_core)
        ai = torch.arange(cfg.m - Ka, cfg.m, device=idx.device,
                          dtype=idx.dtype).expand(B, T, Ka)
        av = torch.zeros(B, T, Ka, dtype=val.dtype, device=val.device)
        return (torch.cat([ci, ai], -1).contiguous(),
                torch.cat([cv, av], -1).contiguous())

    def forward(self, tokens: torch.Tensor, targets: torch.Tensor | None = None,
                diagnostics: bool = False, step: int = 0) -> dict:
        cfg = self.cfg
        if cfg.backend == "cuda":
            # the training loop's "no gradient sum follows this backward"
            # flag (absent = False): the MLP sites' direct accumulation
            # into the table parameters' .grad (kernels/gated_sparse_mlp)
            from seam.kernels import gated_sparse_mlp as _gsm
            _gsm.GRAD_DIRECT = bool(getattr(self, "_grad_direct", False))
        # learned memberships: tap the readout input's gradient and layer
        # 0's positional proposals (seam/meta_rewire.py)
        mr = self.__dict__.get("meta_rw")
        tap = (mr is not None and self.training and targets is not None
               and torch.is_grad_enabled() and mr.tapping(step))
        self.__dict__["_meta_occ"] = mr if (tap and mr.want_occ) else None
        idx, val = self.embed(tokens)
        self.__dict__["_meta_occ"] = None
        tchunk = max(1, 16384 // max(1, idx.shape[0]))
        if tap:
            mr.begin(tokens, -(-idx.shape[1] // tchunk), targets)
        if cfg.attn_heads:
            self.blocks[0].__dict__["meta_tap"] = mr.tap_pos if tap else None
        if cfg.evict_dump:
            if cfg.evict_fused:
                self._evict_dep = []       # sites append; one densify below
            else:
                self._evict_E = torch.zeros(
                    tokens.shape[0], tokens.shape[1], cfg.unembed_d_eff,
                    dtype=torch.float32, device=tokens.device)
        # firing census (train.py's eval sets _fire to a [L + 1, m] int64
        # table): how many positions hold each feature id with a nonzero
        # value in the stream after the embedding (row 0) and after each
        # block. Reads the stream only; nothing is computed from it here.
        fire = self.__dict__.get("_fire")
        if fire is not None:
            fire[0] += torch.bincount(idx[val != 0].long().reshape(-1),
                                      minlength=fire.shape[1])
        per_layer = []
        for li, block in enumerate(self.blocks):
            idx, val, *diags = block(idx, val, self.phi_table, diagnostics,
                                     step=step, layer=li)
            per_layer.append(diags)
            if fire is not None:
                fire[li + 1] += torch.bincount(
                    idx[val != 0].long().reshape(-1), minlength=fire.shape[1])
        if cfg.evict_dump and cfg.evict_fused:
            self._evict_E = self._fused_evict_densify()
            self._evict_dep = None
        out = {
            "diagnostics": {
                name: torch.stack([layer[i] for layer in per_layer])
                for i, name in enumerate(DIAG_NAMES)
            } if diagnostics else {},
        }
        if targets is not None:
            # T-chunked logits + CE: never materializes [B, T, vocab] fp32
            losses = []
            for t0 in range(0, idx.shape[1], tchunk):
                sl = slice(t0, t0 + tchunk)
                lg = self._unembed(idx[:, sl], val[:, sl], sl,
                                   z_hook=mr.z_hook(t0) if tap else None)
                n = targets[:, sl].numel()
                if self.__dict__.get("_per_token"):
                    # per-position losses (the what-if test; no gradient)
                    pt = torch.nn.functional.cross_entropy(
                        lg.float().flatten(0, -2), targets[:, sl].reshape(-1),
                        reduction="none").reshape(targets[:, sl].shape)
                    out.setdefault("loss_tok", []).append(pt)
                    losses.append(pt.sum())
                    continue
                losses.append(ce_loss(lg, targets[:, sl]) * n)
            out["loss"] = torch.stack(losses).sum() / targets.numel()
            if "loss_tok" in out:
                out["loss_tok"] = torch.cat(out["loss_tok"], 1)
        else:
            out["logits"] = self._unembed(idx, val)
        if cfg.evict_dump:
            self._evict_E = None      # graph lives on through the loss node
        return out

    def _fused_evict_densify(self):
        """ONE densify over the concatenated deposits of all 2L merge sites.
        The deposit stream is ~95% zeros (only evicted slots are nonzero)
        and the densify's cost is its width x d_u table gather, so keep
        every nonzero: width = max per-token nnz rounded UP to a power-of-2
        bucket (each distinct width triggers a Triton autotune), selected
        by |ev| top-k; padding zeros are the only thing dropped and the
        math is bit-unchanged up to summation order. One host sync per
        micro-batch (the nnz max), measured as noise next to the width win."""
        if not self._evict_dep:
            return None
        from seam.attention import _Densify
        cfg = self.cfg
        ic = torch.cat([d[0] for d in self._evict_dep], -1)
        ec = torch.cat([d[1] for d in self._evict_dep], -1)
        from seam.kernels import evict_dense
        if evict_dense.usable(ec, self.sign_table):
            # every token at its own deposit count instead of the batch's
            # widest rounded up to a power of two, and a gradient to every
            # EVICTED incumbent, zero-valued ones included, as the per-site
            # definition gives (kernels/evict_dense.py; the same output at
            # fp32 rounding). SEAM_EVICT_PADDED=1: the path below, which
            # gives a gradient to the nonzero deposits and to whichever
            # zero-valued slots its top-k keeps.
            gc = torch.cat([d[2] for d in self._evict_dep], -1)
            return evict_dense.evict_densify(ic, ec, gc, self.sign_table,
                                             cfg.K ** -0.5)
        nz = (ec != 0).sum(-1).max().item()
        if nz == 0:
            return None
        kp = 128
        while kp < nz:
            kp *= 2
        if kp < ec.shape[-1]:
            sel = ec.detach().abs().topk(kp, dim=-1).indices
            ic = ic.gather(-1, sel)
            ec = ec.gather(-1, sel)
        # scale matches the per-site calls: cfg.K**-0.5, NOT the width
        return _Densify.apply(ic, ec, self.sign_table, cfg.K ** -0.5)

    def _unembed(self, idx: torch.Tensor, val: torch.Tensor,
                 sl: slice | None = None, z_hook=None) -> torch.Tensor:
        extra = None
        if self.cfg.evict_dump and self._evict_E is not None:
            extra = (self._evict_E if sl is None else self._evict_E[:, sl])
        lg = unembed_logits(idx, val, self.final_gain,
                            self.sign_table, self.w_u, self.cfg.norm_eps,
                            extra=extra, z_hook=z_hook)
        if getattr(self, "copy_beta", None) is not None:
            lg = self._copy_readout(lg, idx, val)
        return lg

    def _copy_readout(self, lg, idx, val):
        """logit(v) += beta_h |x_hat(tok(v), h)| over the final stream's
        attention entries whose core feature is a token's own event."""
        from seam.sparse import rms_normalize
        cfg = self.cfg
        Kc, mc = cfg.K_core, cfg.m_core
        xh = rms_normalize(idx, val, self.final_gain, cfg.norm_eps)
        ai = idx[..., Kc:].long()
        from seam.heads import chan_of, core_of
        h = (chan_of(ai, mc, cfg.m_head) - 1).clamp_min(0)
        vm = getattr(self.blocks[0], "head_vmap", None)
        if vm is None:
            toks = [self.tok_of_core[core_of(ai, mc, cfg.m_head)]]
        else:
            # under a value map (heads.build_vmap) an attention slot votes
            # for every token whose own event its head maps there
            tos = self.__dict__.get("_tok_of_slot")
            if tos is None or tos.device != ai.device:
                from seam.heads import vmap_inverse
                tos = vmap_inverse(vm, cfg.m_head,
                                   self.tok_of_core.to(vm.device))
                self.__dict__["_tok_of_slot"] = tos
            sl = core_of(ai, mc, cfg.m_head)
            toks = [tos[h, sl, r] for r in range(tos.shape[-1])]
        # one-hot matmul, not copy_beta[h]: an index gather of a tiny
        # table has a contended backward
        bh = F.one_hot(h, cfg.attn_heads).to(xh.dtype) \
            @ self.copy_beta.to(xh.dtype)
        # |x_hat|: a retrieved feature's sign is a product of key, value and
        # query signs (token-dependent), so a signed vote averages to zero
        # over tokens; presence votes for the token whatever its sign
        w = bh * xh[..., Kc:].abs()
        for tok in toks:
            ok = tok >= 0
            wt = torch.where(ok, w, torch.zeros_like(w)).to(lg.dtype)
            lg = lg.scatter_add(-1, tok.clamp_min(0), wt)
        return lg
