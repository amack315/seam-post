"""One SEAM layer: attention (a support-changing merge into the residual
stream) followed by the MLP (a second support-changing merge). Both halves
are gated by learned sparse edge tables; the stream stays an exact top-K
sparse vector throughout.

The MLP is the GatedSparseMLP: gate G picks the output support; edge
tables a1/g1 drive neurons from the active inputs and the push table (or
the read table a2/g2) carries them to the output features. No dense
weight anywhere.
Diagnostics cost a sort and are computed only when requested.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from seam import init
from seam.attention import attention
from seam.config import SeamConfig
from seam.sparse import debug_check

DIAG_NAMES = ("residual_rms", "churn", "gate_fill", "wq_drift", "mlp_new",
              "nz_attn", "nz_mlp", "full_mlp", "free_share",
              "neg_core", "neg_attn", "nz_core")


class Block(nn.Module):
    def __init__(self, cfg: SeamConfig, g: torch.Generator,
                 layer: int = 0):
        super().__init__()
        self.cfg = cfg
        self.gain_attn = nn.Parameter(init.init_gain(cfg))   # pool RMSNorm gain
        self.gain_mlp = nn.Parameter(init.init_gain(cfg))

        if cfg.attn_heads:
            self._init_heads(cfg, g, layer)
        else:
            # ---- attention: K/Q selection tables ----
            # The adjacency is a buffer: frozen it is seeded (rank-identical,
            # rebuilt on load, not persisted); under qk_rewire it LEARNS and
            # must checkpoint. The per-side gains are the trained parameters
            # (score-as-payload: only selected edges get gradient).
            self.register_buffer("adj_qk", init.init_qk_adj(cfg, layer),
                                 persistent=cfg.qk_rewire)
            if not cfg.qk_tied:
                self.register_buffer("adj_qk_q", init.init_qk_adj_q(cfg, layer),
                                     persistent=cfg.qk_rewire)
            self.g_q = nn.Parameter(init.init_qk_gains(cfg, g))
            self.g_k = nn.Parameter(init.init_qk_gains(cfg, g))
            if cfg.qk_rewire:
                from seam import qk_rewire as _qkr
                gq_ = torch.Generator().manual_seed(cfg.seed_init * 7477 + layer)
                _qkr.init_buffers(self, cfg, gq_)
                if not cfg.qk_tied:
                    _qkr.init_buffers(self, cfg, gq_, adj_attr="adj_qk_q",
                                      suffix="_q")
        # only the parameters the configured front-end reads exist
        # (heads.values_and_decay; config.value_sel / rho_mode)
        if cfg.value_sel == "wv":
            self.w_v = nn.Parameter(init.init_role_map(cfg))
        wr, br = init.init_rho_head(cfg, layer)
        if cfg.rho_mode == "hashed":
            self.w_rho = nn.Parameter(wr)
        self.b_rho = nn.Parameter(br)
        if cfg.value_sel == "diag":
            # value_sel="diag" (config.py): one score weight per core
            # feature, stored as its offset from 1
            self.v_diag = nn.Parameter(torch.zeros(cfg.m_core))
        self.gamma_attn = nn.Parameter(init.init_gamma_attn(cfg))
        self.gamma_mlp = nn.Parameter(init.init_gamma_mlp(cfg))

        # ---- MLP gate G (shared by both MLP modules) ----
        # The gate weights ARE the adjacency's values: [m, mlp_delta], slot
        # 0 the diagonal. A Parameter so autograd through the site gives the
        # exact dL/dg = delta_j x_hat_i; stepped by model._gate_rewire_step
        # (its own Adam: a swapped slot's moments must be zeroed in place).
        gadj0 = init.init_gate(cfg, g, layer=layer)
        if cfg.attn_heads:
            from seam.heads import init_head_gate
            adj0, gadj0 = init_head_gate(cfg, g, layer, gadj0)
        else:
            adj0 = init.init_adj(cfg, g, layer=layer)
        nE_ = int(getattr(cfg, "embed_n_ids", 0) or 0)
        if getattr(cfg, "gate_free_only", False) and nE_:
            # every edge but slot 0 into a free id (cfg.gate_free_only)
            adj0 = init.free_redraw(adj0, nE_, cfg.m_write, g, first=1)
        home_ = (init.home_ids(cfg, layer)
                 if getattr(cfg, "free_home", 0) else None)
        if home_ is not None:
            # cfg.free_home: starting targets from this layer's home set
            init.pool_redraw(adj0, home_, g, first=1)
        self.gadj = nn.Parameter(gadj0)
        # `adj` is NON-persistent: frozen it is the seeded draw; rewired,
        # the checkpoint carries it as adj_track's live mirror and the load
        # hook restores it (model._canonicalize_gate_tracking).
        self.register_buffer("adj", adj0, persistent=False)
        self.register_buffer("gadj_m", torch.zeros(cfg.m, cfg.mlp_delta),
                             persistent=True)
        self.register_buffer("gadj_v", torch.zeros(cfg.m, cfg.mlp_delta),
                             persistent=True)
        if cfg.rewire:
            # Top-KAST tracked set: gate_track ids per row, the first
            # mlp_delta of them the live mirror of `adj`, the rest shadows
            # accumulating evidence (ev, ev2 = first/second moment of
            # delta_j x_hat_i) that can earn a live slot at a refresh.
            # Buffers, not parameters: they never enter the forward.
            tr = torch.randint(0, cfg.m_write, (cfg.m, cfg.gate_track),
                               generator=g, dtype=torch.int32)
            tr[:, :cfg.mlp_delta] = adj0
            if getattr(cfg, "gate_free_only", False) and nE_:
                init.free_redraw(tr, nE_, cfg.m_write, g, first=1)
            if home_ is not None:
                init.pool_redraw(tr, home_, g, first=cfg.mlp_delta)
            self.register_buffer("adj_track", tr, persistent=True)
            self.register_buffer("ev_track",
                                 torch.zeros(cfg.m, cfg.gate_track),
                                 persistent=True)
            self.register_buffer("ev2_track",
                                 torch.zeros(cfg.m, cfg.gate_track),
                                 persistent=True)
            # evidence age in refresh windows (the swap test's per-window
            # comparison; seam/swap_test.py)
            self.register_buffer("age_track",
                                 torch.zeros(cfg.m, cfg.gate_track,
                                             dtype=torch.float16),
                                 persistent=True)
            # blocked-bloom prefilter over each row's shadow targets (rebuilt
            # lazily and at refresh; kernels/cuda/gate_bwd.cu)
            from seam.kernels.gate_cuda import filter_width
            self.register_buffer(
                "track_filter",
                torch.zeros(cfg.m, filter_width(cfg.gate_track),
                            dtype=torch.int32), persistent=False)
            self._filt_fresh = False
            if cfg.gate_props:
                # nomination reservoir (packed |g|/sign/id) and the grace
                # mask that shields fresh admits from one eviction round;
                # both persistent (losing grace lets the next admission
                # evict every fresh admit)
                self.register_buffer("res_track",
                                     torch.zeros(cfg.m, cfg.gate_props,
                                                 dtype=torch.int64),
                                     persistent=True)
                # bool = legacy one-admission grace; uint8 = admissions
                # left (cfg.rw_grace_steps; gate_rewire.admit_nominees)
                self.register_buffer("grace",
                                     torch.zeros(cfg.m, cfg.gate_track,
                                                 dtype=torch.uint8
                                                 if cfg.rw_grace_steps > 0
                                                 else torch.bool),
                                     persistent=True)
            # the price rule's integral term, where it keeps state
            from seam import rw_price
            rw_price.init_state(self, cfg, "gate", cfg.m, None)

        # ---- MLP body ----
        self._init_sparse(cfg, layer)
        if cfg.evict_dump:
            # per-site learned deposit scales: [attention merge, MLP merge]
            self.evict_alpha = nn.Parameter(torch.full((2,), 0.1))

    # ---- head-labelled attention (seam/heads.py) ----
    def _init_heads(self, cfg, g, layer):
        """W_Q [m_core, qk_delta] (adjacency buffer + gains, slot 0 the
        diagonal), the channel mix A, the output mix W_out, the positional
        kernels W_pos and the positional merge scale."""
        import dataclasses
        from seam.heads import init_head_params, vmap_of_cfg
        ccfg = dataclasses.replace(cfg, attn_heads=0, m=cfg.m_core)
        ccfg.embed_n_ids = cfg.embed_n_ids
        self.register_buffer("wq_adj", init.init_qk_adj(ccfg, layer),
                             persistent=True)
        self.wq_g = nn.Parameter(init.init_qk_gains(ccfg, g))
        if cfg.qk_rewire:
            # W_Q rewiring: the K/Q tracked-shadow stack over core rows
            # (qk_rewire.refresh_block side "wq"; evidence from
            # heads._wq_evidence)
            from seam import qk_rewire as _qkr
            gq_ = torch.Generator().manual_seed(cfg.seed_init * 7477 + layer)
            _qkr.init_buffers(self, ccfg, gq_, adj_attr="wq_adj",
                              suffix="_q")
        vm = vmap_of_cfg(cfg)
        if vm is not None:
            # the value map core id -> head slot (heads.build_vmap): fixed,
            # rebuilt from the config on every rank, not checkpointed
            self.register_buffer("head_vmap", vm, persistent=False)
        A, Wo, Wp = init_head_params(cfg, cfg.seed_init * 131 + 7)
        self.head_A = nn.Parameter(A)
        self.w_out = nn.Parameter(Wo)
        self.w_pos = nn.Parameter(Wp)
        self.gamma_pos = nn.Parameter(init.init_gamma_attn(cfg))

    # ---- GatedSparseMLP ----
    def _init_sparse(self, cfg, layer):
        """Drive a1/g1 [m, sm_delta]: feature rows, neuron targets. Read
        a2/g2 [m, sm_d2]: OUTPUT-feature rows, neuron targets, aligned at
        init with the neurons the feature drives (the transpose read as a
        table with its own adjacency). gamma_p scales the linear proposal
        term (see kernels/gated_sparse_mlp.py for the site's math)."""
        gm = torch.Generator().manual_seed(cfg.seed_init * 977 + layer)
        nh, D, d2 = cfg.sm_nh_eff, cfg.sm_delta, cfg.sm_d2_eff
        if cfg.sm_a1_init == "powerlaw":
            a1 = init.init_powerlaw_targets(cfg.m, nh, D, cfg.sm_alpha, gm)
        else:
            a1 = torch.randint(0, nh, (cfg.m, D), generator=gm,
                               dtype=torch.int32)
        if d2 <= D:
            a2 = a1[:, :d2].clone()
        else:
            extra = torch.randint(0, nh, (cfg.m, d2 - D), generator=gm,
                                  dtype=torch.int32)
            a2 = torch.cat([a1, extra], dim=1)
        # fp32 like gadj (bf16 quantization creates selection ties)
        g1 = torch.randn(cfg.m, D, generator=gm) / math.sqrt(D)
        g2 = torch.randn(cfg.m, d2, generator=gm) / math.sqrt(d2)
        # cfg.sm_read_core_rows: the read table keeps the rows an output
        # can be (seam/sm_read.py); drawn at full size first, so the kept
        # rows and every later draw are the untrimmed model's
        r2 = cfg.sm_read_rows
        push = cfg.mlp_out == "push"
        self.register_buffer("a1s", a1, persistent=True)
        self.g1s = nn.Parameter(g1)
        if push:
            # the push table in place of the read table (seam/push_mlp.py;
            # a2 / g2 above are drawn and dropped, so every other table is
            # the read model's draw)
            from seam import push_mlp
            pb, pw, pref = push_mlp.init_tables(cfg, layer, a1)
            self.register_buffer("push_b", pb, persistent=True)
            self.push_w = nn.Parameter(pw)
            b0 = torch.tensor(float(cfg.push_beta_init))
            if cfg.push_beta_learn:
                self.push_beta = nn.Parameter(b0)
            else:
                self.register_buffer("push_beta", b0, persistent=True)
            if pref is not None:
                # the preferred ids (readouts; a function of the config)
                self.register_buffer("push_pref", pref, persistent=False)
                # the tied gate rows (and their tracked live mirror)
                push_mlp.tie_gate(cfg, self.adj, self.gadj.data, a1, g1,
                                  pref)
                if getattr(self, "adj_track", None) is not None:
                    self.adj_track[:, :cfg.mlp_delta] = self.adj
        else:
            self.register_buffer("a2s", a2[:r2].contiguous(), persistent=True)
            self.g2s = nn.Parameter(g2[:r2].contiguous())
        self.gamma_p = nn.Parameter(init.init_gamma_mlp(cfg) * cfg.sm_gp_init)
        self._sm_stash = None     # backward stash the rewiring scorer reads
        if cfg.rewire:
            from seam import sm_rewire
            sm_rewire.init_buffers(self, cfg, layer)
            if push:
                push_mlp.init_buffers(self, cfg, layer)
            elif r2 < cfg.m:
                from seam import sm_read
                sm_read.register_ghost(self, cfg, a2, g2)
        # loads an m-row read table into a trimmed block and back
        from seam import sm_read
        self._register_load_state_dict_pre_hook(sm_read.load_pre_hook,
                                                with_module=True)
        # a checkpoint written after the wiring freeze (it carries `adj`)
        # drops this block's tracking buffers before its keys are matched
        # (seam/wiring_freeze.py)
        from seam import wiring_freeze
        wiring_freeze.install_load_hook(self)
        if cfg.ws_rank:
            # the linear workspace's per-layer map (seam/workspace.py)
            self.ws_A = nn.Parameter(torch.eye(cfg.ws_rank))

    def _ws_q(self, idx2, val2):
        """The linear workspace's q = A_l c for this site's input stream
        (seam/workspace.py), or None without one."""
        cfg = self.cfg
        if not cfg.ws_rank:
            return None
        from seam import workspace as _ws
        er = self.__dict__["ws_ref"]
        c = _ws.code_stream(idx2, val2, self.gain_mlp, er.ws_E,
                            getattr(er, "ws_s", None), cfg.norm_eps,
                            cfg.m_write if cfg.attn_heads else cfg.m,
                            cfg.m_head if cfg.attn_heads else 0)
        return c @ self.ws_A.t()

    def _mlp_sparse(self, idx2, val2, ev, step, k_out=None):
        cfg = self.cfg
        fkw = {}
        if cfg.ws_rank:
            fkw["ws_q"] = self._ws_q(idx2, val2)
            fkw["ws_R"] = self.__dict__["ws_ref"].ws_R
        if cfg.mlp_out == "push":
            # the push table (seam/push_mlp.py); beta None = a static 0
            static0 = (not cfg.push_beta_learn
                       and float(cfg.push_beta_init) == 0.0)
            fkw.update(push_b=self.push_b, push_w=self.push_w,
                       beta=None if static0 else self.push_beta)
            if cfg.push_switch:
                # the switched roles (seam/push_mlp.py "SWITCHED ROLES")
                fkw["switch"] = float(cfg.push_switch_lam)
            if cfg.backend == "cuda":
                fkw["m_out"] = cfg.m_write
        a2s, g2s = getattr(self, "a2s", None), getattr(self, "g2s", None)
        if cfg.backend == "cuda":
            from seam.kernels.gated_sparse_mlp import sparse_mlp2_site
            return sparse_mlp2_site(
                idx2, val2, self.gain_mlp, self.adj, self.gadj, self.a1s,
                self.g1s, a2s, g2s, self.gamma_mlp, self.gamma_p,
                eps=cfg.norm_eps, ev=ev,
                stash_to=self if torch.is_grad_enabled() else None,
                n_h=cfg.sm_nh_eff, n_cap=cfg.sm_ncap, gate=True, k_out=k_out,
                agg=(cfg.sm_agg, cfg.sm_agg_cap), lookup=cfg.sm_lookup,
                **fkw)
        # reference: no evidence / rewiring stash (the fp64 suites and CPU
        # model-level tests; wiring stays frozen)
        from seam.reference.gated_sparse_mlp import sparse_mlp2_site
        return sparse_mlp2_site(
            idx2, val2, self.gain_mlp, self.adj, self.gadj, self.a1s,
            self.g1s, a2s, g2s, self.gamma_mlp, self.gamma_p,
            eps=cfg.norm_eps, n_h=cfg.sm_nh_eff, n_cap=cfg.sm_ncap,
            gate=True, k_out=k_out, **fkw)

    # ---- shared ----
    def _qk_ev_packs(self, step=0, layer=0):
        """Evidence pack(s) for qk_rewire: one tuple when tied, a pair
        (K-side, Q-side) when untied; None once the wiring is frozen
        (seam/wiring_freeze.py: no tracked set)."""
        if getattr(self, "qk_adj_track", None) is None:
            return None
        race = None
        if self.cfg.rw_race:
            from seam.rw_race import qk_args
            race = qk_args(self.cfg, step, layer)
        pk = (self.qk_adj_track, self.qk_ev, self.qk_ev2, self.qk_res,
              self._qk_ones, race)
        if self.cfg.qk_tied:
            return pk
        return (pk, (self.qk_adj_track_q, self.qk_ev_q, self.qk_ev2_q,
                     self.qk_res_q, self._qk_ones, race))

    def _gate_ev(self, step, layer=0):
        """The gate's tracked-set evidence tuple for the MLP site's
        backward, or None when the wiring is frozen / no grad."""
        if not torch.is_grad_enabled() or getattr(self, "adj_track", None) is None:
            return None
        from seam.kernels import gate_cuda
        filt = None
        if self.adj_track.is_cuda and gate_cuda.available():
            if not self._filt_fresh:
                gate_cuda.filter_build(self.adj_track, self.track_filter,
                                       D=self.cfg.mlp_delta)
                self._filt_fresh = True
            filt = self.track_filter
        seed = step
        if self.cfg.rw_race:
            # shared-draw race: `seed` becomes the kernel's race args
            from seam.rw_race import gate_args
            seed = gate_args(self.cfg, step, layer)
        return (self.adj_track, self.ev_track, self.ev2_track, filt,
                getattr(self, "res_track", None), seed)

    def _evict_deposit(self, er, idx_old, val_old, idx_new, site):
        """Eviction dump (config.evict_dump): incumbents of `idx_old`
        absent from `idx_new` deposit their pre-merge values."""
        from seam.attention import _Densify
        if er._evict_dep is not None:      # cfg.evict_fused
            # with the mask of the evicted: the fused densify orders the
            # deposits by it (kernels/evict_dense.py), so that an evicted
            # incumbent whose value is exactly 0 keeps its gradient
            # (one launch each way on CUDA: kernels/evict_dense.deposit)
            from seam.kernels.evict_dense import deposit
            dep, gone = deposit(idx_old, val_old, idx_new, self.evict_alpha,
                                site)
            er._evict_dep.append((idx_old, dep, gone))
            return
        from seam.sparse import evicted_values
        ev = evicted_values(idx_old, val_old, idx_new) \
            * self.evict_alpha[site].to(val_old.dtype)
        er._evict_E = er._evict_E + _Densify.apply(
            idx_old, ev, er.sign_table, self.cfg.K ** -0.5).float()

    def _forward_heads(self, idx, val, table, diagnostics, step, layer):
        """Head-labelled attention (seam/heads.py), then the MLP over the
        whole stream writing the K_core core slots; the attention slots
        pass through the MLP unchanged."""
        from seam.heads import head_attention
        cfg = self.cfg
        Kc = cfg.K_core
        # the value map's readouts (heads.vmap_readout) at log steps
        self.__dict__["_vmap_diag"] = diagnostics
        if (cfg.checkpoint_heads and torch.is_grad_enabled()
                and val.requires_grad):
            # selections are deterministic, so the recompute reproduces the
            # forward; the W_Q evidence hook fires on the original graph
            from torch.utils.checkpoint import checkpoint
            idx2, val2, hstats = checkpoint(head_attention, self, idx, val,
                                            table, cfg, step,
                                            use_reentrant=False)
        else:
            idx2, val2, hstats = head_attention(self, idx, val, table, cfg,
                                                step)
        self._head_stats = hstats
        er = self.__dict__.get("evict_ref")
        if er is not None:
            self._evict_deposit(er, idx, val, idx2, 0)
        tr = self.__dict__.get("tier_ref")
        if tr is not None and tr._tocc_flag and torch.is_grad_enabled():
            with torch.no_grad():
                tr.observe(idx2, val2)
        ev = self._gate_ev(step, layer)
        if (getattr(self, "a1_track", None) is not None
                and torch.is_grad_enabled() and self.training):
            from seam import sm_rewire
            self._sm_track_pack = sm_rewire.packs(self, cfg, step, layer)
            if getattr(self, "push_track", None) is not None:
                from seam import push_mlp
                self._sm_track_pack["push"] = push_mlp.pack(self, cfg, step,
                                                            layer)
        else:
            self._sm_track_pack = None
        over = cfg.mlp_over
        ic, vc = self._mlp_sparse(idx2, val2, ev, step, k_out=Kc + over)
        if over:
            # cfg.mlp_over: of the Kc + over computed outputs, the Kc
            # largest values are written (stable: lower id among equals)
            key = vc.detach().float()
            if "gate" not in cfg.pos_sel_sites:
                key = key.abs()
            keep = key.sort(dim=-1, descending=True,
                            stable=True).indices[..., :Kc]
            ic = ic.gather(-1, keep)
            vc = vc.gather(-1, keep)
        ic, o = ic.sort(-1)
        vc = vc.gather(-1, o)
        idx3 = torch.cat([ic.to(idx2.dtype), idx2[..., Kc:]], -1).contiguous()
        val3 = torch.cat([vc.to(val2.dtype), val2[..., Kc:]], -1).contiguous()
        if er is not None:
            self._evict_deposit(er, idx2, val2, idx3, 1)
        debug_check(idx3, val3, m=cfg.m)
        z = torch.zeros((), device=val.device)
        if diagnostics:
            with torch.no_grad():
                rms = val3.float().pow(2).mean().sqrt()
                both = torch.cat([idx, idx2], -1).long().sort(-1).values
                shared = (both[..., 1:] == both[..., :-1]).sum(-1).float()
                churn = 1.0 - (shared / idx.shape[-1]).mean()
                mb = torch.cat([idx2[..., :Kc], idx3[..., :Kc]], -1).long() \
                    .sort(-1).values
                msh = (mb[..., 1:] == mb[..., :-1]).sum(-1).float()
                mlp_new = 1.0 - (msh / Kc).mean()
                # under attn_heads: the share of attention slots holding
                # this layer's retrieved features
                fill = hstats if hstats is not None else z
                drift = self.wq_g[:, 1:].float().pow(2).mean().sqrt()
                nz_a = (val2 != 0).float().mean()
                nz3 = (val3 != 0).float()
                nz_m = nz3.mean()
                full = (nz3.sum(-1) == nz3.shape[-1]).float().mean()
                import os
                if os.environ.get("SEAM_HEAD_DEBUG") and (
                        not torch.distributed.is_initialized()
                        or torch.distributed.get_rank() == 0):
                    def _mx(v, i):
                        a = v.detach().float().abs()
                        j = a.reshape(-1).argmax()
                        return (f"{float(a.reshape(-1)[j]):.3g}"
                                f"@{int(i.reshape(-1)[j])}")
                    print(f"[hdbg s{step} L{layer}] in core {_mx(val[..., :Kc], idx[..., :Kc])}"
                          f" attn {_mx(val[..., Kc:], idx[..., Kc:])} | after-attn attn "
                          f"{_mx(val2[..., Kc:], idx2[..., Kc:])} | after-mlp core "
                          f"{_mx(val3[..., :Kc], idx3[..., :Kc])} | g_pos "
                          f"{float(self.gamma_pos.detach().abs().max()):.3g} g_attn "
                          f"{float(self.gamma_attn.detach().abs().max()):.3g} g_mlp "
                          f"{float(self.gamma_mlp.detach().abs().max()):.3g} g_p "
                          f"{float(self.gamma_p.detach().abs().max()):.3g}", flush=True)
                nE = int(getattr(cfg, "embed_n_ids", 0) or 0)
                core3 = idx3[..., :Kc]
                nzc = nz3[..., :Kc]
                fr = (((core3 >= nE).float() * nzc).sum()
                      / nzc.sum().clamp_min(1.0)) if nE else z
            with torch.no_grad():
                # share of negative / nonzero values among the core slots
                # after the MLP and the attention slots (kernels/selmode)
                ngc = (val3[..., :Kc] < 0).float().mean()
                nga = (val3[..., Kc:] < 0).float().mean()
                nzcore = (val3[..., :Kc] != 0).float().mean()
            diags = (rms, churn, fill, drift, mlp_new, nz_a, nz_m, full, fr,
                     ngc, nga, nzcore)
        else:
            diags = (z,) * len(DIAG_NAMES)
        return idx3, val3, *diags

    def forward(self, idx: torch.Tensor, val: torch.Tensor,
                table: torch.Tensor, diagnostics: bool = False,
                step: int = 0, layer: int = 0):
        cfg = self.cfg
        if cfg.attn_heads:
            return self._forward_heads(idx, val, table, diagnostics, step,
                                       layer)
        idx2, val2, alive = attention(
            idx, val, self.gain_attn, self.gamma_attn, table,
            cfg.layer_attn_cfg(layer),
            w_v=getattr(self, "w_v", None),
            w_rho=getattr(self, "w_rho", None), b_rho=self.b_rho,
            adj_qk=(self.adj_qk if cfg.qk_tied
                    else (self.adj_qk, self.adj_qk_q)),
            g_q=self.g_q, g_k=self.g_k,
            qk_ev=self._qk_ev_packs(step, layer)
            if (cfg.qk_rewire and self.training)
            else None,
            step=step)
        er = self.__dict__.get("evict_ref")
        if er is not None:
            self._evict_deposit(er, idx, val, idx2, 0)
        tr = self.__dict__.get("tier_ref")
        if tr is not None and tr._tocc_flag and torch.is_grad_enabled():
            # visit-tiered optimizer cadence (train/tiers.py): occurrence
            # counts of the MLP input stream, summed over layers
            with torch.no_grad():
                tr.observe(idx2, val2)

        ev = self._gate_ev(step, layer)
        if (getattr(self, "a1_track", None) is not None
                and torch.is_grad_enabled() and self.training):
            # tracked-shadow evidence + race for a1s / a2s ride the site's
            # backward (seam/sm_rewire.py)
            from seam import sm_rewire
            self._sm_track_pack = sm_rewire.packs(self, cfg, step, layer)
            if getattr(self, "push_track", None) is not None:
                from seam import push_mlp
                self._sm_track_pack["push"] = push_mlp.pack(self, cfg, step,
                                                            layer)
        else:
            self._sm_track_pack = None
        idx3, val3 = self._mlp_sparse(idx2, val2, ev, step)
        if er is not None:
            # MLP site: the POST-attention values (val2) of incumbents the
            # MLP merge dropped
            self._evict_deposit(er, idx2, val2, idx3, 1)
        debug_check(idx2, val2, m=cfg.m)

        if diagnostics:
            with torch.no_grad():
                rms = val3.float().pow(2).mean().sqrt()
                both = torch.cat([idx, idx2], dim=-1).long().sort(dim=-1).values
                shared = (both[..., 1:] == both[..., :-1]).sum(dim=-1).float()
                churn = 1.0 - (shared / idx.shape[-1]).mean()  # attention turnover
                # MLP output features NOT in the MLP's input support
                mb = torch.cat([idx2, idx3], dim=-1).long().sort(dim=-1).values
                msh = (mb[..., 1:] == mb[..., :-1]).sum(dim=-1).float()
                mlp_new = 1.0 - (msh / cfg.K).mean()
                fill = alive.float().mean()
                # off-diagonal query-gain RMS = distance from the identity
                # (pool-equivalent) wiring
                drift = self.g_q[:, 1:].float().pow(2).mean().sqrt()
                # effective K (zero-valued fill entries
                # are absent features): nonzero fraction of the stream after
                # each merge, and the fraction of positions at full K
                nz_a = (val2 != 0).float().mean()
                nz3 = (val3 != 0).float()
                nz_m = nz3.mean()
                full = (nz3.sum(-1) == nz3.shape[-1]).float().mean()
                # share of the live MLP-output stream held by FREE features
                # (ids no token switches on: >= cfg.embed_n_ids)
                nE = int(getattr(cfg, "embed_n_ids", 0) or 0)
                if nE:
                    fr = ((idx3 >= nE).float() * nz3).sum() \
                        / nz3.sum().clamp_min(1.0)
                else:
                    fr = torch.zeros((), device=val.device)
            with torch.no_grad():
                ngc = (val3 < 0).float().mean()
                nzcore = (val3 != 0).float().mean()
            diags = (rms, churn, fill, drift, mlp_new, nz_a, nz_m, full, fr,
                     ngc, ngc, nzcore)
        else:
            z = torch.zeros((), device=val.device)
            diags = (z,) * len(DIAG_NAMES)
        return idx3, val3, *diags
