"""FROZEN NORMALISATION for SEAM circuits (Circ.freeze_norm, set by
circuit_run.py and edge_stage.py).

Switching a feature off by REMOVING it ("zero": value 0, absent) changes
every row normalisation that reads the stream: the root mean square over
a position's slots falls, and every feature left at that position is
scaled up. A circuit can then pass partly because the normalisation
inflates what is left (observed: a while_return_true circuit found without
freezing read a margin of 22 on every prompt against the model's 5-10). Freezing holds
every normalisation factor at the value the FULL model has on the same
prompt and position, so removing a feature removes what it carries and
nothing else.

HOW. Every site where the model normalises a row goes through
NormTape.take(f) with the factor f it would compute:
  * the stream RMS norm (seam.sparse.rms_normalize, imported by name in
    heads, the MLP gate, the readout, the attention reference, and the
    MLP site's rms_normalize_ref): v * r * gain[idx], r = rsqrt(mean v^2);
  * the unit RMS of attention's positional proposals and retrieved
    outputs (heads.unit_rms);
  * the pool's coefficient length (heads.head_pool) and the stored values'
    length (heads.value_selection);
  * the workspace's x_hat (seam.workspace.xhat).
A forward with every mask 1 (the full model, through the same code path)
RECORDS the factors in call order; the masked forward of the same batch
REPLAYS them (shape checked per call; FROZEN_NORM_CHECK=1 also checks the
call site). The replayed factors are constants (no gradient through them),
as the normalisation of the full model is, and never inflate a row (a row
that GREW takes its own factor; NormTape.take).
Under the patches the fused kernels that normalise inside them are off
(stream_ops.rms_top / merge_stream) and the heads stages run eagerly
(SEAM_HEADS_NO_COMPILE), so both passes take the same torch paths.

Cost: one extra no-gradient forward per distinct batch (the recording):
circuit_lib.logit_diff caches each batch's tape (it depends on the
prompts and the candidate sets, not on the masks), so the step's
gradient pass and the full-train snapshot passes replay a stored tape;
SEAM_CIRC_REF=1 records before every masked pass.
"""
from __future__ import annotations

import math
import os

import torch


class NormTape:
    """mode None: factors pass through; "rec": recorded; "play": each call
    gets the recorded factor of the same call (same shape)."""

    def __init__(self):
        self.mode, self.buf, self.i = None, [], 0
        self.sites = []
        self.check = bool(int(os.environ.get("FROZEN_NORM_CHECK", "0")))

    def take(self, f, div=False):
        """f: a multiplying factor (1 / rms; div=False) or a dividing one (a
        length; div=True). Play returns the recorded factor unless the
        row's own factor makes it smaller (see below)."""
        if self.mode == "rec":
            self.buf.append(f.detach())
            if self.check:
                self.sites.append(_site())
        elif self.mode == "play":
            assert self.i < len(self.buf), "more normalisations than recorded"
            g = self.buf[self.i]
            if self.check:
                assert self.sites[self.i] == _site(), (
                    self.i, self.sites[self.i], _site())
            self.i += 1
            assert g.shape == f.shape, (g.shape, f.shape)
            # NEVER INFLATE: a row takes the recorded factor or its own,
            # whichever makes it smaller. Removing features shrinks a row,
            # and then the recorded factor holds what is left at the full
            # model's scale (the point of freezing). A row can also GROW
            # when a removal frees a selection slot that another entry
            # fills; the recorded factor of a nearly empty row (length
            # ~1e-5) then scaled that entry up layer after layer to inf
            # (a NaN loss on bracket_counting), so
            # such a row is normalised by its own size. An empty recorded
            # row (the clamp) has no factor and takes its own too.
            fd = f.detach()
            own = torch.maximum(g, fd) if div else torch.minimum(g, fd)
            return own.to(f.dtype)
        return f


def _site():
    """The call site of a normalisation (two frames above take): the file
    and line of the patched function's caller."""
    import sys
    f = sys._getframe(3)
    return (os.path.basename(f.f_code.co_filename), f.f_lineno)


TAPE = NormTape()


def _rms_normalize(idx, val, gain, eps=0.0):
    acc = torch.float64 if val.dtype == torch.float64 else torch.float32
    v = val.to(acc)
    r = TAPE.take(torch.rsqrt(v.pow(2).mean(-1, keepdim=True)
                              .clamp_min(1e-24) + eps))
    g = gain.to(acc).index_select(0, idx.reshape(-1).long()).view(idx.shape)
    return (v * r * g).to(val.dtype)


def _unit_rms(v):
    vf = v.float()
    r = TAPE.take(vf.pow(2).mean(-1, keepdim=True).clamp_min(1e-24).rsqrt())
    return (vf * r).to(v.dtype)


def _head_pool(idx, xh, Kc, n_core, n_attn, split=False):
    from seam.heads import _TINY, _top_idx
    sc = _top_idx(xh[..., :Kc].detach().abs().float(), n_core)
    sa = _top_idx(xh[..., Kc:].detach().abs().float(), n_attn) + Kc
    if split:
        cc = xh.gather(-1, sc).float()
        ca = xh.gather(-1, sa).float()
        nc = TAPE.take(cc.pow(2).sum(-1, keepdim=True).clamp_min(_TINY)
                       .sqrt(), div=True)
        na = TAPE.take(ca.pow(2).sum(-1, keepdim=True).clamp_min(_TINY)
                       .sqrt(), div=True)
        sel = torch.cat([sc, sa], -1)
        c = torch.cat([cc / (nc * math.sqrt(2)), ca / (na * math.sqrt(2))],
                      -1)
        sel, o = sel.sort(-1)
        return idx.gather(-1, sel).contiguous(), c.gather(-1, o).to(xh.dtype)
    sel = torch.cat([sc, sa], -1).sort(-1).values
    ids = idx.gather(-1, sel)
    c = xh.gather(-1, sel).float()
    n = TAPE.take(c.pow(2).sum(-1, keepdim=True).clamp_min(_TINY).sqrt(),
                  div=True)
    return ids.contiguous(), (c / n).to(xh.dtype)


def _value_selection(pool_idx, payload, w):
    from seam.attention import _TINY
    key = payload.detach().abs()
    order = torch.argsort(key.float() if key.dtype != torch.float64
                          else key, dim=-1, descending=True,
                          stable=True)[..., :w]
    ids = torch.gather(pool_idx, -1, order).contiguous()
    c = torch.gather(payload, -1, order)
    acc = torch.float64 if c.dtype == torch.float64 else torch.float32
    n = TAPE.take(c.to(acc).pow(2).sum(-1, keepdim=True).clamp_min(_TINY)
                  .sqrt(), div=True)
    return ids, (c.to(acc) / n).to(payload.dtype)


def _ws_xhat(idx, val, gain, eps):
    v = val.float()
    r = TAPE.take((v.pow(2).mean(-1, keepdim=True).clamp_min(1e-30)
                   + eps).rsqrt())
    gi = gain.float().index_select(0, idx.reshape(-1).long()).view(idx.shape)
    return v * r * gi


def _no(*a, **k):
    return False


class Patched:
    """Route every normalisation through TAPE (and the heads stages through
    their eager torch paths); restored on exit."""

    def __enter__(self):
        import seam.attention as AT
        import seam.heads as H
        import seam.reference.gate as GB
        import seam.reference.unembed as UE
        import seam.sparse as SP
        import seam.workspace as WS
        from seam.kernels import stream_ops as SO
        self._env = os.environ.get("SEAM_HEADS_NO_COMPILE")
        os.environ["SEAM_HEADS_NO_COMPILE"] = "1"
        self._saved = []
        for mod, name, new in [
                (SP, "rms_normalize", _rms_normalize),
                (SP, "rms_normalize_ref", _rms_normalize),
                (H, "rms_normalize", _rms_normalize),
                (UE, "rms_normalize", _rms_normalize),
                (GB, "rms_normalize", _rms_normalize),
                (AT, "rms_normalize", _rms_normalize),
                (H, "unit_rms", _unit_rms),
                (H, "head_pool", _head_pool),
                (H, "value_selection", _value_selection),
                (WS, "xhat", _ws_xhat),
                (SO, "rms_top_usable", _no),
                (SO, "merge_usable", _no)]:
            self._saved.append((mod, name, getattr(mod, name)))
            setattr(mod, name, new)
        return self

    def __exit__(self, *a):
        for mod, name, old in self._saved:
            setattr(mod, name, old)
        if self._env is None:
            os.environ.pop("SEAM_HEADS_NO_COMPILE", None)
        else:
            os.environ["SEAM_HEADS_NO_COMPILE"] = self._env
        TAPE.mode = None
        return False
