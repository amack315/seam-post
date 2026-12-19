"""Tracked-shadow admission (seam/gate_rewire.admit_nominees): uncapped
replacement of worthless shadows, grace counted in steps, live and
shielded slots never overwritten, the evidence age reset on admission.
CPU-only."""

import struct

import torch

from seam import gate_rewire as gr
from seam.config import SeamConfig


def _cfg(**kw):
    base = dict(m=64, K=8, L=1, T=32, d=32, pool=8, nu=2, mlp_delta=4,
                gate_track=12, gate_admit=2,
                vocab_size=64, vocab_size_padded=64, embed_win=1, qk_delta=4,
                qk_k=4, C_chunk=32, kv_evict_every=32, gate_props=8)
    base.update(kw)
    return SeamConfig(**base)


def _pack(g, j):
    bits = struct.unpack("<I", struct.pack("<f", abs(g)))[0]
    return (bits << 31) | ((1 if g < 0 else 0) << 30) | j


def _row_state(cfg, m=64):
    D, C = cfg.mlp_delta, cfg.gate_track
    tr = torch.zeros(m, C, dtype=torch.int32)
    tr[:, :D] = torch.arange(D, dtype=torch.int32)        # live 0..3
    tr[:, D:] = torch.arange(10, 10 + C - D, dtype=torch.int32)
    ev = torch.zeros(m, C)
    ev2 = torch.zeros(m, C)
    return tr, ev, ev2


def test_worthless_shadows_all_refilled():
    cfg = _cfg(rw_worthless_t=1.0)
    D, C, P = cfg.mlp_delta, cfg.gate_track, cfg.gate_props
    tr, ev, ev2 = _row_state(cfg)
    # row 0: two shadows with real evidence (t = 10), six worthless (t = 0)
    ev[0, D:D + 2] = 10.0
    ev2[0, D:D + 2] = 1.0
    grace = torch.zeros(64, C, dtype=torch.bool)
    res = torch.zeros(64, P, dtype=torch.int64)
    for b in range(P):
        res[0, b] = _pack(1.0 + b, 40 + 8 * b + b)       # 8 distinct new ids
    keep = set(tr[0, D:D + 2].tolist())
    n = gr.admit_nominees(tr, ev, ev2, res, grace, cfg, rows=torch.tensor([0]))
    assert int(n) == 6                                    # all six worthless
    row = set(tr[0].tolist())
    assert keep <= row                                    # earners kept
    assert sum(1 for j in row if j >= 40) == 6
    assert int(grace[0].sum()) == 6
    # legacy cap: only two
    cfg0 = _cfg()
    tr, ev, ev2 = _row_state(cfg0)
    grace = torch.zeros(64, C, dtype=torch.bool)
    res = torch.zeros(64, P, dtype=torch.int64)
    for b in range(P):
        res[0, b] = _pack(1.0 + b, 40 + 8 * b + b)
    assert int(gr.admit_nominees(tr, ev, ev2, res, grace, cfg0,
                                 rows=torch.tensor([0]))) == 2


def test_worthless_never_overwrites_shielded_or_earning():
    cfg = _cfg(rw_worthless_t=1.0)
    D, C, P = cfg.mlp_delta, cfg.gate_track, cfg.gate_props
    tr, ev, ev2 = _row_state(cfg)
    ev[0, D:] = 10.0
    ev2[0, D:] = 1.0                                      # every shadow earns
    ev[0, D] = 0.0                                        # ...but one
    grace = torch.zeros(64, C, dtype=torch.bool)
    grace[0, D] = True                                    # ...and it's shielded
    res = torch.zeros(64, P, dtype=torch.int64)
    for b in range(P):
        res[0, b] = _pack(1.0 + b, 40 + 8 * b + b)
    before = tr[0].clone()
    n = gr.admit_nominees(tr, ev, ev2, res, grace, cfg, rows=torch.tensor([0]))
    # nothing worthless and unshielded: the legacy minimum (2 weakest) still
    # applies, but never to the shielded slot
    assert int(n) == 2
    assert int(before[D]) in tr[0].tolist()


def test_grace_in_steps_shields_for_whole_admissions():
    assert gr.grace_admissions(0, 32) == 1
    assert gr.grace_admissions(64, 32) == 2
    assert gr.grace_admissions(65, 32) == 3
    cfg = _cfg(rw_worthless_t=1.0, rw_grace_steps=64, refresh_every=32,
               gate_admit_every=1)
    assert cfg.rw_grace_adm == 2
    D, C, P = cfg.mlp_delta, cfg.gate_track, cfg.gate_props
    tr, ev, ev2 = _row_state(cfg)
    grace = torch.zeros(64, C, dtype=torch.uint8)
    rows = torch.tensor([0])

    def admit(new_ids):
        res = torch.zeros(64, P, dtype=torch.int64)
        for b, j in enumerate(new_ids):
            res[0, b] = _pack(1.0 + b, j)
        gr.admit_nominees(tr, ev, ev2, res, grace, cfg, rows=rows)

    admit([40])                       # admission 1: 40 enters (t = 0)
    assert 40 in tr[0].tolist()
    # admissions 2 and 3 offer 8 fresh ids each; 40 has t = 0 throughout
    admit(list(range(100, 108)))
    assert 40 in tr[0].tolist()       # shielded (2 admissions left -> 1)
    admit(list(range(200, 208)))
    assert 40 in tr[0].tolist()       # shielded (1 -> 0)
    admit(list(range(300, 308)))
    assert 40 not in tr[0].tolist()   # out of grace and worthless: replaced


def test_admission_never_overwrites_live_when_all_shielded():
    """rw_worthless_t = 0 (the uncapped path off): with every shadow slot
    of a row in grace, the argsort over inf ties must not land on a live
    slot (that broke adj_track[:, :D] == adj)."""
    cfg = _cfg()
    D, C, P = cfg.mlp_delta, cfg.gate_track, cfg.gate_props
    tr, ev, ev2 = _row_state(cfg)
    grace = torch.zeros(64, C, dtype=torch.bool)
    grace[0, D:] = True
    res = torch.zeros(64, P, dtype=torch.int64)
    for b in range(P):
        res[0, b] = _pack(1.0 + b, 40 + 8 * b + b)
    live = tr[0, :D].clone()
    n = gr.admit_nominees(tr, ev, ev2, res, grace, cfg, rows=torch.tensor([0]))
    assert int(n) == 0
    assert torch.equal(tr[0, :D], live)


def test_admission_resets_and_sorts_age():
    cfg = _cfg(rw_worthless_t=1.0)
    D, C, P = cfg.mlp_delta, cfg.gate_track, cfg.gate_props
    tr, ev, ev2 = _row_state(cfg)
    ev[0, D:D + 2] = 10.0
    ev2[0, D:D + 2] = 1.0
    age = torch.full((64, C), 7.0)
    age[0, D] = 3.0                         # the earner at id 10
    grace = torch.zeros(64, C, dtype=torch.bool)
    res = torch.zeros(64, P, dtype=torch.int64)
    for b in range(P):
        res[0, b] = _pack(1.0 + b, 2 + b)  # ids 2..9 sort BEFORE 10, 11
    gr.admit_nominees(tr, ev, ev2, res, grace, cfg, rows=torch.tensor([0]),
                      age=age)
    row = tr[0].tolist()
    for c in range(D, C):
        if row[c] == 10:
            assert float(age[0, c]) == 3.0  # moved with its slot
        elif row[c] == 11:
            assert float(age[0, c]) == 7.0
        else:
            assert float(age[0, c]) == 0.0  # admitted: fresh
    assert torch.equal(age[0, :D], torch.full((D,), 7.0))
