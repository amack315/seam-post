"""Loader for cuda/push_ops.cu: the push MLP's site kernels (seam/push_mlp.py;
cfg.mlp_out = "push"). The reference they are tested against is the torch
path of seam/push_mlp.py (pull_plan / pull_fwd / pull_bwd, select_general),
which SEAM_PUSH_REF=1 keeps (read per call).

    pull_fwd   z at the selected outputs
    pull_bwd   dh on the kept list and d push_w, from dz
    select     the selection when beta is not statically 0: gate scores
               and pushes summed per distinct target in the token's CTA,
               top k_out by the push key (push_mlp.select_general's rule)

THE PULL, two forms, chosen PER TOKEN inside the kernel (SEAM_PUSH_PULL,
read per call: "auto" the default; "push" / "csr" force one form;
"csr-ref" the original CSR-walk kernels push_pull_fwd / _bwd, which the
"csr" branch inlines with the same arithmetic):
  * the CSR WALK: each selected output walks its edges in the inverse
    push table (a CSR of the edges by target, cached per wiring: csr()),
    the edge's neuron searched in the token's kept list. Work ~ the sum of
    the selected outputs' IN-DEGREE.
  * the PUSH SIDE: each live kept neuron's C push slots searched in the
    token's selected list. Work ~ kept x C, independent of in-degree.
  "auto" takes the CSR walk when 4 x its edges <= the push side's slots
  (one CSR edge visit costs ~2.5-4.5 push slot visits, measured below).
  Push rewiring piles push slots onto popular outputs, so in training the
  in-degree of the selected outputs grows and the push side takes over.

HOW: cuda/push_ops.cu's header. Values agree with the torch path at fp32
rounding, not bit for bit: the CSR walk sums in ascending edge-id order
(the torch path's index_add is atomic: no fixed order), the push side's z
and the selection's sums are fixed point (agg_select.cu's: run-to-run
deterministic whatever the order of the adds), the push side's dh a fixed
shuffle tree, the CSR walk's dh and every d push_w fp32 atomic sums
(gradients: DDP averages them).

THE CSR CACHE. The inverse table (edge ids sorted by target, stable, and
the row starts) changes only when the push table is rewired
(push_mlp.refresh writes push_b in place) or loaded; it is cached per
(storage pointer, version counter) of push_b. An in-place write through
the tensor (index_put_, copy_, load_state_dict) bumps the version; a write
through .data would not, which is why push_mlp.refresh writes push_b
directly and why tests/test_push_ops.py checks that a refresh misses the
cache. SEAM_PUSH_CSR_REF=1 rebuilds it every call.

MEASURED (B200, one layer, one
micro-batch: 8192 tokens, stream K 128, gate fan-out 8, m_out 2^17, 4096
neurons, 256 kept, 32 push slots, k_out 64, synthetic inputs):
    selection, beta > 0   torch select_general 22.1 ms -> kernel 1.49 ms
                          (gate_fwd, the beta = 0 selection: 0.19 ms)
    pull forward          torch plan + fwd 0.52 ms (2 host syncs) ->
                          0.03 ms (0.17 when the CSR is rebuilt)
    pull backward         torch 0.08 ms (on the forward's plan) -> 0.04 ms
  In training (1 B200, 6 layers, --sm-nh 4096 --sm-ncap 256, B 8 x accum
  8 = 65k tokens per step, torch profiler over 3 steps; ms per step):
    push selection (ws-push-tied-b)   1082 -> 73
    pull forward                        43 -> ~1.5
    push evidence (cuda/sm_track.cu, unchanged)   28
  Step time, same config (mean of the 10-step log rows at steps 10-30):
    ws 552-567 ms (read table); ws-push 609-628 -> 563-574;
    ws-push-tied-b 1649-1656 -> 625-640 (two runs each, GPUs 6 / 7;
    the losses agree to rounding). The rest of ws-push-tied-b's gap to ws
    is the selection kernel (~73 ms); ws-push's evidence (a1 12 + push 28
    ms) against ws's a1 + a2 pair (23 ms) is its ~+7 ms.
  The selection kernel by phase (cumulative, stop=): staging, rms and
  pass 1 (gate ids marked, pushes gathered into registers) 0.46 ms; gate
  prefix 0.56; pass 2 (p and the gate-landing pushes summed, pushed-only
  ids marked) 0.72; phase P (rank and sum the pushed-only ids) 1.01;
  radix select 1.35; emit 1.49. One CTA of 1024 threads per SM (172 KB of
  shared memory): latency-bound. THE NEXT STEP if it matters: two CTAs per
  SM by keeping singleton pushed-only targets in registers (a duplicate
  bitmap; only repeated targets get a fixed-point table, capped, with a
  redo launch for tokens past the cap, as agg_bitmap does) -- ~100 KB.

THE PULL IN A TRAINED STATE (B200; the push MLP with the linear workspace,
6 layers, --unembed-d 8192 --sm-read-core-rows --sm-nh 4096 --sm-ncap 256
--sm-delta 8, Zipf prices, 2 GPUs x B 32 x accum 8 = 524k tokens per step,
1e9-token schedule). The numbers above are FRESH wiring (mean in-degree
~1); in training the push model's step time grew from 2.0 s (step 100) to
3.4 s (300) and 3.9 s (700+) while the same model with the read table ran
1.97 s. Torch
profiler, steps 285-287, rank 0: the CSR-walk pull fwd 1950 ms + bwd 2308
ms per 3 steps = 1.42 s per step, 43% of the GPU time and the whole gap
(~13.5 / 16 ms per call on 32k tokens against 0.04 ms fresh): rewiring
piles push slots onto popular outputs and the walk is serial per selected
output. With the hybrid ("auto"), from the same step-300 checkpoint,
same steps: fwd 188 + bwd 243 ms per 3 steps (0.14 s per step, ~10x);
step time 2.13-2.16 s flat over steps 320-490 (the CSR walk: 3.4 -> 3.7 s
over the same steps). What remains over the read table (~+0.16 s): the pull (0.14
s) and the push evidence (cuda/sm_track.cu, 0.13 s per step, against the
read table's a2 evidence).
  Kernel bench (16,384 tokens, the pull only, --hot H:
  H of the push slots moved onto 64 popular targets that fill half of
  every token's selected list; fwd / bwd ms):
    mean in-degree of the selected   1        52           308
    csr-ref (the CSR-walk kernels)   0.04/0.06  0.54/0.71  2.99/3.90
    push (push side only)            0.49/0.59  0.54/0.66  0.61/0.77
    auto                             0.08/0.10  0.54/0.67  0.62/0.78
  The push side's forward lists its hits in shared memory (up to 2048 per
  token; past that a second scan) so the fixed-point sums need one pass
  over the push table (0.92 -> 0.49 ms fresh).

NEGATIVE RESULT, QUALIFIED: the pull backward as a gather from the neuron
side (one warp per kept neuron, a lane per push slot, the slot's target
searched in the selected list; dh a fixed shuffle tree) took 0.33 ms
against 0.04 ms for the CSR walk on FRESH wiring (it searches all 8192
push slots per token; the CSR walk only the ~64 x in-degree edges). On
trained wiring the in-degree is in the hundreds and it is ~10x FASTER:
it is the hybrid's push side; the per-token choice keeps the CSR walk
where it wins.
"""

from __future__ import annotations

import os

import torch

_ext = None
_err: Exception | None = None


def _load():
    global _ext, _err
    if _ext is not None or _err is not None:
        return _ext
    try:
        from torch.utils.cpp_extension import load
        d = os.path.join(os.path.dirname(__file__), "cuda")
        bdir = os.path.join(d, ".torch_ext_build_push")
        os.makedirs(bdir, exist_ok=True)
        _ext = load(name="seam_push_ops",
                    sources=[os.path.join(d, "push_ops.cu")],
                    extra_cuda_cflags=["-O3"], verbose=False,
                    build_directory=bdir)
    except Exception as e:                              # pragma: no cover
        _err = e
    return _ext


def load_error():
    _load()
    return _err


def enabled(t: torch.Tensor) -> bool:
    """The fast path: a CUDA tensor, SEAM_PUSH_REF unset, the extension
    built."""
    if not t.is_cuda or os.environ.get("SEAM_PUSH_REF"):
        return False
    return _load() is not None


_CSR: dict = {}


@torch.no_grad()
def csr(push_b: torch.Tensor, m_out: int):
    """(order [nh * C] int32: edge ids sorted by target, stable; start
    [m_out + 1] int32), cached per (storage, version) of push_b (module
    docstring)."""
    key = (push_b.data_ptr(), int(m_out))
    ver = push_b._version
    hit = _CSR.get(key)
    if hit is not None and hit[0] == ver and hit[3] is push_b \
            and not os.environ.get("SEAM_PUSH_CSR_REF"):
        return hit[1], hit[2]
    tb = push_b.reshape(-1).long()
    order = torch.argsort(tb, stable=True).to(torch.int32)
    cnt = torch.zeros(m_out + 1, dtype=torch.int64, device=tb.device) \
        .index_add_(0, tb, torch.ones_like(tb))
    start = torch.zeros(m_out + 2, dtype=torch.int64, device=tb.device)
    torch.cumsum(cnt, 0, out=start[1:])
    start = start[:m_out + 1].to(torch.int32).contiguous()
    if len(_CSR) > 64:
        _CSR.clear()
    _CSR[key] = (ver, order, start, push_b)
    return order, start


def _i32(x):
    return x if (x.dtype == torch.int32 and x.is_contiguous()) \
        else x.to(torch.int32).contiguous()


def _f32(x):
    x = x.detach()
    return x if (x.dtype == torch.float32 and x.is_contiguous()) \
        else x.float().contiguous()


_MODES = {"auto": 0, "csr": 1, "push": 2}


def pull_mode() -> str:
    """SEAM_PUSH_PULL (read per call): "auto" (default; per token the CSR
    walk or the push-side lookup, whichever visits fewer edges), "push"
    (always the push side), "csr" (always the CSR walk), "csr-ref" (the
    original CSR-walk kernels push_pull_fwd / _bwd, which "csr" inlines)."""
    m = os.environ.get("SEAM_PUSH_PULL", "auto")
    if m not in ("auto", "push", "csr", "csr-ref"):
        raise ValueError(f"SEAM_PUSH_PULL={m!r}")
    return m


def _order_start(push_b, m_out, mode):
    if mode == "push":           # not read: any int32 CUDA tensors
        e = push_b.new_zeros(1, dtype=torch.int32)
        return e, e
    return csr(push_b, m_out)


def pull_fwd(oi, nidx, h, push_b, push_w, m_out):
    """z [N, KO] fp32 at the selected outputs oi [N, KO] (ascending per
    row); pull_mode() says how."""
    mode = pull_mode()
    order, start = _order_start(push_b, m_out, mode)
    if mode == "csr-ref":
        return _load().pull_fwd(_i32(oi), _i32(nidx), _f32(h), order, start,
                                _f32(push_w), int(m_out))
    return _load().pull_fwd_hyb(_i32(oi), _i32(nidx), _f32(h), order, start,
                                _i32(push_b), _f32(push_w), int(m_out),
                                _MODES[mode])


def pull_bwd(oi, nidx, h, dz, push_b, push_w, m_out, dw=None):
    """(d push_w [nh, C] fp32, dh [N, KN] fp32). dw: an fp32 buffer to add
    d push_w into (a fresh zeroed one when None)."""
    if dw is None:
        dw = torch.zeros(push_w.shape, dtype=torch.float32,
                         device=push_w.device)
    mode = pull_mode()
    order, start = _order_start(push_b, m_out, mode)
    if mode == "csr-ref":
        dh = _load().pull_bwd(_i32(oi), _i32(nidx), _f32(h),
                              _f32(dz.reshape(oi.shape)), order, start,
                              _f32(push_w), dw, int(m_out))
        return dw, dh
    dh = _load().pull_bwd_hyb(_i32(oi), _i32(nidx), _f32(h),
                              _f32(dz.reshape(oi.shape)), order, start,
                              _i32(push_b), _f32(push_w), dw, int(m_out),
                              _MODES[mode])
    return dw, dh


_FITS: dict = {}


def select_fits(K, KN, Dg, C, k_out, m_out) -> bool:
    """push_select's shared memory fits a CTA (227 KB)."""
    key = (K, KN, Dg, C, k_out, m_out)
    f = _FITS.get(key)
    if f is None:
        f = (K <= 1024 and _load().select_bytes(K, KN, Dg, C, k_out, m_out)
             <= 227 * 1024)
        _FITS[key] = f
    return f


def select(idxf, valf, gain, adj_g, gadj, eps, nidx, h, push_b, push_w,
           beta, k_out, m_out, stop=0):
    """(oi [N, k_out] int32 ascending, og, ores, key) fp32: the push
    selection (push_mlp.select_general's contract). stop (benches): return
    after phase 1-5 of the kernel (outputs undefined)."""
    bt = beta.detach().reshape(1).float().contiguous()
    return tuple(_load().select(
        _i32(idxf), _f32(valf), _f32(gain), _i32(adj_g), _f32(gadj),
        float(eps), _i32(nidx), _f32(h), _i32(push_b), _f32(push_w), bt,
        int(k_out), int(m_out), int(stop)))
