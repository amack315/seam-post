"""Shared-draw race nomination (cfg.rw_race; rewiring v2).

The kernels are kernels/cuda/rw_race.cuh (used by gate_bwd.cu and
qk_fwd.cu); its header has the derivation. This module holds the host-side
seeds/schedule arguments and a torch REFERENCE of the whole nomination
(tests/test_rw_race.py pins kernel == reference up to log() ulp ties, and
the reference's per-row law: bucket winner j with probability
W_ij / sum_{j' in bucket} W_ij').

Seeds. The draw seed hashes (step, micro-batch, rank, layer, site) so no two
observations share an Exp(1) draw (the legacy hash repeated draws across
micro-batches and ranks: token index n restarts per micro-batch). The bucket
seed hashes (layer, family) only -- every rank and micro-batch must use the
same bucket map, since reservoirs merge by rank-MAX at admission -- and the
kernels salt it per admission window. Tied K/Q stacks share one reservoir,
so K and Q share the bucket seed (family 1) and differ in the draw seed.
"""

from __future__ import annotations

import torch

_M = 0xFFFFFFFF
_MICRO = 0


def set_micro(i: int) -> None:
    """Micro-batch index of the coming forward/backward (train loop)."""
    global _MICRO
    _MICRO = int(i)


def mix32(x: int) -> int:
    """lowbias32 (== rw_mix in rw_race.cuh)."""
    x &= _M
    x ^= x >> 16
    x = (x * 0x7FEB352D) & _M
    x ^= x >> 15
    x = (x * 0x846CA68B) & _M
    x ^= x >> 16
    return x


def _rank() -> int:
    import torch.distributed as dist
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank()
    return 0


def draw_seed(step: int, layer: int, site: int, micro: int | None = None,
              rank: int | None = None) -> int:
    micro = _MICRO if micro is None else micro
    rank = _rank() if rank is None else rank
    h = mix32((step * 0x9E3779B1 + 0x7F4A7C15) & _M)
    h = mix32(h ^ ((micro * 0x85EBCA6B + 0x165667B1) & _M))
    h = mix32(h ^ ((rank * 0xC2B2AE35 + 0x27D4EB2F) & _M))
    return mix32(h ^ ((layer * 4 + site) * 0x9E3779B9 & _M))


def bucket_seed(layer: int, family: int) -> int:
    return mix32(((layer * 2 + family) * 0x632BE5AB + 0x5BD1E995) & _M)


def gate_args(cfg, step: int, layer: int, micro=None, rank=None):
    """[mode, hseed, bseed, step, R, A] for gate_bwd (mode 1)."""
    return [1, draw_seed(step, layer, 0, micro, rank), bucket_seed(layer, 0),
            int(step), max(1, cfg.refresh_every),
            max(1, cfg.gate_admit_every)]


def qk_args(cfg, step: int, layer: int, micro=None, rank=None):
    """(k-side, q-side) args for qk_bwd_ev (mode 2: qk_rewire_step's
    batched phases, rows of the last qk_refresh_batch steps refreshed
    together)."""
    R = max(1, cfg.qk_rewire_every)
    A = min(max(1, cfg.qk_refresh_batch), R)
    b = bucket_seed(layer, 1)
    return ([2, draw_seed(step, layer, 1, micro, rank), b, int(step), R, A],
            [2, draw_seed(step, layer, 2, micro, rank), b, int(step), R, A])


# ---------------------------------------------------------------------------
# torch reference (vectorized; int64 lanes emulate uint32)
# ---------------------------------------------------------------------------

def _tmix(x: torch.Tensor) -> torch.Tensor:
    x = x & _M
    x = x ^ (x >> 16)
    x = (x * 0x7FEB352D) & _M
    x = x ^ (x >> 15)
    x = (x * 0x846CA68B) & _M
    x = x ^ (x >> 16)
    return x


def _off(args, rows: torch.Tensor) -> torch.Tensor:
    mode, R, A = args[0], args[4], args[5]
    if mode == 1:
        return (rows * 2654435761) % R
    return (rows % R) | (A - 1)


def _period(args) -> int:
    return args[4] * args[5] if args[0] == 1 else args[4]


def window(args, rows: torch.Tensor) -> torch.Tensor:
    p = _period(args)
    return torch.div(args[3] - _off(args, rows) + p - 1, p,
                     rounding_mode="floor")


def _salt(args, w: torch.Tensor) -> torch.Tensor:
    return _tmix(args[2] ^ _tmix((w * 0x9E3779B9 + 0x632BE5AB) & _M))


def draw_q(args, d: torch.Tensor, oi: torch.Tensor) -> torch.Tensor:
    """q[n, jp] = |d| / E for the [N, KO] survivor lists."""
    N = d.shape[0]
    n = torch.arange(N, device=d.device, dtype=torch.int64)[:, None]
    h = _tmix(args[1] ^ _tmix((n * 0x9E3779B9 + 0x85EBCA6B) & _M))
    j = oi.to(torch.int64) & _M
    h = _tmix(h ^ ((j * 0xC2B2AE35 + 0x27D4EB2F) & _M))
    u = ((h >> 8).double() + 0.5) * (1.0 / 16777216.0)
    e = (-torch.log(u)).float()
    return d.float().abs() / e


def race_nominate_ref(args, rows, xhat, oi, d, tracked, res):
    """Reference shared-draw race into `res` [m, P] (in place, amax).

    rows [N, K] int64 source rows; xhat [N, K] fp32 source values; oi
    [N, KO] survivor ids; d [N, KO] fp32 survivor deltas; tracked [N, K, KO]
    bool (survivor already tracked by the row: skipped). Every untracked
    (row, survivor) pair packs key = |x| * q into its window's bucket; the
    reservoir keeps the max pack. (The gate kernel's per-bucket lists pick
    the largest-q survivor first, which equals this except on exact
    rounded-key ties.)"""
    N, K = rows.shape
    P = res.shape[1]
    dev = rows.device
    rows = rows.to(torch.int64)
    q = draw_q(args, d, oi)                                   # [N, KO]
    w = window(args, rows)                                    # [N, K]
    p = _period(args)
    wl = (args[3] - (args[4] - 1) + p - 1) // p
    j = oi.to(torch.int64) & _M
    bk = torch.stack([(_tmix(j ^ _salt(args, torch.tensor(wl + s,
                                                          device=dev)))
                       % P) for s in (0, 1)])                 # [2, N, KO]
    sig = (w - wl)                                            # [N, K] in {0,1}
    assert int(sig.min()) >= 0 and int(sig.max()) <= 1
    b = torch.where(sig[:, :, None] == 1, bk[1][:, None, :],
                    bk[0][:, None, :])                        # [N, K, KO]
    xf = xhat.float()
    key = xf.abs()[:, :, None] * q[:, None, :]                # [N, K, KO]
    ok = (~tracked) & (key > 0)
    neg = ((d.float() < 0)[:, None, :] != (xf < 0)[:, :, None]) \
        .to(torch.int64)
    jid = oi.to(torch.int64)[:, None, :].expand_as(b)
    pack = ((key.view(torch.int32).to(torch.int64) << 31) | (neg << 30)
            | jid)
    pack = torch.where(ok, pack, torch.zeros_like(pack))
    tgt = rows[:, :, None] * P + b
    res.view(-1).scatter_reduce_(0, tgt.reshape(-1), pack.reshape(-1),
                                 "amax")
    return res


def expected_share(W: torch.Tensor, bucket: torch.Tensor, P: int):
    """Per-bucket winner law of one row: W[j] / sum_{j' in bucket} W[j']."""
    tot = torch.zeros(P, dtype=W.dtype).scatter_add_(0, bucket, W)
    return W / tot[bucket]


__all__ = ["set_micro", "mix32", "draw_seed", "bucket_seed", "gate_args",
           "qk_args", "window", "draw_q", "race_nominate_ref",
           "expected_share"]
