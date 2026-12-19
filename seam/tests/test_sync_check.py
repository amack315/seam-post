"""train/sync_check.py: the in-training cross-rank fingerprint. CPU only;
the collective runs on 2 gloo processes."""

import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from train.sync_check import (check_sync, fingerprint, is_rank_local,
                              state_fingerprints)


def test_fingerprint_exact_and_sensitive():
    g = torch.Generator().manual_seed(0)
    for dt in (torch.float32, torch.bfloat16, torch.float16, torch.int32,
               torch.int64, torch.uint8, torch.bool):
        if dt == torch.bool:
            x = torch.rand(5000, generator=g) > 0.5
        elif dt.is_floating_point:
            x = torch.randn(5000, generator=g).to(dt)
        else:
            x = torch.randint(-1000 if dt != torch.uint8 else 0, 1000,
                              (5000,), generator=g).to(dt)
        f = fingerprint(x)
        assert torch.equal(f, fingerprint(x.clone()))
        # chunking does not change it
        assert torch.equal(f, fingerprint(x, chunk=777))
        # a swap of two elements and a single changed element both show
        y = x.clone()
        y[[3, 4000]] = x[[4000, 3]]
        if not torch.equal(y, x):
            assert not torch.equal(fingerprint(y), f), dt
        z = x.clone()
        if dt == torch.bool:
            z[17] = ~z[17]
        elif dt.is_floating_point:            # one bit of the pattern
            zi = z.view({4: torch.int32, 2: torch.int16}[z.element_size()])
            zi[17] ^= 1
        else:
            z[17] += 1
        assert not torch.equal(fingerprint(z), f), dt


def test_fingerprint_one_ulp_fp32():
    x = torch.full((10,), 0.3)
    y = x.clone()
    y[5] = torch.nextafter(y[5], torch.tensor(1.0))
    assert not torch.equal(fingerprint(x), fingerprint(y))


def test_rank_local_names():
    for n in ("blocks.3.qk_ev", "blocks.0.qk_ev2_q", "blocks.1.ev_track",
              "blocks.1.ev2_track", "blocks.2.res_track", "blocks.0.a1_res",
              "blocks.0.a2_ev2", "blocks.4.qk_res_q"):
        assert is_rank_local(n), n
    for n in ("blocks.0.adj", "blocks.0.adj_track", "blocks.0.age_track",
              "blocks.0.a1_age", "blocks.0.grace", "blocks.0.gadj_v",
              "blocks.0.g1s", "blocks.0.qk_adj_track_q", "blocks.0.a1s",
              "embed.weight", "blocks.0.levels"):
        assert not is_rank_local(n), n


class _Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.w = torch.nn.Parameter(torch.randn(64, 8))
        self.register_buffer("adj", torch.randint(0, 64, (64, 4)))
        self.register_buffer("a1_ev", torch.zeros(64, 4))


def _worker(rank, port, case, q):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=2)
    m = _Tiny()
    if rank == 1:
        with torch.no_grad():
            if case == "rank_local":
                m.a1_ev.add_(1.0)          # evidence differs by design
            elif case == "param":
                m.w[3, 2] = torch.nextafter(m.w[3, 2], torch.tensor(9.0))
            elif case == "wiring":
                m.adj[7, 1] = (m.adj[7, 1] + 1) % 64
    try:
        check_sync(m, step=5)
        q.put((rank, "ok"))
    except RuntimeError as e:
        q.put((rank, str(e)))
    dist.destroy_process_group()


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.mark.parametrize("case,expect", [("same", None), ("rank_local", None),
                                         ("param", "w"), ("wiring", "adj")])
def test_check_sync_two_ranks(case, expect):
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    port = _free_port()
    ps = [ctx.Process(target=_worker, args=(r, port, case, q))
          for r in range(2)]
    for p in ps:
        p.start()
    out = dict(q.get(timeout=120) for _ in range(2))
    for p in ps:
        p.join(timeout=60)
    if expect is None:
        assert out == {0: "ok", 1: "ok"}, out
    else:
        for r in (0, 1):                     # EVERY rank stops
            assert "out of sync at step 5" in out[r], out
            assert f"{expect} (ranks [1]" in out[r], out


def test_state_fingerprints_skip_rank_local():
    names, offs, vec = state_fingerprints(_Tiny())
    assert names == ["w", "adj"]
    assert offs[-1] == vec.numel()


def _edge_worker(rank, port, q):
    """EdgeAdam on 2 ranks whose per-target sums differ in the last bit
    (what fp32 atomics produce on a GPU): after rank_mean_ both ranks step
    to the same bits."""
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=2)
    from train.optim import EdgeAdam
    torch.manual_seed(0)
    p = torch.nn.Parameter(torch.randn(32, 4))
    adj = torch.randint(0, 16, (32, 4), dtype=torch.int32)
    opt = EdgeAdam([(p, adj, 16)], 1e-2, 1, 100)
    real = EdgeAdam._target_sum
    if rank == 1:                          # a rank-local last-bit difference
        def skewed(tgt, g2, nt):
            s = real(tgt, g2, nt)
            return torch.nextafter(s, torch.full_like(s, 1e9))
        opt._target_sum = skewed
    for _ in range(3):
        torch.manual_seed(1)
        p.grad = torch.randn(32, 4) * (torch.rand(32, 1) > 0.3)
        opt.step(5)
    out = [torch.zeros_like(p.data) for _ in range(2)]
    dist.all_gather(out, p.data.contiguous())
    q.put((rank, bool(torch.equal(out[0], out[1]))))
    dist.destroy_process_group()


def test_edge_adam_target_sums_agree_across_ranks():
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    port = _free_port()
    ps = [ctx.Process(target=_edge_worker, args=(r, port, q))
          for r in range(2)]
    for p in ps:
        p.start()
    out = dict(q.get(timeout=120) for _ in range(2))
    for p in ps:
        p.join(timeout=60)
    assert out == {0: True, 1: True}, out
