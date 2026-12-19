"""Cross-rank wiring check (rank identity): every rank must hold the
same adjacencies, tracked sets, ages and weights after rewiring, with no
broadcast. A tiny model trains for a few steps on every rank with
DIFFERENT tokens and averaged gradients, refreshing every table each
2 steps; every buffer and weight is then compared bitwise across ranks.
The same run with the wiring frozen is the control.

    torchrun --nproc_per_node=8 bench/rank_check.py [--frozen] [--steps 40]
        [--heads]   # head-labelled attention (W_Q rewiring, its kernels);
                    # also compares every parameter
        [--extra sm_agg=bitmap,sm_lookup=bitmap-fused]   # config overrides
        [--micro-cycle]   # advance rw_race._MICRO every step, as the
                    # training loop does per micro-batch: with
                    # sm_race_every > 1 the calls WITHOUT the race (the
                    # evidence-only kernel under sm_lookup = bitmap) run too

Needs one GPU per rank (NCCL refuses two ranks on one device).

It found the install cap (swap_test.mean_abs_by_target) summed
in fp32 atomic order, so the installed weights differed across ranks at
~1e-8 (wiring still identical over 40 steps; a near-tie decision would
have split it). Fixed by exact int64 sums.

THE SWAP COUNTS OF THIS TINY MODEL WERE BIMODAL before the guard in
attention._topw_normalized, and the cause was in the model's definition,
not in a kernel. With --heads on 4 ranks a
run reads either swaps gate ~5,750 / sm ~45,600 / qk ~440 or 3,020 /
29,476 / 180 (ALL RANK-IDENTICAL both times). In the second kind, at step
22 rank 0 has one token whose only unmasked value score <phi, W_V h> is
EXACTLY 0 (64 bf16 terms cancel; an fp64 recomputation gives 0 too); the
value selection normalizes its coefficients by sqrt(max(sum c^2, 1e-30))
(attention._topw_normalized), so that token's gradient is multiplied by
1e15 and layer 0's embed / gain_attn / w_pos / gamma_pos / w_v take
gradients of 1e9-1e10, averaged into every rank. Each token of this model
has ONE unmasked pool entry, so "all selected scores are zero" is one
exact cancellation; at the recipe's pool it would take all of a token's
scores. Which kind a run is depends on its rounding-level trajectory:
host timing (a print inside the loop), any kernel that sums in another
order, the number of ranks. The flags below (--trace, --trace-end,
--grad-scan) are what found it. The guard (attention._topw_normalized:
no gradient where the sum of squares is at the floor) removed it; the
paragraph above describes the code without the guard.
"""

import argparse
import os
import sys

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from seam.model import SeamModel  # noqa: E402
from tests.conftest import tiny_cfg  # noqa: E402

NAMES = ("adj", "adj_track", "age_track", "a1s", "a2s", "a1_track",
         "a2_track", "a1_age", "a2_age", "adj_qk", "adj_qk_q",
         "qk_adj_track", "qk_adj_track_q", "qk_age", "gadj", "g1s", "g2s",
         "g_k", "g_q", "wq_adj", "push_b", "push_w", "push_track",
         "push_age", "push_grace", "push_beta")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frozen", action="store_true")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--max-swaps", type=int, default=1,
                    help="cfg.rw_max_swaps (the multi-swap refresh)")
    ap.add_argument("--heads", action="store_true",
                    help="head-labelled attention (tests/test_heads' CUDA "
                         "model config)")
    ap.add_argument("--extra", default="",
                    help="k=v,... SeamConfig overrides")
    ap.add_argument("--micro-cycle", action="store_true")
    ap.add_argument("--grad-scan", action="store_true",
                    help="every rank reports the steps at which one of its "
                         "LOCAL gradients (before the cross-rank average) "
                         "exceeds 1e3, per parameter; kept on the GPU, "
                         "printed after the loop")
    ap.add_argument("--fill-uninit", action="store_true",
                    help="uninitialized tensors come back NaN-filled "
                         "(torch.utils.deterministic)")
    ap.add_argument("--trace-end", action="store_true",
                    help="as --trace, but collected without a host read or "
                         "a print inside the loop and printed after it")
    ap.add_argument("--trace", action="store_true",
                    help="rank 0 prints the loss and the swaps of every "
                         "step (to see where two code paths' runs part)")
    a = ap.parse_args()
    if a.fill_uninit:
        # uninitialized tensors come back NaN-filled: a kernel that reads
        # what it (or its producer) never wrote shows up as NaNs
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.utils.deterministic.fill_uninitialized_memory = True
    dist.init_process_group("nccl")
    r, W = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(r % torch.cuda.device_count())
    rw = not a.frozen
    if a.heads:
        from seam.config import SeamConfig
        cfg = SeamConfig(
            attn_heads=3, m_core=8192, K=128, K_core=64, L=2, T=128, d=64,
            vocab_size=300, vocab_size_padded=320, embed_win=1, pool=32,
            key_attn=8, nu=4, qk_k=64, qk_delta=16, pos_window=32, pos_k=32,
            pos_out=64, out_kc=16, C_chunk=64, kv_evict_every=64,
            kv_cap=16, mlp="gated_sparse", sm_nh=4096, sm_delta=32,
            sm_d2=32, sm_ncap=1024, mlp_delta=8, gate_track=32,
            unembed_d=64, dtype="bf16", backend="cuda", rewire=rw,
            evict_dump=True, gate_props=24, rw_race=True, evict_fused=True,
            qk_rewire=rw, qk_track=32, qk_res_p=16, refresh_every=2,
            qk_rewire_every=2, rw_trial=0.0, rw_max_swaps=a.max_swaps)
    else:
        cfg = tiny_cfg(L=2, dtype="fp32", backend="cuda", qk_rewire=rw,
                       qk_tied=False, rewire=rw, K=128, pool=32,
                       mlp_delta=8, gate_track=16, sm_track=8, qk_track=8,
                       refresh_every=2, qk_rewire_every=2,
                       qk_refresh_batch=1, rw_trial=0.0,
                       rw_max_swaps=a.max_swaps)
    if a.extra:
        import dataclasses
        ex = {}
        for kv in a.extra.split(","):
            k, v = kv.split("=")
            d0 = type(cfg).__dataclass_fields__[k].default
            ex[k] = ((v in ("1", "True", "true")) if isinstance(d0, bool)
                     else type(d0)(v))
        cfg = dataclasses.replace(cfg, **ex)
    torch.manual_seed(0)
    model = SeamModel(cfg).cuda()
    model._total_steps = 1000
    model._tok_scale = 2 * cfg.T
    opt = torch.optim.SGD(model.parameters(), lr=1e-2)
    g = torch.Generator(device="cuda").manual_seed(100 + r)
    sw = {"gate": 0, "sm": 0, "qk": 0}
    tr_end = []
    gmax = []
    for st in range(a.steps):
        if a.micro_cycle:
            from seam import rw_race
            rw_race._MICRO = st
        tok = torch.randint(0, cfg.vocab_size, (2, cfg.T), device="cuda",
                            generator=g)
        loss = model(tok, torch.roll(tok, -1, 1), step=st)["loss"]
        loss.backward()
        if a.grad_scan:
            # every rank's largest local gradient per parameter, kept on
            # the GPU (no host read inside the loop), printed after it
            gmax.append(torch.stack([
                p.grad.detach().float().abs().max() if p.grad is not None
                else torch.zeros((), device="cuda")
                for p in model.parameters()]))
        for p in model.parameters():
            if p.grad is not None:
                dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
        opt.step()
        opt.zero_grad(set_to_none=True)
        o = model.rewire_step(st)
        q = model.qk_rewire_step(st)
        sw["gate"] += o.get("gate_swapped", 0)
        sw["sm"] += o.get("sm_swapped", 0)
        sw["qk"] += q.get("qk_swapped", 0)
        if a.trace_end and r == 0:
            tr_end.append((loss.detach(), o.get("gate_swapped", 0),
                           o.get("sm_swapped", 0), q.get("qk_swapped", 0)))
        if a.trace and r == 0:
            # RANK_CHECK_NOSYNC: the trace without the host read of the loss
            ls = "-" if os.environ.get("RANK_CHECK_NOSYNC") \
                else f"{float(loss):.6f}"
            print(f"trace {st:3d} loss {ls} gate "
                  f"{o.get('gate_swapped', 0)} sm {o.get('sm_swapped', 0)} "
                  f"qk {q.get('qk_swapped', 0)}", flush=True)
    bad = []
    for li, b in enumerate(model.blocks):
        names = list(NAMES)
        if a.heads:
            names += [n for n, _ in b.named_parameters(recurse=False)]
        for nm in names:
            t = getattr(b, nm, None)
            if t is None:
                continue
            t = t.detach()
            t0 = t.clone()
            dist.broadcast(t0, 0)
            d = torch.tensor([0.0 if torch.equal(t, t0) else 1.0],
                             device="cuda")
            dist.all_reduce(d, op=dist.ReduceOp.MAX)
            if float(d):
                bad.append(f"L{li}.{nm}")
    if gmax:
        names = [n for n, _ in model.named_parameters()]
        gm = torch.stack(gmax).cpu()                  # [steps, params]
        for st in range(gm.shape[0]):
            big = [(names[i], float(gm[st, i])) for i in range(gm.shape[1])
                   if not (gm[st, i] < 1e3)]
            if big:
                print(f"rank {r} step {st} huge local grads: "
                      + ", ".join(f"{n} {v:.3e}" for n, v in big[:12]),
                      flush=True)
        print(f"rank {r} grad scan done: largest {float(gm.max()):.3e}",
              flush=True)
    for st, (ls, g_, s_, q_) in enumerate(tr_end):
        print(f"trace {st:3d} loss {float(ls):.6f} gate {g_} sm {s_} qk {q_}",
              flush=True)
    if (a.trace or a.trace_end) and r == 0:
        # a fingerprint of the final model: do two runs end in the same
        # weights and wiring?
        ps = sum(float(p.detach().double().abs().sum())
                 for p in model.parameters())
        bs = sum(float(t.detach().double().abs().sum())
                 for _, t in model.named_buffers() if t.numel())
        print(f"fingerprint params {ps:.10e} buffers {bs:.10e}", flush=True)
        for nm, t in list(model.named_parameters()) + \
                list(model.named_buffers()):
            if t.numel() and t.is_floating_point():
                tf = t.detach().float()
                mx = float(tf.abs().max())
                bad = int((~torch.isfinite(tf)).sum())
                if mx > 1e3 or bad:
                    print(f"big {nm} shape {tuple(t.shape)} max|.| {mx:.3e} "
                          f"nonfinite {bad} entries>1e3 "
                          f"{int((tf.abs() > 1e3).sum())}", flush=True)
    if r == 0:
        print("swaps", sw, "ranks", W,
              "MISMATCH " + " ".join(bad) if bad else "ALL RANK-IDENTICAL")
    dist.destroy_process_group()
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
