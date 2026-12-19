"""The node searches' exact clean-up (circuit_run.py for SEAM, circuit_gpt.py
for the transformers): after the mask training, remove nodes while the
circuit still passes, every removal checked by an exact forward."""
from __future__ import annotations

import time

import torch


def polish(keep, loss_of, grad_of, target, max_secs=150.0, sweep=32,
           frac=0.2, log=None):
    """Backward elimination after the mask training (Gao et al.: "our
    pruning algorithm often does not fully eliminate all prunable nodes,
    necessitating additional manual pruning"; done here by rule, for every
    model alike).

    keep [N] bool: the circuit; loss_of(keep) -> the train task loss of
    that circuit; grad_of(keep) -> [N] d loss / d mask at mask = keep, so
    removing node i moves the loss by about -grad_i (first order: (value -
    mean) x d loss / d value). Every removal is accepted only if the
    MEASURED loss stays <= target; the gradient only orders the attempts.
    One round = one gradient, then
      a GROUP attempt: the c kept nodes with the smallest predicted
        increase together (c = `frac` of the circuit, or twice the last
        group that went through), once more at c / 4 if that fails;
      if no group went: a SWEEP over the first `sweep` candidates one by
        one, each removed if the loss allows, on top of the ones before
        it (about one evaluation per removed node).
    The pass ends ("converged") when a sweep over EVERY kept node removes
    nothing, i.e. no single node can go, or ("time") after `max_secs`.
    Returns (keep, stats)."""
    t0 = time.time()
    keep = keep.clone()
    n0, evals, rounds = int(keep.sum()), 0, 0
    c_next = None
    why = "converged"
    while int(keep.sum()) > 1:
        if time.time() - t0 > max_secs:
            why = "time"
            break
        rounds += 1
        k = int(keep.sum())
        # kept nodes only, least predicted increase first. A non-finite
        # gradient (seen on SEAM circuits of a few nodes) ranks last
        # instead of poisoning the sort: with NaNs in it the first entries
        # of a plain argsort would be nodes already removed, the "removal"
        # would change nothing and pass, and the pass would spin until its
        # time limit.
        idx = keep.nonzero()[:, 0]
        cost = (-grad_of(keep)).float()[idx]
        cost = torch.nan_to_num(cost, nan=float("inf"), posinf=float("inf"),
                                neginf=float("inf"))
        order = idx[cost.argsort()]
        c = max(1, int(frac * k))
        if c_next is not None:
            c = max(1, min(c, c_next))
        done = False
        for cc in dict.fromkeys((c, max(1, c // 4))):
            if cc < 2:
                break
            trial = keep.clone()
            trial[order[:cc]] = False
            evals += 1
            if loss_of(trial) <= target:
                keep, done, c_next = trial, True, 2 * cc
                break
        if not done:
            c_next = 2
            # first the `sweep` likeliest candidates; if none of them can
            # go, every other kept node too, so that "converged" means: NO
            # single node can be removed (the circuit is 1-minimal)
            for part in (order[:sweep], order[sweep:]):
                for j in part.tolist():
                    if int(keep.sum()) <= 1:
                        break
                    if time.time() - t0 > max_secs:
                        why = "time"
                        break
                    trial = keep.clone()
                    trial[j] = False
                    evals += 1
                    if loss_of(trial) <= target:
                        keep, done = trial, True
                if done or why == "time":
                    break
        if not done:
            break
    st = {"n_before": n0, "n_after": int(keep.sum()), "rounds": rounds,
          "evals": evals, "secs": time.time() - t0, "end": why,
          "adapt": False}
    if log:
        log(f"polish: {n0} -> {st['n_after']} nodes ({rounds} rounds, "
            f"{evals} evaluations, {st['secs']:.0f}s, {why})")
    return keep, st
