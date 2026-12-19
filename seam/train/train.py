"""DDP training loop for SEAM.

Single GPU:
    python -m train.train --data ../data/fineweb-edu-10bt --out out/dev --max-tokens 1e8
8 GPUs:
    torchrun --nproc_per_node=8 -m train.train --data ../data/fineweb-edu-10bt \
        --out out/pilot --max-tokens 1e9 ...

The attention state and the candidate ledgers are per-sequence ACTIVATION
state, not parameters: both are built and thrown away inside each forward,
so DDP synchronizes nothing but the ordinary parameter gradients.

Four optimizers share the step (see train/optim.py):
  * MasterAdamW on every dense parameter (bf16 params, fp32 masters).
  * EdgeAdam on the GatedSparseMLP edge tables (g1s/g2s) at --edge-lr.
  * EdgeAdam on the K/Q selection gains (g_q/g_k) at --qk-lr
    (--qk-opt adamw puts them on MasterAdamW instead).
  * The gate G's own Adam inside model.rewire_step at --gate-lr.
--tiers puts the row optimizers on the visit-tiered cadence (train/tiers.py).

Explicit dtypes (no AMP), cosine lr, JSONL metrics (wandb with
--wandb), checkpoints with RNG + config + git sha.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import time

if os.environ.get("SEAM_DEBUG_DUMP"):
    # busy-hang forensics: dump every thread's stack to stderr every 5 min
    # so a silent wedge self-diagnoses in the log
    import faulthandler
    faulthandler.dump_traceback_later(300, repeat=True)
from dataclasses import asdict

import torch
import torch.distributed as dist

from seam.config import SeamConfig
from seam.model import SeamModel
from seam import rw_race
from train.data import ShardSampler
from train.optim import EDGE_TABLES, QK_TABLES, EdgeAdam, MasterAdamW
from train.sync_check import check_sync


def git_sha() -> str:
    """HEAD of the checkout, or the contents of a GIT_SHA file (written by
    tarball deploys, which carry no .git), or "unknown"."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True,
            stderr=subprocess.DEVNULL).strip()
    except Exception:
        pass
    here = os.path.dirname(os.path.abspath(__file__))
    for d in (os.getcwd(), os.path.dirname(here), os.path.dirname(os.path.dirname(here))):
        f = os.path.join(d, "GIT_SHA")
        if os.path.isfile(f):
            with open(f) as fh:
                return fh.read().strip() or "unknown"
    return "unknown"


def add_model_args(ap: argparse.ArgumentParser) -> None:
    g = ap.add_argument_group("shapes")
    g.add_argument("--layers", type=int, default=32)
    g.add_argument("--seq-len", type=int, default=1024)
    g.add_argument("--m", type=int, default=262144, help="feature dictionary")
    g.add_argument("--k", type=int, default=128, help="stream l0")
    g.add_argument("--d", type=int, default=1024, help="parity-code width")
    g.add_argument("--unembed-d", type=int, default=None,
                   help="readout densify width (None -> d)")
    g.add_argument("--embed-win", type=int, default=4,
                   help="embedding window length (token offsets)")
    g.add_argument("--embed-order", type=str, default="random",
                   choices=["random"],
                   help="embedding id layout (one option: random)")
    g.add_argument("--embed-metas", type=int, default=0,
                   help="learned meta-latents: this many meta features, each "
                        "token switching on its own feature plus up to "
                        "--embed-meta-k of them (seam/meta_rewire.py)")
    g.add_argument("--embed-meta-k", type=int, default=16)
    g.add_argument("--meta-init", type=str, default="seed",
                   choices=["seed", "random", "none"],
                   help="seed: meta a starts with the a-th most frequent "
                        "token as its only member")
    g.add_argument("--meta-e0", type=float, default=0.4)
    g.add_argument("--embed-lr-mult", type=float, default=1.0,
                   help="learning-rate multiplier of the embedding values")
    g.add_argument("--meta-rewire", action="store_true",
                   help="learn which metas a token switches on")
    g.add_argument("--meta-src", type=str, default="acs",
                   help="evidence sources: a the meta's readout code at the "
                        "token, c window co-activity, s gradient alignment "
                        "with the members (b, t: built, not used)")
    g.add_argument("--meta-every", type=int, default=8)
    g.add_argument("--meta-b-every", type=int, default=1)
    g.add_argument("--meta-c-every", type=int, default=1)
    g.add_argument("--meta-admit", type=int, default=1)
    g.add_argument("--meta-cap", type=int, default=64)
    g.add_argument("--meta-size-cap", type=int, default=768)
    g.add_argument("--meta-start", type=int, default=96)
    g.add_argument("--meta-z0", type=float, default=4.0)
    g.add_argument("--meta-zswap", type=float, default=5.5)
    g.add_argument("--meta-zdrop", type=float, default=3.0)
    g.add_argument("--meta-decay", type=float, default=0.9)
    g.add_argument("--meta-no-restart", action="store_true")
    g.add_argument("--meta-grace", type=int, default=32)
    g.add_argument("--meta-min-cnt", type=float, default=8.0)
    g.add_argument("--meta-end", type=float, default=0.75)
    g.add_argument("--meta-zswap-out", type=float, default=-100.0,
                   help="replace a member of a full row only if its own "
                        "gradient z is at least this (default: off)")
    g.add_argument("--meta-fade", type=float, default=0.0,
                   help="> 0: scale a member the gradient wants gone by "
                        "this instead of removing it, until it is small")
    g.add_argument("--meta-fade-floor", type=float, default=0.1)
    g.add_argument("--meta-q-win", type=int, default=32,
                   help="source q: later positions summed per token")
    g.add_argument("--meta-init-file", type=str, default="",
                   help="start from the memberships and values of a saved "
                        "meta_tables*.pt (same seed and layout); with "
                        "--meta-rewire off they stay fixed: is a learned "
                        "table as good as GPT-2's when present from step 0?")
    g.add_argument("--meta-keep", type=int, default=0,
                   help="> 0: the worth rule. A token keeps this many "
                        "members past their trial; --embed-meta-k minus "
                        "this are trial slots (seam/meta_rewire.py)")
    g.add_argument("--meta-tenure", action="store_true",
                   help="with --meta-keep: the swap test on memberships "
                        "(trial members are shadows; seam/meta_rewire.py)")
    g.add_argument("--meta-no-remove", action="store_true",
                   help="tenure: never remove a member on evidence; it "
                        "leaves at value 0, by replacement or by a swap")
    g.add_argument("--meta-t0", type=float, default=2.0)
    g.add_argument("--meta-curv", type=float, default=1.0)
    g.add_argument("--meta-wsum", type=float, default=0.0,
                   help="worth rule: weight a meta's members by (worth / "
                        "mean)^this in the similarity sources' directions")
    g.add_argument("--meta-whatif-at", type=int, default=0,
                   help="at this step (a check step) run the what-if test: "
                        "meta_whatif.json")
    g.add_argument("--meta-ablate-at", type=int, default=0,
                   help="at this step (a check step), delete groups of "
                        "members and measure the loss: meta_ablate.json")
    g.add_argument("--meta-ablate-n", type=int, default=4000)
    g.add_argument("--meta-deflate", type=float, default=0.0,
                   help="similarity sources score the residual of the "
                        "token's vector after its current metas (0 = off)")
    g.add_argument("--meta-freeze-at", type=int, default=0,
                   help="stop rewiring the memberships from this step on")
    g.add_argument("--meta-log-top", type=int, default=3000,
                   help="log every membership change on this many of the "
                        "commonest tokens to meta_changes.jsonl (0 = off)")
    g.add_argument("--meta-hide", type=int, default=0,
                   help="estimator test: hide this many memberships per "
                        "token, rewire nothing, log the rank the estimate "
                        "gives them")

    g = ap.add_argument_group("attention")
    g.add_argument("--pool", type=int, default=32)
    g.add_argument("--nu", type=int, default=4)
    g.add_argument("--k-out", type=int, default=None)
    g.add_argument("--rho", type=float, default=0.999)
    g.add_argument("--qk-delta", type=int, default=32)
    g.add_argument("--qk-k", type=int, default=32)
    g.add_argument("--qk-adj-init", type=str, default="powerlaw",
                   choices=["random", "powerlaw"])
    g.add_argument("--qk-rewire", action="store_true",
                   help="learn the K/Q adjacency (seam/qk_rewire.py)")
    g.add_argument("--qk-untied", action="store_true",
                   help="separate K and Q adjacencies (cfg.qk_tied=False)")
    g.add_argument("--qk-track", type=int, default=64)
    g.add_argument("--qk-rewire-every", type=int, default=32)
    g.add_argument("--qk-admit", type=int, default=2)
    g.add_argument("--qk-ev-decay", type=float, default=0.05)
    g.add_argument("--qk-res-p", type=int, default=32,
                   help="K/Q nomination reservoir width per row")
    g.add_argument("--attn-heads", type=int, default=0,
                   help="head-labelled attention with this many heads "
                   "(seam/heads.py); --m is then ignored for --m-core")
    g.add_argument("--m-core", type=int, default=131072)
    g.add_argument("--out-norm", type=str, default="rms",
                   choices=["rms", "l1", "median"],
                   help="head attention: scale of retrieved outputs")
    g.add_argument("--out-sel", type=str, default="sum_abs",
                   choices=["sum_abs", "abs_sum"],
                   help="head attention: decode selection key, sum over "
                        "channels of |z| or |sum over channels of z|")
    g.add_argument("--pos-no-dedupe", action="store_true",
                   help="head attention: positional candidates per "
                        "occurrence (no per-token sort over the window)")
    g.add_argument("--q-no-dedupe", action="store_true",
                   help="head attention: query candidates per (pool entry, "
                        "slot) pair (no per-token sort)")
    g.add_argument("--sel-bf16", action="store_true",
                   help="head attention: wide selections on bf16 keys")
    g.add_argument("--wq-ev-norm", type=str, default="row",
                   choices=["chan", "row"],
                   help="head attention: W_Q evidence input scale over the "
                        "whole pool row (row) or per channel (chan)")
    g.add_argument("--attn-reserve", type=int, default=0,
                   help="head attention: attention slots guaranteed to the "
                        "strongest retrieved outputs")
    g.add_argument("--m-head", type=int, default=0,
                   help="core ids each head labels (the first m_head; 0 = "
                        "all m_core)")
    g.add_argument("--head-vmap", default="off", choices=["off", "hash", "drop"],
                   help="head attention: hash every core id into each "
                        "head's m_head slots (hash, a hash per head), or "
                        "slot i = id i and ids >= m_head dropped (off; "
                        "drop: the same through the map's code path)")
    g.add_argument("--k-core", type=int, default=64)
    g.add_argument("--pos-window", type=int, default=32)
    g.add_argument("--pos-k", type=int, default=32)
    g.add_argument("--pos-out", type=int, default=64)
    g.add_argument("--key-attn", type=int, default=8)
    g.add_argument("--q-floor", type=int, default=2)
    g.add_argument("--out-kv", type=int, default=64)
    g.add_argument("--out-kc", type=int, default=16)
    g.add_argument("--head-alpha", type=float, default=0.5)
    g.add_argument("--head-beta", type=float, default=0.25)
    g.add_argument("--head-attn-in", type=float, default=1.0)
    g.add_argument("--head-attn-off", type=float, default=-1.0,
                   help="off-diagonal attention-input entries of A start at "
                        "head_alpha * this (< 0: as --head-attn-in)")
    g.add_argument("--pool-split", action="store_true")
    g.add_argument("--rho-mode", type=str, default="hashed",
                   choices=["hashed", "layer"],
                   help="attention decay: from the pool hash (recipe) or "
                        "one learned value per layer (a model change)")
    g.add_argument("--value-sel", type=str, default="wv",
                   choices=["wv", "top", "diag"],
                   help="value scores: W_V on the pool hash (recipe), the "
                        "pool coefficients, or those times one learned "
                        "weight per core feature (model changes)")
    g.add_argument("--value-diag-scale", type=float, default=1.0,
                   help="learning-rate multiplier of --value-sel diag's "
                        "weights")
    g.add_argument("--pos-sel", default="",
                   help="comma list of selections that rank by the signed "
                        "value, not its magnitude, and emit no negative "
                        "value: ncap, gate, attn, or all (a model change)")
    g.add_argument("--gate-init-pos", action="store_true",
                   help="with --pos-sel gate: positive off-diagonal gate "
                        "init (ablation; a negative result)")
    g.add_argument("--mlp-over", "--pos-over", dest="mlp_over", type=int,
                   default=0,
                   help="extra MLP outputs computed; the K_core largest "
                        "values are written (a model change)")
    g.add_argument("--pos-ste", action="store_true",
                   help="with --pos-sel gate: a zeroed output takes the "
                        "gradient that would raise it (ablation)")
    g.add_argument("--checkpoint-heads", action="store_true",
                   help="recompute head attention in backward (memory)")
    g.add_argument("--no-copy-readout", action="store_true")
    g.add_argument("--kv-cap", type=int, default=128)
    g.add_argument("--kv-evict-every", type=int, default=512,
                   help="eviction cadence in tokens (== --c-chunk)")
    g.add_argument("--kv-grace-frac", type=float, default=0.0)
    g.add_argument("--gate-mode", type=str, default="off",
                   choices=["off", "rms"], help="decode noise gate")
    g.add_argument("--gate-c", type=float, default=2.0)
    g.add_argument("--evict-dump", action="store_true",
                   help="deposit evicted incumbents' values into the "
                        "readout accumulator (cfg.evict_dump)")
    g.add_argument("--evict-fused", action="store_true",
                   help="deferred-deposit implementation of --evict-dump")

    g = ap.add_argument_group("MLP")
    g.add_argument("--mlp", type=str, default="gated_sparse",
                   choices=["gated_sparse"])
    g.add_argument("--mlp-delta", type=int, default=8,
                   help="gate fan-out per feature")
    g.add_argument("--gate-track", type=int, default=32,
                   help="tracked fan-out per row (live + shadow slots)")
    g.add_argument("--gate-adj-init", type=str, default="powerlaw",
                   choices=["random", "powerlaw"])
    g.add_argument("--gate-adj-alpha", type=float, default=1.0)
    g.add_argument("--gate-init-std", type=float, default=0.1)
    g.add_argument("--gate-props", type=int, default=8)
    g.add_argument("--no-rewire", action="store_true",
                   help="frozen gate and MLP edge-table wiring "
                        "(cfg.rewire=False; K/Q has --qk-rewire)")
    g.add_argument("--rw-swap-end", type=float, default=0.75,
                   help="swap allowance cosine reaches 0 at this fraction "
                        "of the run (seam/swap_test.py)")
    g.add_argument("--rw-t0", type=float, default=2.0,
                   help="swap test significance: G^2 > t0^2 F")
    g.add_argument("--rw-trial", type=float, default=2.0,
                   help="refresh windows a new live edge is shielded")
    g.add_argument("--rw-max-swaps", type=int, default=1,
                   help="swap test: swaps per row per refresh")
    g.add_argument("--gate-ev-decay", type=float, default=0.05,
                   help="evidence EMA decay per refresh window (gate, "
                        "a1s / a2s)")
    g.add_argument("--gate-admit-every", type=int, default=4,
                   help="gate admission fires every this many refreshes")
    g.add_argument("--rw-worthless-t", type=float, default=0.0,
                   help="also replace every out-of-grace shadow with t below "
                        "this at each admission (0 = legacy cap only)")
    g.add_argument("--rw-grace-steps", type=int, default=0,
                   help="grace in steps (0 = one admission, legacy)")
    g.add_argument("--rw-race", action="store_true",
                   help="shared-draw race nomination (seam/rw_race.py): one "
                   "Exp draw per (token, target) shared by all source rows, "
                   "all survivors compete, tracked targets skipped, buckets "
                   "re-salted per admission window")
    g.add_argument("--rw-stats-every", type=int, default=0,
                   help="log admission/promotion stats every N steps")
    g.add_argument("--refresh-every", type=int, default=32,
                   help="per-row phase length of the gate / edge-table "
                        "rewiring, in steps")
    g.add_argument("--sm-nh", type=int, default=0, help="neurons (0 = m)")
    g.add_argument("--sm-track", type=int, default=64,
                   help="track: tracked slots per a1s/a2s row")
    g.add_argument("--sm-res-p", type=int, default=32,
                   help="track: reservoir buckets per a1s/a2s row")
    g.add_argument("--sm-race-every", type=int, default=1,
                   help="track: run the a1s/a2s race on micro-batches with "
                        "index %% N == 0 (evidence on every micro-batch)")
    g.add_argument("--adj-strata", action="store_true",
                   help="stratified power-law init of the gate and K/Q "
                   "adjacencies: embedded events vs free features, each with "
                   "its own power law (init._strata_powerlaw)")
    g.add_argument("--adj-free-share", type=float, default=-1.0,
                   help="free-feature share of adjacency draws (<0: size "
                   "share)")
    g.add_argument("--sm-delta", type=int, default=8, help="drive fan-out")
    g.add_argument("--sm-d2", type=int, default=0,
                   help="read fan-in per output feature (0 = --sm-delta)")
    g.add_argument("--sm-a1-init", type=str, default="uniform",
                   choices=["uniform", "powerlaw"])
    g.add_argument("--sm-alpha", type=float, default=1.0)
    g.add_argument("--sm-indeg-cap", type=float, default=0.0,
                   help="a1 in-degree cap: a neuron already fed by >= this "
                        "x the mean number of features (m x sm-delta / "
                        "sm-nh) takes no new drive edge at rewiring (0 = "
                        "off; a model change, seam/sm_rewire.py refresh)")
    g.add_argument("--sm-read-core-rows", action="store_true",
                   help="memory: the MLP read table a2/g2, its rewiring "
                        "buffers and optimizer rows keep only the rows an "
                        "output can be (core ids under --attn-heads); the "
                        "same model (seam/sm_read.py)")
    g.add_argument("--rw-price-kind", type=str, default="",
                   choices=["", "zipf", "util"],
                   help="wiring balance by prices (seam/rw_price.py; a "
                        "model change): zipf = target in-degree ~ rank^-s, "
                        "util = marginal cost of deg log deg; '' = off")
    g.add_argument("--rw-price-tables", type=str, default="a1,gate")
    g.add_argument("--rw-price-s", type=float, default=1.0)
    g.add_argument("--rw-price-beta", type=float, default=0.0)
    g.add_argument("--rw-price-eta", type=float, default=0.0)
    g.add_argument("--rw-price-neg", action="store_true")
    g.add_argument("--rw-price-max", type=float, default=8.0)
    g.add_argument("--rw-price-nosig", action="store_true")
    g.add_argument("--rw-price-adm", action="store_true")
    g.add_argument("--rw-price-seed", type=int, default=0)
    g.add_argument("--rw-sal-floor", type=float, default=0.0,
                   help="a1 rewiring: a live edge's curvature is at least "
                        "this x its row's mean live curvature (0 = off)")
    g.add_argument("--rw-deg-race", type=float, default=0.0,
                   help="a1 rewiring: the race weighs a target by "
                        "((mean in-degree + 1) / (in-degree + 1))^this "
                        "(0 = off)")
    g.add_argument("--sm-ncap", type=int, default=0,
                   help="cap on driven neurons per token (0 = none)")
    g.add_argument("--sm-agg", type=str, default="sort",
                   choices=["sort", "bitmap"],
                   help="neuron drive kernel: sort (sst_fwd) or bitmap "
                        "(sort-free; the same list)")
    g.add_argument("--sm-lookup", type=str, default="search",
                   choices=["search", "bitmap", "bitmap-fused"],
                   help="read / backward lookup of a target in the kept "
                        "neuron list: binary search or bitmap + rank (same "
                        "numbers)")
    g.add_argument("--sm-agg-cap", type=int, default=0,
                   help="bitmap: dense table entries per token (0 = cannot "
                        "overflow); a speed knob for large fan-outs")
    g.add_argument("--sm-gp-init", type=float, default=1.0)
    g.add_argument("--ws-rank", type=int, default=0,
                   help="linear workspace of this rank inside the gated "
                        "sparse MLP (seam/workspace.py; 0 = absent; the "
                        "recipe uses 128)")
    g.add_argument("--ws-e-init", type=float, default=1.0,
                   help="workspace E init scale: N(0, s^2 / r)")
    g.add_argument("--mlp-out", type=str, default="read",
                   choices=["read", "push"],
                   help="gated_sparse: neurons reach the outputs through the "
                        "read table (default) or a push table of --push-c "
                        "targets per neuron (seam/push_mlp.py; the recipe "
                        "uses push)")
    g.add_argument("--push-price-kind", type=str, default="",
                   choices=["", "zipf", "util"],
                   help="push: prices on the push table only (rw_price beta/s/max)")
    g.add_argument("--push-free-only", type=int, default=0,
                   help="push: targets only free ids (init + rewiring)")
    g.add_argument("--free-home", type=int, default=0,
                   help="> 0: each layer's starting gate targets drawn from "
                   "a hashed home set of this many free ids; -1: free ids "
                   "// layers")
    g.add_argument("--free-home-push", type=int, default=0,
                   help="free-home: the push table's starting targets too")
    g.add_argument("--gate-free-only", type=int, default=0,
                   help="gate: off-diagonal edges target only free ids "
                   "(init + rewiring); slot 0 unchanged")
    g.add_argument("--push-indeg-cap", type=int, default=0,
                   help="push: max push edges into one target per layer (0 = off)")
    g.add_argument("--push-c", type=int, default=32,
                   help="push: targets per neuron")
    g.add_argument("--push-switch", type=int, default=0, choices=[0, 1],
                   help="push: switched roles (neurons select via key z + "
                        "lam s_self and give the linear term; the gate "
                        "multiplies; seam/push_mlp.py; a model change)")
    g.add_argument("--push-switch-lam", type=float, default=1.0,
                   help="push_switch: weight of the self vote in the key")
    g.add_argument("--push-beta-init", type=float, default=0.0,
                   help="push: beta (selection key p + beta z, value + "
                        "beta z); >= 0")
    g.add_argument("--push-beta-learn", type=int, default=0, choices=[0, 1],
                   help="push: learn beta (one scalar per layer)")
    g.add_argument("--push-beta-floor", type=float, default=0.0,
                   help="push: learned beta clamped to >= this after each "
                        "step")
    g.add_argument("--push-init", type=str, default="drivers",
                   choices=["drivers", "tied"],
                   help="push: starting targets (seam/push_mlp.py)")
    g.add_argument("--push-w0", type=float, default=0.0,
                   help="push tied: slot-0 weight (0 = 1 / sqrt(push_c))")
    g.add_argument("--push-tie-slots", type=int, default=7,
                   help="push tied: gate slots voting for preferred ids")
    g.add_argument("--push-tie-lambda", type=float, default=1.0,
                   help="push tied: those votes' weight / the drive weight")
    g.add_argument("--push-tie-every", type=int, default=256,
                   help="push: tie_rate readout cadence in steps (at the "
                        "log cadence; 0 = off)")

    g = ap.add_argument_group("engineering")
    g.add_argument("--c-chunk", type=int, default=512)
    g.add_argument("--c-score", type=int, default=128)
    g.add_argument("--cand-cap", type=int, default=512)
    g.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp32"])
    g.add_argument("--backend", type=str, default="cuda",
                   choices=["reference", "cuda"])
    g.add_argument("--no-checkpoint", action="store_true",
                   help="no activation checkpointing of the attention scan "
                        "(faster; fits at the recipe's batch)")
    g.add_argument("--gamma-attn-init", type=float, default=None)
    g.add_argument("--seed", type=int, default=1337)


def cfg_from_args(args) -> SeamConfig:
    return SeamConfig(
        L=args.layers, T=args.seq_len, m=args.m, K=args.k, d=args.d,
        unembed_d=args.unembed_d, embed_win=args.embed_win,
        embed_order=args.embed_order,
        embed_metas=args.embed_metas, embed_meta_k=args.embed_meta_k,
        meta_init=args.meta_init, meta_e0=args.meta_e0,
        embed_lr_mult=args.embed_lr_mult,
        meta_rewire=args.meta_rewire, meta_src=args.meta_src,
        meta_every=args.meta_every, meta_b_every=args.meta_b_every,
        meta_c_every=args.meta_c_every, meta_admit=args.meta_admit,
        meta_cap=args.meta_cap, meta_size_cap=args.meta_size_cap,
        meta_start=args.meta_start,
        meta_z0=args.meta_z0, meta_zswap=args.meta_zswap,
        meta_zdrop=args.meta_zdrop,
        meta_decay=args.meta_decay, meta_restart=not args.meta_no_restart,
        meta_grace=args.meta_grace, meta_min_cnt=args.meta_min_cnt,
        meta_end=args.meta_end, meta_hide=args.meta_hide,
        meta_freeze_at=args.meta_freeze_at, meta_log_top=args.meta_log_top,
        meta_q_win=args.meta_q_win,
        meta_deflate=args.meta_deflate,
        meta_keep=args.meta_keep, meta_t0=args.meta_t0,
        meta_wsum=args.meta_wsum, meta_tenure=args.meta_tenure,
        meta_remove=not args.meta_no_remove,
        meta_curv=args.meta_curv, meta_ablate_at=args.meta_ablate_at,
        meta_whatif_at=args.meta_whatif_at,
        meta_zswap_out=args.meta_zswap_out, meta_fade=args.meta_fade,
        meta_fade_floor=args.meta_fade_floor,
        pool=args.pool, nu=args.nu, K_out=args.k_out, rho=args.rho,
        qk_delta=args.qk_delta, qk_k=args.qk_k,
        qk_adj_init=args.qk_adj_init, qk_rewire=args.qk_rewire,
        qk_tied=not args.qk_untied, qk_track=args.qk_track,
        qk_rewire_every=args.qk_rewire_every,
        qk_admit=args.qk_admit,
        qk_ev_decay=args.qk_ev_decay,
        attn_heads=args.attn_heads, m_core=args.m_core, m_head=args.m_head,
        head_vmap=args.head_vmap,
        out_norm=args.out_norm, attn_reserve=args.attn_reserve,
        out_sel=args.out_sel, wq_ev_norm=args.wq_ev_norm,
        sel_bf16=args.sel_bf16, pos_dedupe=not args.pos_no_dedupe,
        q_dedupe=not args.q_no_dedupe,
        K_core=args.k_core,
        pos_window=args.pos_window, pos_k=args.pos_k, pos_out=args.pos_out,
        key_attn=args.key_attn, q_floor=args.q_floor, out_kv=args.out_kv,
        out_kc=args.out_kc,
        head_alpha=args.head_alpha, head_beta=args.head_beta,
        head_attn_in=args.head_attn_in, head_attn_off=args.head_attn_off,
        pool_split=args.pool_split,
        rho_mode=args.rho_mode, value_sel=args.value_sel,
        value_diag_scale=args.value_diag_scale,
        pos_sel=args.pos_sel,
        gate_init_pos=args.gate_init_pos, pos_ste=args.pos_ste,
        mlp_over=args.mlp_over,
        checkpoint_heads=args.checkpoint_heads,
        copy_readout=not args.no_copy_readout,
        kv_cap=args.kv_cap, kv_evict_every=args.kv_evict_every,
        kv_grace_frac=args.kv_grace_frac,
        gate_mode=args.gate_mode, gate_c=args.gate_c,
        evict_dump=args.evict_dump, evict_fused=args.evict_fused,
        mlp=args.mlp, mlp_delta=args.mlp_delta, gate_track=args.gate_track,
        gate_adj_init=args.gate_adj_init, gate_adj_alpha=args.gate_adj_alpha,
        gate_init_std=args.gate_init_std, gate_props=args.gate_props,
        rewire=not args.no_rewire, rw_swap_end=args.rw_swap_end,
        rw_t0=args.rw_t0, rw_trial=args.rw_trial,
        rw_max_swaps=args.rw_max_swaps, gate_ev_decay=args.gate_ev_decay,
        qk_res_p=args.qk_res_p,
        gate_lr=args.gate_lr, refresh_every=args.refresh_every,
        gate_admit_every=args.gate_admit_every,
        rw_worthless_t=args.rw_worthless_t, rw_grace_steps=args.rw_grace_steps,
        rw_stats_every=args.rw_stats_every,
        rw_race=args.rw_race,
        adj_strata=args.adj_strata, adj_free_share=args.adj_free_share,
        sm_track=args.sm_track,
        sm_res_p=args.sm_res_p, sm_race_every=args.sm_race_every,
        sm_nh=args.sm_nh, sm_delta=args.sm_delta, sm_d2=args.sm_d2,
        sm_a1_init=args.sm_a1_init, sm_alpha=args.sm_alpha,
        sm_indeg_cap=args.sm_indeg_cap,
        sm_read_core_rows=args.sm_read_core_rows,
        rw_price_kind=args.rw_price_kind,
        rw_price_tables=args.rw_price_tables, rw_price_s=args.rw_price_s,
        rw_price_beta=args.rw_price_beta, rw_price_eta=args.rw_price_eta,
        rw_price_neg=args.rw_price_neg, rw_price_max=args.rw_price_max,
        rw_price_sig=not args.rw_price_nosig,
        rw_price_adm=args.rw_price_adm,
        rw_price_seed=args.rw_price_seed,
        rw_sal_floor=args.rw_sal_floor, rw_deg_race=args.rw_deg_race,
        sm_ncap=args.sm_ncap, sm_gp_init=args.sm_gp_init,
        ws_rank=args.ws_rank, ws_e_init=args.ws_e_init,
        mlp_out=args.mlp_out, push_c=args.push_c,
        push_indeg_cap=args.push_indeg_cap,
        push_free_only=bool(args.push_free_only),
        gate_free_only=bool(args.gate_free_only),
        free_home=args.free_home,
        free_home_push=bool(args.free_home_push),
        push_price_kind=args.push_price_kind,
        push_beta_init=args.push_beta_init,
        push_switch=bool(args.push_switch),
        push_switch_lam=args.push_switch_lam,
        push_beta_learn=bool(args.push_beta_learn),
        push_beta_floor=args.push_beta_floor, push_init=args.push_init,
        push_w0=args.push_w0, push_tie_slots=args.push_tie_slots,
        push_tie_lambda=args.push_tie_lambda,
        push_tie_every=args.push_tie_every,
        sm_agg=args.sm_agg, sm_agg_cap=args.sm_agg_cap,
        sm_lookup=args.sm_lookup,
        C_chunk=args.c_chunk, C_score=args.c_score, cand_cap=args.cand_cap,
        dtype=args.dtype, backend=args.backend,
        checkpoint_attention=not args.no_checkpoint,
        gamma_attn_init=args.gamma_attn_init, seed_init=args.seed,
        **_vocab_kw(args),
    )


def _vocab_kw(args) -> dict:
    """The vocabulary comes from the data directory's meta.json (the
    tokenizer it was prepared with; GPT-2 when absent), so the embedding and
    the output matrix always match the tokens fed. Callers without --data
    keep the config's GPT-2 default."""
    data = getattr(args, "data", None)
    if not data:
        return {}
    from train.data import data_vocab
    from train.tokenizers import padded
    v = data_vocab(data)
    return {"vocab_size": v, "vocab_size_padded": padded(v)}


def add_train_args(ap: argparse.ArgumentParser) -> None:
    g = ap.add_argument_group("run")
    g.add_argument("--data", type=str, default=None)
    g.add_argument("--out", type=str, default="out/run")
    g.add_argument("--batch-size", type=int, default=128, help="sequences per GPU")
    g.add_argument("--grad-accum", type=int, default=1,
                   help="micro-batches per step. With --tiers the tier "
                        "horizons are counted in micro-batches, so this and "
                        "the micro-batch size (world x batch-size x T) are "
                        "hyperparameters, not a memory setting: rescaling "
                        "it with the GPU count changes the run "
                        "(docs/TRAINING.md)")
    g.add_argument("--max-tokens", type=float, default=1e9)
    g.add_argument("--halt-step", type=int, default=0,
                   help="stop after this step while keeping the max-tokens "
                        "lr/anneal schedule (0 = run the full schedule)")
    g.add_argument("--log-every", type=int, default=10)
    g.add_argument("--eval-every", type=int, default=250)
    g.add_argument("--eval-batch", type=int, default=0,
                   help="sequences per GPU per validation batch (8 batches); "
                        "0 = --batch-size. The validation sample is the "
                        "first eval-batch offsets of each batch's draw, so "
                        "runs at different --batch-size compare on the same "
                        "tokens only at the same eval batch (at "
                        "B=16 the default is a 131k-token quarter of B=64's "
                        "524k-token sample)")
    g.add_argument("--eval-world", type=int, default=0,
                   help="> 0: the validation sample is the one a run on this "
                        "many GPUs draws (8 batches of --eval-batch "
                        "sequences per GPU), whatever the number of GPUs of "
                        "this run (which must divide it): each rank "
                        "evaluates its share of those draws, so runs on 1, "
                        "2, 4 and 8 GPUs read the SAME validation tokens at "
                        "equal --eval-batch. 0 = this run's own GPUs")
    g.add_argument("--eval-final-x", type=int, default=1,
                   help="the final validation uses this many times the 8 "
                        "batches (the same draws first, then further ones)")
    g.add_argument("--ckpt-every", type=int, default=1000)
    g.add_argument("--no-final-ckpt", action="store_true",
                   help="skip the end-of-run checkpoint")
    g.add_argument("--resume", action="store_true")
    g.add_argument("--wandb", action="store_true")
    g.add_argument("--wandb-project", type=str, default="seam")
    g.add_argument("--run-name", type=str, default=None)

    g = ap.add_argument_group("optimization")
    g.add_argument("--lr", type=float, default=2e-3, help="MasterAdamW peak lr")
    g.add_argument("--warmup", type=int, default=500)
    g.add_argument("--grad-clip", type=float, default=1.0)
    g.add_argument("--edge-lr", type=float, default=None,
                   help="EdgeAdam peak lr for the MLP edge tables g1s/g2s "
                        "(default: --lr)")
    g.add_argument("--qk-opt", type=str, default="edge",
                   choices=["edge", "adamw"],
                   help="optimizer for the selection gains g_q/g_k: EdgeAdam "
                        "(recipe) or MasterAdamW's no-decay group")
    g.add_argument("--qk-lr", type=float, default=None,
                   help="EdgeAdam peak lr for g_q/g_k (default: --edge-lr, "
                        "else --lr)")
    g.add_argument("--gate-lr", type=float, default=0.005,
                   help="the gate G's own Adam lr")
    g.add_argument("--gate-opt", type=str, default="adam",
                   choices=["adam", "edge"],
                   help="the gate G's optimizer: its own per-weight Adam in "
                   "model._gate_rewire_step (adam), or EdgeAdam at --gate-lr "
                   "(edge; factored second moment, on the tiers with --tiers)")
    g.add_argument("--tiers", action="store_true",
                   help="visit-tiered cadence for the row optimizers "
                        "(train/tiers.py); needs --grad-accum >= 2. "
                        "Horizons are in micro-batches: match world x "
                        "batch-size and --grad-accum to reproduce a run")
    g.add_argument("--qk-tiers", action="store_true",
                   help="--qk-opt edge only: g_q/g_k (head attention: W_Q, "
                   "its core rows) under the tier cadence")
    g.add_argument("--push-tiers", action="store_true",
                   help="push MLP + --tiers: push_w on a tier map of its own "
                   "over NEURON rows, from the kept-neuron lists")
    g.add_argument("--tier-nmin", type=float, default=64.0,
                   help="per-layer visit floor per micro-update")
    g.add_argument("--tier-every", type=int, default=100,
                   help="re-tier cadence (steps)")
    g.add_argument("--tier-cap", type=int, default=16384,
                   help="max rows in each fast tier")
    g.add_argument("--tier-lrmult", type=float, default=1.0,
                   help="lr multiplier for fast-tier interior micro-steps")
    g.add_argument("--tier-set", type=str, default="1,2,4,8",
                   help="allowed horizons (micro-batches)")

    g = ap.add_argument_group("robustness")
    g.add_argument("--spike-report", type=float, default=0.0,
                   help="> 0: when the gradient norm exceeds this many "
                        "times its running median, print which parameters "
                        "carry it (a diagnostic; changes nothing)")
    g.add_argument("--nan-skip", action="store_true",
                   help="skip the update when the global grad norm or any "
                        "outside-optimizer grad is non-finite or huge")
    g.add_argument("--skip-gnorm-x", type=float, default=0.0,
                   help="with --nan-skip, > 0: also discard a step whose "
                        "gradient norm exceeds this many times the median "
                        "of the last 64 applied steps' (needs 32 applied "
                        "steps; the 1e4 bound of --nan-skip made relative). "
                        "A TRAINING-RULE CHANGE: off by default, 100 in "
                        "the recipe")
    g.add_argument("--edge-upd-clip", type=float, default=0.0,
                   help="EdgeAdam: clamp each edge's normalized update to "
                        "+-this (0 = off; the recipe uses 5)")
    g.add_argument("--sync-check-every", type=int, default=100,
                   help="every N steps, compare a bitwise fingerprint of "
                        "every parameter and shared buffer across ranks and "
                        "stop the run on any difference (train/sync_check.py; "
                        "0 = off)")


def main() -> None:
    ap = argparse.ArgumentParser()
    add_model_args(ap)
    add_train_args(ap)
    args = ap.parse_args()

    ddp = "RANK" in os.environ
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    device = f"cuda:{local_rank}"
    torch.cuda.set_device(device)
    master = rank == 0
    cfg = cfg_from_args(args)
    if ddp:
        dist.init_process_group("nccl")

    torch.manual_seed(args.seed)
    model = SeamModel(cfg).to(device)
    if master:
        n_params = sum(p.numel() for p in model.parameters())
        print(f"params: {n_params/1e6:.1f}M | vocab={cfg.vocab_size} "
              f"m={cfg.m} L={cfg.L} "
              f"mlp={cfg.mlp} pool={cfg.pool} nu={cfg.nu} K_out={cfg.K_out} "
              f"N_c={cfg.n_cand_eff} git={git_sha()[:12]}", flush=True)

    if cfg.evict_dump and cfg.evict_fused and args.backend == "cuda":
        # PRE-WARM the deposit-densify autotune buckets: the deposit width
        # crosses pow2 buckets as training progresses, and a MID-RUN triton
        # autotune's do_bench/synchronize interleaves with other ranks'
        # pending DDP collectives -> cross-rank busy-deadlock with no NCCL
        # timeout. Autotune every bucket BEFORE the first collective.
        # The counted path (kernels/evict_dense.py, the default) has ONE
        # autotuned forward and backward per code width, whatever the
        # deposit width: warm them on a deposit stream shaped like the
        # recipe's (~900 deposits of 1,152 slots per token, 2,048 tokens),
        # so the configs are timed on a realistic load. SEAM_EVICT_PADDED:
        # every power-of-two bucket of the padded path.
        from seam.attention import _Densify
        from seam.kernels import evict_dense
        _dt = torch.bfloat16 if cfg.dtype == "bf16" else torch.float32
        _g = torch.Generator(device=device).manual_seed(0)
        _ic = torch.randint(0, model.sign_table.shape[0], (1, 2048, 1152),
                            generator=_g, device=device, dtype=torch.int32)
        _gone = torch.rand(1, 2048, 1152, generator=_g, device=device) < 0.8
        _ec = (torch.randn(1, 2048, 1152, generator=_g, device=device)
               * _gone).to(_dt).requires_grad_(True)
        if evict_dense.usable(_ec, model.sign_table):
            evict_dense.evict_densify(_ic, _ec, _gone, model.sign_table,
                                      cfg.K ** -0.5).float().sum().backward()
        else:
            kp = 128
            while kp <= 8192:
                _ic = torch.zeros(1, 8, kp, dtype=torch.int32, device=device)
                _ec = torch.zeros(1, 8, kp, dtype=_dt, device=device,
                                  requires_grad=True)
                _Densify.apply(_ic, _ec, model.sign_table,
                               cfg.K ** -0.5).float().sum().backward()
                kp *= 2
        del _ic, _ec, _gone
        torch.cuda.synchronize()
        if master:
            print("[warmup] deposit-densify buckets autotuned", flush=True)

    raw_model = model
    # ONE gradient sum across the GPUs per step. DDP sums every parameter's
    # gradient after every backward (5.4 GiB per GPU at the recipe, 8 times
    # a step: ~90 ms of a 2.0 s step on 4 B200s, measured as the backward's
    # difference between 1 and 4 ranks). The step only needs the SUM over
    # the micro-batches, so the interior backward passes skip the collective
    # (DDP's no_sync) and the last one sums the accumulated gradients; the
    # rows the tiers step between micro-batches get their own small
    # collective (tiers.micro_step). The same averages, with the sum over
    # micro-batches taken before the sum over ranks instead of after: equal
    # at fp32 rounding, and still identical on every rank (rank identity: every
    # value a rank applies comes out of a collective).
    # SEAM_SYNC_EVERY_MICRO=1 keeps the sum after every backward.
    # On one rank under DDP the interior backward passes skip DDP's (then
    # trivial) sum as well (defer_sum), which lets them take the direct
    # gradient path below; the tiers need no collective there.
    defer_sum = (ddp and args.grad_accum > 1
                 and not os.environ.get("SEAM_SYNC_EVERY_MICRO"))
    sync_once = defer_sum and world > 1

    if ddp:
        # broadcast_buffers=False: DDP's default ships every buffer from
        # rank 0 at the START OF EVERY FORWARD; the adjacencies are buffers
        # (GiB per step at m=2^18) that change only at a refresh, and the
        # refresh keeps them rank-identical by construction.
        # static_graph=True (DDP's static-graph mode) asserts when a
        # backward runs without its gradient sum (reducer.cpp
        # expect_autograd_hooks_), which is what defer_sum does on the
        # interior micro-batches; without it DDP needs every parameter
        # to receive a gradient in every backward, which holds here
        model = torch.nn.parallel.DistributedDataParallel(
            raw_model, device_ids=[local_rank],
            gradient_as_bucket_view=True, static_graph=not defer_sum,
            broadcast_buffers=False)

    tokens_per_step = world * args.batch_size * args.grad_accum * cfg.T
    total_steps = int(args.max_tokens // tokens_per_step)
    # --halt-step stops the loop early WITHOUT changing the schedule: the
    # lr cosine, the swap anneal and _total_steps derive from max_tokens
    stop_step = min(total_steps, args.halt_step) if args.halt_step else total_steps
    raw_model._total_steps = total_steps
    mrw = raw_model.__dict__.get("meta_rw")
    if cfg.embed_metas and cfg.meta_init == "seed":
        # meta a's first member: the a-th most frequent token of the first
        # 1e8 training tokens (every rank reads the same file)
        from seam.meta_rewire import seed_metas
        import numpy as _np
        _tk = _np.memmap(os.path.join(args.data, "train.bin"),
                         dtype=_np.uint16, mode="r")[:100_000_000]
        _c = _np.bincount(_tk, minlength=cfg.vocab_size)
        top = torch.from_numpy(
            _np.argsort(-_c, kind="stable")[:cfg.embed_metas].copy())
        seed_metas(raw_model, top)
        if master:
            print(f"metas: {cfg.embed_metas} seeded with the most frequent "
                  f"tokens, {cfg.embed_meta_k} slots per token", flush=True)
    if cfg.embed_metas and args.meta_init_file:
        _t = torch.load(args.meta_init_file, map_location="cpu")
        if not torch.equal(_t["meta_ids"].long(),
                           raw_model.meta_ids.cpu().long()) or \
                _t["supports"].shape != raw_model.embed_supports.shape:
            raise SystemExit("--meta-init-file: a different layout (seed, "
                             "--embed-metas or --embed-meta-k)")
        with torch.no_grad():
            raw_model.embed_supports.copy_(_t["supports"].to(
                raw_model.embed_supports.dtype))
            raw_model.embed_values.copy_(_t["values"].to(
                raw_model.embed_values.dtype))
        if master:
            print(f"metas: {int((_t['supports'][:, 1:] >= 0).sum())} "
                  f"memberships loaded from {args.meta_init_file}",
                  flush=True)
    if mrw is not None:
        mrw.total_steps = total_steps
        # every token's share of the corpus, for the change log
        import numpy as _np
        _c = _np.bincount(_np.memmap(
            os.path.join(args.data, "train.bin"), dtype=_np.uint16,
            mode="r")[:100_000_000], minlength=cfg.vocab_size)
        mrw.freq = torch.from_numpy(
            (_c[:cfg.vocab_size] / max(1, _c.sum())).astype("float32"))
        if cfg.meta_hide:
            nh = mrw.hide(cfg.meta_hide)
            if master:
                print(f"metas: observe mode, {nh} memberships hidden "
                      f"({cfg.meta_hide} per token)", flush=True)
    # tokens per rank per step: the swap test's evidence sums per-token
    # gradients of mean loss / accum (seam/swap_test.py)
    raw_model._tok_scale = float(args.batch_size * cfg.T * args.grad_accum)
    raw_model._sm_diag_every = args.log_every

    # ---- optimizers (module docstring) ----
    edge_lr = args.edge_lr or args.lr
    qk_lr = args.qk_lr or edge_lr
    excl: tuple = ()
    row_opts = []          # every optimizer outside MasterAdamW
    edge_mlp = edge_qk = edge_push = None
    # both tables have FEATURE rows and NEURON targets
    tabs = []
    push = cfg.mlp_out == "push"
    for blk in raw_model.blocks:
        tabs.append((blk.g1s, blk.a1s, cfg.sm_nh_eff))
        if not push:
            tabs.append((blk.g2s, blk.a2s, cfg.sm_nh_eff))
    edge_mlp = EdgeAdam(tabs, edge_lr, args.warmup, total_steps,
                        upd_clip=args.edge_upd_clip,
                        short_rows=(cfg.sm_read_rows
                                    if cfg.sm_read_rows < cfg.m
                                    and not push else None))
    if push:
        # the push table (seam/push_mlp.py): EdgeAdam like g2s, its
        # own instance (rows = neurons: not on the feature-row tiers;
        # stepped on the full-step clock), mom[layer]
        edge_push = EdgeAdam([(blk.push_w, blk.push_b, cfg.m_write)
                              for blk in raw_model.blocks], edge_lr,
                             args.warmup, total_steps,
                             upd_clip=args.edge_upd_clip,
                             # --push-tiers: the neuron tier map has a
                             # row nh more (the kept lists' sentinel)
                             short_rows=(cfg.sm_nh_eff if args.push_tiers
                                         else None))
        raw_model._edge_push_opt = edge_push
        row_opts.append(edge_push)
        excl += ("push_w",)
    # the a1s / a2s swap zeroes a new edge's momentum in place
    raw_model._edge_mlp_opt = edge_mlp
    row_opts.append(edge_mlp)
    excl += EDGE_TABLES
    if master:
        print(f"[opt] EdgeAdam on {len(tabs)} MLP edge tables at lr "
              f"{edge_lr:g}", flush=True)
    if args.qk_opt == "edge":
        # Table order [g_q, g_k] per block is what qk_rewire_step expects
        # from the momentum list (mom[2l] = g_q, mom[2l+1] = g_k).
        tabsQ = []
        for blk in raw_model.blocks:
            if cfg.attn_heads:
                # head attention: one query table W_Q over core rows
                tabsQ.append((blk.wq_g, blk.wq_adj, cfg.m_core))
                continue
            adj_q = blk.adj_qk_q if not cfg.qk_tied else blk.adj_qk
            tabsQ.append((blk.g_q, adj_q, cfg.m))
            tabsQ.append((blk.g_k, blk.adj_qk, cfg.m))
        edge_qk = EdgeAdam(tabsQ, qk_lr, args.warmup, total_steps,
                           upd_clip=args.edge_upd_clip,
                           # head attention: W_Q holds the core rows only, a
                           # prefix of the tier map's feature rows
                           short_rows=(cfg.m_core if cfg.attn_heads
                                       and args.qk_tiers else None))
        row_opts.append(edge_qk)
        excl += QK_TABLES
    edge_gate = None
    if args.gate_opt == "edge":
        # the gate G on EdgeAdam (the recipe): its per-weight Adam
        # decays every weight's second moment every step, so a rarely used
        # edge steps ~lr*sign(g) on its next visit -- the failure EdgeAdam
        # was built for. Rows = features (the tier map's rows), targets =
        # feature ids. model._gate_rewire_step then skips its own Adam (the
        # grads are consumed here first) and zeroes a swapped slot's
        # momentum in this optimizer (its v comes from the row x target
        # prior). gadj is excluded from MasterAdamW by name already.
        edge_gate = EdgeAdam([(blk.gadj, blk.adj, cfg.m)
                              for blk in raw_model.blocks], args.gate_lr,
                             args.warmup, total_steps,
                             upd_clip=args.edge_upd_clip)
        raw_model._edge_gate_opt = edge_gate
        row_opts.append(edge_gate)
        if master:
            print(f"[opt] EdgeAdam on {len(raw_model.blocks)} gate tables at "
                  f"lr {args.gate_lr:g}", flush=True)
        if master:
            print(f"[opt] EdgeAdam on {len(tabsQ)} K/Q gain tables at lr "
                  f"{qk_lr:g}{' + tiers' if args.qk_tiers else ''}",
                  flush=True)
    tiers = ptiers = None
    tier_opts = []
    if args.tiers:
        from train.tiers import VisitTiers
        assert args.grad_accum >= 2, "--tiers needs --grad-accum >= 2"
        tier_opts = [o for o in (edge_mlp, edge_gate) if o is not None]
        if args.qk_tiers:
            # head attention: W_Q has the m_core core rows, a prefix of the
            # map's rows (edge_qk.short_rows; the tiers step the due rows
            # below m_core). Its tier is the core feature's own visit count
            # (the pool's attention copies of i also train W_Q row i:
            # an approximation of its use).
            assert edge_qk is not None, "--qk-tiers needs --qk-opt edge"
            tier_opts.append(edge_qk)
        assert tier_opts, "--tiers: no row optimizer to tier"
        tiers = VisitTiers(cfg.m, args.grad_accum, args.tier_nmin,
                           args.tier_every, args.tier_cap, cfg.L, device,
                           allowed=tuple(int(x) for x in
                                         args.tier_set.split(",")),
                           head_lrmult=args.tier_lrmult)
        for b in raw_model.blocks:
            b.__dict__["tier_ref"] = tiers
        if master:
            print(f"[opt] tiers on {len(tier_opts)} row optimizers, set "
                  f"{tiers.allowed}", flush=True)
        if args.push_tiers:
            # the push table's rows are NEURONS: a tier map of their own,
            # counted from the kept-neuron lists (kernels/gated_sparse_mlp
            # forward, ntier_ref; row nh = the lists' sentinel, never
            # counted), same horizons and rules
            assert edge_push is not None, "--push-tiers needs the push MLP"
            ptiers = VisitTiers(cfg.sm_nh_eff + 1, args.grad_accum,
                                args.tier_nmin, args.tier_every,
                                args.tier_cap, cfg.L, device,
                                allowed=tuple(int(x) for x in
                                              args.tier_set.split(",")),
                                head_lrmult=args.tier_lrmult)
            for b in raw_model.blocks:
                b.__dict__["ntier_ref"] = ptiers
            if master:
                print("[opt] push table on a neuron tier map", flush=True)
    opt = MasterAdamW(raw_model, args.lr, args.warmup, total_steps,
                      exclude=excl)

    train_loader = ShardSampler(os.path.join(args.data, "train.bin"), cfg.T,
                                seed=args.seed, rank=rank, world=world)
    val_loader = ShardSampler(os.path.join(args.data, "val.bin"), cfg.T,
                              seed=args.seed + 1, rank=rank, world=world)

    os.makedirs(args.out, exist_ok=True)
    log_f = open(os.path.join(args.out, "metrics.jsonl"), "a") if master else None
    wb = None
    if args.wandb and master:
        import wandb
        # a resumed run continues the SAME wandb run (its id is kept next
        # to the checkpoints); rows for steps the first pass already
        # logged are dropped by wandb (the step axis is monotonic)
        _wid_f = os.path.join(args.out, "wandb_id")
        _wid = (open(_wid_f).read().strip()
                if args.resume and os.path.exists(_wid_f) else None)
        wb = wandb.init(project=args.wandb_project,
                        id=_wid, resume="allow" if _wid else None,
                        name=args.run_name or os.path.basename(args.out),
                        config={**asdict(cfg), **vars(args),
                                "git_sha": git_sha(),
                                "tokens_per_step": tokens_per_step,
                                "micro_tokens": world * args.batch_size * cfg.T,
                                "total_steps": total_steps,
                                "world_size": world})
    if wb is not None:
        with open(os.path.join(args.out, "wandb_id"), "w") as _f:
            _f.write(wb.id)
    micro_tokens = world * args.batch_size * cfg.T
    if master:
        print(f"steps: {total_steps} | tokens/step: {tokens_per_step} = "
              f"{args.grad_accum} micro-batches x {micro_tokens} tokens "
              f"({world} GPUs x B={args.batch_size} x T={cfg.T})"
              + (" | tiered: the micro-batch split is part of the run"
                 if tiers is not None else ""), flush=True)

    _feat: dict = {}
    if args.eval_world and args.eval_world % world:
        raise SystemExit(f"--eval-world {args.eval_world}: not a multiple "
                         f"of this run's {world} GPUs")

    def evaluate(n_batches: int = 8) -> float:
        """Validation loss, and the FIRING CENSUS of the same forward
        passes (into _feat, logged as feat/*): for every feature id, the
        number of validation positions (n_batches x batch x T x ranks,
        524,288 at the recipe) whose stream holds it with a nonzero value
        after the embedding and after each block.
          feat/unseen/<layer>   share of ids in no position of that layer
          feat/rare/<layer>     share seen, but under 1/10 of the mean rate
                                of their kind (core ids: the core slots'
                                fill / m_core; per-head copies likewise)
          feat/reached_by/<layer>  share seen in that layer or an earlier
                                one (features "created" late raise slowly)
          feat/never_any[_core|_head]  share seen in NO layer
          feat/rare_any         seen somewhere, but rare in every layer
        "Unseen" is a sample statement: a rate below ~1/100 of the mean at
        this sample size, not a proof that no wiring path reaches the id
        (an id nothing points at is always unseen; the converse can fail)."""
        raw_model.eval()
        tot, n = 0.0, 0
        # --eval-world: this rank stands in for the ranks r, r + world, ...
        # of a run on eval_world GPUs (the sampler's draw depends on the
        # rank alone besides the seed and the batch index)
        vranks = (range(rank, args.eval_world, world) if args.eval_world
                  else (rank,))
        fire = torch.zeros(len(raw_model.blocks) + 1, cfg.m,
                           dtype=torch.int64, device=device)
        raw_model.__dict__["_fire"] = fire
        try:
            with torch.no_grad():
                for vr in vranks:
                    val_loader.rank = vr
                    for i in range(n_batches):
                        x, y = val_loader.sample(
                            args.eval_batch or args.batch_size, i, device)
                        tot += raw_model(x, y)["loss"].item()
                        n += 1
        finally:
            raw_model.__dict__.pop("_fire", None)
            val_loader.rank = rank
        raw_model.train()
        v = torch.tensor(tot / n, device=device)
        if ddp:
            dist.all_reduce(v, dist.ReduceOp.AVG)
            dist.all_reduce(fire, dist.ReduceOp.SUM)
        if master:
            mc = getattr(cfg, "m_core", 0) or cfg.m
            mc = min(mc, cfg.m)
            c = fire.double()
            exp = torch.empty_like(c)          # mean count of the id's kind
            exp[:, :mc] = c[:, :mc].mean(1, keepdim=True)
            if mc < cfg.m:
                exp[:, mc:] = c[:, mc:].mean(1, keepdim=True)
            seen = c > 0
            rare = seen & (c < 0.1 * exp)
            names = ["emb"] + [f"l{i}" for i in range(len(raw_model.blocks))]
            reached = seen.cummax(0).values
            _feat.clear()
            for i, nm in enumerate(names):
                _feat[f"feat/unseen/{nm}"] = 1 - seen[i].double().mean().item()
                _feat[f"feat/rare/{nm}"] = rare[i].double().mean().item()
                _feat[f"feat/reached_by/{nm}"] = reached[i].double().mean().item()
            never = ~reached[-1]
            _feat["feat/never_any"] = never.double().mean().item()
            _feat["feat/never_any_core"] = never[:mc].double().mean().item()
            if mc < cfg.m:
                _feat["feat/never_any_head"] = never[mc:].double().mean().item()
            _feat["feat/rare_any"] = (
                reached[-1] & ~(seen & ~rare).any(0)).double().mean().item()
        del fire
        return v.item()

    def meta_ablate(step: int, n_batches: int = 16) -> None:
        """THE DELETION CHECK (rank 0; the other ranks wait at the next
        gradient sync): for each group of memberships from
        meta_rw.ablate_groups, set their values to 0, measure the
        validation loss on the same batches as the unchanged model, and
        put the difference next to what each criterion predicted."""
        def ev() -> float:
            raw_model.eval()
            tot = 0.0
            with torch.no_grad():
                for i in range(n_batches):
                    x, y = val_loader.sample(args.batch_size, i, device)
                    tot += raw_model(x, y)["loss"].double().item()
            raw_model.train()
            return tot / n_batches
        ev_ = raw_model.embed_values
        keep = ev_.data.clone()
        base = ev()
        rows = [{"name": "null", "delta": ev() - base, "n": 0}]
        for name, rr, cc, pred in mrw.ablate_groups(step, args.meta_ablate_n):
            ev_.data[rr, cc] = 0
            d = ev() - base
            ev_.data.copy_(keep)
            rows.append({"name": name, "delta": d, **pred})
            print(f"[ablate @{step}] {name:9s} n={pred['n']:5d} "
                  f"measured {d:+.6f} worth {pred['worth']:.6f} "
                  f"lin {pred['lin']:+.6f} quad {pred['quad']:.6f} "
                  f"val {pred['val_mean']:.3f} wst0 {pred['wst0']:.2f}",
                  flush=True)
        with open(os.path.join(args.out, "meta_ablate.json"), "w") as f:
            json.dump({"step": step, "base": base, "groups": rows}, f)

    def meta_whatif(step: int, n_batches: int = 64, p_on: float = 0.2,
                    win: int = 64, scales=(0.4, 0.2, 0.1, 0.05)) -> None:
        """THE WHAT-IF TEST (rank 0): can a forward pass tell a good
        membership from a bad one before it is admitted? Per kind of
        candidate (meta_rw.whatif_candidates), every position switches its
        token's candidate on with probability p_on in a no-gradient
        forward pass; d = loss with the probes - loss without, per
        position, on the same batch. Because the switching is random, for
        each token
            same[v]  = mean d at its ON positions - mean d at its OFF ones
            later[v] = the same for the sum of d over the next `win`
                       positions
        are unbiased estimates of what the candidate does to the token's
        own prediction and to the following ones. Reported: the pooled
        effects per kind, how often the estimate ranks the known-good
        candidate (hid) below a random one (rnd) as a function of the
        number of ON occurrences, and the same question put to the
        gradient evidence's score."""
        import math as _math
        cands0, z = mrw.whatif_candidates(step)
        mids = raw_model.meta_ids.to(device)
        V = raw_model.embed_supports.shape[0]
        own = raw_model.embed_values.detach().float()[:, 0]
        # every kind at several entry values (x the token's own value): the
        # first run (at 0.4 only) found EVERY kind raising the loss
        cands = {f"{k}@{sc}": (cm, sc) for sc in scales
                 for k, cm in cands0.items()}
        # ... and, as a check of the instrument, an EXISTING member switched
        # off at the same rate (kind "off": a random member per token)
        mem_ = raw_model.embed_supports[:, 1:] >= 0
        g_ = torch.Generator(device="cpu").manual_seed(99 + step)
        pick = torch.rand(mem_.shape, generator=g_).to(device)
        pick[~mem_] = -1.0
        ocol = torch.where(mem_.any(1), pick.argmax(1) + 1,
                           torch.zeros(V, dtype=torch.long, device=device))
        cands["off"] = (None, 0.0)
        res = {}
        acc = {k: {n: torch.zeros(V, dtype=torch.float64, device=device)
                   for n in ("n1", "s1", "q1", "n0", "s0", "q0", "l1", "l0",
                             "lq1", "lq0")} for k in cands}
        raw_model.eval()
        raw_model.__dict__["_per_token"] = True
        gen = torch.Generator(device="cpu").manual_seed(4321 + step)
        with torch.no_grad():
            for i in range(n_batches):
                x, y = val_loader.sample(args.batch_size, i, device)
                raw_model.__dict__["_probe"] = None
                base = raw_model(x, y)["loss_tok"].double()
                for k, (cm, sc) in cands.items():
                    on = (torch.rand(x.shape, generator=gen) < p_on).to(device)
                    if cm is None:
                        cid = ocol
                        on &= ocol[x] > 0
                        raw_model.__dict__["_probe"] = (None, None, None,
                                                        on, ocol)
                    else:
                        cid = torch.where(cm >= 0,
                                          mids[cm.clamp_min(0)].long(),
                                          torch.full_like(cm, -1))
                        on &= cid[x] >= 0
                        raw_model.__dict__["_probe"] = (on, cid, sc * own,
                                                        None, None)
                    d = raw_model(x, y)["loss_tok"].double() - base
                    cs = torch.cumsum(d, 1)
                    T_ = d.shape[1]
                    hi = (torch.arange(T_, device=device) + win).clamp_max(T_ - 1)
                    lat = cs[:, hi] - cs
                    a = acc[k]
                    for tag, m in (("1", on), ("0", ~on & (
                            (cid[x] >= 0) if cm is not None else (cid[x] > 0)))):
                        tf = x[m]
                        a["n" + tag].index_add_(0, tf, torch.ones_like(d[m]))
                        a["s" + tag].index_add_(0, tf, d[m])
                        a["q" + tag].index_add_(0, tf, d[m] ** 2)
                        a["l" + tag].index_add_(0, tf, lat[m])
                        a["lq" + tag].index_add_(0, tf, lat[m] ** 2)
        raw_model.__dict__["_probe"] = None
        raw_model.__dict__["_per_token"] = False
        raw_model.train()
        est = {}
        for k, a in acc.items():
            n1, n0 = a["n1"].clamp_min(1), a["n0"].clamp_min(1)
            same = a["s1"] / n1 - a["s0"] / n0
            late = a["l1"] / n1 - a["l0"] / n0
            v1 = (a["q1"] / n1 - (a["s1"] / n1) ** 2).clamp_min(0)
            v0 = (a["q0"] / n0 - (a["s0"] / n0) ** 2).clamp_min(0)
            se = (v1 / n1 + v0 / n0).sqrt()
            lv1 = (a["lq1"] / n1 - (a["l1"] / n1) ** 2).clamp_min(0)
            lv0 = (a["lq0"] / n0 - (a["l0"] / n0) ** 2).clamp_min(0)
            lse = (lv1 / n1 + lv0 / n0).sqrt()
            est[k] = (same, se, late, lse, a["n1"])
            N1, N0 = float(a["n1"].sum()), float(a["n0"].sum())
            res[k] = {"n_on": N1,
                      "same": float(a["s1"].sum() / max(N1, 1)
                                    - a["s0"].sum() / max(N0, 1)),
                      "later": float(a["l1"].sum() / max(N1, 1)
                                     - a["l0"].sum() / max(N0, 1))}
            print(f"[whatif @{step}] {k}: {int(N1)} probes; pooled effect on "
                  f"the same position {res[k]['same']:+.5f}, on the next "
                  f"{win} positions together {res[k]['later']:+.5f} "
                  f"(nats per probe)", flush=True)
        # can it tell the known-good candidate from a random one?
        hid, rnd = cands0["hid"], cands0["rnd"]
        ar = torch.arange(V, device=device)
        zh = z[ar, hid.clamp_min(0)]
        zr = z[ar, rnd]
        for sc in scales:
            eh_, er_ = est[f"hid@{sc}"], est[f"rnd@{sc}"]
            for lo, hi_ in ((2, 5), (5, 20), (20, 100), (100, 10 ** 9)):
                nmin = torch.minimum(eh_[4], er_[4])
                sel = (hid >= 0) & (nmin >= lo) & (nmin < hi_)
                if int(sel.sum()) < 10:
                    continue
                row = {"tokens": int(sel.sum())}
                for nm, j in (("same", 0), ("later", 2)):
                    row[f"acc_{nm}"] = float(
                        (eh_[j][sel] < er_[j][sel]).double().mean())
                tot_h = eh_[0][sel] + eh_[2][sel]
                tot_r = er_[0][sel] + er_[2][sel]
                row["acc_total"] = float((tot_h < tot_r).double().mean())
                th = eh_[0][sel] / eh_[1][sel].clamp_min(1e-12)
                tr = er_[0][sel] / er_[1][sel].clamp_min(1e-12)
                row["hid_t_lt_m2"] = float((th < -2).double().mean())
                row["rnd_t_lt_m2"] = float((tr < -2).double().mean())
                row["hid_neg"] = float((eh_[0][sel] < 0).double().mean())
                row["rnd_neg"] = float((er_[0][sel] < 0).double().mean())
                row["acc_score"] = float((zh[sel] > zr[sel]).double().mean())
                res[f"n{lo}@{sc}"] = row
                print(f"[whatif @{step}] value {sc} x own, ON occurrences "
                      f"{lo}..{hi_}: {row['tokens']} tokens; known-good "
                      f"ranked better than random by: same-position "
                      f"{row['acc_same']:.3f}, later {row['acc_later']:.3f},"
                      f" both {row['acc_total']:.3f}, gradient score "
                      f"{row['acc_score']:.3f}; effect < 0: good "
                      f"{row['hid_neg']:.3f}, random {row['rnd_neg']:.3f}; "
                      f"t < -2: good {row['hid_t_lt_m2']:.3f}, random "
                      f"{row['rnd_t_lt_m2']:.3f}", flush=True)
        with open(os.path.join(args.out, "meta_whatif.json"), "w") as f:
            json.dump({"step": step, "p_on": p_on, "win": win, **res}, f)

    def induction_eval(n_seq: int = 4) -> dict:
        """Repeated random tokens: a random half-sequence, then the same
        tokens again. Mean loss on the first and second copy; induction
        shows as a much lower second-copy loss (Olsson et al. 2022)."""
        raw_model.eval()
        g = torch.Generator(device="cpu").manual_seed(4242 + rank)
        half = cfg.T // 2
        r = torch.randint(0, cfg.vocab_size, (n_seq, half), generator=g)
        x = torch.cat([r, r], 1).to(device)
        with torch.no_grad():
            lg = raw_model(x)["logits"][:, :-1].float()
            ce = torch.nn.functional.cross_entropy(
                lg.flatten(0, 1), x[:, 1:].reshape(-1),
                reduction="none").view(n_seq, -1)
        raw_model.train()
        return {"ind_first": float(ce[:, 8:half - 1].mean()),
                "ind_second": float(ce[:, half:].mean())}

    def context_eval(n_batches: int = 2) -> dict:
        """Validation loss on natural text, split by where the target token
        was last seen in its own sequence: within the last 32 positions
        (ctx_near), further back (ctx_far), or not at all (ctx_new). The
        first two are what attention can help with on real text; ctx_new
        is what the token and its categories must carry alone."""
        raw_model.eval()
        S = 32
        tot = torch.zeros(3, device=device, dtype=torch.float64)
        cnt = torch.zeros(3, device=device, dtype=torch.float64)
        with torch.no_grad():
            for i in range(n_batches):
                x, y = val_loader.sample(args.batch_size, i, device)
                lg = raw_model(x)["logits"].float()
                ce = torch.nn.functional.cross_entropy(
                    lg.flatten(0, 1), y.reshape(-1).long(),
                    reduction="none").view(x.shape)
                del lg
                B_, T_ = x.shape
                # last[b, t] = latest position p <= t with x[b, p] == y[b, t]
                last = torch.full((B_, T_), -1, device=device)
                tab = torch.full((B_, cfg.vocab_size_padded), -1,
                                 device=device, dtype=torch.long)
                ar = torch.arange(B_, device=device)
                xl, yl = x.long(), y.long()
                for t in range(T_):
                    tab[ar, xl[:, t]] = t
                    last[:, t] = tab[ar, yl[:, t]]
                dist_ = torch.arange(T_, device=device)[None, :] - last
                cls = torch.where(last < 0, 2,
                                  torch.where(dist_ < S, 0, 1))
                for c in range(3):
                    m_ = cls == c
                    tot[c] += ce[m_].double().sum()
                    cnt[c] += m_.sum()
        raw_model.train()
        if ddp:
            dist.all_reduce(tot, dist.ReduceOp.SUM)
            dist.all_reduce(cnt, dist.ReduceOp.SUM)
        n = cnt.sum().clamp_min(1)
        out = {}
        for c, nm in enumerate(("near", "far", "new")):
            out[f"ctx_{nm}"] = float(tot[c] / cnt[c].clamp_min(1))
            out[f"ctx_{nm}_share"] = float(cnt[c] / n)
        return out

    def head_report(n_seq: int = 4) -> dict:
        """Per (layer, head) on repeated random tokens (second copy):
        induction = share of head h's attention-slot mass on (next token's
        own event, h); prev = share on (previous token's own event, h). Head parameters ride along (A, W_out,
        W_pos argmax, gammas, copy beta)."""
        if not cfg.attn_heads:
            return {}
        raw_model.eval()
        g = torch.Generator(device="cpu").manual_seed(4243 + rank)
        half = cfg.T // 2
        r = torch.randint(0, cfg.vocab_size, (n_seq, half), generator=g)
        x = torch.cat([r, r], 1).to(device)
        own = raw_model.embed_supports[:, 0].long()
        from seam.heads import chan_of, core_of
        mc, Kc, nh = cfg.m_core, cfg.K_core, cfg.attn_heads
        ind, prev = [], []
        if cfg.evict_dump:
            # blocks called directly: the deposits need their accumulator
            raw_model._evict_dep = [] if cfg.evict_fused else None
            raw_model._evict_E = None if cfg.evict_fused else torch.zeros(
                n_seq, cfg.T, cfg.unembed_d_eff, device=device)
        with torch.no_grad():
            idx, val = raw_model.embed(x)
            nxt = own[x[:, half + 1:]]                    # [n, half-1]
            prv = own[x[:, half - 1:-1]]
            for li, blk in enumerate(raw_model.blocks):
                idx, val, *_ = blk(idx, val, raw_model.phi_table,
                                   layer=li)
                a = idx[:, half:-1, Kc:].long()
                live = val[:, half:-1, Kc:] != 0
                core = core_of(a, mc, cfg.m_head)
                h = chan_of(a, mc, cfg.m_head) - 1
                row_i, row_p = [], []
                av = val[:, half:-1, Kc:].float().abs()
                vm = getattr(blk, "head_vmap", None)
                for hh in range(nh):
                    # share of head hh's slot mass on the next / previous
                    # token's own event (under a value map: on its slot
                    # in head hh, heads.build_vmap)
                    m_h = (live & (h == hh)).float() * av
                    tot = m_h.sum().clamp_min(1e-30)
                    tn, tp = nxt, prv[:, 1:]
                    if vm is not None:
                        tn, tp = vm[hh].long()[tn], vm[hh].long()[tp]
                    row_i.append(float((m_h * (core == tn[..., None]))
                                       .sum() / tot))
                    row_p.append(float((m_h * (core == tp[..., None]))
                                       .sum() / tot))
                ind.append(row_i)
                prev.append(row_p)
        if cfg.evict_dump:
            raw_model._evict_dep = None
            raw_model._evict_E = None
        raw_model.train()
        par = {"A": [b.head_A.detach().float().cpu().tolist()
                     for b in raw_model.blocks],
               "W_out": [b.w_out.detach().float().cpu().tolist()
                         for b in raw_model.blocks],
               "W_pos": [b.w_pos.detach().float().cpu().tolist()
                         for b in raw_model.blocks],
               "gamma_pos": [float(b.gamma_pos) for b in raw_model.blocks],
               "gamma_attn": [float(b.gamma_attn)
                              for b in raw_model.blocks],
               "copy_beta": (raw_model.copy_beta.detach().cpu().tolist()
                             if getattr(raw_model, "copy_beta", None)
                             is not None else None)}
        return {"induction_score": ind, "prev_token_score": prev,
                "head_params": par}

    def head_summary() -> str:
        if not cfg.attn_heads:
            return ""
        b0 = raw_model.blocks[0]
        wp = b0.w_pos.detach().float()
        top = wp.abs().argmax(1).tolist()
        out = f" | L0 pos-argmax {[t + 1 for t in top]}"
        if getattr(raw_model, "copy_beta", None) is not None:
            out += " | copy " + str([round(x, 3) for x in
                                     raw_model.copy_beta.detach().tolist()])
        return out

    def save_ckpt(step: int) -> None:
        if not master:
            return
        # LOW-DISK MODE: if free space cannot fit the new file, delete the
        # previous ckpt BEFORE saving (a crash mid-save then leaves none;
        # a disk-full failed save is the certain alternative)
        import glob as _glob
        import shutil as _shutil
        olds = sorted(_glob.glob(os.path.join(args.out, "ckpt_*.pt")))
        if olds:
            need = os.path.getsize(olds[-1]) + (2 << 30)
            free = _shutil.disk_usage(args.out).free
            if free < need:
                for old in olds:
                    print(f"[ckpt] low disk ({free >> 30}G free < "
                          f"{need >> 30}G): deleting {old} BEFORE save",
                          flush=True)
                    os.remove(old)
        torch.save({
            "model": raw_model.state_dict(),
            "optim": opt.state_dict(),
            "edge_mlp": edge_mlp.state_dict() if edge_mlp is not None else None,
            "edge_qk": edge_qk.state_dict() if edge_qk is not None else None,
            "edge_push": (edge_push.state_dict() if edge_push is not None
                          else None),
            # tier map + occupancy EMA: without these a resume runs every
            # row at the legacy horizon until the next retier
            "tiers": tiers.state() if tiers is not None else None,
            "ptiers": ptiers.state() if ptiers is not None else None,
            "edge_gate": (edge_gate.state_dict() if edge_gate is not None
                          else None),
            # the learned-meta evidence (seam/meta_rewire.py state())
            "meta_rw": mrw.state() if mrw is not None else None,
            "step": step,
            "config": asdict(cfg),
            "args": vars(args),
            "rng": torch.random.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all(),
            "git_sha": git_sha(),
        }, os.path.join(args.out, f"ckpt_{step:06d}.pt"))
        print(f"[ckpt] saved step {step} "
              f"({_shutil.disk_usage(args.out).free >> 30}G free after)",
              flush=True)
        # ROLLING: keep only the newest. Delete AFTER the new save returns
        # so a crash mid-save still leaves the previous one.
        for old in sorted(_glob.glob(
                os.path.join(args.out, "ckpt_*.pt")))[:-1]:
            os.remove(old)

    start_step = 0
    if args.resume:
        import glob
        ckpts = sorted(glob.glob(os.path.join(args.out, "ckpt_*.pt")))
        if ckpts:
            sd = torch.load(ckpts[-1], map_location="cpu", weights_only=False)
            raw_model.load_state_dict(sd["model"], strict=False)
            opt.load_state_dict(sd["optim"])
            for name, o in (("edge_mlp", edge_mlp), ("edge_qk", edge_qk),
                            ("edge_push", edge_push),
                            ("edge_gate", edge_gate)):
                if o is None:
                    continue
                if sd.get(name) is not None:
                    o.load_state_dict(sd[name])
                elif master:
                    print(f"WARNING: checkpoint has no {name} state; its "
                          "moments cold-restart", flush=True)
            if tiers is not None:
                if sd.get("tiers") is not None:
                    tiers.load_state(sd["tiers"])
                elif master:
                    print("WARNING: checkpoint has no tier state; rows run "
                          "at the legacy horizon until the next retier",
                          flush=True)
            if ptiers is not None and sd.get("ptiers") is not None:
                ptiers.load_state(sd["ptiers"])
            if mrw is not None:
                if sd.get("meta_rw") is not None:
                    mrw.load_state(sd["meta_rw"])
                elif master:
                    print("WARNING: checkpoint has no learned-meta evidence; "
                          "the tables restart empty", flush=True)
            start_step = sd["step"] + 1
            if master:
                print(f"resumed from {ckpts[-1]} at step {start_step}", flush=True)

    def save_meta_tables(tag: str):
        """The memberships (supports, values, meta ids) as a .pt file."""
        if getattr(raw_model, "meta_ids", None) is None:
            return
        torch.save({"supports": raw_model.embed_supports.cpu(),
                    "values": raw_model.embed_values.detach().float().cpu(),
                    "meta_ids": raw_model.meta_ids.cpu()},
                   os.path.join(args.out, f"meta_tables{tag}.pt"))

    model.train()
    _nan_skips: list[int] = []
    # --skip-gnorm-x: the gradient norms of the applied steps, on EVERY
    # rank (gnorm is computed from the all-reduced gradients, so the lists
    # and the decisions taken from them are rank-identical); not in the
    # checkpoint: after a resume the relative bound is off for 32 steps
    _gx_hist: list[float] = []
    # the largest gnorm since the last log row and its step (the log row
    # itself samples one step in --log-every; a single-step spike between
    # rows would otherwise leave no record)
    _gw_max, _gw_step = 0.0, -1
    t_last = time.time()
    # SEAM_PROFILE="start,n,dir": torch.profiler over steps [start,
    # start + n) on every rank; a chrome trace and a kernel table per rank
    # go to dir (bench tooling; nothing else changes)
    _pspec = os.environ.get("SEAM_PROFILE")
    _prof = None
    if os.environ.get("SEAM_STACK_EVERY") and master:
        # every N seconds, rank 0's Python stacks to stderr (where a slow
        # start-up / first step spends its time; no ptrace needed)
        import faulthandler
        faulthandler.dump_traceback_later(
            float(os.environ["SEAM_STACK_EVERY"]), repeat=True)
    from seam import wiring_freeze as _wf
    for step in range(start_step, stop_step):
        if ((cfg.rewire or cfg.qk_rewire) and not raw_model.wiring_frozen
                and _wf.frozen(step, total_steps, cfg.rw_swap_end)):
            # THE WIRING FREEZE (seam/wiring_freeze.py): no refresh from
            # this step on can swap, so the tracked sets, their evidence
            # and the refreshes stop here and their buffers are freed;
            # weights and wiring are unchanged bit for bit
            _t0 = time.time()
            _nb = _wf.freeze_model(raw_model)
            if master:
                print(f"[freeze @{step}] swap allowance 0: rewiring "
                      f"bookkeeping dropped, {_nb / 2**30:.2f} GiB freed "
                      f"per rank ({time.time() - _t0:.1f} s)", flush=True)
                if log_f is not None:
                    log_f.write(json.dumps({"step": step, "wiring_frozen":
                                            1, "freeze_gib":
                                            _nb / 2**30}) + "\n")
                    log_f.flush()
        if step == start_step + 1 and os.environ.get("SEAM_STACK_EVERY") \
                and master:
            import faulthandler
            faulthandler.cancel_dump_traceback_later()
        if _pspec:
            _p0, _pn, _pdir = _pspec.split(",")
            if step == int(_p0):
                torch.cuda.synchronize()
                _prof = torch.profiler.profile(activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA])
                _prof.__enter__()
            elif step == int(_p0) + int(_pn) and _prof is not None:
                torch.cuda.synchronize()
                _prof.__exit__(None, None, None)
                os.makedirs(_pdir, exist_ok=True)
                _prof.export_chrome_trace(f"{_pdir}/trace_rank{rank}.json")
                with open(f"{_pdir}/table_rank{rank}.txt", "w") as _f:
                    _f.write(_prof.key_averages().table(
                        sort_by="cuda_time_total", row_limit=80,
                        max_name_column_width=90))
                    # the host side too (a host-bound step shows here)
                    _f.write(_prof.key_averages().table(
                        sort_by="cpu_time_total", row_limit=60,
                        max_name_column_width=90))
                _prof = None
        if mrw is not None and args.skip_gnorm_x > 0:
            mrw.snapshot()
        loss_acc = 0.0
        diag_acc = None
        log_now = step % args.log_every == 0 or step == total_steps - 1
        for micro in range(args.grad_accum):
            x, y = train_loader.sample(args.batch_size,
                                       step * args.grad_accum + micro, device)
            rw_race.set_micro(micro)     # nomination draw seeds (rw_race)
            # this backward may add its large table gradients straight into
            # the parameters' .grad (no zero-filled buffer, no accumulate
            # step): allowed when no cross-GPU sum follows this backward,
            # i.e. DDP's gradient hooks are not expected to fire for it
            raw_model._grad_direct = (not ddp) or (
                defer_sum and micro < args.grad_accum - 1)
            if defer_sum and micro < args.grad_accum - 1:
                # no gradient sum across the GPUs after this backward (see
                # sync_once above): the gradients accumulate locally
                with model.no_sync():
                    out = model(x, y, diagnostics=log_now, step=step)
            else:
                out = model(x, y, diagnostics=log_now, step=step)
            loss = out["loss"] / args.grad_accum
            loss.backward()
            # summed on the GPU in fp64 and read back once per step (below):
            # .item() here made the host wait for the whole backward after
            # every micro-batch. The same doubles added in the same order.
            _l = loss.detach().double()
            loss_acc = _l if micro == 0 else loss_acc + _l
            diag_acc = out["diagnostics"]
            if tiers is not None and micro < args.grad_accum - 1:
                # interior micro-step: tier rows step on the GLOBAL
                # micro-batch gradient: DDP-synced by the backward, or
                # (sync_once) their rows averaged across the ranks by
                # micro_step; step_rows guards magnitude itself
                for o in tier_opts:
                    tiers.micro_step(o, step, micro, sync=sync_once)
                if ptiers is not None:
                    ptiers.micro_step(edge_push, step, micro, sync=sync_once)
        if mrw is not None:
            mrw.note_grad()          # the members' true gradient
        gnorm = opt.clip_(args.grad_clip)
        if args.spike_report > 0 and master:
            _gh = raw_model.__dict__.setdefault("_gnorm_hist", [])
            if len(_gh) >= 32 and math.isfinite(gnorm):
                _med = sorted(_gh[-64:])[len(_gh[-64:]) // 2]
                if gnorm > args.spike_report * _med:
                    with torch.no_grad():
                        _sc = min(1.0, args.grad_clip / max(gnorm, 1e-30))
                        _gn = [(float(p.grad.float().norm()) / _sc, n,
                                float(p.grad.float().abs().amax()) / _sc,
                                int((p.grad.float().abs() > 0).sum()))
                               for n, p in raw_model.named_parameters()
                               if p.grad is not None]
                        _gn += [(float(b.gadj.grad.float().norm()),
                                 f"blocks.{i}.gadj",
                                 float(b.gadj.grad.float().abs().amax()), 0)
                                for i, b in enumerate(raw_model.blocks)
                                if b.gadj.grad is not None]
                        _gn.sort(key=lambda t: -t[0])
                    print(f"[spike @{step}] gnorm {gnorm:.3g} (median "
                          f"{_med:.3g}): " + ", ".join(
                              f"{n}={g:.3g}(max {m:.2g})"
                              for g, n, m, _ in _gn[:8]), flush=True)
            if math.isfinite(gnorm):
                _gh.append(gnorm)
                del _gh[:-128]
        # SKIP PREDICATE: spike events are HUGE-BUT-FINITE grads (~1e19+)
        # and every fp32 square downstream detonates on them (the global
        # norm, the gate Adam's v, evidence's ev2, the row optimizers' R).
        # clip protects ONLY opt's params; the unclipped outside path needs
        # a MAGNITUDE bound (normal max|grad| << 1; spikes 1e19; 1e6 has
        # ~13 orders of margin each side). All inputs are DDP-all-reduced
        # => rank-identical branching.
        _skip = not (math.isfinite(gnorm) and gnorm < 1e4)
        # THE RELATIVE BOUND (--skip-gnorm-x K; off by default, the recipe
        # sets 100). The 1e4
        # above was sized for the 1e19 spikes. The single-step spikes
        # behind the "events" of the learned-meta runs are 3e2-3e3 on a
        # median of 0.1-0.3 (in gadj / wq_g / g1s / g2s of layers 0-10):
        # under 1e4, so they were applied, the weights at the clipped
        # gradient but every sum of squares outside the clip at the raw
        # one. Natural experiment, 24L seed 1340: with fixed tables a
        # 3.2e4 spike at step 720 was discarded by the 1e4 bound and left
        # no mark on the loss; with learned tables an 885 spike at step
        # 990 was applied and the val loss stood 0.07 above trend at
        # step 1000 with the gradient norm 5-10x higher to the end.
        if not (gnorm <= _gw_max):          # NaN counts as the largest
            _gw_max, _gw_step = float(gnorm), step
        _rel = False
        if args.skip_gnorm_x > 0 and not _skip:
            if len(_gx_hist) >= 32:
                _h = sorted(_gx_hist[-64:])
                _rel = gnorm > args.skip_gnorm_x * _h[len(_h) // 2]
                _skip = _rel
            if not _skip:
                _gx_hist.append(gnorm)
                del _gx_hist[:-128]
        if args.nan_skip and not _skip:
            _mx = None
            outside = [blk.gadj for blk in raw_model.blocks]
            for o in row_opts:
                outside += o.params
            for _p in outside:
                if _p.grad is not None:
                    _m = _p.grad.abs().amax().float()
                    _mx = _m if _mx is None else torch.maximum(_mx, _m)
            _skip = _mx is not None and not bool(_mx < 1e6)
        if args.nan_skip and _skip:
            # ONE non-finite gradient element makes the global norm NaN and
            # clip then poisons every param in a single update: discard the
            # step's gradients BEFORE any optimizer applies them
            _nan_skips.append(step)
            if master:
                print(f"[nan-skip] {'gnorm %.3g over the relative bound' % gnorm if _rel else 'non-finite gnorm'} "
                      f"at step {step}; "
                      f"update skipped ({len(_nan_skips)} total)",
                      flush=True)
                with torch.no_grad():
                    # which parameters: non-finite or the largest norms
                    _gn = sorted(((float(p.grad.float().norm()), n)
                                  for n, p in raw_model.named_parameters()
                                  if p.grad is not None),
                                 key=lambda t: -t[0]
                                 if math.isfinite(t[0]) else -math.inf)
                    print("[nan-skip] grads: " + ", ".join(
                        f"{n}={g:.3g}" for g, n in _gn[:10]), flush=True)
            if len([s for s in _nan_skips if s > step - 200]) > 10:
                raise SystemExit("[nan-skip] >10 skips in 200 steps; "
                                 "aborting (not transient)")
            opt.zero_grad()
            for o in row_opts:
                o.zero_grad()          # outside opt: NaN grads would persist
            for blk in raw_model.blocks:
                blk.gadj.grad = None
            if mrw is not None and args.skip_gnorm_x > 0:
                mrw.rollback()       # the learned-meta sums: exact
            # SCRUB the stateful squares the spike may have poisoned before
            # this guard could act (evidence rides the backward itself).
            # PAIRED-STATE RULE: a second moment is only ever scrubbed
            # TOGETHER with its first moment and visit count (zeroing R
            # alone left healthy momentum dividing by sqrt(0)+eps: a 1e8x
            # update bomb). ev/ev2 have no division path and zero alone.
            with torch.no_grad():
                for blk in raw_model.blocks:
                    # the K/Q and W_Q rewiring evidence also rides the
                    # backward (a NaN there freezes the row's swap test
                    # for good: NaN saliency never compares)
                    for _bn in ("ev_track", "ev2_track", "qk_ev", "qk_ev2",
                                "qk_ev_q", "qk_ev2_q"):
                        _b = getattr(blk, _bn, None)
                        if _b is not None:
                            _bad = ~torch.isfinite(_b) | (_b.abs() > 1e12)
                            _b[_bad] = 0
                    _bad = (~torch.isfinite(blk.gadj_m)
                            | ~torch.isfinite(blk.gadj_v)
                            | (blk.gadj_m.abs() > 1e12) | (blk.gadj_v > 1e12))
                    blk.gadj_m[_bad] = 0
                    blk.gadj_v[_bad] = 0
            if master:
                # the discarded step's own record (this branch leaves the
                # loop body before the log row)
                _sk = {"step": step,
                       "skip/gnorm": float(gnorm) if math.isfinite(gnorm) else -1.0,
                       "skip/relative": int(_rel),
                       "nan/skips": len(_nan_skips)}
                log_f.write(json.dumps(_sk) + "\n")
                log_f.flush()
                if wb:
                    wb.log(_sk, step=step)
            # a discard on a checkpoint step must not cost the checkpoint
            # (the state is the previous step's, so a resume replays from
            # step + 1 as usual)
            if step and step % args.ckpt_every == 0:
                save_ckpt(step)
            continue
        lr = opt.step(step)
        if cfg.embed_metas:
            # embedding values are positive; a zero is an absent feature
            opt.clamp_min_(raw_model.embed_values, 0.0)
        if getattr(cfg, "mlp_out", "read") == "push":
            # beta's floor into the fp32 master (seam/push_mlp.clamp_beta)
            from seam import push_mlp as _pm
            _pm.clamp_beta(raw_model, opt)
        if tiers is not None:
            # h8 tier: stash grads into the cross-step accumulator (the
            # full step then skips those rows) and step them on odd steps
            for o in tier_opts:
                tiers.full_step_pre(o, step)
            if ptiers is not None:
                ptiers.full_step_pre(edge_push, step)
        for o in row_opts:
            o.step(step)             # self-normalized, uncovered by clip_
        if ptiers is not None:
            ptiers.end_step()
            if step > 0 and step % args.tier_every == 0:
                pst = ptiers.retier(edge_push, world)
                if master:
                    print(f"[ptiers @{step}] t1={pst['t1']} t2={pst['t2']} "
                          f"t8={pst['t8']} t1_share={pst['t1_share']:.3f} "
                          f"changed={pst['changed']}", flush=True)
        if tiers is not None:
            tiers.end_step()
            if step > 0 and step % args.tier_every == 0:
                st = tiers.retier(tier_opts[0], world)
                if master:
                    print(f"[tiers @{step}] t1={st['t1']} t2={st['t2']} "
                          f"t8={st['t8']} t1_share={st['t1_share']:.3f} "
                          f"changed={st['changed']}", flush=True)
        # gate lr: constant through warmup, then the main schedule's ratio
        raw_model._lr_ratio = (1.0 if step < args.warmup
                               else lr / args.lr)
        opt.zero_grad()
        # BETWEEN steps only: an adjacency must be frozen across a whole
        # fwd+bwd (checkpoint replay must see the same wiring)
        if cfg.qk_rewire:
            qrw = raw_model.qk_rewire_step(step, edge_qk)
            if master and qrw.get("qk_swapped") and step % 96 < 8:
                print(f"[qk-rewire @{step}] swapped {qrw['qk_swapped']}",
                      flush=True)
        # (the refreshes zero a re-targeted edge's first moment in place)
        rw = raw_model.rewire_step(step)
        if cfg.qk_rewire:
            rw = {**rw, **{k: v for k, v in qrw.items() if "_rw/" in k}}
        if mrw is not None:
            mst = mrw.check(step, opt)
            if master and mst and step == cfg.meta_ablate_at:
                meta_ablate(step)
            if master and mst and step == cfg.meta_whatif_at:
                meta_whatif(step)
            if mst:
                rw = {**rw, **mst}
                if master:
                    print(f"[meta @{step}] " + " ".join(
                        f"{k[5:]}={v:.4g}" if isinstance(v, float)
                        else f"{k[5:]}={v}" for k, v in mst.items()),
                        flush=True)
                    if mrw.last_changes:
                        # [kind, token, meta out, value out, its gradient
                        # z, meta in, score in] on the commonest tokens
                        with open(os.path.join(args.out,
                                               "meta_changes.jsonl"),
                                  "a") as cf:
                            cf.write(json.dumps(
                                {"step": step,
                                 "changes": mrw.last_changes}) + "\n")
        if args.sync_check_every and (step % args.sync_check_every == 0
                                      or step == stop_step - 1):
            # after the refreshes: every rank must now hold the same bits
            check_sync(raw_model, step)
        if rw and master:
            log_f.write(json.dumps({"step": step, **rw}) + "\n")
            log_f.flush()
            rws = {k: v for k, v in rw.items()
                   if "_rw/" in k or k.startswith("meta/")}
            if rws and wb:
                wb.log(rws, step=step)
        if log_now:
            torch.cuda.synchronize()
            loss_acc = float(loss_acc)
            dt = (time.time() - t_last) / (args.log_every if step else 1)
            t_last = time.time()
            toks = tokens_per_step / dt
            if master:
                d = {k: [round(x, 4) for x in v.tolist()] for k, v in diag_acc.items()}
                rec = {"step": step, "loss": round(loss_acc, 4), "lr": lr,
                       "grad_norm": round(gnorm, 3), "ms_per_step": round(dt * 1e3, 1),
                       "tok_s": int(toks), "diag": d,
                       **raw_model.rewire_diag()}
                # the per-layer MLP output scale (one parameter per block;
                # one read-back for all layers)
                _gm = [b.gamma_mlp for b in raw_model.blocks
                       if getattr(b, "gamma_mlp", None) is not None]
                if _gm:
                    with torch.no_grad():
                        _gmv = torch.stack([g.detach().float().reshape(-1)[0]
                                            for g in _gm]).tolist()
                    rec.update({f"gamma_mlp/l{i}": round(v, 6)
                                for i, v in enumerate(_gmv)})
                # one read-back for all tables' update-clip stats (was two
                # host round trips per table)
                _sts = [_st for _o in row_opts
                        for _st in getattr(_o, "upd_stats", ())
                        if _st is not None]
                if _sts:
                    rec["edge_upd"] = [
                        [round(_a, 2), round(_b, 5)] for _a, _b in torch.stack(
                            [torch.stack([_st[0].float(), _st[1].float()])
                             for _st in _sts]).tolist()]
                print(f"step {step:5d} | loss {loss_acc:.4f} | gnorm {gnorm:.2f} | "
                      f"{dt*1e3:.0f} ms | {toks/1e3:.0f}k tok/s | "
                      f"gate {sum(d['gate_fill'])/len(d['gate_fill']):.3f} | "
                      f"churn {sum(d['churn'])/len(d['churn']):.3f} | "
                      f"wq {sum(d['wq_drift'])/len(d['wq_drift']):.3f} | "
                      f"mlpnew {sum(d['mlp_new'])/len(d['mlp_new']):.3f} | "
                      f"nz L0a/L0/L1 {d['nz_attn'][0]:.3f}/{d['nz_mlp'][0]:.3f}/"
                      f"{d['nz_mlp'][min(1, len(d['nz_mlp']) - 1)]:.3f}", flush=True)
                log_f.write(json.dumps(rec) + "\n")
                log_f.flush()
                if wb:
                    wb.log({"loss": loss_acc, "lr": lr, "grad_norm": gnorm, "tok_s": toks,
                            "tokens": step * tokens_per_step,
                            "nan/skips": len(_nan_skips),
                            "gnorm_max": _gw_max, "gnorm_max_step": _gw_step,
                            **({"gnorm_med": sorted(_gx_hist[-64:])[
                                len(_gx_hist[-64:]) // 2]} if _gx_hist else {}),
                            "ms_per_step": 1000 * dt,
                            "gpu_mem_gb": torch.cuda.max_memory_allocated() / 2**30
                            if torch.cuda.is_available() else 0.0,
                            **{f"residual_rms/l{i}": c
                               for i, c in enumerate(d.get("residual_rms", []))},
                            **{k: v for k, v in rec.items()
                               if k.startswith("gamma_mlp/")},
                            **{f"gate_fill/l{i}": c for i, c in enumerate(d["gate_fill"])},
                            **{f"churn/l{i}": c for i, c in enumerate(d["churn"])},
                            **{f"wq_drift/l{i}": c for i, c in enumerate(d["wq_drift"])},
                            **{f"mlp_new/l{i}": c for i, c in enumerate(d["mlp_new"])},
                            **{k: v for k, v in raw_model.rewire_diag().items()
                               if isinstance(v, (int, float))}},
                           step=step)
            _gw_max, _gw_step = 0.0, -1
        if step and step % args.eval_every == 0:
            if master and cfg.meta_rewire:
                save_meta_tables(f"_{step}")
            vl = evaluate()
            ind = induction_eval()
            ind.update(context_eval())
            hr = head_report()
            if hr:
                ind["induction_score"] = hr["induction_score"]
                ind["prev_token_score"] = hr["prev_token_score"]
            if master:
                print(f"step {step:5d} | val loss {vl:.4f} | induction "
                      f"{ind['ind_first']:.3f} -> {ind['ind_second']:.3f}"
                      + (f" | ctx near/far/new {ind['ctx_near']:.3f} "
                         f"{ind['ctx_far']:.3f} {ind['ctx_new']:.3f}"
                         if "ctx_near" in ind else "")
                      + (" | ind-head max/layer " + str(
                          [round(max(r), 2) for r in ind["induction_score"]])
                         if "induction_score" in ind else "")
                      + head_summary(), flush=True)
                log_f.write(json.dumps({"step": step, "val_loss": vl, **ind,
                                        **{k: round(v, 6)
                                           for k, v in _feat.items()}})
                            + "\n")
                log_f.flush()
                # hub in-degree telemetry: fraction of off-diagonal gate
                # edges pointing into the top-1024 ids, per layer (the
                # rich-get-richer readout under powerlaw wiring)
                hub = {}
                with torch.no_grad():
                    for li, blk in enumerate(raw_model.blocks):
                        hub[f"hub/indeg1k_l{li}"] = float(
                            (blk.adj[:, 1:] < 1024).float().mean())
                if wb:
                    wb.log({"val_loss": vl, "tokens": step * tokens_per_step,
                            **{f"eval/{k}": v for k, v in ind.items()
                               if isinstance(v, (int, float))},
                            **_feat,
                            **hub}, step=step)
        if step and step % args.ckpt_every == 0:
            save_ckpt(step)

    # all ranks: evaluate() contains an all_reduce
    vl = evaluate(8 * max(1, args.eval_final_x))
    ind = induction_eval()
    hr = head_report()
    if master and hr:
        with open(os.path.join(args.out, "head_report.json"), "w") as f:
            json.dump(hr, f)
        print("head report (rows = layers, cols = heads):\n induction "
              + "\n           ".join(" ".join(f"{v:.2f}" for v in row)
                                    for row in hr["induction_score"])
              + "\n prev-tok  "
              + "\n           ".join(" ".join(f"{v:.2f}" for v in row)
                                    for row in hr["prev_token_score"]),
              flush=True)
    if master:
        log_f.write(json.dumps({"step": stop_step, **ind}) + "\n")
        print(f"final induction {ind['ind_first']:.3f} -> "
              f"{ind['ind_second']:.3f}"
              + head_summary(), flush=True)
    if master:
        save_meta_tables("")
    if master:
        print(f"final val loss {vl:.4f}", flush=True)
        log_f.write(json.dumps({"step": total_steps, "val_loss": vl}) + "\n")
        log_f.flush()
        if wb:
            wb.log({"val_loss": vl, "tokens": stop_step * tokens_per_step},
                   step=stop_step)
    if not args.no_final_ckpt:
        save_ckpt(total_steps)
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
