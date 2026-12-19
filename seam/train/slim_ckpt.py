"""An inference-only copy of a training checkpoint (the language model's
final checkpoint: 18.1 GB instead of 103 GB; docs/CHECKPOINTS.md).

    python train/slim_ckpt.py CKPT OUT [--trim]

Keeps everything the forward pass reads: every parameter, the wiring
tables (a1s, a2s, wq_adj, and adj_track, whose first mlp_delta columns ARE
the gate wiring: `adj` itself is not stored and the model's load hook
restores it from adj_track), the embedding tables and the hash seeds, plus
config, args, step and git_sha. Drops what only training reads: the
rewiring bookkeeping (candidate ids, evidence sums, reservoirs, ages,
grace flags of every table), the gate's Adam moments, every optimizer's
state, the tier map, the learned-category evidence and the RNG state.

Load with SeamModel.from_state_dict(SeamConfig.from_dict(ck["config"]),
ck["model"]): the dropped buffers keep their construction values, which
no forward pass reads. A slim file CANNOT be resumed from: training would
restart with empty evidence and cold optimizers.

--trim: also cut the MLP read table (a2s, g2s) of a checkpoint written
without cfg.sm_read_core_rows to the rows an output can be (m_core under
head attention) and set the flag in the stored config (seam/sm_read.py:
the same model, a few GiB less). A checkpoint written with
the flag is already cut.
"""

from __future__ import annotations

import re
import sys

import torch

# per-block buffers that only the rewiring rules and the gate's Adam read
DROP = re.compile(
    r"^blocks\.\d+\.("
    r"a[12]_(track|ev|ev2|res|age|grace)"      # MLP tables' tracked sets
    r"|res_track|ev_track|ev2_track|age_track|grace"   # the gate's
    r"|qk_(adj_track|ev|ev2|res|age|grace)(_q|_k)?"    # W_Q's
    r"|gadj_m|gadj_v"                          # the gate's Adam moments
    r"|a2_ghost_(s|c|n)"                       # the read table's inert
                                               # rows' sums (rewiring only)
    r")$")


READ_TABLE = re.compile(r"^blocks\.\d+\.(a2s|g2s)$")


def slim(src: str, dst: str, trim: bool = False) -> dict:
    ck = torch.load(src, map_location="cpu", weights_only=False, mmap=True)
    model = {k: v for k, v in ck["model"].items() if not DROP.match(k)}
    dropped = sorted({re.sub(r"\d+", "N", k, count=1)
                      for k in ck["model"] if DROP.match(k)})
    nb = lambda d: sum(v.numel() * v.element_size()
                       for v in d.values() if torch.is_tensor(v))
    config = dict(ck["config"])
    if (trim and config.get("attn_heads")
            and config.get("mlp") == "gated_sparse"):
        # rows >= m_core of the read table are never read (seam/sm_read.py)
        mc = int(config["m_core"])
        for k in [k for k in model if READ_TABLE.match(k)]:
            model[k] = model[k][:mc].clone()
        config["sm_read_core_rows"] = True
    out = {"model": model, "config": config, "args": ck["args"],
           "step": ck["step"], "git_sha": ck.get("git_sha"),
           "slim": {"dropped_model_keys": dropped,
                    "dropped_top_level": [k for k in ck if k not in (
                        "model", "config", "args", "step", "git_sha")],
                    "source": src}}
    torch.save(out, dst)
    info = {"full_model_gib": nb(ck["model"]) / 2**30,
            "slim_model_gib": nb(model) / 2**30,
            "kept": len(model), "dropped": len(ck["model"]) - len(model),
            "dropped_names": dropped}
    return info


if __name__ == "__main__":
    i = slim(sys.argv[1], sys.argv[2], trim="--trim" in sys.argv[3:])
    print(f"[slim] model {i['full_model_gib']:.1f} -> "
          f"{i['slim_model_gib']:.1f} GiB; kept {i['kept']} tensors, "
          f"dropped {i['dropped']}: {i['dropped_names']}", flush=True)
