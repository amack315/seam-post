"""The Python circuit tasks of Gao et al. 2025 ("Weight-sparse transformers
have interpretable circuits"), recovered from their released files.

OpenAI's public blob store holds, per task, the pruning visualisation data
of their csp_yolo2 model: viz/csp_yolo2/<task>/.../viz_data.pt, whose
importances["task_samples"][0] is a [32, L] tensor of tinypython_2k prompts
(zero-padded on the right): 16 contrast pairs, prompt i (i < 16) and prompt
i + 16 differing by one edit that flips the correct next token (e.g.
`values =[[5, 3` -> `]]` vs `values =[5, 3` -> `]`). The answer tokens are
not stored: ANSWERS gives them per task, read off the edits, and
csp_yolo2's own accuracy on them is reported as a check (inferring them
from csp_yolo2's log-prob differences picked nonsense for half the
tasks).

    PYTHONPATH=<circuit_sparsity checkout> python csp_tasks.py --out tasks.jsonl

(originals/tasks.jsonl of the Hugging Face dataset aemack/seam-circuit-tasks
is this output with the decoded prompt added as `text`).

Output: one JSON line per prompt: task, idx, ids (token list, no padding),
right, wrong, right_str, wrong_str.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
import os
import urllib.request

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "..", ".."))  # the tree root (seam/)

BASE = "https://openaipublic.blob.core.windows.net/circuit-sparsity"


def list_blobs(prefix):
    url = (f"{BASE}?restype=container&comp=list&prefix={prefix}")
    names, marker = [], ""
    while True:
        x = urllib.request.urlopen(url + (f"&marker={marker}" if marker
                                          else ""), timeout=120).read() \
            .decode()
        names += re.findall(r"<Name>([^<]*)</Name>", x)
        m = re.search(r"<NextMarker>([^<]+)</NextMarker>", x)
        if not m:
            return names
        marker = m.group(1)


# Answer strings per task, (first half, second half), read off the contrast
# edits (the inference by log-prob difference picked nonsense for about
# half the tasks). The answer token is the first token of the
# string; each choice is validated by csp_yolo2's own pairwise accuracy.
# Left out: else_elif (after `elif` no single natural next token);
# class_init (" y" / " nodes") and with_as (" as" / ":"), where csp_yolo2
# scores exactly 0.5 with these strings, i.e. the intended answers are
# something else.
ANSWERS = {
    "bracket_brace_beeg": ("]", "}"),
    "bracket_counting_beeg": ("]]\n", "]\n"),
    "enumerate_range_beeg": (" enumerate", " range"),
    "final_kwarg_beeg": ("=None", "):\n"),
    "for_while_beeg": (":", " in"),
    "if_equals_beeg": (" ==", " ="),
    "if_ternary_beeg": (":", " ("),
    "indent_for_beeg": ("        ", "    "),
    "lambda_func_beeg": (":", "("),
    "set_or_string_beeg2": (".add", " +="),
    "set_or_string_fixedvarname_beeg": (".add", " +="),
    "single_double_quote_beeg3": ('"', "'"),
    "var_if_beeg": ("\n", ":"),
    "var_swap_beeg": (" x", " y"),
    "while_return_true_beeg": ("\n", ":"),
    "with_open_beeg": ("r", "w"),
}


def load_csp(model_path, sd_path=None):
    """csp_yolo2 for inference. Their load_model passes every key of
    beeg_config.json to GPTConfig, and the released config carries fields
    the released GPTConfig lacks (afrac_approx, pfrac, expansion_factor,
    ...): keep the known fields, report the dropped ones and any state-dict
    mismatch (their loader uses strict=False silently)."""
    import dataclasses

    from circuit_sparsity.inference.gpt import GPT, GPTConfig
    cfg = json.loads(urllib.request.urlopen(
        f"{model_path}/beeg_config.json", timeout=120).read())
    if "n_mlp" in cfg:
        cfg["d_mlp"] = cfg.pop("n_mlp")
    known = {f.name for f in dataclasses.fields(GPTConfig)}
    dropped = sorted(k for k in cfg if k not in known)
    cfg = {k: v for k, v in cfg.items() if k in known}
    cfg.update(flash=True, grad_checkpointing=False)
    cfg.setdefault("sink", False)
    print(f"config fields not in GPTConfig (dropped): {dropped}")
    model = GPT(GPTConfig(**cfg))
    if sd_path and sd_path.endswith(".safetensors"):
        # HF openai/circuit-sparsity (the same csp_yolo2): strip the HF
        # wrapper's key prefix
        from safetensors.torch import load_file
        sd = {}
        for k, v in load_file(sd_path).items():
            for pre in ("circuit_model.", "model.", "transformer_model.", "gpt."):
                if k.startswith(pre):
                    k = k[len(pre):]
                    break
            sd[k] = v
    elif sd_path:
        sd = torch.load(sd_path, weights_only=True, map_location="cpu")
    else:
        # OpenAI's blob store (slow, ~1 MB/s; the Hugging Face copy,
        # CSP_SAFETENSORS, downloads in seconds)
        sd = torch.load(io.BytesIO(urllib.request.urlopen(
            f"{model_path}/final_model.pt", timeout=600).read()),
            weights_only=True, map_location="cpu")
    sd.setdefault("final_logits_bias", torch.zeros(cfg["vocab_size"]))
    r = model.load_state_dict(sd, strict=False)
    print(f"state dict: missing {r.missing_keys}, unexpected "
          f"{r.unexpected_keys}")
    return model.cuda().eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="csp_yolo2")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default="csp_viz",
                    help="download directory for the visualisation files")
    a = ap.parse_args()
    from train import tokenizers
    enc = tokenizers.get("tinypython_2k")
    os.makedirs(a.cache, exist_ok=True)
    files = [n for n in list_blobs(f"viz/{a.model}/")
             if n.endswith("viz_data.pt")]
    tasks = {}
    for n in files:                 # one viz file per task (first match)
        t = n.split("/")[2]
        tasks.setdefault(t, n)
    print(f"{len(tasks)} tasks: {sorted(tasks)}", flush=True)
    model = load_csp(f"{BASE}/models/{a.model}")
    out = open(a.out, "w")
    for t, n in sorted(tasks.items()):
        p = os.path.join(a.cache, t + ".pt")
        if not os.path.exists(p):
            urllib.request.urlretrieve(f"{BASE}/{n}", p)
        d = torch.load(p, map_location="cpu", weights_only=True)
        X = d["importances"]["task_samples"][0]
        n_s = X.shape[0]
        if n_s % 2:
            print(f"!! {t}: odd sample count {n_s}, skipped")
            continue
        h = n_s // 2
        prompts = []
        for row in X:
            nz = row.nonzero()
            prompts.append(row[: nz[-1] + 1].tolist() if len(nz) else [])
        lps = []
        with torch.no_grad():
            for ids in prompts:
                lg = model(torch.tensor([ids]).cuda())[0][0, -1].float()
                lps.append(torch.log_softmax(lg, -1).cpu())
        lp = torch.stack(lps)
        if t not in ANSWERS:
            print(f"-- {t}: no answer strings, skipped")
            continue
        tA, tB = (enc.encode(x, allowed_special="all")[0]
                  for x in ANSWERS[t])
        assert tA != tB, t
        acc = ((lp[:h, tA] > lp[:h, tB]).float().mean() +
               (lp[h:, tB] > lp[h:, tA]).float().mean()).item() / 2
        sA, sB = enc.decode([tA]), enc.decode([tB])
        print(f"{t:40s} A={sA!r:12s} B={sB!r:12s} csp acc {acc:.3f} | "
              f"A ex: ...{enc.decode(prompts[0][-25:])!r}", flush=True)
        for i, ids in enumerate(prompts):
            r, w = (tA, tB) if i < h else (tB, tA)
            out.write(json.dumps({"task": t, "idx": i, "ids": ids,
                                  "right": r, "wrong": w,
                                  "right_str": enc.decode([r]),
                                  "wrong_str": enc.decode([w])}) + "\n")
    out.close()


if __name__ == "__main__":
    main()
