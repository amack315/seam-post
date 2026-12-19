#!/bin/bash
# setup_box.sh: prepare a GPU box for the circuit pipeline: Python packages, OpenAI's circuit_sparsity code, the three
# models, the prompts, SEAM's calibration means, the hand-written probes and the transformers' calibration text.
# Everything goes under $WORK (default /workspace; run_task.sh reads the same variable). Run once. ~10 minutes,
# mostly downloads (~11 GB: SEAM 4.4 GB, our weight-sparse transformer 4.5 GB, csp_yolo2 1.7 GB).
# A Hugging Face login (HF_TOKEN or `hf auth login`) is needed only for repos that are private.
# Afterwards: run_queue.sh (see ../README.md).
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
SEAM=$(cd "$HERE/../../.." && pwd)                  # the seam/ tree
WORK=${WORK:-/workspace}
mkdir -p "$WORK" && cd "$WORK"
PKGS="huggingface_hub tiktoken blobfile safetensors pyarrow"
# uv when the image has it (faster against a slow package index)
if command -v uv > /dev/null; then uv pip install -q --python "$(command -v python)" $PKGS; else pip install -q $PKGS; fi
[ -d circuit_sparsity ] || git clone -q https://github.com/openai/circuit_sparsity "$WORK/circuit_sparsity"
WORK=$WORK python - <<'EOF'
import os, shutil
from huggingface_hub import hf_hub_download as d
W = os.environ["WORK"]
# SEAM (checkpoint + its token tables) and SEAM's calibration means (the average of every node over code)
for f in ['milestones/step_012588_final/ckpt_012588_slim.pt', 'milestones/step_012588_final/meta_tables.pt']:
    d('aemack/seam-code-6.6e9', f, local_dir=f'{W}/ck/code')
d('aemack/seam-circuits', 'inputs/codefinal_means.pt', repo_type='dataset', local_dir=f'{W}/hf_inputs')
# the prompts: 32 originals per task, and the varied fitting / held-out prompts
for f in ['originals/tasks.jsonl', 'varied/fitting.jsonl', 'varied/heldout.jsonl']:
    d('aemack/seam-circuit-tasks', f, repo_type='dataset', local_dir=f'{W}/hf_prompts')
# our weight-sparse transformer and OpenAI's csp_yolo2
for f in ['final/final_model.pt', 'final/beeg_config.json']:
    d('aemack/wsparse-wide-code-6.6e9', f, local_dir=f'{W}/ck/wsparse')
d('openai/circuit-sparsity', 'model.safetensors', local_dir=f'{W}/ck/csp_hf')
# the hand-written probes of the five close-up tasks (faithfulness.py)
os.makedirs(f'{W}/probes', exist_ok=True)
for t in ['enumerate_range_beeg', 'set_or_string_fixedvarname_beeg', 'if_ternary_beeg', 'while_return_true_beeg',
          'var_swap_beeg']:
    shutil.copy(d('aemack/seam-circuits', f'closeup/{t}/probes.json', repo_type='dataset',
                  local_dir=f'{W}/hf_probes'), f'{W}/probes/{t}.json')
# ordinary code for the transformers' channel averages
d('aemack/simple-python-synth', 'data/train-00000.parquet', repo_type='dataset', local_dir=f'{W}/synth')
EOF
cp "$WORK/hf_inputs/inputs/codefinal_means.pt" "$WORK/codefinal_means.pt"
mkdir -p "$WORK/prompts" && cp "$WORK"/hf_prompts/varied/*.jsonl "$WORK/prompts/" \
  && cp "$WORK/hf_prompts/originals/tasks.jsonl" "$WORK/prompts/originals.jsonl"
# train.bin: the first 300k documents of simple-python-synth in the 2k-token tokenizer, documents separated by 2047
PYTHONPATH=$SEAM WORK=$WORK python - <<'EOF'
import os, numpy as np, pyarrow.parquet as pq
from train import tokenizers
W = os.environ["WORK"]
enc = tokenizers.get("tinypython_2k")
col = pq.read_table(f"{W}/synth/data/train-00000.parquet").column(0).to_pylist()
out = []
for doc in col[:300000]:
    out.append(2047); out.extend(enc.encode(doc, allowed_special="all"))
os.makedirs(f"{W}/data/simple-python-synth", exist_ok=True)
np.array(out, dtype=np.uint16).tofile(f"{W}/data/simple-python-synth/train.bin")
print("train.bin tokens:", len(out))
EOF
echo SETUP DONE
