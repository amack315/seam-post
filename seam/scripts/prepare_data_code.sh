#!/bin/bash
# The Python data file of the code models: the public Hugging Face dataset aemack/simple-python-synth
# (short synthetic Python programs; how it was made: ../datagen/README.md) tokenized with the 2,048-token
# Python tokenizer of Gao et al. 2025 ("tinypython_2k"; its vocabulary files are downloaded from OpenAI's
# public storage, see train/tokenizers.py), written to ../data/simple-python-synth (train.bin, val.bin:
# uint16 token ids, an end-of-text token after every program; meta.json names the tokenizer). The rows of
# each parquet file are shuffled with a fixed seed, so the output is deterministic.
#
# Needs the data extras (pip install -e '.[data]'), ~15 GB of free disk and network access to the Hugging
# Face Hub. A few minutes on a 32-core machine. Run from seam/. Rerunning skips a finished directory.
set -euo pipefail
cd "$(dirname "$0")/.."
if [ ! -f ../data/simple-python-synth/meta.json ]; then
  python -m train.data prepare-files --dataset aemack/simple-python-synth --tokenizer tinypython_2k \
    --out ../data/simple-python-synth --num-proc "${NPROC:-32}"
fi
# token counts of the prepared files the published models used (end-of-text tokens included)
python - <<'PY'
import json
m = json.load(open("../data/simple-python-synth/meta.json"))
for split, want in (("train", 6_667_928_082), ("val", 33_426_923)):
    print(("ok: " if m[split] == want else "WARNING: ") + f"{split} {m[split]:,} tokens, expected {want:,}")
PY
