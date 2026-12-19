#!/bin/bash
# The FineWeb-Edu data files of the language models (GPT-2 tokenizer, uint16 token ids, an end-of-text
# token after every document), written under ../data/:
#
#   fineweb-edu-10bt      the first 3e9 training tokens of FineWeb-Edu "sample-10BT", plus a validation
#                         split (every 200th document). Its val.bin is THE validation file: the language
#                         models report their validation loss on it and the geo analysis reads it.
#                         ~15 min on a 96-core machine.
#   fineweb-edu-100bt-30b the training file of the language models: the first 40 parquet files of
#                         FineWeb-Edu "sample-100BT" (30.1B tokens, ~60 GB), with val.bin copied from
#                         fineweb-edu-10bt and every training document identical to a validation
#                         document dropped. One worker per parquet file; a few minutes on a large machine.
#
# Needs the data extras (pip install -e '.[data]'), ~100 GB of free disk, and network access to the
# Hugging Face Hub. Run from seam/. Rerunning skips a directory whose meta.json exists (written last).
set -euo pipefail
cd "$(dirname "$0")/.."
NPROC=${NPROC:-$(nproc)}

if [ ! -f ../data/fineweb-edu-10bt/meta.json ]; then
  python -m train.data prepare --out ../data/fineweb-edu-10bt --max-tokens 3e9 \
    --num-proc "$NPROC" --dl-workers 12
fi
if [ ! -f ../data/fineweb-edu-100bt-30b/meta.json ]; then
  python -m train.data_parallel --out ../data/fineweb-edu-100bt-30b --name sample-100BT \
    --max-tokens 3e10 --workers 48 --val-from ../data/fineweb-edu-10bt/val.bin
fi

# The files the published models were trained and evaluated on. The training stream depends on the
# file's length (the sampler draws offsets in [0, length)), so a different train.bin is a different run.
check() {  # check FILE BYTES [MD5]
  local n; n=$(stat -c %s "$1")
  if [ "$n" != "$2" ]; then echo "WARNING: $1 is $n bytes, expected $2" >&2; return; fi
  if [ -n "${3:-}" ] && [ "$(md5sum < "$1" | cut -d' ' -f1)" != "$3" ]; then
    echo "WARNING: $1 md5 differs from $3" >&2; return; fi
  echo "ok: $1"
}
check ../data/fineweb-edu-10bt/train.bin 6000000812
check ../data/fineweb-edu-10bt/val.bin 30419258 7eab3cfd3d48ae8a6972ccb704425998
check ../data/fineweb-edu-100bt-30b/train.bin 60178747286
check ../data/fineweb-edu-100bt-30b/val.bin 30419258 7eab3cfd3d48ae8a6972ccb704425998
