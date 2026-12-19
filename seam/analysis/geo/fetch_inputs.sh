#!/bin/bash
# Download / build the inputs of the swap experiment (README.md, "Inputs") and print the exports run_all.sh needs.
#
#   bash fetch_inputs.sh [DEST]          # DEST defaults to ../../../ckpt (next to the repository's data/)
#
#   DEST/seam/milestones/step_038146_final/ckpt_038146_slim.pt   SEAM, 18.1 GB   (aemack/seam-wide128-20b)
#   DEST/wsparse/final_model.pt, beeg_config.json                weight-sparse, 3.4 GB (aemack/wsparse-language-2e10)
#   GPT-2 small                                                  0.5 GB, into the Hugging Face cache (gpt2)
#   <repo>/data/fineweb-edu-10bt/val.bin                         built by train.data prepare if missing (~15 min on
#                                                                96 cores; also writes the 6 GB train.bin; needs
#                                                                pip install pyarrow datasets)
# SKIP_DATA=1 skips the validation file. Checksums are verified (md5).
set -euo pipefail
HERE=$(dirname "$(readlink -f "$0")")
SEAM_TREE=$(readlink -f "$HERE/../..")
DEST=$(readlink -m "${1:-$SEAM_TREE/../ckpt}")
DATA=$(readlink -m "$SEAM_TREE/../data/fineweb-edu-10bt")
PY=${PY:-python}
mkdir -p "$DEST/seam" "$DEST/wsparse"

$PY - "$DEST" <<'EOF'
import sys
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer
d = sys.argv[1]
hf_hub_download("aemack/seam-wide128-20b", "milestones/step_038146_final/ckpt_038146_slim.pt", local_dir=f"{d}/seam")
for f in ("final_model.pt", "beeg_config.json"):
    hf_hub_download("aemack/wsparse-language-2e10", f, local_dir=f"{d}/wsparse")
AutoTokenizer.from_pretrained("gpt2"), AutoModelForCausalLM.from_pretrained("gpt2")
EOF

if [ "${SKIP_DATA:-0}" != 1 ] && [ ! -f "$DATA/val.bin" ]; then
  (cd "$SEAM_TREE" && $PY -m train.data prepare --out "$DATA" --max-tokens 3e9 --num-proc "$(nproc)" --dl-workers 12)
fi

check() {  # check FILE MD5
  if [ ! -f "$1" ]; then echo "MISSING: $1" >&2; return; fi
  if [ "$(md5sum < "$1" | cut -d' ' -f1)" != "$2" ]; then echo "WARNING: $1 md5 differs from $2" >&2; return; fi
  echo "ok: $1"
}
check "$DEST/seam/milestones/step_038146_final/ckpt_038146_slim.pt" 16983f495cfb32d4f62228b7aca86ccc
check "$DEST/wsparse/final_model.pt" e5b16c88626b3f242a2007acc277414d
[ "${SKIP_DATA:-0}" = 1 ] || check "$DATA/val.bin" 7eab3cfd3d48ae8a6972ccb704425998

echo
echo "export SEAM_CKPT=$DEST/seam/milestones/step_038146_final/ckpt_038146_slim.pt WSPARSE_DIR=$DEST/wsparse"
echo "export VAL=$DATA/val.bin"
