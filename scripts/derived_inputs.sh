#!/bin/bash
# Derived input files made from the downloads of download_inputs.sh.
#   scripts/derived_inputs.sh <DATA_DIR> [<PYTHON>]      needs UCSC liftOver on PATH (or LIFTOVER=<path>)
# Roadmap E062 H3K9me3 broad peaks hg19 -> hg38 (ie_prep.py): E062_hg19.bed, E062-H3K9me3.hg38.bed, E062_unmapped.bed
set -euo pipefail
D=${1:?usage: derived_inputs.sh <DATA_DIR> [<PYTHON>]}; PY=${2:-python3}; LIFTOVER=${LIFTOVER:-liftOver}
command -v "$LIFTOVER" >/dev/null || { echo "liftOver not found (set LIFTOVER=<path>)"; exit 1; }
CHAIN="$D/hg19ToHg38.over.chain.gz"
zcat "$D/E062-H3K9me3.broadPeak.gz" | cut -f1-3 > "$D/E062_hg19.bed"
"$LIFTOVER" "$D/E062_hg19.bed" "$CHAIN" "$D/E062-H3K9me3.hg38.bed" "$D/E062_unmapped.bed"
echo "done: derived inputs in $D"
