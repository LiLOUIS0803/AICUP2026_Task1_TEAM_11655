#!/usr/bin/env bash
# Step 2 (GPU): KataGo HumanSL features of every own move 0-127, written to results/both2/semove_hslf.
#   both_hsl : played-cell trunk vector (384) + 5 scalars under the fixed 1d-vs-1d profile
#   both_hslp: the same cell under the 9d and 10k profiles minus the 1d vector, projected on 64 + 64 principal
#              directions (hsl_profile_pca.npz from weights.zip)
# Every step is resumable: rerun the script after an interruption. On one RTX 4090 the full run takes about two days
# and the output needs about 125 GB of disk. Run from the repository root.
set -euo pipefail
PY=${PY:-python3}
export HSL_DIR=experiments/stylometry/results/both2/semove_hslf SEMOVE_WORKERS=${SEMOVE_WORKERS:-14}
SETS="local official questions all more more_val"
for half in "" "--late"; do
  $PY -m experiments.stylometry.both_hsl --sets $SETS $half
done
for half in "" "--late"; do
  $PY -m experiments.stylometry.both_hslp --sets $SETS $half
done
echo FEATURES DONE
