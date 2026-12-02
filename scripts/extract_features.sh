#!/usr/bin/env bash
# Step 2 (GPU): KataGo HumanSL features of every own move 0-127, written to results/both2/semove_hslf.
#   both_hsl : played-cell trunk vector (384) + 5 scalars under the fixed 1d-vs-1d profile
#   both_hslp: the same cell under the 9d and 10k profiles minus the 1d vector, projected on 64 + 64 principal
#              directions. The first call fits those directions (results/both2/hsl_profile_pca.npz) on own moves
#              0-63 of the first 15,000 games of the set `all`, if the file does not exist yet.
# Every step is resumable: rerun the script after an interruption. At about 5,100 positions per second on one
# RTX 4090 the full run takes roughly a day; the output needs about 125 GB of disk. Run from the repository root.
set -euo pipefail
PY=${PY:-python3}
export HSL_DIR=experiments/stylometry/results/both2/semove_hslf SEMOVE_WORKERS=${SEMOVE_WORKERS:-14}
SETS=${SETS:-"local official questions all more more_val"}
for half in "" "--late"; do
  $PY -m experiments.stylometry.both_hsl --sets $SETS $half
done
$PY -m experiments.stylometry.both_hslp --fit all 15000 --sets $SETS
$PY -m experiments.stylometry.both_hslp --sets $SETS --late
echo FEATURES DONE
