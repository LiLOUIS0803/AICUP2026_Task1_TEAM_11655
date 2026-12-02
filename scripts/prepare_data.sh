#!/usr/bin/env bash
# Step 1 (CPU): competition CSV -> SQLite game table -> training / held-out split -> move-token caches -> row indexes.
# Run from the repository root after placing the data as described in README.md.
set -euo pipefail
PY=${PY:-python3}

# training/train_*.csv -> experiments/strength/results/first/data.sqlite (parse, replay, deduplicate)
$PY -m experiments.strength.run audit

# 400 + 200 held-out players for the local evaluation pools -> results/{scale400,big1}/plan.json
$PY scripts/make_splits.py

# Training set and held-out pools -> experiments/stylometry/results/both2/{plan.json,tokens.npz}
$PY -c "from experiments.stylometry.scale_data import read; from experiments.stylometry.both_data import prepare; prepare(read('experiments/stylometry/both2.json'))"

# Extra identities used by --more / --more-val (held-out players' games outside the local pools, the original
# Task 1 candidates) -> results/both2/more.npz, more_val.npz
$PY -c "from experiments.stylometry.scale_data import read; from experiments.stylometry.both_more import CONFIG, build; c = read(CONFIG); build(c, 'more'); build(c, 'more_val')"

# Row order of every feature set -> results/both2/semove/*_index.npy
$PY scripts/make_index.py
