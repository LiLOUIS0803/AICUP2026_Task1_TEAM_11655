#!/usr/bin/env bash
# Step 1 (CPU): competition CSV -> SQLite game table -> training / held-out split -> move-token caches.
# Run from the repository root after placing the data as described in README.md and unpacking splits.zip.
set -euo pipefail
PY=${PY:-python3}

# training/train_*.csv -> experiments/strength/results/first/data.sqlite (parse, replay, deduplicate)
$PY -m experiments.strength.run audit

# Training set and held-out pools for the final models -> experiments/stylometry/results/both2/{plan.json,tokens.npz}.
# The held-out player lists come from the shipped scale400/plan.json ("players", 400) and big1/plan.json
# ("validation", 200); the two pilot manifests list the 48 excluded players.
$PY -c "from experiments.stylometry.scale_data import read; from experiments.stylometry.both_data import prepare; prepare(read('experiments/stylometry/both2.json'))"

# Extra identities used by --more / --more-val (held-out games outside the local pool, the excluded pilot players,
# the original Task 1 candidates) -> results/both2/more.npz, more_val.npz
$PY -c "from experiments.stylometry.scale_data import read; from experiments.stylometry.both_more import CONFIG, build; c = read(CONFIG); build(c, 'more'); build(c, 'more_val')"
