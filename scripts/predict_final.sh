#!/usr/bin/env bash
# Step 4 (GPU): the final v2 submission (official public score 0.8793757, private 0.8893598).
# New questions (pub2 / priv2): 12 models, q7 counted three times and q5 twice; per model z(kNN1) + 2 z(centroid),
# plus 0.5 x models x HD log-likelihood; Sinkhorn soft matching (temperature 0.4, at most 1.25 questions per
# candidate). The 800 original questions are copied from two earlier result files (README.md, "原題 800 題"):
#   results/big1/submission_knn3_assign.csv : original public rows
#   results/both2/original800_val7.csv      : original private rows
# Needs the HumanSL features of the sets `official` and `questions` (step 2) and the 12 checkpoints (step 3).
set -euo pipefail
PY=${PY:-python3}
L=experiments/stylometry/results/both2
A=$L/arms
M="128_s0 128_s1 128_s2 128_s3 128_s4 64_s0 64_s1"
Q7=$(for n in $M; do printf "$A/qh$n/best.pt "; done)
Q5=$(for i in 5 6 7 8 9; do printf "$A/qh128_s$i/best.pt "; done)
SEMOVE_DIR=$L/semove_hslf $PY -m experiments.stylometry.both_predict --se-checkpoints $Q7 $Q7 $Q7 $Q5 $Q5 \
    --method knn1+c2+hd0.5 --assign 0.4 1.25 --config experiments/stylometry/both2.json \
    --output $L/submission_player_v2_q7w3q5w2_match.csv
# File names relative to results/both2.
$PY -m experiments.stylometry.both_merge_orig submission_player_v2_q7w3q5w2_match.csv original800_val7.csv \
    submission_player_v2_q7w3q5w2_match_orig2.csv
echo "Final file: $L/submission_player_v2_q7w3q5w2_match_orig2.csv"
