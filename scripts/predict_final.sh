#!/usr/bin/env bash
# Step 4 (GPU): the final v2 submission (official public score 0.8793757, private 0.8893598).
# New questions (pub2 / priv2): 12 models, q7 counted three times and q5 twice; per model z(kNN1) + 2 z(centroid),
# plus 0.5 x models x HD log-likelihood; Sinkhorn soft matching (temperature 0.4, at most 1.25 questions per
# candidate). The original 800 questions are copied from earlier files (see README.md, "Original 800 questions").
# Needs the HumanSL features of the sets `official` and `questions` (scripts/extract_features.sh, or only
#   SETS="official questions" for an inference-only run) and the 12 checkpoints from weights.zip or step 3.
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
# Original private 400 rows from original800_val7.csv; file names relative to results/both2.
$PY -m experiments.stylometry.both_merge_orig submission_player_v2_q7w3q5w2_match.csv original800_val7.csv \
    submission_player_v2_q7w3q5w2_match_orig2.csv
echo "Final file: $L/submission_player_v2_q7w3q5w2_match_orig2.csv"
