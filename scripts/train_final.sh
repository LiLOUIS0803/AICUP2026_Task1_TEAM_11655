#!/usr/bin/env bash
# Step 3 (GPU): the 12 player-identification models of the final submission, trained from random initialisation
# (--scratch; --init only supplies the architecture, see scripts/make_init.py).
#   q7 = qh128_s0-4 (128 own moves, seeds 30-34) + qh64_s0-1 (64 own moves, seeds 20-21)
#   q5 = qh128_s5-9 (seeds 35-39)
# Each model: 30,000 steps, 128 players x 4 games per step, AdamW lr 1e-3, warmup 500, cosine decay; about 6.5 MB.
# Output: experiments/stylometry/results/both2/arms/<name>/best.pt (the last step, as --more-val leaves no
# held-out validation players). Two models fit on one 24 GB GPU at the same time: set PARALLEL=2.
set -uo pipefail
PY=${PY:-python3}
L=experiments/stylometry/results/both2
I=experiments/stylometry/results/both1/arms/both64_opp_long/best.pt
export SE_MMAP=1
mkdir -p $L/logs
$PY scripts/make_init.py   # architecture-only --init file (no trained weights)
B64='{"players_per_batch": 128, "se_input": "pt+prof", "se_block": 384, "se_dim": 517}'
B128='{"players_per_batch": 128, "decisions": 128, "pool_bins": [0, 32, 64], "se_input": "pt+prof", "se_block": 384, "se_dim": 517}'
run() {
  local name=$1 seed=$2 arm=$3
  [ -f $L/arms/$name/done ] && return
  SEMOVE_DIR=$L/semove_hslf $PY -m experiments.stylometry.both_setrain --init $I --name $name --scratch --lr 1e-3 \
      --warmup 500 --steps 30000 --train-sets all --more --more-val --seed $seed --arm-json "$arm" 2>&1 \
      | tee $L/logs/$name.log
  grep -q "final=" $L/logs/$name.log && touch $L/arms/$name/done
}
jobs_a() { for i in 0 1 2 3 4; do run qh128_s$i $((30+i)) "$B128"; done; }
jobs_b() { run qh64_s0 20 "$B64"; run qh64_s1 21 "$B64"; for i in 5 6 7 8 9; do run qh128_s$i $((30+i)) "$B128"; done; }
if [ "${PARALLEL:-1}" = 2 ]; then
  jobs_a & jobs_b & wait
else
  jobs_a; jobs_b
fi
for n in 128_s0 128_s1 128_s2 128_s3 128_s4 128_s5 128_s6 128_s7 128_s8 128_s9 64_s0 64_s1; do
  [ -f $L/arms/qh$n/done ] || { echo "qh$n did not finish"; exit 1; }
done
echo TRAINING DONE
