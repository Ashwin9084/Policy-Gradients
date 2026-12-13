#!/usr/bin/env bash
# Experiment 2: HalfCheetah. No baseline vs learned baseline vs a baseline with fewer critic steps,
# plus two runs that add GAE (lambda 0.97) and advantage normalisation. 5 runs IN PARALLEL.
# Progress:  grep -c Iteration exp/cheetah*.log
set -e
cd "$(dirname "$0")/.."      # always run from the repo root
mkdir -p exp

C="--env_name HalfCheetah-v4 -b 5000 -eb 3000 -rtg --discount 0.95 -lr 0.01"
B="--use_baseline -blr 0.01"
uv run src/policy_gradients/run.py $C -n 100                                    --exp_name cheetah                 > exp/cheetah.log 2>&1 &
uv run src/policy_gradients/run.py $C -n 100 $B -bgs 5                          --exp_name cheetah_baseline        > exp/cheetah_baseline.log 2>&1 &
uv run src/policy_gradients/run.py $C -n 100 $B -bgs 1                          --exp_name cheetah_baseline_lowbgs > exp/cheetah_baseline_lowbgs.log 2>&1 &
uv run src/policy_gradients/run.py $C -n 100 $B -bgs 5 --gae_lambda 0.97 -na    --exp_name cheetah_gae             > exp/cheetah_gae.log 2>&1 &
uv run src/policy_gradients/run.py $C -n 300 $B -bgs 5 --gae_lambda 0.97 -na    --exp_name cheetah_gae_long        > exp/cheetah_gae_long.log 2>&1 &

wait
echo "Experiment 2 done"
