#!/usr/bin/env bash
# Experiment 3: LunarLander, GAE lambda sweep. 5 runs IN PARALLEL.
# Progress:  grep -c Iteration exp/lunar_lambda*.log   (out of 200)
set -e
cd "$(dirname "$0")/.."      # always run from the repo root
mkdir -p exp

COMMON="--env_name LunarLander-v2 --ep_len 1000 --discount 0.99 -n 200 -b 2000 -eb 2000 \
        -l 3 -s 128 -lr 0.001 --use_reward_to_go --use_baseline"

for lam in 0 0.95 0.98 0.99 1; do
  uv run src/policy_gradients/run.py $COMMON --gae_lambda $lam --exp_name lunar_lambda$lam > exp/lunar_lambda$lam.log 2>&1 &
done

wait
echo "Experiment 3 done"
