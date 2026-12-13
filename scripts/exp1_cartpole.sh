#!/usr/bin/env bash
# Experiment 1: CartPole. 2 batch sizes x {full return, reward-to-go} x {raw, normalised advantages}.
# 8 runs, one after another.
set -e
cd "$(dirname "$0")/.."      # always run from the repo root

for b in 1000 4000; do
  if [ "$b" = 4000 ]; then pre="lb_"; else pre=""; fi   # lb_ = large batch
  uv run src/policy_gradients/run.py --env_name CartPole-v0 -n 100 -b $b          --exp_name ${pre}cartpole
  uv run src/policy_gradients/run.py --env_name CartPole-v0 -n 100 -b $b -rtg     --exp_name ${pre}cartpole_rtg
  uv run src/policy_gradients/run.py --env_name CartPole-v0 -n 100 -b $b -na      --exp_name ${pre}cartpole_na
  uv run src/policy_gradients/run.py --env_name CartPole-v0 -n 100 -b $b -rtg -na --exp_name ${pre}cartpole_rtg_na
done
