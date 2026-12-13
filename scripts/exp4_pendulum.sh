#!/usr/bin/env bash
# Experiment 4: InvertedPendulum. Goal: return 1000 within 100K env steps. 5 runs IN PARALLEL.
# The default batch (5000) gives only 20 updates in 100K steps; smaller batches give more.
# Progress:  grep Eval_AverageReturn exp/pendulum_b1000.log | tail -3
set -e
cd "$(dirname "$0")/.."      # always run from the repo root
mkdir -p exp

P="--env_name InvertedPendulum-v4 -eb 1000"
uv run src/policy_gradients/run.py $P -n 100 -b 5000                                                   --exp_name pendulum_default         > exp/pendulum_default.log 2>&1 &
uv run src/policy_gradients/run.py $P -n 150 -b 1000 -rtg -na                                          --exp_name pendulum_b1000           > exp/pendulum_b1000.log 2>&1 &
uv run src/policy_gradients/run.py $P -n 150 -b 1000 -rtg -na -lr 0.02                                 --exp_name pendulum_b1000_lr0.02    > exp/pendulum_b1000_lr0.02.log 2>&1 &
uv run src/policy_gradients/run.py $P -n 150 -b 1000 -rtg -na -lr 0.02 --use_baseline -blr 0.01        --exp_name pendulum_b1000_lr0.02_bl > exp/pendulum_b1000_lr0.02_bl.log 2>&1 &
uv run src/policy_gradients/run.py $P -n 75  -b 2000 -rtg -na -lr 0.01 --use_baseline -blr 0.01 --gae_lambda 0.98 --exp_name pendulum_b2000_gae > exp/pendulum_b2000_gae.log 2>&1 &

wait
echo "Experiment 4 done"
