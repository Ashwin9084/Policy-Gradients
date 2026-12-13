#!/usr/bin/env bash
# Experiment 5: PPO on HalfCheetah. Same advantages as cheetah_gae (baseline + GAE 0.97 + norm),
# but the actor takes 10 epochs of clipped minibatch steps per batch instead of one PG step.
# 10 epochs x ~20 minibatches = ~200 actor steps per batch, so the learning rate drops to 3e-4.
set -e
cd "$(dirname "$0")/.."      # always run from the repo root

uv run src/policy_gradients/run.py --env_name HalfCheetah-v4 -n 100 -b 5000 -eb 3000 -rtg --discount 0.95 \
       -lr 3e-4 --use_baseline -blr 0.01 -bgs 5 --gae_lambda 0.97 -na --ppo --exp_name cheetah_ppo
