# 🎯 Policy Gradients from Scratch: REINFORCE → Baselines → GAE → PPO

| CartPole: balances for the full episode | LunarLander: lands between the flags | InvertedPendulum: holds for 1000 steps |
|---|---|---|
| ![](results/media/CartPole-v0_cartpole_rtg_na.gif) | ![](results/media/LunarLander-v2_lunar_lambda0.99.gif) | ![](results/media/InvertedPendulum-v4_pendulum_b1000_lr0.02.gif) |
| reward-to-go + normalised advantages | learned baseline + GAE (λ = 0.99) | small batch, reward-to-go, normalisation, lr 0.02 |

A from-scratch implementation of the policy-gradient family in PyTorch, built up one idea at a time and tested on four control tasks: CartPole, LunarLander, InvertedPendulum and HalfCheetah. Every step (reward-to-go, advantage normalisation, a learned value baseline, generalized advantage estimation and finally PPO clipping) is a flag on the same code, so each idea can be switched on and measured on its own.

On HalfCheetah, with the same 500K environment steps, the return goes from **312** (REINFORCE + baseline) to **627** (+ GAE) to **1014** (PPO), though every variant learned to flip onto its back and scoot rather than run ([section 5](#5-halfcheetah-vanilla-pg-vs-ppo)).

## Results

Each GIF is one evaluation episode of the final policy (actions sampled, as during training); long episodes are sped up to fit. Before training, the policies fail almost immediately, and HalfCheetah just twitches in place:

| | CartPole | LunarLander | InvertedPendulum | HalfCheetah |
|---|---|---|---|---|
| **Random policy** | ![](results/media/CartPole-v0_random.gif) | ![](results/media/LunarLander-v2_random.gif) | ![](results/media/InvertedPendulum-v4_random.gif) | ![](results/media/HalfCheetah-v4_random.gif) |
| return | 18 (pole falls) | −190 (crashes) | 5 (pole falls) | −287 (twitches in place) |

### 1. CartPole: what each variance-reduction trick buys

![CartPole learning curves](results/exp1_cartpole.png)

| Variant | Small batch (1000 steps / update): first 200 at | Large batch (4000 steps / update): first 200 at |
|---|---|---|
| full-trajectory return | 23.7K steps | 69.2K steps |
| reward-to-go | 22.5K | 68.8K |
| full return + normalised advantages | 21.1K | 64.8K |
| **reward-to-go + normalised advantages** | **16.8K** | **56.8K** |

- **Batch size is the biggest effect.** A large batch gives an accurate gradient but spends 4× the samples on each update, so it needs about 3× more environment steps to first reach 200. In return it is far more stable: three of four large-batch runs stay at 200, while three of four small-batch runs fall back to 60–150 later.
- **Normalising advantages helps in both settings.** It reaches 200 earliest, and "full return + norm" is the most stable run of all.
- **Reward-to-go is slightly faster in every pairing**, as theory predicts (an action gets no credit for rewards that came before it), but on CartPole, where every step gives +1, the gap is small.
- **Hitting the ceiling makes vanilla PG unstable.** When every episode lasts the full 200 steps, the returns are identical and the normalised advantages only encode *when* an action happened, not whether it was good, so the policy drifts until it fails again. Two runs with identical flags collapsed at different times, which is why one seed per curve is not enough to rank close variants.

### 2. HalfCheetah: a learned value baseline

![HalfCheetah with and without a baseline](results/exp2_halfcheetah.png)

| Run (500K steps) | Final return | Best |
|---|---|---|
| no baseline | −302 | −302 |
| **baseline, 5 critic steps per batch** | **312** | 350 |
| baseline, 1 critic step per batch | 166 | 166 |

- **Subtracting V(s) is what makes HalfCheetah learnable.** With the same data, the no-baseline run barely moves, while the baseline run climbs steadily past 300.
- **A lagging critic slows the policy down.** With one gradient step per batch, the critic's loss stays several times higher for the first 100K steps (right panel, log scale), so the advantages are noisier and the policy improves more slowly. A poor baseline adds no bias; it just removes less variance.
- **The baseline loss first rises.** As the policy improves, the returns it regresses onto grow, so its targets keep moving. It only falls once the returns change slowly.

### 3. LunarLander: the GAE bias–variance knob

![LunarLander GAE lambda sweep](results/exp3_lunarlander.png)

| λ | Final return | Best | First above 150 |
|---|---|---|---|
| 0 (one-step TD) | −95 | 94 | never |
| 0.95 | −47 | 93 | never |
| 0.98 | 77 | 178 | 389K steps |
| **0.99** | **245** | **267** | **247K steps** |
| 1 (Monte Carlo) | 169 | 221 | 320K steps |

| λ = 0 | λ = 0.99 | λ = 1 |
|---|---|---|
| ![](results/media/LunarLander-v2_lunar_lambda0.gif) | ![](results/media/LunarLander-v2_lunar_lambda0.99.gif) | ![](results/media/LunarLander-v2_lunar_lambda1.gif) |

- **λ = 0 is one-step TD** (A = r + γV(s′) − V(s)). It depends entirely on the critic, which is wrong early on, so the advantages are biased and the policy never gets far.
- **λ = 1 is the Monte Carlo baseline estimator** (reward-to-go − V). It is unbiased but noisy over 1000-step episodes with a large terminal reward. Its policy reaches the pad but never learns to commit to landing: in the GIF it drifts off and hovers until the time limit.
- **λ = 0.99 wins.** It trusts real rewards for about 1/(1 − λ) = 100 steps and the critic after that, and lands cleanly between the flags.

### 4. InvertedPendulum: 1000 within 100K environment steps

![InvertedPendulum tuning](results/exp4_invertedpendulum.png)

| Run | First reached 1000 | Within 100K? |
|---|---|---|
| defaults (batch 5000, lr 0.005) | 425K steps | no (91 at 100K) |
| batch 1000, reward-to-go, norm | 102.5K | just missed |
| **batch 1000, reward-to-go, norm, lr 0.02** | **55K** | **yes** |
| … + baseline | 76K | yes |
| batch 2000, lr 0.01, baseline, GAE 0.98 | 84K | yes (most stable afterwards) |

- **With a step budget, a smaller batch means more updates.** Each update needs a full batch, so 100K steps is only 20 updates at batch 5000 but 100 at batch 1000.
- **A higher learning rate halves the time** to 1000 (102K → 55K steps).
- **Every run keeps collapsing after reaching 1000.** A perfect episode is 1000 steps, so a batch of 1000 is a single episode, and the gradient comes from one trajectory. Fixed step sizes with nothing limiting how far an update moves the policy do the rest, which is exactly what PPO addresses.

### 5. HalfCheetah: vanilla PG vs PPO

![Vanilla PG vs PPO on HalfCheetah](results/exp5_halfcheetah.png)

| Run | Steps | Final return | Best |
|---|---|---|---|
| PG + baseline | 500K | 312 | 350 |
| PG + baseline + GAE (λ 0.97) + norm | 500K | 627 | 627 |
| the same, 3× longer | 1.5M | −450 | 1032 (at ~1.2M) |
| **PPO** (same advantages) | **500K** | **1014** | **1014** |

| PG + baseline | PG + GAE | PPO |
|---|---|---|
| ![](results/media/HalfCheetah-v4_cheetah_baseline.gif) | ![](results/media/HalfCheetah-v4_cheetah_gae.gif) | ![](results/media/HalfCheetah-v4_cheetah_ppo.gif) |

The cheetah GIFs show the first 500 of 1000 steps: a fast cheetah runs past the edge of the rendered floor after that.

- **GAE + normalisation doubles the return** on the same budget, even though HalfCheetah's reward is dense.
- **Run 3× longer, vanilla PG climbs to ~1000 and then collapses** to −450 in its last ~150K steps: one unconstrained step too far.
- **PPO reaches ~1000 in a third of the data and is still climbing.** It takes ~200 clipped minibatch steps per batch instead of one. Its diagnostics stay healthy: approximate KL per update mostly 0.01–0.04, and the clipped fraction rising from 0.12 to ~0.3 as the policy gets more confident.
- **But all of them scoot on their backs.** Better advantages and safer updates make the policy climb its hill faster; they don't change *which* hill exploration found early on. Getting an upright gallop on this task usually takes an off-policy, entropy-regularised method such as SAC.

---

## The algorithm, one idea at a time

All runs optimise a stochastic policy π_θ(a|s) by gradient ascent on the expected return. A batch of trajectories is collected with the current policy, used for an update, and thrown away (on-policy).

| Idea | Flag | Advantage used for action a_t | Why |
|---|---|---|---|
| REINFORCE | (default) | the whole trajectory's return Σ_t′ γ^t′ r_t′ | the basic policy-gradient estimator |
| Reward-to-go | `-rtg` | Σ_{t′≥t} γ^(t′−t) r_t′ | causality: an action can't affect earlier rewards, so drop them (less variance, no bias) |
| Normalisation | `-na` | (A − mean) / std over the batch | step size independent of the reward scale |
| Learned baseline | `--use_baseline` | reward-to-go − V_φ(s_t) | "better or worse than expected from this state"; V_φ is fit to the returns by regression |
| GAE | `--gae_lambda λ` | Σ_k (γλ)^k δ_{t+k}, with δ_t = r_t + γV(s_{t+1}) − V(s_t) | one knob between one-step TD (λ = 0) and Monte Carlo (λ = 1) |
| PPO | `--ppo` | same advantages; actor loss −min(r·A, clip(r, 1 ± ε)·A) with r = π_θ/π_old | many safe minibatch epochs per batch instead of one step |

The actor loss for everything except PPO is the surrogate `−mean(log π_θ(a_t|s_t) · A_t)`: its gradient is the policy gradient, but its value says nothing about how well the policy performs. Progress is judged by the evaluation return, always plotted against **environment steps** (not iterations), so batch sizes can be compared fairly.

**Policies.** Discrete actions (CartPole, LunarLander) use a categorical distribution over MLP logits. Continuous actions (InvertedPendulum, HalfCheetah) use a diagonal Gaussian: an MLP for the mean plus a learned, state-independent log standard deviation.

**One known simplification.** The old gym API returns a single `done` flag, so a time-limit cutoff is treated like a real ending (value 0). That is harmless for Monte Carlo returns but biases GAE near the end of HalfCheetah episodes, which are always cut off at 1000 steps. Gymnasium's separate `terminated` / `truncated` flags fix this.

## The tasks

| Task | Observation | Action | Episode | Reward |
|---|---|---|---|---|
| CartPole-v0 | 4 (cart and pole position, velocity) | 2 discrete (push left / right) | ends when the pole falls, max 200 | +1 per step |
| LunarLander-v2 | 8 (position, velocity, angle, leg contacts) | 4 discrete (no-op, left, main, right engine) | ends on landing or crash, max 1000 | shaped: approach the pad, ±100 at the end; 200+ is solved |
| InvertedPendulum-v4 | 4 | 1 continuous (cart force) | ends when the pole falls, max 1000 | +1 per step |
| HalfCheetah-v4 | 17 (joint angles and velocities) | 6 continuous (joint torques) | always 1000 steps | forward velocity − action cost |

## Code layout

| File | What's in it |
|---|---|
| `src/policy_gradients/networks/policies.py` | `MLPPolicy` (categorical / Gaussian heads, `get_action`) and `MLPPolicyPG` (policy-gradient `update` and PPO `ppo_update`) |
| `src/policy_gradients/networks/critics.py` | `ValueCritic`: V(s) fit to reward-to-go by MSE regression |
| `src/policy_gradients/agents/pg_agent.py` | `PGAgent`: returns, reward-to-go, baseline, GAE, normalisation, and the PPO epoch/minibatch loop |
| `src/policy_gradients/infrastructure/utils.py` | Trajectory sampling (`sample_trajectory`, `sample_trajectories`) and metrics |
| `src/policy_gradients/run.py` | Command-line entry point and training loop |
| `scripts/exp*.sh` | The exact commands behind each experiment |
| `plot_results.py`, `render_videos.py` | Make the figures and GIFs in `results/` |
| `results/` | Logs and final weights of every run shown above, figures, GIFs |

## Run it

The project uses [uv](https://docs.astral.sh/uv/) and Python 3.10 (the old gym 0.25 API with MuJoCo and Box2D). Box2D needs `swig` to build:

```bash
sudo apt install swig cmake        # macOS: brew install swig cmake
uv sync
```

Train a single run:

```bash
uv run src/policy_gradients/run.py --env_name CartPole-v0 -n 100 -b 1000 -rtg -na --exp_name cartpole_rtg_na
```

Or reproduce an experiment (runs in parallel where marked), then plot and render your own runs:

```bash
bash scripts/exp3_lunarlander.sh
uv run plot_results.py --exp exp3
uv run render_videos.py --exp lunar_lambda0.99
```

Each run writes `exp/<env>_<name>_sd<seed>_<time>/` with `log.csv`, `flags.json` and the final `agent.pt`. Without `--exp`, `plot_results.py` and `render_videos.py` use the saved runs in `results/`. wandb runs in offline mode, so no account is needed; set `WANDB_MODE=online` to upload. On a headless Linux machine, MuJoCo rendering uses EGL (`MUJOCO_GL=egl`, set automatically by `render_videos.py`).

Useful flags: `-n` iterations, `-b` environment steps per batch, `-eb` evaluation steps, `-lr`, `--discount`, `-l` / `-s` network depth and width, `-blr` / `-bgs` critic learning rate and steps per batch, `--ppo_epochs`, `--ppo_clip`, `--ppo_minibatch_size`. All runs used one seed and took between 2 minutes (CartPole) and about 2 hours (HalfCheetah, 1.5M steps) on a laptop with an RTX 4060.

## References
- R. J. Williams, *Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning*, Machine Learning 1992. [doi:10.1007/BF00992696](https://doi.org/10.1007/BF00992696)
- R. S. Sutton, D. McAllester, S. Singh, Y. Mansour, *Policy Gradient Methods for Reinforcement Learning with Function Approximation*, NeurIPS 2000.
- J. Schulman, P. Moritz, S. Levine, M. Jordan, P. Abbeel, *High-Dimensional Continuous Control Using Generalized Advantage Estimation*, ICLR 2016. [arXiv:1506.02438](https://arxiv.org/abs/1506.02438)
- J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov, *Proximal Policy Optimization Algorithms*, 2017. [arXiv:1707.06347](https://arxiv.org/abs/1707.06347)

## Credits

This project is inspired by **CS 285: Deep Reinforcement Learning** at UC Berkeley ([course website](https://rail.eecs.berkeley.edu/deeprlcourse/)).
