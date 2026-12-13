"""Render one evaluation episode of each trained policy as a GIF.

Run with:  uv run render_videos.py                        (every saved model in results/models/)
           uv run render_videos.py lunar_lambda0.99 cheetah_ppo   (only these exp_names)
           uv run render_videos.py --exp cheetah_ppo      (your own fresh runs in exp/)

Each model folder holds flags.json (the training flags) and agent.pt (the final
weights), so the agent is rebuilt exactly as run.py built it and the weights are
loaded. One random-policy GIF per env is also made, as a "before training" reference.
With --exp, the newest exp/<env>_<exp_name>_sd<seed>_<time>/ folder per run is used.

Output: results/media/<env>_<exp_name>.gif and results/media/<env>_random.gif
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")  # headless MuJoCo rendering (needed on WSL)

import gym
import numpy as np
import torch
from PIL import Image, ImageDraw

from policy_gradients.agents.pg_agent import PGAgent

EXP_DIR = Path("exp")               # where run.py writes each run
MODEL_DIR = Path("results/models")  # the saved models behind the README GIFs
OUT_DIR = Path("results/media")
SEED = 0             # same start state for every policy of an env, so GIFs are comparable
MAX_FRAMES = 300     # longer episodes keep every k-th frame (played k× faster) to fit
WIDTH = 320          # GIF width in pixels; height keeps the aspect ratio
FOOTER = 26          # pixels of caption strip under each frame
# HalfCheetah's floor is finite: a fast cheetah runs past its edge after ~550 steps,
# so only the first 500 steps are shown (the return in the caption is still the full episode)
SHOW_STEPS = {"HalfCheetah-v4": 500}
# the checkered floor compresses badly in GIFs, so HalfCheetah is drawn smaller
GIF_WIDTH = {"HalfCheetah-v4": 220}

RUN_RE = re.compile(r"^(?P<env>.+?-v\d+)_(?P<exp>.+)_sd\d+_(?P<time>\d{8}_\d{6})$")


def saved_models(names: list[str]) -> list[tuple[str, str, Path]]:
    """(env, exp_name, folder) for every results/models/<env>_<exp_name>/ folder."""
    runs = []
    for p in sorted(MODEL_DIR.iterdir()):
        env, exp = re.match(r"^(.+?-v\d+)_(.+)$", p.name).groups()
        if not names or exp in names:
            runs.append((env, exp, p))
    return runs


def latest_runs(names: list[str]) -> list[tuple[str, str, Path]]:
    """(env, exp_name, folder) for the newest finished exp/ run per (env, exp_name)."""
    newest: dict[tuple[str, str], tuple[str, Path]] = {}
    for p in EXP_DIR.glob("*"):
        m = RUN_RE.match(p.name)
        if not m or not (p / "agent.pt").exists():
            continue
        if names and m["exp"] not in names:
            continue
        key = (m["env"], m["exp"])
        if key not in newest or m["time"] > newest[key][0]:
            newest[key] = (m["time"], p)
    return [(env, exp, p) for (env, exp), (_, p) in sorted(newest.items())]


def load_agent(run_dir: Path, env: gym.Env) -> PGAgent:
    """Rebuild the agent from flags.json (same arguments as run.py) and load agent.pt."""
    flags = json.loads((run_dir / "flags.json").read_text())
    discrete = isinstance(env.action_space, gym.spaces.Discrete)
    agent = PGAgent(
        env.observation_space.shape[0],
        env.action_space.n if discrete else env.action_space.shape[0],
        discrete,
        n_layers=flags["n_layers"],
        layer_size=flags["layer_size"],
        gamma=flags["discount"],
        learning_rate=flags["learning_rate"],
        use_baseline=flags["use_baseline"],
        use_reward_to_go=flags["use_reward_to_go"],
        normalize_advantages=flags["normalize_advantages"],
        baseline_learning_rate=flags["baseline_learning_rate"],
        baseline_gradient_steps=flags["baseline_gradient_steps"],
        gae_lambda=flags["gae_lambda"],
    )
    agent.load_state_dict(torch.load(run_dir / "agent.pt", map_location="cpu"))
    return agent


def rollout_frames(env: gym.Env, act, show_steps: int | None = None, width: int = WIDTH) -> tuple[list[np.ndarray], float, int]:
    """Play one episode with act(ob) -> action. Returns (frames, return, length).

    Frames are kept for the first show_steps steps (all if None); the return covers the whole episode.
    """
    ob = env.reset(seed=SEED)
    env.action_space.seed(SEED)
    frames, total, steps, done = [], 0.0, 0, False
    while not done:
        if show_steps is None or steps < show_steps:
            # shrink right away: a full 1000-step episode at full size would be ~700 MB
            img = Image.fromarray(env.render())
            frames.append(np.asarray(img.resize((width, round(img.height * width / img.width)))))
        ob, rew, done, _ = env.step(act(ob))
        total += rew
        steps += 1
    return frames, total, steps


def save_gif(frames: list[np.ndarray], caption: str, path: Path, fps: float) -> None:
    """Add a caption strip under each frame and write the GIF."""
    # whole episode, sped up if needed: keep every k-th frame, show each for k/fps s
    k = max(1, -(-len(frames) // MAX_FRAMES))  # ceil division
    speed = f" | {k}x speed" if k > 1 else ""
    out = []
    for i in range(0, len(frames), k):
        img = Image.fromarray(frames[i])
        canvas = Image.new("RGB", (img.width, img.height + FOOTER), "white")
        canvas.paste(img, (0, 0))
        ImageDraw.Draw(canvas).text((6, img.height + 7), f"{caption} | step {i + 1}{speed}", fill=(60, 60, 60))
        out.append(canvas)
    path.parent.mkdir(parents=True, exist_ok=True)
    out[0].save(path, save_all=True, append_images=out[1:], duration=round(1000 * k / fps), loop=0)


def make_env(env_name: str) -> tuple[gym.Env, float]:
    env = gym.make(env_name, render_mode="single_rgb_array")
    fps = 1 / env.dt if hasattr(env, "dt") else env.metadata.get("render_fps", 30)
    return env, fps


def main() -> None:
    torch.manual_seed(SEED)
    args = sys.argv[1:]
    from_exp = "--exp" in args
    names = [a for a in args if a != "--exp"]
    runs = latest_runs(names) if from_exp else saved_models(names)
    if not runs:
        print("No finished runs found.")
        return

    done_random = set()
    for env_name, exp_name, run_dir in runs:
        env, fps = make_env(env_name)
        show = SHOW_STEPS.get(env_name)
        width = GIF_WIDTH.get(env_name, WIDTH)

        # one random-policy reference GIF per env
        if env_name not in done_random:
            frames, ret, length = rollout_frames(env, lambda ob: env.action_space.sample(), show, width)
            path = OUT_DIR / f"{env_name}_random.gif"
            save_gif(frames, f"random | return {ret:.0f}", path, fps)
            print(f"{'random':28s} return {ret:8.1f}  length {length:5d}  -> {path}")
            done_random.add(env_name)

        # the trained policy (stochastic, exactly like Eval_AverageReturn in training)
        agent = load_agent(run_dir, env)
        frames, ret, length = rollout_frames(env, agent.actor.get_action, show, width)
        path = OUT_DIR / f"{env_name}_{exp_name}.gif"
        save_gif(frames, f"return {ret:.0f}", path, fps)
        print(f"{exp_name:28s} return {ret:8.1f}  length {length:5d}  -> {path}")
        env.close()


if __name__ == "__main__":
    main()
