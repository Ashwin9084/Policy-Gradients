"""Make the result figures in results/ from the training logs.

Run with:  uv run plot_results.py              (every experiment)
           uv run plot_results.py exp1         (one experiment)
           uv run plot_results.py --exp exp1   (use your own fresh runs in exp/)

By default the logs are read from results/logs/<env>_<exp_name>.csv (the runs shown
in the README). With --exp, each run is read from the newest
exp/<env>_<exp_name>_sd<seed>_<date>_<time>/log.csv that run.py wrote.
"""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt

EXP_DIR = Path("exp")             # where run.py writes each run
LOG_DIR = Path("results/logs")    # the saved logs behind the README figures
OUT_DIR = Path("results")

# fixed categorical order (blue, orange, aqua, yellow, magenta): a colour follows the
# variant, so "-rtg -na" is the same colour in every panel
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
TEXT_GREY = "#666666"
REF_GREY = "#999999"

# One entry per experiment: which env, which panels, which runs per panel.
# Each run is (exp_name, legend label). A panel plots Eval_AverageReturn unless
# it is written as {"metric": ..., "ylabel": ..., "runs": [...]}.
EXPERIMENTS = {
    "exp1": {
        "env": "CartPole-v0",
        "title": "CartPole-v0: vanilla policy gradient",
        "target": 200,  # max return for CartPole-v0
        "panels": {
            "Small batch (-b 1000)": [
                ("cartpole", "full return"),
                ("cartpole_rtg", "reward-to-go"),
                ("cartpole_na", "full return + norm"),
                ("cartpole_rtg_na", "reward-to-go + norm"),
            ],
            "Large batch (-b 4000)": [
                ("lb_cartpole", "full return"),
                ("lb_cartpole_rtg", "reward-to-go"),
                ("lb_cartpole_na", "full return + norm"),
                ("lb_cartpole_rtg_na", "reward-to-go + norm"),
            ],
        },
    },
    "exp2": {
        "env": "HalfCheetah-v4",
        "title": "HalfCheetah-v4: policy gradient with a learned baseline",
        "target": 300,  # goal: the baseline run ends above 300
        "panels": {
            "Eval return": [
                ("cheetah", "no baseline"),
                ("cheetah_baseline", "baseline (bgs 5)"),
                ("cheetah_baseline_lowbgs", "baseline (bgs 1)"),
            ],
            "Baseline loss": {
                "metric": "Baseline Loss",
                "ylabel": "baseline loss (MSE)",
                "log_y": True,
                # blank slot keeps each run's colour the same as in the return panel
                "runs": [None, ("cheetah_baseline", "baseline (bgs 5)"),
                         ("cheetah_baseline_lowbgs", "baseline (bgs 1)")],
            },
        },
    },
    "exp3": {
        "env": "LunarLander-v2",
        "title": "LunarLander-v2: GAE lambda sweep",
        "target": 150,  # goal: best run above 150 at least once
        "legend_loc": "upper left",  # lower right is full of curves here
        "panels": {
            "Eval return": [
                ("lunar_lambda0", "λ = 0 (one-step TD)"),
                ("lunar_lambda0.95", "λ = 0.95"),
                ("lunar_lambda0.98", "λ = 0.98"),
                ("lunar_lambda0.99", "λ = 0.99"),
                ("lunar_lambda1", "λ = 1 (Monte Carlo)"),
            ],
        },
    },
    "exp4": {
        "env": "InvertedPendulum-v4",
        "title": "InvertedPendulum-v4: reaching 1000 within 100K env steps",
        "target": 1000,
        "legend_loc": "center left",  # the right half is full of curves
        "xmax": 150,  # thousand env steps: the budget is 100K, show a little past it
        "budget": 100,  # vertical line at the 100K-step deadline
        # add tuned runs here as they are made, e.g. ("pendulum_lr0.02", "lr 0.02")
        "panels": {
            "Eval return": [
                ("pendulum_default", "defaults (b 5000)"),
                ("pendulum_b1000", "b 1000, rtg, norm"),
                ("pendulum_b1000_lr0.02", "b 1000, rtg, norm, lr 0.02"),
                ("pendulum_b1000_lr0.02_bl", "b 1000, rtg, norm, lr 0.02, baseline"),
                ("pendulum_b2000_gae", "b 2000, lr 0.01, baseline, GAE 0.98"),
            ],
        },
    },
    "exp5": {
        "env": "HalfCheetah-v4",
        "title": "HalfCheetah-v4: vanilla PG vs PPO (same advantages: baseline + GAE 0.97 + norm)",
        "target": 300,
        "panels": {
            "Eval return": [
                ("cheetah_baseline", "PG + baseline"),
                ("cheetah_gae", "PG + GAE + norm"),
                ("cheetah_gae_long", "PG + GAE + norm, 3× longer"),
                ("cheetah_ppo", "PPO"),
            ],
            "PPO: approx KL per update": {
                "metric": "Approx KL", "ylabel": "approx KL (last minibatch)",
                "runs": [None, None, None, ("cheetah_ppo", "PPO")],
            },
            "PPO: clipped fraction": {
                "metric": "Clipped Fraction", "ylabel": "share of samples clipped",
                "runs": [None, None, None, ("cheetah_ppo", "PPO")],
            },
        },
    },
}

RETURN_METRIC = "Eval_AverageReturn"


def find_log(env: str, exp_name: str, from_exp: bool) -> Path | None:
    """The log.csv for one run, or None if it doesn't exist (yet)."""
    if not from_exp:
        path = LOG_DIR / f"{env}_{exp_name}.csv"
        return path if path.exists() else None
    # newest exp/<env>_<exp_name>_sd<seed>_<date>_<time>/log.csv
    pattern = re.compile(rf"^{re.escape(env)}_{re.escape(exp_name)}_sd\d+_(\d{{8}}_\d{{6}})$")
    matches = [(m.group(1), p) for p in EXP_DIR.glob("*") if (m := pattern.match(p.name))]
    return max(matches)[1] / "log.csv" if matches else None


def read_log(log_path: Path, metric: str = RETURN_METRIC) -> tuple[list[float], list[float]]:
    """Return (env steps so far, metric), one point per iteration."""
    steps, values = [], []
    with log_path.open() as f:
        for row in csv.DictReader(f):
            if row.get(metric):
                steps.append(float(row["Train_EnvstepsSoFar"]))
                values.append(float(row[metric]))
    return steps, values


def first_step_reaching(steps: list[float], returns: list[float], target: float) -> float | None:
    """Env steps at the first evaluation that hit the target return."""
    return next((s for s, r in zip(steps, returns) if r >= target), None)


def style(ax: plt.Axes, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", fontsize=11)
    ax.set_xlabel(xlabel, color=TEXT_GREY)
    ax.set_ylabel(ylabel, color=TEXT_GREY)
    ax.grid(alpha=0.25, linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot_experiment(key: str, cfg: dict, from_exp: bool) -> None:
    panels = cfg["panels"]
    # share the y-axis only when every panel shows return
    all_return = all(not isinstance(p, dict) for p in panels.values())
    fig, axes = plt.subplots(1, len(panels), figsize=(6.5 * len(panels), 4.2), sharey=all_return)
    axes = [axes] if len(panels) == 1 else list(axes)

    print(f"\n{key}: {cfg['title']}")
    print(f"  {'run':24s} {'final':>7s} {'max':>7s} {'first hit target (env steps)':>30s}")

    for ax, (panel_title, panel) in zip(axes, panels.items()):
        spec = panel if isinstance(panel, dict) else {"runs": panel}
        metric = spec.get("metric", RETURN_METRIC)
        is_return = metric == RETURN_METRIC

        for color, run in zip(COLORS, spec["runs"]):
            if run is None:  # blank slot, only there to keep colours consistent
                continue
            exp_name, label = run
            log_path = find_log(cfg["env"], exp_name, from_exp)
            if log_path is None:
                if is_return:
                    print(f"  {exp_name:24s} missing, skipped")
                continue
            steps, values = read_log(log_path, metric)
            # x in thousands of env steps: a fair comparison across batch sizes
            ax.plot([s / 1000 for s in steps], values, color=color, linewidth=1.8, label=label)

            if is_return:
                hit = first_step_reaching(steps, values, cfg["target"])
                hit_txt = f"{hit:,.0f}" if hit is not None else "never"
                print(f"  {exp_name:24s} {values[-1]:7.1f} {max(values):7.1f} {hit_txt:>30s}")

        if is_return:
            # reference line at the target return
            ax.axhline(cfg["target"], color=REF_GREY, linestyle="--", linewidth=1)
            ax.text(0.99, cfg["target"], f"target {cfg['target']}", transform=ax.get_yaxis_transform(),
                    ha="right", va="bottom", fontsize=8, color=TEXT_GREY)
        if is_return and "budget" in cfg:
            ax.axvline(cfg["budget"], color=REF_GREY, linestyle=":", linewidth=1)
            ax.text(cfg["budget"], 0.02, f" {cfg['budget']}K-step budget", transform=ax.get_xaxis_transform(),
                    fontsize=8, color=TEXT_GREY)
        if "xmax" in cfg:
            ax.set_xlim(0, cfg["xmax"])
        if spec.get("log_y"):
            ax.set_yscale("log")
        if ax.get_legend_handles_labels()[0]:  # no legend on a panel with no runs yet
            default_loc = "lower right" if is_return else "upper right"
            ax.legend(frameon=False, loc=spec.get("legend_loc", cfg.get("legend_loc", default_loc)))
        style(ax, panel_title, "environment steps (thousands)", spec.get("ylabel", "eval average return"))

    fig.suptitle(cfg["title"], x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"{key}_{cfg['env'].split('-')[0].lower()}.png"
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    print(f"  Saved {out_path}")


def main() -> None:
    args = sys.argv[1:]
    from_exp = "--exp" in args
    keys = [a for a in args if a != "--exp"] or list(EXPERIMENTS)
    for key in keys:
        plot_experiment(key, EXPERIMENTS[key], from_exp)


if __name__ == "__main__":
    main()
