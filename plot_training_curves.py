"""
plot_training_curves.py: generate the training-dynamics figures reported
in Chapter 3 of the dissertation (Figure 3.1: mean evaluation reward and
evaluation success rate over training, per algorithm).

Reads Stable-Baselines3's evaluations.npz files (produced by EvalCallback
during train.py) for each algorithm and produces:
    fig_reward_curves.png/pdf     mean evaluation reward vs. timesteps
    fig_success_curves.png/pdf    evaluation success rate vs. timesteps
    fig_combined_training.png/pdf both panels side by side (the thesis figure)
    fig_episode_length.png/pdf    mean episode length vs. timesteps
    fig_peak_success_bar.png/pdf  bar chart of peak success rate per algorithm
and prints a summary table of peak/final reward and success rate.

Usage:
    python plot_training_curves.py --checkpoints-dir checkpoints --out-dir figures
"""

import argparse
import os
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

ALGOS = ["SAC", "TD3", "PPO", "DDPG"]

# Colorblind-friendly, publication-standard palette.
COLORS = {
    "SAC": "#0077BB",
    "TD3": "#CC3311",
    "PPO": "#009988",
    "DDPG": "#EE7733",
}

SMOOTH_WEIGHT = 0.8


def smooth(values, weight=SMOOTH_WEIGHT):
    """Exponential moving average, matching TensorBoard's smoothing formula."""
    smoothed = np.zeros_like(values, dtype=float)
    smoothed[0] = values[0]
    for i in range(1, len(values)):
        smoothed[i] = weight * smoothed[i - 1] + (1 - weight) * values[i]
    return smoothed


def load_eval_data(checkpoints_dir):
    """Load evaluations.npz for each algorithm found under checkpoints_dir."""
    data = {}
    for algo in ALGOS:
        npz_path = Path(checkpoints_dir) / algo / "eval" / "evaluations.npz"
        if not npz_path.exists():
            print(f"  {algo}: evaluations.npz not found at {npz_path}, skipping")
            continue

        d = np.load(str(npz_path))
        timesteps = d["timesteps"]
        results = d["results"]
        ep_lengths = d["ep_lengths"]

        mean_reward = results.mean(axis=1)
        std_reward = results.std(axis=1)

        if "successes" in d:
            successes = d["successes"]
            success_rate = successes.mean(axis=1) * 100
        else:
            # Fallback if the success flag was not logged: infer from
            # positive total episode reward. Adjust REWARD_THRESHOLD if
            # your reward function differs from the one in envs/.
            reward_threshold = 0.0
            success_rate = (results > reward_threshold).mean(axis=1) * 100

        data[algo] = {
            "timesteps": timesteps,
            "mean_reward": mean_reward,
            "std_reward": std_reward,
            "success_rate": success_rate,
            "ep_lengths": ep_lengths.mean(axis=1),
        }
        print(f"  {algo}: {len(timesteps)} eval checkpoints, "
              f"success {success_rate.min():.1f}% to {success_rate.max():.1f}%")
    return data


def make_plots(data, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 11,
        "axes.linewidth": 0.8,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "legend.framealpha": 0.9,
        "legend.edgecolor": "0.8",
        "figure.dpi": 150,
    })

    # Figure 1: reward curves
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for algo in ALGOS:
        if algo not in data:
            continue
        d = data[algo]
        t = d["timesteps"] / 1e6
        ax.plot(t, d["mean_reward"], color=COLORS[algo], alpha=0.15, linewidth=0.8)
        ax.plot(t, smooth(d["mean_reward"]), color=COLORS[algo], linewidth=2.2, label=algo)
    ax.set_xlabel("Timesteps (M)")
    ax.set_ylabel("Mean Evaluation Reward")
    ax.set_title("Training Reward Curves", fontweight="bold", pad=10)
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3, linewidth=0.5)
    ax.set_xlim(left=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    fig.savefig(out_dir / "fig_reward_curves.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig_reward_curves.png", bbox_inches="tight", dpi=300)
    plt.close(fig)

    # Figure 2: success rate curves
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for algo in ALGOS:
        if algo not in data:
            continue
        d = data[algo]
        t = d["timesteps"] / 1e6
        ax.plot(t, d["success_rate"], color=COLORS[algo], alpha=0.15, linewidth=0.8)
        ax.plot(t, smooth(d["success_rate"]), color=COLORS[algo], linewidth=2.2, label=algo)
    ax.set_xlabel("Timesteps (M)")
    ax.set_ylabel("Success Rate (%)")
    ax.set_title("Evaluation Success Rate During Training", fontweight="bold", pad=10)
    ax.set_ylim(-5, 105)
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3, linewidth=0.5)
    ax.set_xlim(left=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    fig.savefig(out_dir / "fig_success_curves.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig_success_curves.png", bbox_inches="tight", dpi=300)
    plt.close(fig)

    # Figure 3: combined 2-panel figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))
    for algo in ALGOS:
        if algo not in data:
            continue
        d = data[algo]
        t = d["timesteps"] / 1e6
        ax1.plot(t, d["mean_reward"], color=COLORS[algo], alpha=0.12, linewidth=0.7)
        ax1.plot(t, smooth(d["mean_reward"]), color=COLORS[algo], linewidth=2.0, label=algo)
    ax1.set_xlabel("Timesteps (M)")
    ax1.set_ylabel("Mean Evaluation Reward")
    ax1.set_title("(a) Reward Curves", fontweight="bold")
    ax1.legend(loc="upper left", fontsize=9)
    ax1.grid(True, alpha=0.3, linewidth=0.5)
    ax1.set_xlim(left=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for algo in ALGOS:
        if algo not in data:
            continue
        d = data[algo]
        t = d["timesteps"] / 1e6
        ax2.plot(t, d["success_rate"], color=COLORS[algo], alpha=0.12, linewidth=0.7)
        ax2.plot(t, smooth(d["success_rate"]), color=COLORS[algo], linewidth=2.0, label=algo)
    ax2.set_xlabel("Timesteps (M)")
    ax2.set_ylabel("Success Rate (%)")
    ax2.set_title("(b) Success Rate", fontweight="bold")
    ax2.set_ylim(-5, 105)
    ax2.legend(loc="upper left", fontsize=9)
    ax2.grid(True, alpha=0.3, linewidth=0.5)
    ax2.set_xlim(left=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    plt.tight_layout(w_pad=3)
    fig.savefig(out_dir / "fig_combined_training.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig_combined_training.png", bbox_inches="tight", dpi=300)
    plt.close(fig)

    # Figure 4: episode length
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for algo in ALGOS:
        if algo not in data:
            continue
        d = data[algo]
        t = d["timesteps"] / 1e6
        ax.plot(t, d["ep_lengths"], color=COLORS[algo], alpha=0.15, linewidth=0.8)
        ax.plot(t, smooth(d["ep_lengths"]), color=COLORS[algo], linewidth=2.2, label=algo)
    ax.set_xlabel("Timesteps (M)")
    ax.set_ylabel("Mean Episode Length (steps)")
    ax.set_title("Episode Length During Training", fontweight="bold", pad=10)
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3, linewidth=0.5)
    ax.set_xlim(left=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    fig.savefig(out_dir / "fig_episode_length.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig_episode_length.png", bbox_inches="tight", dpi=300)
    plt.close(fig)

    # Figure 5: peak success rate bar chart
    fig, ax = plt.subplots(figsize=(6, 4))
    algos_present = [a for a in ALGOS if a in data]
    peak_srs = [smooth(data[a]["success_rate"]).max() for a in algos_present]
    colors = [COLORS[a] for a in algos_present]
    bars = ax.bar(algos_present, peak_srs, color=colors, width=0.55,
                   edgecolor="white", linewidth=1.2, zorder=3)
    for bar, val in zip(bars, peak_srs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5,
                f"{val:.1f}%", ha="center", va="bottom", fontweight="bold")
    ax.set_ylabel("Peak Success Rate (%)")
    ax.set_title("Peak Evaluation Success Rate by Algorithm", fontweight="bold", pad=10)
    if peak_srs:
        ax.set_ylim(0, max(peak_srs) + 15)
    ax.grid(axis="y", alpha=0.3, linewidth=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    fig.savefig(out_dir / "fig_peak_success_bar.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig_peak_success_bar.png", bbox_inches="tight", dpi=300)
    plt.close(fig)

    print(f"\nAll figures saved to {out_dir}")


def print_summary_table(data):
    print("\n" + "=" * 70)
    print("  SUMMARY TABLE - Peak & Final Performance")
    print("=" * 70)
    print(f"{'Algo':<8} {'Peak Reward':>14} {'Final Reward':>14} "
          f"{'Peak SR%':>10} {'Final SR%':>10} {'Best @ Step':>12}")
    print("-" * 70)
    for algo in ALGOS:
        if algo not in data:
            continue
        d = data[algo]
        sm_r = smooth(d["mean_reward"])
        sm_sr = smooth(d["success_rate"])
        peak_r, final_r = sm_r.max(), sm_r[-1]
        peak_sr, final_sr = sm_sr.max(), sm_sr[-1]
        best_step = d["timesteps"][np.argmax(sm_sr)]
        print(f"{algo:<8} {peak_r:>14.1f} {final_r:>14.1f} "
              f"{peak_sr:>9.1f}% {final_sr:>9.1f}% {best_step:>11,}")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints-dir", default="checkpoints")
    parser.add_argument("--out-dir", default="figures")
    args = parser.parse_args()

    print("Loading evaluation data...")
    data = load_eval_data(args.checkpoints_dir)
    if not data:
        raise SystemExit("No evaluations.npz files found. Train a model first with train.py.")
    make_plots(data, args.out_dir)
    print_summary_table(data)
