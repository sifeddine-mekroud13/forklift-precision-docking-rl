"""
plot_trajectories.py: render a top-down, schematic comparison of the
docking trajectory produced by each of the seven methods (PD, PID, MPC,
SAC, TD3, PPO, DDPG) from a fixed, no-domain-randomisation start pose
(2.5 m clearance, centred, unrotated pallet).

Produces a single composite figure (topdown_trajectories.png) with one
subplot per method: the trajectory is drawn as a cyan-to-magenta gradient
line, with faded intermediate forklift silhouettes and a solid final
silhouette colored green (success) or red (failure).

This is a diagnostic/qualitative tool, not the source of any numeric
result reported in the dissertation.

Usage:
    python plot_trajectories.py --checkpoints-dir checkpoints --out-dir figures
"""

import argparse
import os

import numpy as np
import matplotlib.pyplot as plt
import mujoco
from stable_baselines3 import SAC, TD3, PPO, DDPG
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from envs import ForkliftDockingEnv
from controllers import PDController, PIDController, SimpleMPC

XML_PATH = os.path.join(os.path.dirname(__file__), "envs", "forklift.xml")
ALGOS_CLASS = {"SAC": SAC, "TD3": TD3, "PPO": PPO, "DDPG": DDPG}

# Real forklift and pallet dimensions used for the schematic drawing (m).
BODY_LENGTH = 1.8
BODY_WIDTH = 1.1
FORK_LENGTH = 1.86
FORK_WIDTH = 0.15
FORK_SPREAD = 0.35
PALLET_DEPTH = 1.2
PALLET_WIDTH = 1.2
WHEEL_W = 0.15
WHEEL_H = 0.35


def draw_forklift(ax, x, y, yaw, color, alpha=1.0, zorder=5):
    """Draw a schematic top-down forklift silhouette at (x, y, yaw)."""
    def make_poly(corners, fc, ec, lw, a, z):
        bx = x + corners[:, 0] * np.cos(yaw) - corners[:, 1] * np.sin(yaw)
        by = y + corners[:, 0] * np.sin(yaw) + corners[:, 1] * np.cos(yaw)
        p = plt.Polygon(np.column_stack([bx, by]), facecolor=fc, edgecolor=ec,
                         linewidth=lw, alpha=a, zorder=z)
        ax.add_patch(p)

    def rot(lx, ly):
        return (x + np.cos(yaw) * lx - np.sin(yaw) * ly,
                y + np.sin(yaw) * lx + np.cos(yaw) * ly)

    make_poly(np.array([
        [-BODY_LENGTH / 2, -BODY_WIDTH / 2], [BODY_LENGTH / 2, -BODY_WIDTH / 2],
        [BODY_LENGTH / 2, BODY_WIDTH / 2], [-BODY_LENGTH / 2, BODY_WIDTH / 2],
    ]), color, "black", 1.2, alpha, zorder)

    make_poly(np.array([
        [-BODY_LENGTH / 2, -BODY_WIDTH / 2 + 0.1], [-BODY_LENGTH / 2 + 0.7, -BODY_WIDTH / 2 + 0.1],
        [-BODY_LENGTH / 2 + 0.7, BODY_WIDTH / 2 - 0.1], [-BODY_LENGTH / 2, BODY_WIDTH / 2 - 0.1],
    ]), "#333333", "black", 0.8, alpha * 0.85, zorder + 1)

    make_poly(np.array([
        [-BODY_LENGTH / 2 - 0.15, -BODY_WIDTH / 2], [-BODY_LENGTH / 2, -BODY_WIDTH / 2],
        [-BODY_LENGTH / 2, BODY_WIDTH / 2], [-BODY_LENGTH / 2 - 0.15, BODY_WIDTH / 2],
    ]), "#222222", "black", 1.0, alpha, zorder + 1)

    for fy_local in [-FORK_SPREAD / 2, FORK_SPREAD / 2]:
        make_poly(np.array([
            [BODY_LENGTH / 2, fy_local - FORK_WIDTH / 2],
            [BODY_LENGTH / 2 + FORK_LENGTH, fy_local - FORK_WIDTH / 2],
            [BODY_LENGTH / 2 + FORK_LENGTH, fy_local + FORK_WIDTH / 2],
            [BODY_LENGTH / 2, fy_local + FORK_WIDTH / 2],
        ]), "#aaaaaa", "#555555", 0.8, alpha, zorder + 2)
        tip_x, tip_y = rot(BODY_LENGTH / 2 + FORK_LENGTH, fy_local)
        ax.plot(tip_x, tip_y, "s", color="#ffcc00", markersize=5, zorder=zorder + 3, alpha=alpha)

    for wx_l, wy_l in [
        (-BODY_LENGTH / 2 + 0.2, -BODY_WIDTH / 2 - 0.05), (-BODY_LENGTH / 2 + 0.2, BODY_WIDTH / 2 + 0.05),
        (BODY_LENGTH / 2 - 0.2, -BODY_WIDTH / 2 - 0.05), (BODY_LENGTH / 2 - 0.2, BODY_WIDTH / 2 + 0.05),
    ]:
        make_poly(np.array([
            [wx_l - WHEEL_H / 2, wy_l - WHEEL_W / 2], [wx_l + WHEEL_H / 2, wy_l - WHEEL_W / 2],
            [wx_l + WHEEL_H / 2, wy_l + WHEEL_W / 2], [wx_l - WHEEL_H / 2, wy_l + WHEEL_W / 2],
        ]), "#111111", "black", 0.5, alpha, zorder)

    ax2, ay2 = rot(BODY_LENGTH / 2 - 0.1, 0)
    ax1, ay1 = rot(0, 0)
    ax.annotate("", xy=(ax2, ay2), xytext=(ax1, ay1),
                arrowprops=dict(arrowstyle="->", color="white", lw=1.5),
                zorder=zorder + 4, alpha=alpha)


def draw_pallet(ax, px, py, pyaw, zorder=4):
    """Draw a schematic top-down pallet with two entry slots."""
    def make_poly(corners, fc, ec, a, z):
        bx = px + corners[:, 0] * np.cos(pyaw) - corners[:, 1] * np.sin(pyaw)
        by = py + corners[:, 0] * np.sin(pyaw) + corners[:, 1] * np.cos(pyaw)
        p = plt.Polygon(np.column_stack([bx, by]), facecolor=fc, edgecolor=ec,
                         linewidth=1.5, alpha=a, zorder=z)
        ax.add_patch(p)

    make_poly(np.array([
        [-PALLET_DEPTH / 2, -PALLET_WIDTH / 2], [PALLET_DEPTH / 2, -PALLET_WIDTH / 2],
        [PALLET_DEPTH / 2, PALLET_WIDTH / 2], [-PALLET_DEPTH / 2, PALLET_WIDTH / 2],
    ]), "#8B6914", "#5a4a0a", 0.95, zorder)

    for slot_y in [-0.2, 0.2]:
        make_poly(np.array([
            [-PALLET_DEPTH / 2 + 0.05, slot_y - 0.08], [PALLET_DEPTH / 2 - 0.05, slot_y - 0.08],
            [PALLET_DEPTH / 2 - 0.05, slot_y + 0.08], [-PALLET_DEPTH / 2 + 0.05, slot_y + 0.08],
        ]), "#3a2a00", "#3a2a00", 0.8, zorder + 1)

    c, s = np.cos(pyaw), np.sin(pyaw)
    fx1 = px + (-PALLET_DEPTH / 2) * c - (-PALLET_WIDTH / 2) * s
    fy1 = py + (-PALLET_DEPTH / 2) * s + (-PALLET_WIDTH / 2) * c
    fx2 = px + (-PALLET_DEPTH / 2) * c - (PALLET_WIDTH / 2) * s
    fy2 = py + (-PALLET_DEPTH / 2) * s + (PALLET_WIDTH / 2) * c
    ax.plot([fx1, fx2], [fy1, fy2], color="#ffcc00", linewidth=2.5, zorder=zorder + 2)


def set_start(env, extra_dist=2.5):
    """Place the forklift at a fixed clearance directly in front of the
    pallet, centred and unrotated, for a clean qualitative trajectory plot."""
    start_x = -(env.FORK_TIP_OFFSET_X + env.PALLET_HALF_DEPTH + extra_dist)
    env.data.qpos[0] = start_x
    env.data.qpos[1] = 0.0
    env.data.qpos[2] = 0.05
    env.data.qpos[3:7] = env._yaw_to_quat(0.0)
    env.data.qpos[8:] = 0.0
    env.data.qvel[:] = 0.0
    mujoco.mj_forward(env.model, env.data)
    return env._get_obs()


def collect_trajectory_classical(ctrl, seed=0):
    env = ForkliftDockingEnv(xml_path=XML_PATH, enable_dr=False, max_episode_steps=1500)
    env.reset(seed=seed)
    obs = set_start(env, extra_dist=2.5)
    ctrl.reset()

    p_pos = env.data.mocap_pos[env.pallet_mocap_id].copy()
    p_yaw = env._quat_to_yaw(env.data.mocap_quat[env.pallet_mocap_id])
    traj = []
    info = {}
    for step in range(1000):
        traj.append({"x": float(env.data.qpos[0]), "y": float(env.data.qpos[1]),
                     "yaw": env._quat_to_yaw(env.data.qpos[3:7])})
        a = ctrl.act(obs)
        obs, r, term, trunc, info = env.step(a)
        if term or trunc:
            break
    traj.append({"x": float(env.data.qpos[0]), "y": float(env.data.qpos[1]),
                 "yaw": env._quat_to_yaw(env.data.qpos[3:7])})
    success = info.get("is_success", False)
    dist = float(info.get("distance", obs[3]))
    env.close()
    return traj, success, dist, p_pos, p_yaw


def collect_trajectory_rl(name, checkpoints_dir, seed=0):
    out = os.path.join(checkpoints_dir, name)
    best = os.path.join(out, "best", "best_model.zip")
    path = best if os.path.exists(best) else os.path.join(out, "model.zip")
    if not os.path.exists(path):
        print(f"  {name}: model not found")
        return None, False, 999, None, None

    model = ALGOS_CLASS[name].load(path)
    env = ForkliftDockingEnv(xml_path=XML_PATH, enable_dr=False, max_episode_steps=1500)

    vnorm = os.path.join(out, "vecnorm.pkl")
    venv = DummyVecEnv([lambda: env])
    if os.path.exists(vnorm):
        venv = VecNormalize.load(vnorm, venv)
        venv.training = False
        venv.norm_reward = False

    venv.seed(seed)
    venv.reset()
    raw_obs = set_start(env, extra_dist=2.5)
    obs = venv.normalize_obs(raw_obs[np.newaxis]) if hasattr(venv, "normalize_obs") else raw_obs[np.newaxis]

    p_pos = env.data.mocap_pos[env.pallet_mocap_id].copy()
    p_yaw = env._quat_to_yaw(env.data.mocap_quat[env.pallet_mocap_id])
    traj = []
    info = [{}]
    for step in range(1000):
        traj.append({"x": float(env.data.qpos[0]), "y": float(env.data.qpos[1]),
                     "yaw": env._quat_to_yaw(env.data.qpos[3:7])})
        a, _ = model.predict(obs, deterministic=True)
        obs, r, done, info = venv.step(a)
        if done[0]:
            break
    traj.append({"x": float(env.data.qpos[0]), "y": float(env.data.qpos[1]),
                 "yaw": env._quat_to_yaw(env.data.qpos[3:7])})
    success = info[0].get("is_success", False)
    dist = float(info[0].get("distance", obs[0][3]))
    venv.close()
    return traj, success, dist, p_pos, p_yaw


def plot_episode(ax, traj, success, dist_cm, name, p_pos, p_yaw):
    ax.set_facecolor("#1a1a2e")
    xs = [t["x"] for t in traj]
    ys = [t["y"] for t in traj]
    yaws = [t["yaw"] for t in traj]
    n = len(xs)

    cmap = plt.cm.cool
    for i in range(n - 1):
        frac = i / max(n - 1, 1)
        ax.plot([xs[i], xs[i + 1]], [ys[i], ys[i + 1]], color=cmap(frac),
                linewidth=2.2, solid_capstyle="round", alpha=0.9, zorder=2)

    px, py = float(p_pos[0]), float(p_pos[1])
    draw_pallet(ax, px, py, p_yaw, zorder=3)

    if n > 4:
        snap_indices = np.linspace(0, n - 1, 7, dtype=int)[1:-1]
        for idx in snap_indices:
            frac = idx / max(n - 1, 1)
            draw_forklift(ax, xs[idx], ys[idx], yaws[idx], color=cmap(frac), alpha=0.22, zorder=3)

    draw_forklift(ax, xs[0], ys[0], yaws[0] + 0.18, color="#4488ff", alpha=0.40, zorder=4)
    end_color = "#00ff88" if success else "#ff4444"
    draw_forklift(ax, xs[-1], ys[-1], yaws[-1], color=end_color, alpha=0.95, zorder=6)

    ax.plot(xs[0], ys[0], "o", color="#88aaff", markersize=8, zorder=8,
            markeredgecolor="white", markeredgewidth=0.8)

    ax.grid(True, color="#ffffff", alpha=0.07, linewidth=0.5)
    ax.set_xlabel("X (m)", color="#aaaaaa", fontsize=8)
    ax.set_ylabel("Y (m)", color="#aaaaaa", fontsize=8)
    ax.tick_params(colors="#888888", labelsize=7)
    for spine in ax.spines.values():
        spine.set_edgecolor("#333333")

    status_str = "SUCCESS" if success else "FAILED"
    status_color = "#00ff88" if success else "#ff4444"
    ax.set_title(f"{name}   {status_str}\ndist = {dist_cm:.1f} cm   steps = {len(traj)}",
                 color=status_color, fontsize=10, fontweight="bold", pad=6)
    ax.set_xlim(-7.5, 1.5)
    ax.set_ylim(-2.5, 2.5)
    ax.set_aspect("equal", adjustable="box")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints-dir", default="checkpoints")
    parser.add_argument("--out-dir", default="figures")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    print("Collecting trajectories...")
    all_trajs = {}
    for name, ctrl in [("PD", PDController()), ("PID", PIDController()), ("MPC", SimpleMPC())]:
        print(f"  {name}...", end=" ", flush=True)
        traj, success, dist, p_pos, p_yaw = collect_trajectory_classical(ctrl)
        all_trajs[name] = (traj, success, dist * 100, p_pos, p_yaw)
        print(f"steps={len(traj)}  dist={dist*100:.1f}cm  success={success}")

    for name in ["SAC", "TD3", "PPO", "DDPG"]:
        print(f"  {name}...", end=" ", flush=True)
        traj, success, dist, p_pos, p_yaw = collect_trajectory_rl(name, args.checkpoints_dir)
        if traj:
            all_trajs[name] = (traj, success, dist * 100, p_pos, p_yaw)
            print(f"steps={len(traj)}  dist={dist*100:.1f}cm  success={success}")
        else:
            print("skipped")

    print("\nPlotting...")
    fig = plt.figure(figsize=(28, 14), facecolor="#0d0d1a")
    fig.suptitle(
        "Top-Down Docking Trajectories - Fixed Start, No Domain Randomisation\n"
        "Cyan = start -> Magenta = end | Blue ghost = initial pose | "
        "Faded snapshots = intermediate positions | Yellow line = pallet entry face",
        color="#dddddd", fontsize=12, fontweight="bold", y=0.99,
    )
    method_order = ["PD", "PID", "MPC", "SAC", "TD3", "PPO", "DDPG"]
    for i, name in enumerate(method_order):
        ax = fig.add_subplot(2, 4, i + 1)
        if name in all_trajs:
            traj, success, dist_cm, p_pos, p_yaw = all_trajs[name]
            plot_episode(ax, traj, success, dist_cm, name, p_pos, p_yaw)
        else:
            ax.set_facecolor("#1a1a2e")
            ax.text(0.5, 0.5, f"{name}\nNot available", ha="center", va="center",
                    color="#666666", transform=ax.transAxes, fontsize=10)
    fig.add_subplot(2, 4, 8).set_visible(False)
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    plot_path = os.path.join(args.out_dir, "topdown_trajectories.png")
    plt.savefig(plot_path, dpi=200, bbox_inches="tight", facecolor="#0d0d1a")
    print(f"\nSaved to {plot_path}")
