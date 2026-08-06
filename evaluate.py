"""
evaluate.py: structured evaluation of all seven docking methods
(PD, PID, MPC, SAC, TD3, PPO, DDPG) across three scenarios of increasing
difficulty.

    Scenario 1  Fixed position, no domain randomisation. Forklift always
                starts at exactly 50 cm from the pallet, yaw = 0. Same
                initial condition every episode; establishes raw docking
                ability with no confounding variation.
    Scenario 2  Random start position (40-60 cm, +/-12 deg yaw) and a
                slightly offset pallet, but nominal physics. Tests
                position generalisation without physics noise.
    Scenario 3  Full domain randomisation: position, yaw, mass, friction,
                damping, disturbance forces, and observation/action noise.
                The hardest and most realistic test.

Each scenario is run for N_RUNS repeats of N_EVAL episodes per method, and
mean +/- std success rate, docking distance, yaw error, and episode length
are reported and saved to a CSV.

Note: this reproduces the notebook's structured 3-scenario evaluation. The
dissertation's headline Chapter 3 results use a separate fixed set of
1,000 scenarios partitioned into Easy/Medium/Hard difficulty tiers with a
dedicated apply_scenario() mechanism; that evaluation script was not part
of the uploaded notebook and is not reproduced here. See the README for
details.

Usage:
    python evaluate.py --checkpoints-dir checkpoints --n-eval 100 --n-runs 3
"""

import argparse
import os
from collections import defaultdict

import numpy as np
import pandas as pd
from stable_baselines3 import SAC, TD3, PPO, DDPG
from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv

from envs import ForkliftDockingEnv
from controllers import PDController, PIDController, SimpleMPC

XML_PATH = os.path.join(os.path.dirname(__file__), "envs", "forklift.xml")

SUCCESS_DIST = 0.02  # 2 cm
SUCCESS_YAW = 0.08  # 4.6 degrees
ALGOS_CLASS = {"SAC": SAC, "TD3": TD3, "PPO": PPO, "DDPG": DDPG}

SCENARIOS = {
    "S1": {
        "name": "Scenario 1 - Fixed (no DR)",
        "enable_dr": False,
        "init_dist_range": (0.50, 0.50),
        "init_yaw_range": (0.00, 0.00),
        "pallet_dx_range": (0.00, 0.00),
        "pallet_dy_range": (0.00, 0.00),
        "pallet_dyaw_range": (0.00, 0.00),
    },
    "S2": {
        "name": "Scenario 2 - Position variation (no physics noise)",
        "enable_dr": False,
        "init_dist_range": (0.40, 0.60),
        "init_yaw_range": (-0.21, 0.21),
        "pallet_dx_range": (-0.04, 0.04),
        "pallet_dy_range": (-0.03, 0.03),
        "pallet_dyaw_range": (-0.07, 0.07),
    },
    "S3": {
        "name": "Scenario 3 - Full DR (position + physics noise)",
        "enable_dr": True,
        "init_dist_range": (0.40, 0.60),
        "init_yaw_range": (-0.22, 0.22),
        "pallet_dx_range": (-0.04, 0.04),
        "pallet_dy_range": (-0.03, 0.03),
        "pallet_dyaw_range": (-0.07, 0.07),
    },
}


def run_classical(ctrl, scenario_cfg, n_eps, seed):
    """Roll out a classical controller for n_eps episodes under the given
    scenario configuration and return per-episode metrics."""
    env = ForkliftDockingEnv(xml_path=XML_PATH, enable_dr=scenario_cfg["enable_dr"])
    env.dr_cfg["init_dist"] = scenario_cfg["init_dist_range"]
    env.dr_cfg["init_yaw"] = scenario_cfg["init_yaw_range"]
    env.dr_cfg["pallet_dx"] = scenario_cfg["pallet_dx_range"]
    env.dr_cfg["pallet_dy"] = scenario_cfg["pallet_dy_range"]
    env.dr_cfg["pallet_dyaw"] = scenario_cfg["pallet_dyaw_range"]
    res = defaultdict(list)
    max_steps = 800 if isinstance(ctrl, SimpleMPC) else 500
    for ep in range(n_eps):
        obs, _ = env.reset(seed=seed + ep)
        ctrl.reset()
        info = {}
        for step in range(max_steps):
            a = ctrl.act(obs)
            obs, r, term, trunc, info = env.step(a)
            if term or trunc:
                break
        d = float(info.get("distance", obs[3]))
        y = abs(float(info.get("rel_yaw", obs[2])))
        res["dist_cm"].append(d * 100)
        res["yaw_deg"].append(np.degrees(y))
        res["steps"].append(step + 1)
        res["success"].append(d < SUCCESS_DIST and y < SUCCESS_YAW)
    env.close()
    return dict(res)


def run_rl(name, scenario_cfg, checkpoints_dir, n_eps, seed):
    """Roll out a trained RL policy for n_eps episodes under the given
    scenario configuration. Loads the best checkpoint by evaluation
    success rate if available, falling back to the final model."""
    out = os.path.join(checkpoints_dir, name)
    best = os.path.join(out, "best", "best_model.zip")
    path = best if os.path.exists(best) else os.path.join(out, "model.zip")
    if not os.path.exists(path):
        print(f"  {name}: model not found, skipping")
        return None
    model = ALGOS_CLASS[name].load(path)

    def _make():
        e = ForkliftDockingEnv(xml_path=XML_PATH, enable_dr=scenario_cfg["enable_dr"])
        e.dr_cfg["init_dist"] = scenario_cfg["init_dist_range"]
        e.dr_cfg["init_yaw"] = scenario_cfg["init_yaw_range"]
        e.dr_cfg["pallet_dx"] = scenario_cfg["pallet_dx_range"]
        e.dr_cfg["pallet_dy"] = scenario_cfg["pallet_dy_range"]
        e.dr_cfg["pallet_dyaw"] = scenario_cfg["pallet_dyaw_range"]
        return e

    vnorm = os.path.join(out, "vecnorm.pkl")
    venv = DummyVecEnv([_make])
    if os.path.exists(vnorm):
        venv = VecNormalize.load(vnorm, venv)
        venv.training = False
        venv.norm_reward = False

    res = defaultdict(list)
    for ep in range(n_eps):
        obs = venv.reset()
        info = [{}]
        for step in range(500):
            a, _ = model.predict(obs, deterministic=True)
            obs, r, done, info = venv.step(a)
            if done[0]:
                break
        d = float(info[0].get("distance", obs[0][3]))
        y = abs(float(info[0].get("rel_yaw", obs[0][2])))
        res["dist_cm"].append(d * 100)
        res["yaw_deg"].append(np.degrees(y))
        res["steps"].append(step + 1)
        res["success"].append(d < SUCCESS_DIST and y < SUCCESS_YAW)
    venv.close()
    return dict(res)


def run_repeated(fn, n_runs, base_seed, **kwargs):
    """Run an evaluation function n_runs times with different seeds and
    aggregate mean/std success rate across runs."""
    srs, dists, yaws, steps_list = [], [], [], []
    last = None
    for run in range(n_runs):
        kwargs["seed"] = base_seed + run * 1000
        r = fn(**kwargs)
        if r is None:
            return None
        srs.append(np.mean(r["success"]) * 100)
        dists.append(np.mean(r["dist_cm"]))
        yaws.append(np.mean(r["yaw_deg"]))
        steps_list.append(np.mean(r["steps"]))
        last = r
    last["sr_mean"] = np.mean(srs)
    last["sr_std"] = np.std(srs)
    last["dist_mean"] = np.mean(dists)
    last["yaw_mean"] = np.mean(yaws)
    last["steps_mean"] = np.mean(steps_list)
    return last


def print_result(name, res):
    if res is None:
        print(f"  {name:6s}: SKIPPED")
        return
    sr = res.get("sr_mean", np.mean(res["success"]) * 100)
    std = res.get("sr_std", 0.0)
    dist = res.get("dist_mean", np.mean(res["dist_cm"]))
    yaw = res.get("yaw_mean", np.mean(res["yaw_deg"]))
    steps = res.get("steps_mean", np.mean(res["steps"]))
    tag = "+" if sr >= 50 else ("~" if sr >= 20 else "-")
    print(f"  [{tag}] {name:6s}: {sr:5.1f}% +/-{std:4.1f}%  "
          f"dist={dist:6.1f}cm  yaw={yaw:5.1f}deg  steps={steps:.0f}")


def evaluate_scenario(scenario_key, checkpoints_dir, n_eval, n_runs, base_seed):
    """Evaluate all seven methods on a single scenario and return the
    per-method results dictionary."""
    cfg = SCENARIOS[scenario_key]
    print("=" * 60)
    print(cfg["name"])
    print("=" * 60)

    results = {}
    for name, ctrl_factory in [
        ("PD", PDController), ("PID", PIDController), ("MPC", SimpleMPC),
    ]:
        print(f"\n[{name}]")
        results[name] = run_repeated(
            run_classical, n_runs=n_runs, base_seed=base_seed,
            ctrl=ctrl_factory(), scenario_cfg=cfg, n_eps=n_eval,
        )
        print_result(name, results[name])

    for name in ["SAC", "TD3", "PPO", "DDPG"]:
        print(f"\n[{name}]")
        results[name] = run_repeated(
            run_rl, n_runs=n_runs, base_seed=base_seed,
            name=name, scenario_cfg=cfg, checkpoints_dir=checkpoints_dir, n_eps=n_eval,
        )
        print_result(name, results[name])

    print("\n-- Summary --")
    for name in ["PD", "PID", "MPC", "SAC", "TD3", "PPO", "DDPG"]:
        print_result(name, results.get(name))
    return results


def build_summary_table(all_results, out_csv):
    """Build and save a combined CSV summarising success rate, docking
    distance, and yaw error for every method across all scenarios."""
    methods = ["PD", "PID", "MPC", "SAC", "TD3", "PPO", "DDPG"]
    rows = []
    for name in methods:
        row = {"Method": name}
        for tag, S in all_results.items():
            r = S.get(name)
            if r is None:
                row[f"{tag}_success"] = "-"
                row[f"{tag}_dist"] = "-"
                row[f"{tag}_yaw"] = "-"
            else:
                row[f"{tag}_success"] = f"{np.mean(r['success'])*100:.1f}%"
                row[f"{tag}_dist"] = f"{np.mean(r['dist_cm']):.1f}"
                row[f"{tag}_yaw"] = f"{np.mean(r['yaw_deg']):.1f}"
        rows.append(row)
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    df.to_csv(out_csv, index=False)
    print(f"\nResults saved to {out_csv}")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints-dir", default="checkpoints",
                         help="Directory containing trained model checkpoints.")
    parser.add_argument("--n-eval", type=int, default=100,
                         help="Episodes per run.")
    parser.add_argument("--n-runs", type=int, default=3,
                         help="Repeats per scenario, for a mean +/- std success rate.")
    parser.add_argument("--base-seed", type=int, default=0)
    parser.add_argument("--out-csv", default="structured_results.csv")
    args = parser.parse_args()

    all_results = {}
    for key in ["S1", "S2", "S3"]:
        all_results[key] = evaluate_scenario(
            key, args.checkpoints_dir, args.n_eval, args.n_runs, args.base_seed
        )

    build_summary_table(all_results, args.out_csv)
