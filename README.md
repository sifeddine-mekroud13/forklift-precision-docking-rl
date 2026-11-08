# Deep Reinforcement Learning for Autonomous Forklift Precision Docking

Comparing SAC, TD3, PPO, and DDPG against classical PD, PID, and MPC controllers on a MuJoCo forklift-to-pallet docking task, with a sim-to-sim transfer study to ROS2/Gazebo.

This repository accompanies a Master's dissertation project carried out in collaboration with Noovelia, an industrial partner in autonomous warehouse robotics. The dissertation is titled "Deep Reinforcement Learning for Autonomous Forklift Precision Docking with Cross-Simulator Validation."

<p align="center">
  <img src="docs/media/mujoco_env.png" width="48%" alt="MuJoCo forklift docking environment"/>
  <img src="docs/media/gazebo_sac_docking.gif" width="48%" alt="SAC policy docking in Gazebo, zero-shot transfer"/>
</p>
<p align="center"><em>Left: the MuJoCo training environment. Right: the SAC policy trained in MuJoCo, running unchanged in ROS2/Gazebo.</em></p>

## Problem Statement

Autonomous forklift docking is a bottleneck in warehouse automation: mobile robots navigate warehouse floors reliably, but the last-metre alignment of fork tips with pallet slots, "precision docking," demands millimetre-level accuracy under physical uncertainty (payload mass, floor friction, actuator wear) that fixed-gain classical controllers struggle to maintain. This project frames precision docking as a continuous-control reinforcement learning problem and asks: among the principal model-free deep RL algorithms, which is best suited to this task, and by how much does it outperform classical alternatives under realistic physical uncertainty?

## Methodology

- **Simulation environment**: a custom MuJoCo model of a differential-drive forklift approaching a pallet, developed through an iterative, diagnostic-first process (documented in the dissertation as environment versions v1 through v8). The final environment (v8, implemented in `envs/forklift_docking_env.py`) uses a 13-dimensional body-frame observation, a 2-dimensional [forward speed, turn rate] action space, and a 14-component reward function combining potential-based progress shaping, one-time milestone bonuses, orientation shaping, and closed-loop penalties that eliminate reward-hacking exploits (a "hover exploit" in early versions let an agent earn more reward by parking near the pallet than by docking).
- **Domain randomisation**: mass, friction, damping, initial pose, pallet pose, and observation/action noise are randomised on every episode reset to encourage policies that generalise across physical conditions rather than overfitting to nominal dynamics.
- **Algorithms compared**: SAC, TD3, PPO, and DDPG (Stable-Baselines3, MLP policies, [256, 256] hidden layers), against PD, PID, and a sampling-based (Cross-Entropy Method) MPC baseline, all consuming the same observation and producing the same action.
- **Cross-simulator validation**: the best-performing policies (SAC, TD3) were deployed zero-shot, with no retraining or weight modification, into a ROS2/Gazebo (ODE physics) environment to test robustness to a change of physics engine, contact model, and control rate.

<p align="center"><img src="docs/media/reward_hacking_v6_vs_v8.png" width="85%" alt="Reward hacking in v6 vs aligned reward in v8"/></p>
<p align="center"><em>Reward-task alignment. In v6 the reward keeps rising while success stays flat (the hover exploit); in v8 reward and success rise together.</em></p>

## Tech Stack

- MuJoCo (physics simulation)
- Gymnasium (environment API)
- Stable-Baselines3 / PyTorch (SAC, TD3, PPO, DDPG implementations)
- NumPy, pandas, Matplotlib (evaluation and figures)
- ROS2 / Gazebo Classic (ODE) for the sim-to-sim transfer study (bridge code not included in this repository, see "Scope of This Repository" below)
- Google Colab (training and evaluation, T4 GPU; checkpoints persisted to Google Drive between sessions)

## Key Results

Evaluated on 1,000 fixed scenarios spanning Easy, Medium, and Hard difficulty tiers, at three success thresholds (relaxed: 5 cm / 10 degrees; moderate: 2 cm / 4.6 degrees; strict: 1 cm / 2.9 degrees):

| Method | Relaxed SR | Moderate SR | Strict SR |
|---|---|---|---|
| SAC | 87.8% | 48.3% | 3.7% |
| TD3 | 84.8% | 41.4% | 3.1% |
| PPO | 65.7% | 39.5% | 3.9% |
| DDPG | 73.8% | 41.4% | 5.1% |
| PID (best classical) | 42.0% | 20.6% | 2.0% |
| MPC | 39.1% | 25.9% | 1.9% |
| PD | 16.8% | 10.4% | 1.2% |

SAC achieves the highest relaxed success rate overall (87.8%), roughly 2.1 times the best classical method (PID, 42.0%). The gap widens with task difficulty: on the Hard tier, SAC and TD3 maintain 70.8% and 66.9% relaxed success respectively, while PID and MPC fall to 20.5% and 21.4%.

**Sim-to-sim transfer (MuJoCo to Gazebo/ROS2, no retraining)**: on a single Hard-tier qualification scenario, SAC reached geometric docking (fork tips inside the pallet bounding box) in 31 control steps with a final distance of 6.4 cm and yaw error of 11.5 degrees; TD3 required 107 steps, reaching 11.6 cm and 7.6 degrees. Both transferred successfully despite differences in contact resolution, friction modelling, and a fivefold reduction in control rate (100 Hz in MuJoCo training versus 20 Hz in the Gazebo bridge). PPO and DDPG did not transfer zero-shot; the dissertation attributes this to their lower in-distribution performance margin (PPO's sample inefficiency, DDPG's unmitigated overestimation bias) rather than a bridge implementation issue.

### Figures

<p align="center"><img src="docs/media/training_curves.png" width="90%" alt="Training curves"/></p>
<p align="center"><em>Training dynamics: mean evaluation reward and evaluation success rate over 500k timesteps.</em></p>

<p align="center"><img src="docs/media/success_thresholds.png" width="90%" alt="Success rates at three thresholds"/></p>
<p align="center"><em>Success rate for all seven methods at the strict, moderate and relaxed thresholds (1,000 scenarios).</em></p>

<p align="center">
  <img src="docs/media/success_by_tier.png" width="49%" alt="Success rate by difficulty tier"/>
  <img src="docs/media/rl_vs_classical.png" width="44%" alt="Deep RL vs classical control"/>
</p>
<p align="center"><em>Left: relaxed success by difficulty tier. Right: average of the four RL methods vs the three classical controllers.</em></p>

<p align="center"><img src="docs/media/docking_precision.png" width="90%" alt="Docking precision boxplots"/></p>
<p align="center"><em>Docking precision for successful episodes: final distance, angular error and lateral offset.</em></p>

### Sim-to-Sim Transfer Videos

<p align="center">
  <img src="docs/media/gazebo_sac_docking.gif" width="48%" alt="SAC docking in Gazebo"/>
  <img src="docs/media/gazebo_td3_docking.gif" width="48%" alt="TD3 docking in Gazebo"/>
</p>
<p align="center"><em>SAC (left) and TD3 (right) policies trained in MuJoCo, deployed zero-shot in ROS2/Gazebo (ODE physics, 20 Hz control).</em></p>

## Scope of This Repository

This repository is a cleaned-up extraction of the training notebook used for this project. It faithfully reproduces:

- the MuJoCo environment (`envs/forklift_docking_env.py`)
- the classical control baselines (`controllers/classical_controllers.py`)
- the RL training loop and hyperparameters (`train.py`, `configs/algo_configs.py`)
- a structured 3-scenario evaluation protocol (`evaluate.py`)
- training-curve, trajectory, and docking-geometry figures (`plot_training_curves.py`, `plot_trajectories.py`, `plot_docking_geometry.py`)

It does **not** include two pieces of code referenced in the dissertation that were run outside the uploaded notebook and were not available for extraction:

1. **The fixed 1,000-scenario evaluation system** (Section 2.10.3.1 of the dissertation) used to produce the headline Chapter 3 results quoted above. `evaluate.py` in this repository reproduces the notebook's separate, simpler 3-scenario structured test instead; it uses the same environment, controllers, and models, but will not reproduce the exact 1,000-scenario numbers.
2. **The ROS2/Gazebo cross-simulator bridge** (Section 2.11 of the dissertation) used for the sim-to-sim transfer study. The results are reported above for reference, but the bridge node, URDF, and Gazebo world files were not part of the uploaded materials.

## Repository Structure

```
.
├── docs/media/                   Figures from the dissertation and Gazebo demo GIFs
├── envs/
│   ├── forklift_docking_env.py   ForkliftDockingEnv (Gymnasium API, MuJoCo backend)
│   └── forklift.xml              MuJoCo MJCF model of the forklift and pallet
├── controllers/
│   └── classical_controllers.py  PDController, PIDController, SimpleMPC
├── configs/
│   └── algo_configs.py           SAC/TD3/PPO/DDPG hyperparameters
├── train.py                      Training entry point
├── evaluate.py                   3-scenario structured evaluation
├── plot_training_curves.py       Reward/success-rate curves from eval logs
├── plot_trajectories.py          Top-down qualitative trajectory comparison
├── plot_docking_geometry.py      Geometric justification for success thresholds
├── requirements.txt
└── .gitignore
```

## Running This Project

1. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
2. Smoke-test the environment:
   ```
   python -m envs.forklift_docking_env
   ```
3. Train one or all algorithms:
   ```
   python train.py --algo SAC --budget 500000 --seed 0
   python train.py --algo all --budget 500000
   ```
   Checkpoints, evaluation logs, and TensorBoard logs are saved under `checkpoints/<ALGO>/`.
4. Run the structured evaluation across PD, PID, MPC, SAC, TD3, PPO, and DDPG:
   ```
   python evaluate.py --checkpoints-dir checkpoints --n-eval 100 --n-runs 3
   ```
5. Generate figures:
   ```
   python plot_training_curves.py --checkpoints-dir checkpoints --out-dir figures
   python plot_trajectories.py --checkpoints-dir checkpoints --out-dir figures
   python plot_docking_geometry.py --out-dir figures
   ```

Training all four algorithms for 500,000 steps each takes roughly 4 to 5 hours total on a single T4 GPU. The reported results were produced on Google Colab; to run there, mount Google Drive and pass `--save-dir /content/drive/MyDrive/forklift_rl` so checkpoints survive session resets (use `--resume` to continue an interrupted run).

## Known Limitations

These are documented so the results can be read in context; the code is left as it was trained so the reported numbers stay reproducible.

- **Relaxed-success bonus is paid per step.** The episode terminates only at the moderate threshold (2 cm / 4.6°), while the +100 relaxed bonus (5 cm / 9.7°) is paid on every step spent inside the relaxed zone. This incentivises holding inside the relaxed zone rather than completing the final alignment, and is a likely contributor to the gap between relaxed and strict success rates. Paying the bonus once, or terminating on relaxed success, is the natural fix for future work.
- **Action range exceeds actuator limits.** The forward-speed action spans [-3, 5] m/s, but wheel speeds are clipped at ±10 rad/s (±0.5 m/s linear), so much of the action range saturates. Rescaling actions to the true actuator limits would likely give smoother policies.
- **Single training seed per algorithm.** Differences of a few percentage points between algorithms (particularly at the strict threshold) are within run-to-run variance and should not be over-interpreted. `train.py --seed` is provided for multi-seed replication.
- **Privileged observations.** Policies observe the ground-truth pallet pose; a perception front-end would be required for sim-to-real deployment.
