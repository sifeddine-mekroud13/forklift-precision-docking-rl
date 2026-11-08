"""
train.py: train one or more deep RL algorithms (SAC, TD3, PPO, DDPG) on the
forklift precision docking task.

This script trains a single environment instance wrapped in VecNormalize
for observation and reward normalisation, evaluates periodically against a
held-out environment with domain randomisation enabled, checkpoints
periodically, and applies a curriculum callback that widens the starting
distance range once the agent reaches a minimum evaluation success rate.

Usage:
    python train.py --algo SAC --budget 500000 --seed 0
    python train.py --algo all --budget 500000

Each run writes to checkpoints/<ALGO>/:
    model.zip            final model
    vecnorm.pkl           observation/reward normalisation statistics
    best/best_model.zip   best model by evaluation success rate
    eval/evaluations.npz  evaluation history (timesteps, rewards, lengths)
    ckpt/                 periodic checkpoints
    tb/                    TensorBoard logs
"""

import argparse
import os

from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import (
    EvalCallback, CheckpointCallback, CallbackList, BaseCallback
)

from envs import ForkliftDockingEnv
from configs import ALGOS, TRAINING_BUDGET

XML_PATH = os.path.join(os.path.dirname(__file__), "envs", "forklift.xml")
SAVE_DIR = os.path.join(os.path.dirname(__file__), "checkpoints")


class CurriculumCallback(BaseCallback):
    """Switches the training environment from curriculum phase 1
    (starting distance 20-60 cm) to phase 2 (50-150 cm) once the evaluation
    success rate crosses `threshold`. Note: in the original notebook run,
    a wrapper-unwrapping bug silently prevented this callback from acting
    on the SAC training environment (see dissertation Section 2.6.1); the
    logic below is the corrected form."""

    def __init__(self, threshold=0.10, check_freq=10_000):
        super().__init__()
        self.threshold = threshold
        self.check_freq = check_freq
        self.switched = False

    def _on_step(self):
        if self.switched or self.num_timesteps % self.check_freq != 0:
            return True
        val = self.logger.name_to_value.get("eval/success_rate", 0.0)
        if val >= self.threshold:
            self.switched = True
            try:
                for e in self.training_env.venv.envs:
                    env = getattr(e, "env", e)
                    if hasattr(env, "dr_cfg"):
                        env.dr_cfg["curriculum_phase"] = 2
            except Exception as exc:
                print(f"  [Curriculum] WARNING: could not switch phase: {exc}")
            print(f"  [Curriculum] Phase 2 at {self.num_timesteps:,} steps "
                  f"(eval success={val:.1%})")
        return True


def make_env(phase=1):
    """Factory for a single Monitor-wrapped ForkliftDockingEnv with domain
    randomisation enabled, used for both the training and eval VecEnvs.
    Seeding is applied at the VecEnv level in train()."""
    def _f():
        e = ForkliftDockingEnv(xml_path=XML_PATH, enable_dr=True)
        e.dr_cfg["curriculum_phase"] = phase
        return Monitor(e)
    return _f


def train(name, budget=TRAINING_BUDGET, resume=False, save_dir=SAVE_DIR, seed=0):
    """Train a single algorithm and save all artefacts under save_dir/name."""
    out = os.path.join(save_dir, name)
    os.makedirs(out, exist_ok=True)

    train_env = DummyVecEnv([make_env(phase=1)])
    train_env.seed(seed)
    train_env = VecNormalize(train_env, norm_obs=True, norm_reward=True,
                              clip_obs=10.0, clip_reward=10.0, gamma=0.99)

    eval_env = DummyVecEnv([make_env(phase=2)])
    eval_env.seed(seed + 9999)
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False,
                             clip_obs=10.0, training=False)
    eval_env.obs_rms = train_env.obs_rms

    AlgoClass, kw = ALGOS[name]
    model_path = os.path.join(out, "model.zip")
    vnorm_path = os.path.join(out, "vecnorm.pkl")

    if resume and os.path.exists(model_path):
        model = AlgoClass.load(model_path, env=train_env)
        if os.path.exists(vnorm_path):
            tmp = VecNormalize.load(vnorm_path, DummyVecEnv([make_env()]))
            train_env.obs_rms = tmp.obs_rms
            train_env.ret_rms = tmp.ret_rms
            eval_env.obs_rms = tmp.obs_rms
            tmp.close()
        print(f"Resumed {name} from checkpoint")
    else:
        model = AlgoClass("MlpPolicy", train_env, verbose=1,
                           tensorboard_log=os.path.join(out, "tb"), seed=seed, **kw)
        print(f"Starting {name} from scratch (seed={seed})")

    cbs = CallbackList([
        EvalCallback(
            eval_env,
            best_model_save_path=os.path.join(out, "best"),
            log_path=os.path.join(out, "eval"),
            eval_freq=10_000,
            n_eval_episodes=50,
            deterministic=True,
            verbose=1,
        ),
        CheckpointCallback(
            save_freq=100_000,
            save_path=os.path.join(out, "ckpt"),
            name_prefix=name.lower(),
        ),
        CurriculumCallback(threshold=0.10, check_freq=10_000),
    ])

    print(f"Training {name} for {budget:,} steps...")
    model.learn(total_timesteps=budget, callback=cbs, progress_bar=True)
    model.save(model_path)
    train_env.save(vnorm_path)
    train_env.close()
    eval_env.close()
    print(f"Done: {name} saved to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algo", choices=list(ALGOS.keys()) + ["all"], default="all",
                         help="Algorithm to train, or 'all' for SAC, TD3, PPO, DDPG in sequence.")
    parser.add_argument("--budget", type=int, default=TRAINING_BUDGET,
                         help="Total environment steps to train for.")
    parser.add_argument("--resume", action="store_true",
                         help="Resume from an existing checkpoint if present.")
    parser.add_argument("--save-dir", default=SAVE_DIR,
                         help="Directory to save checkpoints, logs, and evaluation data.")
    parser.add_argument("--seed", type=int, default=0,
                         help="Random seed for the policy and environments.")
    args = parser.parse_args()

    names = list(ALGOS.keys()) if args.algo == "all" else [args.algo]
    for algo_name in names:
        train(algo_name, budget=args.budget, resume=args.resume,
              save_dir=args.save_dir, seed=args.seed)
