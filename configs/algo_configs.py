"""
Hyperparameter configurations for the four deep RL algorithms evaluated in
this project: SAC, TD3, PPO, and DDPG. All use Stable-Baselines3 with an
MLP policy of architecture [256, 256] (shared actor/critic hidden sizes;
PPO uses separate [256, 256] heads for policy and value function).

These are the exact settings used for the results in the dissertation.
They differ slightly from Appendix A of the dissertation text in a few
minor values (for example buffer_size here is 200,000 vs. the value
quoted in the appendix table); the values below are what the training run
in the notebook actually used and should be treated as the source of
truth for reproducing the reported numbers.
"""

from stable_baselines3 import SAC, TD3, PPO, DDPG


def lr_schedule(start=3e-4, end=5e-5):
    """Linear learning-rate schedule as a function of the fraction of
    training remaining (Stable-Baselines3 convention: progress_remaining
    goes from 1 at the start of training to 0 at the end)."""
    return lambda progress_remaining: end + progress_remaining * (start - end)


ALGOS = {
    "SAC": (SAC, dict(
        learning_rate=lr_schedule(3e-4),
        buffer_size=200_000,
        learning_starts=1_000,
        batch_size=256,
        tau=0.005,
        gamma=0.99,
        ent_coef="auto",
        policy_kwargs=dict(net_arch=[256, 256]),
    )),
    "TD3": (TD3, dict(
        learning_rate=lr_schedule(3e-4),
        buffer_size=200_000,
        learning_starts=5_000,
        batch_size=256,
        tau=0.005,
        gamma=0.99,
        policy_noise=0.2,
        noise_clip=0.5,
        policy_delay=2,
        policy_kwargs=dict(net_arch=[256, 256]),
    )),
    "PPO": (PPO, dict(
        learning_rate=lr_schedule(3e-4, 1e-4),
        n_steps=2048,
        batch_size=256,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.005,
        policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),
    )),
    "DDPG": (DDPG, dict(
        learning_rate=lr_schedule(1e-4, 1e-5),
        buffer_size=200_000,
        learning_starts=5_000,
        batch_size=256,
        tau=0.005,
        gamma=0.99,
        policy_kwargs=dict(net_arch=[256, 256]),
    )),
}

# Total environment steps per algorithm for the results reported in the
# dissertation (Chapter 3). PPO uses 8 parallel environments in the
# dissertation's reported configuration; this notebook trains with a
# single environment for all four algorithms (see train.py).
TRAINING_BUDGET = 500_000
