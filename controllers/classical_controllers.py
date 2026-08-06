"""
Classical control baselines for the forklift precision docking task:
PD, PID, and a sampling-based (CEM) Model Predictive Controller.

These are the fixed-structure baselines the four deep RL algorithms are
compared against in the dissertation. All three consume the same 13-dim
observation as the RL policies and output the same 2-dim
[forward_speed, turn_rate] action, so they can be dropped into the same
evaluation loop as the trained models.

Note: these implementations are the ones actually used to produce the
notebook's evaluation runs. They are simpler than the gain-scheduled,
anti-windup PD/PID variants described in Chapter 2.9 of the dissertation
text; that chapter documents a later iteration used for the fixed
1,000-scenario evaluation, which was run outside this notebook.
"""

import numpy as np


class PDController:
    """Proportional-derivative controller. Forward speed is regulated from
    the longitudinal distance error; turn rate from a combined lateral
    offset and yaw error."""

    def __init__(self, kp_fwd=2.0, kd_fwd=0.05, kp_turn=1.5, kd_turn=0.1):
        self.kp_fwd, self.kd_fwd = kp_fwd, kd_fwd
        self.kp_turn, self.kd_turn = kp_turn, kd_turn
        self.prev_ef = self.prev_et = 0.0

    def act(self, obs, dt=0.05):
        dx_b, dy_b, rel_yaw, dist = obs[0], obs[1], obs[2], obs[3]
        ef = dx_b
        fwd = self.kp_fwd * ef + self.kd_fwd * (ef - self.prev_ef) / dt
        if dist < 0.05:
            fwd *= 0.4  # slow down for the final approach
        et = -(dy_b * 2.0 + rel_yaw)
        turn = self.kp_turn * et + self.kd_turn * (et - self.prev_et) / dt
        self.prev_ef, self.prev_et = ef, et
        return np.clip(np.array([fwd, turn], np.float32), [-3, -2], [5, 2])

    def reset(self):
        self.prev_ef = self.prev_et = 0.0


class PIDController:
    """PID controller: adds integral action (with clamping) to the PD
    baseline to remove steady-state lateral/heading error."""

    def __init__(self, kp_f=2.0, ki_f=0.02, kd_f=0.05,
                 kp_t=1.5, ki_t=0.05, kd_t=0.1):
        self.kp_f, self.ki_f, self.kd_f = kp_f, ki_f, kd_f
        self.kp_t, self.ki_t, self.kd_t = kp_t, ki_t, kd_t
        self.prev_e = np.zeros(2)
        self.integ = np.zeros(2)

    def act(self, obs, dt=0.05):
        dx_b, dy_b, rel_yaw, dist = obs[0], obs[1], obs[2], obs[3]
        e = np.array([dx_b, -(dy_b * 2.0 + rel_yaw)])
        self.integ = np.clip(self.integ + e * dt, -1.0, 1.0)
        de = (e - self.prev_e) / dt
        fwd = self.kp_f * e[0] + self.ki_f * self.integ[0] + self.kd_f * de[0]
        turn = self.kp_t * e[1] + self.ki_t * self.integ[1] + self.kd_t * de[1]
        if dist < 0.05:
            fwd *= 0.4
        self.prev_e = e
        return np.clip(np.array([fwd, turn], np.float32), [-3, -2], [5, 2])

    def reset(self):
        self.prev_e[:] = 0
        self.integ[:] = 0


class SimpleMPC:
    """Sampling-based MPC using the Cross-Entropy Method (CEM) over a
    unicycle kinematic model of the relative pose error.

    At each call, n_samples action sequences of length `horizon` are
    sampled from a Gaussian, rolled out through the unicycle model, scored
    by a distance/yaw/lateral/effort cost, and the sampling distribution is
    refit to the elite fraction over several iterations. Only the first
    action of the best sequence is applied, in standard receding-horizon
    fashion. Reference: Mayne et al. (2000); De Boer et al. (2005).
    """

    def __init__(self, horizon=12, n_samples=400, dt=0.05):
        self.horizon, self.n_samples, self.dt = horizon, n_samples, dt

    def _rollout_cost(self, state, actions):
        dx, dy, yaw = state
        cost = 0.0
        for a in actions:
            fwd, turn = float(a[0]), float(a[1])
            dth = turn * self.dt
            new_dx = dx * np.cos(dth) + dy * np.sin(dth) - fwd * self.dt
            new_dy = -dx * np.sin(dth) + dy * np.cos(dth)
            new_yaw = yaw - dth
            dx, dy, yaw = new_dx, new_dy, new_yaw
            cost += 8.0 * np.sqrt(dx ** 2 + dy ** 2)
            cost += 3.0 * yaw ** 2
            cost += 1.0 * dy ** 2
            cost += 0.02 * (fwd ** 2 + turn ** 2)
        return cost

    def act(self, obs, dt=0.05):
        state = np.array([float(obs[0]), float(obs[1]), float(obs[2])])
        mu_fwd = np.full(self.horizon, 3.0)
        mu_turn = np.zeros(self.horizon)
        std_fwd = np.ones(self.horizon) * 1.0
        std_turn = np.ones(self.horizon) * 0.8
        n_elite = self.n_samples // 5
        for _ in range(3):
            fwd_s = np.clip(np.random.randn(self.n_samples, self.horizon) * std_fwd + mu_fwd, 0.5, 5.0)
            turn_s = np.clip(np.random.randn(self.n_samples, self.horizon) * std_turn + mu_turn, -2.0, 2.0)
            batch = np.stack([fwd_s, turn_s], axis=2)
            costs = [self._rollout_cost(state.copy(), batch[i]) for i in range(self.n_samples)]
            elite = np.argsort(costs)[:n_elite]
            mu_fwd = fwd_s[elite].mean(0)
            std_fwd = fwd_s[elite].std(0) + 0.1
            mu_turn = turn_s[elite].mean(0)
            std_turn = turn_s[elite].std(0) + 0.1
        return np.clip(np.array([mu_fwd[0], mu_turn[0]], np.float32),
                       [-3.0, -2.0], [5.0, 2.0])

    def reset(self):
        pass


if __name__ == "__main__":
    # Sanity check: run each controller for one episode and print the
    # outcome. Requires envs/forklift.xml to be present.
    from envs.forklift_docking_env import ForkliftDockingEnv

    env = ForkliftDockingEnv(enable_dr=False)
    for ctrl, name in [(PDController(), "PD"), (PIDController(), "PID"), (SimpleMPC(), "MPC")]:
        ctrl.reset()
        obs, _ = env.reset(seed=42)
        max_steps = 800 if isinstance(ctrl, SimpleMPC) else 500
        info = {}
        for s in range(max_steps):
            a = ctrl.act(obs)
            obs, _, term, trunc, info = env.step(a)
            if term or trunc:
                break
        d = info.get("distance", obs[3]) * 100
        print(f"  {name}: steps={s+1}  dist={d:.1f}cm  success={info.get('is_success')}")
    env.close()
    print("PDController, PIDController, SimpleMPC ready.")
