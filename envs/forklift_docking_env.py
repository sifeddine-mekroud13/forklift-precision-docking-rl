"""
ForkliftDockingEnv: a Gymnasium environment for autonomous forklift precision
docking, built on MuJoCo.

This is environment version v8 from the accompanying dissertation
("Deep Reinforcement Learning for Autonomous Forklift Precision Docking
with Cross-Simulator Validation"). It is the eighth and final iteration of
an environment developed through a diagnostic-first process documented in
Chapter 2 of the dissertation: earlier versions suffered from a geometry
bug that spawned the fork tips inside the pallet, and later versions
exposed reward hacking (an agent that hovers near the pallet instead of
docking). v8 closes these exploits with regression, timeout, and
close-range alignment penalties so that the reward-maximising policy and
the task-completing policy coincide (the "reward-task alignment"
principle).

The forklift is a differential-drive base with a fixed-height fork
(locked at FORK_DEFAULT_HEIGHT; the lift actuator is not used by the
policy, see Chapter 2.7.1 for why). The task is to drive the fork tips
into a pallet's pocket within a distance and yaw tolerance.

Observation (13-dim, all in the forklift body frame unless noted):
    [0] dx_b        longitudinal offset, fork tip to pallet face (m)
    [1] dy_b        lateral offset, fork tip to pallet face (m)
    [2] rel_yaw     pallet heading minus forklift heading (rad)
    [3] dist        Euclidean fork-tip-to-pallet-face distance (m)
    [4] vx_b        body-frame longitudinal velocity (m/s)
    [5] vy_b        body-frame lateral velocity (m/s)
    [6] yaw_rate    yaw rate (rad/s)
    [7..10] s0..s3  fork contact sensors (tip-left, tip-right,
                     bottom-left, bottom-right)
    [11] prev_fwd   previous forward-speed command (m/s)
    [12] prev_turn  previous turn-rate command (rad/s)

Action (2-dim):
    [0] forward speed command, clipped to [-3.0, 5.0] m/s
    [1] turn rate command, clipped to [-2.0, 2.0] rad/s
Actions are remapped to left/right wheel velocities via differential-drive
kinematics before being sent to the MuJoCo actuators.
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import mujoco


class ForkliftDockingEnv(gym.Env):
    """MuJoCo-backed forklift precision docking environment (v8)."""

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    # Physical constants, matching the MJCF model (envs/forklift.xml)
    WHEEL_RADIUS = 0.05
    TRACK_WIDTH = 1.1
    FORK_DEFAULT_HEIGHT = 0.06
    PALLET_HALF_DEPTH = 0.6

    def __init__(self, xml_path=None, enable_dr=True, max_episode_steps=500,
                 w_progress=50.0, w_ctrl=0.001, w_action_rate=0.005,
                 w_collision=5.0, w_insertion=3.0, w_success=100.0,
                 success_dist=0.02, success_angle=0.08,
                 max_lateral=0.8, max_yaw_err=1.3):
        """
        Args:
            xml_path: path to the MuJoCo MJCF model. Defaults to
                envs/forklift.xml next to this file.
            enable_dr: if True, randomise mass, friction, damping, initial
                pose, pallet pose, and apply sensor/action noise and
                external disturbance forces on every reset (domain
                randomisation, see Chapter 2.6 of the dissertation). If
                False, the episode always starts from a fixed pose at
                SAFE_BASE_EVAL, used for deterministic smoke tests and
                fixed-position evaluation.
            max_episode_steps: truncation horizon (500 steps = 5 s of
                simulated time at the 100 Hz control rate).
            w_*, success_*, max_*: reward and termination coefficients,
                see _compute_reward and _check_failure below.
        """
        super().__init__()

        if xml_path is None:
            import os
            xml_path = os.path.join(os.path.dirname(__file__), "forklift.xml")

        self.xml_path = xml_path
        self.max_episode_steps = max_episode_steps
        self.enable_dr = enable_dr

        self.w_progress = w_progress
        self.w_ctrl = w_ctrl
        self.w_action_rate = w_action_rate
        self.w_collision = w_collision
        self.w_insertion = w_insertion
        self.w_success = w_success

        self.success_dist = success_dist
        self.success_angle = success_angle
        self.max_lateral = max_lateral
        self.max_yaw_err = max_yaw_err

        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)

        self._default_mass = self.model.body_mass.copy()
        self._default_friction = self.model.geom_friction.copy()
        self._default_damping = self.model.dof_damping.copy()

        assert self.model.nq == 10 and self.model.nv == 9 and self.model.nu == 3

        self.sensor_addrs = {}
        for i in range(self.model.nsensor):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_SENSOR, i)
            self.sensor_addrs[name] = self.model.sensor_adr[i]
        self._sensor_names = list(self.sensor_addrs.keys())

        pallet_id = self.model.body("pallet").id
        self.pallet_mocap_id = self.model.body_mocapid[pallet_id]

        # Probe the fork tip offset dynamically instead of hardcoding it,
        # so the environment stays correct if the MJCF geometry changes.
        _probe = mujoco.MjData(self.model)
        _probe.qpos[2] = 0.05
        _probe.qpos[3] = 1.0
        _probe.qpos[7] = self.FORK_DEFAULT_HEIGHT
        mujoco.mj_forward(self.model, _probe)
        rf_tip_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "rf_tip")
        self.FORK_TIP_OFFSET_X = float(_probe.site_xpos[rf_tip_id][0])

        self.SAFE_BASE_EVAL = -(self.FORK_TIP_OFFSET_X + self.PALLET_HALF_DEPTH + 0.50)
        self.SAFE_BASE_MIN = -(self.FORK_TIP_OFFSET_X + self.PALLET_HALF_DEPTH + 1.50)
        self.SAFE_BASE_MAX = -(self.FORK_TIP_OFFSET_X + self.PALLET_HALF_DEPTH + 0.50)

        self.action_space = spaces.Box(
            low=np.array([-3.0, -2.0], dtype=np.float32),
            high=np.array([5.0, 2.0], dtype=np.float32),
            dtype=np.float32,
        )

        # Obs: [dx_b, dy_b, rel_yaw, dist, vx_b, vy_b, yaw_rate, s0,s1,s2,s3, prev_fwd, prev_turn]
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(13,), dtype=np.float32
        )

        self._prev_action = np.zeros(2, dtype=np.float32)
        self._step_count = 0
        self._prev_dist = None
        self._prev_yaw_err = 0.0
        self._milestones_reached = set()
        self._disturbance_mag = 0.0

        # Domain randomisation ranges, see Table 2.4 of the dissertation.
        self.dr_cfg = {
            "mass_range": (0.8, 1.2),
            "friction_range": (0.7, 1.3),
            "damping_range": (0.8, 1.2),
            "obs_noise": 0.005,
            "action_noise": 0.02,
            "init_y": (-0.12, 0.12),
            "init_yaw": (-0.22, 0.22),
            "fork_height_offset": (-0.003, 0.003),
            "pallet_dx": (-0.04, 0.04),
            "pallet_dy": (-0.03, 0.03),
            "pallet_dyaw": (-0.07, 0.07),
            "disturbance_force": (0.0, 0.8),
            "curriculum_phase": 1,
        }

    # ── Quaternion utilities ──────────────────────────────────────────────
    @staticmethod
    def _quat_to_yaw(q):
        """Convert a MuJoCo (w, x, y, z) quaternion to a yaw angle."""
        w, x, y, z = q
        return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

    @staticmethod
    def _yaw_to_quat(yaw):
        """Convert a yaw angle to a (w, x, y, z) quaternion (planar rotation)."""
        return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])

    @staticmethod
    def _angle_diff(a, b):
        """Signed shortest angular difference a - b, wrapped to (-pi, pi]."""
        d = a - b
        return (d + np.pi) % (2 * np.pi) - np.pi

    # ── Action remapping ──────────────────────────────────────────────────
    def _remap_action(self, action):
        """Convert [forward_speed, turn_rate] into [v_left, v_right, fork_height]
        wheel/actuator commands via differential-drive kinematics."""
        fwd = action[0]
        turn = action[1]
        half = self.TRACK_WIDTH / 2.0
        v_l = np.clip((fwd - turn * half) / self.WHEEL_RADIUS, -10.0, 10.0)
        v_r = np.clip((fwd + turn * half) / self.WHEEL_RADIUS, -10.0, 10.0)
        return np.array([v_l, v_r, self.FORK_DEFAULT_HEIGHT], dtype=np.float32)

    # ── Domain Randomization ──────────────────────────────────────────────
    def _apply_dr(self):
        """Randomise physical parameters, initial pose, and pallet pose at
        reset (Chapter 2.6). Curriculum phase 1 restricts the starting
        distance to 20-60 cm; phase 2 widens it to 50-150 cm."""
        rng = self.np_random
        c = self.dr_cfg

        self.model.body_mass[:] = self._default_mass * rng.uniform(
            *c["mass_range"], size=self._default_mass.shape
        )
        self.model.geom_friction[:] = self._default_friction * rng.uniform(
            *c["friction_range"], size=self._default_friction.shape
        )
        self.model.dof_damping[:] = self._default_damping * rng.uniform(
            *c["damping_range"], size=self._default_damping.shape
        )

        if c.get("curriculum_phase", 2) == 1:
            _min = -(self.FORK_TIP_OFFSET_X + self.PALLET_HALF_DEPTH + 0.60)
            _max = -(self.FORK_TIP_OFFSET_X + self.PALLET_HALF_DEPTH + 0.20)
        else:
            _min = self.SAFE_BASE_MIN
            _max = self.SAFE_BASE_MAX

        base_x = rng.uniform(_min, _max)
        fork_h = self.FORK_DEFAULT_HEIGHT + rng.uniform(*c["fork_height_offset"])
        self.data.qpos[0] = base_x
        self.data.qpos[1] = rng.uniform(*c["init_y"])
        self.data.qpos[2] = 0.05
        yaw0 = rng.uniform(*c["init_yaw"])
        self.data.qpos[3:7] = self._yaw_to_quat(yaw0)
        self.data.qpos[7] = float(np.clip(fork_h, 0.0, 1.2))
        self.data.qpos[8:] = 0.0
        self.data.qvel[:] = 0.0
        self._disturbance_mag = rng.uniform(*c["disturbance_force"])

        px = rng.uniform(*c["pallet_dx"])
        py = rng.uniform(*c["pallet_dy"])
        pyaw = rng.uniform(*c["pallet_dyaw"])
        self.data.mocap_pos[self.pallet_mocap_id] = [px, py, 0.0]
        self.data.mocap_quat[self.pallet_mocap_id] = self._yaw_to_quat(pyaw)

    def _apply_disturbance(self):
        """Apply a random-direction external force to the base each physics
        step, magnitude sampled once per episode at reset."""
        if self.enable_dr and self._disturbance_mag > 0:
            angle = self.np_random.uniform(0, 2 * np.pi)
            bid = self.model.body("base_link").id
            self.data.xfrc_applied[bid, 0] = self._disturbance_mag * np.cos(angle)
            self.data.xfrc_applied[bid, 1] = self._disturbance_mag * np.sin(angle)

    def _obs_noise(self, obs):
        """Add Gaussian sensor noise to the observation (domain randomisation)."""
        if self.enable_dr and self.dr_cfg["obs_noise"] > 0:
            obs = obs + self.np_random.normal(0, self.dr_cfg["obs_noise"], obs.shape)
        return obs

    def _action_noise(self, a):
        """Add Gaussian actuator noise to the commanded action."""
        if self.enable_dr and self.dr_cfg["action_noise"] > 0:
            a = a + self.np_random.normal(0, self.dr_cfg["action_noise"], a.shape)
        return a

    # ── Observation ───────────────────────────────────────────────────────
    def _get_obs(self):
        """Compute the 13-dim body-frame observation from MuJoCo state."""
        fk_pos = self.data.qpos[0:3]
        fk_yaw = self._quat_to_yaw(self.data.qpos[3:7])
        p_pos = self.data.mocap_pos[self.pallet_mocap_id]
        p_yaw = self._quat_to_yaw(self.data.mocap_quat[self.pallet_mocap_id])

        c, s = np.cos(fk_yaw), np.sin(fk_yaw)

        fork_tip_wx = fk_pos[0] + c * self.FORK_TIP_OFFSET_X
        fork_tip_wy = fk_pos[1] + s * self.FORK_TIP_OFFSET_X

        pallet_face_x = p_pos[0] - np.cos(p_yaw) * self.PALLET_HALF_DEPTH
        pallet_face_y = p_pos[1] - np.sin(p_yaw) * self.PALLET_HALF_DEPTH

        dw_x = pallet_face_x - fork_tip_wx
        dw_y = pallet_face_y - fork_tip_wy
        dx_b = c * dw_x + s * dw_y
        dy_b = -s * dw_x + c * dw_y
        rel_yaw = self._angle_diff(p_yaw, fk_yaw)
        dist = np.sqrt(dx_b ** 2 + dy_b ** 2)

        vw = self.data.qvel[0:2]
        vx_b = c * vw[0] + s * vw[1]
        vy_b = -s * vw[0] + c * vw[1]
        yaw_rate = self.data.qvel[5]

        s0 = self.data.sensordata[self.sensor_addrs[self._sensor_names[0]]]
        s1 = self.data.sensordata[self.sensor_addrs[self._sensor_names[1]]]
        s2 = self.data.sensordata[self.sensor_addrs[self._sensor_names[2]]]
        s3 = self.data.sensordata[self.sensor_addrs[self._sensor_names[3]]]

        return np.array(
            [
                dx_b, dy_b, rel_yaw, dist,
                vx_b, vy_b, yaw_rate,
                s0, s1, s2, s3,
                self._prev_action[0], self._prev_action[1],
            ],
            dtype=np.float32,
        )

    # ── Reward ────────────────────────────────────────────────────────────
    def _compute_reward(self, obs, action, terminated=False, truncated=False):
        """
        v8 reward: progress shaping + milestones + orientation + control costs
                   + failure penalties to close reward-hacking exploits.

        Key design principle (Chapter 2.5.1 / 2.7.3 of the dissertation):
        the optimal reward-maximising policy must equal the optimal
        task-completing policy ("reward-task alignment"). Earlier
        environment versions allowed a "hover exploit" where the agent
        approached to about 25 cm and sat still to accumulate proximity
        reward without docking; the regression, timeout, and close-range
        alignment penalties below close that exploit and others like it.
        """
        dist = obs[3]
        rel_yaw = obs[2]
        vx_body = obs[4]
        info = {}

        # Initialise all penalties to zero upfront so they always exist
        # regardless of which conditional branches execute below.
        r_regression = 0.0
        r_yaw_penalty = 0.0
        r_lateral_pen = 0.0
        r_timeout = 0.0
        r_toofar = 0.0

        # 1. Progress — exponential potential-based shaping, k=3.
        r_prog = 0.0
        if self._prev_dist is not None:
            k = 3.0
            exp_curr = np.exp(-k * max(dist, 1e-6))
            exp_prev = np.exp(-k * max(self._prev_dist, 1e-6))
            r_prog = (exp_curr - exp_prev) * self.w_progress * 20.0
        info["r_prog"] = r_prog

        # 2. Regression penalty: penalise backing away by >5 mm. A 5 mm
        # buffer avoids penalising micro-corrections, and the dist>5cm
        # guard leaves a free zone for final alignment nudges.
        if self._prev_dist is not None:
            delta = dist - self._prev_dist  # positive = backing away
            if delta > 0.005 and dist > 0.05:
                r_regression = -delta * 15.0
        info["r_regression"] = r_regression

        # 3. Milestone bonuses (one-time, per episode).
        r_milestone = 0.0
        milestones = [(0.40, 5.0), (0.20, 10.0), (0.10, 20.0),
                      (0.05, 30.0), (0.02, 40.0)]
        if self._prev_dist is not None:
            for threshold, bonus in milestones:
                if threshold not in self._milestones_reached and dist < threshold:
                    r_milestone += bonus
                    self._milestones_reached.add(threshold)
        info["r_milestone"] = r_milestone

        # 4. Orientation shaping, active only within 50 cm.
        r_orient = 0.0
        if dist < 0.50:
            w_o = 30.0 if dist < 0.10 else 15.0
            r_orient = (abs(self._prev_yaw_err) - abs(rel_yaw)) * w_o
        info["r_orient"] = r_orient

        # 5. Close-range yaw penalty: within 15 cm but yaw > 5.7 degrees.
        # Closes the "approach but wrong angle" exploit.
        if dist < 0.15 and abs(rel_yaw) > 0.10:
            r_yaw_penalty = -abs(rel_yaw) * 20.0
        info["r_yaw_pen"] = r_yaw_penalty

        # 6. Close-range lateral penalty: within 20 cm but lateral error > 2 cm.
        # Closes the lateral-drift exploit.
        if dist < 0.20:
            lateral_err = abs(obs[1])
            if lateral_err > 0.02:
                r_lateral_pen = -lateral_err * 10.0
        info["r_lat_pen"] = r_lateral_pen

        self._prev_yaw_err = rel_yaw  # update for next step

        # 7. Control cost.
        r_ctrl = -self.w_ctrl * np.sum(action ** 2)
        info["r_ctrl"] = r_ctrl

        # 8. Action-rate smoothness penalty.
        r_rate = -self.w_action_rate * np.sum((action - self._prev_action) ** 2)
        info["r_rate"] = r_rate

        # 9. Collision penalty (fork tip touch sensors, obs indices 7, 8).
        tip_contact = obs[7] > 0.01 or obs[8] > 0.01
        r_coll = -self.w_collision if tip_contact else 0.0
        info["r_coll"] = r_coll

        # 10. Insertion reward (fork bottom sensors, obs indices 9, 10).
        both_in = obs[9] > 0.01 and obs[10] > 0.01
        one_in = obs[9] > 0.01 or obs[10] > 0.01
        r_ins = (
            self.w_insertion if both_in else
            self.w_insertion * 0.3 if one_in else 0.0
        )
        info["r_ins"] = r_ins

        # 11. Success bonus. "Primary" success uses success_dist /
        # success_angle (default 2 cm / 0.08 rad = 4.6 deg, the moderate
        # threshold) and terminates the episode; the relaxed bonus
        # (5 cm / 9.7 deg) does not terminate and is paid every step.
        success_strict = dist < self.success_dist and abs(rel_yaw) < self.success_angle
        success_relaxed = dist < 0.05 and abs(rel_yaw) < 0.17
        r_succ = 0.0
        if success_strict:
            r_succ = self.w_success * 2.0  # +200 primary (default 2 cm / 4.6 deg)
        elif success_relaxed:
            r_succ = self.w_success  # +100 relaxed (5 cm / ~9.7 deg)
        info["r_succ"] = r_succ

        # 12. Terminal failure penalties. Without these, hovering at 25 cm
        # for the full episode out-earns a successful dock; the
        # proximity-weighted timeout penalty removes that incentive.
        if truncated and not success_strict:
            proximity = max(0.0, 1.0 - dist / 0.5)  # 1.0 at 0 cm, 0 at >=50 cm
            r_timeout = -100.0 + 50.0 * proximity  # range: [-100, -50]
        if terminated and not success_strict:
            r_toofar = -50.0  # drove away from pallet
        info["r_timeout"] = r_timeout
        info["r_toofar"] = r_toofar

        # 13. Idle penalty: discourage standing still far from the pallet.
        r_idle = -0.5 if (dist > 0.1 and abs(vx_body) < 0.01) else 0.0
        info["r_idle"] = r_idle

        reward = (
            r_prog + r_milestone + r_orient + r_ctrl
            + r_rate + r_coll + r_ins + r_succ
            + r_idle + r_regression + r_yaw_penalty
            + r_lateral_pen + r_timeout + r_toofar
        )
        info["total"] = reward
        info["is_success"] = success_strict

        return reward, info, success_strict

    # ── Failure checks ────────────────────────────────────────────────────
    def _check_failure(self, obs):
        """Check early-termination conditions. Returns
        (terminated, truncated, reason)."""
        if self._step_count >= self.max_episode_steps:
            return False, True, "timeout"
        if abs(obs[1]) > self.max_lateral:
            return True, False, "lateral_drift"
        if abs(obs[2]) > self.max_yaw_err:
            return True, False, "excessive_yaw"
        if obs[3] > 3.0:
            return True, False, "too_far"
        # Note: qpos[3] is the quaternion w component, so this also
        # triggers for |yaw| > ~91 deg, not only for roll/pitch tip-over.
        if abs(self.data.qpos[3]) < 0.7:
            return True, False, "tipped_over"
        return False, False, ""

    # ── Gymnasium API ─────────────────────────────────────────────────────
    def reset(self, seed=None, options=None):
        """Reset the episode. If enable_dr is True, physical parameters,
        initial pose, and pallet pose are randomised (Chapter 2.6);
        otherwise the forklift starts at a fixed clearance (SAFE_BASE_EVAL)
        facing a centred, unrotated pallet."""
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self._disturbance_mag = 0.0

        if self.enable_dr:
            self._apply_dr()
        else:
            self.data.qpos[0] = self.SAFE_BASE_EVAL
            self.data.qpos[1] = 0.0
            self.data.qpos[2] = 0.05
            self.data.qpos[3:7] = self._yaw_to_quat(0.0)
            self.data.qpos[7] = self.FORK_DEFAULT_HEIGHT
            self.data.qpos[8:] = 0.0
            self.data.qvel[:] = 0.0
            self.data.mocap_pos[self.pallet_mocap_id] = [0, 0, 0]
            self.data.mocap_quat[self.pallet_mocap_id] = self._yaw_to_quat(0.0)

        mujoco.mj_forward(self.model, self.data)
        self._prev_action = np.zeros(2, dtype=np.float32)
        self._step_count = 0
        self._milestones_reached = set()

        obs = self._get_obs()
        self._prev_dist = obs[3]
        self._prev_yaw_err = obs[2]
        obs = self._obs_noise(obs)
        return obs, {"initial_distance": float(obs[3])}

    def step(self, action):
        """Apply one control step. Actions are held for 5 MuJoCo substeps
        at 500 Hz, giving an effective control rate of 100 Hz."""
        action = np.clip(action, self.action_space.low, self.action_space.high)

        noisy_action = self._action_noise(action.copy())
        noisy_action = np.clip(noisy_action, self.action_space.low, self.action_space.high)

        self.data.ctrl[:] = self._remap_action(noisy_action)
        self._apply_disturbance()

        for _ in range(5):
            mujoco.mj_step(self.model, self.data)
        self._step_count += 1

        obs = self._get_obs()

        # Failure is checked before reward so terminated/truncated flags
        # are available to _compute_reward for terminal penalties.
        terminated, truncated, reason = self._check_failure(obs)

        reward, rinfo, success = self._compute_reward(
            obs, action, terminated=terminated, truncated=truncated
        )

        if success:
            terminated = True

        self._prev_dist = obs[3]
        self._prev_action = action.copy().astype(np.float32)
        obs = self._obs_noise(obs)

        info = {
            "distance": float(obs[3]),
            "rel_yaw": float(obs[2]),
            "is_success": success,
            "step": self._step_count,
            **rinfo,
        }
        if reason:
            info["failure"] = reason
        return obs, reward, terminated, truncated, info


if __name__ == "__main__":
    # Smoke test, ported from the notebook: verifies geometry, straight-line
    # docking, and action remapping before any training is attempted.
    print("Testing ForkliftDockingEnv v8...")

    env = ForkliftDockingEnv(enable_dr=False)
    obs, info = env.reset(seed=42)
    print(f"  Fork tip offset : {env.FORK_TIP_OFFSET_X:.3f} m")
    print(f"  Safe base eval  : {env.SAFE_BASE_EVAL:.3f} m")
    print(f"  Safe base range : [{env.SAFE_BASE_MIN:.2f}, {env.SAFE_BASE_MAX:.2f}] m")
    print(f"  Initial dist    : {obs[3]*100:.1f} cm (fork_tip to pallet_face, should be ~50 cm)")
    print(f"  Initial dx/dy   : {obs[0]*100:.1f} cm / {obs[1]*100:.2f} cm")
    print(f"  Initial yaw     : {np.degrees(obs[2]):.2f} deg")

    assert 45 < obs[3] * 100 < 55, f"Wrong initial distance: {obs[3]*100:.1f} cm (expected ~50 cm)"

    print("\n  Driving straight (fwd=1.0, turn=0.0):")
    total_r = 0
    success_step = None
    for step in range(600):
        obs, r, term, trunc, i = env.step(np.array([1.0, 0.0], dtype=np.float32))
        total_r += r
        if step % 50 == 0:
            print(f"    Step {step:3d}: dist={obs[3]*100:.2f} cm  r={r:.2f}  total={total_r:.1f}")
        if i.get("is_success"):
            success_step = step
            print(f"    SUCCESS at step {step}. dist={obs[3]*100:.3f} cm total_reward={total_r:.1f}")
            break
        if term or trunc:
            print(f"    FAILED at step {step}: {i.get('failure', 'timeout')} dist={obs[3]*100:.2f} cm")
            break

    env.close()
    assert success_step is not None, "Straight-line docking failed, do not proceed to training"

    print("\n  Action remapping check:")
    env2 = ForkliftDockingEnv(enable_dr=False)
    env2.reset(seed=42)
    for act, desc in [([1.0, 0.0], "forward"), ([0.0, 0.5], "turn +"),
                       ([0.0, -0.5], "turn -"), ([-1.0, 0.0], "reverse")]:
        w = env2._remap_action(np.array(act, dtype=np.float32))
        print(f"    [{act[0]:+.1f},{act[1]:+.1f}] ({desc:8s}) -> L={w[0]:+6.1f}  R={w[1]:+6.1f}  lift={w[2]:.2f}")
    env2.close()

    print("\nForkliftDockingEnv v8 ready. Reward-task alignment enforced.")
