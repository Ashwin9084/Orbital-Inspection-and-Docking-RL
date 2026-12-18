"""Attitude pointing task: turn a rigid spacecraft to face a target orientation and hold still.

Physics comes from attitude.py (tested). Everything an RL experiment depends on, i.e. the
observation, reward and termination, is defined here.

    obs_mode   how the orientation error is shown to the policy (the experiment):
       "quat"       error quaternion as is: q and -q (same attitude) both appear
       "canonical"  error quaternion with w >= 0: unique, but jumps at 180 deg (w = 0)
       "6d"         first two columns of the error rotation matrix: unique and continuous
"""

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from rl_docking import attitude as att

OBS_MODES = ("quat", "canonical", "6d")
OMEGA_SCALE = 0.1   # rad/s. A typical spin here: max torque 0.1 N m / I ~12 kg m^2 = ~0.008 rad/s^2,
                    # accelerating for ~20 s gives ~0.15 rad/s. Dividing by 0.1 keeps omega's
                    # observation around 1, the same size as the orientation numbers (all within [-1, 1]).

class PointingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, obs_mode="canonical", I=(10.0, 12.0, 15.0), tau_max=0.1, dt=1.0,
                 max_steps=200, start_spin=0.0,
                 w_progress=10 / np.pi, hold_bonus=0.1, w_torque=0.01,
                 hold_err_deg=2.0, hold_omega=0.005, 
                 target_spin=0.0, I_target=(30.0, 40.0, 50.0), render_mode=None):
        # render_mode is accepted because make_env() passes it; nothing is drawn yet
        if obs_mode not in OBS_MODES:
            raise ValueError(f"obs_mode must be one of {OBS_MODES}, got {obs_mode!r}")
        self.obs_mode = obs_mode
        self.I = np.asarray(I, float)      # principal inertias, kg m^2 (all different -> realistic tumbling)
        self.tau_max = float(tau_max)      # N m per axis: a reaction-wheel-sized torque
        self.dt = float(dt)                # s per step; 180 deg at full torque takes ~45 steps
        self.max_steps = int(max_steps)    # time limit -> truncation, not termination
        self.start_spin = float(start_spin)   # max |omega| per axis at reset, rad/s (0 = start at rest)
        self.target_spin = float(target_spin) # stage 2 (rotating target); unused for now
        self.I_target = np.asarray(I_target, float) # target inertias: all different, so it TUMBLES
                                                    # (spin axis wanders), not just spins steadily
        self.moving = self.target_spin > 0
        
        # The policy outputs a torque per axis in [-1, 1]; step() multiplies by tau_max.
        # (make_env's RescaleAction is then a no-op, since the space is already [-1, 1].)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(3,), dtype=np.float32)

        # Observation = orientation error (4 or 6 numbers) + scaled body angular velocity (3)
        n_att = 6 if obs_mode == "6d" else 4
        n_obs = n_att + 3 + (3 if self.moving else 0)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(n_obs,), dtype=np.float32)

        # state (set properly in reset)
        self.q = att.IDENTITY.copy()         # body -> inertial orientation (Hamilton, scalar first)
        self.omega = np.zeros(3)             # body-frame angular velocity, rad/s
        self.q_target = att.IDENTITY.copy()  # where we want to point
        self.t = 0                           # steps taken this episode
        self.omega_t = np.zeros(3)
        
        
        # reward (see step() for the reasoning)
        self.w_progress = float(w_progress)   # per radian of error removed: a full 180 deg turn is worth 10
        self.hold_bonus = float(hold_bonus)   # per step spent holding on target
        self.w_torque = float(w_torque)       # per step at full torque on one axis (the "fuel" cost)
        self.hold_err = np.radians(hold_err_deg)   # "on target" = error below this...
        self.hold_omega = float(hold_omega)        # ...and turning slower than this, rad/s


    def reset(self, seed=None, options=None):
        super().reset(seed=seed)             # seeds self.np_random (reproducible starts)

        # Uniformly random orientation: a 4D Gaussian is the same in every direction, so after
        # normalising it lands uniformly on the unit sphere of quaternions, i.e. every rotation
        # is equally likely. This includes starts near 180 deg, where "canonical" jumps,
        # which the experiment needs. It also gives a random sign: about half the starts have
        # w < 0, so the raw "quat" policy really sees both q and -q.
        self.q = att.quat_normalize(self.np_random.normal(size=4))

        # Start at rest by default; start_spin > 0 adds a small random tumble to kill
        self.omega = self.np_random.uniform(-self.start_spin, self.start_spin, size=3)

        if self.moving:
            # a moving target can face any way: random orientation like the chaser
            self.q_target = att.quat_normalize(self.np_random.normal(size=4))
            # random spin axis (uniform on the sphere) and a rate between 0 and target_spin
            axis = self.np_random.normal(size=3)
            axis /= np.linalg.norm(axis)
            self.omega_t = axis * self.np_random.uniform(0.0, self.target_spin)
        else:
            self.q_target = att.IDENTITY.copy()
            self.omega_t = np.zeros(3)
        self.t = 0
        self.prev_err = att.attitude_error_angle(self.q_target, self.q)   # AFTER         return self._obs(), {}
        return self._obs(), {}
    
    def _omega_t_in_chaser(self):
        """The target's spin, expressed in the CHASER's body frame.
        omega_t is in the target's frame: R(q_target) turns it into the inertial frame,
        and R(q)^T (the inverse rotation) turns that into the chaser's frame."""
        return att.quat_to_matrix(self.q).T @ att.quat_to_matrix(self.q_target) @ self.omega_t

    def _omega_rel(self):
        """How fast the chaser turns RELATIVE to the target. Zero = turning together.
        This is what has to be ~0 to hold on a moving target (for a static target it is just omega)."""
        return self.omega - self._omega_t_in_chaser()
    def _obs(self):
        # Orientation error: "undo the target, then apply q". Identity [1, 0, 0, 0] = pointing right.
        # Observing the error (not q itself) means "pointed right" looks identical whatever
        # the target is, so a policy trained on one target works for all of them.
        q_err = att.quat_mul(att.quat_conj(self.q_target), self.q)

        if self.obs_mode == "quat":
            a = q_err                              # 4 numbers; q and -q look opposite
        elif self.obs_mode == "canonical":
            a = att.canonical(q_err)               # 4 numbers; sign fixed so w >= 0
        else:  # "6d"
            R = att.quat_to_matrix(q_err)          # 3x3; identical for q and -q (q appears twice)
            a = np.concatenate([R[:, 0], R[:, 1]]) # 6 numbers: where the body x and y axes point.
                                                   # The third column is x cross y, so it adds
                                                   # nothing (Zhou et al. 2019's continuous 6D).

        # omega is in the BODY frame, exactly what a gyro measures, so the policy sees what a real
        # spacecraft would. Scaled to ~1.
        parts = [a, self._omega_rel() / OMEGA_SCALE] 
        if self.moving:
            # the target's own spin, so the policy can anticipate it (not just react)
            parts.append(self._omega_t_in_chaser() / OMEGA_SCALE)
            
        return np.concatenate(parts).astype(np.float32)
    
    def step(self, action):
        a = np.clip(np.asarray(action, float), -1.0, 1.0)  ## Do not trust any algorithm cannot risk breaking the env lol :)
        # For moving targets : torque-free rigid body, the same physics as m06_tumbling.py
        if self.moving:
            self.q_target, self.omega_t = att.step(self.q_target, self.omega_t, self.I_target, self.dt)
            
        self.q, self.omega = att.step(self.q, self.omega, self.I, self.dt, a* self.tau_max)
        self.t +=1
        err = att.attitude_error_angle(self.q_target, self.q) 
        
        ## holding 
        holding = err < self.hold_err and np.linalg.norm(self._omega_rel()) < self.hold_omega
        
        progress = self.prev_err - err
        self.prev_err = err
        
        reward = (self.w_progress * progress
                  + self.hold_bonus * float(holding)
                  - self.w_torque * float(np.abs(a).sum()))
        
        terminated = False
        truncated = self.t >= self.max_steps

        info = {
            "success": bool(holding),          # the evaluator reads this on the LAST step:
                                               # "still holding when time ran out"
            "err_deg": float(np.degrees(err)),
            "costs": {"off_target": float(not holding)},   # evaluator -> fraction of steps NOT held
        }
        return self._obs(), float(reward), terminated, truncated, info
