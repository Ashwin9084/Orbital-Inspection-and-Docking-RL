"""Classical controllers for the 6-DoF docking env (Docking6DoF-v0), the bar PPO has to meet.

Each controller is split like a real GNC stack: translation and attitude are controlled separately.
  attitude:     the pointing PD (pointing_baseline.pd_action) on the env's attitude error + relative spin
  translation:  either
    LQR             the m05 LQR on the CW equations (1 s steps), aiming the chaser's PORT at a point 5 cm
                    INSIDE the target's port face. (A regulator aimed exactly at the face creeps up and
                    stops on it without ever making contact; real docking also needs a small closing
                    speed to engage the latches.) It knows nothing about the approach rules, as in m05.
    glide tracker   fly at 80 % of the glide-slope speed along the port axis and pull onto the axis:
                    a simple guidance law that obeys the rules by design (the counterpart of m05's MPC).
Both read the relative state from the observation (the same numbers the agents see, so sensor noise in
the stress test hits them too; without noise it equals the true state) and return env actions in [-1, 1].
Only the target's own attitude (goal frame -> LVLH, for the CW model) is taken as known.
Forces are computed in the goal / LVLH frame and rotated into the chaser's body frame, where the
thrusters are.
"""

from __future__ import annotations

import numpy as np

from rl_docking import attitude as att
from rl_docking.controllers import LQRController, bryson
from rl_docking.cw_dynamics import CWDynamics
from rl_docking.pointing_baseline import pd_action


def _attitude(obs):
    # obs[10:14] = canonical attitude error, obs[14:17] = relative spin / OMEGA_SCALE: the same layout
    # pd_action reads from the pointing env
    return pd_action(obs[10:17], "canonical")


def _sensed(env, obs):
    """Relative port position and velocity (goal frame) as the observation reports them."""
    return obs[0:3] * env.pos_scale, obs[3:6] * env.vel_scale


def _goal_to_body(obs, vec_goal):
    """A goal-frame vector in the chaser's body frame. obs[10:14] is the attitude error q_err, and
    R_chaser^T R_goal = R(q_err)^T (checked numerically), so the rotation comes from the observation."""
    return att.quat_to_matrix(obs[10:14]).T @ vec_goal


def make_lqr(env, max_pos=10.0, max_vel=0.1, max_u=0.01, aim_inside=0.05):
    """LQR + PD. Bryson weights as in m05 (balanced = 10 m, 0.1 m/s, 0.01 m/s^2)."""
    base = env.unwrapped
    dyn = CWDynamics(dt=base.dt)
    K = LQRController(dyn, *bryson(max_pos, max_vel, max_u)).K

    def act(obs):
        r_g, v_g = _sensed(base, obs)
        # CW lives in LVLH: turn the goal-frame state into LVLH, then the LVLH command into the body
        G = att.quat_to_matrix(base._goal_quat())
        err = r_g - np.array([aim_inside, 0.0, 0.0])           # setpoint: aim_inside behind the face
        u_lvlh = -K @ np.concatenate([G @ err, G @ v_g])
        u_body = _goal_to_body(obs, G.T @ u_lvlh)
        force = np.clip(u_body / base.u_max, -1.0, 1.0)
        return np.concatenate([force, _attitude(obs)]).astype(np.float32)

    return act


def make_glide_tracker(env, fraction=0.8, k_lat=0.02, gain=50.0):
    """Glide-slope tracker + PD: speed target = fraction x (v0 + c x distance along the axis)."""
    base = env.unwrapped

    def act(obs):
        r_g, v_g = _sensed(base, obs)
        along = max(-r_g[0], 0.0)
        v_des = np.array([fraction * (base.glide_v0 + base.glide_c * along), -k_lat * r_g[1], -k_lat * r_g[2]])
        a_goal = gain * (v_des - v_g) * base.u_max         # a P-controller on velocity, in m/s^2
        force = np.clip(_goal_to_body(obs, a_goal) / base.u_max, -1.0, 1.0)
        return np.concatenate([force, _attitude(obs)]).astype(np.float32)

    return act
