"""Classical baseline for Pointing-v0: a PD (proportional-derivative) attitude controller.

    torque = -kp * (error rotation vector) - kd * omega       (then clipped to [-1, 1])

kp acts like a spring pulling the body back towards the target; kd like a damper that brakes
the spin so it does not overshoot. It reads the same observation as the policy, so it can be
evaluated with rl_docking.evaluate exactly like a trained agent. Gains tuned by a small sweep:
holds ~160 of 200 steps, first hold around step 40.
"""

import numpy as np

from rl_docking import attitude as att
from rl_docking.pointing_env import OMEGA_SCALE


def obs_to_error_quat(obs, obs_mode):
    """Recover the error quaternion from any observation mode."""
    if obs_mode in ("quat", "canonical"):
        return att.quat_normalize(np.asarray(obs[:4], float))
    c1, c2 = np.asarray(obs[0:3], float), np.asarray(obs[3:6], float)   # "6d": two matrix columns
    R = np.column_stack([c1, c2, np.cross(c1, c2)])
    return att.matrix_to_quat(R)


def pd_action(obs, obs_mode="canonical", kp=4.0, kd=40.0):
    n = 6 if obs_mode == "6d" else 4
    rotvec = att.quat_log(obs_to_error_quat(obs, obs_mode))   # axis * angle, sign-safe
    omega = np.asarray(obs[n:n + 3], float) * OMEGA_SCALE    # back to rad/s
    return np.clip(-(kp * rotvec + kd * omega), -1.0, 1.0)
