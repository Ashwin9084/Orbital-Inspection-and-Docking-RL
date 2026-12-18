"""Clohessy-Wiltshire (CW) relative dynamics for close-proximity spacecraft operations.

Frame: LVLH (Hill) frame centred on the target (chief), on a circular orbit.
    x  radial       (away from Earth)
    y  along-track  (direction of orbital motion)
    z  cross-track  (along the orbit's angular momentum)

State  s = [x, y, z, vx, vy, vz]   in m and m/s
Input  u = [ax, ay, az]            thrust acceleration in m/s^2 (thrust / mass)

Linearised equations of motion (valid when separation << orbit radius):
    x'' =  3 n^2 x + 2 n y' + ax
    y'' = -2 n x'             + ay
    z'' = -n^2 z              + az
with n = sqrt(mu / a^3) the target's mean motion.

Also provided: exact nonlinear two-body propagation of both spacecraft, used to
check how good the linearisation is.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm

MU_EARTH = 3.986004418e14  # m^3/s^2
R_EARTH = 6378137.0  # m, equatorial radius


# ---------------------------------------------------------------- basics
def mean_motion(altitude_m: float) -> float:
    """Mean motion n [rad/s] of a circular orbit at the given altitude."""
    a = R_EARTH + altitude_m
    return float(np.sqrt(MU_EARTH / a**3))


def orbital_period(n: float) -> float:
    return 2 * np.pi / n


def cw_matrices(n: float) -> tuple[np.ndarray, np.ndarray]:
    """Continuous-time A (6x6) and B (6x3) with s' = A s + B u."""
    A = np.zeros((6, 6))
    A[0:3, 3:6] = np.eye(3)
    A[3, 0] = 3 * n**2
    A[3, 4] = 2 * n
    A[4, 3] = -2 * n
    A[5, 2] = -(n**2)
    B = np.vstack([np.zeros((3, 3)), np.eye(3)])
    return A, B


def cw_stm(n: float, t: float) -> np.ndarray:
    """Closed-form state transition matrix Phi(t): s(t) = Phi(t) s(0) when u = 0."""
    s, c = np.sin(n * t), np.cos(n * t)
    nt = n * t
    return np.array(
        [
            [4 - 3 * c, 0, 0, s / n, 2 * (1 - c) / n, 0],
            [6 * (s - nt), 1, 0, -2 * (1 - c) / n, (4 * s - 3 * nt) / n, 0],
            [0, 0, c, 0, 0, s / n],
            [3 * n * s, 0, 0, c, 2 * s, 0],
            [-6 * n * (1 - c), 0, 0, -2 * s, 4 * c - 3, 0],
            [0, 0, -n * s, 0, 0, c],
        ]
    )


def discretize(n: float, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Exact zero-order-hold discretisation: s[k+1] = Ad s[k] + Bd u[k].

    u is held constant over each step of length dt. Uses the matrix exponential
    of the augmented matrix [[A, B], [0, 0]], which gives Ad and Bd in one go.
    """
    A, B = cw_matrices(n)
    M = np.zeros((9, 9))
    M[:6, :6] = A
    M[:6, 6:] = B
    E = expm(M * dt)
    return E[:6, :6], E[:6, 6:]


class CWDynamics:
    """Discrete-time CW model with fixed step dt. The object an env or controller uses."""

    def __init__(self, altitude_m: float = 400e3, dt: float = 1.0, n: float | None = None):
        """n overrides the orbital rate. n = 0 is 'lab mode': no orbital effects, a free-floating
        double integrator, like an air-bearing floating platform on a flat floor."""
        self.altitude_m = altitude_m
        self.n = mean_motion(altitude_m) if n is None else float(n)
        self.dt = dt
        self.Ad, self.Bd = discretize(self.n, dt)
        self.A, self.B = cw_matrices(self.n)

    def step(self, state: np.ndarray, u: np.ndarray) -> np.ndarray:
        return self.Ad @ state + self.Bd @ u

    def rollout(self, state: np.ndarray, controls: np.ndarray) -> np.ndarray:
        """Apply a sequence of controls (T, 3). Returns states (T + 1, 6)."""
        out = [np.asarray(state, dtype=float)]
        for u in controls:
            out.append(self.step(out[-1], u))
        return np.array(out)

    def drift(self, state: np.ndarray, n_steps: int) -> np.ndarray:
        return self.rollout(state, np.zeros((n_steps, 3)))


def delta_v(controls: np.ndarray, dt: float) -> float:
    """Total delta-v [m/s] = sum over steps of |u| * dt (the fuel proxy)."""
    return float(np.linalg.norm(controls, axis=-1).sum() * dt)


# ----------------------------------------------------- nonlinear truth model
def _lvlh_basis(r: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, float]:
    """Rotation C (rows = LVLH axes in ECI) and the frame's angular rate."""
    h = np.cross(r, v)
    x_hat = r / np.linalg.norm(r)
    z_hat = h / np.linalg.norm(h)
    y_hat = np.cross(z_hat, x_hat)
    C = np.vstack([x_hat, y_hat, z_hat])
    omega = np.linalg.norm(h) / np.dot(r, r)
    return C, omega


def chief_circular_state(altitude_m: float) -> np.ndarray:
    """ECI position and velocity [r, v] of a target on a circular equatorial orbit."""
    a = R_EARTH + altitude_m
    return np.array([a, 0, 0, 0, np.sqrt(MU_EARTH / a), 0])


def lvlh_to_eci(chief: np.ndarray, rel: np.ndarray) -> np.ndarray:
    """Relative LVLH state of the chaser -> its absolute ECI state."""
    r_c, v_c = chief[:3], chief[3:]
    C, w = _lvlh_basis(r_c, v_c)
    rho, rho_dot = rel[:3], rel[3:]
    omega = np.array([0.0, 0.0, w])
    r_d = r_c + C.T @ rho
    v_d = v_c + C.T @ (rho_dot + np.cross(omega, rho))
    return np.concatenate([r_d, v_d])


def eci_to_lvlh(chief: np.ndarray, deputy: np.ndarray) -> np.ndarray:
    """Absolute ECI states of target and chaser -> relative LVLH state."""
    r_c, v_c = chief[:3], chief[3:]
    C, w = _lvlh_basis(r_c, v_c)
    omega = np.array([0.0, 0.0, w])
    rho = C @ (deputy[:3] - r_c)
    rho_dot = C @ (deputy[3:] - v_c) - np.cross(omega, rho)
    return np.concatenate([rho, rho_dot])


def nonlinear_relative_trajectory(
    rel0: np.ndarray, altitude_m: float, t_eval: np.ndarray, u_lvlh=None
) -> np.ndarray:
    """Propagate target and chaser with full two-body gravity; return LVLH states.

    u_lvlh: optional function t -> thrust acceleration (3,) in the LVLH frame,
    applied to the chaser only.
    """
    chief0 = chief_circular_state(altitude_m)
    deputy0 = lvlh_to_eci(chief0, rel0)

    def rhs(t, y):
        r_c, v_c, r_d, v_d = y[0:3], y[3:6], y[6:9], y[9:12]
        a_c = -MU_EARTH * r_c / np.linalg.norm(r_c) ** 3
        a_d = -MU_EARTH * r_d / np.linalg.norm(r_d) ** 3
        if u_lvlh is not None:
            C, _ = _lvlh_basis(r_c, v_c)
            a_d = a_d + C.T @ np.asarray(u_lvlh(t))
        return np.concatenate([v_c, a_c, v_d, a_d])

    sol = solve_ivp(
        rhs,
        (t_eval[0], t_eval[-1]),
        np.concatenate([chief0, deputy0]),
        t_eval=t_eval,
        method="DOP853",
        rtol=1e-12,
        atol=1e-9,
        max_step=10.0 if u_lvlh is not None else np.inf,
    )
    Y = sol.y.T
    return np.array([eci_to_lvlh(y[:6], y[6:]) for y in Y])
