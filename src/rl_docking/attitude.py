"""Rigid-body attitude: quaternions, kinematics and torque-free (or torqued) rotation.

Convention (Hamilton, scalar first), the one used by scipy, Eigen, ROS and Sola:
    q = [w, x, y, z] = [cos(theta/2), sin(theta/2) * axis]
    q is the BODY -> INERTIAL rotation: v_inertial = q (x) [0, v_body] (x) q*
    p (x) q means "first rotate by q, then by p" (when both are body -> inertial of the next frame)
    omega is the angular velocity in the BODY frame (what a gyro measures), rad/s.
(JPL / Shuster quaternions are scalar last and multiply in the opposite order. Mixing the two is
the classic attitude bug.)

q and -q are the same orientation: v -> q v q* has q twice, so the two minus signs cancel.
Anything that compares or learns from quaternions must handle this (see `canonical`, `attitude_error`).

Dynamics (Euler's equations, principal or full inertia matrix I in the body frame):
    I omega' = torque - omega x (I omega)
    q'       = 1/2 q (x) [0, omega]
Torque-free: the angular momentum in the inertial frame, H = R(q) I omega, and the rotational
energy T = 1/2 omega . I omega stay constant. A spin about the axis of middle inertia is unstable
(intermediate axis theorem, Dzhanibekov effect); spins about the largest and smallest are stable.
"""

from __future__ import annotations

import numpy as np

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


# ---------------------------------------------------------------- quaternion algebra
def quat_mul(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Hamilton product p (x) q."""
    pw, px, py, pz = p
    qw, qx, qy, qz = q
    return np.array([
        pw * qw - px * qx - py * qy - pz * qz,
        pw * qx + px * qw + py * qz - pz * qy,
        pw * qy - px * qz + py * qw + pz * qx,
        pw * qz + px * qy - py * qx + pz * qw,
    ])


def quat_conj(q: np.ndarray) -> np.ndarray:
    """Conjugate = inverse for a unit quaternion (the opposite rotation)."""
    return np.array([q[0], -q[1], -q[2], -q[3]])


def quat_normalize(q: np.ndarray) -> np.ndarray:
    return q / np.linalg.norm(q)


def canonical(q: np.ndarray) -> np.ndarray:
    """Pick the one of q, -q with w >= 0 (a unique sign, e.g. for RL observations)."""
    return -q if q[0] < 0 else q


def quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate vector v by q: q (x) [0, v] (x) q*  (body -> inertial)."""
    return quat_mul(quat_mul(q, np.concatenate([[0.0], v])), quat_conj(q))[1:]


def quat_from_axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    return np.concatenate([[np.cos(angle / 2)], np.sin(angle / 2) * axis])


def quat_exp(rotvec: np.ndarray) -> np.ndarray:
    """Quaternion of a rotation vector (axis * angle). Exact, and safe for tiny angles."""
    angle = np.linalg.norm(rotvec)
    if angle < 1e-12:
        return quat_normalize(np.concatenate([[1.0], 0.5 * rotvec]))
    return quat_from_axis_angle(rotvec / angle, angle)


def quat_log(q: np.ndarray) -> np.ndarray:
    """Rotation vector (axis * angle, angle in [0, pi]) of q; q and -q give the same answer."""
    q = canonical(q)
    s = np.linalg.norm(q[1:])
    if s < 1e-12:
        return 2.0 * q[1:]
    return 2.0 * np.arctan2(s, q[0]) * q[1:] / s


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    """Rotation matrix R with R v_body = v_inertial (same as quat_rotate)."""
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def matrix_to_quat(R: np.ndarray) -> np.ndarray:
    """Inverse of quat_to_matrix (Shepperd's method: divides by the largest component). w >= 0."""
    tr = np.trace(R)
    d = np.array([tr, R[0, 0], R[1, 1], R[2, 2]])
    k = int(np.argmax(d))
    if k == 0:
        w = 0.5 * np.sqrt(1 + tr)
        q = [w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w)]
    elif k == 1:
        x = 0.5 * np.sqrt(1 + 2 * R[0, 0] - tr)
        q = [(R[2, 1] - R[1, 2]) / (4 * x), x, (R[0, 1] + R[1, 0]) / (4 * x), (R[0, 2] + R[2, 0]) / (4 * x)]
    elif k == 2:
        y = 0.5 * np.sqrt(1 + 2 * R[1, 1] - tr)
        q = [(R[0, 2] - R[2, 0]) / (4 * y), (R[0, 1] + R[1, 0]) / (4 * y), y, (R[1, 2] + R[2, 1]) / (4 * y)]
    else:
        z = 0.5 * np.sqrt(1 + 2 * R[2, 2] - tr)
        q = [(R[1, 0] - R[0, 1]) / (4 * z), (R[0, 2] + R[2, 0]) / (4 * z), (R[1, 2] + R[2, 1]) / (4 * z), z]
    return canonical(quat_normalize(np.array(q)))


def attitude_error(q_target: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Rotation vector (body frame of the target attitude) taking q_target to q.

    q_err = q_target* (x) q. Its angle |result| in [0, pi] is the shortest rotation between the two
    attitudes, and it is the same for q and -q (quat_log picks the w >= 0 sign).
    """
    return quat_log(quat_mul(quat_conj(q_target), q))


def attitude_error_angle(q_target: np.ndarray, q: np.ndarray) -> float:
    """Shortest angle [rad] between two attitudes, in [0, pi]."""
    return float(np.linalg.norm(attitude_error(q_target, q)))


# ---------------------------------------------------------------- kinematics and dynamics
def quat_derivative(q: np.ndarray, omega: np.ndarray) -> np.ndarray:
    """q' = 1/2 q (x) [0, omega], omega in the body frame."""
    return 0.5 * quat_mul(q, np.concatenate([[0.0], omega]))


def quat_integrate(q: np.ndarray, omega: np.ndarray, dt: float) -> np.ndarray:
    """Exact step for an omega that is constant over dt: q (x) exp(omega dt)."""
    return quat_normalize(quat_mul(q, quat_exp(np.asarray(omega) * dt)))


def euler_omega_dot(omega: np.ndarray, I: np.ndarray, torque: np.ndarray | None = None) -> np.ndarray:
    """Euler's equations: omega' = I^-1 (torque - omega x I omega)."""
    I = np.diag(I) if np.ndim(I) == 1 else np.asarray(I)
    tau = np.zeros(3) if torque is None else np.asarray(torque)
    return np.linalg.solve(I, tau - np.cross(omega, I @ omega))


def step(q: np.ndarray, omega: np.ndarray, I, dt: float, torque=None):
    """One RK4 step of (q, omega); the quaternion is renormalised afterwards.

    torque is in the body frame and held constant over the step. Returns (q, omega).
    """
    def f(qq, ww):
        return quat_derivative(qq, ww), euler_omega_dot(ww, I, torque)

    k1q, k1w = f(q, omega)
    k2q, k2w = f(q + 0.5 * dt * k1q, omega + 0.5 * dt * k1w)
    k3q, k3w = f(q + 0.5 * dt * k2q, omega + 0.5 * dt * k2w)
    k4q, k4w = f(q + dt * k3q, omega + dt * k3w)
    q_new = q + dt / 6 * (k1q + 2 * k2q + 2 * k3q + k4q)
    w_new = omega + dt / 6 * (k1w + 2 * k2w + 2 * k3w + k4w)
    return quat_normalize(q_new), w_new


def propagate(q0, omega0, I, dt: float, n_steps: int, torque=None):
    """Integrate n_steps of `step`. Returns arrays q (n+1, 4) and omega (n+1, 3)."""
    qs = np.empty((n_steps + 1, 4))
    ws = np.empty((n_steps + 1, 3))
    qs[0], ws[0] = quat_normalize(np.asarray(q0, float)), np.asarray(omega0, float)
    for k in range(n_steps):
        qs[k + 1], ws[k + 1] = step(qs[k], ws[k], I, dt, torque)
    return qs, ws


def angular_momentum_inertial(q: np.ndarray, omega: np.ndarray, I) -> np.ndarray:
    """H = R(q) I omega, constant without torque."""
    I = np.diag(I) if np.ndim(I) == 1 else np.asarray(I)
    return quat_to_matrix(q) @ (I @ omega)


def rotational_energy(omega: np.ndarray, I) -> float:
    """T = 1/2 omega . I omega, constant without torque."""
    I = np.diag(I) if np.ndim(I) == 1 else np.asarray(I)
    return float(0.5 * omega @ I @ omega)
