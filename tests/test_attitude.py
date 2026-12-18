import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from rl_docking import attitude as att

rng = np.random.default_rng(0)


def random_quat():
    return att.quat_normalize(rng.normal(size=4))


def to_scipy(q):  # scipy is scalar LAST
    return Rotation.from_quat([q[1], q[2], q[3], q[0]])


# ---------------------------------------------------------------- algebra and conventions
def test_rotate_90_deg_about_z_sends_x_to_y():
    q = att.quat_from_axis_angle([0, 0, 1], np.pi / 2)
    assert np.allclose(att.quat_rotate(q, [1, 0, 0]), [0, 1, 0])


@pytest.mark.parametrize("_", range(5))
def test_matches_scipy(_):
    q, v = random_quat(), rng.normal(size=3)
    assert np.allclose(att.quat_rotate(q, v), to_scipy(q).apply(v))
    assert np.allclose(att.quat_to_matrix(q), to_scipy(q).as_matrix())


@pytest.mark.parametrize("_", range(5))
def test_product_composes_rotations(_):
    p, q, v = random_quat(), random_quat(), rng.normal(size=3)
    # p (x) q: first rotate by q, then by p
    assert np.allclose(att.quat_rotate(att.quat_mul(p, q), v), att.quat_rotate(p, att.quat_rotate(q, v)))
    assert np.allclose(att.quat_to_matrix(att.quat_mul(p, q)), att.quat_to_matrix(p) @ att.quat_to_matrix(q))


def test_conjugate_is_inverse():
    q = random_quat()
    assert np.allclose(att.quat_mul(q, att.quat_conj(q)), att.IDENTITY)


@pytest.mark.parametrize("_", range(5))
def test_matrix_round_trip(_):
    q = random_quat()
    R = att.quat_to_matrix(q)
    assert np.allclose(R @ R.T, np.eye(3)) and np.isclose(np.linalg.det(R), 1.0)
    assert np.allclose(att.matrix_to_quat(R), att.canonical(q))


def test_q_and_minus_q_are_the_same_orientation():
    q, v = random_quat(), rng.normal(size=3)
    assert np.allclose(att.quat_rotate(q, v), att.quat_rotate(-q, v))
    assert np.allclose(att.quat_to_matrix(q), att.quat_to_matrix(-q))
    assert att.attitude_error_angle(q, -q) < 1e-9
    assert np.allclose(att.canonical(q), att.canonical(-q))


def test_full_turn_flips_the_sign_of_q():
    """360 deg brings the body back, but the quaternion to -q; 720 deg brings it back to q."""
    axis = [0.3, -0.5, 0.8]
    assert np.allclose(att.quat_from_axis_angle(axis, 2 * np.pi), -att.IDENTITY)
    assert np.allclose(att.quat_from_axis_angle(axis, 4 * np.pi), att.IDENTITY)


def test_exp_log_round_trip_and_error_angle():
    rv = np.array([0.4, -1.1, 0.7])                         # |rv| < pi
    assert np.allclose(att.quat_log(att.quat_exp(rv)), rv)
    q0 = random_quat()
    q1 = att.quat_mul(q0, att.quat_exp(rv))                 # rotate q0 by rv in its body frame
    assert np.allclose(att.attitude_error(q0, q1), rv)
    assert np.isclose(att.attitude_error_angle(q0, q1), np.linalg.norm(rv))


def test_error_angle_is_the_shortest_way_round():
    q0 = att.IDENTITY
    q1 = att.quat_from_axis_angle([0, 0, 1], np.radians(350))
    assert np.isclose(np.degrees(att.attitude_error_angle(q0, q1)), 10.0)


# ---------------------------------------------------------------- kinematics and dynamics
def test_constant_spin_turns_by_omega_t():
    q = att.IDENTITY
    for _ in range(100):
        q = att.quat_integrate(q, np.array([0, 0, 0.1]), 0.1)  # 0.1 rad/s for 10 s = 1 rad
    assert np.allclose(q, att.quat_from_axis_angle([0, 0, 1], 1.0))


def test_omega_is_in_the_body_frame():
    """Tilt the body 90 deg about x, then spin about body z: inertial axis of the spin is -y."""
    q0 = att.quat_from_axis_angle([1, 0, 0], np.pi / 2)
    q1 = att.quat_integrate(q0, np.array([0, 0, 0.3]), 1.0)
    rv_inertial = att.quat_log(att.quat_mul(q1, att.quat_conj(q0)))
    assert np.allclose(rv_inertial, [0, -0.3, 0])


def test_torque_free_conserves_momentum_and_energy():
    I = np.array([10.0, 20.0, 30.0])
    q0, w0 = random_quat(), np.array([0.2, -0.1, 0.3])
    qs, ws = att.propagate(q0, w0, I, dt=0.05, n_steps=4000)   # 200 s, several tumbles
    H = np.array([att.angular_momentum_inertial(q, w, I) for q, w in zip(qs, ws)])
    T = np.array([att.rotational_energy(w, I) for w in ws])
    assert np.max(np.linalg.norm(H - H[0], axis=1)) / np.linalg.norm(H[0]) < 1e-6
    assert np.max(np.abs(T - T[0])) / T[0] < 1e-6
    assert np.allclose(np.linalg.norm(qs, axis=1), 1.0)


def test_symmetric_body_spin_is_steady():
    I = np.array([5.0, 5.0, 5.0])
    w0 = np.array([0.1, 0.2, -0.3])
    _, ws = att.propagate(att.IDENTITY, w0, I, 0.1, 500)
    assert np.allclose(ws, w0)


def test_torque_spins_up_as_expected():
    I = np.array([2.0, 2.0, 2.0])
    _, ws = att.propagate(att.IDENTITY, np.zeros(3), I, 0.1, 100, torque=np.array([0, 0, 0.4]))
    assert np.allclose(ws[-1], [0, 0, 0.4 / 2.0 * 10.0])     # omega = torque / I * t


def test_intermediate_axis_flips_the_others_do_not():
    I = np.array([1.0, 2.0, 3.0])                           # y is the middle axis
    tiny = 1e-3
    for axis, should_flip in [(0, False), (1, True), (2, False)]:
        w0 = np.full(3, tiny)
        w0[axis] = 1.0
        _, ws = att.propagate(att.IDENTITY, w0, I, 0.01, 6000)  # 60 s
        flipped = ws[:, axis].min() < 0
        assert flipped == should_flip, (axis, ws[:, axis].min())
