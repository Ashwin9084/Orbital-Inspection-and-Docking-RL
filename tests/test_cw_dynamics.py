import numpy as np
import pytest
from scipy.linalg import expm

from rl_docking.cw_dynamics import (
    CWDynamics,
    chief_circular_state,
    cw_matrices,
    cw_stm,
    delta_v,
    discretize,
    eci_to_lvlh,
    lvlh_to_eci,
    mean_motion,
    nonlinear_relative_trajectory,
    orbital_period,
)

ALT = 400e3
N = mean_motion(ALT)
T = orbital_period(N)


def test_iss_like_orbit_period():
    assert 92 * 60 < T < 93 * 60  # ~92.5 min at 400 km


@pytest.mark.parametrize("t", [1.0, 60.0, 1000.0, T])
def test_closed_form_stm_matches_matrix_exponential(t):
    A, _ = cw_matrices(N)
    np.testing.assert_allclose(cw_stm(N, t), expm(A * t), atol=1e-9, rtol=1e-9)


def test_zoh_discretisation_matches_fine_integration():
    dt = 10.0
    Ad, Bd = discretize(N, dt)
    s0 = np.array([50.0, -100.0, 5.0, 0.1, -0.05, 0.02])
    u = np.array([1e-3, -2e-3, 5e-4])
    A, B = cw_matrices(N)
    s, h = s0.copy(), dt / 10000  # Euler with a tiny step as reference
    for _ in range(10000):
        s = s + h * (A @ s + B @ u)
    np.testing.assert_allclose(Ad @ s0 + Bd @ u, s, atol=1e-5)


def test_along_track_offset_is_an_equilibrium():
    dyn = CWDynamics(ALT, dt=10.0)
    traj = dyn.drift(np.array([0, -200.0, 0, 0, 0, 0]), int(T / 10))
    np.testing.assert_allclose(traj, np.tile(traj[0], (len(traj), 1)), atol=1e-9)


def test_radial_offset_drifts_minus_12pi_x0_per_orbit():
    x0 = 10.0
    s = cw_stm(N, T) @ np.array([x0, 0, 0, 0, 0, 0])
    assert s[1] == pytest.approx(-12 * np.pi * x0, rel=1e-9)
    assert s[0] == pytest.approx(x0, abs=1e-9)


def test_vy_equals_minus_2n_x_gives_closed_ellipse():
    s0 = np.array([0, 0, 0, 0.1, 0, 0])  # radial kick at the origin
    s0b = np.array([20.0, 0, 0, 0, -2 * N * 20.0, 0])  # 2:1 ellipse
    for s in (s0b,):
        np.testing.assert_allclose(cw_stm(N, T) @ s, s, atol=1e-8)
    # a pure radial kick returns to the start after one orbit too
    np.testing.assert_allclose(cw_stm(N, T) @ s0, s0, atol=1e-8)


def test_frame_round_trip():
    chief = chief_circular_state(ALT)
    rel = np.array([12.0, -340.0, 7.0, 0.03, -0.2, 0.01])
    np.testing.assert_allclose(eci_to_lvlh(chief, lvlh_to_eci(chief, rel)), rel, atol=1e-8)


def test_cw_matches_nonlinear_two_body_at_close_range():
    """The 'done when' check: linear CW vs full two-body gravity, 100 m, one orbit."""
    rel0 = np.array([20.0, -100.0, 10.0, 0.0, -2 * N * 20.0, 0.01])
    t = np.linspace(0, T, 200)
    truth = nonlinear_relative_trajectory(rel0, ALT, t)
    cw = np.array([cw_stm(N, ti) @ rel0 for ti in t])
    pos_err = np.linalg.norm(truth[:, :3] - cw[:, :3], axis=1).max()
    assert pos_err < 0.05  # metres, after a full orbit at ~100 m range


def test_thrust_in_nonlinear_model_matches_cw():
    dt, steps = 10.0, 30
    dyn = CWDynamics(ALT, dt)
    rel0 = np.array([0, -50.0, 0, 0, 0, 0])
    u = np.array([0, 0.01, 0])  # push along-track for 300 s
    cw = dyn.rollout(rel0, np.tile(u, (steps, 1)))
    t = np.arange(steps + 1) * dt
    truth = nonlinear_relative_trajectory(rel0, ALT, t, u_lvlh=lambda _t: u)
    assert np.linalg.norm(truth[-1, :3] - cw[-1, :3]) < 0.05


def test_delta_v():
    assert delta_v(np.array([[3.0, 4.0, 0.0], [0, 0, 1.0]]), dt=2.0) == pytest.approx(12.0)


def test_lab_mode_is_a_double_integrator():
    dyn = CWDynamics(dt=2.0, n=0.0)
    s = dyn.step(np.array([1.0, 2.0, 3.0, 0.1, 0.2, 0.3]), np.array([0.5, 0.0, -0.5]))
    # x + v dt + a dt^2 / 2 and v + a dt, with no coupling between axes
    np.testing.assert_allclose(s, [1.0 + 0.2 + 1.0, 2.4, 3.6 - 1.0, 1.1, 0.2, -0.7], atol=1e-12)
