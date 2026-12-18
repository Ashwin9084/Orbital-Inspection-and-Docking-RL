"""The MuJoCo 6-DoF model must agree with the two tested references: cw_dynamics (translation) and
attitude (rotation, integrated in inertial space)."""

import numpy as np
import pytest

from rl_docking import attitude as att
from rl_docking.cw_dynamics import cw_stm, discretize
from rl_docking.mj_docking import LVLHDocking

Z = np.array([0.0, 0.0, 1.0])


def lvlh_to_inertial(sim, q_lvlh, t):
    """LVLH has turned by n t about z since t = 0 (taking LVLH = inertial at t = 0)."""
    return att.quat_mul(att.quat_from_axis_angle(Z, sim.n * t), q_lvlh)


def run(sim, seconds, force=(0, 0, 0), torque=(0, 0, 0)):
    for _ in range(int(round(seconds / sim.dt))):
        sim.step(force, torque)


def test_free_drift_matches_cw():
    sim = LVLHDocking()
    s0 = np.array([5.0, -30.0, 2.0, 0.01, 0.02, -0.005])
    sim.set_state(s0[:3], s0[3:], att.IDENTITY, np.zeros(3), inertial=False)
    run(sim, 600)
    s_ref = cw_stm(sim.n, 600.0) @ s0
    assert np.allclose(sim.pos, s_ref[:3], atol=1e-6) and np.allclose(sim.vel, s_ref[3:], atol=1e-8)


def test_body_force_matches_cw_with_thrust():
    """Chaser held LVLH-fixed (body axes = LVLH axes; a spin about the principal z axis is steady),
    a body-frame force is then a constant LVLH acceleration: compare with the exact discretisation."""
    sim = LVLHDocking()
    s0 = np.array([0.0, -20.0, 0.0, 0.0, 0.0, 0.0])
    sim.set_state(s0[:3], s0[3:], att.IDENTITY, np.zeros(3), inertial=False)
    f = np.array([0.3, 0.5, -0.2])                       # N on 100 kg
    run(sim, 100, force=f)
    Ad, Bd = discretize(sim.n, 100.0)
    s_ref = Ad @ s0 + Bd @ (f / sim.chaser_mass)
    assert np.allclose(sim.pos, s_ref[:3], atol=1e-6)
    assert np.allclose(sim.omega_c, 0.0, atol=1e-12) and np.allclose(sim.q_c, att.IDENTITY, atol=1e-9)


@pytest.mark.parametrize("which", ["chaser", "target"])
def test_inertially_still_body_turns_backwards_in_lvlh(which):
    """No rotation in inertial space -> it appears to turn at -n about z in LVLH (once per orbit)."""
    sim = LVLHDocking()
    q0 = att.quat_from_axis_angle([1, 2, 3], 0.8)
    sim.set_state([0, -20, 0], [0, 0, 0], q0 if which == "chaser" else att.IDENTITY, np.zeros(3),
                  q_t=q0 if which == "target" else att.IDENTITY, omega_t=np.zeros(3), inertial=True)
    run(sim, 600)
    q = sim.q_c if which == "chaser" else sim.q_t
    expect = att.quat_mul(att.quat_from_axis_angle(Z, -sim.n * 600), q0)
    assert att.attitude_error_angle(expect, q) < 1e-6


def test_tumbling_target_matches_inertial_euler():
    sim = LVLHDocking()
    q0 = att.quat_from_axis_angle([0.3, -1, 0.5], 1.2)
    w0 = np.array([0.03, -0.05, 0.02])                  # inertial, target body frame
    sim.set_state([0, -20, 0], [0, 0, 0], att.IDENTITY, np.zeros(3), q_t=q0, omega_t=w0, inertial=True)
    T = 600
    run(sim, T)
    qs, ws = att.propagate(q0, w0, sim.target_I, 0.05, int(T / 0.05))
    q_inertial = lvlh_to_inertial(sim, sim.q_t, T)
    assert att.attitude_error_angle(qs[-1], q_inertial) < 1e-5
    assert np.allclose(sim.omega_t_inertial, ws[-1], atol=1e-7)


def test_torque_matches_inertial_euler():
    sim = LVLHDocking()
    q0 = att.quat_from_axis_angle([1, 0, 1], 0.4)
    tau = np.array([0.05, -0.02, 0.08])
    sim.set_state([0, -20, 0], [0, 0, 0], q0, np.zeros(3), inertial=True)
    run(sim, 60, torque=tau)
    qs, ws = att.propagate(q0, np.zeros(3), sim.chaser_I, 0.01, 6000, torque=tau)
    # one RK4 step per second while spinning up to ~0.5 rad/s: ~3e-6 rad (0.0002 deg) after 60 s
    assert att.attitude_error_angle(qs[-1], lvlh_to_inertial(sim, sim.q_c, 60)) < 1e-5
    assert np.allclose(sim.omega_c_inertial, ws[-1], atol=1e-8)


def test_angular_momentum_conserved_in_inertial_space():
    sim = LVLHDocking()
    q0, w0 = att.quat_from_axis_angle([1, 1, 0], 0.5), np.array([0.02, 0.06, -0.01])
    sim.set_state([0, -20, 0], [0, 0, 0], q0, w0, inertial=True)
    H0 = att.angular_momentum_inertial(q0, w0, sim.chaser_I)
    run(sim, 300)
    H = att.angular_momentum_inertial(lvlh_to_inertial(sim, sim.q_c, 300), sim.omega_c_inertial, sim.chaser_I)
    assert np.allclose(H, H0, atol=1e-8)


def test_ports_line_up_when_docked():
    """Chaser 1.5 m behind the target, turned so its +x port axis points along +y (at the target):
    the two ports touch and face each other."""
    sim = LVLHDocking()
    q_face = att.quat_from_axis_angle(Z, np.pi / 2)        # body +x -> LVLH +y
    sim.set_state([0, -1.5, 0], [0, 0, 0], q_face, np.zeros(3), inertial=False)
    pc, ac, pt, at = sim.ports()
    assert np.allclose(pc, pt) and np.allclose(ac, -at)
