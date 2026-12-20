"""The visibility test: range, field of view, facing, and that a fly-around can see everything."""

import numpy as np

from rl_docking import attitude as att
from rl_docking.inspection import FACE_NORMALS, PORT_FACE, Inspector, box_surface_points


def test_points_lie_on_the_faces():
    pts, nrm, face = box_surface_points((1.0, 2.0, 0.5), n=4)
    assert len(pts) == 6 * 16
    half = np.array([1.0, 2.0, 0.5])
    for p, nv, k in zip(pts, nrm, face):
        axis = int(np.flatnonzero(nv)[0])
        assert np.isclose(p[axis], nv[axis] * half[axis])      # on its face
        assert np.all(np.abs(p) <= half + 1e-12)                # inside the box outline
        assert np.allclose(nv, FACE_NORMALS[k])
    assert np.allclose(FACE_NORMALS[PORT_FACE], [0, -1, 0])


def test_looking_at_one_face_sees_only_that_face():
    ins = Inspector()
    cam = np.array([0.0, -8.0, 0.0])                          # 8 m in front of the port face
    mask = ins.visible(cam, np.array([0.0, 1.0, 0.0]))        # looking at the target
    assert set(ins.face[mask]) == {PORT_FACE}
    assert mask[ins.face == PORT_FACE].all()


def test_range_view_and_facing_each_block():
    ins = Inspector(r_max=15.0)
    look = np.array([0.0, 1.0, 0.0])
    assert not ins.visible([0, -30.0, 0], look).any()          # too far
    assert not ins.visible([0, -8.0, 0], -look).any()          # looking away
    assert not ins.visible([0, 8.0, 0], look).any()            # behind the target, camera looking away
    assert not ins.visible([0, 8.0, 0], -look)[ins.face == PORT_FACE].any()   # port face turned away


def test_grazing_view_does_not_count():
    ins = Inspector(max_incidence_deg=70.0)
    cam = np.array([0.0, -1.5, 12.0])                          # almost edge-on to the -y face
    look = -cam / np.linalg.norm(cam)
    assert not ins.visible(cam, look)[ins.face == PORT_FACE].any()
    assert ins.visible(cam, look)[ins.face == 4].any()         # but the +z face is seen


def test_target_rotation_moves_the_faces():
    ins = Inspector()
    R = att.quat_to_matrix(att.quat_from_axis_angle(np.array([0, 0, 1.0]), np.pi / 2))  # +x face -> +y
    mask = ins.visible([0, 8.0, 0], [0, -1.0, 0], R)
    assert set(ins.face[mask]) == {0}


def test_update_counts_new_points_once():
    ins = Inspector()
    cam, look = np.array([0.0, -8.0, 0.0]), np.array([0.0, 1.0, 0.0])
    assert ins.update(cam, look) == 25
    assert ins.update(cam, look) == 0
    assert np.isclose(ins.coverage, 1 / 6)
    assert np.allclose(ins.face_coverage, [0, 0, 0, 1, 0, 0])
    ins.reset()
    assert ins.coverage == 0


def test_viewing_from_all_six_sides_is_full_inspection():
    ins = Inspector()
    for nrm in FACE_NORMALS:
        cam = 8.0 * nrm
        ins.update(cam, -nrm)
    assert ins.complete(1.0) and ins.next_face([0, -8.0, 0]) is None


def test_next_face_points_at_the_largest_unseen_patch():
    ins = Inspector()
    for k in (0, 1, 3, 4, 5):                                 # everything except +y (behind)
        ins.update(8.0 * FACE_NORMALS[k], -FACE_NORMALS[k])
    assert np.allclose(ins.next_face([0, -8.0, 0]), [0, 1, 0])


# ---------------------------------------------------------------- the environment with inspection on
from rl_docking.docking6_env import Q_DOCK, Docking6dofEnv, wrap_dir  # noqa: E402

ZERO = np.zeros(6, np.float32)


def place(env, r_g, v_g=(0.0, 0.0, 0.0)):
    """Put the chaser's port at r_g (goal frame), in the docking attitude, moving at v_g (goal frame)."""
    s = env.sim
    G = att.quat_to_matrix(Q_DOCK)                       # still target: goal frame -> LVLH
    port = s.target_port_body + G @ np.asarray(r_g, float)
    pos = port - G @ s.chaser_port_body
    s.set_state(pos, G @ np.asarray(v_g, float), Q_DOCK, np.zeros(3), inertial=False)


def test_inspection_off_keeps_the_stage1_observation():
    assert Docking6dofEnv(guide_obs=True).observation_space.shape == (20,)
    env = Docking6dofEnv(guide_obs=True, inspect=True)
    assert env.observation_space.shape == (24,)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (24,) and 0.0 <= obs[20] <= 1.0


def test_new_points_pay_once():
    env = Docking6dofEnv(inspect=True, w_inspect=6.0)
    env.reset(seed=0)
    env.inspector.reset()
    place(env, [-8.0, 0, 0])                             # 8 m in front of the port, camera on the target
    _, _, _, _, info = env.step(ZERO)
    assert np.isclose(info["reward_terms"]["inspect"], 6.0 * 25 / 150)   # the whole port face, once
    _, _, _, _, info = env.step(ZERO)
    assert info["reward_terms"]["inspect"] == 0.0
    assert np.isclose(info["coverage"], 1 / 6)


def test_docking_before_the_inspection_is_an_early_dock():
    env = Docking6dofEnv(inspect=True)
    env.reset(seed=0)
    place(env, [-0.005, 0, 0], [0.01, 0, 0])             # touches the port next step, within all limits
    _, _, term, _, info = env.step(ZERO)
    assert term and info["early_dock"] and not info["success"] and not info["crash"]
    assert info["reward_terms"]["terminal"] == 0.0


def test_docking_after_the_inspection_is_a_success():
    env = Docking6dofEnv(inspect=True)
    env.reset(seed=0)
    env.inspector.seen[:] = True
    place(env, [-0.005, 0, 0], [0.01, 0, 0])
    _, _, term, _, info = env.step(ZERO)
    assert term and info["success"] and not info["early_dock"]


def test_finishing_the_inspection_gives_no_attitude_jump():
    env = Docking6dofEnv(inspect=True)
    env.reset(seed=0)
    # camera 8 m out from the port face and 6 m up, looking at the target's centre: camera error ~0,
    # docking-attitude error ~34 deg. The reward must not see that 34 deg jump when inspection completes.
    s = env.sim
    cam = np.array([0.0, -9.0, 6.0])
    d = -cam / np.linalg.norm(cam)
    a = att.quat_to_matrix(Q_DOCK) @ s.chaser_port_axis   # where the docking attitude points the camera
    axis = np.cross(a, d)
    turn = att.quat_from_axis_angle(axis / np.linalg.norm(axis), np.arccos(np.clip(a @ d, -1, 1)))
    q = att.quat_mul(turn, Q_DOCK)
    s.set_state(cam - att.quat_to_matrix(q) @ s.chaser_port_body, np.zeros(3), q, np.zeros(3), inertial=False)
    env.prev_err = env._err()                            # camera error, while inspecting
    assert env.prev_err < np.radians(1) and env._cam_err() < np.radians(1)
    env.inspector.seen[:] = True
    env.inspector.seen[env.inspector.face == 3] = False  # only the port face left, seen this step
    _, _, _, _, info = env.step(ZERO)
    assert info["coverage"] == 1.0
    assert abs(info["reward_terms"]["att_progress"]) < 1e-3


def test_approach_rules_wait_for_the_inspection():
    env = Docking6dofEnv(inspect=True, rule_zone=10.0)
    env.reset(seed=0)
    place(env, [-4.0, 4.0, 0], [0.0, 0.3, 0])            # in the zone, outside the cone, too fast
    _, _, _, _, info = env.step(ZERO)
    assert info["violations"]["cone"] == 0 and info["violations"]["glide"] == 0
    env.inspector.seen[:] = True
    place(env, [-4.0, 4.0, 0], [0.0, 0.3, 0])
    _, _, _, _, info = env.step(ZERO)
    assert info["violations"]["cone"] > 0 and info["violations"]["glide"] > 0


def test_inspection_curriculum_ramps_the_required_coverage():
    from rl_docking.docking6_curriculum import make_inspection_curriculum
    warm = make_inspection_curriculum(ramp_docking=False)
    b = warm.unwrapped
    assert b.inspect and b.inspect_required == 0.0 and b.dock_speed == 0.02 and b.spawn_dist == (10.0, 30.0)
    warm.set_difficulty(0.5)
    assert np.isclose(b.inspect_required, 0.5)
    warm.set_difficulty(1.0)
    assert b.inspect_required == 1.0
    scratch = make_inspection_curriculum()
    b = scratch.unwrapped
    assert b.inspect_required == 0.0 and b.dock_speed == 0.15 and b.spawn_dist == (5.0, 8.0)


def test_wrap_dist_and_dir():
    from rl_docking.docking6_env import wrap_dir, wrap_dist
    p, e = np.array([-10.0, 0, 0]), np.array([10.0, 0, 0])      # opposite sides of a 3 m ball
    a = np.arccos(3 / 10)
    assert np.isclose(wrap_dist(p, e, 3.0), 2 * np.sqrt(91) + 3 * (np.pi - 2 * a))
    d = wrap_dir(p, e, 3.0)
    assert abs(d @ np.array([1.0, 0, 0])) < 0.99                  # not straight through the ball
    p, e = np.array([-10.0, 0, 0]), np.array([-10.0, 6.0, 0])     # in clear view
    assert np.isclose(wrap_dist(p, e, 3.0), 6.0) and np.allclose(wrap_dir(p, e, 3.0), [0, 1, 0])


def test_progress_leads_to_the_face_to_look_at():
    env = Docking6dofEnv(inspect=True, progress_mode="around", guide_obs=True)
    env.reset(seed=0)
    env.inspector.reset()
    env.inspector.seen[env.inspector.face == 3] = True           # port face seen
    env.goal_face = None
    env._update_goal_face()
    g = env.goal_face
    assert g is not None and g != 3
    vp = env._view_point()
    assert np.isclose(np.linalg.norm(vp - env._centre_g()), env.view_dist)
    obs = env._obs()
    G = att.quat_to_matrix(Q_DOCK)
    assert np.allclose(obs[21:24], G.T @ FACE_NORMALS[g], atol=1e-6)   # look-next = the goal face
    # the arrow points along the path to the viewing spot, and getting closer to it pays
    r_g, _ = env._rel_port()
    assert np.allclose(obs[17:20], wrap_dir(r_g - env._centre_g(), vp - env._centre_g(), env.keep_r), atol=1e-6)
    d0 = env._progress_dist(r_g)
    assert d0 > 0


def test_goal_face_switch_gives_no_progress_jump():
    env = Docking6dofEnv(inspect=True, progress_mode="around", keep_out=True)
    env.reset(seed=0)
    env.inspector.reset()
    env.goal_face = 3                                            # port face, about to be seen
    place(env, [-6.0, 0, 0])
    env.prev_dist = env._progress_dist(env._rel_port()[0])
    _, _, _, _, info = env.step(ZERO)
    assert env.goal_face != 3
    assert abs(info["reward_terms"]["progress"]) < 1e-3


def test_inspect_only_ends_when_the_inspection_is_complete():
    env = Docking6dofEnv(inspect=True, inspect_only=True)
    env.reset(seed=0)
    env.inspector.seen[:] = True
    env.inspector.seen[env.inspector.face == 3] = False
    place(env, [-8.0, 0, 0])                             # sees the last face this step
    _, _, term, _, info = env.step(ZERO)
    assert term and info["success"] and info["reward_terms"]["terminal"] == env.r_success
    env.reset(seed=0)
    place(env, [-0.005, 0, 0], [0.01, 0, 0])             # a perfect dock is a crash here
    _, _, term, _, info = env.step(ZERO)
    assert term and info["crash"] and not info["success"]


def test_start_speed_and_spin():
    env = Docking6dofEnv()
    env.reset(seed=0)
    assert np.allclose(env.sim.vel, 0) and np.allclose(env.sim.omega_c, 0)
    env = Docking6dofEnv(start_speed=0.2, start_spin=0.3)
    sp, sn = [], []
    for k in range(20):
        env.reset(seed=k)
        sp.append(np.linalg.norm(env.sim.vel)); sn.append(np.linalg.norm(env.sim.omega_c))
    assert 0 < max(sp) <= 0.2 and 0 < max(sn) <= 0.3 + 1e-9



def test_motion_blur_sees_nothing():
    env = Docking6dofEnv(inspect=True, inspect_only=True, view_spin_max=0.05)
    env.reset(seed=0)
    env.inspector.reset()
    G = att.quat_to_matrix(Q_DOCK)
    pos = env.sim.target_port_body + G @ np.array([-8.0, 0, 0]) - G @ env.sim.chaser_port_body
    env.sim.set_state(pos, np.zeros(3), Q_DOCK, [0.0, 0.0, 0.2], inertial=False)     # looking at it, but spinning
    _, _, _, _, info = env.step(ZERO)
    assert info["coverage"] == 0.0
    env.sim.set_state(pos, np.zeros(3), Q_DOCK, np.zeros(3), inertial=False)        # steady
    _, _, _, _, info = env.step(ZERO)
    assert np.isclose(info["coverage"], 1 / 6)


def test_steady_reward_pays_for_slowing_the_spin():
    env = Docking6dofEnv(inspect=True, inspect_only=True, w_steady=10.0)
    env.reset(seed=0)
    env.inspector.reset()
    place(env, [-20.0, 0, 0])
    env.sim.set_state(env.sim.pos, np.zeros(3), env.sim.q_c, [0.0, 0.0, 0.3], inertial=False)
    env.prev_spin = 0.3
    total = 0.0
    for _ in range(60):                                  # brake with the wheels
        w = env.sim.omega_c
        brake = -np.sign(w) * (np.abs(w) > 0.01)
        _, _, _, _, info = env.step(np.r_[0.0, 0.0, 0.0, brake].astype(np.float32))
        total += info["reward_terms"]["steady"]
    assert total > 0 and total <= 10.0 * 0.3 + 1e-6      # telescopes: at most the spin there was



def test_inspector_curriculum_ramps_the_required_coverage_from_15_percent():
    from rl_docking.docking6_curriculum import make_inspector_curriculum
    env = make_inspector_curriculum()
    b = env.unwrapped
    assert b.inspect_only and np.isclose(b.inspect_required, 0.15) and b.spawn_dist == (30.0, 50.0)
    env.set_difficulty(1.0)
    assert b.inspect_required == 1.0


def test_auto_point_keeps_the_camera_on_the_target_and_still():
    env = Docking6dofEnv(inspect=True, inspect_only=True, auto_point=True, spawn_dist=(30.0, 50.0), view_dist=12.0)
    env.reset(seed=0)
    for t in range(300):                                 # the agent asks for a hard spin: ignored
        env.step(np.r_[0.0, 0.0, 0.0, 1.0, 1.0, 1.0].astype(np.float32))
    assert np.degrees(env._cam_err()) < 2.0
    assert np.linalg.norm(env.sim.omega_c) < 0.05        # under the blur limit


def test_calm_handover_waits_for_the_chaser_to_slow_down():
    env = Docking6dofEnv(inspect=True, inspect_only=True, handover_speed=0.05)
    env.reset(seed=0)
    env.inspector.seen[:] = True                       # everything seen ...
    place(env, [-12.0, 0, 0])
    env.sim.set_state(env.sim.pos, np.array([0.0, 0.2, 0.0]), env.sim.q_c, np.zeros(3), inertial=False)
    assert env._all_seen() and not env._inspected()    # ... but moving at 20 cm/s: not done yet
    _, _, te, _, info = env.step(np.zeros(6, np.float32))
    assert not info["success"] and not te
    env.sim.set_state(env.sim.pos, np.array([0.0, 0.01, 0.0]), env.sim.q_c, np.zeros(3), inertial=False)
    _, _, te, _, info = env.step(np.zeros(6, np.float32))
    assert info["success"] and te                      # slow: done


def test_inspection_speed_limit_is_a_cat_termination_near_the_target():
    env = Docking6dofEnv(inspect=True, inspect_only=True, inspect_speed_max=0.1, cat_p_max=0.5, cat_margin=0.8)
    env.reset(seed=0)
    env.inspector.reset()
    for pos, speed, expect in (([-10.0, 0, 0], 0.3, True), ([-10.0, 0, 0], 0.05, False), ([-30.0, 0, 0], 0.3, False)):
        place(env, pos)
        env.sim.set_state(env.sim.pos, np.array([0.0, speed, 0.0]), env.sim.q_c, np.zeros(3), inertial=False)
        _, _, _, _, info = env.step(np.zeros(6, np.float32))
        assert (info["cat_delta"] > 0) == expect, (pos, speed)


def test_dwell_a_point_counts_only_after_a_steady_look():
    from rl_docking.inspection import Inspector
    ins = Inspector()
    cam, axis = np.array([-12.0, 0, 0]), np.array([1.0, 0, 0])      # looking straight at the -x face
    assert ins.update(cam, axis, dwell=3) == 0
    assert ins.update(cam, axis, dwell=3) == 0
    ins.interrupt()                                                  # the look is broken: start again
    assert ins.update(cam, axis, dwell=3) == 0 and ins.update(cam, axis, dwell=3) == 0
    assert ins.update(cam, axis, dwell=3) == 25                      # 3 steps in a row: the whole face
