"""Fly-around from behind: progress measured around the target, and the start-angle curriculum."""

import numpy as np

from rl_docking.docking6_curriculum import FlyAroundCurriculum
from rl_docking.docking6_env import Docking6dofEnv
from rl_docking.envs import make_env

CENTRE = np.array([1.0, 0.0, 0.0])  # target centre in the goal frame (port at the origin, approach side x < 0)


def test_straight_mode_is_the_old_distance():
    env = Docking6dofEnv()
    env.reset(seed=0)
    for r in ([-20.0, 3.0, 0.0], [5.0, 4.0, -2.0], [-1.0, 0.2, 0.1]):
        assert env._progress_dist(np.array(r)) == np.linalg.norm(r)


def test_around_equals_straight_on_the_axis_and_close_in():
    env = Docking6dofEnv(progress_mode="around")
    env.reset(seed=0)
    for r in ([-20.0, 0.0, 0.0], [-5.0, 0.0, 0.0], [-1.0, 0.3, 0.2], [-0.5, 0.0, 1.0]):
        assert np.isclose(env._progress_dist(np.array(r)), np.linalg.norm(r))


def test_around_is_longer_than_straight_from_behind_and_beside():
    env = Docking6dofEnv(progress_mode="around")
    env.reset(seed=0)
    for r in ([21.0, 0.0, 0.0], [1.0, 15.0, 0.0], [8.0, 0.0, -6.0]):
        assert env._progress_dist(np.array(r)) > np.linalg.norm(r) + 0.5


def test_around_shrinks_along_a_fly_around_arc():
    env = Docking6dofEnv(progress_mode="around")
    env.reset(seed=0)
    for axis in ([0, 1, 0], [0, 0, 1], [0, 0.6, -0.8]):
        side = np.array(axis, float)
        arc = [env._progress_dist(CENTRE + 20 * (np.cos(t) * np.array([1.0, 0, 0]) + np.sin(t) * side))
               for t in np.radians(np.arange(0, 181, 10))]
        assert np.all(np.diff(arc) < 0)


def test_no_fake_reward_on_the_first_step_from_behind():
    # reset() and step() must measure progress the same way: coasting for 1 s earns almost nothing
    env = Docking6dofEnv(progress_mode="around", spawn_min_deg=170.0, spawn_cone_deg=180.0,
                         keep_out=True, rule_zone=10.0)
    obs, _ = env.reset(seed=3)
    assert env._rel_port()[0][0] > 0.0                        # really behind the port face
    _, reward, *_ = env.step(np.zeros(6))
    assert abs(reward) < 0.01


def test_no_rules_behind_the_target():
    env = Docking6dofEnv(progress_mode="around", spawn_min_deg=170.0, spawn_cone_deg=180.0,
                         keep_out=True, rule_zone=10.0, cat_p_max=0.5)
    env.reset(seed=4)
    _, _, _, _, info = env.step(np.ones(6))
    assert info["costs"]["cone"] == 0.0 and info["costs"]["glide"] == 0.0


def test_curriculum_docks_first_then_swings_round():
    base = Docking6dofEnv(progress_mode="around", spawn_min_deg=150.0, spawn_cone_deg=180.0,
                          keep_out=True, rule_zone=10.0)
    cur = FlyAroundCurriculum(base)
    deg = lambda: (round(np.degrees(base.spawn_min)), round(np.degrees(base.spawn_cone)))
    assert cur.d == 0.0 and deg() == (0, 30) and base.spawn_dist == (1.0, 3.0)
    cur.set_difficulty(1.0)
    assert deg() == (0, 30) and base.spawn_dist == (10.0, 30.0)   # real docking task, still in front
    cur.set_difficulty(1.5)
    assert deg() == (75, 105)                                       # beside the target
    cur.set_difficulty(2.0)
    assert deg() == (150, 180) and base.spawn_dist == (10.0, 30.0)  # behind
    cur.set_difficulty(5.0)
    assert cur.d == 2.0


def test_curriculum_promotes_past_one_on_success():
    base = Docking6dofEnv(progress_mode="around", spawn_min_deg=150.0, spawn_cone_deg=180.0,
                          keep_out=True, rule_zone=10.0)
    cur = FlyAroundCurriculum(base)
    cur.set_difficulty(1.0)
    obs, _ = cur.reset(seed=0)
    base.step = lambda a: (obs, 0.0, True, False, {"success": True})   # every episode docks
    for _ in range(cur.results.maxlen):
        cur.step(np.zeros(6))
    assert np.isclose(cur.d, 1.1)                                       # the swing has started
    assert round(np.degrees(base.spawn_min)) == 15


def test_registered_and_defaults():
    env = make_env("Docking6DoFFlyAround-v0")
    b = env.unwrapped
    assert b.keep_out and b.rule_zone == 10.0 and b.progress_mode == "around"
    assert round(np.degrees(b.spawn_cone)) == 30                     # starts in front at d = 0
    env.reset(seed=0)
    env.step(np.zeros(6))


def test_rehearsal_mixes_front_starts_and_does_not_count():
    base = Docking6dofEnv(progress_mode="around", spawn_min_deg=150.0, spawn_cone_deg=180.0,
                          keep_out=True, rule_zone=10.0)
    cur = FlyAroundCurriculum(base, front_mix=0.3)
    cur.set_difficulty(1.6)                                    # swing band 90-120 deg
    obs, _ = cur.reset(seed=0)
    front, counted = 0, 0
    base_step = base.step
    for k in range(400):
        cur.reset()
        front += cur.rehearsal
        deg = np.degrees(base.spawn_cone)
        assert round(deg) == (30 if cur.rehearsal else 120)
        theta = np.degrees(np.arccos(-base._rel_port()[0][0] / np.linalg.norm(base._rel_port()[0])))
        assert (theta <= 30.5) if cur.rehearsal else (89.5 <= theta <= 120.5)
    assert 0.2 < front / 400 < 0.4
    # rehearsal episodes are not counted
    cur.results.clear()
    base.step = lambda a: (obs, 0.0, True, False, {"success": True})
    for _ in range(50):
        cur.reset()
        counted += not cur.rehearsal
        cur.step(np.zeros(6))
    assert len(cur.results) == min(counted, cur.results.maxlen) or cur.d != 1.6
    base.step = base_step


def test_no_rehearsal_before_the_swing():
    cur = FlyAroundCurriculum(Docking6dofEnv(progress_mode="around", spawn_min_deg=150.0,
                                             spawn_cone_deg=180.0, keep_out=True, rule_zone=10.0), front_mix=1.0)
    cur.set_difficulty(0.5)
    cur.reset(seed=0)
    assert not cur.rehearsal


def test_close_in_swing_then_move_out():
    base = Docking6dofEnv(progress_mode="around", spawn_min_deg=150.0, spawn_cone_deg=180.0,
                          keep_out=True, rule_zone=10.0)
    cur = FlyAroundCurriculum(base, swing_dist=(5.0, 8.0), front_mix=0.3)
    deg = lambda: (round(np.degrees(base.spawn_min)), round(np.degrees(base.spawn_cone)))
    assert cur.d_max == 3.0
    cur.set_difficulty(1.0)
    assert deg() == (0, 30) and base.spawn_dist == (10.0, 30.0)     # docking task as before
    cur.set_difficulty(1.5)
    assert deg() == (75, 105) and base.spawn_dist == (5.0, 8.0)      # swing, close in
    cur.set_difficulty(2.0)
    assert deg() == (150, 180) and base.spawn_dist == (5.0, 8.0)     # behind, close in
    cur.set_difficulty(2.5)
    assert deg() == (150, 180) and np.allclose(base.spawn_dist, (7.5, 19.0))   # moving out
    cur.set_difficulty(3.0)
    assert deg() == (150, 180) and np.allclose(base.spawn_dist, (10.0, 30.0))  # the real task
    # rehearsal episodes start in front at the real distance; the others close in behind
    cur.set_difficulty(2.0)
    cur.reset(seed=1)
    for _ in range(200):
        cur.reset()
        d = np.linalg.norm(base._rel_port()[0])
        if cur.rehearsal:
            assert 9.9 <= d <= 30.1 and round(np.degrees(base.spawn_cone)) == 30
        else:
            assert 4.9 <= d <= 8.1 and round(np.degrees(base.spawn_min)) == 150


def test_close_in_starts_do_not_touch_the_target():
    base = Docking6dofEnv(progress_mode="around", spawn_min_deg=0.0, spawn_cone_deg=180.0,
                          spawn_dist=(5.0, 8.0), keep_out=True, rule_zone=10.0)
    for k in range(300):
        base.reset(seed=k)
        _, _, term, _, info = base.step(np.zeros(6))
        assert not info["crash"]


def test_safe_dir_follows_the_around_path():
    env = Docking6dofEnv(progress_mode="around", guide_obs=True)
    env.reset(seed=0)
    assert env.observation_space.shape == (20,)
    for start in ([21.0, 0.0, 0.0], [1.0, 15.0, 0.0], [6.0, 0.0, 8.0], [-15.0, 6.0, 0.0], [5.0, 0.2, 0.0]):
        x, n, closest = np.array(start), 0, 1e9
        while np.linalg.norm(x) > 0.05 and n < 20000:
            d = env._safe_dir(x)
            assert np.isclose(np.linalg.norm(d), 1.0)
            x, n = x + 0.02 * d, n + 1
            if np.linalg.norm(x) > 2.0:                                   # before the final straight leg
                closest = min(closest, np.linalg.norm(x - CENTRE))
        assert np.linalg.norm(x) <= 0.05                                  # reached the port
        assert closest >= env.keep_r - 0.05                               # never inside the keep-out ball
        assert abs(n * 0.02 - env._around_dist(np.array(start))) < 0.3    # same route as the progress reward


def test_time_cost_off_by_default():
    a, b = Docking6dofEnv(), Docking6dofEnv(w_time=0.003)
    a.reset(seed=1), b.reset(seed=1)
    assert np.isclose(b.step(np.zeros(6))[1] - a.step(np.zeros(6))[1], -0.003)
    assert Docking6dofEnv().observation_space.shape == (17,)


def test_allaround_curriculum():
    env = make_env("Docking6DoFAllAround-v0", w_time=0.003)
    b = env.unwrapped
    assert b.guide_obs and b.keep_out and b.progress_mode == "around"
    assert round(np.degrees(b.spawn_min)) == 0 and round(np.degrees(b.spawn_cone)) == 180
    assert b.spawn_dist == (5.0, 8.0) and np.isclose(b.dock_pos_tol, 0.5) and np.isclose(b.dock_speed, 0.15) and np.isclose(b.dock_omega, 0.2)
    cur = env
    while not hasattr(cur, "set_difficulty"):
        cur = cur.env
    cur.set_difficulty(1.0)
    assert b.spawn_dist == (10.0, 30.0) and np.isclose(b.dock_pos_tol, 0.1)   # the real task, all around
    angles = []
    for k in range(200):
        env.reset(seed=k)
        rg = b._rel_port()[0]
        angles.append(np.degrees(np.arccos(-rg[0] / np.linalg.norm(rg))))
    assert min(angles) < 20 and max(angles) > 160                            # front to behind
