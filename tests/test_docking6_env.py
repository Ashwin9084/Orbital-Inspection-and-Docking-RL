"""6-DoF docking env: frames, starts, outcomes and reward."""

import numpy as np
import pytest

from rl_docking import attitude as att
from rl_docking.docking6_env import OMEGA_SCALE, Docking6dofEnv


def hand_controller(obs, pos_scale=30.0, vel_scale=0.1):
    """A simple scripted docker for the tests: follow 80 % of the glide slope along the axis, pull
    onto the axis, and a gentle attitude PD. Works because near alignment body axes ~ goal axes."""
    r, v = obs[0:3] * pos_scale, obs[3:6] * vel_scale
    d = np.linalg.norm(r)
    v_des = np.array([0.8 * min(0.005 + 0.002 * d, 0.06), -0.02 * r[1], -0.02 * r[2]])
    force = np.clip(50.0 * (v_des - v), -1.0, 1.0)
    q_err, w = obs[10:14], obs[14:17] * OMEGA_SCALE
    torque = np.clip(-(2.0 * q_err[1:] + 10.0 * w), -1.0, 1.0)   # the action itself (x 0.1 N m), like pd_action
    return np.concatenate([force, torque])


def run(env, policy, seed):
    obs, _ = env.reset(seed=seed)
    total, terms = 0.0, {}
    while True:
        obs, r, terminated, truncated, info = env.step(policy(obs))
        total += r
        for k, x in info["reward_terms"].items():
            terms[k] = terms.get(k, 0.0) + x
        if terminated or truncated:
            return total, terms, info


@pytest.mark.parametrize("spin, n_obs", [(0.0, 17), (0.005, 20)])
def test_spaces(spin, n_obs):
    env = Docking6dofEnv(target_spin=spin)
    obs, _ = env.reset(seed=0)
    assert env.action_space.shape == (6,) and obs.shape == (n_obs,)
    assert env.observation_space.contains(obs)


def test_aligned_on_axis_start_reads_correctly():
    env = Docking6dofEnv(spawn_dist=(20.0, 20.0), spawn_cone_deg=0.0, start_att_deg=0.0)
    obs, _ = env.reset(seed=0)
    assert np.allclose(obs[0:3], [-20 / 30, 0, 0], atol=1e-6)      # 20 m in front, on the axis
    assert np.allclose(obs[3:6], 0, atol=1e-9)                      # at rest
    assert np.allclose(obs[6:9], [-1, 0, 0], atol=1e-6)             # direction
    assert np.isclose(obs[9], np.log(20.0), atol=1e-6)              # log-distance
    assert np.allclose(obs[10:14], att.IDENTITY, atol=1e-6)         # lined up
    assert np.allclose(obs[14:17], 0, atol=1e-9)


@pytest.mark.parametrize("seed", range(5))
def test_starts_inside_cone_distance_and_attitude(seed):
    env = Docking6dofEnv(target_spin=0.005)
    env.reset(seed=seed)
    r, v = env._rel_port()
    d = np.linalg.norm(r)
    assert 10.0 - 1e-9 <= d <= 30.0 + 1e-9
    assert np.degrees(np.arccos(-r[0] / d)) <= 30.0 + 1e-6          # within 30 deg of the axis
    assert np.degrees(att.attitude_error_angle(att.IDENTITY, env._att_error())) <= 30.0 + 1e-6
    assert np.allclose(v, 0, atol=1e-9) and np.allclose(env._omega_rel(), 0, atol=1e-12)


def test_docked_pose_is_zero():
    env = Docking6dofEnv(spawn_dist=(0.0, 0.0), start_att_deg=0.0)
    env.reset(seed=3)
    r, v = env._rel_port()
    assert np.allclose(r, 0, atol=1e-9) and np.allclose(v, 0, atol=1e-9)


def test_comoving_with_tumbling_target_stays_put():
    """Starting at rest relative to a tumbling target and coasting, the relative state barely changes
    (only CW and the two bodies' different free tumbles act): 20 s -> centimetres, hundredths of a degree."""
    env = Docking6dofEnv(target_spin=0.005, start_att_deg=0.0)
    env.reset(seed=1)
    r0, _ = env._rel_port()
    for _ in range(20):
        env.step(np.zeros(6))
    r1, _ = env._rel_port()
    assert np.linalg.norm(r1 - r0) < 0.05
    assert np.degrees(att.attitude_error_angle(att.IDENTITY, env._att_error())) < 0.05


def test_thrust_x_when_aligned_moves_along_the_axis():
    env = Docking6dofEnv(spawn_cone_deg=0.0, start_att_deg=0.0)
    env.reset(seed=4)
    x0 = env._rel_port()[0][0]
    for _ in range(10):
        env.step(np.array([1.0, 0, 0, 0, 0, 0]))
    r, v = env._rel_port()
    assert np.isclose(r[0] - x0, 0.5, atol=0.01) and np.isclose(v[0], 0.1, atol=0.001)


def test_same_seed_same_episode():
    a, b = Docking6dofEnv(target_spin=0.005), Docking6dofEnv(target_spin=0.005)
    oa, _ = a.reset(seed=7)
    ob, _ = b.reset(seed=7)
    assert np.array_equal(oa, ob)


def test_actions_are_clipped():
    a, b = Docking6dofEnv(), Docking6dofEnv()
    a.reset(seed=2)
    b.reset(seed=2)
    oa = a.step(np.full(6, 5.0))[0]
    ob = b.step(np.full(6, 1.0))[0]
    assert np.array_equal(oa, ob)


@pytest.mark.parametrize("spin", [0.0, 0.005])
@pytest.mark.parametrize("seed", [0, 1])
def test_hand_controller_docks(spin, seed):
    env = Docking6dofEnv(target_spin=spin)
    total, terms, info = run(env, hand_controller, seed)
    assert info["success"] and not info["crash"]
    assert info["lateral"] < 0.1 and info["closing_speed"] < 0.02 and info["err_deg"] < 5.0
    assert total > 20.0                                   # docking clearly beats doing nothing


def test_progress_telescopes():
    env = Docking6dofEnv()
    obs, _ = env.reset(seed=0)
    d0 = env.prev_dist
    total, terms, info = run(env, hand_controller, 0)
    assert np.isclose(terms["progress"], 10.0 * (d0 - info["dist"]) / 30.0)


def test_ramming_is_a_crash():
    env = Docking6dofEnv(spawn_dist=(10.0, 10.0), spawn_cone_deg=0.0, start_att_deg=0.0)
    policy = lambda o: np.array([1.0, 0, 0, 0, 0, 0]) if o[3] * 0.1 < 0.2 else np.zeros(6)
    total, terms, info = run(env, policy, 0)
    assert info["crash"] and not info["success"] and terms["terminal"] == -10.0


def test_misaligned_slow_contact_is_a_crash():
    """Slow and centred but 10 deg off: hitting the port face misaligned is not a dock."""
    env = Docking6dofEnv(spawn_dist=(1.0, 1.0), spawn_cone_deg=0.0, start_att_deg=0.0)
    env.reset(seed=0)
    s = env.sim
    q_off = att.quat_mul(s.q_c, att.quat_from_axis_angle([0, 0, 1], np.radians(10)))
    s.set_state(s.pos, s.vel, q_off, np.zeros(3), q_t=s.q_t, omega_t=s.omega_t, inertial=False)
    env.prev_err = att.attitude_error_angle(att.IDENTITY, env._att_error())
    policy = lambda o: np.array([0.3, 0, 0, 0, 0, 0]) if o[3] * 0.1 < 0.01 else np.zeros(6)
    while True:
        o = env._obs()
        _, _, terminated, truncated, info = env.step(policy(o))
        if terminated or truncated:
            break
    assert info["crash"] and info["err_deg"] > 5.0


def test_flying_away_is_out_of_bounds():
    env = Docking6dofEnv(spawn_cone_deg=0.0, start_att_deg=0.0)
    total, terms, info = run(env, lambda o: np.array([-1.0, 0, 0, 0, 0, 0]), 0)
    assert info["out_of_bounds"] and terms["terminal"] == -50.0


def test_doing_nothing_is_truncated_not_terminated():
    env = Docking6dofEnv(max_steps=50)
    env.reset(seed=0)
    for t in range(50):
        _, _, terminated, truncated, info = env.step(np.zeros(6))
        assert not terminated
    assert truncated


def test_info_has_what_the_evaluator_reads():
    env = Docking6dofEnv()
    env.reset(seed=0)
    info = env.step(np.zeros(6))[4]
    for k in ("success", "crash", "out_of_bounds", "fuel"):
        assert k in info


# ---------------------------------------------------------------- stage 3: approach rules + CaT
def test_rules_obeyed_on_the_axis_at_rest():
    env = Docking6dofEnv(spawn_cone_deg=0.0, start_att_deg=0.0, cat_p_max=0.5)
    env.reset(seed=0)
    info = env.step(np.zeros(6))[4]
    assert info["costs"] == {"cone": 0.0, "glide": 0.0} and info["cat_delta"] == 0.0


def test_glide_slope_violation_grows_with_speed():
    env = Docking6dofEnv(spawn_dist=(10.0, 10.0), spawn_cone_deg=0.0, start_att_deg=0.0, cat_p_max=0.5)
    env.reset(seed=0)
    for _ in range(30):                                   # thrust in: 0.3 m/s at ~8.5 m
        info = env.step(np.array([1.0, 0, 0, 0, 0, 0]))[4]
    limit = 0.005 + 0.002 * max(-env._rel_port()[0][0], 0.0)
    assert info["costs"]["glide"] == 1.0
    assert np.isclose(info["violations"]["glide"], (info["speed"] - limit) / limit)
    assert np.isclose(info["cat_delta"], 0.5 * min(1.0, info["violations"]["glide"] / 19.0))


def test_outside_the_cone_is_a_violation():
    env = Docking6dofEnv(spawn_dist=(10.0, 10.0), spawn_cone_deg=0.0, start_att_deg=0.0)
    env.reset(seed=0)
    s = env.sim
    s.set_state(s.pos + np.array([0.0, 0.0, 8.0]), s.vel, s.q_c, s.omega_c, q_t=s.q_t, omega_t=s.omega_t,
                inertial=False)                           # 8 m sideways at ~10 m: ~39 deg off the axis
    info = env.step(np.zeros(6))[4]
    r = env._rel_port()[0]
    allow = np.tan(np.radians(30)) * -r[0]
    assert info["costs"]["cone"] == 1.0
    assert np.isclose(info["violations"]["cone"], (np.linalg.norm(r[1:]) - allow) / allow)


def test_cone_floor_near_the_face():
    """5 cm sideways, 1 cm from the face: inside the 10 cm floor, so not a cone violation."""
    env = Docking6dofEnv(spawn_dist=(0.0, 0.0), start_att_deg=0.0)
    env.reset(seed=0)
    s = env.sim
    s.set_state(s.pos + np.array([0.0, -0.01, 0.05]), s.vel, s.q_c, s.omega_c, q_t=s.q_t, omega_t=s.omega_t,
                inertial=False)
    info = env.step(np.zeros(6))[4]
    assert info["costs"]["cone"] == 0.0


def test_cat_margin_tightens_only_cat():
    """At 90 % of the glide limit: no logged violation, but CaT with margin 0.8 already fires."""
    env = Docking6dofEnv(spawn_dist=(10.0, 10.0), spawn_cone_deg=0.0, start_att_deg=0.0,
                         cat_p_max=0.5, cat_margin=0.8)
    env.reset(seed=0)
    s = env.sim
    along = -env._rel_port()[0][0]
    v = 0.9 * (0.005 + 0.002 * along)
    Rt = att.quat_to_matrix(s.q_t)
    G = Rt @ att.quat_to_matrix(att.quat_from_axis_angle([0, 0, 1], np.pi / 2))
    s.set_state(s.pos, G @ np.array([v, 0.0, 0.0]), s.q_c, s.omega_c, q_t=s.q_t, omega_t=s.omega_t,
                inertial=False)
    info = env.step(np.zeros(6))[4]
    assert info["costs"]["glide"] == 0.0 and info["cat_delta"] > 0.0


def test_cat_off_by_default():
    env = Docking6dofEnv(spawn_dist=(10.0, 10.0), spawn_cone_deg=0.0, start_att_deg=0.0)
    env.reset(seed=0)
    for _ in range(30):
        info = env.step(np.array([1.0, 0, 0, 0, 0, 0]))[4]
    assert info["costs"]["glide"] == 1.0 and info["cat_delta"] == 0.0


@pytest.mark.parametrize("spin", [0.0, 0.005])
def test_hand_controller_docks_with_cat_on(spin):
    env = Docking6dofEnv(target_spin=spin, cat_p_max=0.5, cat_margin=0.8)
    total, terms, info = run(env, hand_controller, 0)
    assert info["success"]


# ---------------------------------------------------------------- classical baselines
@pytest.mark.parametrize("spin", [0.0, 0.005])
def test_baselines_dock(spin):
    from rl_docking.docking6_baseline import make_glide_tracker, make_lqr
    env = Docking6dofEnv(target_spin=spin)
    for make in (make_glide_tracker, lambda e: make_lqr(e, 10, 0.1, 0.01)):
        _, _, info = run(env, make(env), 0)
        assert info["success"]


# ---------------------------------------------------------------- curriculum
def test_curriculum_easy_and_hard_ends():
    import gymnasium as gym
    import rl_docking  # noqa: F401  (registers the envs)
    env = gym.make("Docking6DoFCurriculum-v0", cat_p_max=0.5)
    cur, base = env.env, env.unwrapped
    while not hasattr(cur, "set_difficulty"):
        cur = cur.env
    assert base.spawn_dist == (1.0, 3.0) and np.isclose(base.dock_pos_tol, 0.3)
    cur.set_difficulty(1.0)
    assert base.spawn_dist == (10.0, 30.0) and np.isclose(base.dock_pos_tol, 0.1)
    assert np.isclose(base.dock_speed, 0.02) and np.isclose(np.degrees(base.dock_att), 5.0)
    assert np.isclose(np.degrees(base.start_att), 30.0) and base.cat_p_max == 0.5
    cur.set_difficulty(0.5)
    assert np.isclose(base.spawn_dist[1], 16.5) and np.isclose(base.cat_p_max, 0.25)   # CaT ramps too
    cur.set_difficulty(0.0)
    assert base.cat_p_max == 0.0


def test_curriculum_promotes_on_success():
    """3 docks + 1 timeout in a window of 4 = 75 % >= 50 %: one level harder, window cleared."""
    from rl_docking.docking6_curriculum import Docking6Curriculum
    cur = Docking6Curriculum(Docking6dofEnv(), window=4)
    cur.reset(seed=0)
    cur.results.extend([True, True, True])
    cur.env.unwrapped.steps = cur.env.unwrapped.max_steps - 1    # the next step truncates (no dock)
    *_, truncated, info = cur.step(np.zeros(6))
    assert truncated and np.isclose(cur.d, 0.1) and len(cur.results) == 0
    assert np.isclose(cur.env.unwrapped.spawn_dist[1], 3.0 + 0.1 * (30.0 - 3.0))


# ---- starts outside the cone, keep-out and zoned rules (opt-in) ----------------------------------
def test_spawn_band_behind():
    """spawn_min_deg = spawn_cone_deg = 180: the chaser starts directly behind the target."""
    env = Docking6dofEnv(spawn_dist=(20.0, 20.0), spawn_min_deg=180.0, spawn_cone_deg=180.0,
                         start_att_deg=0.0, keep_out=True, rule_zone=10.0)
    env.reset(seed=0)
    r_g = env._rel_port()[0]
    assert r_g[0] > 19.0                                  # goal frame +x = behind the port face


def test_flying_through_the_target_is_a_crash():
    """From behind, thrusting straight at the port hits the body: crash, not a dock."""
    env = Docking6dofEnv(spawn_dist=(4.0, 4.0), spawn_min_deg=180.0, spawn_cone_deg=180.0,
                         start_att_deg=0.0, keep_out=True, rule_zone=10.0)
    env.reset(seed=0)
    s = env.sim
    s.set_state(s.pos, -0.05 * s.pos / np.linalg.norm(s.pos), s.q_c, s.omega_c, q_t=s.q_t,
                omega_t=s.omega_t, inertial=False)        # 5 cm/s straight at the target's centre
    for _ in range(200):
        _, _, term, _, info = env.step(np.zeros(6))
        if term:
            break
    assert info["crash"] and not info["success"]


def test_without_keep_out_the_old_rules_hold():
    """Defaults are unchanged: same start and same first step as before the opt-in settings."""
    a = Docking6dofEnv(); b = Docking6dofEnv(spawn_min_deg=0.0, keep_out=False, rule_zone=None)
    oa, _ = a.reset(seed=3); ob, _ = b.reset(seed=3)
    assert np.allclose(oa, ob)
    assert np.allclose(a.step(np.ones(6) * 0.3)[0], b.step(np.ones(6) * 0.3)[0])


def test_rules_only_apply_in_the_zone():
    """Fast and far out (20 m, outside a 10 m zone): no cone/glide violation and no CaT."""
    env = Docking6dofEnv(spawn_dist=(20.0, 20.0), spawn_cone_deg=0.0, start_att_deg=0.0,
                         rule_zone=10.0, cat_p_max=0.5)
    env.reset(seed=0)
    s = env.sim
    s.set_state(s.pos, -0.3 * s.pos / np.linalg.norm(s.pos), s.q_c, s.omega_c, q_t=s.q_t,
                omega_t=s.omega_t, inertial=False)
    info = env.step(np.zeros(6))[4]
    assert info["violations"]["glide"] == 0.0 and info["cat_delta"] == 0.0


def test_docking_still_works_with_keep_out():
    """The glide tracker still docks face-on with the keep-out check on."""
    from rl_docking.docking6_baseline import make_glide_tracker
    env = Docking6dofEnv(keep_out=True, rule_zone=10.0)
    act = make_glide_tracker(env)
    obs, _ = env.reset(seed=1)
    done = False
    while not done:
        obs, _, term, trunc, info = env.step(act(obs))
        done = term or trunc
    assert info["success"]
