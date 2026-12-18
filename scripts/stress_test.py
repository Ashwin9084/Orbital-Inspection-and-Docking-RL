"""6-DoF docking stress test: every controller flies the same starts in a perturbed world.

The controllers still believe the nominal model; only the world (or what they sense) changes.
Same seeds for every controller. Agents: every trained run in results/runs/ (see scripts/runs.py).

    uv run python scripts/stress_test.py [--tumble] [--starts 10] [--only "thrust -20%"]

Writes results/stress[_tumble][_<only>].csv; scripts/figures.py makes the table and the chart.
"""

import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from render import load_agent  # noqa: E402
from runs import agent_runs  # noqa: E402

from rl_docking import attitude as att  # noqa: E402
from rl_docking.docking6_baseline import make_glide_tracker, make_lqr  # noqa: E402
from rl_docking.docking6_env import OMEGA_SCALE, Docking6dofEnv  # noqa: E402

SEED0 = 20_000            # different from the evaluation starts (10_000+)
SPIN = 0.005              # tumbling target, as in training
BASE = {"w_fuel": 0.002, "w_torque": 0.002}

# Published SPNv2 errors on SPEED+ real images (synthetic-only training, phi = 3, BN; github.com/tpark94/spnv2):
# lightbox E_T 0.175 m, E_R 6.48 deg, E_pose 0.142; sunlamp E_T 0.225 m, E_R 11.07 deg, E_pose 0.230.
# E_pose = E_R [rad] + E_T / distance, so the mean relative translation error is E_pose - E_R:
# lightbox 0.142 - 0.113 = 2.9 % of range, sunlamp 0.230 - 0.193 = 3.7 % of range.
CAMERA = {"lightbox": (0.029, 6.48), "sunlamp": (0.037, 11.07)}

# Outside the approach cone: keep-out on (hitting the body is a crash) and the cone/glide rules only
# apply within 10 m in front of the port, as in real operations.
OUTSIDE = {"keep_out": True, "rule_zone": 10.0}

SCENARIOS = {
    "none": {},
    "thrust +10%": {"thrust": 1.10},
    "thrust -20%": {"thrust": 0.80},
    "thrust misaligned 5 deg": {"misalign_deg": 5.0},
    "thrusters fail on 10% of steps": {"outage_p": 0.10},
    "reaction wheels -20%": {"torque": 0.80},
    "chaser inertia +20%": {"inertia": 1.20},
    "centre of mass off by 2 cm": {"com_offset": 0.02},
    "nav noise 5 cm, 2 mm/s, 1 deg": {"noise": ("abs", 0.05, 0.002, 1.0, 0.002)},
    "camera-grade pose (SPNv2 lightbox)": {"noise": ("rel", *CAMERA["lightbox"], 0.002, 0.002)},
    "camera-grade pose (SPNv2 sunlamp)": {"noise": ("rel", *CAMERA["sunlamp"], 0.002, 0.002)},
    "start 30-45 m (trained on 10-30 m)": {"env": {"spawn_dist": (30.0, 45.0)}},
    "start 45-60 deg off axis (trained within 30)": {"env": {"spawn_min_deg": 45.0, "spawn_cone_deg": 60.0, **OUTSIDE}},
    "start 85-95 deg off axis (beside the target)": {"env": {"spawn_min_deg": 85.0, "spawn_cone_deg": 95.0, **OUTSIDE}},
    "start 170-180 deg off axis (behind the target)": {"env": {"spawn_min_deg": 170.0, "spawn_cone_deg": 180.0, **OUTSIDE}},
}
TUMBLE_ONLY = {"target spins 1.5x faster than trained": {"env": {"target_spin": 1.5 * SPIN}}}



def rotation(deg, axis=(1.0, 1.0, 1.0)):
    return att.quat_to_matrix(att.quat_from_axis_angle(np.asarray(axis) / np.linalg.norm(axis), np.radians(deg)))


def make_world(sc, tumble, seed):
    """A fresh env with the scenario's physical faults installed under the controller's feet."""
    kw = {**BASE, **({"target_spin": SPIN} if tumble else {}), **sc.get("env", {})}
    env = Docking6dofEnv(**kw)
    sim, rng = env.sim, np.random.default_rng(seed)
    if "inertia" in sc:                                           # the true inertia; nobody is told
        cid = sim.model.body("chaser").id
        sim.model.body_inertia[cid] *= sc["inertia"]
        mujoco.mj_setConst(sim.model, sim.data)                 # MuJoCo caches the mass matrix of simple
        sim.chaser_I = sim.chaser_I * sc["inertia"]               # bodies at compile time: recompute it
    R = rotation(sc.get("misalign_deg", 0.0))
    k_f, k_t = sc.get("thrust", 1.0), sc.get("torque", 1.0)
    p_out = sc.get("outage_p", 0.0)
    com = sc.get("com_offset", 0.0) * np.ones(3) / np.sqrt(3)     # thrust also pushes off-centre
    nominal_step = sim.step

    def faulty_step(force_body, torque_body):
        f = k_f * (R @ force_body) * (rng.random() >= p_out)
        t = k_t * torque_body + np.cross(com, f)
        nominal_step(f, t)

    sim.step = faulty_step
    return env, rng


def sensed(obs, sc, rng, tumble):
    """What the controller sees: the true observation, or one rebuilt from a noisy state estimate."""
    if "noise" not in sc:
        return obs
    mode, pos, vel, ang_deg, rate = sc["noise"]
    r, v = obs[0:3] * 30.0, obs[3:6] * 0.1                         # pos_scale, vel_scale
    dist = np.linalg.norm(r)
    # "rel": mean error = pos x range (camera); "abs": per-axis sigma in metres (3-DoF row).
    # For a 3-D Gaussian the mean error norm is 1.596 sigma, so sigma = mean / 1.596.
    sig_r = pos * dist / 1.596 if mode == "rel" else pos
    sig_a = np.radians(ang_deg) / (1.596 if mode == "rel" else 1.0)
    r = r + rng.normal(0.0, sig_r, 3)
    v = v + rng.normal(0.0, vel, 3)
    d = max(np.linalg.norm(r), 1e-3)
    tilt = rng.normal(0.0, sig_a, 3)
    q = att.canonical(att.quat_mul(obs[10:14], att.quat_from_axis_angle(tilt / max(np.linalg.norm(tilt), 1e-12),
                                                                         np.linalg.norm(tilt))))
    w = obs[14:17] + rng.normal(0.0, rate, 3) / OMEGA_SCALE
    parts = [r / 30.0, v / 0.1, r / d, [np.log(d)], q, w]
    if tumble:
        parts.append(obs[17:20] + rng.normal(0.0, rate, 3) / OMEGA_SCALE)
    return np.concatenate(parts).astype(np.float32)


def episode(sc, tumble, k, make_act):
    env, rng = make_world(sc, tumble, SEED0 + k)
    act = make_act(env)
    obs, _ = env.reset(seed=SEED0 + k)
    n = glide = cone = 0
    done = False
    while not done:
        obs, _, term, trunc, info = env.step(act(sensed(obs, sc, rng, tumble)))
        n += 1
        glide += info["violations"]["glide"] > 0
        cone += info["violations"]["cone"] > 0
        done = term or trunc
    outcome = ("docked" if info["success"] else "crash" if info["crash"]
               else "out of bounds" if info["out_of_bounds"] else "timeout")
    return {"outcome": outcome, "fuel_cm_s": 100 * info["fuel"], "time_min": n / 60,
            "glide_viol_%": 100 * glide / n, "cone_viol_%": 100 * cone / n}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tumble", action="store_true")
    p.add_argument("--starts", type=int, default=10)
    p.add_argument("--only", default="", help="run a single scenario (by name)")
    p.add_argument("--exclude", default="PPO + SCoCaT:2",
                   help="method:seed pairs that never learned (tumbling target only), comma-separated")
    args = p.parse_args()
    scenarios = {**SCENARIOS, **(TUMBLE_ONLY if args.tumble else {})}
    if args.only:
        scenarios = {args.only: scenarios[args.only]}
    excluded = set(filter(None, args.exclude.split(","))) if args.tumble else set()

    controllers = {"LQR balanced + PD": lambda env: make_lqr(env, 10, 0.1, 0.01),
                   "glide tracker + PD": lambda env: make_glide_tracker(env)}
    dims_env = Docking6dofEnv(**BASE, **({"target_spin": SPIN} if args.tumble else {}))
    suffix = "_tumble" if args.tumble else ""
    for label, sd, run in agent_runs(args.tumble):
        if f"{label}:{sd}" in excluded:
            continue
        _, agent = load_agent(run, dims_env)
        controllers[f"{label} sd{sd}"] = (lambda a: lambda env: lambda o: a.act(o, deterministic=True))(agent)

    rows = []
    for name, sc in scenarios.items():
        for method, make_act in controllers.items():
            for k in range(args.starts):
                rows.append({"scenario": name, "method": method, "start": k, **episode(sc, args.tumble, k, make_act)})
        print("done", name, flush=True)
    tag = "_" + "".join(c if c.isalnum() else "_" for c in args.only) if args.only else ""
    out = f"results/stress{suffix}{tag}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print("wrote", out)


if __name__ == "__main__":
    main()
