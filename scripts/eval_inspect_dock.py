"""Inspect, then dock: the inspector flies until every point of the target has been seen, then the
stage-1 PPO + CaT agent takes over and docks. One episode, one environment: the switch is the only
hand-written rule.

The environment runs with inspection on (dock counts only after full coverage) and the inspector's
settings (starts 30-50 m out, viewing spots 12 m out). Once the inspection is complete the environment's
first 20 observation numbers are exactly the stage-1 observation (the 4 inspection numbers come last,
and the arrow points at the port again), so the docking agent sees what it was trained on.

Writes results/inspect_dock/<inspector run>.csv (one row per episode) and prints a summary per band.

    uv run python scripts/eval_inspect_dock.py runs/<inspector run> [--starts 50]
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from rl_docking.algos.ppo import PPOAgent
from rl_docking.envs import make_env

DOCKER = Path("results/runs/allaround_cat_sd1")         # stage-1 PPO + CaT, seed 1 (96.8 % docked)
BANDS = [(0, 30), (30, 90), (90, 150), (150, 180)]
KW = dict(keep_out=True, rule_zone=10.0, progress_mode="around", guide_obs=True, inspect=True,
          spawn_dist=(30.0, 50.0), view_dist=12.0, max_dist=100.0, w_inspect=10.0, max_steps=7000,  # 4000 + 3000
          w_fuel=0.002, w_torque=0.002, w_time=0.003)
SEED0 = 70_000
OUT = Path("results/inspect_dock")


def env_kw(inspector: Path) -> dict:
    """KW plus the inspector's own camera settings (motion blur), so it is judged by the rules it trained on."""
    cfg = yaml.safe_load(open(inspector / "config.yaml"))
    own = cfg.get("eval_env_kwargs", {})
    return {**KW, **{k: own[k] for k in ("view_spin_max", "auto_point", "handover_speed", "inspect_dwell") if k in own}}


def load(run: Path, obs_dim: int, weights: str = "agent.pt") -> PPOAgent:
    cfg = yaml.safe_load(open(run / "config.yaml"))
    agent = PPOAgent(obs_dim, 6, cfg, "cpu")
    agent.load_state_dict(torch.load(run / weights, map_location="cpu"))
    return agent


def episode(env, inspector, docker, seed, inspect_limit=4000):
    u = env.unwrapped
    obs, _ = env.reset(seed=seed)
    n = t_inspect = 0
    fuel_inspect = 0.0
    phase = "inspect"
    handover, handover_speed, handover_att = np.nan, np.nan, np.nan
    spins, speeds = [], []                                            # during the inspection
    while True:
        if phase == "inspect" and u._inspected():
            phase, t_inspect, fuel_inspect = "dock", n, u.fuel        # the switch
            handover = float(np.linalg.norm(u.sim.pos))               # chaser centre to target centre [m]
            handover_speed = float(np.linalg.norm(u.sim.vel))         # [m/s]
            handover_att = float(np.degrees(u._err()))                # [deg] off the docking attitude
        if phase == "inspect" and n >= inspect_limit:
            break                                                     # inspection ran out of time
        a = inspector.act(obs, deterministic=True) if phase == "inspect" else docker.act(obs[:20], deterministic=True)
        obs, _, te, tr, info = env.step(a)
        n += 1
        if phase == "inspect":
            spins.append(np.linalg.norm(u.sim.omega_c))
            speeds.append(np.linalg.norm(u.sim.vel))
        if te or tr:
            break
    outcome = ("docked" if info["success"] else "touched_port" if info["early_dock"] else "crash" if info["crash"]
               else "out_of_bounds" if info["out_of_bounds"] else "timeout")
    if phase == "inspect" and outcome in ("docked", "timeout"):
        outcome = "inspection_timeout"
    return {"outcome": outcome, "phase": phase, "coverage": info["coverage"], "handover_m": handover, "handover_speed": handover_speed, "handover_att_deg": handover_att,
            "inspect_spin": float(np.mean(spins)) if spins else np.nan,
            "inspect_speed": float(np.mean(speeds)) if speeds else np.nan,
            "inspect_min": (t_inspect if phase == "dock" else n) / 60, "dock_min": (n - t_inspect) / 60 if phase == "dock" else 0.0,
            "fuel_inspect_cm_s": 100 * (fuel_inspect if phase == "dock" else u.fuel),
            "fuel_dock_cm_s": 100 * (u.fuel - fuel_inspect) if phase == "dock" else 0.0}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("inspector", type=Path)
    p.add_argument("--weights", default="agent.pt")
    p.add_argument("--starts", type=int, default=50)
    p.add_argument("--docker", type=Path, default=DOCKER, help="docking agent run (20 observation numbers)")
    p.add_argument("--view-spin-max", type=float, default=None, help="override the motion-blur limit [rad/s]")
    a = p.parse_args()
    inspector, docker = load(a.inspector, 24, a.weights), load(a.docker, 20)
    rows = []
    kw = env_kw(a.inspector)
    if a.view_spin_max is not None:
        kw["view_spin_max"] = a.view_spin_max
    for lo, hi in BANDS:
        env = make_env("Docking6DoF-v0", spawn_min_deg=lo, spawn_cone_deg=hi, **kw)
        for k in range(a.starts):
            rows.append({"band": f"{lo}-{hi}", "start": k, **episode(env, inspector, docker, SEED0 + k)})
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    blur = "" if a.view_spin_max is None else f"__blur{a.view_spin_max:g}"
    df.to_csv(OUT / f"{a.inspector.name}_{a.weights[:-3]}__{a.docker.name}{blur}.csv", index=False)
    g = df.groupby("band", sort=False)
    print(pd.DataFrame({
        "inspected": g.phase.apply(lambda s: (s == "dock").mean()),
        "docked": g.outcome.apply(lambda s: (s == "docked").mean()),
        "coverage": g.coverage.mean(),
        "handover_m": g.handover_m.mean(), "handover_cm_s": 100 * g.handover_speed.mean(), "handover_deg": g.handover_att_deg.mean(), "inspect_min": g.inspect_min.mean(), "dock_min": g.dock_min.mean(),
        "fuel_inspect_cm_s": g.fuel_inspect_cm_s.mean(), "fuel_dock_cm_s": g.fuel_dock_cm_s.mean(),
        "spin_rad_s": g.inspect_spin.mean(), "speed_cm_s": 100 * g.inspect_speed.mean(),
    }).round(2).to_string())
    print(df.outcome.value_counts().to_string())


if __name__ == "__main__":
    main()
