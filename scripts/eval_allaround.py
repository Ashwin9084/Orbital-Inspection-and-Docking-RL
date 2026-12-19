"""Evaluate finished all-around runs on the real task: still target, 10-30 m, real docking limits,
starts in four bands of angle off the port axis (in front ... directly behind), the same starts for
every run. Final weights (agent.pt) and, if present, the best weights (agent_best.pt).

Writes results/allaround/<run>_<weights>.csv (one row per episode) and appends a line per band to
results/allaround/summary.csv. Runs without agent.pt (still training, or stopped) are skipped, and so
are runs already in the summary.

    uv run python scripts/eval_allaround.py [run_dir ...] [--starts 100]
"""

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from render import load_agent  # noqa: E402

from rl_docking.envs import make_env  # noqa: E402

OUT = Path("results/allaround")
BANDS = [(0, 30), (30, 90), (90, 150), (150, 180)]
KW = dict(keep_out=True, rule_zone=10.0, progress_mode="around", guide_obs=True, max_steps=3000,
          w_fuel=0.002, w_torque=0.002, w_time=0.003)
SEED0 = 80_000


def episode(env, agent, seed):
    obs, _ = env.reset(seed=seed)
    n = glide = cone = zone = 0
    while True:
        obs, _, te, tr, info = env.step(agent.act(obs, deterministic=True))
        n += 1
        glide += info["costs"]["glide"]
        cone += info["costs"]["cone"]
        if te or tr:
            break
    outcome = ("docked" if info["success"] else "crash" if info["crash"]
               else "out_of_bounds" if info["out_of_bounds"] else "timeout")
    dt = env.unwrapped.dt if hasattr(env.unwrapped, "dt") else 1.0
    return {"outcome": outcome, "time_min": n * dt / 60, "fuel_cm_s": 100 * info["fuel"],
            "glide_steps": glide, "cone_steps": cone}


def evaluate(run: Path, weights: str, starts: int):
    # load_agent reads <run>/agent.pt: point it at the chosen weights through a temporary copy
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        shutil.copy(run / "config.yaml", tmp / "config.yaml")
        shutil.copy(run / weights, tmp / "agent.pt")
        rows = []
        for lo, hi in BANDS:
            env = make_env("Docking6DoF-v0", spawn_min_deg=lo, spawn_cone_deg=hi, **KW)
            _, agent = load_agent(tmp, env)
            for k in range(starts):
                rows.append({"band": f"{lo}-{hi}", "start": k, **episode(env, agent, SEED0 + k)})
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="*", type=Path)
    p.add_argument("--starts", type=int, default=100)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    summary = OUT / "summary.csv"
    done = set(pd.read_csv(summary)["run"] + "/" + pd.read_csv(summary)["weights"]) if summary.exists() else set()
    runs = a.runs or sorted(Path("runs").glob("*allaround_*"))
    for run in runs:
        if not (run / "agent.pt").exists():
            continue
        name = run.name.split("_ppo_", 1)[-1]                # e.g. allaround_cat_sd0_20261219_052446
        for weights in ["agent.pt", "agent_best.pt"]:
            if not (run / weights).exists() or f"{name}/{weights}" in done:
                continue
            df = evaluate(run, weights, a.starts)
            df.to_csv(OUT / f"{name}_{weights[:-3]}.csv", index=False)
            g = df.groupby("band", sort=False)
            s = pd.DataFrame({
                "run": name, "weights": weights, "band": list(g.groups),
                "docked": g.outcome.apply(lambda o: (o == "docked").mean()).values,
                "crash": g.outcome.apply(lambda o: (o == "crash").mean()).values,
                "out_of_bounds": g.outcome.apply(lambda o: (o == "out_of_bounds").mean()).values,
                "timeout": g.outcome.apply(lambda o: (o == "timeout").mean()).values,
                "time_min": g.time_min.mean().values, "fuel_cm_s": g.fuel_cm_s.mean().values,
                "glide_steps": g.glide_steps.mean().values, "cone_steps": g.cone_steps.mean().values})
            s.to_csv(summary, mode="a", header=not summary.exists(), index=False)
            print(s.round(2).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
