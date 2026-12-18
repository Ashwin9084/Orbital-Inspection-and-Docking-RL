"""6-DoF docking: evaluate every trained agent and the classical controllers on the same 100 starts.

Agents: every trained run in results/runs/ (still target: <method>_sd<k>; tumbling target, --tumble,
0.005 rad/s: <method>_tumble_sd<k>). Writes results/evaluation[_tumble]_episodes.csv and _table.csv.

    uv run python scripts/evaluate.py [--tumble] [--starts 100]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from render import load_agent  # noqa: E402
from runs import agent_runs  # noqa: E402

from rl_docking.docking6_baseline import make_glide_tracker, make_lqr  # noqa: E402
from rl_docking.envs import make_env  # noqa: E402

SEED0 = 10_000
SPIN = 0.005


def episode(env, act, seed):
    obs, _ = env.reset(seed=seed)
    base = env.unwrapped
    ret, cone, glide, n = 0.0, 0.0, 0.0, 0
    while True:
        obs, r, term, trunc, info = env.step(act(obs))
        ret += r
        cone += info["costs"]["cone"]
        glide += info["costs"]["glide"]
        n += 1
        if term or trunc:
            break
    outcome = ("success" if info["success"] else "crash" if info["crash"]
               else "out_of_bounds" if info["out_of_bounds"] else "timeout")
    return {"outcome": outcome, "return": ret, "fuel_cm_s": 100 * info["fuel"], "time_min": n * base.dt / 60,
            "cone_viol_%": 100 * cone / n, "glide_viol_%": 100 * glide / n, "final_dist_m": info["dist"],
            "contact_speed_cm_s": 100 * info["closing_speed"], "final_err_deg": info["err_deg"]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tumble", action="store_true")
    p.add_argument("--starts", type=int, default=100)
    p.add_argument("--seeds", default="", help="comma-separated training seeds to evaluate (default: all)")
    p.add_argument("--no-classical", action="store_true", help="skip the LQR and tracker baselines")
    p.add_argument("--out", default="", help="output prefix (default results/evaluation[_tumble])")
    args = p.parse_args()
    kw = {"target_spin": SPIN} if args.tumble else {}
    out = args.out or ("results/evaluation_tumble" if args.tumble else "results/evaluation")
    seeds = {int(x) for x in args.seeds.split(",") if x}
    env = make_env("Docking6DoF-v0", **kw)

    methods = {
        "LQR aggressive + PD": make_lqr(env, 1, 0.1, 0.01),
        "LQR balanced + PD": make_lqr(env, 10, 0.1, 0.01),
        "LQR fuel saver + PD": make_lqr(env, 100, 1, 1e-4),
        "glide tracker + PD": make_glide_tracker(env),
    }
    if args.no_classical:
        methods = {}
    rows = []
    for name, act in methods.items():
        for k in range(args.starts):
            rows.append({"method": name, "train_seed": 0, "start": k, **episode(env, act, SEED0 + k)})
        print("done", name, flush=True)

    for label, sd, run in agent_runs(args.tumble):
        if seeds and sd not in seeds:
            continue
        _, agent = load_agent(run, env)
        for k in range(args.starts):
            rows.append({"method": label, "train_seed": sd, "start": k,
                         **episode(env, lambda o: agent.act(o, deterministic=True), SEED0 + k)})
        print("done", label, sd, flush=True)

    df = pd.DataFrame(rows)
    Path("results").mkdir(exist_ok=True)
    df.to_csv(f"{out}_episodes.csv", index=False)
    g = df.groupby("method", sort=False)
    table = pd.DataFrame({
        "seeds": g["train_seed"].nunique(),
        "docked_%": g["outcome"].apply(lambda o: 100 * (o == "success").mean()),
        "crash_%": g["outcome"].apply(lambda o: 100 * (o == "crash").mean()),
        "oob_%": g["outcome"].apply(lambda o: 100 * (o == "out_of_bounds").mean()),
        "timeout_%": g["outcome"].apply(lambda o: 100 * (o == "timeout").mean()),
        "return": g["return"].mean(),
        "fuel_cm_s": g["fuel_cm_s"].mean(),
        "time_min": g["time_min"].mean(),
        "cone_viol_%": g["cone_viol_%"].mean(),
        "glide_viol_%": g["glide_viol_%"].mean(),
    }).round(2)
    table.to_csv(f"{out}_table.csv")
    print(table.to_string())
    if df.method.str.startswith("PPO").any():
        per_seed = df[df.method.str.startswith("PPO")].groupby(["method", "train_seed"]).agg(
            docked=("outcome", lambda o: 100 * (o == "success").mean()), ret=("return", "mean"),
            glide=("glide_viol_%", "mean"), cone=("cone_viol_%", "mean")).round(2)
        print("\nper seed:\n", per_seed.to_string())


if __name__ == "__main__":
    main()
