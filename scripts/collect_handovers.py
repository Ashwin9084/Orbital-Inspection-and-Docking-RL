"""Fly the inspector from many starts and save the chaser's state at each handover (the step the
inspection completes): position, velocity, attitude and spin, LVLH-relative. The docking agent is then
fine-tuned from these states (env option start_states). Starts are seeds 100000+, not the evaluation's.

    uv run python scripts/collect_handovers.py runs/<inspector run> --n 250 --part 0
"""

import argparse
from pathlib import Path

import numpy as np

import eval_inspect_dock as E
from rl_docking.envs import make_env


def main():
    p = argparse.ArgumentParser()
    p.add_argument("inspector", type=Path)
    p.add_argument("--n", type=int, default=250)
    p.add_argument("--part", type=int, default=0)
    a = p.parse_args()
    ins = E.load(a.inspector, 24)
    env = make_env("Docking6DoF-v0", spawn_min_deg=0.0, spawn_cone_deg=180.0, **E.KW)
    u = env.unwrapped
    keep = {"pos": [], "vel": [], "q": [], "omega": []}
    for k in range(a.n):
        obs, _ = env.reset(seed=100_000 + a.part * a.n + k)
        for _ in range(4000):
            if u._inspected():
                s = u.sim
                for key, v in zip(keep, (s.pos, s.vel, s.q_c, s.omega_c)):
                    keep[key].append(np.array(v))
                break
            obs, _, te, tr, _ = env.step(ins.act(obs, deterministic=True))
            if te or tr:
                break
    out = Path("results/inspect_dock") / f"handovers_{a.inspector.name.split('_ppo_', 1)[-1][:17]}_part{a.part}.npz"
    np.savez(out, **{k: np.array(v) for k, v in keep.items()})
    print(out, len(keep["pos"]), "handovers from", a.n, "starts")


if __name__ == "__main__":
    main()
