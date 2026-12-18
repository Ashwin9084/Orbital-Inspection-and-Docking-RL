"""Controller-agnostic evaluation.

Anything with act(obs) -> action can be scored here: a PPO or SAC agent now, LQR and MPC in m04,
all on exactly the same episodes. Later this is where docking metrics (success rate, delta-v,
constraint violations) get added.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from rl_docking.envs import make_env


def evaluate(act: Callable[[np.ndarray], np.ndarray], env_id: str, n_episodes: int = 10,
             seed: int = 10_000, env_kwargs: dict | None = None) -> dict[str, float]:
    """Run n_episodes with act(obs) -> action. Episode k uses seed + k, so every controller
    evaluated with the same seed sees the same initial states.

    Always returns eval_return / eval_return_std / eval_length. If the env reports docking
    outcomes in info (CWDocking-v0 does), also returns:
        eval_success, eval_crash, eval_oob   fraction of episodes ending that way
        eval_fuel_cm_s                       mean delta-v per episode
        eval_cone_viol, eval_glide_viol      mean fraction of steps breaking each rule
    Any env can report info["success"] (fraction of episodes whose LAST step succeeded) and
    info["costs"] (per-step costs; eval_<name>_viol = their mean per step).
    """
    env = make_env(env_id, **(env_kwargs or {}))
    returns, lengths, finals, viol = [], [], [], []
    for k in range(n_episodes):
        obs, _ = env.reset(seed=seed + k)
        done, ret, n = False, 0.0, 0
        cost_sum: dict[str, float] = {}
        while not done:
            obs, r, terminated, truncated, info = env.step(act(obs))
            ret += float(r)
            n += 1
            for name, c in info.get("costs", {}).items():
                cost_sum[name] = cost_sum.get(name, 0.0) + float(c)
            done = terminated or truncated
        returns.append(ret)
        lengths.append(n)
        finals.append(info)
        viol.append({name: c / n for name, c in cost_sum.items()})
    env.close()
    out = {"eval_return": float(np.mean(returns)), "eval_return_std": float(np.std(returns)),
           "eval_length": float(np.mean(lengths))}
    if "success" in finals[0]:
        out["eval_success"] = float(np.mean([f["success"] for f in finals]))
    # docking-only outcomes, reported when the env provides them (Pointing-v0 does not)
    if "crash" in finals[0]:
        out["eval_crash"] = float(np.mean([f["crash"] for f in finals]))
        out["eval_oob"] = float(np.mean([f["out_of_bounds"] for f in finals]))
        out["eval_fuel_cm_s"] = float(np.mean([100 * f["fuel"] for f in finals]))
    for name in viol[0]:
        out[f"eval_{name}_viol"] = float(np.mean([v[name] for v in viol]))
    return out
