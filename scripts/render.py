"""Render one deterministic evaluation episode of a saved run as a GIF.

    uv run scripts/render.py runs/HalfCheetah-v5_sac_default_sd1_<time>      # -> results/media/<run name>.gif
    uv run scripts/render.py runs/<run> --random                             # random policy, for comparison
"""

from __future__ import annotations

import argparse
import importlib
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")  # headless MuJoCo rendering (needed on WSL)

import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw

from rl_docking.envs import make_env, space_dims
from rl_docking.train import ALGOS

MAX_FRAMES, WIDTH, FOOTER = 300, 320, 26


def load_agent(run_dir: Path, env):
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    module = importlib.import_module(ALGOS[cfg["algo"]])
    agent_cls = {"sac": "SACAgent", "ppo": "PPOAgent"}[cfg["algo"]]
    obs_dim, act_dim = space_dims(env)
    agent = getattr(module, agent_cls)(obs_dim, act_dim, cfg, torch.device("cpu"))
    agent.load_state_dict(torch.load(run_dir / "agent.pt", map_location="cpu"))
    return cfg, agent


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("run_dir", type=Path)
    p.add_argument("--random", action="store_true")
    p.add_argument("--seed", type=int, default=10_000)
    args = p.parse_args()

    cfg = yaml.safe_load((args.run_dir / "config.yaml").read_text())
    try:  # MuJoCo locomotion models define a "track" camera that follows the body
        env = make_env(cfg["env_id"], render=True, camera_name="track")
    except TypeError:
        env = make_env(cfg["env_id"], render=True)
    if args.random:
        act, name = (lambda o: env.action_space.sample()), f"{cfg['env_id']}_random"
        env.action_space.seed(args.seed)
    else:
        _, agent = load_agent(args.run_dir, env)
        act, name = (lambda o: agent.act(o, deterministic=True)), args.run_dir.name

    obs, _ = env.reset(seed=args.seed)
    frames, ret, done = [], 0.0, False
    while not done:
        frames.append(env.render())
        obs, r, terminated, truncated, _ = env.step(act(obs))
        ret += float(r)
        done = terminated or truncated
    fps = env.metadata.get("render_fps", 30)

    k = max(1, -(-len(frames) // MAX_FRAMES))
    caption = f"{'random' if args.random else cfg['algo']} | return {ret:.0f}"
    out = []
    for i in range(0, len(frames), k):
        img = Image.fromarray(frames[i])
        img = img.resize((WIDTH, round(img.height * WIDTH / img.width)))
        canvas = Image.new("RGB", (img.width, img.height + FOOTER), "white")
        canvas.paste(img, (0, 0))
        speed = f" | {k}x speed" if k > 1 else ""
        ImageDraw.Draw(canvas).text((6, img.height + 7), f"{caption} | step {i + 1}{speed}", fill=(60, 60, 60))
        out.append(canvas)
    path = Path("results/media") / f"{name}.gif"
    path.parent.mkdir(parents=True, exist_ok=True)
    out[0].save(path, save_all=True, append_images=out[1:], duration=round(1000 * k / fps), loop=0)
    print(f"return {ret:.1f}, {len(frames)} steps -> {path}")


if __name__ == "__main__":
    main()
