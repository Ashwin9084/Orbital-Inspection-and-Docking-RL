"""6-DoF docking GIF, rendered by MuJoCo: several controllers fly the same start side by side.

The translucent ghost is the docked pose (where the chaser has to end up); the red ring and probe are
the two docking ports. Under each panel: distance to the port, closing speed, attitude error, outcome.

    uv run python scripts/animate.py [--tumble] [--run results/runs/ppo_scocat_sd2] [--seed 10003]
"""

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")  # headless rendering (WSL)

import imageio.v2 as imageio  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from render import load_agent  # noqa: E402

from rl_docking import attitude as att  # noqa: E402
from rl_docking.docking6_baseline import make_glide_tracker, make_lqr  # noqa: E402
from rl_docking.envs import make_env  # noqa: E402

W, H, BAR = 420, 340, 74
EVERY = 8          # render every 8th step (8 s of flight per frame)
FPS = 15


def font(size):
    for name in ("DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


F_TITLE, F_TEXT = font(17), font(14)


def place_ghost(env):
    """Put the ghost chaser at the docked pose: goal orientation, ports touching."""
    s = env.sim
    q_goal = env._goal_quat()
    port_t = att.quat_to_matrix(s.q_t) @ s.target_port_body
    pos = port_t - att.quat_to_matrix(q_goal) @ s.chaser_port_body
    mid = s.model.body("ghost").mocapid[0]
    s.data.mocap_pos[mid] = pos
    s.data.mocap_quat[mid] = q_goal
    mujoco.mj_forward(s.model, s.data)


def camera(env):
    """Free camera looking at the middle of chaser and target, pulled back with their separation."""
    s = env.sim
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    mid = 0.5 * (s.pos + np.zeros(3))
    sep = np.linalg.norm(s.pos)
    cam.lookat[:] = mid
    cam.distance = max(6.0, 1.2 * sep + 4.0)
    cam.azimuth, cam.elevation = 150.0, -18.0      # three-quarter view of the port face
    return cam


def run_episode(env, act, seed, renderer):
    obs, _ = env.reset(seed=seed)
    base = env.unwrapped
    frames, status = [], []
    t, outcome, info = 0, "", {}
    while True:
        if t % EVERY == 0:
            place_ghost(base)
            renderer.update_scene(base.sim.data, camera=camera(base))
            frames.append(renderer.render().copy())
            r, v = base._rel_port()
            status.append((t, np.linalg.norm(r), 100 * v[0],
                           np.degrees(att.attitude_error_angle(att.IDENTITY, base._att_error())), ""))
        obs, _, term, trunc, info = env.step(act(obs))
        t += 1
        if term or trunc:
            outcome = ("DOCKED" if info["success"] else "CRASH" if info["crash"]
                       else "OUT OF BOUNDS" if info["out_of_bounds"] else "TIME OUT")
            place_ghost(base)
            renderer.update_scene(base.sim.data, camera=camera(base))
            frames.append(renderer.render().copy())
            status.append((t, info["dist"], 100 * info["closing_speed"], info["err_deg"], outcome))
            return frames, status


def panel(frame, title, st, colour):
    t, dist, closing, err, outcome = st
    img = Image.new("RGB", (W, H + BAR), (250, 250, 250))
    img.paste(Image.fromarray(frame), (0, 0))
    d = ImageDraw.Draw(img)
    d.text((10, 8), title, fill=colour, font=F_TITLE)
    d.text((10, H + 8), f"t = {t // 60:2d} min {t % 60:02d} s    port distance {dist:5.2f} m", fill=(25, 25, 25), font=F_TEXT)
    d.text((10, H + 28), f"closing {closing:5.2f} cm/s    attitude error {err:4.1f} deg", fill=(25, 25, 25), font=F_TEXT)
    if outcome:
        good = outcome == "DOCKED"
        d.text((10, H + 48), outcome, fill=(0, 140, 70) if good else (200, 40, 40), font=F_TITLE)
    return img


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tumble", action="store_true")
    p.add_argument("--run", type=Path, default=None, help="a PPO run directory (optional)")
    p.add_argument("--seed", type=int, default=10_003)
    p.add_argument("--out", default=None)
    args = p.parse_args()
    kw = {"target_spin": 0.005} if args.tumble else {}

    entries = []
    if args.run is not None:
        env = make_env("Docking6DoF-v0", **kw)
        _, agent = load_agent(args.run, env)
        tag = args.run.name.rsplit("_sd", 1)[0]
        label = "PPO + SCoCaT" if "scocat" in tag else "PPO + CaT" if "cat" in tag else "PPO"
        entries.append((label, env, lambda o: agent.act(o, deterministic=True), (37, 125, 224)))
    env = make_env("Docking6DoF-v0", **kw)
    entries.append(("glide-slope tracker + PD", env, make_glide_tracker(env), (0, 150, 110)))
    env = make_env("Docking6DoF-v0", **kw)
    entries.append(("LQR (balanced) + PD", env, make_lqr(env, 10, 0.1, 0.01), (220, 110, 30)))

    runs = []
    for title, env, act, colour in entries:
        renderer = mujoco.Renderer(env.unwrapped.sim.model, H, W)
        frames, status = run_episode(env, act, args.seed, renderer)
        renderer.close()
        runs.append((title, frames, status, colour))
        print(f"{title}: {status[-1][4]} after {status[-1][0]} s", flush=True)

    n = max(len(f) for _, f, _, _ in runs)
    out_frames = []
    for k in range(n + 2 * FPS):                       # hold the last frame for 2 s
        row = Image.new("RGB", (W * len(runs), H + BAR), (255, 255, 255))
        for j, (title, frames, status, colour) in enumerate(runs):
            i = min(k, len(frames) - 1)
            row.paste(panel(frames[i], title, status[i], colour), (j * W, 0))
        out_frames.append(np.asarray(row))
    name = args.out or ("results/media/docking_tumbling.gif" if args.tumble else "results/media/docking.gif")
    Path(name).parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(name, out_frames, duration=1 / FPS, loop=0)
    print("wrote", name, f"({len(out_frames)} frames)")


if __name__ == "__main__":
    main()
