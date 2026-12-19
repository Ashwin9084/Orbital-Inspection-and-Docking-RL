"""Fly-around GIFs, rendered by MuJoCo: trained agents start in front of, beside or behind the target,
fly round it and dock. The camera looks side-on to the plane of the manoeuvre, a trail marks the path
flown, the translucent ghost is the docked pose, the red ring and probe are the two docking ports.

    # PPO + CaT from three start directions
    uv run python scripts/animate_flyaround.py --runs results/runs/ppo_cat_sd0 --bands 0-30 70-110 150-180
    # plain PPO vs PPO + CaT from the same start behind the target
    uv run python scripts/animate_flyaround.py --runs results/runs/ppo_sd0 results/runs/ppo_cat_sd0 --bands 150-180

Starts are searched from --seed upwards until every CaT/SCoCaT panel docks (and, when comparing, the
first agent does not), so the GIF shows a typical success next to a typical failure.
"""

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")  # headless rendering (WSL)

import imageio.v2 as imageio  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from animate import BAR, F_TEXT, F_TITLE, FPS, H, W, place_ghost  # noqa: E402
from render import load_agent  # noqa: E402

from rl_docking import attitude as att  # noqa: E402
from rl_docking.envs import make_env  # noqa: E402

EVERY = 6          # render every 6th step (6 s of flight per frame)
KW = dict(keep_out=True, rule_zone=10.0, progress_mode="around", guide_obs=True, max_steps=3000)
COLOURS = {"PPO": (220, 110, 30), "PPO + CaT": (37, 125, 224), "PPO + SCoCaT": (120, 60, 200)}


def label(run: Path):
    tag = run.name.rsplit("_sd", 1)[0]
    return "PPO + SCoCaT" if "scocat" in tag else "PPO + CaT" if "cat" in tag else "PPO"


def path_camera(path):
    """Fixed camera looking face-on at the plane that best fits the path flown (and the target centre),
    so the route round the target is seen side-on rather than end-on."""
    pts = np.vstack([path, np.zeros((1, 3))])
    centre = pts.mean(axis=0)
    n = np.linalg.svd(pts - centre)[2][-1]            # direction of least spread = plane normal
    if n[2] < 0:                                       # look slightly from above
        n = -n
    flat = (pts - centre) - np.outer((pts - centre) @ n, n)     # the path projected onto the plane
    span = np.ptp(flat, axis=0).max()
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = centre + 0.5 * (flat.min(axis=0) + flat.max(axis=0))   # middle of the path's box
    cam.distance = 1.6 * span + 6.0
    fwd = -n
    cam.azimuth = np.degrees(np.arctan2(fwd[1], fwd[0]))
    cam.elevation = np.degrees(np.arcsin(np.clip(fwd[2], -1, 1)))
    return cam


def add_trail(scene, points, rgba):
    for p in points:
        if scene.ngeom >= scene.maxgeom:
            break
        mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                            np.array([0.09, 0, 0]), np.asarray(p, float), np.eye(3).flatten(),
                            np.asarray(rgba, np.float32))
        scene.ngeom += 1


def run_episode(env, act, seed, renderer=None, colour=(37, 125, 224), cam=None):
    """One episode; renders frames only when a renderer is given (the seed search and the dry run for
    the camera run without). Returns the outcome, frames, status lines and the path flown."""
    obs, _ = env.reset(seed=seed)
    base = env.unwrapped
    rgba = [c / 255 for c in colour] + [0.9]
    trail, frames, status, t = [], [], [], 0
    while True:
        if t % 3 == 0:
            trail.append(base.sim.pos.copy())
        if renderer and t % EVERY == 0:
            frames.append(render(base, renderer, cam, trail, rgba))
            r, v = base._rel_port()
            status.append((t, np.linalg.norm(r), 100 * v[0], ""))
        obs, _, term, trunc, info = env.step(act(obs))
        t += 1
        if term or trunc:
            outcome = ("DOCKED" if info["success"] else "CRASH" if info["crash"]
                       else "OUT OF BOUNDS" if info["out_of_bounds"] else "TIME OUT")
            if renderer:
                frames.append(render(base, renderer, cam, trail, rgba))
                status.append((t, info["dist"], 100 * info["closing_speed"], outcome))
            return outcome, frames, status, np.array(trail)


def render(base, renderer, cam, trail, rgba):
    place_ghost(base)
    renderer.update_scene(base.sim.data, camera=cam)
    add_trail(renderer.scene, trail, rgba)
    return renderer.render().copy()


def panel(frame, title, sub, st, colour):
    t, dist, closing, outcome = st
    img = Image.new("RGB", (W, H + BAR), (250, 250, 250))
    img.paste(Image.fromarray(frame), (0, 0))
    d = ImageDraw.Draw(img)
    d.text((10, 8), title, fill=colour, font=F_TITLE)
    d.text((10, 30), sub, fill=(200, 200, 205), font=F_TEXT)
    d.text((10, H + 8), f"t = {t // 60:2d} min {t % 60:02d} s    port distance {dist:5.2f} m", fill=(25, 25, 25), font=F_TEXT)
    d.text((10, H + 28), f"closing speed {closing:5.2f} cm/s", fill=(25, 25, 25), font=F_TEXT)
    if outcome:
        d.text((10, H + 48), outcome, fill=(0, 140, 70) if outcome == "DOCKED" else (200, 40, 40), font=F_TITLE)
    return img


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, nargs="+", required=True)
    p.add_argument("--bands", nargs="+", default=["150-180"], help="start angle bands off the port axis, deg")
    p.add_argument("--dist", type=float, nargs=2, default=[12.0, 15.0], help="start distance range, m")
    p.add_argument("--seed", type=int, default=20_000)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    # panels: one per (run, band); a comparison (several runs) uses one band, all on the same start
    specs = [(run, band) for band in a.bands for run in a.runs]
    agents = {}
    for run in a.runs:
        env = make_env("Docking6DoF-v0", **KW)
        agents[run] = load_agent(run, env)[1]

    def make(band):
        lo, hi = map(float, band.split("-"))
        return make_env("Docking6DoF-v0", spawn_min_deg=lo, spawn_cone_deg=hi, spawn_dist=tuple(a.dist), **KW)

    def policy(run):
        return lambda o: agents[run].act(o, deterministic=True)

    compare = len(a.runs) > 1
    seeds = {}
    for band in a.bands:
        for seed in range(a.seed, a.seed + 200):
            outs = [run_episode(make(band), policy(run), seed)[0] for run in a.runs]
            ok = outs[-1] == "DOCKED" and (not compare or outs[0] != "DOCKED")
            if ok:
                seeds[band] = seed
                print(f"band {band}: seed {seed} -> {outs}", flush=True)
                break
        else:
            raise SystemExit(f"no start found in band {band}")

    panels = []
    for run, band in specs:
        env = make(band)
        renderer = mujoco.Renderer(env.unwrapped.sim.model, H, W)
        renderer.scene.maxgeom = max(renderer.scene.maxgeom, 3000)
        colour = COLOURS[label(run)]
        cam = path_camera(run_episode(make(band), policy(run), seeds[band])[3])    # dry run: the path
        outcome, frames, status, _ = run_episode(env, policy(run), seeds[band], renderer, colour, cam)
        renderer.close()
        lo, hi = band.split("-")
        side = "in front" if float(hi) <= 45 else "behind the target" if float(lo) >= 135 else "beside the target"
        panels.append((label(run), f"start {side}", frames, status, colour))
        print(f"{label(run)} {band}: {outcome} after {status[-1][0]} s", flush=True)

    n = max(len(frames) for _, _, frames, _, _ in panels)
    out = []
    for k in range(n + 2 * FPS):                       # hold the last frame for 2 s
        row = Image.new("RGB", (W * len(panels), H + BAR), (255, 255, 255))
        for j, (title, sub, frames, status, colour) in enumerate(panels):
            i = min(k, len(frames) - 1)
            row.paste(panel(frames[i], title, sub, status[i], colour), (j * W, 0))
        out.append(np.asarray(row))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(a.out, out, duration=1 / FPS, loop=0)
    print("wrote", a.out, f"({len(out)} frames)")


if __name__ == "__main__":
    main()
