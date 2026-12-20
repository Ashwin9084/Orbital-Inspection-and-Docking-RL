"""Inspect, then dock, as a GIF rendered by MuJoCo. Left: the whole flight (trail, and a line along the
camera's view). Right: a close-up of the target turning slowly, its surface points grey until the camera
has seen them, then green. The inspector flies until every point is green; then the docking agent docks.

    uv run python scripts/animate_inspect_dock.py --inspector results/runs/inspector_ppo_sd0 \
        --docker results/runs/dock_handover_cat_sd0 --band 150-180 --out results/media/inspect_dock.gif

The start is searched from --seed upwards until the whole episode ends docked.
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
import eval_inspect_dock as E  # noqa: E402
from animate import BAR, F_TEXT, F_TITLE, FPS, H, W, place_ghost  # noqa: E402
from animate_flyaround import path_camera  # noqa: E402

from rl_docking import attitude as att  # noqa: E402
from rl_docking.envs import make_env  # noqa: E402

EVERY = 8                                   # one frame per 8 s of flight
INSPECT = (120, 60, 200)                    # purple: the inspector
DOCK = (37, 125, 224)                       # blue: the docking agent (PPO + CaT)
TRAIL_INSPECT, TRAIL_DOCK = (0.80, 0.62, 1.0, 1.0), (0.45, 0.78, 1.0, 1.0)   # light, to show on black
DOCK_LABEL = "PPO + CaT"
INSPECT_LABEL = "PPO"
SEEN, UNSEEN = (0.15, 0.80, 0.35, 1.0), (0.80, 0.80, 0.85, 1.0)


def add_points(scene, env):
    """The inspector's surface points, just outside the target's faces: green once seen."""
    ins = env.inspector
    Rt = att.quat_to_matrix(env.sim.q_t)
    for p, n, seen in zip(ins.points, ins.normals, ins.seen):
        if scene.ngeom >= scene.maxgeom:
            break
        mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.09, 0, 0]),
                            Rt @ (p + 0.05 * n), np.eye(3).flatten(), np.array(SEEN if seen else UNSEEN, np.float32))
        scene.ngeom += 1


def add_trail(scene, points, rgba, size=0.3):
    for p in points:
        if scene.ngeom >= scene.maxgeom:
            break
        mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([size, 0, 0]),
                            np.asarray(p, float), np.eye(3).flatten(), np.array(rgba, np.float32))
        scene.ngeom += 1


def add_view_line(scene, env, length=6.0):
    """A thin line from the camera along its view, so you can see where it is looking."""
    if scene.ngeom >= scene.maxgeom:
        return
    c, axis = env._camera()
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).flatten(),
                        np.array([1.0, 0.85, 0.1, 0.9], np.float32))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.06, c, c + length * axis)
    scene.ngeom += 1


def run(env, inspector, docker, seed, renders=None):
    """One inspect-then-dock episode. With renders=(renderer, wide_cam), also returns the frames."""
    u = env.unwrapped
    obs, _ = env.reset(seed=seed)
    phase, t, trail, frames, status = "inspect", 0, [], [], []
    while True:
        if phase == "inspect" and u._inspected():
            phase = "dock"
        if t % 3 == 0:
            trail.append((u.sim.pos.copy(), phase))
        if renders and t % EVERY == 0:
            frames.append(draw(u, renders, trail, t))
            status.append((t, u.inspector.coverage, phase, ""))
        a = inspector.act(obs, deterministic=True) if phase == "inspect" else docker.act(obs[:20], deterministic=True)
        obs, _, te, tr, info = env.step(a)
        t += 1
        if te or tr or (phase == "inspect" and t >= 4000):
            outcome = ("DOCKED" if info["success"] else "CRASH" if info["crash"] or info["early_dock"]
                       else "OUT OF BOUNDS" if info["out_of_bounds"] else "TIME OUT")
            if renders:
                frames.append(draw(u, renders, trail, t))
                status.append((t, u.inspector.coverage, phase, outcome))
            return outcome, frames, status, np.array([p for p, _ in trail])


def draw(u, renders, trail, t):
    renderer, wide = renders
    place_ghost(u)
    # left: the whole flight
    renderer.update_scene(u.sim.data, camera=wide)
    for ph, col in (("inspect", TRAIL_INSPECT), ("dock", TRAIL_DOCK)):
        add_trail(renderer.scene, [p for p, q in trail if q == ph], col)
    add_view_line(renderer.scene, u)
    add_points(renderer.scene, u)
    left = renderer.render().copy()
    # right: close-up of the target, turning slowly so all six faces come round
    close = mujoco.MjvCamera()
    close.type = mujoco.mjtCamera.mjCAMERA_FREE
    close.lookat[:] = 0.0
    close.distance = 9.0
    close.azimuth = (t * 0.12) % 360
    close.elevation = -25.0 if (t // 1500) % 2 == 0 else 25.0
    renderer.update_scene(u.sim.data, camera=close)
    add_points(renderer.scene, u)
    right = renderer.render().copy()
    return left, right


def panel(frames, st, title_l, title_r):
    t, cov, phase, outcome = st
    img = Image.new("RGB", (2 * W, H + BAR), (250, 250, 250))
    img.paste(Image.fromarray(frames[0]), (0, 0))
    img.paste(Image.fromarray(frames[1]), (W, 0))
    d = ImageDraw.Draw(img)
    d.text((10, 8), title_l, fill=(235, 235, 240), font=F_TITLE)
    d.text((W + 10, 8), title_r, fill=(235, 235, 240), font=F_TITLE)
    col = INSPECT if phase == "inspect" else DOCK
    who = f"INSPECTING  (inspector: {INSPECT_LABEL})" if phase == "inspect" else f"DOCKING  (docking agent: {DOCK_LABEL})"
    d.text((10, H + 8), who, fill=col, font=F_TITLE)
    d.text((10, H + 32), f"t = {t // 60:2d} min {t % 60:02d} s    surface seen {100 * cov:5.1f} %", fill=(25, 25, 25), font=F_TEXT)
    if outcome:
        d.text((W + 220, H + 30), outcome, fill=(0, 140, 70) if outcome == "DOCKED" else (200, 40, 40), font=F_TITLE)
    return np.asarray(img)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--inspector", type=Path, required=True)
    p.add_argument("--docker", type=Path, default=E.DOCKER)
    p.add_argument("--band", default="150-180", help="start angle band off the port axis, deg")
    p.add_argument("--seed", type=int, default=20_000)
    p.add_argument("--dock-label", default="PPO + CaT", help="docking agent's name in the status bar")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    global DOCK_LABEL, INSPECT_LABEL
    DOCK_LABEL = a.dock_label
    name = a.inspector.name
    INSPECT_LABEL = ("PPO flight + pointing controller" if "pointed" in name else "PPO + SCoCaT" if "scocat" in name
                     else "PPO + CaT" if "cat" in name else "PPO")
    inspector, docker = E.load(a.inspector, 24), E.load(a.docker, 20)
    lo, hi = map(float, a.band.split("-"))

    def make():
        return make_env("Docking6DoF-v0", spawn_min_deg=lo, spawn_cone_deg=hi, **E.env_kw(a.inspector))

    for seed in range(a.seed, a.seed + 100):
        if run(make(), inspector, docker, seed)[0] == "DOCKED":
            break
    else:
        raise SystemExit("no docked start found")
    print("start seed", seed, flush=True)
    path = run(make(), inspector, docker, seed)[3]
    env = make()
    renderer = mujoco.Renderer(env.unwrapped.sim.model, H, W)
    renderer.scene.maxgeom = max(renderer.scene.maxgeom, 4000)
    wide = path_camera(path)
    wide.distance = 0.75 * wide.distance                  # closer than the fly-around GIFs: a longer path
    outcome, frames, status, _ = run(env, inspector, docker, seed, (renderer, wide))
    renderer.close()
    side = "in front" if hi <= 45 else "behind the target" if lo >= 135 else "beside the target"
    out = [panel(f, s, f"the flight (start {side})", "what the camera has seen") for f, s in zip(frames, status)]
    out += [out[-1]] * (2 * FPS)                          # hold the last frame for 2 s
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(a.out, out, duration=1 / FPS, loop=0)
    print(outcome, "after", status[-1][0], "s; wrote", a.out, f"({len(out)} frames)")


if __name__ == "__main__":
    main()
