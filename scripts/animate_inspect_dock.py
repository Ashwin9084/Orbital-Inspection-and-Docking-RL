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
from rl_docking.docking6_env import Q_DOCK  # noqa: E402
from rl_docking.envs import make_env  # noqa: E402

EVERY = 5                                   # one frame per 5 s of flight
WIDE_NEAR = 0.0                              # with --follow: the wide view's distance once the chaser is near
SLOW = 1.3                                  # each frame shown 1.3x longer than in the other GIFs
CONE = (1.0, 1.0, 1.0, 0.28)
TRAIL_EVERY, TRAIL_N = 10, 10               # trail: a point every 10 s, only the last 10 shown                # the approach cone: faint white lines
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


def cone_frame(env):
    """Apex (the target's port), outward axis and two side axes of the approach cone, in LVLH."""
    G = att.quat_to_matrix(env.sim.q_t) @ att.quat_to_matrix(Q_DOCK)      # goal frame -> LVLH
    return att.quat_to_matrix(env.sim.q_t) @ env.sim.target_port_body, -G[:, 0], G[:, 1], G[:, 2]


def add_cone(scene, env, length=None, width=0.03, n_lines=12, n_ring=36):
    """The approach cone in front of the port: the docking agent must arrive inside it (rule zone)."""
    apex, out, e1, e2 = cone_frame(env)
    L = length or env.rule_zone or 10.0
    R = env.tan_cone * L

    def seg(a, b, w=width):
        if scene.ngeom >= scene.maxgeom:
            return
        g = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).flatten(),
                            np.array(CONE, np.float32))
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, w, a, b)
        scene.ngeom += 1

    rim = lambda k, n, f: apex + f * L * out + f * R * (np.cos(2 * np.pi * k / n) * e1 + np.sin(2 * np.pi * k / n) * e2)
    for k in range(n_lines):
        seg(apex, rim(k, n_lines, 1.0))
    for f in (0.5, 1.0):
        for k in range(n_ring):
            seg(rim(k, n_ring, f), rim(k + 1, n_ring, f))


def in_cone(env):
    """Inside the approach cone, in front of the port (where the approach rules apply)."""
    r_g, _ = env._rel_port()
    along = -r_g[0]
    return bool(along > 0 and np.linalg.norm(r_g) < (env.rule_zone or 10.0)
                and np.linalg.norm(r_g[1:]) < env.tan_cone * along + 0.1)


def run(env, inspector, docker, seed, renders=None):
    """One inspect-then-dock episode. With renders=(renderer, wide_cam), also returns the frames."""
    u = env.unwrapped
    obs, _ = env.reset(seed=seed)
    phase, t, trail, frames, status = "inspect", 0, [], [], []
    while True:
        if phase == "inspect" and u._inspected():
            phase = "dock"
        if t % TRAIL_EVERY == 0:
            trail.append((u.sim.pos.copy(), phase))
        if renders and t % EVERY == 0:
            frames.append(draw(u, renders, trail, t))
            status.append((t, u.inspector.coverage, phase if phase == "inspect" else
                           ("cone" if in_cone(u) else "dock"), ""))
        a = inspector.act(obs, deterministic=True) if phase == "inspect" else docker.act(obs[:20], deterministic=True)
        obs, _, te, tr, info = env.step(a)
        t += 1
        if te or tr or (phase == "inspect" and t >= 4000):
            outcome = ("DOCKED" if info["success"] else "CRASH" if info["crash"] or info["early_dock"]
                       else "OUT OF BOUNDS" if info["out_of_bounds"] else "TIME OUT")
            if renders:
                frames.append(draw(u, renders, trail, t))
                status.append((t, u.inspector.coverage, "cone" if phase == "dock" else phase, outcome))
            return outcome, frames, status, np.array([p for p, _ in trail])


def draw(u, renders, trail, t):
    renderer, wide = renders
    place_ghost(u)
    if WIDE_NEAR:                                         # follow the chaser in: zoomed out while it is far
        r = float(np.linalg.norm(u.sim.pos))
        wide.distance = max(WIDE_NEAR, 1.5 * r + 4.0)
        wide.lookat[:] = 0.4 * u.sim.pos
    # left: the whole flight
    renderer.update_scene(u.sim.data, camera=wide)
    recent = trail[-TRAIL_N:]
    for k, (p, ph) in enumerate(recent):                  # the oldest point fades most
        col = np.array(TRAIL_INSPECT if ph == "inspect" else TRAIL_DOCK)
        col[3] = 0.25 + 0.75 * (k + 1) / len(recent)
        add_trail(renderer.scene, [p], col, size=0.3 + 0.15 * (k + 1) / len(recent))
    add_cone(renderer.scene, u, width=0.06)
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
    add_cone(renderer.scene, u, length=4.0, width=0.008)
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
    who = {"inspect": "INSPECTING: flying round the target, camera on it",
           "dock": "INSPECTION DONE. DOCKING: first to the approach cone",
           "cone": "DOCKING: final approach inside the cone"}[phase]
    agent = f"inspector: {INSPECT_LABEL}" if phase == "inspect" else f"docking agent: {DOCK_LABEL}"
    d.text((10, H + 8), who, fill=col, font=F_TITLE)
    d.text((10, H + 32), f"t = {t // 60:2d} min {t % 60:02d} s    surface seen {100 * cov:5.1f} %    {agent}",
           fill=(25, 25, 25), font=F_TEXT)
    if outcome:
        d.text((2 * W - 120, H + 8), outcome, fill=(0, 140, 70) if outcome == "DOCKED" else (200, 40, 40), font=F_TITLE)
    return np.asarray(img)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--inspector", type=Path, required=True)
    p.add_argument("--docker", type=Path, default=E.DOCKER)
    p.add_argument("--band", default="150-180", help="start angle band off the port axis, deg")
    p.add_argument("--seed", type=int, default=20_000)
    p.add_argument("--dock-label", default="PPO + CaT", help="docking agent's name in the status bar")
    p.add_argument("--zoom", type=float, default=0.75, help="wide view distance, as a fraction of the path's")
    p.add_argument("--follow", action="store_true", help="frame the flight near the target; zoom out only while far")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    global DOCK_LABEL, INSPECT_LABEL
    DOCK_LABEL = a.dock_label
    name = a.inspector.name
    INSPECT_LABEL = ("PPO + SCoCaT, camera kept on the target" if "pointed_scocat" in name
                     else "PPO + CaT, camera kept on the target" if "pointed_cat" in name
                     else "PPO, camera kept on the target" if "pointed" in name else "PPO + SCoCaT" if "scocat" in name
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
    near = path[np.linalg.norm(path, axis=1) < 20.0]      # the part of the flight round the target
    wide = path_camera(near if a.follow and len(near) > 10 else path)
    wide.distance = a.zoom * wide.distance
    global WIDE_NEAR
    WIDE_NEAR = wide.distance if a.follow else 0.0
    outcome, frames, status, _ = run(env, inspector, docker, seed, (renderer, wide))
    renderer.close()
    side = "in front" if hi <= 45 else "behind the target" if lo >= 135 else "beside the target"
    out = [panel(f, s, f"the flight (start {side})", "what the camera has seen") for f, s in zip(frames, status)]
    out += [out[-1]] * int(2 * FPS / SLOW)                # hold the last frame for 2 s
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(a.out, out, duration=SLOW / FPS, loop=0)
    print(outcome, "after", status[-1][0], "s; wrote", a.out, f"({len(out)} frames)")


if __name__ == "__main__":
    main()
