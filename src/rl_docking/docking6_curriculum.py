"""6-DoF docking curriculum: the m05 reverse + tolerance curriculum, applied to Docking6dofEnv.

Why (seen in the first runs, no curriculum, 1.3M steps): plain PPO flies near the port and hovers
until time runs out, because contact is almost always a crash (-10) for a noisy policy; with CaT it
rushes in and crashes. Docking is never discovered, so there is nothing to learn from. The m05 fix:
  * start close (1-3 m) with lenient docking tolerances, so a dock is easy to stumble into;
  * one difficulty number d in [0, 1] moves the starts out to the real 10-30 m and tightens the
    tolerances to the real ones, up by `step` when the recent success rate >= `threshold`, down by
    `step` when it is < `demote_below` (as in curriculum.py).
Evaluation always uses the plain env (d = 1).
"""

from __future__ import annotations

from collections import deque

import gymnasium as gym
import numpy as np

from rl_docking.docking6_env import Docking6dofEnv

# the EASY end; the HARD end is whatever the env was built with (default: the real task)
#
# CaT is ramped too (cat_p_max 0 at d = 0, the env's value at d = 1). With full-strength CaT from the
# start (first runs), a beginner breaks the glide slope on almost every step (at 2 m the limit is
# < 1 cm/s and one full-thrust step adds 1 cm/s), CaT then cuts the bootstrap with p up to 0.5 per
# step, the effective horizon collapses to a few steps and the policy never sees the dock (+20) or
# out of bounds (-50): it flew away within ~120 steps, every time. Ramping lets it learn to dock
# first, then makes the rules bite as the task becomes the real one.
EASY = {"spawn_dist": (1.0, 3.0), "dock_pos_tol": 0.3, "dock_speed": 0.05,
        "dock_att": np.radians(15.0), "dock_omega": 0.03, "start_att": np.radians(10.0),
        "cat_p_max": 0.0}


class Docking6Curriculum(gym.Wrapper):
    def __init__(self, env: gym.Env, step: float = 0.1, threshold: float = 0.5, window: int = 30,
                 demote_below: float = 0.2, easy=None, ramp_docking: bool = True):
        super().__init__(env)
        # ramp_docking=False: ramp only the settings in `easy` (e.g. the inspection's required coverage)
        # and keep the real docking task, for an agent that already docks
        self.easy = {**(EASY if ramp_docking else {}), **(easy or {})}   # e.g. starts further out (see below)
        base = env.unwrapped
        self.hard = {k: (tuple(getattr(base, k)) if k == "spawn_dist" else getattr(base, k)) for k in self.easy}
        self.step_size, self.threshold, self.demote_below = step, threshold, demote_below
        self.results: deque[bool] = deque(maxlen=window)
        self.d_max = 1.0
        self.set_difficulty(0.0)

    def set_difficulty(self, d: float) -> None:
        self.d = min(self.d_max, max(0.0, round(d, 6)))
        mix = lambda easy, hard: easy + self.d * (hard - easy)
        base = self.env.unwrapped
        for k, easy in self.easy.items():
            if k == "spawn_dist":
                base.spawn_dist = tuple(mix(e, h) for e, h in zip(easy, self.hard[k]))
            else:
                setattr(base, k, mix(easy, self.hard[k]))

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        info["difficulty"] = self.d
        if (terminated or truncated) and not getattr(self, "rehearsal", False):
            self.results.append(bool(info.get("success", False)))
            if len(self.results) == self.results.maxlen:
                rate = sum(self.results) / len(self.results)
                new_d = None
                if self.d < self.d_max and rate >= self.threshold:
                    new_d = self.d + self.step_size
                elif self.d > 0.0 and rate < self.demote_below:
                    new_d = self.d - self.step_size
                if new_d is not None:
                    self.set_difficulty(new_d)
                    self.results.clear()
                    b = self.env.unwrapped
                    print(f"curriculum d={self.d:.1f}: spawn {b.spawn_dist[0]:.1f}-{b.spawn_dist[1]:.1f} m, "
                          f"{np.degrees(b.spawn_min):.0f}-{np.degrees(b.spawn_cone):.0f} deg off axis, "
                          f"dock < {100 * b.dock_pos_tol:.0f} cm, < {100 * b.dock_speed:.1f} cm/s, "
                          f"< {np.degrees(b.dock_att):.1f} deg"
                          + (f", inspect {100 * b.inspect_required:.0f} %" if b.inspect else ""), flush=True)
        return obs, reward, terminated, truncated, info


def make_docking6_curriculum(render_mode=None, step: float = 0.1, threshold: float = 0.5, window: int = 30,
                             demote_below: float = 0.2, **env_kwargs):
    """Entry point for Docking6DoFCurriculum-v0: Docking6dofEnv(**env_kwargs) inside the curriculum."""
    env = Docking6dofEnv(render_mode=render_mode, **env_kwargs)
    return Docking6Curriculum(env, step, threshold, window, demote_below)


class FlyAroundCurriculum(Docking6Curriculum):
    """Docking first, then the start swings round to behind the target. One difficulty d in [0, 2]:

      d in [0, 1]: the docking curriculum above (starts move out, tolerances tighten), with every
                   start in the band the env was built with at the front (FRONT_BAND, 0-30 deg);
      d in [1, 2]: the real docking task, and the start band (fixed width) swings from FRONT_BAND to
                   the env's own band (e.g. 150-180 deg = behind the target), one step at a time.

    Why two phases: learning to dock and learning to fly around at once means a beginner from behind
    almost never reaches the port, so there is no dock to learn from. Docking from in front is known to
    work (the 6-DoF results); each step of the swing then only asks for a slightly longer way round.
    The env should be built with keep_out=True, rule_zone (e.g. 10 m) and progress_mode="around".
    """

    FRONT_BAND = (0.0, np.radians(30.0))

    def __init__(self, env: gym.Env, front_mix: float = 0.0, swing_dist=None, **kw):
        base = env.unwrapped
        self.band_hard = (base.spawn_min, base.spawn_cone)     # where the starts end up
        self.dist_hard = tuple(base.spawn_dist)
        # Close-in swing (optional): swing the start angle round at swing_dist (e.g. 5-8 m from the
        # port), where the way round is short, then move the starts out to the real distance with the
        # angle already at the env's band. Without it (second runs), even plain PPO did not find the
        # 30-60 m detour from 10-30 m out: from beside the target it drifted to the free resting spot
        # behind it and waited there. d then runs to 3: [1, 2] swing close in, [2, 3] move out.
        self.swing_dist = tuple(swing_dist) if swing_dist is not None else None
        # Rehearsal: during the swing (d > 1), this fraction of episodes still starts in FRONT_BAND, so
        # the policy keeps practising the docking it already knows. Without it (first runs), the hard
        # side starts end mostly in crashes and -50 out-of-bounds, those episodes dominate the updates,
        # and the docking skill was lost even from the front. Rehearsal episodes do not count towards
        # promotion or demotion.
        self.front_mix, self.rehearsal = front_mix, False
        self.mix_rng = np.random.default_rng()
        super().__init__(env, **kw)
        self.d_max = 3.0 if self.swing_dist else 2.0

    def set_difficulty(self, d: float) -> None:
        super().set_difficulty(min(d, 1.0))                     # docking part: saturates at d = 1
        self.d = min(self.d_max, max(0.0, round(d, 6)))
        a = min(1.0, max(0.0, self.d - 1.0))                    # 0 = front band, 1 = the env's band
        base = self.env.unwrapped
        if self.swing_dist and self.d > 1.0:
            out = min(1.0, max(0.0, self.d - 2.0))              # 0 = close in, 1 = the real distance
            base.spawn_dist = tuple(c + out * (h - c) for c, h in zip(self.swing_dist, self.dist_hard))
        base.spawn_min = self.FRONT_BAND[0] + a * (self.band_hard[0] - self.FRONT_BAND[0])
        base.spawn_cone = self.FRONT_BAND[1] + a * (self.band_hard[1] - self.FRONT_BAND[1])
        self.band_now = (base.spawn_min, base.spawn_cone)
        self.dist_now = tuple(base.spawn_dist)

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.mix_rng = np.random.default_rng(seed + 10_007)
        base = self.env.unwrapped
        self.rehearsal = self.d > 1.0 and self.mix_rng.random() < self.front_mix
        base.spawn_min, base.spawn_cone = self.FRONT_BAND if self.rehearsal else self.band_now
        base.spawn_dist = self.dist_hard if self.rehearsal else self.dist_now   # rehearse the real docking
        return self.env.reset(seed=seed, options=options)


def make_flyaround_curriculum(render_mode=None, step: float = 0.1, threshold: float = 0.5, window: int = 30,
                              demote_below: float = 0.2, start_d: float = 0.0, front_mix: float = 0.0,
                              swing_dist=None, **env_kwargs):
    """Entry point for Docking6DoFFlyAround-v0: Docking6dofEnv(**env_kwargs) inside FlyAroundCurriculum.
    Defaults for the fly-around task (each can be overridden): starts 150-180 deg off the axis, the
    target's body is an obstacle, rules only within 10 m in front of the port, progress measured around
    the target. start_d = 1 skips the docking phase, for an agent that can already dock."""
    kw = {"spawn_min_deg": 150.0, "spawn_cone_deg": 180.0, "keep_out": True, "rule_zone": 10.0,
          "progress_mode": "around", **env_kwargs}
    env = Docking6dofEnv(render_mode=render_mode, **kw)
    cur = FlyAroundCurriculum(env, front_mix=front_mix, swing_dist=swing_dist, step=step, threshold=threshold, window=window,
                              demote_below=demote_below)
    cur.set_difficulty(start_d)        # start_d = 1: skip the docking phase (e.g. from a trained docking agent)
    return cur


def make_allaround_curriculum(render_mode=None, step: float = 0.1, threshold: float = 0.5, window: int = 30,
                              demote_below: float = 0.2, easy=None, **env_kwargs):
    """Entry point for Docking6DoFAllAround-v0: learn the fly-around and docking together, from scratch.

    Starts come from anywhere around the target (0-180 deg off the port axis) from the very first
    episode, as in SCoCaT's full-sphere spawning; only the distance (5-8 m -> the env's 10-30 m), the
    docking tolerances and CaT are ramped, as in the docking curriculum. Not 1-3 m like that one: behind
    the port, 1-3 m is inside the target. The policy should see the safe-path direction (guide_obs).

    Why (earlier runs): fine-tuning a docking policy flew it straight at the port, through the target,
    and from behind it backed off to the free resting spot and waited there. Defaults below; each can
    be overridden."""
    kw = {"spawn_min_deg": 0.0, "spawn_cone_deg": 180.0, "keep_out": True, "rule_zone": 10.0,
          "progress_mode": "around", "guide_obs": True, **env_kwargs}
    env = Docking6dofEnv(render_mode=render_mode, **kw)
    # Easy end: 5-8 m, and docking lenient enough that a beginner's arrival counts. With the docking
    # curriculum's 5 cm/s, the first run reached the port from all round (following the arrow) but at
    # ~11 cm/s, so it never docked, never saw the +20 and never promoted. 15 cm/s / 50 cm / 20 deg here.
    # Spin too: the second run arrived on target, lined up to 2 deg and slow enough, but still turning at
    # ~0.14 rad/s (big torques to swing onto the target, never stopped), so 0.03 rad/s failed it every time.
    easy = {"spawn_dist": (5.0, 8.0), "dock_speed": 0.15, "dock_pos_tol": 0.5, "dock_att": np.radians(20.0),
            "dock_omega": 0.2,
            **(easy or {})}
    return Docking6Curriculum(env, step, threshold, window, demote_below, easy=easy)


def make_inspection_curriculum(render_mode=None, step: float = 0.1, threshold: float = 0.5, window: int = 30,
                               demote_below: float = 0.2, easy=None, ramp_docking: bool = True, **env_kwargs):
    """Entry point for Docking6DoFInspect-v0: the all-around task, plus "see the whole target before docking".

    The required coverage is ramped with the rest: 0 at d = 0 (the stage-1 task: any dock counts), the
    env's inspect_required (default 1.0, every point) at d = 1.
      * ramp_docking=True (from scratch): also the all-around ramp of distance, tolerances and CaT.
      * ramp_docking=False (from a stage-1 agent, which already docks at the real limits, 95 % in the
        stage-1 evaluation): only the coverage is ramped; the starts and docking limits are real from
        the first episode.
    """
    kw = {"spawn_min_deg": 0.0, "spawn_cone_deg": 180.0, "keep_out": True, "rule_zone": 10.0,
          "progress_mode": "around", "guide_obs": True, "inspect": True, **env_kwargs}
    env = Docking6dofEnv(render_mode=render_mode, **kw)
    if ramp_docking:
        easy = {"spawn_dist": (5.0, 8.0), "dock_speed": 0.15, "dock_pos_tol": 0.5, "dock_att": np.radians(20.0),
                "dock_omega": 0.2, "inspect_required": 0.0, **(easy or {})}
    else:
        easy = {"inspect_required": 0.0, **(easy or {})}
    return Docking6Curriculum(env, step, threshold, window, demote_below, easy=easy, ramp_docking=ramp_docking)


def make_inspector_curriculum(render_mode=None, step: float = 0.05, threshold: float = 0.5, window: int = 30,
                              demote_below: float = 0.05, easy=None, **env_kwargs):
    """Entry point for Docking6DoFInspector-v0: the inspector (inspect_only), from scratch, in stages.

    The required coverage is ramped: 15 % at d = 0 (stage A: fly in from 30-50 m and look steadily at the
    target, about one face), up to the env's inspect_required (default 100 %, the whole surface) at d = 1
    (stage B). Not 0 %: then the inspection is complete at the start and every episode succeeds at once.
    Why staged (PPO inspector, trained on the full task at once): it learned to sweep its camera round
    like a lighthouse before it learned to look at the target, and fine-tuning could not unlearn it.
    """
    kw = {"spawn_min_deg": 0.0, "spawn_cone_deg": 180.0, "keep_out": True, "rule_zone": 10.0,
          "progress_mode": "around", "guide_obs": True, "inspect": True, "inspect_only": True,
          "spawn_dist": (30.0, 50.0), "view_dist": 12.0, "max_dist": 100.0, **env_kwargs}
    env = Docking6dofEnv(render_mode=render_mode, **kw)
    easy = {"inspect_required": 0.15, **(easy or {})}
    return Docking6Curriculum(env, step, threshold, window, demote_below, easy=easy, ramp_docking=False)
