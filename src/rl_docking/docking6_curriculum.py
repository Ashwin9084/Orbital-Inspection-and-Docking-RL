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
                 demote_below: float = 0.2):
        super().__init__(env)
        base = env.unwrapped
        self.hard = {k: (tuple(getattr(base, k)) if k == "spawn_dist" else getattr(base, k)) for k in EASY}
        self.step_size, self.threshold, self.demote_below = step, threshold, demote_below
        self.results: deque[bool] = deque(maxlen=window)
        self.set_difficulty(0.0)

    def set_difficulty(self, d: float) -> None:
        self.d = min(1.0, max(0.0, round(d, 6)))
        mix = lambda easy, hard: easy + self.d * (hard - easy)
        base = self.env.unwrapped
        for k, easy in EASY.items():
            if k == "spawn_dist":
                base.spawn_dist = tuple(mix(e, h) for e, h in zip(easy, self.hard[k]))
            else:
                setattr(base, k, mix(easy, self.hard[k]))

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        info["difficulty"] = self.d
        if terminated or truncated:
            self.results.append(bool(info.get("success", False)))
            if len(self.results) == self.results.maxlen:
                rate = sum(self.results) / len(self.results)
                new_d = None
                if self.d < 1.0 and rate >= self.threshold:
                    new_d = self.d + self.step_size
                elif self.d > 0.0 and rate < self.demote_below:
                    new_d = self.d - self.step_size
                if new_d is not None:
                    self.set_difficulty(new_d)
                    self.results.clear()
                    b = self.env.unwrapped
                    print(f"curriculum d={self.d:.1f}: spawn {b.spawn_dist[0]:.1f}-{b.spawn_dist[1]:.1f} m, "
                          f"dock < {100 * b.dock_pos_tol:.0f} cm, < {100 * b.dock_speed:.1f} cm/s, "
                          f"< {np.degrees(b.dock_att):.1f} deg", flush=True)
        return obs, reward, terminated, truncated, info


def make_docking6_curriculum(render_mode=None, step: float = 0.1, threshold: float = 0.5, window: int = 30,
                             demote_below: float = 0.2, **env_kwargs):
    """Entry point for Docking6DoFCurriculum-v0: Docking6dofEnv(**env_kwargs) inside the curriculum."""
    env = Docking6dofEnv(render_mode=render_mode, **env_kwargs)
    return Docking6Curriculum(env, step, threshold, window, demote_below)
