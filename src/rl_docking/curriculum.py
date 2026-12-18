"""Docking curriculum: start close with an easy dock, move out and tighten as the agent improves.

Why: with dt = 10 s and u_max = 0.01 m/s^2, one full action changes velocity by 10 cm/s, five
times the final 2 cm/s docking tolerance. A noisy early policy that goes near the target mostly
crashes, so plain PPO learns to park ~20-30 m away and never docks. Two fixes in one knob:

  * reverse curriculum (Florensa et al. 2017): spawn close first, so docking is easy to stumble
    into; push the spawn range out to the real 20-100 m as success rises.
  * tolerance curriculum: start with a 2 m / 10 cm/s dock, tighten to the real 0.5 m / 2 cm/s.

One difficulty number d in [0, 1] interpolates both from EASY to the env's real values. Every time
the wrapper's own recent episodes dock at >= `threshold`, d goes up by `step`; if they dock at
< `demote_below`, d goes down by `step` (as Isaac Lab's terrain curriculum demotes). Evaluation should
always use the plain env (d = 1); only training uses this.
"""

from __future__ import annotations

from collections import deque

import gymnasium as gym

from rl_docking.docking_env import DockingEnv

EASY = {"spawn_dist": (2.0, 10.0), "dock_radius": 2.0, "dock_speed": 0.10}


class DockingCurriculum(gym.Wrapper):
    def __init__(self, env: gym.Env, step: float = 0.1, threshold: float = 0.5, window: int = 30,
                 ease_radius: bool = True, demote_below: float = 0.2):
        super().__init__(env)
        base = env.unwrapped
        # ease_radius=False keeps the real dock radius from the start: the policy then always
        # learns to reach the REAL sphere, instead of stopping at a bigger training edge.
        self.ease_radius = ease_radius
        self.hard = {"spawn_dist": tuple(base.spawn_dist), "dock_radius": base.dock_radius,
                     "dock_speed": base.dock_speed}
        self.step_size, self.threshold = step, threshold
        self.demote_below = demote_below   # success below this -> one level easier (as Isaac Lab demotes)
        self.results: deque[bool] = deque(maxlen=window)
        self.set_difficulty(0.0)

    def set_difficulty(self, d: float) -> None:
        """d = 0: EASY values, d = 1: the env's real values, linear in between."""
        self.d = min(1.0, round(d, 6))
        mix = lambda easy, hard: easy + self.d * (hard - easy)
        base = self.env.unwrapped
        base.spawn_dist = tuple(mix(e, h) for e, h in zip(EASY["spawn_dist"], self.hard["spawn_dist"]))
        base.dock_radius = mix(EASY["dock_radius"], self.hard["dock_radius"]) if self.ease_radius else self.hard["dock_radius"]
        base.dock_speed = mix(EASY["dock_speed"], self.hard["dock_speed"])

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        info["difficulty"] = self.d
        if terminated or truncated:
            self.results.append(bool(info.get("success", False)))
            full = len(self.results) == self.results.maxlen
            rate = sum(self.results) / len(self.results) if full else None
            new_d = None
            if full and self.d < 1.0 and rate >= self.threshold:
                new_d = self.d + self.step_size          # mastered: harder
            elif full and self.d > 0.0 and rate < self.demote_below:
                new_d = max(0.0, self.d - self.step_size)  # struggling: easier
            if new_d is not None:
                self.set_difficulty(new_d)
                self.results.clear()  # judge the new level on fresh episodes
                base = self.env.unwrapped
                print(f"curriculum d={self.d:.1f}: spawn {base.spawn_dist[0]:.0f}-{base.spawn_dist[1]:.0f} m, "
                      f"dock {base.dock_radius:.2f} m at < {100 * base.dock_speed:.1f} cm/s", flush=True)
        return obs, reward, terminated, truncated, info


def make_curriculum_env(render_mode=None, step: float = 0.1, threshold: float = 0.5, window: int = 30,
                        ease_radius: bool = True, demote_below: float = 0.2, **env_kwargs):
    """Entry point for CWDockingCurriculum-v0: DockingEnv(**env_kwargs) inside the curriculum.
    env_kwargs set the HARD end of the curriculum (defaults: the real task)."""
    env = DockingEnv(render_mode=render_mode, **env_kwargs)
    return DockingCurriculum(env, step, threshold, window, ease_radius, demote_below)
