"""Environment factories.

Every continuous-action env is rescaled so the agent always acts in [-1, 1]^act_dim, whatever
the true limits are (Pendulum's torque is [-2, 2]; a thruster will have its own). A tanh policy
(SAC) is then in range by construction, and a Gaussian policy (PPO) is clipped to it.

Gymnasium's step() returns five values:
    obs, reward, terminated, truncated, info
  terminated: the MDP itself ended (pole fell, spacecraft collided, docking succeeded).
  truncated:  we stopped the episode early (time limit); the MDP would have carried on.
What each of the two flags should mean for your bootstrapped targets is for you to decide.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium.wrappers import RescaleAction


class ClipToUnitBox(gym.ActionWrapper):
    """Clip actions into the (already rescaled) [-1, 1] box. Unlike gymnasium's ClipAction, the
    action space stays [-1, 1], so env.action_space.sample() still gives valid random actions."""

    def action(self, action):
        return np.clip(action, self.action_space.low, self.action_space.high)


def make_env(env_id: str, seed: int | None = None, render: bool = False, **kwargs) -> gym.Env:
    """One environment, actions rescaled to [-1, 1]. render=True gives env.render() -> RGB array."""
    env = gym.make(env_id, render_mode="rgb_array" if render else None, **kwargs)
    if isinstance(env.action_space, gym.spaces.Box):
        ones = np.ones(env.action_space.shape, np.float32)
        env = RescaleAction(env, -ones, ones)
        env = ClipToUnitBox(env)
    if seed is not None:
        env.reset(seed=seed)
        env.action_space.seed(seed)
    return env


def make_vec_env(env_id: str, num_envs: int, seed: int, asynchronous: bool = False,
                 **kwargs) -> gym.vector.VectorEnv:
    """num_envs copies stepped together (handy for PPO). Env i is seeded with seed + i.

    Autoreset is SAME_STEP: when sub-env i finishes, the step that ends it already returns the
    FIRST observation of its next episode in obs[i], and the real last observation is in
        info["final_obs"][i]      (valid where info["_final_obs"][i] is True)
    So obs[i] is not the s' of that transition. If you bootstrap at a truncation, use final_obs.

    asynchronous=True steps each copy in its own process (one CPU core each): same results, faster
    when the simulation dominates and there are free cores; no gain when the cores are already busy.
    """
    cls = gym.vector.AsyncVectorEnv if asynchronous else gym.vector.SyncVectorEnv
    envs = cls(
        [lambda: make_env(env_id, **kwargs) for _ in range(num_envs)],
        autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
    )
    envs.reset(seed=seed)
    envs.action_space.seed(seed)
    return envs


def space_dims(env: gym.Env | gym.vector.VectorEnv) -> tuple[int, int]:
    """(obs_dim, act_dim) of a flat-Box env, single or vectorised."""
    obs_space = getattr(env, "single_observation_space", env.observation_space)
    act_space = getattr(env, "single_action_space", env.action_space)
    return int(np.prod(obs_space.shape)), int(np.prod(act_space.shape))


class EpisodeStats:
    """Tracks returns and lengths of finished episodes for one or many envs.

    Call update() once per step with that step's rewards and flags; it returns the episodes that
    just finished as a list of (return, length).
    """

    def __init__(self, num_envs: int = 1):
        self.ret = np.zeros(num_envs)
        self.len = np.zeros(num_envs, dtype=int)

    def update(self, reward, terminated, truncated) -> list[tuple[float, int]]:
        self.ret += np.asarray(reward, dtype=float).reshape(self.ret.shape)
        self.len += 1
        done = (np.asarray(terminated) | np.asarray(truncated)).reshape(self.ret.shape)
        finished = [(float(self.ret[i]), int(self.len[i])) for i in np.flatnonzero(done)]
        self.ret[done] = 0.0
        self.len[done] = 0
        return finished
