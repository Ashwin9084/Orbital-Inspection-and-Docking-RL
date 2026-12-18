"""Shared plumbing: seeding, device, MLPs, a CSV logger and a replay buffer."""

from __future__ import annotations

import csv
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device(prefer_gpu: bool = True) -> torch.device:
    return torch.device("cuda" if prefer_gpu and torch.cuda.is_available() else "cpu")


def mlp(in_dim: int, out_dim: int, hidden: int = 256, n_layers: int = 2,
        activation: type[nn.Module] = nn.ReLU, out_activation: type[nn.Module] | None = None,
        layer_norm: bool = False) -> nn.Sequential:
    """in -> [hidden, (LayerNorm), activation] x n_layers -> out (-> out_activation)."""
    layers: list[nn.Module] = []
    d = in_dim
    for _ in range(n_layers):
        layers.append(nn.Linear(d, hidden))
        if layer_norm:
            # Normalise each sample's hidden features to mean 0, std 1 (then a learned scale and
            # shift). This bounds the features the output layer sees, so Q can only grow as fast
            # as the last layer's weights: the standard fix for diverging off-policy critics.
            layers.append(nn.LayerNorm(hidden))
        layers.append(activation())
        d = hidden
    layers.append(nn.Linear(d, out_dim))
    if out_activation is not None:
        layers.append(out_activation())
    return nn.Sequential(*layers)


class CSVLogger:
    """Appends one row per log() call to run_dir/log.csv.

    Every row gets `step` (environment steps so far) and `time` (seconds since the logger was
    made), so curves can be drawn against samples or against wall-clock time. New keys may appear
    at any time; the file is rewritten with the wider header when they do.
    """

    def __init__(self, run_dir: Path):
        self.path = Path(run_dir) / "log.csv"
        self.t0 = time.time()
        self.rows: list[dict] = []
        self.keys: list[str] = ["step", "time"]

    def log(self, metrics: dict, step: int) -> None:
        row = {"step": int(step), "time": round(time.time() - self.t0, 2)}
        row.update({k: (v.item() if hasattr(v, "item") else v) for k, v in metrics.items()})
        self.rows.append(row)
        new = [k for k in row if k not in self.keys]
        if new:
            self.keys += new
            with open(self.path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=self.keys)
                w.writeheader()
                w.writerows(self.rows)
        else:
            with open(self.path, "a", newline="") as f:
                csv.DictWriter(f, fieldnames=self.keys).writerow(row)


class ReplayBuffer:
    """Fixed-size FIFO of transitions (obs, action, reward, next_obs, done), stored as float32.

    What you put in `done` is your choice (see envs.py on terminated vs truncated). The buffer
    stores whatever you give it.
    """

    def __init__(self, obs_dim: int, act_dim: int, capacity: int, device: torch.device):
        self.capacity, self.device = capacity, device
        self.obs = np.zeros((capacity, obs_dim), np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), np.float32)
        self.action = np.zeros((capacity, act_dim), np.float32)
        self.reward = np.zeros(capacity, np.float32)
        self.done = np.zeros(capacity, np.float32)
        self.idx, self.size = 0, 0

    def add(self, obs, action, reward, next_obs, done) -> None:
        i = self.idx
        self.obs[i], self.action[i], self.reward[i] = obs, action, reward
        self.next_obs[i], self.done[i] = next_obs, done
        self.idx = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> dict[str, torch.Tensor]:
        j = np.random.randint(0, self.size, size=batch_size)
        to = lambda a: torch.as_tensor(a[j], device=self.device)
        return {"obs": to(self.obs), "action": to(self.action), "reward": to(self.reward),
                "next_obs": to(self.next_obs), "done": to(self.done)}

    def __len__(self) -> int:
        return self.size
