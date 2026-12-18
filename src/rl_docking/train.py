"""Train one agent from a YAML config.

    uv run python -m rl_docking.train --config configs/sac_pendulum.yaml --seed 1
    uv run python -m rl_docking.train --config configs/ppo_pendulum.yaml --seed 1 --set lr=1e-3 total_steps=50000

Each run writes runs/<env>_<algo>_<tag>_sd<seed>_<YYYYmmdd_HHMMSS>/ with
    config.yaml   the exact config used (after --set overrides)
    log.csv       metrics, each row with `step` (env steps) and `time` (seconds)
    agent.pt      final weights (agent.state_dict())
"""

from __future__ import annotations

import argparse
import importlib
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import torch
import yaml

from rl_docking.common import CSVLogger, get_device, set_seed
from rl_docking.evaluate import evaluate

ALGOS = {"ppo": "rl_docking.algos.ppo", "sac": "rl_docking.algos.sac"}


@dataclass
class Run:
    """Everything an algorithm's train() needs besides its own hyperparameters."""
    cfg: dict
    seed: int
    device: torch.device
    run_dir: Path
    logger: CSVLogger
    best_return: float = float("-inf")

    def evaluate(self, agent, step: int) -> dict[str, float]:
        """Score agent.act(obs, deterministic=True) on cfg['eval_episodes'] episodes and log it."""
        metrics = evaluate(lambda o: agent.act(o, deterministic=True), self.cfg.get("eval_env_id", self.cfg["env_id"]),
                           n_episodes=self.cfg.get("eval_episodes", 10),
                           env_kwargs=self.cfg.get("eval_env_kwargs", self.cfg.get("env_kwargs")))
        self.logger.log(metrics, step)
        torch.save(agent.state_dict(), self.run_dir / "agent_latest.pt")  # inspect a run while it trains
        if metrics["eval_return"] > self.best_return:                       # keep the best policy seen
            self.best_return = metrics["eval_return"]
            torch.save(agent.state_dict(), self.run_dir / "agent_best.pt")
        return metrics


def parse_value(text: str):
    """--set values use YAML syntax: 3 -> int, true -> bool, [64, 64] -> list, 1e-3 -> float."""
    value = yaml.safe_load(text)
    if isinstance(value, str):
        try:
            return float(value)  # PyYAML reads 1e-3 (no dot) as a string
        except ValueError:
            pass
    return value


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override config entries")
    p.add_argument("--cpu", action="store_true", help="do not use the GPU")
    args = p.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    for item in args.set:
        key, value = item.split("=", 1)
        cfg[key] = parse_value(value)

    set_seed(args.seed)
    # Small MLPs gain nothing from intra-op threads, and torch starts one per core by default:
    # five parallel CPU runs would then fight over the cores and crawl. One thread per run.
    torch.set_num_threads(1)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path("runs") / f"{cfg['env_id']}_{cfg['algo']}_{cfg.get('tag', 'default')}_sd{args.seed}_{stamp}"
    run_dir.mkdir(parents=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump({**cfg, "seed": args.seed}, sort_keys=False))

    run = Run(cfg=cfg, seed=args.seed, device=get_device(not args.cpu), run_dir=run_dir,
              logger=CSVLogger(run_dir))
    print(f"{cfg['algo']} on {cfg['env_id']}, seed {args.seed}, device {run.device} -> {run_dir}")

    agent = importlib.import_module(ALGOS[cfg["algo"]]).train(run)
    torch.save(agent.state_dict(), run_dir / "agent.pt")


if __name__ == "__main__":
    main()
