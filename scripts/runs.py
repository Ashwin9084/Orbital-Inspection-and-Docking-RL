"""Where the trained agents live: results/runs/<method>[_tumble]_sd<k>/ (config.yaml, agent.pt, log.csv)."""

from pathlib import Path

RUNS = Path("results/runs")
AGENTS = {"PPO": "ppo", "PPO + CaT": "ppo_cat", "PPO + SCoCaT": "ppo_scocat"}


def agent_runs(tumble=False):
    """Yield (method label, training seed, run directory) for every trained agent of one target."""
    sfx = "_tumble" if tumble else ""
    for label, name in AGENTS.items():
        for run in sorted(RUNS.glob(f"{name}{sfx}_sd*")):
            if (run / "agent.pt").exists():
                yield label, int(run.name.rsplit("_sd", 1)[1]), run
