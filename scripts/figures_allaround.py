"""Fly-around results: docking success and fuel by start direction, from results/allaround/summary.csv
(written by eval_allaround.py; final weights). Writes results/allaround.png and prints the tables.

    uv run python scripts/figures_allaround.py
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
COLOR = {"PPO": "#ee7fac", "PPO + CaT": "#257de0", "PPO + CaT, then SCoCaT": "#7a1fa2"}
BANDS = ["0-30", "30-90", "90-150", "150-180"]
BAND_LABEL = ["0-30°\nin front", "30-90°", "90-150°", "150-180°\nbehind"]
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False})


def method(run):
    return ("PPO + CaT, then SCoCaT" if "scocat_from_cat" in run else "PPO + CaT" if "_cat_" in run
            else "PPO" if "_ppo_" in run else None)


def load():
    d = pd.read_csv("results/allaround/summary.csv")
    d = d[d.weights == "agent.pt"].copy()
    d["method"] = d.run.map(method)
    d["seed"] = d.run.str.extract(r"_sd(\d+)").astype(int)
    d = d.dropna(subset=["method"])
    return d.drop_duplicates(["method", "seed", "band"], keep="last")


def main():
    d = load()
    print("per seed, mean over the four bands:")
    print(d.groupby(["method", "seed"])[["docked", "time_min", "fuel_cm_s", "glide_steps", "cone_steps"]]
          .mean().round(3).to_string())
    print("\nper band, mean over seeds:")
    print(d.pivot_table(index="method", columns="band", values="docked").reindex(columns=BANDS).round(3))

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [3, 1.3]})
    ax = axes[0]
    w = 0.26
    x = np.arange(len(BANDS))
    for i, (m, c) in enumerate(COLOR.items()):
        s = d[d.method == m]
        if s.empty:
            continue
        mean = s.groupby("band").docked.mean().reindex(BANDS)
        ax.bar(x + (i - 1) * w, 100 * mean, w * 0.92, color=c, label=m, lw=0)
        for b, xb in zip(BANDS, x + (i - 1) * w):        # single seeds as dots
            v = s[s.band == b].docked
            if len(v) > 1:
                ax.scatter([xb] * len(v), 100 * v, s=10, color=INK, zorder=3)
    ax.set_xticks(x, BAND_LABEL)
    ax.set_ylabel("docked (%)")
    ax.set_ylim(0, 105)
    ax.set_xlabel("start direction (angle off the port axis)")
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, fontsize=9)
    ax.set_title("Docking success, 100 starts per direction", color=INK, loc="left", pad=34)

    ax = axes[1]
    fuel = d.groupby("method").fuel_cm_s.mean().reindex(list(COLOR)).dropna()
    ax.barh(range(len(fuel))[::-1], fuel.values, 0.6, color=[COLOR[m] for m in fuel.index], lw=0)
    ax.set_yticks(range(len(fuel))[::-1], fuel.index)
    ax.set_xlabel("fuel, Δv (cm/s)")
    ax.xaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.set_title("Fuel per episode", color=INK, loc="left", pad=34)
    fig.tight_layout()
    fig.savefig("results/allaround.png", dpi=150)
    print("wrote results/allaround.png")


if __name__ == "__main__":
    main()
