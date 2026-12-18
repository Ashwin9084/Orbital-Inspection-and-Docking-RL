"""6-DoF docking: result tables and figures from the evaluation and stress-test CSVs.

    uv run python scripts/figures.py

Reads results/evaluation[_tumble]_episodes.csv (100 starts per agent), results/stress*.csv and the
training logs in results/runs/. Writes results/main_table.csv, best_seed_table.csv, stress_table.csv,
stress_outcomes.csv, evaluation.png, stress.png and learning_curves.png.
"""

import glob
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
COLOR = {"PPO": "#ee7fac", "PPO + CaT": "#257de0", "PPO + SCoCaT": "#7a1fa2",
         "LQR balanced + PD": "#f2a600", "glide tracker + PD": "#00b894"}
ORDER = list(COLOR)
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": INK,
                     "axes.spines.top": False, "axes.spines.right": False})

SETTINGS = {"PPO": "curriculum, gamma 0.995, costs 0.01, 3M steps",
            "PPO + CaT": "curriculum, gamma 0.9995, costs 0.002, CaT p_max 0.5 (margin 0.8), 6M steps",
            "PPO + SCoCaT": "as PPO + CaT, plus a success critic",
            "LQR balanced + PD": "Bryson 10 m, 0.1 m/s, 0.01 m/s^2; attitude PD",
            "glide tracker + PD": "80 % of the glide-slope speed; attitude PD"}


def episodes(target):
    """Every evaluation episode for one target, with readable method names."""
    sfx = "_tumble" if target == "tumbling" else ""
    d = pd.read_csv(f"results/evaluation{sfx}_episodes.csv")
    d = d[d.method.isin(COLOR)].copy()                             # the two LQR extremes are in the CSV only
    d["docked"] = 100.0 * (d.outcome == "success")
    return d


def per_seed(d):
    return d.groupby(["method", "train_seed"]).agg(
        docked=("docked", "mean"), glide=("glide_viol_%", "mean"), cone=("cone_viol_%", "mean"),
        fuel=("fuel_cm_s", "mean"), time=("time_min", "mean")).reset_index()


def tables():
    main, best = [], []
    for target in ["still", "tumbling"]:
        ps = per_seed(episodes(target))
        for m in ORDER:
            s = ps[ps.method == m]
            if s.empty:
                continue
            row = {"target": target, "method": m, "seeds": len(s)}
            for k in ["docked", "glide", "cone", "fuel", "time"]:
                row[k] = s[k].mean()
                row[k + "_std"] = s[k].std() if len(s) > 1 else np.nan
            row["settings"] = SETTINGS[m]
            main.append(row)
            if m.startswith("PPO"):
                b = s.sort_values(["docked", "glide"], ascending=[False, True]).iloc[0]
                best.append({"target": target, "method": m, "seed": int(b.train_seed),
                             **{k: b[k] for k in ["docked", "glide", "cone", "fuel", "time"]}})
    main, best = pd.DataFrame(main).round(1), pd.DataFrame(best).round(1)
    main.to_csv("results/main_table.csv", index=False)
    best.to_csv("results/best_seed_table.csv", index=False)
    return main, best


def evaluation_figure():
    cols = [("docked", "Docked [%]"), ("glide", "Steps faster than the glide slope [%]"),
            ("fuel", "Fuel, delta-v [cm/s]")]
    fig, axes = plt.subplots(2, 3, figsize=(12, 5.6), sharey="row")
    for r, target in enumerate(["still", "tumbling"]):
        ps = per_seed(episodes(target))
        methods = [m for m in ORDER if m in set(ps.method)][::-1]
        for c, (k, title) in enumerate(cols):
            ax = axes[r, c]
            for y, m in enumerate(methods):
                v = ps[ps.method == m][k].to_numpy()
                ax.barh(y, v.mean(), height=0.6, color=COLOR[m], edgecolor="white", lw=0)
                if len(v) > 1:                                   # one dot per training seed
                    ax.scatter(v, np.full(len(v), y), s=14, color=INK, zorder=3, lw=0)
                ax.annotate(f"{v.mean():.0f}", (v.max(), y), xytext=(5, -3), textcoords="offset points",
                            fontsize=9, color=INK)
            ax.set_yticks(range(len(methods)), methods)
            ax.grid(axis="x", color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            if r == 0:
                ax.set_title(title, fontsize=10, loc="left")
        axes[r, 0].set_ylabel("still target" if target == "still" else "tumbling target", fontsize=10)
    fig.suptitle("100 unseen starts per policy; bars = mean over training seeds, dots = single seeds",
                 x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig("results/evaluation.png", dpi=150)


def best_seed_figure():
    """Like evaluation.png, but each learned method shows only its best seed (most docked, then fewest
    glide-slope breaks): the seeds in best_seed_table.csv and in the GIFs."""
    cols = [("docked", "Docked [%]"), ("glide", "Steps faster than the glide slope [%]"),
            ("cone", "Steps outside the approach cone [%]"), ("fuel", "Fuel, delta-v [cm/s]")]
    fig, axes = plt.subplots(2, 4, figsize=(14, 5.6), sharey="row")
    for r, target in enumerate(["still", "tumbling"]):
        ps = per_seed(episodes(target))
        best = ps.sort_values(["docked", "glide"], ascending=[False, True]).groupby("method").head(1)
        methods = [m for m in ORDER if m in set(best.method)][::-1]
        labels = [f"{m} (seed {int(best[best.method == m].train_seed.iloc[0])})" if m.startswith("PPO") else m
                  for m in methods]
        for c, (k, title) in enumerate(cols):
            ax = axes[r, c]
            for y, m in enumerate(methods):
                v = float(best[best.method == m][k].iloc[0])
                ax.barh(y, v, height=0.6, color=COLOR[m], edgecolor="white", lw=0)
                ax.annotate(f"{v:.0f}", (v, y), xytext=(5, -3), textcoords="offset points", fontsize=9, color=INK)
            ax.set_yticks(range(len(methods)), labels)
            ax.grid(axis="x", color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            if r == 0:
                ax.set_title(title, fontsize=10, loc="left")
        axes[r, 0].set_ylabel("still target" if target == "still" else "tumbling target", fontsize=10)
    fig.suptitle("Best training seed of each learned method, 100 unseen starts "
                 "(chosen by: most docked, then fewest glide-slope breaks)", x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig("results/evaluation_best_seed.png", dpi=150)


def stress():
    frames = []
    for f in sorted(glob.glob("results/stress*.csv")):
        if "table" in f or "outcomes" in f:
            continue
        d = pd.read_csv(f)
        d["target"] = "tumbling" if "_tumble" in f else "still"
        frames.append(d)
    d = pd.concat(frames)
    d["family"] = d.method.str.replace(r" sd\d+$", "", regex=True)
    d["docked"] = 100.0 * (d.outcome == "docked")
    t = d.groupby(["target", "scenario", "family"]).docked.mean().unstack("family")
    t = t[[m for m in ORDER if m in t.columns]]
    t.round(0).to_csv("results/stress_table.csv")
    outcomes = d.groupby(["target", "scenario", "family"]).outcome.agg(
        lambda o: ", ".join(f"{k} {v}" for k, v in o.value_counts().items()))
    outcomes.to_csv("results/stress_outcomes.csv")

    import stress_test as st                                  # scenario order as defined there
    order = [s for s in {**st.SCENARIOS, **st.TUMBLE_ONLY} if s in set(d.scenario)]
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.42 * len(order) + 1.6),
                             gridspec_kw={"width_ratios": [5, 4]})
    for ax, target in zip(axes, ["still", "tumbling"]):
        sub = t.loc[target].reindex(order)
        sub = sub[[c for c in sub.columns if sub[c].notna().any()]]
        im = ax.imshow(sub.to_numpy(float), cmap="Blues", vmin=0, vmax=100, aspect="auto")
        for i in range(sub.shape[0]):
            for j in range(sub.shape[1]):
                v = sub.iat[i, j]
                if np.isfinite(v):
                    ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=9,
                            color="white" if v > 60 else INK)
                else:
                    ax.text(j, i, "-", ha="center", va="center", fontsize=9, color=MUTED)
        ax.set_xticks(range(sub.shape[1]), sub.columns, rotation=20, ha="right")
        ax.set_yticks(range(len(order)), order if target == "still" else [""] * len(order))
        ax.set_title(f"{target} target: docked [%]", fontsize=10, loc="left")
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle("Stress test: 10 starts per scenario and policy, every trained seed that learned; "
                 "nobody is told about the change", x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig("results/stress.png", dpi=150)
    return t


def learning_curves():
    fig, axes = plt.subplots(2, 2, figsize=(11, 6), sharex=True)
    for c, (target, sfx) in enumerate([("still", ""), ("tumbling", "_tumble")]):
        for name, tag in [("PPO + CaT", "ppo_cat"), ("PPO + SCoCaT", "ppo_scocat")]:
            runs = sorted(glob.glob(f"results/runs/{tag}{sfx}_sd*"))
            for r, (k, lab) in enumerate([("eval_success", "Docked [%]"),
                                          ("eval_glide_viol", "Steps faster than the glide slope [%]")]):
                ax = axes[r, c]
                for run in runs:
                    log = pd.read_csv(Path(run, "log.csv")).dropna(subset=[k])
                    ax.plot(log.step / 1e6, 100 * log[k], color=COLOR[name], lw=1.2, alpha=0.8)
                ax.plot([], [], color=COLOR[name], lw=2, label=name)
                ax.set_ylim(-3, 103)
                ax.grid(color=GRID, lw=0.8)
                if c == 0:
                    ax.set_ylabel(lab)
        axes[0, c].set_title(f"{target} target (10-episode checks during training, one line per seed)",
                             fontsize=10, loc="left")
        axes[1, c].set_xlabel("environment steps [millions]")
    axes[0, 0].legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig("results/learning_curves.png", dpi=150)


if __name__ == "__main__":
    main, best = tables()
    print(main.drop(columns="settings").to_string(index=False))
    print(best.to_string(index=False))
    evaluation_figure()
    best_seed_figure()
    learning_curves()
    if glob.glob("results/stress*.csv"):
        print(stress().round(0).to_string())
