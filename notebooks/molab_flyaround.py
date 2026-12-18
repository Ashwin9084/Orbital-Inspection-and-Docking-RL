import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    mo.md(
        """
        # Fly-around training on molab

        One training run spread over all of this notebook's CPU cores (each of the 8 simulations
        in its own process). It starts from a trained 6-DoF docking agent and learns to fly round
        the target from behind, with the exploration noise reset higher (std 0.4).

        1. Paste a GitHub token that can read the private repository (it is only kept in memory).
        2. Run the cells in order. Training runs in the background; refresh the progress cell.
        3. When it finishes (about 2 hours), download the zip at the bottom.
        """
    )
    return (mo,)


@app.cell
def _(mo):
    token = mo.ui.text(kind="password", label="GitHub token (read access to the repository)")
    method = mo.ui.dropdown(["scocat", "cat"], value="scocat", label="Method")
    seed = mo.ui.number(start=0, stop=99, value=0, label="Seed (selects the starting agent, 0-2)")
    std = mo.ui.number(start=0.05, stop=1.0, step=0.05, value=0.4, label="Exploration noise std")
    mo.vstack([token, method, seed, std])
    return method, seed, std, token


@app.cell
def _(mo, token):
    import os, subprocess, sys
    REPO = "/tmp/oid"
    mo.stop(not token.value, mo.md("Paste the token above to continue."))
    if not os.path.exists(REPO):
        url = f"https://x-access-token:{token.value}@github.com/Ashwin9084/Orbital-Inspection-and-Docking-RL.git"
        r = subprocess.run(["git", "clone", "--depth", "1", url, REPO], capture_output=True, text=True)
        mo.stop(r.returncode != 0, mo.md(f"Clone failed:\n\n```\n{r.stderr.replace(token.value, '***')}\n```"))
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", REPO], capture_output=True, text=True)
    mo.stop(r.returncode != 0, mo.md(f"Install failed:\n\n```\n{r.stderr[-2000:]}\n```"))
    mo.md(f"Code ready in `{REPO}` ({os.cpu_count()} CPU cores).")
    return REPO, os, subprocess, sys


@app.cell
def _(REPO, method, mo, os, seed, std, subprocess, sys):
    start = mo.ui.run_button(label="Start training")
    start
    return (start,)


@app.cell
def _(REPO, method, mo, os, seed, start, std, subprocess, sys):
    mo.stop(not start.value)
    m, k = method.value, int(seed.value)
    log = f"{REPO}/train_{m}_sd{k}.log"
    cmd = [sys.executable, "-m", "rl_docking.train", "--config", f"configs/flyaround_{m}.yaml",
           "--seed", str(k), "--cpu", "--set",
           f"init_from=results/init/ppo_{m}_sd{min(k, 2)}/agent.pt", f"init_std={std.value}",
           "async_envs=true", "eval_every=196608", f"tag=flyaround_{m}_explore"]
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    proc = subprocess.Popen(cmd, cwd=REPO, stdout=open(log, "w"), stderr=subprocess.STDOUT,
                            env=env, start_new_session=True)
    mo.md(f"Started (process {proc.pid}). Log: `{log}`")
    return (log,)


@app.cell
def _(mo):
    refresh = mo.ui.refresh(options=["1m", "5m"], default_interval="5m")
    refresh
    return (refresh,)


@app.cell
def _(log, mo, refresh):
    refresh
    lines = [l for l in open(log).read().splitlines() if "Warn" not in l]
    cur = [l for l in lines if l.startswith("curriculum")]
    ev = [l for l in lines if l.startswith("step")]
    mo.md("**Curriculum:** " + (cur[-1] if cur else "not promoted yet") +
          "\n\n**Last evaluations (from behind):**\n\n```\n" + "\n".join(ev[-5:]) + "\n```" +
          ("\n\n**Errors:**\n```\n" + "\n".join(lines[-15:]) + "\n```" if any("Error" in l for l in lines) else ""))
    return


@app.cell
def _(REPO, mo):
    import shutil
    zip_btn = mo.ui.run_button(label="Zip the finished run")
    zip_btn
    return shutil, zip_btn


@app.cell
def _(REPO, mo, shutil, zip_btn):
    mo.stop(not zip_btn.value)
    path = shutil.make_archive("/tmp/flyaround_runs", "zip", REPO, "runs")
    mo.download(data=open(path, "rb").read(), filename="flyaround_runs.zip", label="Download the runs")
    return


if __name__ == "__main__":
    app.run()
