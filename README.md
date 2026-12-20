# Orbital Inspection and Docking RL 🛰️

![Starting 30-50 m behind the target, the inspector flies slowly round it with its camera held on the target (points turn green once the camera has looked at them steadily for 10 s), then the docking agent goes to the approach cone and docks](results/media/inspect_dock_behind_calm.gif)

A chaser spacecraft starts 30 to 50 m from a target in orbit, anywhere around it, flies in, **looks steadily at every part of the target's surface with its camera**, and then **docks**, controlling both its position and its attitude (6 degrees of freedom). Two reinforcement learning agents share the work: an **inspector** (PPO + SCoCaT) flies the chaser slowly round the target, its camera kept pointed at the target (whose position is known), until the whole surface has been seen and the chaser has slowed down; then a **docking agent** (PPO with constraints as terminations, CaT, then SCoCaT) takes over all six controls and docks. The switch between them is the only hand-written rule.

This is an exploratory teaser: two inspector training seeds, one fine-tuned further; results for each.

## Inspect, then dock

| Inspector (docking agent: PPO + CaT, then SCoCaT) | Inspected | Docked | 0–30° | 30–90° | 90–150° | 150–180° (behind) | Inspection | Inspection fuel (Δv) | Speed while inspecting / at handover | Turn rate while inspecting |
|---|---|---|---|---|---|---|---|---|---|---|
| **PPO + SCoCaT, camera kept on the target, calm** | 92.5 % | **88.5 %** | 100 % | 98 % | 88 % | 68 % | 12.8 min | **2.0 m/s** | **10 / 4 cm/s** | **0.01 rad/s** |
| PPO, camera kept on the target, seed 1 | 94 % | 92 % | 100 % | 100 % | 76 % | 92 % | 8.3 min | 2.9 m/s | 22 / 18 cm/s | 0.02 rad/s |
| PPO, camera kept on the target, seed 0 | 91 % | 83.5 % | 100 % | 90 % | 76 % | 68 % | 8.2 min | 2.8 m/s | 21 / 17 cm/s | 0.02 rad/s |
| PPO turning itself (seed 0 of 3) | 98 % | 96.5 % | 100 % | 94 % | 96 % | 96 % | 13.6 min | 7.1 m/s | 15 / 13 cm/s | 0.23 rad/s |

200 starts none of the agents trained on (50 per band of angle off the port axis), 30–50 m from the target, real docking limits; a dock counts only after every one of the 150 surface points has been seen. The docking agent is the stage-1 agent below, unchanged. The calm inspector is judged by its own, stricter rules (below): each point must be in view for 10 s in a row, and the handover waits until the chaser is under 5 cm/s.

- **The calm inspector flies the way an inspection should look.** Fine-tuned from seed 1 with SCoCaT, it keeps under 10 cm/s near the target, looks at every point steadily for 10 s, and hands over at 4 cm/s instead of 18. It uses 30 % less inspection fuel than seed 1 and 70 % less than the inspector that turned itself, and takes about 13 minutes to inspect.
- **It docks slightly less often** (88.5 % against 92 % for seed 1). After the handover it docks 96 % of the time; most of its failures are flying out of bounds during inspection from directly behind the target (68 % docked from there). Fine-tuned with CaT instead of SCoCaT, the same inspector docked only 25 %: it mostly ran out of time.
- **Keeping the camera on the target is what made inspection steady.** Turning itself, the inspector learned to spin like a lighthouse (about 2 turns a minute, the camera a median 85° off the target), sweeping the camera round and catching points as they passed ([GIF](results/media/inspect_dock_behind.gif)). A cost on pointing away, CaT limits on the turn rate, motion blur (no points seen while turning fast) and a curriculum on the coverage required each failed to stop it: the best still turned at 0.2 rad/s. With the camera kept pointed at the target, the agent only chooses the path, as in many real inspection designs, and both training seeds learned it (against one of three for the inspector that turned itself).
- **One agent for both tasks did not work.** Started from the docking agent's weights, a single agent docked early (20 of 24 test flights, after seeing 8 % of the target), and after rewarding the way to the next unseen face instead of the port, it saw at most about a third of the target before parking in front of the port or running out of time.

In the GIFs, the white lines are the approach cone in front of the target's port (the docking agent must arrive inside it), the dots behind the chaser are its last 10 positions, and the yellow line is where the camera looks.

![Starting beside the target](results/media/inspect_dock_side_calm.gif)

#### Docking agents (with the inspector that turns itself)

| Docking agent | Docked | 0–30° | 30–90° | 90–150° | 150–180° (behind) | Docking |
|---|---|---|---|---|---|---|
| PPO + CaT | 78 % | 86 % | 86 % | 80 % | 60 % | 7.5 min |
| PPO + CaT, fine-tuned on handovers | 77 % | 100 % | 80 % | 68 % | 60 % | 9.3 min |
| **PPO + CaT, then SCoCaT** | **96.5 %** | 100 % | 94 % | 96 % | 96 % | 11.9 min |

The CaT agent crashes after about one in five handovers: from the inspector's handover (beside the target, moving and turning at once) it lines up but arrives 1.5–2 m to the side of the port and clips the target. From the same places at rest it docks 40 out of 40. Fine-tuning it on 862 saved handover states did not help; the SCoCaT agent, slower and more careful in the last metres, did, so it is the docking agent used above.

### How inspection is modelled

- **Camera**: on the chaser's docking port, looking along the port axis, 40° field of view, sees 0.5–15 m. **Motion blur**: nothing is seen while the chaser turns faster than 0.05 rad/s.
- **What counts as seen**: 150 points, a 5 × 5 grid on each face of the target. A point is seen when it is in range, inside the field of view and on a face turned towards the camera at most 70° off straight-on (for a box that is also the whole occlusion test). Seen points stay seen. **Steady look** (calm inspector): a point counts only once it has been in view for 10 s in a row; turning faster than the blur limit starts the count again.
- **Camera pointing**: while inspecting, the chaser's torque is set by a simple feedback rule that turns the camera towards the target's centre at up to 0.04 rad/s, with no roll; the agent's torque commands are ignored. In tests it holds the camera within 1° of the target.
- **Inspector**: chooses the thrust. Starts 30–50 m out (beyond the camera's range), succeeds (+20) when every point has been seen, and crashes (−10) if it touches the target at all. Reward: +10 spread over the 150 points; progress along the shortest path round the target to a viewing spot 12 m out from the face with the most unseen points (the same face stays the goal until it is fully seen); small costs for thrust and time. It observes the stage-1 observation plus the fraction seen and the direction of that face, and the safe-path arrow points to the viewing spot. PPO from scratch, 4M steps, with a curriculum on the share of the surface that must be seen: 15 % at first, then up in 5 % steps to 100 % whenever half of the last 30 inspections succeed ([configs/inspector_pointed.yaml](configs/inspector_pointed.yaml)).
- **Calm inspector**: seed 1, fine-tuned for 3M steps with SCoCaT. A speed limit of 10 cm/s within 15 m of the target is a constraint as termination; the inspection counts as done only once every point has been seen and the chaser is slower than 5 cm/s. The curriculum tightens the speed limit from 35 to 10 cm/s, the handover speed from 25 to 5 cm/s and the steady look from 0 to 10 s ([configs/inspector_pointed_scocat.yaml](configs/inspector_pointed_scocat.yaml)).
- **Handover**: when inspection is done, the docking agent takes over all six controls. The environment's first 20 observation numbers are then exactly the stage-1 observation, so the docking agents run unchanged.

### Caveats and next steps (inspection)

- **Few training seeds**: two inspector seeds, with different results (92 % and 83.5 % docked); the calm inspector is one fine-tune of seed 1.
- **Starts from directly behind are the weak spot** for the calm inspector (68 % docked from there), mostly flying out of bounds while inspecting.
- **The calm handover is close and turned away from the port** (about 6 m out, the port about 105° from the docking attitude), so docking now costs more fuel (1.6 against 0.9 m/s of Δv). Next: hand over in front of the port.
- **The port's position is known.** The next step is a target whose port is found only by inspecting it.
- **The GIFs show chosen starts**: the first start in each band (searched from seed 20000) for which inspection and docking both succeed, with the calm inspector.

## Stage 1: fly round the target and dock

![PPO + CaT flies round the target and docks, starting in front of it, beside it and behind it](results/media/flyaround.gif)

![From the same start behind the target: plain PPO cuts in and crashes, PPO + CaT goes round and docks](results/media/ppo_vs_cat_behind.gif)

Before inspection: the chaser starts anywhere around the target, in front of its docking port, beside it or directly behind it, and has to fly round the target without touching it and dock. These are the docking agents used above.

It builds on [6-DoF-Orbital-Docking](https://github.com/Ashwin9084/6-DoF-Orbital-Docking), where every controller, learned or classical, docked 0 % of the time from behind the target.

In the GIFs, the dotted line is the path flown, the translucent ghost is the docked pose and the red ring and probe are the two docking ports. The camera looks side-on to each manoeuvre.

### Results

![Docking success by start direction and fuel used](results/allaround.png)

Final policies without exploration noise, on 400 starts none of them trained on: 100 in each band of angle off the port axis, 10 to 30 m from the port, still target, real docking limits (within 10 cm, under 2 cm/s, within 5°, relative spin under 0.01 rad/s).

| Agent | Docked | 0–30° | 30–90° | 90–150° | 150–180° (behind) | Time | Fuel (Δv) | Steps over the glide slope* |
|---|---|---|---|---|---|---|---|---|
| PPO | 64 % | 71 % | 70 % | 59 % | 54 % | 4.9 min | 230 cm/s | 165 |
| **PPO + CaT** (2 seeds) | **95.5 ± 1.3 %** | 100 % | 94 % | 91 % | 97 % | 9.5 min | **50 cm/s** | **99** |
| PPO + CaT, then SCoCaT | 93 % | 100 % | 85 % | 93 % | 95 % | 11.3 min | 57 cm/s | 125 |

\* in the last 10 m in front of the port, where the approach rules apply. PPO and PPO + CaT, then SCoCaT: one training seed; PPO + CaT: mean of 2 seeds (dots in the chart are single seeds).

#### What the results show

- **Constraints as terminations make the fly-around work.** PPO + CaT docks 95.5 % of the time from anywhere around the target (94 % and 97 % for its two seeds), 97 % from directly behind it, and uses about 5× less fuel than plain PPO.
- **Plain PPO learns to go round but rushes.** It reaches the port in about 5 minutes and every failure is a crash at the port: too fast, too far off the axis or still turning. CaT's terminations near the port force a slower, straighter arrival, and that is what docks.
- **SCoCaT needs a head start here.** From scratch it never got past the easiest stage of the curriculum (0 promotions in 5M steps). Started from a trained CaT agent (seed 0, 94 %) it docks about as often (93 %), with slightly more fuel and glide-slope violations.
- **Every failure is a crash at the port or into the target.** No agent flew away or waited out the episode.

### How it was made to work

The task changes from the 6-DoF repository were small; getting agents to learn it took many attempts. The full list, with what each attempt showed: **[docs/flyaround_changes.md](docs/flyaround_changes.md)**. The changes that mattered:

1. **Progress measured round the target.** The progress reward uses the length of the shortest path round a 3 m keep-out sphere to a point 2 m in front of the port, then straight in, instead of the straight-line distance, which points through the target from behind.
2. **The safe direction in the observation.** The agent sees a unit vector along that shortest safe path, as inspection agents are given the direction to the largest unseen part of the target ([Dunlap et al.](https://arxiv.org/abs/2412.10530)). With only the reward, no agent found the way round.
3. **Training from scratch with starts from all round the target**, as in SCoCaT's full-sphere starts. Fine-tuning a trained docking agent kept its habit of flying straight at the port, into the target, and from behind it backed off to the natural resting spot behind the target and waited.
4. **A small cost per second.** Without it, waiting behind the target cost nothing, so a failed attempt (−10) was worse than not trying.
5. **A truly easy start to the curriculum.** Close starts with lenient docking limits on every check: closing speed, offset, attitude and spin. Two runs never docked once because one limit (speed, then spin) was still strict.

### Caveats

- **Few training seeds**: two for PPO + CaT, one for the others; the full multi-seed comparison will be run once inspection is added.
- **Still target only.** The agents were not trained on a tumbling target (whose spin is part of the observation), so they cannot be evaluated on one.
- **The approach rules are still broken at times.** PPO + CaT is above the glide slope for about 100 of its steps in the last 10 m; CaT's 6-DoF counterpart was similar.
- **The GIFs show chosen starts.** Starts are searched until PPO + CaT docks and, in the comparison, plain PPO does not; plain PPO docks 54 % of the time from behind.

## The problem

```mermaid
flowchart LR
    A[Chaser: 100 kg box<br/>thrust 1 N per axis<br/>wheels 0.1 N m per axis] -->|10 to 30 m from the port,<br/>0 to 180 deg off its axis| B[Target: 1000 kg, 2 m cube<br/>with solar panels, held still]
    B --> C{Touch}
    C -->|ports meet within 10 cm, under 2 cm/s,<br/>within 5 deg, spin under 0.01 rad/s| D[Docked +20]
    C -->|ports meet outside the limits,<br/>or the chaser touches the target body| E[Crash -10]
```

- **Physics**: MuJoCo in the local orbital frame (400 km orbit) with the Clohessy-Wiltshire forces and the frame's rotation added, as in [6-DoF-Orbital-Docking](https://github.com/Ashwin9084/6-DoF-Orbital-Docking#the-problem).
- **Actions**: 6 numbers in [−1, 1]: thrust along and torque about the chaser's three body axes. One step is 1 s; an episode lasts at most 3000 s (50 minutes).
- **Observation** (20 numbers): those of the 6-DoF repository (port-to-port position and velocity, distance, attitude error, relative spin) plus the unit direction along the shortest safe path to the port.
- **Reward**: progress along the safe path (+10 per 30 m), progress in attitude, small costs for thrust, torque and time (0.003 per second), +20 for docking, −10 for a crash, −50 for flying more than 60 m away.
- **Approach rules**: within the last 10 m in front of the port, stay inside a 30° cone around the port axis and under a glide slope (speed ≤ 0.5 cm/s + 0.002/s × distance along the axis). Elsewhere the only rule is not to touch the target.

## Methods

| Agent | Settings ([configs/](configs)) |
|---|---|
| PPO | [allaround_ppo.yaml](configs/allaround_ppo.yaml): PPO from scratch with the all-round curriculum, γ 0.9995, λ 0.995, costs 0.002, 8M steps |
| PPO + CaT | [allaround_cat.yaml](configs/allaround_cat.yaml): + constraints as terminations (p_max 0.5, against 80 % of the limits), 10M steps |
| PPO + CaT, then SCoCaT | [allaround_scocat_from_cat.yaml](configs/allaround_scocat_from_cat.yaml): starts from the PPO + CaT agent, adds SCoCaT's success critic, 6M more steps |

- **Curriculum**: starts come from all round the target from the first episode. Only the distance (5–8 m up to 10–30 m), the docking limits (from 50 cm, 15 cm/s, 20°, 0.2 rad/s down to the real ones) and the strength of CaT are ramped, one step whenever half of the last 30 episodes docked.
- **CaT** and **SCoCaT** work as in the [6-DoF repository](https://github.com/Ashwin9084/6-DoF-Orbital-Docking#methods): a rule violation ends the episode with a probability that grows with its size (a soft termination in PPO's advantage), and SCoCaT adds a critic that predicts docking.

## Code layout

```
src/rl_docking/
  docking6_env.py         the 6-DoF environment, with progress round the target (progress_mode),
                          the safe direction (guide_obs), the keep-out body, the rule zone, and
                          inspection (inspect, inspect_only, view_dist, start_states)
  inspection.py           the camera: surface points and what it sees
  docking6_curriculum.py  curricula; make_allaround_curriculum is the one used here (Docking6DoFAllAround-v0)
  mj_docking.py           MuJoCo physics in the orbital frame
  algos/ppo.py            PPO with CaT and the SCoCaT success critic
configs/                  inspector_pointed.yaml, inspector_pointed_scocat.yaml (the inspectors used above);
                          inspector_pointed_cat.yaml, inspector_ppo.yaml (turning itself);
                          inspector_staged*.yaml, dock_handover_cat.yaml, inspect_cat*.yaml (other attempts);
                          allaround_*.yaml (stage 1); flyaround_*.yaml (earlier attempts)
scripts/
  eval_allaround.py       400 starts per agent -> results/allaround/
  figures_allaround.py    the chart and tables
  animate_flyaround.py    MuJoCo-rendered fly-around GIFs
  eval_inspect_dock.py    inspector, then a docking agent: 200 starts -> results/inspect_dock/
  animate_inspect_dock.py the inspect-then-dock GIFs
  collect_handovers.py    the inspector's handover states, for fine-tuning a docking agent
results/runs/             the trained agents (weights, config, training log); inspector_pointed_scocat (calm)
                          and inspector_pointed_sd0/1 are the inspectors used above
docs/flyaround_changes.md every change tried, and why
tests/                    physics, environment, fly-around and PPO tests
```

## Run it

```bash
uv sync
uv run python -m pytest -q tests                                   # 139 tests

# train (about 2 hours on 8 CPU cores; async_envs runs one environment per process)
uv run python -m rl_docking.train --config configs/allaround_cat.yaml --seed 0 --cpu
uv run python -m rl_docking.train --config configs/allaround_scocat_from_cat.yaml --seed 0 --cpu \
    --set init_from=results/runs/allaround_cat_sd0/agent.pt

# evaluate, chart, animate
uv run python scripts/eval_allaround.py results/runs/allaround_*
uv run python scripts/figures_allaround.py
uv run python scripts/animate_flyaround.py --runs results/runs/allaround_cat_sd0 --bands 0-30 70-110 150-180 \
    --out results/media/flyaround.gif

# inspection: train the inspector (about 1 hour), then inspect and dock
uv run python -m rl_docking.train --config configs/inspector_pointed.yaml --seed 1 --cpu
uv run python -m rl_docking.train --config configs/inspector_pointed_scocat.yaml --seed 0 --cpu   # calm, from seed 1
uv run python scripts/eval_inspect_dock.py results/runs/inspector_pointed_scocat --docker results/runs/allaround_scocat_from_cat_sd0
uv run python scripts/animate_inspect_dock.py --inspector results/runs/inspector_pointed_scocat \
    --docker results/runs/allaround_scocat_from_cat_sd0 --dock-label "PPO + CaT, then SCoCaT" --band 150-180 --zoom 0.4 \
    --out results/media/inspect_dock_behind_calm.gif
```

## References

- E. Todorov, T. Erez, Y. Tassa, *MuJoCo: A physics engine for model-based control*, IROS 2012.
- W. H. Clohessy, R. S. Wiltshire, *Terminal guidance system for satellite rendezvous*, Journal of the Aerospace Sciences, 1960.
- J. Schulman et al., *Proximal Policy Optimization Algorithms*, 2017. [arXiv:1707.06347](https://arxiv.org/abs/1707.06347)
- E. Chane-Sane et al., *CaT: Constraints as Terminations for Legged Locomotion*, 2024. [arXiv:2403.18765](https://arxiv.org/abs/2403.18765)
- SCoCaT: success-conditioned constraints as terminations for spacecraft docking (paper under review). Code: [snt-spacer/scocat-cstr-RL-docking](https://github.com/snt-spacer/scocat-cstr-RL-docking)
- A. Y. Ng, D. Harada, S. Russell, *Policy invariance under reward transformations: Theory and application to reward shaping*, ICML 1999.
- K. Dunlap, N. Hamilton, K. L. Hobbs, *Deep Reinforcement Learning for Scalable Multiagent Spacecraft Inspection*, 2024. [arXiv:2412.10530](https://arxiv.org/abs/2412.10530)
- D. van Wijk, K. Dunlap, M. Majji, K. L. Hobbs, *Deep Reinforcement Learning for Autonomous Spacecraft Inspection using Illumination*, AAS/AIAA Astrodynamics Specialist Conference 2023. [arXiv:2308.02743](https://arxiv.org/abs/2308.02743)
- A. El-Hariry, A. Orsula, M. Geist, M. Olivares-Mendez, *RL-AVIST: Reinforcement Learning for Autonomous Visual Inspection of Space Targets*, 2025. [arXiv:2510.22699](https://arxiv.org/abs/2510.22699)
