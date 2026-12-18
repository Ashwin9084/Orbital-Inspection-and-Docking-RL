# Learning to fly around the target: what we had to change, and why

The task: start anywhere around the target (in front, beside or directly behind it), 10 to 30 m from the
docking port, fly round without touching the target, then dock under the real limits (within 10 cm,
under 2 cm/s, within 5°, relative spin under 0.01 rad/s). In the 6-DoF stress test, every controller
(PPO, CaT, SCoCaT, LQR, the glide-slope tracker) docked 0 % from behind.

Result after the changes below (plain PPO, one seed, 8M steps, 200 new starts at 10 to 30 m):

| Start | Docked |
|---|---|
| 0–30° (in front) | 70 % |
| 30–90° | 70 % |
| 90–150° | 60 % |
| 150–180° (behind) | 64 % |

Every failure is a crash at the port or into the body: none flies away or waits out the episode.

## The changes, in the order we made them

| # | Change | Why (what we saw) | Outcome |
|---|---|---|---|
| 1 | **Progress measured around the target** (`progress_mode="around"`): length of the shortest path round a 3 m keep-out ball to an entry point 2 m in front of the port, then straight in | The straight-line progress reward points through the target from behind | Kept: it rewards going round. Not enough on its own |
| 2 | **Target body as an obstacle, rules only near the port** (`keep_out=True`, `rule_zone=10`) | Behind the port the cone rule would be broken by metres on every step and CaT would end every episode | Kept |
| 3 | **Start-angle curriculum, starting from the trained docking agents** (CaT, SCoCaT; front first, then the start band swings to behind) | Reuse the docking skill, add the fly-around | Failed: the agents **lost their docking skill** during the swing |
| 4 | Diagnosis: **learning rate** check (fine-tune in front only, lr 3e-4 vs 3e-5) | Suspected the large first updates | Both kept docking 100 %: not the learning rate. The hard side starts (crashes, −50 out of bounds) dominated the updates |
| 5 | **Rehearsal** (30 % of episodes still start in front), smaller swing steps (7.5°), more exploration noise (std 0.25) | Stop the forgetting | Forgetting fixed (SCoCaT still docked 12/12 from the front), but stuck at about 60–90° |
| 6 | Diagnosis: the stuck agents **flew away** from beside the target | | Constrained agents never even tried to go round |
| 7 | **Plain PPO** fly-around (the bold explorer), from the plain docking agent | Is the caution of the constrained agents the problem? | Got a bit further, but from beside it **drifted to the free resting spot behind the target and waited** |
| 8 | **Close-in swing** (swing the angle at 5–8 m, then move out) | A shorter detour should be easier to discover | Still stuck at about 70–95° |
| 9 | Diagnosis of the reward and the setup | | (a) **Waiting was a safe haven**: a timeout cost nothing extra, a crash cost −10. (b) **The docking prior pointed the wrong way**: "thrust straight at the port" flies into the body from the side. (c) **The observation never said where "around" was** |
| 10 | **Safe-path direction in the observation** (`guide_obs`): a unit vector along the shortest safe path, as AFRL's inspection agents see the direction to the largest unseen part of the target | Show the route instead of making the agent discover it | Kept: the key change |
| 11 | **Time cost** (`w_time=0.003` per second: waiting out a 50-minute episode costs about a crash) | Make waiting worse than trying. Per step, not at the timeout: the agent cannot see the clock | Kept |
| 12 | **From scratch, starts from anywhere around the target from the first episode** (SCoCaT-style full-sphere starts), only distance and tolerances in the curriculum | No "straight at the port" prior to unlearn | Kept: it learned to follow the arrow to the port from every direction |
| 13 | **Lenient easy end: 15 cm/s, 50 cm, 20°** (was 5 cm/s, 30 cm, 15°) | It reached the port from all round but at ~11 cm/s, so nothing counted as a dock and the curriculum never moved | Not enough on its own |
| 14 | **Lenient spin at the easy end: 0.2 rad/s** (was 0.03) | Arrivals were on target, lined up to 2° and slow enough, but **still turning** at ~0.14 rad/s | First promotions at 2.6M steps, full task (d = 1) by ~7M, 60–70 % docked from every direction |

## Lessons

- **Show the agent where to go.** A scalar progress reward said "around is good"; the agent still could not find the detour until the direction was in the observation. Prior inspection work does the same (AFRL's direction to the largest unseen cluster; RL-AVIST tracks a given path).
- **Fine-tuning a specialist can hurt.** The docking agents' "straight at the port" habit drove them into the body from the side; training from scratch with starts all round worked better.
- **Make the easy end of a curriculum genuinely easy, on every check.** Two runs failed only because one limit (closing speed, then spin) was still strict at the easy end, so the agent never saw a single success.
- **Check what "doing nothing" earns.** Waiting behind the target (a natural zero-fuel resting spot in orbit) was cheaper than a failed attempt until a time cost was added.
- **Diagnose by looking at episodes, not averages.** Each turn came from running the current weights on a few starts and asking how they ended (flew away, waited, crashed into the body, arrived too fast, arrived spinning).

## Still to do

- PPO + CaT and PPO + SCoCaT with the all-around setup (3 seeds each, running): follow the approach rules in the final 10 m, hopefully dock more often by arriving slower.
- Fuel: the PPO agent uses 2–3 m/s of Δv, about 10× the 6-DoF agents (the fuel cost is small); tighten later.
- Then the coverage reward: the arrow will point to the largest unseen part of the target instead of along the path to the port.
