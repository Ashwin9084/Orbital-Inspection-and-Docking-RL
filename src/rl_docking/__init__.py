"""rl_docking: PPO/SAC from scratch, CW dynamics, LQR/MPC baselines and the CW docking env."""

import gymnasium as gym

# Register the docking env so gym.make("CWDocking-v0") / make_env("CWDocking-v0") work.
# Any keyword of DockingEnv can be passed through make(), e.g. make_env("CWDocking-v0", lab_mode=True).
if "CWDocking-v0" not in gym.registry:
    gym.register(id="CWDocking-v0", entry_point="rl_docking.docking_env:DockingEnv")
if "CWDockingCurriculum-v0" not in gym.registry:
    # same env, but docking tolerances start lenient and tighten with success (training only)
    gym.register(id="CWDockingCurriculum-v0", entry_point="rl_docking.curriculum:make_curriculum_env")
if "Pointing-v0" not in gym.registry:
    gym.register(id="Pointing-v0", entry_point="rl_docking.pointing_env:PointingEnv")
if "Docking6DoF-v0" not in gym.registry:
    # 6-DoF docking on MuJoCo: forces + torques, port alignment, tumbling target option, CaT
    gym.register(id="Docking6DoF-v0", entry_point="rl_docking.docking6_env:Docking6dofEnv")
if "Docking6DoFCurriculum-v0" not in gym.registry:
    # same env, starts close with lenient docking and moves out / tightens with success (training only)
    gym.register(id="Docking6DoFCurriculum-v0", entry_point="rl_docking.docking6_curriculum:make_docking6_curriculum")

if "Docking6DoFFlyAround-v0" not in gym.registry:
    # docking curriculum first, then the starts swing round to behind the target (training only)
    gym.register(id="Docking6DoFFlyAround-v0", entry_point="rl_docking.docking6_curriculum:make_flyaround_curriculum")

if "Docking6DoFAllAround-v0" not in gym.registry:
    # starts from anywhere around the target from the first episode; distance and tolerances ramped (training only)
    gym.register(id="Docking6DoFAllAround-v0", entry_point="rl_docking.docking6_curriculum:make_allaround_curriculum")

if "Docking6DoFInspect-v0" not in gym.registry:
    # all-around docking, plus inspect the whole target first
    gym.register(id="Docking6DoFInspect-v0", entry_point="rl_docking.docking6_curriculum:make_inspection_curriculum")

if "Docking6DoFInspector-v0" not in gym.registry:
    # the inspector alone, from scratch: required coverage ramped from 15 % (look at the target) to 100 %
    gym.register(id="Docking6DoFInspector-v0", entry_point="rl_docking.docking6_curriculum:make_inspector_curriculum")
