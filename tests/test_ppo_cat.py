"""CaT inside PPO: delta in the rollout and in GAE."""

from dataclasses import replace

import numpy as np
import torch

from rl_docking.algos.ppo import PPOAgent, Rollout, collect_rollout, compute_gae
from rl_docking.envs import EpisodeStats, make_vec_env, space_dims


def toy_rollout(terminated, cat_delta):
    """One env, 3 steps, reward 1 per step, V = 1 everywhere."""
    T = len(terminated)
    ones = torch.ones(T, 1)
    return Rollout(obs=torch.zeros(T, 1, 1), actions=torch.zeros(T, 1, 1), log_probs=torch.zeros(T, 1),
                   values=ones.clone(), rewards=ones.clone(),
                   terminated=torch.tensor(terminated, dtype=torch.float32).view(T, 1),
                   truncated=torch.zeros(T, 1), final_values=torch.zeros(T, 1),
                   last_value=torch.ones(1),
                   cat_delta=torch.tensor(cat_delta, dtype=torch.float32).view(T, 1),
                   success=torch.zeros(T, 1), s_values=torch.zeros(T, 1),
                   s_final_values=torch.zeros(T, 1), s_last_value=torch.zeros(1))


def test_delta_one_is_exactly_a_termination():
    a_term, r_term = compute_gae(toy_rollout([0, 1, 0], [0, 0, 0]), 0.99, 0.95)
    a_cat, r_cat = compute_gae(toy_rollout([0, 0, 0], [0, 1, 0]), 0.99, 0.95)
    torch.testing.assert_close(a_cat, a_term)
    torch.testing.assert_close(r_cat, r_term)


def test_delta_zero_changes_nothing_and_partial_delta_lowers_the_value():
    a0, _ = compute_gae(toy_rollout([0, 0, 0], [0, 0, 0]), 0.99, 0.95)
    a_half, _ = compute_gae(toy_rollout([0, 0, 0], [0, 0.5, 0]), 0.99, 0.95)
    a_one, _ = compute_gae(toy_rollout([0, 0, 0], [0, 1, 0]), 0.99, 0.95)
    assert a_one[1] < a_half[1] < a0[1]                 # more risk -> less future value


def test_rollout_records_delta_including_the_step_that_ends_an_episode():
    # 2 envs that fly out of bounds fast, CaT on: every step breaks the glide slope
    kw = dict(obs_mode="rich", cat_p_max=0.2, max_dist=30.0, spawn_dist=(25.0, 28.0))
    envs = make_vec_env("CWDocking-v0", 2, 0, **kw)
    obs, _ = envs.reset(seed=0)
    cfg = {"hidden": 16, "n_layers": 1, "lr": 3e-4}
    agent = PPOAgent(*space_dims(envs), cfg, torch.device("cpu"))
    # replace the policy by "full thrust away from the target" (tiny noise) so episodes end fast
    from torch.distributions import Independent, Normal
    agent.dist = lambda o: Independent(Normal(torch.tensor([0.0, -1.0, 0.0]).expand(len(o), 3), 1e-6), 1)
    rollout, _, _ = collect_rollout(agent, envs, obs, 40, EpisodeStats(2), torch.device("cpu"))
    ended = rollout.terminated.bool()
    assert ended.any(), "the toy envs should leave the 30 m box within 40 steps"
    assert (rollout.cat_delta[ended] > 0).all()        # delta read from final_info, not lost
    assert rollout.cat_delta.max() <= 0.2 + 1e-6


def test_success_gae_ignores_cat_delta():
    # docking on the last step, a CaT violation just before it
    r = toy_rollout([0, 0, 1], [0, 1, 0])
    r = replace(r, success=torch.tensor([[0.0], [0.0], [1.0]]), s_values=torch.zeros(3, 1))
    s_view = replace(r, rewards=r.success, values=r.s_values, final_values=r.s_final_values,
                     last_value=r.s_last_value, cat_delta=torch.zeros_like(r.cat_delta))
    s_adv, _ = compute_gae(s_view, 0.99, 0.95)
    assert s_adv[0] > 0                                  # the dock 2 steps later still pulls step 0
    a, _ = compute_gae(r, 0.99, 0.95)
    a_no_cat, _ = compute_gae(replace(r, cat_delta=torch.zeros(3, 1)), 0.99, 0.95)
    assert a[0] < a_no_cat[0]                            # while the reward GAE IS cut by the violation


def test_success_critic_off_keeps_old_checkpoints_and_on_trains_it():
    from rl_docking.algos.ppo import ppo_update
    base = {"hidden": 16, "n_layers": 1, "lr": 3e-4}
    off = PPOAgent(10, 3, base, torch.device("cpu"))
    assert not any(k.startswith("success_critic") for k in off.state_dict())   # old agent.pt still loads

    envs = make_vec_env("CWDocking-v0", 2, 0, obs_mode="rich", cat_p_max=0.5)
    obs, _ = envs.reset(seed=0)
    on = PPOAgent(*space_dims(envs), {**base, "success_critic": True}, torch.device("cpu"))
    r, _, _ = collect_rollout(on, envs, obs, 16, EpisodeStats(2), torch.device("cpu"))
    adv, ret = compute_gae(r, 0.995, 0.95)
    s_view = replace(r, rewards=r.success, values=r.s_values, final_values=r.s_final_values,
                     last_value=r.s_last_value, cat_delta=torch.zeros_like(r.cat_delta))
    _, s_ret = compute_gae(s_view, 0.995, 0.95)
    before = [p.clone() for p in on.success_critic.parameters()]
    cfg = {"num_minibatches": 2, "update_epochs": 1, "norm_adv": True, "clip_coef": 0.2,
           "vf_coef": 0.5, "ent_coef": 0.0, "max_grad_norm": 0.5}
    logs = ppo_update(on, r, adv, ret, cfg, s_ret)
    assert "s_value_loss" in logs
    assert any(not torch.equal(b, p) for b, p in zip(before, on.success_critic.parameters()))


def test_scocat_can_start_from_cat_weights(tmp_path):
    """A SCoCaT agent loads a CaT agent's policy and value network; only its success critic stays fresh."""
    import torch
    from rl_docking.algos.ppo import PPOAgent, load_init
    cfg = {"hidden": 64, "n_layers": 2, "lr": 3e-4, "success_critic": False}
    cat = PPOAgent(5, 2, cfg, "cpu")
    torch.save(cat.state_dict(), tmp_path / "cat.pt")
    sco = PPOAgent(5, 2, {**cfg, "success_critic": True}, "cpu")
    missing = load_init(sco, tmp_path / "cat.pt")
    assert missing and all(k.startswith("success_critic.") for k in missing)
    for k, v in cat.state_dict().items():
        assert torch.equal(sco.state_dict()[k], v)
    # the other way round (or a different network) is refused
    torch.save(sco.state_dict(), tmp_path / "sco.pt")
    import pytest
    with pytest.raises(RuntimeError):
        load_init(PPOAgent(4, 2, cfg, "cpu"), tmp_path / "cat.pt")     # fewer inputs than saved


def test_new_inputs_start_with_zero_weights(tmp_path):
    """Loading 5-input weights into a 9-input agent: the 4 new inputs get zero weights, so the agent
    acts exactly like the saved one whatever the new inputs say."""
    import torch
    from rl_docking.algos.ppo import PPOAgent, load_init
    cfg = {"hidden": 64, "n_layers": 2, "lr": 3e-4, "success_critic": False}
    old = PPOAgent(5, 2, cfg, "cpu")
    torch.save(old.state_dict(), tmp_path / "old.pt")
    new = PPOAgent(9, 2, cfg, "cpu")
    load_init(new, tmp_path / "old.pt")
    obs = np.random.default_rng(0).normal(size=(7, 5)).astype(np.float32)
    extra = np.random.default_rng(1).normal(size=(7, 4)).astype(np.float32)
    assert np.allclose(old.act(obs, deterministic=True), new.act(np.hstack([obs, extra]), deterministic=True))
    with torch.no_grad():
        assert torch.allclose(old.critic(torch.as_tensor(obs)),
                              new.critic(torch.as_tensor(np.hstack([obs, extra]))), atol=1e-6)
