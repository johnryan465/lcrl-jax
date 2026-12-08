"""Unit and integration tests for modernized 2026 lcrl-jax (LTL, JaxLDBA, ProductMDP, PPO, CCLCRL)."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from astrojax import opssat
from astrojax.env import opssat_env as oe
from astrojax.physics.earth import igrf
from lcrljax.automata.ldba import (
    build_generalized_buchi_ab_ldba,
    build_safety_and_goal_ldba,
    build_safety_only_ldba,
)
from lcrljax.cautious.cclcrl import (
    CCLCRLConfig,
    cautious_greedy_action,
    init_cclcrl_carry,
    make_cclcrl_state,
    make_cclcrl_train_step,
)
from lcrljax.env.lcrl_env import ProductMDP, ProductMDPConfig
from lcrljax.logic.ltl import Always, Eventually, LAnd, LNot, LOr, LinearTemporalLogic, Var
from lcrljax.models.ppo import PPOConfig, compute_gae, init_carry, make_ppo_train_step, make_train_state


def test_ltl_parser_supports_full_grammar_and_multichar_atoms():
    f = LinearTemporalLogic.from_string("G(!sun_violation & !wheel_sat) & F(on_target | fallback)")
    assert isinstance(f.formula, LAnd)
    assert isinstance(f.formula.left, Always)
    assert isinstance(f.formula.right, Eventually)
    assert isinstance(f.formula.right.operand, LOr)
    assert f.atoms() == {"sun_violation", "wheel_sat", "on_target", "fallback"}
    assert "sun_violation" in str(f)
    assert "|" in str(f)

    neg = LinearTemporalLogic.from_string("!unsafe")
    assert isinstance(neg.formula, LNot)
    assert isinstance(neg.formula.operand, Var)
    assert str(neg) == "!unsafe"


def test_ldba_safety_and_goal_transitions_and_frontier():
    ldba = build_safety_and_goal_ldba()
    assert ldba.num_states == 3
    assert bool(jnp.any(ldba.union_fs))  # regression check for 2022 all-zeros bug
    assert jnp.array_equal(ldba.initial_frontier, jnp.array([False, True, False]))

    q = jnp.array(ldba.initial_state, dtype=jnp.int32)
    f = ldba.initial_frontier

    # Safe & off target (label 0) -> q=0, no accepting reward
    q = ldba.step(q, jnp.array(0))
    hit, f = ldba.accepting_frontier_update(q, f)
    assert int(q) == 0 and not bool(hit)

    # Safe & on target (label 1) -> q=1 (accepting!), reward hit & frontier stays active for K=1
    q = ldba.step(q, jnp.array(1))
    hit, f = ldba.accepting_frontier_update(q, f)
    assert int(q) == 1 and bool(hit)
    assert jnp.array_equal(f, jnp.array([False, True, False]))

    # Repeated safe & on target keeps earning accepting reward
    q = ldba.step(q, jnp.array(1))
    hit, f = ldba.accepting_frontier_update(q, f)
    assert int(q) == 1 and bool(hit)

    # Unsafe (label 2 or 3) -> absorbing sink q=2, never earns reward again
    q = ldba.step(q, jnp.array(3))
    hit, f = ldba.accepting_frontier_update(q, f)
    assert int(q) == 2 and bool(ldba.is_sink(q)) and not bool(hit)

    q = ldba.step(q, jnp.array(1))
    assert int(q) == 2  # stays trapped in sink


def test_ldba_generalized_buchi_cycles_accepting_sets():
    """For G(!unsafe) & GF(A) & GF(B), visiting A twice in a row only rewards the first visit;
    visiting B then rewards and resets the frontier to A."""
    ldba = build_generalized_buchi_ab_ldba()
    q = jnp.array(0, dtype=jnp.int32)
    f = ldba.initial_frontier
    assert jnp.array_equal(f, jnp.array([False, True, True, False]))

    # Visit A (label 1) -> hit! Frontier becomes {B}
    q = ldba.step(q, jnp.array(1))
    hit1, f = ldba.accepting_frontier_update(q, f)
    assert bool(hit1)
    assert jnp.array_equal(f, jnp.array([False, False, True, False]))

    # Visit A again -> NOT in frontier -> no reward
    q = ldba.step(q, jnp.array(1))
    hit2, f = ldba.accepting_frontier_update(q, f)
    assert not bool(hit2)

    # Visit B (label 2) -> hit! Frontier empties and resets to union \ {B} = {A}
    q = ldba.step(q, jnp.array(2))
    hit3, f = ldba.accepting_frontier_update(q, f)
    assert bool(hit3)
    assert jnp.array_equal(f, jnp.array([False, True, False, False]))

    # Now A hits again!
    q = ldba.step(q, jnp.array(1))
    hit4, f = ldba.accepting_frontier_update(q, f)
    assert bool(hit4)


def test_safety_only_ldba_jits_and_vmaps():
    ldba = build_safety_only_ldba()
    qs = jnp.array([0, 0, 1], dtype=jnp.int32)
    labels = jnp.array([0, 1, 0], dtype=jnp.int32)
    q_next = jax.jit(jax.vmap(ldba.step))(qs, labels)
    assert jnp.array_equal(q_next, jnp.array([0, 1, 1]))


def test_compute_gae_distinguishes_termination_from_truncation():
    rewards = jnp.array([[1.0], [1.0]])
    values = jnp.array([[0.5], [0.5]])
    terminated = jnp.array([[False], [True]])
    truncated = jnp.array([[False], [False]])
    last_val = jnp.array([10.0])
    next_pre = jnp.array([[0.5], [10.0]])
    gamma, lam = 0.9, 1.0

    # Terminated at t=1 -> bootstrap is 0.0 -> delta[1] = 1.0 - 0.5 = 0.5
    adv_term, _ = compute_gae(rewards, values, terminated, truncated, last_val, next_pre, gamma, lam)
    assert abs(float(adv_term[1, 0]) - 0.5) < 1e-5

    # Truncated at t=1 -> bootstrap is next_pre[1]=10.0 -> delta[1] = 1.0 + 0.9*10.0 - 0.5 = 9.5
    adv_trunc, _ = compute_gae(rewards, values, truncated, terminated, last_val, next_pre, gamma, lam)
    assert abs(float(adv_trunc[1, 0]) - 9.5) < 1e-5


def _make_opssat_product_mdp(mission: str = "nadir", horizon: int = 20):
    coeffs = igrf.load_igrf13_coeffs()
    params = opssat.default_opssat_params()
    cfg = oe.OPSSATEnvConfig(mission=mission, horizon=horizon)
    ldba = build_safety_and_goal_ldba()
    return ProductMDP(
        reset_fn=lambda r: oe.reset(r, params, cfg, coeffs),
        step_fn=lambda s, a: oe.step(s, a, params, cfg, coeffs),
        base_obs_dim=oe.OBS_DIM,
        action_dim=oe.action_dim(cfg),
        ldba=ldba,
        cfg=ProductMDPConfig(),
    )


def test_product_mdp_augments_observation_and_runs_ppo_and_cclcrl():
    env = _make_opssat_product_mdp(mission="nadir", horizon=16)
    assert env.obs_dim == oe.OBS_DIM + 2 * 3

    pstate, obs = env.reset(jax.random.PRNGKey(0))
    assert obs.shape == (env.obs_dim,)
    # One-hot q=0 is [1,0,0], frontier is [0,1,0]
    assert jnp.array_equal(obs[-6:-3], jnp.array([1.0, 0.0, 0.0]))
    assert jnp.array_equal(obs[-3:], jnp.array([0.0, 1.0, 0.0]))

    # 1. PPO smoke test on ProductMDP
    ppo_cfg = PPOConfig(num_envs=8, rollout_len=16, epochs=2, num_minibatches=2, hidden=(32, 32))
    ts = make_train_state(jax.random.PRNGKey(1), env, ppo_cfg)
    carry = init_carry(jax.random.PRNGKey(2), env, ppo_cfg)
    ppo_step = make_ppo_train_step(env, ppo_cfg)
    for i in range(2):
        ts, carry, metrics = ppo_step(ts, carry, jax.random.PRNGKey(10 + i))
        assert jnp.isfinite(metrics["mean_reward"])
        assert jnp.isfinite(metrics["pg_loss"])

    # 2. CCLCRL smoke test on ProductMDP (including cautious action filtering after warmup)
    cc_cfg = CCLCRLConfig(
        num_envs=8, rollout_len=16, epochs=2, num_minibatches=2, hidden=(32, 32), warmup_updates=1
    )
    cc_state = make_cclcrl_state(jax.random.PRNGKey(3), env, cc_cfg)
    cc_carry = init_cclcrl_carry(jax.random.PRNGKey(4), env, cc_cfg)
    cc_step = make_cclcrl_train_step(env, cc_cfg)
    for i in range(3):
        cc_state, cc_carry, cc_metrics = cc_step(cc_state, cc_carry, jax.random.PRNGKey(20 + i))
        assert jnp.isfinite(cc_metrics["mean_reward"])
        assert jnp.isfinite(cc_metrics["vc_loss"])
        assert jnp.isfinite(cc_metrics["qc_loss"])
        assert jnp.isfinite(cc_metrics["episodic_cost"])
        assert float(cc_metrics["lagrange_lambda"]) >= 0.0

    # Verify cautious_greedy_action produces finite bounded actions and boolean filter flags
    obs_batch = jnp.broadcast_to(obs[None, :], (4, env.obs_dim))
    chosen, triggered = cautious_greedy_action(
        cc_state.train_state.params, cc_state.train_state.apply_fn, obs_batch, cc_cfg
    )
    assert chosen.shape == (4, env.action_dim)
    assert triggered.shape == (4,)
    assert jnp.all(jnp.isfinite(chosen))
