"""Continuous Cautious Logically Constrained RL (CCLCRL) — Chapter 6 of MSc thesis.

Implements the proposed continuous-state/action safe exploration extension of LCRL
(`safe_exploration.tex`), combining:
  1. LCRL Product MDP (M x LDBA) with constraint-violation cost c_t = I[q_{t+1} in Sink]
     whose discounted return estimates failure probability (1 - PSP).
  2. Lyapunov / CMDP policy optimization via a separate safety cost critic V_C(s) and
     dual Lagrange multiplier lambda >= 0:
         A_eff = (A_R - lambda * A_C) / (1 + lambda)
         lambda <- clip(lambda + lr_lambda * (J_C - safety_budget), 0, lambda_max)
  3. Pessimistic continuous action-safety ensemble Q_C^{(1..E)}(s, a) in [0, 1]
     (generalizing Cautious RL's pessimistic supervisor to continuous action spaces):
         Q_C^pess(s, a) = mean_e Q_C^{(e)}(s, a) + kappa * std_e Q_C^{(e)}(s, a)
     During exploration, if a sampled exploratory action exceeds `action_risk_budget`,
     CCLCRL selects the lowest-risk candidate among {a_exp, mean(s), 0, damped actions}.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import optax
from flax import linen as nn
from flax import struct
from flax.training.train_state import TrainState

from lcrljax.models.ppo import (
    LOG_STD_MAX,
    LOG_STD_MIN,
    RolloutCarry,
    _select,
    compute_gae,
    gaussian_entropy,
    gaussian_log_prob,
    init_carry,
    sample_action,
)


class CautiousActorCritic(nn.Module):
    action_dim: int
    hidden: tuple[int, ...] = (64, 64)
    q_ensemble_size: int = 3
    init_log_std: float = -1.5  # conservative initial feasible policy pi_0 (safe_exploration.tex Alg. 4)
    qc_init_bias: float = -2.5  # sigmoid(-2.5) ~= 0.076 < action_risk_budget (avoids blanket filtering)

    @nn.compact
    def __call__(self, obs: jnp.ndarray, action: jnp.ndarray | None = None):
        # Policy network
        x = obs
        for h in self.hidden:
            x = nn.tanh(nn.Dense(h, kernel_init=nn.initializers.orthogonal(jnp.sqrt(2.0)))(x))
        mean = nn.Dense(self.action_dim, kernel_init=nn.initializers.orthogonal(0.01))(x)
        log_std = self.param("log_std", nn.initializers.constant(self.init_log_std), (self.action_dim,))
        log_std = jnp.clip(log_std, LOG_STD_MIN, LOG_STD_MAX)

        # Reward value critic V_R(s)
        vr = obs
        for h in self.hidden:
            vr = nn.tanh(nn.Dense(h, kernel_init=nn.initializers.orthogonal(jnp.sqrt(2.0)))(vr))
        v_reward = jnp.squeeze(nn.Dense(1, kernel_init=nn.initializers.orthogonal(1.0))(vr), axis=-1)

        # Safety cost critic V_C(s) in [0, 1] (failure probability 1 - PSP)
        vc = obs
        for h in self.hidden:
            vc = nn.tanh(nn.Dense(h, kernel_init=nn.initializers.orthogonal(jnp.sqrt(2.0)))(vc))
        v_cost = nn.sigmoid(
            jnp.squeeze(
                nn.Dense(
                    1,
                    kernel_init=nn.initializers.orthogonal(0.1),
                    bias_init=nn.initializers.constant(self.qc_init_bias),
                )(vc),
                axis=-1,
            )
        )

        # Pessimistic ensemble Q_C^{(e)}(s, a) in [0, 1]
        act_in = jnp.zeros(obs.shape[:-1] + (self.action_dim,)) if action is None else jnp.clip(action, -1.0, 1.0)
        sa = jnp.concatenate([obs, act_in], axis=-1)
        q_preds = []
        for e in range(self.q_ensemble_size):
            q = sa
            for layer_idx, h in enumerate(self.hidden):
                q = nn.tanh(nn.Dense(h, name=f"qc_{e}_{layer_idx}")(q))
            q_logit = jnp.squeeze(
                nn.Dense(
                    1,
                    name=f"qc_{e}_out",
                    kernel_init=nn.initializers.orthogonal(0.1),
                    bias_init=nn.initializers.constant(self.qc_init_bias),
                )(q),
                axis=-1,
            )
            q_preds.append(nn.sigmoid(q_logit))
        q_cost_ens = jnp.stack(q_preds, axis=-1)  # (..., E)
        return mean, log_std, v_reward, v_cost, q_cost_ens


@struct.dataclass
class CCLCRLConfig:
    num_envs: int = struct.field(default=64, pytree_node=False)
    rollout_len: int = struct.field(default=128, pytree_node=False)
    epochs: int = struct.field(default=4, pytree_node=False)
    num_minibatches: int = struct.field(default=4, pytree_node=False)
    gamma: float = 0.99
    gamma_cost: float = 0.99  # long-horizon episodic failure probability V_C (1 - PSP)
    gamma_qc: float = 0.85  # short-horizon immediate-hazard Q_C^pess filter (~6-step lookahead)
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    vf_coef: float = 0.5
    vc_coef: float = 1.0
    qc_coef: float = 1.0
    ent_coef: float = 0.005
    lr: float = 3e-4
    max_grad_norm: float = 0.5
    # Cautious / Lyapunov CMDP parameters
    safety_budget: float = 0.05  # target max episodic failure probability beta (1 - PSP <= beta)
    lambda_init: float = 0.3
    lambda_lr: float = 0.25
    lambda_max: float = 2.0
    pessimism_kappa: float = 1.0  # UCB std multiplier for Q_C ensemble
    action_risk_budget: float = 0.12  # filter actions with short-horizon Q_C^pess > budget
    num_action_candidates: int = struct.field(default=6, pytree_node=False)
    warmup_updates: int = 4  # let rollouts stagger & Q_C warm up before filtering/dual updates
    hidden: tuple[int, ...] = struct.field(default=(64, 64), pytree_node=False)
    q_ensemble_size: int = struct.field(default=3, pytree_node=False)


@struct.dataclass
class CCLCRLState:
    train_state: TrainState
    lagrange_lambda: jnp.ndarray  # scalar >= 0
    update_count: jnp.ndarray  # int32 scalar


def make_cclcrl_state(rng: jax.Array, env, cfg: CCLCRLConfig) -> CCLCRLState:
    net = CautiousActorCritic(
        action_dim=env.action_dim, hidden=cfg.hidden, q_ensemble_size=cfg.q_ensemble_size
    )
    params = net.init(rng, jnp.zeros((env.obs_dim,)), jnp.zeros((env.action_dim,)))
    tx = optax.chain(optax.clip_by_global_norm(cfg.max_grad_norm), optax.adam(cfg.lr))
    ts = TrainState.create(apply_fn=net.apply, params=params, tx=tx)
    return CCLCRLState(
        train_state=ts,
        lagrange_lambda=jnp.array(cfg.lambda_init, dtype=jnp.float32),
        update_count=jnp.array(0, dtype=jnp.int32),
    )


def init_cclcrl_carry(rng: jax.Array, env, cfg: CCLCRLConfig) -> RolloutCarry:
    return init_carry(rng, env, cfg)


def pessimistic_risk(q_cost_ens: jnp.ndarray, kappa: float) -> jnp.ndarray:
    """Upper-confidence failure probability estimate mean(Q_C) + kappa * std(Q_C)."""
    return jnp.mean(q_cost_ens, axis=-1) + kappa * jnp.std(q_cost_ens, axis=-1)


def cautious_greedy_action(
    params, apply_fn, obs: jnp.ndarray, cfg: CCLCRLConfig
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Greedy deployment policy shielded by the learned pessimistic Q_C ensemble."""
    mean, _, _, _, _ = apply_fn(params, obs)
    cands = jnp.stack(
        [mean, 0.5 * mean, 0.25 * mean, jnp.zeros_like(mean), -0.25 * mean],
        axis=1,
    )  # (N, 5, A)
    batch_n, K, _ = cands.shape
    obs_rep = jnp.broadcast_to(obs[:, None, :], (batch_n, K, obs.shape[-1]))
    _, _, _, _, q_ens = apply_fn(params, obs_rep, cands)
    risks = pessimistic_risk(q_ens, cfg.pessimism_kappa)  # (N, K)
    safest_idx = jnp.argmin(risks, axis=-1)
    safest_risk = risks[jnp.arange(batch_n), safest_idx]
    trigger = (risks[:, 0] > cfg.action_risk_budget) & (safest_risk < risks[:, 0] - 0.01)
    safest_act = cands[jnp.arange(batch_n), safest_idx]
    chosen = jnp.where(trigger[:, None], safest_act, mean)
    return chosen, trigger


def make_cclcrl_train_step(env, cfg: CCLCRLConfig):
    """Build a fully jitted CCLCRL `train_step(cclcrl_state, carry, rng)` for a ProductMDP."""

    def cautious_select_action(params, apply_fn, obs, mean, log_std, rng, active_filter):
        """Sample exploratory action; if pessimistic Q_C predicts unsafe risk, select safest candidate."""
        rng_exp, rng_cand = jax.random.split(rng)
        a_exp, _ = sample_action(rng_exp, mean, log_std)

        # Candidate bank per env: [a_exp, mean, 0.5*mean, 0.0, random safe probes...]
        n_extra = max(cfg.num_action_candidates - 4, 0)
        batch_n = obs.shape[0]
        base_cands = [a_exp, mean, 0.5 * mean, jnp.zeros_like(mean)]
        if n_extra > 0:
            probes = mean[:, None, :] + 0.5 * jnp.exp(log_std)[None, None, :] * jax.random.normal(
                rng_cand, (batch_n, n_extra, env.action_dim)
            )
            cands = jnp.concatenate([jnp.stack(base_cands, axis=1), probes], axis=1)  # (N, K, A)
        else:
            cands = jnp.stack(base_cands[: cfg.num_action_candidates], axis=1)

        K = cands.shape[1]
        obs_rep = jnp.broadcast_to(obs[:, None, :], (batch_n, K, obs.shape[-1]))
        _, _, _, _, q_ens = apply_fn(params, obs_rep, cands)  # (N, K, E)
        risks = pessimistic_risk(q_ens, cfg.pessimism_kappa)  # (N, K)

        exp_risk = risks[:, 0]
        safest_idx = jnp.argmin(risks, axis=-1)  # (N,)
        safest_risk = risks[jnp.arange(batch_n), safest_idx]
        safest_act = cands[jnp.arange(batch_n), safest_idx]

        trigger = active_filter & (exp_risk > cfg.action_risk_budget) & (safest_risk < exp_risk - 0.01)
        chosen = jnp.where(trigger[:, None], safest_act, a_exp)
        logp = gaussian_log_prob(chosen, mean, log_std)
        return chosen, logp, trigger

    def loss_fn(
        params,
        apply_fn,
        obs,
        actions,
        old_logp,
        old_vr,
        adv_r,
        ret_r,
        adv_c,
        ret_c,
        qc_target,
        lam,
    ):
        mean, log_std, v_r, v_c, q_ens = apply_fn(params, obs, actions)
        logp = gaussian_log_prob(actions, mean, log_std)
        ratio = jnp.exp(logp - old_logp)

        norm_adv_r = (adv_r - adv_r.mean()) / (adv_r.std() + 1e-8)
        norm_adv_c = (adv_c - adv_c.mean()) / jnp.maximum(adv_c.std(), 1e-3)
        # Lagrangian-combined advantage: penalize cost-increasing actions proportionally to lambda
        eff_adv = (norm_adv_r - lam * norm_adv_c) / (1.0 + lam)

        pg1 = -eff_adv * ratio
        pg2 = -eff_adv * jnp.clip(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps)
        pg_loss = jnp.mean(jnp.maximum(pg1, pg2))

        vr_clipped = old_vr + jnp.clip(v_r - old_vr, -cfg.clip_eps, cfg.clip_eps)
        vr_loss = 0.5 * jnp.mean(jnp.maximum((v_r - ret_r) ** 2, (vr_clipped - ret_r) ** 2))

        # Safety value & Q-ensemble targets clipped to [0, 1] (failure probability)
        ret_c_clip = jnp.clip(ret_c, 0.0, 1.0)
        vc_loss = 0.5 * jnp.mean((v_c - ret_c_clip) ** 2)
        qc_loss = 0.5 * jnp.mean((q_ens - qc_target[:, None]) ** 2)

        entropy = gaussian_entropy(log_std)
        total = pg_loss + cfg.vf_coef * vr_loss + cfg.vc_coef * vc_loss + cfg.qc_coef * qc_loss - cfg.ent_coef * entropy
        return total, {
            "pg_loss": pg_loss,
            "vr_loss": vr_loss,
            "vc_loss": vc_loss,
            "qc_loss": qc_loss,
            "entropy": entropy,
        }

    def train_step(state: CCLCRLState, carry: RolloutCarry, rng: jax.Array):
        ts = state.train_state
        lam = state.lagrange_lambda
        active_filter = state.update_count >= cfg.warmup_updates
        rng, rng_roll, rng_upd = jax.random.split(rng, 3)

        def scan_step(c: RolloutCarry, _):
            r_next, r_act, r_reset = jax.random.split(c.rng, 3)
            mean, log_std, v_r, v_c, _ = ts.apply_fn(ts.params, c.obs)
            action, logp, filtered = cautious_select_action(
                ts.params, ts.apply_fn, c.obs, mean, log_std, r_act, active_filter
            )
            nxt_state, nxt_obs, reward, term, trunc, info = jax.vmap(env.step)(c.env_state, action)
            nxt_mean, _, nxt_vr_pre, nxt_vc_pre, _ = ts.apply_fn(ts.params, nxt_obs)
            _, _, _, _, nxt_q_ens = ts.apply_fn(ts.params, nxt_obs, nxt_mean)
            nxt_qc_pre = jnp.mean(nxt_q_ens, axis=-1)

            cost = info["cost"]
            done = term | trunc
            res_state, res_obs = jax.vmap(env.reset)(jax.random.split(r_reset, cfg.num_envs))
            final_state = jax.tree.map(lambda a, b: _select(done, a, b), nxt_state, res_state)
            final_obs = _select(done, nxt_obs, res_obs)
            new_c = RolloutCarry(env_state=final_state, obs=final_obs, rng=r_next)
            return new_c, (
                c.obs,
                action,
                logp,
                v_r,
                v_c,
                reward,
                cost,
                term,
                trunc,
                nxt_vr_pre,
                nxt_vc_pre,
                nxt_qc_pre,
                filtered,
                info,
            )

        carry = carry.replace(rng=rng_roll)
        new_carry, traj = jax.lax.scan(scan_step, carry, xs=None, length=cfg.rollout_len)
        (
            obs,
            actions,
            logp,
            v_r,
            v_c,
            rewards,
            costs,
            term,
            trunc,
            nxt_vr_pre,
            nxt_vc_pre,
            nxt_qc_pre,
            filtered,
            info,
        ) = traj

        _, _, last_vr, last_vc, _ = ts.apply_fn(ts.params, new_carry.obs)
        adv_r, ret_r = compute_gae(
            rewards, v_r, term, trunc, last_vr, nxt_vr_pre, cfg.gamma, cfg.gae_lambda
        )
        adv_c, ret_c = compute_gae(
            costs, v_c, term, trunc, last_vc, nxt_vc_pre, cfg.gamma_cost, cfg.gae_lambda
        )
        # Short-horizon TD target for pessimistic Q_C(s, a): immediate hazard risk (gamma_qc)
        not_term = 1.0 - term.astype(jnp.float32)
        qc_target = jnp.clip(costs + cfg.gamma_qc * not_term * nxt_qc_pre, 0.0, 1.0)

        T, N = rewards.shape
        flat = lambda x: x.reshape((T * N,) + x.shape[2:])
        batch = (
            flat(obs),
            flat(actions),
            flat(logp),
            flat(v_r),
            flat(adv_r),
            flat(ret_r),
            flat(adv_c),
            flat(ret_c),
            flat(qc_target),
        )
        batch_size = T * N
        mb_size = batch_size // cfg.num_minibatches

        def epoch_step(ts_ep, epoch_rng):
            perm = jax.random.permutation(epoch_rng, batch_size)[: mb_size * cfg.num_minibatches]
            mb_idxs = perm.reshape(cfg.num_minibatches, mb_size)

            def mb_step(ts_in, idx):
                (_, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(
                    ts_in.params,
                    ts_in.apply_fn,
                    batch[0][idx],
                    batch[1][idx],
                    batch[2][idx],
                    batch[3][idx],
                    batch[4][idx],
                    batch[5][idx],
                    batch[6][idx],
                    batch[7][idx],
                    batch[8][idx],
                    lam,
                )
                return ts_in.apply_gradients(grads=grads), aux

            ts_ep, aux = jax.lax.scan(mb_step, ts_ep, mb_idxs)
            return ts_ep, jax.tree.map(jnp.mean, aux)

        new_ts, aux_epochs = jax.lax.scan(epoch_step, ts, jax.random.split(rng_upd, cfg.epochs))

        # Dual ascent on Lagrange multiplier against empirical episodic failure rate J_D = 1 - PSP
        # Wait until warmup_updates so episodes are staggered across rollout boundaries (no u=1 truncation bias).
        num_done = jnp.sum((term | trunc).astype(jnp.float32))
        episodic_cost = jnp.where(
            num_done > 0.0,
            jnp.sum(costs) / jnp.maximum(num_done, 1.0),
            jnp.mean(costs),
        )
        updated_lam = jnp.clip(
            lam + cfg.lambda_lr * (episodic_cost - cfg.safety_budget),
            0.0,
            cfg.lambda_max,
        )
        new_lam = jnp.where(active_filter, updated_lam, lam)
        new_state = CCLCRLState(
            train_state=new_ts,
            lagrange_lambda=new_lam,
            update_count=state.update_count + 1,
        )

        metrics = jax.tree.map(jnp.mean, aux_epochs)
        metrics["mean_reward"] = jnp.mean(rewards)
        metrics["mean_cost"] = jnp.mean(costs)
        metrics["episodic_cost"] = episodic_cost
        metrics["lagrange_lambda"] = new_lam
        metrics["cautious_filtered_frac"] = jnp.mean(filtered.astype(jnp.float32))
        metrics["unsafe_steps"] = jnp.sum(info["unsafe"].astype(jnp.int32))
        metrics["unsafe_frac"] = jnp.mean(info["unsafe"].astype(jnp.float32))
        metrics["sun_violation_steps"] = jnp.sum(info["sun_violation"].astype(jnp.int32))
        metrics["wheel_violation_steps"] = jnp.sum(info["wheel_violation"].astype(jnp.int32))
        metrics["on_target_frac"] = jnp.mean(info["on_target"].astype(jnp.float32))
        metrics["mean_mission_err"] = jnp.mean(info["mission_err"])
        return new_state, new_carry.replace(rng=rng), metrics

    return jax.jit(train_step)
