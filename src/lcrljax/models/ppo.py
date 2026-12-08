"""Vectorized continuous-control PPO in Flax + Optax for LCRL product MDPs and base envs."""

from __future__ import annotations

from typing import Any, Callable

import jax
import jax.numpy as jnp
import optax
from flax import linen as nn
from flax import struct
from flax.training.train_state import TrainState

LOG_STD_MIN = -5.0
LOG_STD_MAX = 1.0


class ActorCritic(nn.Module):
    action_dim: int
    hidden: tuple[int, ...] = (64, 64)

    @nn.compact
    def __call__(self, obs: jnp.ndarray):
        x = obs
        for h in self.hidden:
            x = nn.tanh(nn.Dense(h, kernel_init=nn.initializers.orthogonal(jnp.sqrt(2.0)))(x))
        mean = nn.Dense(self.action_dim, kernel_init=nn.initializers.orthogonal(0.01))(x)
        log_std = self.param("log_std", nn.initializers.constant(-0.5), (self.action_dim,))
        log_std = jnp.clip(log_std, LOG_STD_MIN, LOG_STD_MAX)

        v = obs
        for h in self.hidden:
            v = nn.tanh(nn.Dense(h, kernel_init=nn.initializers.orthogonal(jnp.sqrt(2.0)))(v))
        value = nn.Dense(1, kernel_init=nn.initializers.orthogonal(1.0))(v)
        return mean, log_std, jnp.squeeze(value, axis=-1)


def gaussian_log_prob(action: jnp.ndarray, mean: jnp.ndarray, log_std: jnp.ndarray) -> jnp.ndarray:
    var = jnp.exp(2.0 * log_std)
    return jnp.sum(-0.5 * (((action - mean) ** 2) / var + 2.0 * log_std + jnp.log(2.0 * jnp.pi)), axis=-1)


def gaussian_entropy(log_std: jnp.ndarray) -> jnp.ndarray:
    return jnp.sum(log_std + 0.5 * jnp.log(2.0 * jnp.pi * jnp.e))


def sample_action(rng: jax.Array, mean: jnp.ndarray, log_std: jnp.ndarray):
    action = mean + jnp.exp(log_std) * jax.random.normal(rng, mean.shape)
    return action, gaussian_log_prob(action, mean, log_std)


@struct.dataclass
class PPOConfig:
    num_envs: int = struct.field(default=64, pytree_node=False)
    rollout_len: int = struct.field(default=128, pytree_node=False)
    epochs: int = struct.field(default=4, pytree_node=False)
    num_minibatches: int = struct.field(default=4, pytree_node=False)
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.005
    lr: float = 3e-4
    max_grad_norm: float = 0.5
    hidden: tuple[int, ...] = struct.field(default=(64, 64), pytree_node=False)


@struct.dataclass
class RolloutCarry:
    env_state: Any
    obs: jnp.ndarray
    rng: jax.Array


class EnvAdapter:
    """Adapts a standard (reset, step -> (s, obs, r, done, info)) env to the 6-tuple
    (s, obs, r, terminated, truncated, info) interface used by ProductMDP and PPO."""

    def __init__(
        self,
        reset_fn: Callable[[jax.Array], tuple[Any, jnp.ndarray]],
        step_fn: Callable[[Any, jnp.ndarray], tuple[Any, jnp.ndarray, jnp.ndarray, jnp.ndarray, dict]],
        obs_dim: int,
        action_dim: int,
    ) -> None:
        self._reset_fn = reset_fn
        self._step_fn = step_fn
        self.obs_dim = obs_dim
        self.action_dim = action_dim

    def reset(self, rng: jax.Array):
        return self._reset_fn(rng)

    def step(self, state: Any, action: jnp.ndarray):
        next_state, obs, reward, done, info = self._step_fn(state, action)
        terminated = jnp.array(False)
        truncated = done
        return next_state, obs, reward, terminated, truncated, info


def _select(mask: jnp.ndarray, a: jnp.ndarray, b: jnp.ndarray) -> jnp.ndarray:
    shape = (mask.shape[0],) + (1,) * (a.ndim - 1)
    return jnp.where(mask.reshape(shape), b, a)


def compute_gae(
    rewards: jnp.ndarray,
    values: jnp.ndarray,
    terminated: jnp.ndarray,
    truncated: jnp.ndarray,
    last_value: jnp.ndarray,
    next_values_pre_reset: jnp.ndarray,
    gamma: float,
    lam: float,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Generalized Advantage Estimation with exact termination vs. truncation handling."""
    def scan_fn(carry, x):
        gae, next_value = carry
        reward, value, term, trunc, next_val_pre = x
        done = term | trunc
        not_done = 1.0 - done.astype(jnp.float32)
        bootstrap = jnp.where(term, 0.0, jnp.where(trunc, next_val_pre, next_value))
        delta = reward + gamma * bootstrap - value
        gae = delta + gamma * lam * not_done * gae
        return (gae, value), gae

    _, advantages = jax.lax.scan(
        scan_fn,
        (jnp.zeros_like(last_value), last_value),
        (rewards, values, terminated, truncated, next_values_pre_reset),
        reverse=True,
    )
    return advantages, advantages + values


def make_train_state(rng: jax.Array, env, cfg: PPOConfig) -> TrainState:
    net = ActorCritic(action_dim=env.action_dim, hidden=cfg.hidden)
    params = net.init(rng, jnp.zeros((env.obs_dim,)))
    tx = optax.chain(optax.clip_by_global_norm(cfg.max_grad_norm), optax.adam(cfg.lr))
    return TrainState.create(apply_fn=net.apply, params=params, tx=tx)


def init_carry(rng: jax.Array, env, cfg: PPOConfig) -> RolloutCarry:
    rng, rng_reset = jax.random.split(rng)
    states, obs = jax.vmap(env.reset)(jax.random.split(rng_reset, cfg.num_envs))
    return RolloutCarry(env_state=states, obs=obs, rng=rng)


def make_ppo_train_step(env, cfg: PPOConfig):
    """Build a fully jitted PPO `train_step(train_state, carry, rng)` for `env`."""

    def ppo_loss(params, apply_fn, obs, actions, old_logp, old_values, advantages, returns):
        mean, log_std, value = apply_fn(params, obs)
        logp = gaussian_log_prob(actions, mean, log_std)
        ratio = jnp.exp(logp - old_logp)
        norm_adv = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        pg1 = -norm_adv * ratio
        pg2 = -norm_adv * jnp.clip(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps)
        pg_loss = jnp.mean(jnp.maximum(pg1, pg2))

        v_clipped = old_values + jnp.clip(value - old_values, -cfg.clip_eps, cfg.clip_eps)
        vf_loss = 0.5 * jnp.mean(jnp.maximum((value - returns) ** 2, (v_clipped - returns) ** 2))

        entropy = gaussian_entropy(log_std)
        loss = pg_loss + cfg.vf_coef * vf_loss - cfg.ent_coef * entropy
        return loss, {
            "pg_loss": pg_loss,
            "vf_loss": vf_loss,
            "entropy": entropy,
            "approx_kl": jnp.mean(old_logp - logp),
        }

    def train_step(train_state: TrainState, carry: RolloutCarry, rng: jax.Array):
        rng, rng_roll, rng_upd = jax.random.split(rng, 3)

        def scan_step(c: RolloutCarry, _):
            r_next, r_act, r_reset = jax.random.split(c.rng, 3)
            mean, log_std, value = train_state.apply_fn(train_state.params, c.obs)
            action, logp = sample_action(r_act, mean, log_std)
            nxt_state, nxt_obs, reward, term, trunc, info = jax.vmap(env.step)(c.env_state, action)
            _, _, nxt_val_pre = train_state.apply_fn(train_state.params, nxt_obs)

            done = term | trunc
            res_state, res_obs = jax.vmap(env.reset)(jax.random.split(r_reset, cfg.num_envs))
            final_state = jax.tree.map(lambda a, b: _select(done, a, b), nxt_state, res_state)
            final_obs = _select(done, nxt_obs, res_obs)
            new_c = RolloutCarry(env_state=final_state, obs=final_obs, rng=r_next)
            return new_c, (c.obs, action, logp, value, reward, term, trunc, nxt_val_pre, info)

        carry = carry.replace(rng=rng_roll)
        new_carry, traj = jax.lax.scan(scan_step, carry, xs=None, length=cfg.rollout_len)
        obs, actions, logp, values, rewards, term, trunc, nxt_val_pre, info = traj

        _, _, last_value = train_state.apply_fn(train_state.params, new_carry.obs)
        advantages, returns = compute_gae(
            rewards, values, term, trunc, last_value, nxt_val_pre, cfg.gamma, cfg.gae_lambda
        )

        T, N = rewards.shape
        flat = lambda x: x.reshape((T * N,) + x.shape[2:])
        batch = (flat(obs), flat(actions), flat(logp), flat(values), flat(advantages), flat(returns))
        batch_size = T * N
        mb_size = batch_size // cfg.num_minibatches

        def epoch_step(ts, epoch_rng):
            perm = jax.random.permutation(epoch_rng, batch_size)[: mb_size * cfg.num_minibatches]
            mb_idxs = perm.reshape(cfg.num_minibatches, mb_size)

            def mb_step(ts_inner, idx):
                (_, aux), grads = jax.value_and_grad(ppo_loss, has_aux=True)(
                    ts_inner.params,
                    ts_inner.apply_fn,
                    batch[0][idx],
                    batch[1][idx],
                    batch[2][idx],
                    batch[3][idx],
                    batch[4][idx],
                    batch[5][idx],
                )
                return ts_inner.apply_gradients(grads=grads), aux

            ts, aux = jax.lax.scan(mb_step, ts, mb_idxs)
            return ts, jax.tree.map(jnp.mean, aux)

        train_state, aux_epochs = jax.lax.scan(epoch_step, train_state, jax.random.split(rng_upd, cfg.epochs))
        metrics = jax.tree.map(jnp.mean, aux_epochs)
        metrics["mean_reward"] = jnp.mean(rewards)
        metrics["unsafe_steps"] = jnp.sum(info["unsafe"].astype(jnp.int32))
        metrics["unsafe_frac"] = jnp.mean(info["unsafe"].astype(jnp.float32))
        metrics["sun_violation_steps"] = jnp.sum(info["sun_violation"].astype(jnp.int32))
        metrics["wheel_violation_steps"] = jnp.sum(info["wheel_violation"].astype(jnp.int32))
        metrics["on_target_frac"] = jnp.mean(info["on_target"].astype(jnp.float32))
        metrics["mean_mission_err"] = jnp.mean(info["mission_err"])
        return train_state, new_carry.replace(rng=rng), metrics

    return jax.jit(train_step)
