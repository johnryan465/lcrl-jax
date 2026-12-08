"""Product MDP environment wrapper for Logically Constrained RL (pure JAX).

Wraps any functional JAX environment with a `JaxLDBA` and labeling function `label_fn(info)`
to form the product MDP M x B:
  - Product state: (env_state, q, frontier, violated)
  - Product observation: concat([base_obs, one_hot(q), frontier])
  - Reward: LCRL accepting-frontier reward (+ optional task-reward shaping)
  - Safety cost: 1.0 on constraint violation (sink transition), 0.0 otherwise (for CCLCRL)
  - Distinguishes `terminated` (entered LDBA sink) from `truncated` (episode horizon reached)
"""

from __future__ import annotations

from typing import Any, Callable

import jax
import jax.numpy as jnp
from flax import struct

from lcrljax.automata.ldba import JaxLDBA


@struct.dataclass
class ProductMDPConfig:
    accept_reward: float = 1.0  # LCRL reward for visiting the active accepting frontier
    sink_penalty: float = 1.0  # penalty when entering an LDBA violation sink state
    task_reward_weight: float = 0.25  # dense task shaping weight (0.0 = pure sparse LCRL)
    terminate_on_sink: bool = struct.field(default=True, pytree_node=False)


@struct.dataclass
class ProductState:
    env_state: Any
    q: jnp.ndarray  # int32 scalar automaton state
    frontier: jnp.ndarray  # (Q,) bool accepting frontier
    violated: jnp.ndarray  # bool: whether safety has been violated at any step in episode


def safety_goal_label_fn(info: dict[str, jnp.ndarray]) -> jnp.ndarray:
    """Default 2-bit labeling function L(s) -> {0,1,2,3} for `build_safety_and_goal_ldba`."""
    unsafe = info["unsafe"].astype(jnp.int32)
    on_target = info["on_target"].astype(jnp.int32)
    return 2 * unsafe + on_target


class ProductMDP:
    """Functional JAX wrapper turning (base_env, ldba, label_fn) into an LCRL product MDP."""

    def __init__(
        self,
        reset_fn: Callable[[jax.Array], tuple[Any, jnp.ndarray]],
        step_fn: Callable[[Any, jnp.ndarray], tuple[Any, jnp.ndarray, jnp.ndarray, jnp.ndarray, dict]],
        base_obs_dim: int,
        action_dim: int,
        ldba: JaxLDBA,
        label_fn: Callable[[dict[str, jnp.ndarray]], jnp.ndarray] = safety_goal_label_fn,
        cfg: ProductMDPConfig = ProductMDPConfig(),
    ) -> None:
        self._reset_fn = reset_fn
        self._step_fn = step_fn
        self.base_obs_dim = base_obs_dim
        self.action_dim = action_dim
        self.ldba = ldba
        self.label_fn = label_fn
        self.cfg = cfg

    @property
    def obs_dim(self) -> int:
        return self.base_obs_dim + 2 * self.ldba.num_states

    def _augment_obs(self, base_obs: jnp.ndarray, q: jnp.ndarray, frontier: jnp.ndarray) -> jnp.ndarray:
        q_onehot = jax.nn.one_hot(q, self.ldba.num_states, dtype=base_obs.dtype)
        return jnp.concatenate([base_obs, q_onehot, frontier.astype(base_obs.dtype)], axis=-1)

    def reset(self, rng: jax.Array) -> tuple[ProductState, jnp.ndarray]:
        env_state, base_obs = self._reset_fn(rng)
        q = jnp.array(self.ldba.initial_state, dtype=jnp.int32)
        frontier = self.ldba.initial_frontier
        pstate = ProductState(
            env_state=env_state,
            q=q,
            frontier=frontier,
            violated=jnp.array(False),
        )
        return pstate, self._augment_obs(base_obs, q, frontier)

    def step(
        self, pstate: ProductState, action: jnp.ndarray
    ) -> tuple[ProductState, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, dict[str, jnp.ndarray]]:
        """Step product MDP.

        Returns:
            (next_pstate, obs, reward, terminated, truncated, info)
            - `terminated`: True iff the agent entered an LDBA sink state (when terminate_on_sink=True).
            - `truncated`:  True iff the base environment reached its time horizon without terminating.
            - `info["cost"]`: 1.0 on constraint violation, 0.0 otherwise (CMDP / CCLCRL signal).
        """
        next_env_state, base_obs, base_reward, env_done, base_info = self._step_fn(pstate.env_state, action)
        label = self.label_fn(base_info)
        q_next = self.ldba.step(pstate.q, label)
        hit_frontier, new_frontier = self.ldba.accepting_frontier_update(q_next, pstate.frontier)

        in_sink = self.ldba.is_sink(q_next)
        entered_sink = in_sink & (~self.ldba.is_sink(pstate.q))
        violated = pstate.violated | in_sink

        task_r = base_info.get("task_reward", base_reward)
        reward = (
            self.cfg.accept_reward * hit_frontier.astype(jnp.float32)
            - self.cfg.sink_penalty * entered_sink.astype(jnp.float32)
            + self.cfg.task_reward_weight * task_r
        )

        terminated = in_sink if self.cfg.terminate_on_sink else jnp.array(False)
        truncated = env_done & (~terminated)

        next_pstate = ProductState(
            env_state=next_env_state,
            q=q_next,
            frontier=new_frontier,
            violated=violated,
        )
        obs = self._augment_obs(base_obs, q_next, new_frontier)
        info = dict(base_info)
        info.update({
            "automata_state": q_next,
            "accepting_hit": hit_frontier,
            "in_sink": in_sink,
            "entered_sink": entered_sink,
            "cost": in_sink.astype(jnp.float32),
            "episode_violated": violated,
        })
        return next_pstate, obs, reward, terminated, truncated, info
