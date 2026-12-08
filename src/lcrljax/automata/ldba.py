"""Vectorized Limit-Deterministic Buchi Automaton (LDBA) in pure JAX.

Implements the binary-vector accepting frontier construction from Hasanbeig et al. (LCRL)
described in MSc thesis `experiments.tex` Section 7.2, fixing all three bugs from the 2022
prototype:
  1. `union_fs` is the true union `jnp.any(accepting_sets, axis=0)` (was all-zeros).
  2. `accepting_frontier_function(q, F)` properly removes the visited accepting set(s) F_i
     and resets F to `union_fs \\ F_i` (for K > 1 sets) or `union_fs` (for K == 1 set)
     whenever F becomes empty.
  3. `step(q, label)` executes the actual transition table delta(q, label) (was a no-op).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import struct


@struct.dataclass
class JaxLDBA:
    """JIT/vmap-compatible Generalized Buchi / Limit-Deterministic Buchi Automaton.

    Attributes:
        transitions:    (num_states, num_labels) int32 table delta(q, label) -> q_next.
        accepting_sets: (num_acc_sets, num_states) bool array of Generalized Buchi sets F_1..F_K.
        sink_mask:      (num_states,) bool array marking absorbing constraint-violation trap states.
        initial_state:  int32 index of q_0.
    """

    transitions: jnp.ndarray  # (Q, L) int32
    accepting_sets: jnp.ndarray  # (K, Q) bool
    sink_mask: jnp.ndarray  # (Q,) bool
    initial_state: int = struct.field(default=0, pytree_node=False)

    @property
    def num_states(self) -> int:
        return int(self.transitions.shape[0])

    @property
    def num_labels(self) -> int:
        return int(self.transitions.shape[1])

    @property
    def num_acc_sets(self) -> int:
        return int(self.accepting_sets.shape[0])

    @property
    def union_fs(self) -> jnp.ndarray:
        """Boolean mask (Q,) of all states appearing in at least one accepting set F_i."""
        return jnp.any(self.accepting_sets, axis=0)

    @property
    def initial_frontier(self) -> jnp.ndarray:
        """Initial accepting frontier F_0 = union_i F_i."""
        return self.union_fs

    def step(self, q: jnp.ndarray, label: jnp.ndarray) -> jnp.ndarray:
        """Deterministic automaton transition q' = delta(q, label)."""
        return self.transitions[q, label]

    def is_sink(self, q: jnp.ndarray) -> jnp.ndarray:
        return self.sink_mask[q]

    def accepting_frontier_update(
        self, q_next: jnp.ndarray, frontier: jnp.ndarray
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Apply the LCRL accepting frontier function Acc(q_next, F).

        Returns:
            (hit_frontier: bool, new_frontier: (Q,) bool)
            - `hit_frontier` is True iff q_next in F (triggers LCRL accepting reward).
            - When hit, every accepting set F_i containing q_next is removed from F; if F
              becomes empty, it resets to `union_fs & ~removed` (when K > 1) or `union_fs`
              (when K == 1 so repeated visits keep earning reward).
        """
        hit = frontier[q_next]
        # Accepting sets F_i that contain q_next: shape (K,)
        sets_containing_q = self.accepting_sets[:, q_next]
        # Union of states in all F_i that contain q_next: shape (Q,)
        removed = jnp.any(self.accepting_sets & sets_containing_q[:, None], axis=0)
        remaining = frontier & (~removed)

        if self.num_acc_sets == 1:
            reset_frontier = self.union_fs
        else:
            # Generalized Buchi (K >= 2): cycle to the *other* accepting sets before returning
            reset_frontier = self.union_fs & (~removed)

        updated = jnp.where(jnp.any(remaining), remaining, reset_frontier)
        new_frontier = jnp.where(hit, updated, frontier)
        return hit, new_frontier


def build_safety_only_ldba() -> JaxLDBA:
    """LDBA for G(!unsafe).

    Labels:
        0 = safe
        1 = unsafe
    States:
        0 = safe (accepting)
        1 = sink (absorbing violation trap)
    """
    transitions = jnp.array(
        [
            [0, 1],  # from safe: safe -> 0, unsafe -> sink (1)
            [1, 1],  # from sink: absorbing
        ],
        dtype=jnp.int32,
    )
    accepting_sets = jnp.array([[True, False]], dtype=bool)
    sink_mask = jnp.array([False, True], dtype=bool)
    return JaxLDBA(transitions=transitions, accepting_sets=accepting_sets, sink_mask=sink_mask, initial_state=0)


def build_safety_and_goal_ldba() -> JaxLDBA:
    """LDBA for G(!unsafe) & GF(on_target) (mission satisfaction while always safe).

    Labels (2-bit encoding: label = 2 * int(unsafe) + int(on_target)):
        0 = safe & !on_target
        1 = safe &  on_target
        2 = unsafe & !on_target
        3 = unsafe &  on_target
    States:
        0 = safe, off target
        1 = safe, on target (accepting: F_1 = {1})
        2 = sink (absorbing violation trap)
    """
    transitions = jnp.array(
        [
            [0, 1, 2, 2],  # q=0 (safe, off target)
            [0, 1, 2, 2],  # q=1 (safe, on target)
            [2, 2, 2, 2],  # q=2 (sink, absorbing)
        ],
        dtype=jnp.int32,
    )
    accepting_sets = jnp.array([[False, True, False]], dtype=bool)
    sink_mask = jnp.array([False, False, True], dtype=bool)
    return JaxLDBA(transitions=transitions, accepting_sets=accepting_sets, sink_mask=sink_mask, initial_state=0)


def build_generalized_buchi_ab_ldba() -> JaxLDBA:
    """LDBA for G(!unsafe) & GF(A) & GF(B) (two-target patrol while always safe).

    Labels:
        0 = safe & neither
        1 = safe & A
        2 = safe & B
        3 = unsafe
    States:
        0 = safe, idle
        1 = safe, at A (F_1 = {1})
        2 = safe, at B (F_2 = {2})
        3 = sink (absorbing)
    """
    transitions = jnp.array(
        [
            [0, 1, 2, 3],
            [0, 1, 2, 3],
            [0, 1, 2, 3],
            [3, 3, 3, 3],
        ],
        dtype=jnp.int32,
    )
    accepting_sets = jnp.array(
        [
            [False, True, False, False],  # F_1 = {at A}
            [False, False, True, False],  # F_2 = {at B}
        ],
        dtype=bool,
    )
    sink_mask = jnp.array([False, False, False, True], dtype=bool)
    return JaxLDBA(transitions=transitions, accepting_sets=accepting_sets, sink_mask=sink_mask, initial_state=0)
