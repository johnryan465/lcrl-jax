# lcrl-jax

Vectorized JAX implementation of **Logically Constrained Reinforcement Learning (LCRL)** and **Continuous Cautious LCRL (CCLCRL)** from the 2022 Oxford MSc thesis (*Reinforcement Learning for Space Operations*), modernized for Python 3.12 + JAX + Flax + Optax.

## Key 2026 correctness fixes & completions over the 2022 snapshot
- **LTL Parser (`src/lcrljax/logic/ltl.py`):** fixed `.operand` / `.arg` attribute mismatch, added `|`, `F`, `G`, `->`, and multi-character atomic propositions.
- **Vectorized LDBA (`src/lcrljax/automata/ldba.py`):**
  - Fixed `union_fs` (was initialized to all-zeros, causing LCRL reward to always be 0).
  - Fixed `accepting_frontier_update(q, F)` for both single-set Büchi ($K = 1$) and Generalized Büchi ($K \ge 2$) acceptance.
  - Implemented real transition table `delta(q, label)` (was a no-op `return q`) plus pre-built LDBAs for safety (`G(!unsafe)`), mission+safety (`G(!unsafe) & GF(on_target)`), and generalized Büchi patrol (`G(!unsafe) & GF(A) & GF(B)`).
- **Product MDP (`src/lcrljax/env/lcrl_env.py`):**
  - Concatenates `one_hot(q)` and `frontier` into product observations so policies observe the automaton state.
  - Separates true `terminated` (LDBA sink) from time-limit `truncated` (horizon) and exposes safety cost `c_t` for CMDP/CCLCRL training.
- **Continuous Control PPO & CCLCRL (`src/lcrljax/models/ppo.py`, `src/lcrljax/cautious/cclcrl.py`):**
  - Replaced broken Haiku/RLax/Brax stubs with fully jitted Flax+Optax PPO and **CCLCRL** (Chapter 6: LCRL product CMDP with Lyapunov safety critic $V_C(s)$, dual Lagrange multiplier $\lambda$, and pessimistic ensemble action-risk filter $Q_C^{\text{pess}}(s, a)$).

## Running tests
```bash
pytest tests -v
```
