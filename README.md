# lcrl-jax

Vectorized JAX implementation of **Logically Constrained Reinforcement Learning (LCRL)** and **Cautious Continuous LCRL (CCLCRL)**.

## Features
- **LTL parser** (`src/lcrljax/logic/ltl.py`) supporting safety, liveness, and composite temporal logic formulas.
- **Vectorized LDBA** (`src/lcrljax/automata/ldba.py`) with JIT-compatible transition tables and accepting-frontier updates for single-set and Generalized Büchi automata.
- **Product MDP** (`src/lcrljax/env/lcrl_env.py`) augmenting environment observations with automaton state and accepting frontier, plus safety cost tracking.
- **Continuous control PPO & CCLCRL** (`src/lcrljax/models/ppo.py`, `src/lcrljax/cautious/cclcrl.py`) implemented with Flax and Optax.

## Running tests
```bash
pytest tests -v
```
