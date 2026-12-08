"""Base abstractions for safe exploration / action modification."""

from __future__ import annotations

from abc import ABC, abstractmethod

import jax.numpy as jnp


class ActionModification(ABC):
    """Base interface for safe-exploration action filters."""

    @abstractmethod
    def modify(self, obs: jnp.ndarray, action: jnp.ndarray) -> jnp.ndarray:
        pass


class NoActionModification(ActionModification):
    def modify(self, obs: jnp.ndarray, action: jnp.ndarray) -> jnp.ndarray:
        return action
