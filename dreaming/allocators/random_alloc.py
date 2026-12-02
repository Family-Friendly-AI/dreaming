"""Allocator 1: random branching.

Convention (Go-Explore `RandomSelector`, QDax `UniformSelector`, Intelligent Go-Explore's random ablation):
uniform over occupied archive cells, then uniform over the archived states in that cell, then a uniform
alternative action. `per_cell=False` gives the other common convention (uniform over stored states,
Tavakoli et al., "Exploring Restart Distributions", 2019).

Note: the team repo's current `random_dream` mode weights snapshots by |TD error|, so it is NOT this baseline.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array

from dreaming.allocators.common import Selection, sample_with_replacement, uniform_over_groups_weights


def random_weights(cell: Array, valid: Array, per_cell: bool = True) -> Array:
    """Per-state sampling weights for the random baseline."""
    if per_cell:
        return uniform_over_groups_weights(cell, valid)
    return valid.astype(jnp.float32)


def random_select(
    key: Array, cell: Array, valid: Array, n: int, num_actions: int, per_cell: bool = True
) -> tuple[Selection, Array]:
    """n branches: (archived-state index, uniform alternative action)."""
    k_state, k_action = jax.random.split(key)
    sel = sample_with_replacement(k_state, random_weights(cell, valid, per_cell), valid, n)
    actions = jax.random.randint(k_action, (n,), 0, num_actions)
    return sel, actions
