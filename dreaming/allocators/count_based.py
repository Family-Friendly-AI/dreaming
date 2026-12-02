"""Allocator 2: count-based selection (Go-Explore).

Sources
- Ecoffet et al., "First return, then explore", Nature 590 (2021), arXiv:2004.12919.
  Cell weight W = 1 / sqrt(C_seen + 1); selection probability = W normalised over the archive.
  Code: uber-research/go-explore, robustified/goexplore_py/randselectors.py (`WeightedSelector`),
  run with `--seen_weight=1` (robustified/phase1_downscaled.sh).
- Ecoffet et al., "Go-Explore: a new approach for hard-exploration problems", arXiv:1901.10995 (2019).
  CntScore = sum_a w_a * (1 / (v_a + 0.001))**0.5 + 1e-5 over three counters
  (times chosen, times chosen since the cell last led to a new cell, times seen);
  CellScore = LevelWeight * (NeighborScore + CntScore + 1). Montezuma weights without domain
  knowledge: (0.1, 0, 0.3). Level and neighbour terms are domain specific and left out here.

The official repo is under Uber's non-commercial licence, so this is a reimplementation from the
formulas, not a copy.

Counts are passed per archived state (each state carries its cell's counters). Per-state weights are
divided by the cell size so that sampling states is equivalent to sampling cells by W and then a
state uniformly inside the cell.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array

from dreaming.allocators.common import Selection, group_sizes, sample_with_replacement


def go_explore_cell_weight(seen: Array) -> Array:
    """Nature 2021 weight: 1 / sqrt(C_seen + 1)."""
    return 1.0 / jnp.sqrt(seen.astype(jnp.float32) + 1.0)


def go_explore_2019_cell_weight(
    times_chosen: Array,
    times_chosen_since_new: Array,
    times_seen: Array,
    weights: tuple[float, float, float] = (0.1, 0.0, 0.3),
    eps1: float = 0.001,
    eps2: float = 1e-5,
    power: float = 0.5,
) -> Array:
    """2019 count score + 1 (no level/neighbour terms). Note the 2020 code changed eps1 to 1 and dropped eps2."""
    counts = (times_chosen, times_chosen_since_new, times_seen)
    score = jnp.zeros(times_seen.shape, jnp.float32)
    for w, c in zip(weights, counts, strict=True):
        score = score + w * (1.0 / (c.astype(jnp.float32) + eps1)) ** power
    return score + eps2 + 1.0


def per_state_weights(cell_weight: Array, cell: Array, valid: Array) -> Array:
    """Spread each cell's weight evenly over its archived states."""
    return jnp.where(valid, cell_weight / jnp.maximum(group_sizes(cell, valid), 1), 0.0)


def count_based_select(
    key: Array, seen: Array, cell: Array, valid: Array, n: int, num_actions: int
) -> tuple[Selection, Array]:
    """n branches sampled with replacement by the Nature-2021 weight, with a uniform alternative action.

    Go-Explore's "explore" step then repeats a random action (about 95% repeat probability) for up to
    100 steps; here that is the job of the shared continuation policy.
    """
    k_state, k_action = jax.random.split(key)
    w = per_state_weights(go_explore_cell_weight(seen), cell, valid)
    sel = sample_with_replacement(k_state, w, valid, n)
    actions = jax.random.randint(k_action, (n,), 0, num_actions)
    return sel, actions
