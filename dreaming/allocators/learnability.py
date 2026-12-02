"""Allocator 4: learnability-based selection (SFL), with PLR-style rank + staleness sampling.

Sources
- SFL: Rutherford et al., "No Regrets: Investigating and Improving Regret Approximations for Curriculum
  Discovery", NeurIPS 2024, arXiv:2408.15099. Code: amacrutherford/sampling-for-learnability (JAX,
  Apache-2.0): `get_learnability_set` in sfl/train/minigrid_sfl.py and `_sample_learnability_buffer` in
  xland/training/train_meta_task_sfl.py. Rule: estimate success rate p per level, score p(1-p), keep the
  top K, sample uniformly from them.
- PLR: Jiang, Grefenstette, Rocktaeschel, "Prioritized Level Replay", ICML 2021. JAX port: JaxUED
  (DramaCow/jaxued, Apache-2.0) `LevelSampler.score_weights` / `staleness_weights` in level_sampler.py.
  Rank prioritisation h = (1/rank)^(1/temperature), staleness weight = (now - last_sampled), mixed as
  (1 - staleness_coef) * h + staleness_coef * staleness. SFL Appendix I.2 found p(1-p) used as the PLR
  score works better than MaxMC.

In the branch setting a "level" is an archived start state, and a natural success is "the branch reached
the next prerequisite level within H steps". Craftax is stochastic and its reward is not binary, so
compute success from the achievement flags, not from reward > 0.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array

from dreaming.allocators.common import Selection, sample_with_replacement, top_k


def learnability_scores(successes: Array, trials: Array, untried_score: float = 0.25) -> Array:
    """p(1 - p) with p = successes / trials; states never tried get `untried_score` (0.25 = the maximum)."""
    t = trials.astype(jnp.float32)
    p = successes.astype(jnp.float32) / jnp.maximum(t, 1.0)
    return jnp.where(t > 0, p * (1.0 - p), untried_score)


def sfl_select(key: Array, scores: Array, valid: Array, n: int, buffer_size: int) -> Selection:
    """SFL: keep the `buffer_size` highest-learnability states, then sample n uniformly (with replacement)."""
    buf = top_k(scores, valid & (scores > 0), buffer_size)
    pick = sample_with_replacement(key, jnp.ones(buffer_size), buf.valid, n)
    return Selection(buf.idx[pick.idx], pick.valid & buf.valid[pick.idx])


def plr_weights(
    scores: Array,
    last_sampled: Array,
    now: Array | int,
    valid: Array,
    temperature: float = 0.1,
    staleness_coef: float = 0.1,
) -> Array:
    """PLR replay distribution with rank prioritisation (defaults are the PLR README's recommendations).

    JaxUED's class defaults differ (temperature 1.0, staleness 0.5); set them explicitly in experiments.
    """
    s = jnp.where(valid, scores, -jnp.inf)
    order = jnp.argsort(-s)
    ranks = jnp.empty_like(order).at[order].set(jnp.arange(order.shape[0]) + 1)
    w_s = jnp.where(valid, (1.0 / ranks) ** (1.0 / temperature), 0.0)
    w_s = w_s / jnp.maximum(w_s.sum(), 1e-30)
    stale = jnp.where(valid, jnp.maximum(now - last_sampled, 0), 0).astype(jnp.float32)
    w_c = jnp.where(stale.sum() > 0, stale / jnp.maximum(stale.sum(), 1e-30), valid / jnp.maximum(valid.sum(), 1))
    return (1.0 - staleness_coef) * w_s + staleness_coef * w_c


def plr_select(key: Array, weights: Array, valid: Array, n: int, num_actions: int) -> tuple[Selection, Array]:
    """Sample n start states from the PLR distribution, with a uniform alternative action."""
    k_state, k_action = jax.random.split(key)
    sel = sample_with_replacement(k_state, weights, valid, n)
    return sel, jax.random.randint(k_action, (n,), 0, num_actions)
