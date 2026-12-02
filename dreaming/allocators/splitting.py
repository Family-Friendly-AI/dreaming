"""Allocator 8: fixed-effort multilevel splitting on the prerequisite levels.

Sources
- Glasserman, Heidelberger, Shahabuddin, Zajic, "Multilevel Splitting for Estimating Rare Event
  Probabilities", Operations Research 47(4):585-600, 1999, DOI 10.1287/opre.47.4.585.
- L'Ecuyer, Demers, Tuffin, "Splitting for rare-event simulation", WSC 2006 (tutorial): fixed effort =
  fix N_k in advance; "fixed assignment" splits each of the R_k entrance states floor(N_k/R_k) or
  floor(N_k/R_k)+1 times (lower variance than drawing starts at random with replacement).
- Kahn & Harris 1951 (original splitting), Cerou & Guyader 2007 (adaptive MLS), Huber & Kim 1996
  (weighted ensemble) for context. No JAX implementation exists; pyREVS (AMS, Apache-2.0) and WESTPA
  (WE, MIT) are only useful for cross-checking probability estimates on the synthetic chain.

Mapping to branches
- Level of a state = `levels.chain_level` (prefix of g1..gK reached). Pool E_k = archived states that FIRST
  entered level k (store them at the moment of crossing).
- Stage k+1 starts `effort[k]` branches from E_k. A branch succeeds if it reaches level >= k+1 within H;
  the first-entrance state at every newly crossed level goes into the matching pool.
- Estimate P(g) = prod_k successes_k / trials_k (unbiased when the efforts are fixed in advance).

Theory, in one line: if every level is crossed with a similar probability p regardless of where it was
entered, cost grows roughly like K^2 instead of p^-K. That breaks when one link is itself rare within H,
or when the crossing probability depends strongly on the entrance state.

Gotchas: every clone needs a fresh PRNG key; one branch can cross several levels; count failed branches
and pilot runs against the budget; report how often a stage dies out (no crossings).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array

from dreaming.allocators.common import Selection, largest_remainder_round


def fixed_effort_select(
    key: Array, level: Array, valid: Array, effort: Array, n: int, assignment: str = "fixed"
) -> tuple[Selection, Array]:
    """Assign n branch slots to entrance states: effort[k] slots start from states whose level is k.

    level: [N] int level of each archived entrance state; valid: [N] bool; effort: [K] int, sum <= n.
    assignment: "fixed" (round-robin over a random order of the pool: every state used floor or floor+1
    times) or "random" (uniform with replacement within the pool).
    Returns the selection and the stage (= start level) of every slot.
    """
    num_levels = effort.shape[0]
    k_perm, k_rand = jax.random.split(key)
    lvl = jnp.where(valid, level, num_levels + 1)
    order = jnp.lexsort((jax.random.uniform(k_perm, lvl.shape), lvl))  # by level, random within a level
    pool_size = jax.ops.segment_sum(valid.astype(jnp.int32), jnp.clip(level, 0, num_levels), num_levels + 1)
    pool_size = pool_size[:num_levels]
    pool_start = jnp.concatenate([jnp.zeros(1, jnp.int32), jnp.cumsum(pool_size)[:-1]])

    slots = jnp.arange(n)
    ends = jnp.cumsum(effort)
    stage = jnp.searchsorted(ends, slots, side="right")
    in_range = slots < ends[-1]
    stage_c = jnp.clip(stage, 0, num_levels - 1)
    size = pool_size[stage_c]
    r = slots - jnp.where(stage_c > 0, ends[stage_c - 1], 0)
    if assignment == "fixed":
        offset = r % jnp.maximum(size, 1)
    elif assignment == "random":
        offset = jnp.floor(jax.random.uniform(k_rand, (n,)) * jnp.maximum(size, 1)).astype(jnp.int32)
    else:
        raise ValueError(f"assignment must be 'fixed' or 'random', got {assignment!r}")
    idx = order[pool_start[stage_c] + offset]
    ok = in_range & (size > 0)
    return Selection(idx.astype(jnp.int32), ok), jnp.where(ok, stage_c, -1)


def frontier_effort(level: Array, valid: Array, n: int, num_levels: int) -> Array:
    """Classic sequential fixed effort: all n slots on the deepest non-empty pool below the target."""
    eligible = (valid & (level < num_levels)).astype(jnp.int32)
    present = jax.ops.segment_sum(eligible, jnp.clip(level, 0, num_levels - 1), num_levels) > 0
    deepest = jnp.max(jnp.where(present, jnp.arange(num_levels), -1))
    return jnp.where((jnp.arange(num_levels) == deepest) & (deepest >= 0), n, 0).astype(jnp.int32)


def optimal_effort(p: Array, cost: Array, n: int) -> Array:
    """Variance-optimal effort for estimating P(g): n_k proportional to sqrt((1 - p_k) / (p_k c_k)), summing to n.

    p: [K] pilot estimates of the per-level crossing probability; cost: [K] mean steps per stage-k branch.
    For discovery rather than estimation, put more effort on rare links (roughly log(K/delta) / p_k each).
    """
    p = jnp.clip(p, 1e-6, 1.0)
    return largest_remainder_round(jnp.sqrt((1.0 - p) / (p * cost)), n)


def splitting_estimate(successes: Array, trials: Array) -> tuple[Array, Array]:
    """(P_hat(g), per-level p_hat). successes/trials: [K] counts for stages 1..K; untried stages give 0."""
    p = jnp.where(trials > 0, successes / jnp.maximum(trials, 1), 0.0)
    return jnp.prod(p), p
