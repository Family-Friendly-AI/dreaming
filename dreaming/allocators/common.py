"""Shared selection helpers.

Every allocator in this package ends the same way: it turns per-candidate scores or weights into a
fixed-size batch of candidate indices, so that it can run inside `jax.jit` with static shapes.

A "candidate" is one row of the arrays you pass in. Depending on the allocator, a row is either an
archived state (the allocator then also draws the alternative action) or a (state, action) pair.
`flatten_state_action` turns per-state, per-action arrays into the second form.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

_TINY = 1e-30


class Selection(NamedTuple):
    """A fixed-size batch of chosen candidates.

    idx:   [n] int32 row indices into the candidate arrays (repeats allowed for samplers with replacement).
    valid: [n] bool, False where there were not enough eligible candidates to fill slot i.
    """

    idx: Array
    valid: Array


def top_k(scores: Array, valid: Array, n: int) -> Selection:
    """Deterministic top-n by score among valid candidates."""
    s = jnp.where(valid, scores, -jnp.inf)
    vals, idx = jax.lax.top_k(s, n)
    return Selection(idx.astype(jnp.int32), jnp.isfinite(vals))


def _log_weights(weights: Array, valid: Array) -> Array:
    ok = valid & (weights > 0)
    return jnp.where(ok, jnp.log(jnp.maximum(weights, _TINY)), -jnp.inf)


def sample_without_replacement(key: Array, weights: Array, valid: Array, n: int) -> Selection:
    """n distinct candidates, drawn sequentially with probability proportional to `weights` (Gumbel top-k)."""
    logw = _log_weights(weights, valid)
    return top_k(logw + jax.random.gumbel(key, logw.shape), jnp.isfinite(logw), n)


def sample_with_replacement(key: Array, weights: Array, valid: Array, n: int) -> Selection:
    """n i.i.d. draws with probability proportional to `weights` (Go-Explore / PLR style)."""
    logw = _log_weights(weights, valid)
    idx = jax.random.categorical(key, logw, shape=(n,))
    any_ok = jnp.any(jnp.isfinite(logw))
    return Selection(idx.astype(jnp.int32), jnp.broadcast_to(any_ok, (n,)))


def dense_group_ids(group: Array, valid: Array) -> Array:
    """Relabel arbitrary integer group ids (e.g. hashed cell descriptors) to 0..N-1.

    Invalid rows all land in one shared id; callers mask them out anyway.
    """
    n = group.shape[0]
    sentinel = jnp.iinfo(group.dtype).max
    g = jnp.where(valid, group, sentinel)
    _, inv = jnp.unique(g, return_inverse=True, size=n, fill_value=sentinel)
    return inv.reshape(-1).astype(jnp.int32)


def group_sizes(group: Array, valid: Array) -> Array:
    """[N] number of valid rows in each row's group (0 for invalid rows)."""
    g = dense_group_ids(group, valid)
    sizes = jax.ops.segment_sum(valid.astype(jnp.int32), g, num_segments=group.shape[0])
    return jnp.where(valid, sizes[g], 0)


def uniform_over_groups_weights(group: Array, valid: Array) -> Array:
    """w_i = 1 / |group(i)|, so sampling rows proportional to w picks a group uniformly, then a member uniformly."""
    return jnp.where(valid, 1.0 / jnp.maximum(group_sizes(group, valid), 1), 0.0)


def greedy_diverse_select(
    scores: Array,
    group: Array,
    valid: Array,
    n: int,
    penalty: float = 1.0,
    cost: Array | None = None,
    budget: float | Array | None = None,
    additive: bool = False,
) -> Selection:
    """Greedy batch selection with a per-group diversity penalty (brief Sec. 5.2).

    At each of n steps, pick the unpicked candidate maximising
        score / (1 + penalty * picks_so_far_in_its_group)      (default; needs scores >= 0)
        score - penalty * picks_so_far_in_its_group            (additive=True; for signed scores)
    skipping candidates whose cost would exceed the remaining budget. Slots that cannot be filled are invalid.
    """
    num = scores.shape[0]
    g = dense_group_ids(group, valid)
    cost = jnp.ones(num, jnp.float32) if cost is None else cost.astype(jnp.float32)
    budget = jnp.inf if budget is None else budget

    def body(i, carry):
        taken, counts, spent, idx, ok = carry
        c = counts[g].astype(jnp.float32)
        eff = scores - penalty * c if additive else scores / (1.0 + penalty * c)
        eligible = valid & ~taken & (spent + cost <= budget)
        eff = jnp.where(eligible, eff, -jnp.inf)
        j = jnp.argmax(eff)
        good = jnp.isfinite(eff[j])
        taken = taken.at[j].set(taken[j] | good)
        counts = counts.at[g[j]].add(good.astype(jnp.int32))
        spent = spent + jnp.where(good, cost[j], 0.0)
        return taken, counts, spent, idx.at[i].set(j), ok.at[i].set(good)

    init = (
        jnp.zeros(num, bool),
        jnp.zeros(num, jnp.int32),
        jnp.float32(0.0),
        jnp.zeros(n, jnp.int32),
        jnp.zeros(n, bool),
    )
    _, _, _, idx, ok = jax.lax.fori_loop(0, n, body, init)
    return Selection(idx, ok)


def largest_remainder_round(weights: Array, total: int) -> Array:
    """Integer counts proportional to `weights` (>= 0) that sum exactly to `total` (largest-remainder rounding)."""
    w = jnp.maximum(weights, 0.0)
    raw = total * w / jnp.maximum(w.sum(), 1e-30)
    base = jnp.floor(raw)
    rem = total - base.sum()
    frac = raw - base
    rank = jnp.argsort(jnp.argsort(-frac))
    out = base + (rank < rem)
    return jnp.where(w.sum() > 0, out, 0).astype(jnp.int32)


def flatten_state_action(x: Array) -> tuple[Array, Array, Array]:
    """[S, A, ...] -> ([S*A, ...], state_idx [S*A], action_idx [S*A]) so (state, action) pairs become candidates."""
    s, a = x.shape[:2]
    flat = x.reshape(s * a, *x.shape[2:])
    state_idx = jnp.repeat(jnp.arange(s, dtype=jnp.int32), a)
    action_idx = jnp.tile(jnp.arange(a, dtype=jnp.int32), s)
    return flat, state_idx, action_idx
