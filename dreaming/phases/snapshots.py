"""Device snapshot archive (wake -> dream): stacked `EnvState`s plus the per-state statistics allocators read.

Every slot holds one real `EnvState`, the wake transition taken from it (for |TD|), and:
- `level`: prerequisite level on the first K stages of `levels.DIAMOND_CHAIN` (0..K)
- `cell`: archive cell, `level` x `E.visit_key` (map region x binned inventory); groups states for the
  random and count rules and for the per-cell diversity penalty
- `first_entry`: captured right after its episode first reached `level` (an entrance state for splitting)
- `seen`: visits to the slot's cell in wake and dream since it was archived (equal across a cell)
- `chosen` / `steps`: dream selections from the slot and the env steps they used (branch cost)
- `succ` / `fail` [K]: chain counts from its branch rollouts. A branch from level l whose deepest level is
  o adds a success to transitions l..o-1 and a failure to transition o (when o < K)
- `disp_sum` / `disp_n`: summed and counted dispersion (max - mean) of its M branch returns per selection
- `adv_sum` / `adv_n` [A]: summed paired advantage (branch - control) and branch rollouts per deviation action

`insert` keeps the top-C slots by |TD| (the original rule). Archive allocators pass `entry_quota`, which also
keeps up to that many entrance states per level and shares `seen` across a cell. Counters of evicted slots are
dropped with them, so the statistics come from the states currently archived.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from craftax.craftax_classic.envs.craftax_state import EnvState
from flax import struct
from jax import Array

from dreaming.agent.networks import ApplyFn, Params
from dreaming.allocators import levels
from dreaming.allocators.common import dense_group_ids
from dreaming.envs import craftax as E

NUM_LEVELS = len(levels.DIAMOND_CHAIN)


class SnapshotBuffer(struct.PyTreeNode):
    """Capacity-C pytree; `reward`/`done`/`next_obs` are the wake transition taken from `state` (for |TD|)."""

    state: EnvState
    obs: Array
    next_obs: Array
    reward: Array
    done: Array
    td: Array
    valid: Array
    level: Array
    cell: Array
    first_entry: Array
    seen: Array
    chosen: Array
    steps: Array
    succ: Array
    fail: Array
    disp_sum: Array
    disp_n: Array
    adv_sum: Array
    adv_n: Array

    @property
    def capacity(self) -> int:
        return self.td.shape[0]

    @property
    def num_levels(self) -> int:
        return self.succ.shape[-1]


def level_mask(num_levels: int = NUM_LEVELS) -> Array:
    """[K, num_achievements] stage requirements of the first K stages of the diamond chain."""
    return levels.chain_mask(levels.DIAMOND_CHAIN[:num_levels])


def achievement_level(achievements: Array, num_levels: int = NUM_LEVELS) -> Array:
    return levels.chain_level(achievements, level_mask(num_levels))


def cell_id(state: EnvState, level: Array) -> Array:
    """int32 archive cell: prerequisite level x `E.visit_key` (8x8 map region x min(inventory, 2) code)."""
    return level.astype(jnp.int32) * jnp.int32(E.NUM_VISIT_KEYS) + E.visit_key(state)


def make_candidates(
    state: EnvState,
    obs: Array,
    next_obs: Array,
    reward: Array,
    done: Array,
    td: Array | None = None,
    valid: Array | None = None,
    first_entry: Array | None = None,
    num_levels: int = NUM_LEVELS,
    num_actions: int = E.NUM_ACTIONS,
) -> SnapshotBuffer:
    """Batch of fresh slots (zero counters); `level` and `cell` are computed from `state`."""
    n = obs.shape[0]
    level = achievement_level(state.achievements, num_levels)

    def zeros(*shape: int, dtype=jnp.int32) -> Array:
        return jnp.zeros((n, *shape), dtype)

    return SnapshotBuffer(
        state=state,
        obs=obs,
        next_obs=next_obs,
        reward=reward.astype(jnp.float32),
        done=done.astype(bool),
        td=zeros(dtype=jnp.float32) if td is None else td,
        valid=jnp.ones(n, bool) if valid is None else valid,
        level=level,
        cell=cell_id(state, level),
        first_entry=zeros(dtype=bool) if first_entry is None else first_entry,
        seen=zeros(),
        chosen=zeros(),
        steps=zeros(dtype=jnp.float32),
        succ=zeros(num_levels, dtype=jnp.float32),
        fail=zeros(num_levels, dtype=jnp.float32),
        disp_sum=zeros(dtype=jnp.float32),
        disp_n=zeros(),
        adv_sum=zeros(num_actions, dtype=jnp.float32),
        adv_n=zeros(num_actions),
    )


def empty(template: EnvState, obs_dim: int, capacity: int, num_levels: int = NUM_LEVELS) -> SnapshotBuffer:
    """All-invalid buffer shaped like `capacity` copies of one unbatched `template` state."""
    state = jax.tree_util.tree_map(lambda x: jnp.zeros((capacity, *x.shape), x.dtype), template)
    obs = jnp.zeros((capacity, obs_dim), jnp.float32)
    flags = jnp.zeros(capacity, bool)
    return make_candidates(state, obs, obs, jnp.zeros(capacity, jnp.float32), flags, valid=flags, num_levels=num_levels)


def insert(buf: SnapshotBuffer, cand: SnapshotBuffer, entry_quota: int | None = None) -> SnapshotBuffer:
    """Keep the `buf.capacity` valid entries with the largest |TD| among `buf` and `cand`.

    With `entry_quota`, the `entry_quota` highest-|TD| entrance states of every level are kept first, and
    `seen` is shared across each cell (new slots inherit the count of an archived slot in the same cell).
    """
    both = jax.tree_util.tree_map(lambda a, b: jnp.concatenate([a, b]), buf, cand)
    td = jnp.where(both.valid, both.td, -jnp.inf)
    if entry_quota is None:
        _, idx = jax.lax.top_k(td, buf.capacity)
        return jax.tree_util.tree_map(lambda x: x[idx], both)
    n = td.shape[0]
    g = dense_group_ids(both.cell, both.valid)
    seen = jax.ops.segment_max(jnp.where(both.valid, both.seen, 0), g, num_segments=n)[g]
    entry = both.valid & both.first_entry
    lvl = jnp.where(entry, both.level, -1)
    order = jnp.lexsort((-td, lvl))  # by level, highest |TD| first
    ranked = jnp.arange(n) - jnp.searchsorted(lvl[order], lvl[order], side="left")
    rank = jnp.zeros(n, jnp.int32).at[order].set(ranked.astype(jnp.int32))
    protected = (entry & (rank < entry_quota)).astype(jnp.int32)
    idx = jnp.lexsort((td, protected))[::-1][: buf.capacity]  # protected first, then by |TD|
    return jax.tree_util.tree_map(lambda x: x[idx], both.replace(seen=seen))


def count_visits(buf: SnapshotBuffer, cells: Array, mask: Array) -> SnapshotBuffer:
    """Add to every valid slot the number of `cells[mask]` entries equal to its cell (Go-Explore "seen")."""
    visits = jnp.sort(jnp.where(mask, cells, jnp.iinfo(jnp.int32).max))
    hits = jnp.searchsorted(visits, buf.cell, side="right") - jnp.searchsorted(visits, buf.cell, side="left")
    return buf.replace(seen=buf.seen + jnp.where(buf.valid, hits, 0).astype(jnp.int32))


def record_branches(
    buf: SnapshotBuffer,
    idx: Array,
    valid: Array,
    action: Array,
    outcome: Array,
    adv: Array,
    branch_returns: Array,
    steps: Array,
) -> SnapshotBuffer:
    """Fold one dream phase's results into the counters of the n root slots `idx` (repeats add up).

    outcome / adv / branch_returns: [n, M] deepest level reached, branch - control return, and branch return
    of every branch rollout; steps: [n] active env steps of all 2M rollouts of the root.
    """
    t = jnp.arange(buf.num_levels)
    lvl = buf.level[idx][:, None, None]
    o = outcome[..., None]
    v = valid[:, None]
    succ = jnp.where(v, ((t >= lvl) & (t < o)).sum(1), 0).astype(jnp.float32)
    fail = jnp.where(v, (t == o).sum(1), 0).astype(jnp.float32)
    disp = branch_returns.max(1) - branch_returns.mean(1)
    m = outcome.shape[1]
    return buf.replace(
        chosen=buf.chosen.at[idx].add(valid.astype(jnp.int32)),
        steps=buf.steps.at[idx].add(jnp.where(valid, steps, 0.0)),
        succ=buf.succ.at[idx].add(succ),
        fail=buf.fail.at[idx].add(fail),
        disp_sum=buf.disp_sum.at[idx].add(jnp.where(valid, disp, 0.0)),
        disp_n=buf.disp_n.at[idx].add(valid.astype(jnp.int32)),
        adv_sum=buf.adv_sum.at[idx, action].add(jnp.where(valid, adv.sum(1), 0.0)),
        adv_n=buf.adv_n.at[idx, action].add(jnp.where(valid, m, 0)),
    )


def td_errors(apply_fn: ApplyFn, params: Params, buf: SnapshotBuffer, gamma: float) -> Array:
    """|r + gamma V(s') (1 - d) - V(s)| under `params`; 0 for invalid slots."""
    _, v, _ = apply_fn(params, buf.obs)
    _, v_next, _ = apply_fn(params, buf.next_obs)
    td = jnp.abs(buf.reward + gamma * v_next * (1.0 - buf.done) - v)
    return jnp.where(buf.valid, td, 0.0)
