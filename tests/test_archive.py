"""Snapshot archive (cells, levels, entrance states, counters) and the archive allocators in the dream phase."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from craftax.craftax_classic.constants import DIRECTIONS, Action, BlockType

from dreaming.agent.networks import ActorCritic, apply_fn, init_params
from dreaming.agent.ppo import make_optimizer
from dreaming.allocators import levels
from dreaming.config import ARCHIVE_SELECTIONS, Config, DreamConfig, EnvConfig, PPOConfig, apply_method
from dreaming.envs import craftax as E
from dreaming.phases import allocate, snapshots
from dreaming.phases.dream import branch_count, make_dream_phase, rollout, select_branches
from dreaming.phases.wake import init_wake, make_wake_iteration

PARAMS = E.env_params(max_episode_steps=200)
NET = ActorCritic(E.NUM_ACTIONS, n_q_heads=3, hidden=32)
APPLY = apply_fn(NET)
FAST = init_params(NET, jax.random.key(0), E.OBS_DIM)
ACH = {name: i for i, name in enumerate(E.ACHIEVEMENTS)}


def _states(n: int, seed: int = 2):
    carry = E.reset(jax.random.split(jax.random.key(seed), n), PARAMS)
    _, out = E.step(carry, jnp.zeros(n, jnp.int32), jax.random.split(jax.random.key(seed + 1), n), PARAMS)
    return carry, out


def _candidates(n: int, td=None, num_levels: int = snapshots.NUM_LEVELS) -> snapshots.SnapshotBuffer:
    carry, out = _states(n)
    td = jnp.arange(n, dtype=jnp.float32) if td is None else td
    return snapshots.make_candidates(
        carry.state, carry.obs, out.next_obs, out.reward, out.done, td=td, num_levels=num_levels
    )


def _archive(capacity: int, cand: snapshots.SnapshotBuffer, quota: int | None = None) -> snapshots.SnapshotBuffer:
    template = jax.tree_util.tree_map(lambda x: x[0], cand.state)
    empty = snapshots.empty(template, E.OBS_DIM, capacity, cand.num_levels)
    return snapshots.insert(empty, cand, quota)


def test_achievement_order_matches_level_chain_and_cells_fit_int32():
    assert E.ACHIEVEMENTS == levels.CRAFTAX_CLASSIC_ACHIEVEMENTS
    carry, _ = _states(2)
    assert len(jax.tree_util.tree_leaves(carry.state.inventory)) == 12
    full = dataclasses.replace(
        carry.state,
        inventory=jax.tree_util.tree_map(lambda x: jnp.full_like(x, 9), carry.state.inventory),
        player_position=jnp.full_like(carry.state.player_position, 63),
    )
    assert int(E.visit_key(full).max()) == E.NUM_VISIT_KEYS - 1
    deepest = snapshots.cell_id(full, jnp.full(2, snapshots.NUM_LEVELS))
    assert int(deepest.max()) == (snapshots.NUM_LEVELS + 1) * E.NUM_VISIT_KEYS - 1 < 2**31


def test_make_candidates_computes_level_and_cell():
    carry, out = _states(3)
    ach = carry.state.achievements.at[0, ACH["collect_wood"]].set(True)
    ach = ach.at[1, ACH["collect_wood"]].set(True).at[1, ACH["place_table"]].set(True)
    state = dataclasses.replace(carry.state, achievements=ach)
    c = snapshots.make_candidates(state, carry.obs, out.next_obs, out.reward, out.done)
    assert np.asarray(c.level).tolist() == [1, 2, 0]
    np.testing.assert_array_equal(c.cell, np.asarray(c.level) * E.NUM_VISIT_KEYS + np.asarray(E.visit_key(state)))
    assert c.succ.shape == (3, snapshots.NUM_LEVELS) and c.adv_n.shape == (3, E.NUM_ACTIONS)
    assert not bool(c.first_entry.any()) and int(c.chosen.sum()) == 0


def test_entry_quota_keeps_best_entrance_state_per_level_and_shares_seen():
    cand = _candidates(6)
    entry = jnp.array([True, True, False, False, False, False])
    cell = jnp.array([10, 11, 12, 13, 14, 13])
    cand = cand.replace(
        first_entry=entry,
        level=jnp.where(entry, 1, 0),
        cell=cell,
        seen=jnp.array([0, 0, 0, 7, 0, 0]),
    )
    plain = _archive(4, cand)
    assert sorted(np.asarray(plain.td).tolist()) == [2.0, 3.0, 4.0, 5.0]
    kept = _archive(4, cand, quota=1)
    assert sorted(np.asarray(kept.td).tolist()) == [1.0, 3.0, 4.0, 5.0]  # td-1 entrance state beats td 2
    seen = dict(zip(np.asarray(kept.cell).tolist(), np.asarray(kept.seen).tolist(), strict=True))
    assert seen[13] == 7  # both slots of cell 13 carry the cell's count


def test_count_visits_counts_every_match_and_skips_invalid():
    buf = _archive(5, _candidates(3).replace(cell=jnp.array([4, 9, 4])))
    visits = jnp.array([4, 4, 9, 1, 4, 9])
    mask = jnp.array([True, True, True, True, True, False])
    buf = snapshots.count_visits(buf, visits, mask)
    by_cell = {int(c): int(s) for c, s, v in zip(buf.cell, buf.seen, buf.valid, strict=True) if v}
    assert by_cell == {4: 3, 9: 1}
    assert int(jnp.where(buf.valid, 0, buf.seen).sum()) == 0


def test_record_branches_updates_chain_counts():
    buf = _archive(3, _candidates(3, num_levels=4).replace(level=jnp.array([1, 0, 2])))
    slot = int(jnp.argmax(buf.level == 1))
    idx = jnp.array([slot, slot, 0])
    out = snapshots.record_branches(
        buf,
        idx,
        valid=jnp.array([True, True, False]),
        action=jnp.array([3, 5, 0]),
        outcome=jnp.array([[1, 3], [2, 2], [4, 4]]),
        adv=jnp.array([[1.0, 3.0], [0.5, 0.5], [9.0, 9.0]]),
        branch_returns=jnp.array([[0.0, 2.0], [1.0, 1.0], [5.0, 5.0]]),
        steps=jnp.array([10.0, 20.0, 99.0]),
    )
    # level 1: outcomes 1, 3, 2, 2 -> transition 1 passed 3 times, transition 2 passed once
    np.testing.assert_array_equal(out.succ[slot], [0, 3, 1, 0])
    np.testing.assert_array_equal(out.fail[slot], [0, 1, 2, 1])
    assert int(out.chosen[slot]) == 2 and float(out.steps[slot]) == 30.0
    np.testing.assert_allclose(float(out.disp_sum[slot]), 1.0)  # (2 - 1) + (1 - 1)
    assert float(out.adv_sum[slot, 3]) == 4.0 and int(out.adv_n[slot, 3]) == 2 and int(out.adv_n[slot, 5]) == 2
    others = np.arange(3) != slot
    assert float(out.succ[others].sum() + out.fail[others].sum() + out.steps[others].sum()) == 0.0


def test_rollout_frontier_captures_new_level_state():
    carry, _ = _states(1)
    st = carry.state
    pos = st.player_position[0]
    ahead = pos + jnp.asarray(DIRECTIONS)[jnp.asarray(st.player_direction)[0]]
    st = dataclasses.replace(st, map=st.map.at[0, ahead[0], ahead[1]].set(BlockType.TREE.value))
    keys = jax.random.split(jax.random.key(4), (6, 1))
    noise = jax.random.gumbel(jax.random.key(5), (6, 1, E.NUM_ACTIONS))
    do = jnp.array([Action.DO.value])
    ro = rollout(APPLY, FAST, st, do, jnp.array([1]), jnp.array([6]), keys, noise, PARAMS, 0.9, 9, capture=True)
    assert ro.levels is not None and ro.frontier is not None
    assert int(ro.levels[0, 0]) == 1
    assert bool(ro.frontier.found[0]) and int(ro.frontier.level[0]) == 1
    assert bool(ro.frontier.state.achievements[0, ACH["collect_wood"]])


def test_chain_beliefs_pool_counts_within_a_cell():
    buf = _archive(4, _candidates(3).replace(cell=jnp.array([1, 1, 2]), level=jnp.zeros(3, jnp.int32)))
    succ = jnp.zeros_like(buf.succ).at[:, 0].set(jnp.where(buf.cell == 1, 2.0, 0.0) * buf.valid)
    a, b, prior_a, prior_b = allocate.chain_beliefs(buf.replace(succ=succ), strength=2.0)
    ones = np.asarray(buf.valid & (buf.cell == 1))
    np.testing.assert_allclose(np.asarray(a[ones, 0]), float(prior_a[0]) + 4.0)
    two = np.asarray(buf.valid & (buf.cell == 2))
    np.testing.assert_allclose(np.asarray(a[two, 0]), float(prior_a[0]))
    np.testing.assert_allclose(float(prior_a[0] + prior_b[0]), 2.0)


@pytest.mark.parametrize("selection", ARCHIVE_SELECTIONS)
def test_archive_selection_picks_valid_slots(selection):
    buf = _archive(8, _candidates(3))
    td = snapshots.td_errors(APPLY, FAST, buf, 0.9)
    br = select_branches(APPLY, FAST, FAST, buf, td, jax.random.key(9), DreamConfig(selection=selection), 5)
    valid, idx = np.asarray(br.valid), np.asarray(br.idx)
    assert valid.any()
    assert set(idx[valid].tolist()) <= set(np.flatnonzero(np.asarray(buf.valid)).tolist())
    assert bool(((br.action >= 0) & (br.action < E.NUM_ACTIONS)).all())
    assert bool(((br.k >= 1) & (br.k <= 3)).all())


def test_splitting_uses_deepest_entrance_pool():
    cand = _candidates(5).replace(
        level=jnp.array([0, 0, 1, 2, 2]), first_entry=jnp.array([False, False, True, True, False])
    )
    buf = _archive(5, cand)
    br = select_branches(APPLY, FAST, FAST, buf, buf.td, jax.random.key(3), DreamConfig(selection="splitting"), 4)
    picked = np.asarray(br.idx)[np.asarray(br.valid)]
    assert len(picked) == 4
    assert np.asarray(buf.level)[picked].tolist() == [2] * 4 and bool(np.asarray(buf.first_entry)[picked].all())


def _tiny_cfg(**dream) -> Config:
    cfg = apply_method(
        Config(method="dream", wake_steps_per_cycle=1024, env=EnvConfig(num_envs=8, max_episode_steps=200))
    )
    opts = {"horizon": 8, "m_rollouts": 2, "update_epochs": 1, "buffer_size": 16} | dream
    return dataclasses.replace(cfg, dream=dataclasses.replace(cfg.dream, **opts), n_q_heads=3)


@pytest.mark.parametrize("selection", ARCHIVE_SELECTIONS)
def test_dream_phase_with_archive_selection_updates_counters(selection):
    cfg = _tiny_cfg(selection=selection)
    n = branch_count(cfg)
    tx = make_optimizer(cfg.dream.lr, 0.5)
    phase = make_dream_phase(cfg, APPLY, tx, PARAMS)
    buf = _archive(16, _candidates(10))
    fast, opt, new, stats, steps = phase(FAST, FAST, tx.init(FAST), buf, jax.random.key(12))
    n_valid = int(stats["dream/snapshots"])
    assert 0 < n_valid <= n and 0 < int(steps) <= n * 2 * 2 * (3 + 8)
    if int(buf.valid.sum()) + int(stats["dream/new_entries"]) <= buf.capacity:  # nothing evicted
        assert int(new.chosen.sum()) == n_valid and int(new.steps.sum()) == int(steps)
        assert float(new.succ.sum() + new.fail.sum()) >= n_valid * cfg.dream.m_rollouts
    assert int(new.seen.sum()) > 0
    assert np.isfinite(float(stats["dream/A_mean"])) and np.isfinite(float(stats["dream/level_gain_mean"]))
    phase(fast, FAST, opt, new, jax.random.key(13))
    assert phase._cache_size() == 1  # type: ignore[attr-defined]


def test_wake_archive_mode_captures_entrance_states():
    cfg = dataclasses.replace(
        _tiny_cfg(selection="voi", buffer_size=256),
        ppo=PPOConfig(num_steps=128, update_epochs=1),
    )
    tx = make_optimizer(cfg.ppo.lr, 0.5)
    wake = init_wake(jax.random.key(0), cfg.env.num_envs, PARAMS)
    template = jax.tree_util.tree_map(lambda x: x[0], wake.env.state)
    buf = snapshots.empty(template, E.OBS_DIM, cfg.dream.buffer_size)
    iteration = make_wake_iteration(cfg, APPLY, tx, PARAMS)
    _, _, _, buf, _ = iteration(FAST, tx.init(FAST), wake, buf, jax.random.key(1))
    assert buf is not None
    v = np.asarray(buf.valid)
    level = np.asarray(snapshots.achievement_level(buf.state.achievements))
    np.testing.assert_array_equal(np.asarray(buf.level)[v], level[v])
    np.testing.assert_array_equal(np.asarray(buf.cell)[v], np.asarray(snapshots.cell_id(buf.state, buf.level))[v])
    entries = v & np.asarray(buf.first_entry)
    assert entries.any() and (level[entries] >= 1).all()
    assert int(buf.seen[v].sum()) > 0
