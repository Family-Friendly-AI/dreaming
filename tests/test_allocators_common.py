import jax
import jax.numpy as jnp
import numpy as np

from dreaming.allocators import common


def test_top_k_masks_invalid_and_flags_unfilled_slots():
    scores = jnp.array([5.0, 1.0, 9.0, 3.0])
    valid = jnp.array([True, True, False, True])
    sel = common.top_k(scores, valid, 4)
    assert list(np.asarray(sel.idx[:3])) == [0, 3, 1]
    assert list(np.asarray(sel.valid)) == [True, True, True, False]


def test_sample_without_replacement_is_distinct_and_skips_zero_weight():
    w = jnp.array([1.0, 0.0, 2.0, 3.0, 0.5])
    sel = common.sample_without_replacement(jax.random.key(0), w, jnp.ones(5, bool), 4)
    picked = np.asarray(sel.idx)[np.asarray(sel.valid)]
    assert len(set(picked)) == len(picked) == 4
    assert 1 not in picked


def test_sample_with_replacement_follows_weights():
    w = jnp.array([1.0, 3.0])
    sel = common.sample_with_replacement(jax.random.key(1), w, jnp.ones(2, bool), 20000)
    frac = float((sel.idx == 1).mean())
    assert abs(frac - 0.75) < 0.02


def test_dense_ids_and_uniform_over_groups():
    group = jnp.array([1000, 7, 7, 7, 1000, 42])
    valid = jnp.ones(6, bool)
    g = common.dense_group_ids(group, valid)
    assert g[0] == g[4] and g[1] == g[2] == g[3] and len(set(np.asarray(g))) == 3
    w = common.uniform_over_groups_weights(group, valid)
    per_group = {int(k): float(w[group == k].sum()) for k in (1000, 7, 42)}
    assert all(abs(v - 1.0) < 1e-6 for v in per_group.values())


def test_greedy_diverse_select_spreads_groups_and_respects_budget():
    scores = jnp.array([10.0, 9.0, 8.0, 1.0])
    group = jnp.array([0, 0, 0, 1])
    sel = common.greedy_diverse_select(scores, group, jnp.ones(4, bool), 2, penalty=100.0)
    assert set(np.asarray(sel.idx)) == {0, 3}
    sel = common.greedy_diverse_select(
        scores, group, jnp.ones(4, bool), 3, penalty=0.0, cost=jnp.array([5.0, 5.0, 1.0, 1.0]), budget=6.0
    )
    assert list(np.asarray(sel.idx)[np.asarray(sel.valid)]) == [0, 2]


def test_largest_remainder_round_sums_exactly():
    out = common.largest_remainder_round(jnp.array([1.0, 1.0, 1.0]), 10)
    assert int(out.sum()) == 10 and int(out.max() - out.min()) <= 1


def test_flatten_state_action():
    x = jnp.arange(6).reshape(2, 3)
    flat, s, a = common.flatten_state_action(x)
    assert list(np.asarray(flat)) == list(range(6))
    assert list(np.asarray(s)) == [0, 0, 0, 1, 1, 1] and list(np.asarray(a)) == [0, 1, 2, 0, 1, 2]
