"""Tests for the value-of-information allocator: probability identities, brute force, and edge cases."""

import itertools

import jax
import jax.numpy as jnp
import numpy as np

from dreaming.allocators import voi

K = 5


def _random_beta(seed):
    k1, k2 = jax.random.split(jax.random.key(seed))
    return jax.random.uniform(k1, (K,), minval=0.5, maxval=4.0), jax.random.uniform(k2, (K,), minval=0.5, maxval=4.0)


def test_predictive_sums_to_one_and_martingale():
    for seed, lvl in itertools.product(range(3), [0, 1, 3, K]):
        a, b = _random_beta(seed)
        p = voi.outcome_probs(a, b, lvl)
        post = voi.posterior_values(a, b, lvl)
        np.testing.assert_allclose(float(p.sum()), 1.0, rtol=1e-5)
        np.testing.assert_allclose(float((p * post).sum()), float(voi.chain_value(a, b, lvl)), rtol=1e-5)


def test_posterior_matches_explicit_count_update():
    a, b = _random_beta(7)
    lvl = 1
    post = voi.posterior_values(a, b, lvl)
    for o in range(lvl, K + 1):
        a2, b2 = voi.update_chain_counts(a, b, lvl, o)
        np.testing.assert_allclose(float(post[o]), float(voi.chain_value(a2, b2, lvl)), rtol=1e-5)


def test_outcome_probs_match_monte_carlo():
    a, b = _random_beta(11)
    lvl = 1
    key = jax.random.key(0)
    n = 200000
    q = jax.random.beta(key, a, b, (n, K))  # parameter uncertainty
    u = jax.random.uniform(jax.random.key(1), (n, K))
    passed = (u < q) | (jnp.arange(K) < lvl)
    reached = jnp.cumprod(passed, axis=1).sum(1)
    mc = np.bincount(np.asarray(reached), minlength=K + 1) / n
    np.testing.assert_allclose(np.asarray(voi.outcome_probs(a, b, lvl)), mc, atol=5e-3)


def test_voi_nonnegative_zero_when_hopeless_and_zero_at_goal():
    a, b = _random_beta(3)
    for lvl in [0, 2]:
        assert float(voi.myopic_voi(a, b, lvl, best_other=0.0)) >= 0.0
        # nothing this branch can show beats an arm that is already certain
        assert float(voi.myopic_voi(a, b, lvl, best_other=1.0)) == 0.0
    assert float(voi.myopic_voi(a, b, K, best_other=0.0)) == 0.0


def test_voi_matches_brute_force_definition():
    a, b = _random_beta(5)
    lvl, other = 1, 0.6 * float(voi.chain_value(a, b, 1))
    prior_a, prior_b = _random_beta(6)
    v_new = voi.new_state_values(prior_a, prior_b)
    p = voi.outcome_probs(a, b, lvl)
    expected = 0.0
    for o in range(lvl, K + 1):
        a2, b2 = voi.update_chain_counts(a, b, lvl, o)
        best = max(float(voi.chain_value(a2, b2, lvl)), other, float(v_new[o]) if o > lvl else 0.0)
        expected += float(p[o]) * best
    expected -= max(float(voi.chain_value(a, b, lvl)), other)
    np.testing.assert_allclose(float(voi.myopic_voi(a, b, lvl, other, v_new)), expected, rtol=1e-4, atol=1e-7)


def test_option_creation_dominates_deep_target_voi():
    # every arm is at level 0 with a tiny chance of the full chain: plain KG only pays off if the whole
    # chain is observed, but merely reaching level 1 creates a state that beats the incumbent.
    a = jnp.full(K, 1.0)
    b = jnp.full(K, 9.0)
    incumbent = float(voi.chain_value(a, b, 0))
    plain = float(voi.myopic_voi(a, b, 0, best_other=incumbent))
    with_option = float(voi.myopic_voi(a, b, 0, incumbent, voi.new_state_values(a, b)))
    assert with_option > 5 * plain > 0


def test_kg_star_at_least_myopic_and_scores_shape():
    a, b = _random_beta(9)
    other = 0.9 * float(voi.chain_value(a, b, 0))
    assert float(voi.kg_star(a, b, 0, other, None, 6)) >= float(voi.myopic_voi(a, b, 0, other)) - 1e-9
    n = 6
    aa = jnp.tile(a, (n, 1))
    bb = jnp.tile(b, (n, 1)).at[0].set(b * 0.2)  # arm 0 looks much better
    level = jnp.array([0, 0, 1, 1, 2, 2])
    group = jnp.arange(n)
    valid = jnp.ones(n, bool)
    s1 = voi.voi_scores(aa, bb, level, jnp.full(n, 10.0), group, valid, prior_a=a, prior_b=b)
    s2 = voi.voi_scores(aa, bb, level, jnp.full(n, 10.0), group, valid, prior_a=a, prior_b=b, nonmyopic=True)
    assert s1.shape == (n,) and bool((s1 >= 0).all()) and bool((s2 >= s1 - 1e-9).all())
    sel = voi.voi_select(s2, group, valid, 3, penalty=1.0)
    assert bool(sel.valid.all())


def test_best_other_values_excludes_own_group():
    values = jnp.array([0.5, 0.5, 0.2, 0.1])
    group = jnp.array([3, 3, 8, 9])
    other = voi.best_other_values(values, group, jnp.ones(4, bool))
    np.testing.assert_allclose(other, [0.2, 0.2, 0.5, 0.5])


def test_scores_are_jittable():
    a, b = _random_beta(1)
    n = 4
    f = jax.jit(
        lambda aa, bb, lv: voi.voi_scores(
            aa, bb, lv, jnp.ones(n), jnp.arange(n), jnp.ones(n, bool), prior_a=a, prior_b=b, nonmyopic=True
        )
    )
    out = f(jnp.tile(a, (n, 1)), jnp.tile(b, (n, 1)), jnp.array([0, 1, 2, 3]))
    assert out.shape == (n,)
