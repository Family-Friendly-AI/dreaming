"""Tests for EPIG-Tree, DISCOVER-style, splitting and prerequisite levels."""

import jax
import jax.numpy as jnp
import numpy as np

from dreaming.allocators import discover, epig_tree, levels, splitting


def test_epig_lite_is_variance_over_tried_actions():
    q = jnp.array([[1.0, 3.0, 100.0], [2.0, 2.0, 2.0]])
    mask = jnp.array([[True, True, False], [True, True, True]])
    s = epig_tree.epig_lite_scores(q, jnp.array([1.0, 1.0]), mask)
    np.testing.assert_allclose(s, [1.0, 0.0])


def test_decision_coefficient_matches_explicit_variance():
    key = jax.random.key(0)
    n, a, p = 3, 4, 7
    psi = jax.random.normal(key, (n, a, p))
    q = jax.random.normal(jax.random.key(1), (n, a))
    pi = jax.nn.softmax(jax.random.normal(jax.random.key(2), (n, a)))
    gram = jnp.einsum("nap,nbp->nab", psi, psi)
    b = epig_tree.decision_coefficient(q, pi, gram, jnp.ones((n, a), bool), mu=2.0)
    x = psi * q[..., None]
    mean = (pi[..., None] * x).sum(1, keepdims=True)
    tr_var = (pi * ((x - mean) ** 2).sum(-1)).sum(-1)
    np.testing.assert_allclose(b, 4.0 * tr_var, rtol=1e-4)


def test_score_gradient_gram_matches_manual_softmax_linear_policy():
    w = jax.random.normal(jax.random.key(3), (5, 4))  # obs_dim 5 -> 4 actions

    def log_prob(params, o):
        return jax.nn.log_softmax(o @ params)

    obs = jax.random.normal(jax.random.key(4), (2, 5))
    gram = epig_tree.score_gradient_gram(log_prob, w, obs)
    for i in range(2):
        pi = jax.nn.softmax(obs[i] @ w)
        psi = jnp.stack([jnp.outer(obs[i], jnp.eye(4)[k] - pi).reshape(-1) for k in range(4)])
        np.testing.assert_allclose(gram[i], psi @ psi.T, rtol=1e-4, atol=1e-5)


def test_greedy_branch_counts_respects_budget_and_prefers_high_b():
    b = jnp.array([100.0, 1.0, 0.0])
    cost = jnp.array([1.0, 1.0, 1.0])
    sel, m = epig_tree.greedy_branch_counts(b, cost, jnp.ones(3, bool), n_max=10, budget=4.0)
    assert int(m.sum()) == 4 and int(m[2]) == 0 and int(m[0]) >= int(m[1])
    _, m = epig_tree.greedy_branch_counts(b, cost, jnp.ones(3, bool), n_max=10, budget=100.0, lam=20.0)
    # node 0 marginal gains: 100, 100/2 = 50, 100/6 = 16.7 -> the third is below lambda * c = 20, so m = 2
    assert int(m[0]) == 2 and int(m[1]) == 0


def test_discover_restore_scores_and_alpha_direction():
    v = jnp.array([[0.1, 0.1], [0.0, 0.4]])
    np.testing.assert_allclose(discover.discover_restore_scores(v, beta_prime=0.0), [0.1, 0.2])
    np.testing.assert_allclose(discover.discover_restore_scores(v, beta_prime=1.0), [0.1, 0.4])
    assert float(discover.adapt_alpha(0.0, 0.1)) > 0.0  # too hard -> more weight on feasibility
    assert float(discover.adapt_alpha(0.5, 0.9)) < 0.5
    assert float(discover.adapt_alpha_deadband(0.5, 0.55)) == 0.5
    d = discover.value_to_neg_steps(jnp.array(0.99**10), 0.99)
    np.testing.assert_allclose(d, -10.0, rtol=1e-4)


def test_chain_level_prefix_semantics():
    mask = levels.chain_mask(levels.DIAMOND_CHAIN)
    assert mask.shape == (9, 22)
    ach = jnp.zeros(22, bool)
    assert int(levels.chain_level(ach, mask)) == 0
    idx = {n: i for i, n in enumerate(levels.CRAFTAX_CLASSIC_ACHIEVEMENTS)}
    for name in ["collect_wood", "place_table", "make_wood_pickaxe", "collect_stone", "collect_coal"]:
        ach = ach.at[idx[name]].set(True)
    assert int(levels.chain_level(ach, mask)) == 4  # stage 5 also needs place_furnace
    ach = ach.at[idx["place_furnace"]].set(True).at[idx["collect_iron"]].set(True)
    assert int(levels.chain_level(ach, mask)) == 5  # iron does not count before the stone pickaxe


def test_fixed_effort_fixed_assignment_spreads_evenly():
    level = jnp.array([0, 0, 1, 1, 1, 2])
    valid = jnp.ones(6, bool)
    effort = jnp.array([0, 7, 0])
    sel, stage = splitting.fixed_effort_select(jax.random.key(5), level, valid, effort, n=8)
    idx = np.asarray(sel.idx)[np.asarray(sel.valid)]
    assert len(idx) == 7 and set(idx) <= {2, 3, 4}
    counts = np.bincount(idx, minlength=6)[[2, 3, 4]]
    assert counts.max() - counts.min() <= 1
    assert list(np.asarray(stage)) == [1] * 7 + [-1]


def test_fixed_effort_empty_pool_is_invalid_and_random_mode_stays_in_pool():
    level = jnp.array([0, 0, 2])
    valid = jnp.array([True, True, True])
    sel, _ = splitting.fixed_effort_select(jax.random.key(6), level, valid, jnp.array([2, 3, 0]), n=5)
    assert list(np.asarray(sel.valid)) == [True, True, False, False, False]
    sel, _ = splitting.fixed_effort_select(
        jax.random.key(7), level, valid, jnp.array([5, 0, 0]), n=5, assignment="random"
    )
    assert set(np.asarray(sel.idx)) <= {0, 1}


def test_frontier_and_optimal_effort_and_estimator():
    eff = splitting.frontier_effort(jnp.array([0, 1, 3, 2]), jnp.array([True, True, True, True]), 10, 3)
    assert list(np.asarray(eff)) == [0, 0, 10]  # level 3 == K is the target, not a pool
    eff = splitting.optimal_effort(jnp.array([0.5, 0.05]), jnp.array([1.0, 1.0]), 100)
    assert int(eff.sum()) == 100 and int(eff[1]) > int(eff[0])
    p, per = splitting.splitting_estimate(jnp.array([5.0, 2.0]), jnp.array([10.0, 8.0]))
    np.testing.assert_allclose(p, 0.125)
