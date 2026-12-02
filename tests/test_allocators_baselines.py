"""Tests for random, count-based, uncertainty, learnability and dispersion allocators."""

import jax
import jax.numpy as jnp
import numpy as np

from dreaming.allocators import count_based, dispersion, learnability, random_alloc, uncertainty


def test_random_select_is_uniform_over_cells_not_states():
    cell = jnp.array([0, 0, 0, 0, 0, 0, 0, 0, 1, 2])
    valid = jnp.ones(10, bool)
    sel, actions = random_alloc.random_select(jax.random.key(0), cell, valid, 30000, num_actions=17)
    picked_cells = np.asarray(cell[sel.idx])
    for c in range(3):
        assert abs((picked_cells == c).mean() - 1 / 3) < 0.02
    assert actions.min() >= 0 and actions.max() < 17
    sel2, _ = random_alloc.random_select(jax.random.key(0), cell, valid, 30000, 17, per_cell=False)
    assert abs((np.asarray(cell[sel2.idx]) == 0).mean() - 0.8) < 0.02


def test_go_explore_weight_formulas():
    w = count_based.go_explore_cell_weight(jnp.array([0, 3, 99]))
    np.testing.assert_allclose(w, [1.0, 0.5, 0.1], rtol=1e-6)
    w19 = count_based.go_explore_2019_cell_weight(jnp.array([0]), jnp.array([0]), jnp.array([0]))
    expected = 0.1 * (1 / 0.001) ** 0.5 + 0.3 * (1 / 0.001) ** 0.5 + 1e-5 + 1.0
    np.testing.assert_allclose(w19, [expected], rtol=1e-5)


def test_count_based_prefers_rarely_seen_cells():
    cell = jnp.array([0, 0, 0, 1])
    seen = jnp.array([99, 99, 99, 0])  # per-state copy of the cell counter
    sel, _ = count_based.count_based_select(jax.random.key(2), seen, cell, jnp.ones(4, bool), 20000, 17)
    frac_new = float((sel.idx == 3).mean())
    assert abs(frac_new - 1.0 / 1.1) < 0.02  # weights 0.1 vs 1.0 per cell


def test_uncertainty_scores_and_sign():
    q = jnp.array([[0.0, 0.0], [0.0, 2.0], [1.0, 3.0]])
    cost = jnp.array([1.0, 1.0, 2.0])
    np.testing.assert_allclose(uncertainty.ensemble_std_scores(q, cost), [0.0, 1.0, 0.5])
    sel = uncertainty.uncertainty_select(q, cost, jnp.ones(3, bool), 1)
    assert int(sel.idx[0]) == 1
    sel = uncertainty.uncertainty_select(q, cost, jnp.ones(3, bool), 1, sign=-1.0)
    assert int(sel.idx[0]) == 0


def test_learnability_scores():
    s = learnability.learnability_scores(jnp.array([0, 5, 10, 0]), jnp.array([10, 10, 10, 0]))
    np.testing.assert_allclose(s, [0.0, 0.25, 0.0, 0.25])


def test_sfl_select_only_draws_from_top_k():
    scores = jnp.array([0.01, 0.25, 0.2, 0.05, 0.24])
    sel = learnability.sfl_select(jax.random.key(3), scores, jnp.ones(5, bool), 1000, buffer_size=2)
    assert set(np.asarray(sel.idx)) == {1, 4} and bool(sel.valid.all())


def test_plr_weights_rank_and_staleness():
    scores = jnp.array([0.1, 0.9, 0.5])
    valid = jnp.ones(3, bool)
    w = learnability.plr_weights(scores, jnp.array([0, 0, 0]), 0, valid, temperature=1.0, staleness_coef=0.0)
    np.testing.assert_allclose(w, np.array([1 / 3, 1.0, 0.5]) / (1 / 3 + 1 + 0.5), rtol=1e-6)
    w = learnability.plr_weights(scores, jnp.array([10, 0, 10]), 10, valid, temperature=1.0, staleness_coef=1.0)
    np.testing.assert_allclose(w, [0.0, 1.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(float(learnability.plr_weights(scores, jnp.array([3, 1, 2]), 5, valid).sum()), 1.0)


def test_pilot_dispersion_is_max_minus_mean():
    r = jnp.array([[1.0, 2.0, 3.0], [5.0, 5.0, 5.0]])
    np.testing.assert_allclose(dispersion.pilot_dispersion(r), [1.0, 0.0])
    mask = jnp.array([[True, True, False], [True, False, False]])
    np.testing.assert_allclose(dispersion.pilot_dispersion(r, mask), [0.5, 0.0])


def test_ridge_recovers_linear_map_and_gate():
    x = jax.random.normal(jax.random.key(4), (500, 3))
    y = 2.0 * x[:, 0] - x[:, 2] + 0.5
    model = dispersion.fit_ridge(x, y, lam=1e-3)
    np.testing.assert_allclose(dispersion.predict_ridge(model, x), y, atol=1e-2)
    s = dispersion.dispersion_scores(jnp.array([1.0, 4.0]), jnp.array([2.0, 2.0]), tau=3.0)
    assert not np.isfinite(float(s[0])) and float(s[1]) == 2.0
    sel = dispersion.dispersion_select(jnp.array([1.0, 4.0]), jnp.ones(2), jnp.ones(2, bool), 2, tau=3.0)
    assert list(np.asarray(sel.valid)) == [True, False]
