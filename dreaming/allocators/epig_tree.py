"""Allocator 6: gradient-information-based selection (EPIG-Tree).

Source
- Khomich, Hermansson, Hakimi, "EPIG-Tree: Compute-Optimal Branching for Gradient-Efficient
  Reinforcement Learning", arXiv:2609.20004 (Sep 2026). No code released.
  Node contribution to the policy gradient: g_h = mu_h E_{a~pi_h}[psi_h(a) Q_h(a)], psi = grad log pi.
  Decision coefficient   B_h = mu_h^2 tr(Var_{a~pi_h}[psi_h(a) Q_h(a)])
  Branch score (Eq. 11)  S(h) = B_h / (c_h (m_h + 1)^2 + eps),  m_h = branches already placed at h
  Marginal gain (Eq. 10) B_h / (m_h (m_h + 1)) - lambda c_h; greedy: keep adding a branch at argmax S
  among nodes with positive gain until the budget runs out.
  Lite variant: S(h) = Var_a[Q_hat_h(a)] / c_h.
  Suffix repeats per edge: n_e proportional to w_e ||psi_e|| sigma_e / sqrt(c_e).

Notes
- The paper's Eq. 10 and Eq. 11 use different denominators (m(m+1) vs (m+1)^2) and give no value for
  lambda. This file uses (m+1)^2 for ranking and m(m+1) for the stopping rule, as in Alg. 1.
- Despite the name it does not use the mutual-information EPIG of Bickford Smith et al. (AISTATS 2023);
  that estimator is in reference_code/epig/epig_probs.py if you want a separate "literal EPIG" allocator.
- psi only exists for the learner policy. If branches follow a fixed exploration policy, compute psi
  under the learner that will train on the data, or use the Lite score.
- The paper reports falling back to roughly uniform with tiny action spaces or sparse rewards, which is
  Craftax-Classic's regime (17 actions, sparse achievements). A tie with uniform is a plausible result.
"""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax import Array

from dreaming.allocators.common import Selection, largest_remainder_round


def _action_weights(action_mask: Array, pi: Array | None) -> Array:
    w = action_mask.astype(jnp.float32) if pi is None else pi * action_mask
    return w / jnp.maximum(w.sum(-1, keepdims=True), 1e-30)


def epig_lite_scores(q_hat: Array, cost: Array, action_mask: Array, pi: Array | None = None) -> Array:
    """Var_a[Q_hat(s, a)] / c(s). q_hat, action_mask, pi: [N, A] (mask = actions with pilot data)."""
    w = _action_weights(action_mask, pi)
    mean = (w * q_hat).sum(-1, keepdims=True)
    var = (w * (q_hat - mean) ** 2).sum(-1)
    return var / cost


def decision_coefficient(q_hat: Array, pi: Array, gram: Array, action_mask: Array, mu: Array | float = 1.0) -> Array:
    """B = mu^2 tr(Var_{a~pi}[psi(a) Q(a)]) from the score-gradient Gram matrix G[a, a'] = psi(a) . psi(a').

    tr Var = sum_a w_a Q_a^2 G_aa - sum_{a,a'} w_a w_a' Q_a Q_a' G_aa'.
    """
    w = _action_weights(action_mask, pi)
    wq = w * q_hat
    diag = jnp.diagonal(gram, axis1=-2, axis2=-1)
    first = (w * q_hat**2 * diag).sum(-1)
    second = jnp.einsum("na,nab,nb->n", wq, gram, wq)
    return jnp.asarray(mu) ** 2 * jnp.maximum(first - second, 0.0)


def epig_grad_scores(b_coef: Array, cost: Array, m: Array, eps: float = 1e-8) -> Array:
    """S = B / (c (m + 1)^2 + eps)."""
    return b_coef / (cost * (m + 1.0) ** 2 + eps)


def score_gradient_gram(log_prob_fn: Callable[[object, Array], Array], params: object, obs: Array) -> Array:
    """[N, A, A] Gram of psi(a) = grad_theta log pi(a | s) for each observation.

    log_prob_fn(params, obs_single) -> [A] log-probabilities. Uses one reverse-mode pass per action
    (jacrev), mapped over states with lax.map to keep memory at A x |theta| per state.
    """

    def one(o):
        jac = jax.jacrev(lambda p: log_prob_fn(p, o))(params)
        leaves = jax.tree_util.tree_leaves(jac)
        a = leaves[0].shape[0]
        flat = jnp.concatenate([x.reshape(a, -1) for x in leaves], axis=1)
        return flat @ flat.T

    return jax.lax.map(one, obs)


def greedy_branch_counts(
    b_coef: Array,
    cost: Array,
    valid: Array,
    n_max: int,
    budget: float | Array = jnp.inf,
    lam: float = 0.0,
    m0: Array | None = None,
    eps: float = 1e-8,
) -> tuple[Selection, Array]:
    """EPIG-Tree Alg. 1. Returns the sequence of chosen nodes (repeats allowed) and final counts m [N]."""
    num = b_coef.shape[0]
    m_init = jnp.zeros(num, jnp.float32) if m0 is None else m0.astype(jnp.float32)

    def body(i, carry):
        m, spent, idx, ok = carry
        gain = jnp.where(m == 0, b_coef, b_coef / jnp.maximum(m * (m + 1.0), 1.0)) - lam * cost
        eligible = valid & (gain > 0) & (spent + cost <= budget)
        s = jnp.where(eligible, epig_grad_scores(b_coef, cost, m, eps), -jnp.inf)
        j = jnp.argmax(s)
        good = jnp.isfinite(s[j])
        m = m.at[j].add(good.astype(jnp.float32))
        spent = spent + jnp.where(good, cost[j], 0.0)
        return m, spent, idx.at[i].set(j), ok.at[i].set(good)

    init = (m_init, jnp.float32(0.0), jnp.zeros(n_max, jnp.int32), jnp.zeros(n_max, bool))
    m, _, idx, ok = jax.lax.fori_loop(0, n_max, body, init)
    return Selection(idx, ok), (m - m_init).astype(jnp.int32)


def suffix_repeats(w: Array, psi_norm: Array, sigma: Array, cost: Array, total: int) -> Array:
    """Integer suffix rollouts per edge, proportional to w ||psi|| sigma / sqrt(c), summing to `total`."""
    return largest_remainder_round(w * psi_norm * sigma / jnp.sqrt(cost), total)
