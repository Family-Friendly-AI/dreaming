"""Allocator 9: value-of-information (knowledge-gradient) allocation -- the project's own method.

Brief, Sec. 5.1-5.2:
    VOI(b) = E_{o ~ p(.|b,D)} [U(D + (b, o))] - U(D),   U(D) = max_s P_hat(g | s),
scored per unit cost VOI(b) / c(b), batch chosen greedily with a diversity penalty.

Sources
- Howard, "Information value theory", IEEE Trans. SSC 2(1):22-26, 1966 (definition of VOI).
- Frazier, Powell, Dayanik, "A knowledge-gradient policy for sequential information collection",
  SIAM J. Control Optim. 47(5):2410-2439, 2008 (KG = one-step VOI). Reference code (MATLAB, MIT):
  INFORMSJoC/1080.0314 ikg/IndKG.m and ikg/IndKGStar_BruteForce.m (KG(*), the non-myopic variant).
- BoTorch qKnowledgeGradient / InverseCostWeightedUtility (PyTorch, MIT) for the cost-aware pattern.
- Hay, Russell, Tolpin, Shimony, "Selecting computations", UAI 2012: myopic VOI only ever stops too
  early (Thm 7), and no index policy is optimal in general (Example 4) -> recompute scores every round.
No JAX knowledge-gradient implementation exists; this file is new code.

Belief model ("chain" / continuation-ratio, derived in research_notes/.../value_of_information.md)
- Prerequisite chain g1 < ... < gK. A candidate's state is at level l (0..K). For each transition
  t = 0..K-1 (level t -> t+1) keep q_t ~ Beta(a_t, b_t): the chance a branch that is at level t also
  reaches t+1. Then P_hat(g | s) = prod_{t >= l} a_t / (a_t + b_t).
- A branch outcome o in {l..K} is the deepest level reached. Conjugate update:
  a_t += 1 for l <= t < o, and b_o += 1 if o < K  (`update_chain_counts`).
- Exact predictive p(o) and posterior value make myopic KG an O(K) sum per candidate.
- Option creation: a branch that reaches o > l also adds a new archived state at level o, whose value
  comes from a pooled per-level prior. This is often what keeps VOI non-zero for deep targets.
- "Arms" = groups of candidates that share one belief (usually a cell, or a (cell, action) pair). The
  value of every other arm is unchanged by this branch (independent beliefs).

Non-myopic variant: KG(*) = max_m VOI_m / m over m repeated branches from the same arm. For m >= 2 this
file uses a Beta-Binomial lookahead on the NEXT transition only (an approximation that ignores deeper
outcomes inside the m branches); m = 1 uses the exact myopic value.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array
from jax.scipy.special import gammaln
from jax.typing import ArrayLike

from dreaming.allocators.common import Selection, dense_group_ids, greedy_diverse_select


def beta_from_counts(
    successes: Array, failures: Array, prior_a: Array | float = 1.0, prior_b: Array | float = 1.0
) -> tuple[Array, Array]:
    """Beta parameters per transition from per-level success/failure counts plus a prior."""
    return successes + prior_a, failures + prior_b


def beta_from_predictions(
    p_hat: Array, strength: float, prior_a: float = 0.5, prior_b: float = 0.5
) -> tuple[Array, Array]:
    """Warm-start pseudo-counts from a learned model's per-transition predictions (the brief's small ensemble)."""
    p = jnp.clip(p_hat, 1e-4, 1 - 1e-4)
    return strength * p + prior_a, strength * (1.0 - p) + prior_b


def update_chain_counts(a: Array, b: Array, level: ArrayLike, outcome: ArrayLike) -> tuple[Array, Array]:
    """Posterior after observing a branch from `level` that reached `outcome` (single candidate, [K] arrays)."""
    t = jnp.arange(a.shape[-1])
    a = a + ((t >= level) & (t < outcome))
    b = b + (t == outcome)  # no-op when outcome == K
    return a, b


def chain_value(a: Array, b: Array, level: ArrayLike) -> Array:
    """P_hat(g | s) = prod_{t >= level} a_t / (a_t + b_t). Works on [K] or batched [..., K] with level [...]."""
    t = jnp.arange(a.shape[-1])
    act = t >= jnp.asarray(level)[..., None]
    return jnp.exp(jnp.where(act, jnp.log(a / (a + b)), 0.0).sum(-1))


def new_state_values(prior_a: ArrayLike, prior_b: ArrayLike) -> Array:
    """[K + 1] value of a freshly archived state at level o: prod_{t >= o} prior mean (1 at o = K)."""
    lm = jnp.log(prior_a / (prior_a + prior_b))
    suffix = jnp.concatenate([jnp.cumsum(lm[::-1])[::-1], jnp.zeros(1)])
    return jnp.exp(suffix)


def _chain_terms(a: Array, b: Array, level: ArrayLike):
    """log p(o) and log P_hat'_o for o = 0..K (entries with o < level are meaningless; mask them)."""
    num = a.shape[0]
    t = jnp.arange(num)
    act = t >= level
    lm = jnp.where(act, jnp.log(a / (a + b)), 0.0)
    lmp = jnp.where(act, jnp.log((a + 1.0) / (a + b + 1.0)), 0.0)
    lmf = jnp.where(act, jnp.log(a / (a + b + 1.0)), 0.0)
    l1m = jnp.where(act, jnp.log(b / (a + b)), 0.0)
    z = jnp.zeros(1)
    pre = jnp.concatenate([z, jnp.cumsum(lm)])  # sum_{t < o} lm_t
    pre_p = jnp.concatenate([z, jnp.cumsum(lmp)])
    tail = pre[num] - jnp.concatenate([pre[1:], pre[num:]])  # sum_{t > o} lm_t
    logp = pre + jnp.concatenate([l1m, z])
    logpost = pre_p + jnp.concatenate([lmf, z]) + tail
    return logp, logpost, pre[num]


def outcome_probs(a: Array, b: Array, level: ArrayLike) -> Array:
    """[K + 1] predictive p(o | b, D) for a single candidate."""
    logp, _, _ = _chain_terms(a, b, level)
    return jnp.where(jnp.arange(a.shape[0] + 1) >= level, jnp.exp(logp), 0.0)


def posterior_values(a: Array, b: Array, level: ArrayLike) -> Array:
    """[K + 1] P_hat'(g | s) after observing outcome o (single candidate)."""
    _, logpost, _ = _chain_terms(a, b, level)
    return jnp.exp(logpost)


def myopic_voi(a: Array, b: Array, level: ArrayLike, best_other: ArrayLike, v_new: Array | None = None) -> Array:
    """Exact one-step VOI (knowledge gradient) for a single candidate.

    best_other: max P_hat(g|s') over every arm this branch cannot change. v_new: [K + 1] value of a newly
    archived state at each outcome level (see `new_state_values`), or None to ignore option creation.
    """
    logp, logpost, log_prior = _chain_terms(a, b, level)
    o = jnp.arange(a.shape[0] + 1)
    p = jnp.where(o >= level, jnp.exp(logp), 0.0)
    best = jnp.maximum(jnp.exp(logpost), best_other)
    if v_new is not None:
        best = jnp.maximum(best, jnp.where(o > level, v_new, 0.0))
    return jnp.maximum(jnp.sum(p * best) - jnp.maximum(jnp.exp(log_prior), best_other), 0.0)


def _beta_binomial_logpmf(s: Array, m: Array, a: Array, b: Array) -> Array:
    return (
        gammaln(m + 1.0)
        - gammaln(s + 1.0)
        - gammaln(m - s + 1.0)
        + gammaln(s + a)
        + gammaln(m - s + b)
        - gammaln(m + a + b)
        - gammaln(a)
        - gammaln(b)
        + gammaln(a + b)
    )


def kg_star(
    a: Array, b: Array, level: ArrayLike, best_other: ArrayLike, v_new: Array | None = None, max_m: int = 8
) -> Array:
    """Non-myopic KG(*): max over m in 1..max_m of VOI_m / m (per-branch value of committing m branches)."""
    num = a.shape[0]
    level = jnp.asarray(level)
    myopic = myopic_voi(a, b, level, best_other, v_new)
    at_goal = level >= num
    t0 = jnp.clip(level, 0, num - 1)
    a0, b0 = a[t0], b[t0]
    t = jnp.arange(num)
    rest = jnp.exp(jnp.where(t > level, jnp.log(a / (a + b)), 0.0).sum())  # prod_{t > level} mean
    prior = (a0 / (a0 + b0)) * rest
    u0 = jnp.maximum(prior, best_other)
    w1 = 0.0 if v_new is None else v_new[jnp.clip(level + 1, 0, num)]
    s = jnp.arange(max_m + 1, dtype=jnp.float32)

    def voi_m(m):
        mf = m.astype(jnp.float32)
        ok = s <= mf
        pmf = jnp.where(ok, jnp.exp(_beta_binomial_logpmf(s, mf, a0, b0)), 0.0)
        post = (a0 + s) / (a0 + b0 + mf) * rest
        best = jnp.maximum(jnp.maximum(post, best_other), jnp.where(s > 0, w1, 0.0))
        return jnp.maximum(jnp.sum(pmf * best) - u0, 0.0) / mf

    ms = jnp.arange(2, max_m + 1)
    lookahead = jax.vmap(voi_m)(ms).max() if max_m >= 2 else 0.0
    return jnp.where(at_goal, 0.0, jnp.maximum(myopic, lookahead))


def best_other_values(values: Array, group: Array, valid: Array, extra_best: ArrayLike = 0.0) -> Array:
    """[N] max current value over arms other than each candidate's own arm (plus states outside the candidates)."""
    num = values.shape[0]
    if num < 2:
        return jnp.full(num, jnp.asarray(extra_best, jnp.float32))
    g = dense_group_ids(group, valid)
    v = jnp.where(valid, values, -jnp.inf)
    per_group = jax.ops.segment_max(v, g, num_segments=num)
    top2, arg2 = jax.lax.top_k(per_group, 2)
    other = jnp.where(g == arg2[0], top2[1], top2[0])
    return jnp.maximum(jnp.where(jnp.isfinite(other), other, 0.0), extra_best)


def voi_scores(
    a: Array,
    b: Array,
    level: Array,
    cost: Array,
    group: Array,
    valid: Array,
    prior_a: Array | None = None,
    prior_b: Array | None = None,
    nonmyopic: bool = False,
    max_m: int = 8,
    extra_best: ArrayLike = 0.0,
) -> Array:
    """VOI(b) / c(b) for every candidate. a, b: [N, K]; level, cost, group, valid: [N].

    Candidates in the same `group` must share the same (a, b, level): they are one arm.
    prior_a/prior_b: [K] pooled per-level prior for option creation (None disables it).
    """
    values = chain_value(a, b, level)
    other = best_other_values(values, group, valid, extra_best)
    v_new = None if prior_a is None or prior_b is None else new_state_values(prior_a, prior_b)
    if nonmyopic:
        voi = jax.vmap(lambda aa, bb, ll, oo: kg_star(aa, bb, ll, oo, v_new, max_m))(a, b, level, other)
    else:
        voi = jax.vmap(lambda aa, bb, ll, oo: myopic_voi(aa, bb, ll, oo, v_new))(a, b, level, other)
    return jnp.where(valid, voi / cost, 0.0)


def voi_select(
    scores: Array,
    group: Array,
    valid: Array,
    n: int,
    penalty: float = 1.0,
    cost: Array | None = None,
    budget: float | Array | None = None,
) -> Selection:
    """Greedy batch with the per-arm diversity penalty from the brief (Sec. 5.2)."""
    return greedy_diverse_select(scores, group, valid, n, penalty=penalty, cost=cost, budget=budget)
