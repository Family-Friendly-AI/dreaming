"""Allocator 7: optimistic target-directed selection (DISCOVER-style, adapted to exact restoration).

Source
- Diaz-Bone, Bagatella, Huebotter, Krause, "DISCOVER: Automated Curricula for Sparse-Reward
  Reinforcement Learning", NeurIPS 2025, arXiv:2505.19850.
  Eq. 3: g = argmax_{g in achieved} a[V(s0,g) + b sigma(s0,g)] + (1-a)[V(g,g*) + b' sigma(g,g*)]
  V / sigma = mean / std over a 6-critic ensemble. In the experiments b = 1/a and b' = 0.
  Code: LeanderDiazBone/discover @ 52c1428, `goal_selection()` in src/baselines/td3/td3_train.py:
      ucb = w0*mean_ini + w1*mean_tar + w2*std_ini + w3*std_tar,  top-num_envs via argpartition,
  configured as (w0, w1, w2, w3) = (alpha, 1 - alpha, 1, 0) with alpha starting at 0.
  The repo has NO licence file, so this is a reimplementation, not a copy.

Under exact restore, reaching an archived state costs nothing and always succeeds, so the achievability
term is constant and sigma(s0, s) = 0. What is left is an ensemble UCB on reaching the target from s:
    score(s) = mean_e V_e(s, g*) + b' std_e V_e(s, g*)
In the paper all optimism came from sigma(s0, g) and b' was 0; here b' is the only source of optimism,
which the paper never tested as the main bonus. Sweep it.

The alpha slot can be reused as a cost / feasibility prior (e.g. -c(b)/H), and the alpha controller can
be driven by the rate at which recent branches unlock the next prerequisite.
"""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

from dreaming.allocators.common import Selection, greedy_diverse_select, top_k


def discover_restore_scores(
    v_ens: Array, beta_prime: float = 1.0, cost: Array | None = None, alpha: float = 0.0, horizon: float = 1.0
) -> Array:
    """mean_e V_e(s,g*) + b' std_e V_e(s,g*), optionally mixed with a cost prior: (1-alpha)*UCB + alpha*(-c/H).

    v_ens: [N, E] ensemble estimates of the value of reaching the target from each candidate
    (e.g. predicted P(g | s), or negative step distance from `value_to_neg_steps`).
    """
    ucb = v_ens.mean(-1) + beta_prime * v_ens.std(-1)
    if cost is None or alpha == 0.0:
        return ucb
    return (1.0 - alpha) * ucb + alpha * (-cost / horizon)


def discover_scores(
    v_ini_ens: Array, v_tar_ens: Array, alpha: float, beta_ini: float = 1.0, beta_tar: float = 0.0
) -> Array:
    """The general rule exactly as weighted in the released code (for runs without exact restore)."""
    return (
        alpha * v_ini_ens.mean(-1)
        + (1.0 - alpha) * v_tar_ens.mean(-1)
        + beta_ini * v_ini_ens.std(-1)
        + beta_tar * v_tar_ens.std(-1)
    )


def adapt_alpha(alpha: Array | float, success_rate: Array | float, eta: float = 0.01, target: float = 0.5) -> Array:
    """Proportional controller on alpha (the achievability / feasibility weight).

    Direction: alpha goes UP when recent success is BELOW target (pick easier candidates). The notes
    transcribe the paper's Eq. 4 as alpha + eta (p - p*), but with alpha0 = 0 that could never leave 0 when
    goals are too hard; the released code's controller moves in the direction used here.
    """
    return jnp.clip(alpha - eta * (success_rate - target), 0.0, 1.0)


def adapt_alpha_deadband(
    alpha: Array | float, success_rate: Array | float, step: float = 0.005, target: float = 0.5, band: float = 0.2
) -> Array:
    """The released code's controller (`adapt_ucb_params`, strategy "simple"): move only outside target +/- band."""
    up = success_rate < target - band
    down = success_rate > target + band
    return jnp.clip(alpha + step * up - step * down, 0.0, 1.0)


def value_to_neg_steps(q: Array, gamma: float, one_shot: bool = True) -> Array:
    """Convert a goal-reaching Q-value into a negative step distance -d.

    one_shot=True  : reward fires once at the goal (Craftax achievements), Q ~ gamma^d.
    one_shot=False : JaxGCRL convention (reward every step at goal), Q ~ gamma^d / (1 - gamma); this is the
                     transform in the DISCOVER code and is biased for one-shot rewards.
    """
    q = jnp.maximum(q, 1e-3)
    x = q if one_shot else (1.0 - gamma) * q
    return -jnp.log(x) / jnp.log(gamma)


def discover_select(scores: Array, valid: Array, n: int, group: Array | None = None, penalty: float = 0.0) -> Selection:
    """Top-n (as in the code), or greedy with an additive per-cell penalty since scores can be negative."""
    if group is None or penalty == 0.0:
        return top_k(scores, valid, n)
    return greedy_diverse_select(scores, group, valid, n, penalty=penalty, additive=True)
