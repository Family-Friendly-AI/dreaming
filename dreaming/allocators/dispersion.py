"""Allocator 5: dispersion-based selection (Branch-and-Commit).

Source
- Admoni, Hallak, Ziser, Amir, "Branch-and-Commit for Frozen RL Agents: When and Where to Spend
  Test-Time Compute", arXiv:2611.13003 (Nov 2026). No code released.
  At state s, run K = 7 pilot branches (H = 20 on Craftax), each with its own random seed.
  Dispersion  Delta(s) = max_k R_k - mean_k R_k   (best minus mean; not std, not range).
  A ridge regression on the standardised raw observation (5-fold CV) predicts Delta; branch only when
  the prediction exceeds tau (tau = 3.0 for GTrXL on Craftax-Medium).

Things to keep in mind (from the paper)
- With common random numbers across the K pilots, mean dispersion fell from 0.455 to 0.142: most of the
  signal is "lucky random outcome", not "better action". Log both settings.
- Pilot steps count against the simulator budget C.
- For capability discovery, R should be the progress signal (e.g. deepest prerequisite reached), not
  Craftax's shaped reward.
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
from jax import Array

from dreaming.allocators.common import Selection, greedy_diverse_select, top_k


def pilot_dispersion(returns: Array, mask: Array | None = None) -> Array:
    """Delta = max_k R_k - mean_k R_k over the last axis. returns: [N, K]; mask: [N, K] valid pilots."""
    if mask is None:
        mask = jnp.ones_like(returns, bool)
    cnt = jnp.maximum(mask.sum(-1), 1)
    mean = jnp.where(mask, returns, 0.0).sum(-1) / cnt
    best = jnp.where(mask, returns, -jnp.inf).max(-1)
    return jnp.where(mask.any(-1), best - mean, 0.0)


class RidgeModel(NamedTuple):
    x_mean: Array
    x_std: Array
    w: Array
    b: Array


def fit_ridge(x: Array, y: Array, lam: float = 1.0, valid: Array | None = None) -> RidgeModel:
    """Closed-form ridge on standardised features with an unpenalised intercept. Pick lam by CV outside."""
    if valid is None:
        valid = jnp.ones(x.shape[0], bool)
    m = valid.astype(x.dtype)[:, None]
    n = jnp.maximum(m.sum(), 1.0)
    mu = (x * m).sum(0) / n
    sd = jnp.sqrt(((x - mu) ** 2 * m).sum(0) / n)
    sd = jnp.where(sd > 1e-8, sd, 1.0)
    z = (x - mu) / sd * m
    y_mean = (y * m[:, 0]).sum() / n
    yc = (y - y_mean) * m[:, 0]
    d = x.shape[1]
    w = jnp.linalg.solve(z.T @ z + lam * jnp.eye(d), z.T @ yc)
    return RidgeModel(mu, sd, w, y_mean)


def predict_ridge(model: RidgeModel, x: Array) -> Array:
    return ((x - model.x_mean) / model.x_std) @ model.w + model.b


def dispersion_scores(pred_delta: Array, cost: Array, tau: float | None = None) -> Array:
    """Predicted dispersion per unit cost; with `tau`, candidates at or below the gate get -inf."""
    s = pred_delta / cost
    return s if tau is None else jnp.where(pred_delta > tau, s, -jnp.inf)


def dispersion_select(
    pred_delta: Array,
    cost: Array,
    valid: Array,
    n: int,
    tau: float | None = None,
    group: Array | None = None,
    penalty: float = 0.0,
) -> Selection:
    scores = dispersion_scores(pred_delta, cost, tau)
    ok = valid & jnp.isfinite(scores)
    if group is None or penalty == 0.0:
        return top_k(scores, ok, n)
    return greedy_diverse_select(jnp.maximum(scores, 0.0), group, ok, n, penalty=penalty)
