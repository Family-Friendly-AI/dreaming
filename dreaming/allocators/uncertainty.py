"""Allocator 3: uncertainty-guided selection ("BEACON-inspired").

Source
- Tong, Yan, Zhu, Wen, Meng, "Bayesian uncertainty estimation for targeted counterfactual experience
  generation in reinforcement learning", ICONIP 2025, LNCS 16309, pp. 625-639,
  DOI 10.1007/978-981-95-4367-0_42.

CAVEAT: the paper is paywalled and its method could not be confirmed (no abstract on Crossref or
Semantic Scholar, no code). This is the standard minimal stand-in: epistemic uncertainty measured as
disagreement of a bootstrapped / ensemble critic at the counterfactual action, per unit cost. Its
references (PETS, MoCoDA) suggest model-based augmentation, where "targeted" might instead mean
generating where the model is *confident*, i.e. the opposite sign. Use `sign=-1.0` to test that reading,
and call this allocator "BEACON-inspired" in the paper until someone reads the original.

The team repo already trains a Q-ensemble (`n_q_heads`); its per-state output q[S, heads, A] can be
turned into (state, action) candidates with `common.flatten_state_action(q.swapaxes(1, 2))`.
"""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

from dreaming.allocators.common import Selection, greedy_diverse_select, top_k


def ensemble_std_scores(q_ens: Array, cost: Array, sign: float = 1.0) -> Array:
    """score(b) = sign * std_e Q_e(s, a~) / c(b).  q_ens: [N, E] ensemble predictions per candidate."""
    return sign * jnp.std(q_ens, axis=-1) / cost


def uncertainty_select(
    q_ens: Array,
    cost: Array,
    valid: Array,
    n: int,
    group: Array | None = None,
    penalty: float = 0.0,
    sign: float = 1.0,
) -> Selection:
    """Top-n by uncertainty per cost, optionally with the shared per-cell diversity penalty."""
    scores = ensemble_std_scores(q_ens, cost, sign)
    if group is None or penalty == 0.0:
        return top_k(scores, valid, n)
    return greedy_diverse_select(scores, group, valid, n, penalty=penalty, additive=sign < 0)
