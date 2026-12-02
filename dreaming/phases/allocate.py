"""Archive allocators: build each `dreaming.allocators` rule's inputs from the snapshot archive and pick branches.

`select` returns n (archive slot, deviation action) pairs for `DreamConfig.selection` in ARCHIVE_SELECTIONS:

- uniform:      uniform cell, then uniform state in it, uniform action (the standard random baseline)
- count:        Go-Explore weight 1 / sqrt(seen + 1) per cell, uniform action
- uncertainty:  (state, action) pairs by std of the Q-ensemble heads per branch cost (BEACON-inspired)
- learnability: SFL, top `sfl_top_k` states by p(1 - p) of reaching the next level, then uniform
- dispersion:   Branch-and-Commit, measured max - mean of branch returns (ridge prediction where unmeasured)
- epig:         EPIG-Tree Lite, greedy branch counts on Var_a of measured advantages; least-tried action
- discover:     DISCOVER under exact restore, posterior mean + beta * std of P(target | s)
- splitting:    fixed-effort splitting, all effort on the deepest pool of entrance states
- voi:          knowledge gradient on the per-level Beta chain (pooled prior + per-cell branch counts)

Branch cost is measured: mean env steps of the 2M rollouts a selection used (1 = the expected full length).
Deterministic rules get a tiny random jitter so ties (e.g. an archive without any branch data) break randomly.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array

from dreaming.agent.networks import ApplyFn, Params
from dreaming.allocators import (
    count_based,
    discover,
    dispersion,
    epig_tree,
    learnability,
    random_alloc,
    splitting,
    uncertainty,
    voi,
)
from dreaming.allocators.common import Selection, dense_group_ids, flatten_state_action, greedy_diverse_select
from dreaming.config import DreamConfig
from dreaming.envs import craftax as E
from dreaming.phases.snapshots import SnapshotBuffer

_MAX_ITEM = 9.0  # Craftax-Classic inventory and vitals are capped at 9


def branch_cost(buf: SnapshotBuffer, cfg: DreamConfig) -> Array:
    """[C] mean env steps per selection of the slot / expected steps of a full selection; 1 if never selected."""
    full = 2 * cfg.m_rollouts * ((cfg.k_max + 1) / 2 + cfg.horizon)
    measured = buf.steps / jnp.maximum(buf.chosen, 1) / full
    return jnp.where(buf.chosen > 0, jnp.maximum(measured, 1e-3), 1.0)


def next_transition_counts(buf: SnapshotBuffer) -> tuple[Array, Array]:
    """(successes, trials) of reaching level + 1 from each slot's own branches."""
    lvl = jnp.clip(buf.level, 0, buf.num_levels - 1)[:, None]
    succ = jnp.take_along_axis(buf.succ, lvl, axis=1)[:, 0]
    fail = jnp.take_along_axis(buf.fail, lvl, axis=1)[:, 0]
    return succ, succ + fail


def chain_beliefs(buf: SnapshotBuffer, strength: float) -> tuple[Array, Array, Array, Array]:
    """Beta(a, b) [C, K] per transition: pooled per-level prior of weight `strength` plus the cell's counts.

    Slots in one cell share (a, b) and their level (the cell includes it), so a cell is one VOI arm.
    Returns (a, b, prior_a, prior_b); the prior also values new states for VOI option creation.
    """
    v = buf.valid[:, None]
    succ = jnp.where(v, buf.succ, 0.0)
    fail = jnp.where(v, buf.fail, 0.0)
    total_s, total_f = succ.sum(0), fail.sum(0)
    p = (total_s + 1.0) / (total_s + total_f + 2.0)
    prior_a, prior_b = strength * p, strength * (1.0 - p)
    g = dense_group_ids(buf.cell, buf.valid)
    c = buf.capacity
    cell_s = jax.ops.segment_sum(succ, g, num_segments=c)[g]
    cell_f = jax.ops.segment_sum(fail, g, num_segments=c)[g]
    return prior_a + cell_s, prior_b + cell_f, prior_a, prior_b


def target_value_samples(key: Array, a: Array, b: Array, level: Array, samples: int) -> Array:
    """[C, S] posterior samples of P(reach level K | s) = prod_{t >= level} q_t, q_t ~ Beta(a_t, b_t)."""
    q = jax.random.beta(key, a, b, (samples, *a.shape))
    t = jnp.arange(a.shape[-1])
    return jnp.where(t >= level[:, None], q, 1.0).prod(-1).T


def archive_features(buf: SnapshotBuffer) -> Array:
    """[C, K + 1 + 16] one-hot level, inventory and vitals / 9: inputs of the dispersion ridge predictor."""
    st = buf.state
    inv = jnp.stack([jnp.asarray(x) for x in jax.tree_util.tree_leaves(st.inventory)], axis=-1)
    vitals = jnp.stack([st.player_health, st.player_food, st.player_drink, st.player_energy], axis=-1)
    level = jax.nn.one_hot(buf.level, buf.num_levels + 1)
    return jnp.concatenate([level, inv.astype(jnp.float32) / _MAX_ITEM, vitals.astype(jnp.float32) / _MAX_ITEM], -1)


def predicted_dispersion(buf: SnapshotBuffer, lam: float) -> Array:
    """[C] measured mean max - mean of branch returns; a ridge prediction from `archive_features` elsewhere."""
    measured = buf.valid & (buf.disp_n > 0)
    mean = buf.disp_sum / jnp.maximum(buf.disp_n, 1)
    x = archive_features(buf)
    model = dispersion.fit_ridge(x, jnp.where(measured, mean, 0.0), lam, measured)
    return jnp.where(measured, mean, jnp.maximum(dispersion.predict_ridge(model, x), 0.0))


def epig_coefficients(buf: SnapshotBuffer) -> Array:
    """[C] EPIG-Tree Lite B = Var_a of mean measured advantage over tried actions; untested slots get the mean B."""
    q_hat = buf.adv_sum / jnp.maximum(buf.adv_n, 1)
    tried = buf.adv_n > 0
    b = epig_tree.epig_lite_scores(q_hat, jnp.ones(buf.capacity), tried)
    informative = buf.valid & (tried.sum(-1) >= 2)
    prior = jnp.where(informative.any(), jnp.where(informative, b, 0.0).sum() / jnp.maximum(informative.sum(), 1), 1.0)
    return jnp.where(informative, b, prior) + 1e-8


def _jitter(key: Array, scores: Array) -> Array:
    u = jax.random.uniform(key, scores.shape)
    return scores * (1.0 + 1e-4 * u) + 1e-30 * u


def select(
    apply_fn: ApplyFn, params: Params, buf: SnapshotBuffer, key: Array, cfg: DreamConfig, n: int
) -> tuple[Selection, Array]:
    """n (slot, action) pairs for `cfg.selection`; slots may repeat for samplers with replacement."""
    k_sel, k_act, k_jit, k_post = jax.random.split(key, 4)
    a_count = E.NUM_ACTIONS
    valid = buf.valid
    below_target = valid & (buf.level < buf.num_levels)
    cost = branch_cost(buf, cfg)
    action = jax.random.randint(k_act, (n,), 0, a_count)
    s = cfg.selection
    if s == "uniform":
        sel, action = random_alloc.random_select(k_sel, buf.cell, valid, n, a_count)
    elif s == "count":
        sel, action = count_based.count_based_select(k_sel, buf.seen, buf.cell, valid, n, a_count)
    elif s == "uncertainty":
        q = jnp.swapaxes(apply_fn(params, buf.obs)[2], 1, 2)  # [C, A, heads]
        q_flat, s_idx, a_idx = flatten_state_action(q)
        pair = uncertainty.uncertainty_select(
            q_flat, cost[s_idx], valid[s_idx], n, group=buf.cell[s_idx], penalty=cfg.div_penalty
        )
        sel, action = Selection(s_idx[pair.idx], pair.valid), a_idx[pair.idx]
    elif s == "learnability":
        succ, trials = next_transition_counts(buf)
        scores = learnability.learnability_scores(succ, trials)
        # every state solved or hopeless: fall back to uniform rather than skipping the cycle
        scores = jnp.where((below_target & (scores > 0)).any(), scores, 1.0)
        sel = learnability.sfl_select(k_sel, scores, below_target, n, min(cfg.sfl_top_k, buf.capacity))
    elif s == "dispersion":
        pred = _jitter(k_jit, predicted_dispersion(buf, cfg.ridge_lam))
        sel = dispersion.dispersion_select(
            pred, cost, valid, n, tau=cfg.disp_tau, group=buf.cell, penalty=cfg.div_penalty
        )
    elif s == "epig":
        sel, _ = epig_tree.greedy_branch_counts(_jitter(k_jit, epig_coefficients(buf)), cost, valid, n_max=n)
        action = jax.random.categorical(k_act, -buf.adv_n[sel.idx].astype(jnp.float32))  # least-tried first
    elif s == "discover":
        a, b, _, _ = chain_beliefs(buf, cfg.voi_prior_strength)
        v_ens = target_value_samples(k_post, a, b, buf.level, cfg.discover_samples)
        scores = _jitter(k_jit, discover.discover_restore_scores(v_ens, beta_prime=cfg.discover_beta))
        sel = greedy_diverse_select(scores, buf.cell, below_target, n, penalty=cfg.div_penalty)
    elif s == "splitting":
        pool = valid & ((buf.level == 0) | buf.first_entry)
        effort = splitting.frontier_effort(buf.level, pool, n, buf.num_levels)
        sel, _ = splitting.fixed_effort_select(k_sel, buf.level, pool, effort, n)
    elif s == "voi":
        a, b, prior_a, prior_b = chain_beliefs(buf, cfg.voi_prior_strength)
        scores = voi.voi_scores(
            a, b, buf.level, cost, buf.cell, below_target, prior_a, prior_b, nonmyopic=cfg.voi_nonmyopic
        )
        sel = voi.voi_select(_jitter(k_jit, scores), buf.cell, below_target, n, penalty=cfg.div_penalty)
    else:
        raise ValueError(f"selection {s!r} does not read the archive")
    return sel, action.astype(jnp.int32)
