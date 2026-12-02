"""Wake phase: one jitted PPO iteration (rollout of T steps on N envs, GAE, clipped update).

With a snapshot buffer, `ceil(snapshot_prob * N)` random env slots per step are captured with the wake
transition taken from them, scored by |TD| under the rollout's critic, and merged into the buffer top-C by |TD|.
For archive selections (`DreamConfig.uses_archive`), up to as many envs per step that just crossed into a new
prerequisite level are also captured as entrance states (post-step state, |TD| of a zero-reward self-loop),
and every visited cell is counted into the archive's `seen` counters.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import jax
import jax.numpy as jnp
import optax
from craftax.craftax_classic.envs.craftax_state import EnvParams
from flax import struct
from jax import Array

from dreaming.agent.networks import ApplyFn, Params, log_softmax, take
from dreaming.agent.ppo import PPOBatch, compute_gae, ppo_update
from dreaming.allocators import levels
from dreaming.config import Config
from dreaming.envs import craftax as E
from dreaming.phases.snapshots import SnapshotBuffer, count_visits, insert, level_mask, make_candidates


class WakeState(struct.PyTreeNode):
    env: E.EnvCarry
    done: Array
    """CleanRL convention: `done[i]` marks that the current obs of env i starts a new episode."""


class Episodes(struct.PyTreeNode):
    """Per-step episode records [T, N]; valid where `done`."""

    done: Array
    ret: Array
    length: Array
    achievements: Array


class WakeOut(struct.PyTreeNode):
    stats: dict[str, Array]
    episodes: Episodes


def init_wake(key: Array, num_envs: int, params: EnvParams) -> WakeState:
    return WakeState(E.reset(jax.random.split(key, num_envs), params), jnp.zeros(num_envs, bool))


WakeIteration = Callable[
    [Params, optax.OptState, WakeState, SnapshotBuffer | None, Array],
    tuple[Params, optax.OptState, WakeState, SnapshotBuffer | None, WakeOut],
]


def snapshot_slots(snapshot_prob: float, num_envs: int) -> int:
    return min(num_envs, max(1, math.ceil(snapshot_prob * num_envs)))


def make_wake_iteration(
    cfg: Config, apply_fn: ApplyFn, tx: optax.GradientTransformation, env_params: EnvParams
) -> WakeIteration:
    pc = cfg.ppo
    dc = cfg.dream
    n_slots = snapshot_slots(dc.snapshot_prob, cfg.env.num_envs)
    archive = dc.uses_archive
    entry_quota = dc.entry_quota if archive else None

    def iteration(
        params: Params, opt_state: optax.OptState, wake: WakeState, buffer: SnapshotBuffer | None, key: Array
    ):
        k_roll, k_update = jax.random.split(key)

        def step(carry: WakeState, k):
            k_act, k_env, k_snap = jax.random.split(k, 3)
            logits, value, _ = apply_fn(params, carry.env.obs)
            action = jax.random.categorical(k_act, logits)
            logp = take(log_softmax(logits), action)
            env, out = E.step_auto_reset(carry.env, action, k_env, env_params)
            rec = (carry.env.obs, carry.done, action, logp, value, out)
            if buffer is None:
                return WakeState(env, out.done), (rec, None)
            idx = jax.random.choice(k_snap, carry.done.shape[0], (n_slots,), replace=False)
            snap = make_candidates(
                state=jax.tree_util.tree_map(lambda x: x[idx], carry.env.state),
                obs=carry.env.obs[idx],
                next_obs=out.next_obs[idx],
                reward=out.reward[idx],
                done=out.done[idx],
                num_levels=dc.target_depth,
            )
            crossings = None
            if archive:
                mask = level_mask(dc.target_depth)
                lvl_next = levels.chain_level(out.ep_achievements, mask)
                crossed = (lvl_next > levels.chain_level(carry.env.state.achievements, mask)) & ~out.done
                u = jax.random.uniform(jax.random.fold_in(k_snap, 1), crossed.shape)
                _, cidx = jax.lax.top_k(jnp.where(crossed, u, -1.0), n_slots)
                post_obs = env.obs[cidx]  # == out.next_obs where not done
                cross = make_candidates(
                    state=jax.tree_util.tree_map(lambda x: x[cidx], env.state),
                    obs=post_obs,
                    next_obs=post_obs,
                    reward=jnp.zeros(n_slots),
                    done=jnp.zeros(n_slots, bool),
                    valid=crossed[cidx],
                    first_entry=crossed[cidx],
                    num_levels=dc.target_depth,
                )
                crossings = (cross, lvl_next * jnp.int32(E.NUM_VISIT_KEYS) + out.visit_key)
            return WakeState(env, out.done), (rec, (snap, value[idx], crossings))

        wake, ((obs, dones, actions, logps, values, out), snaps) = jax.lax.scan(
            step, wake, jax.random.split(k_roll, pc.num_steps)
        )
        if buffer is not None:
            snaps, v, crossings = jax.tree_util.tree_map(lambda x: x.reshape(-1, *x.shape[2:]), snaps)
            _, v_next, _ = apply_fn(params, snaps.next_obs)
            td = jnp.abs(snaps.reward + pc.gamma * v_next * (1.0 - snaps.done) - v)
            cand = snaps.replace(td=td)
            if crossings is not None:
                cross, cells = crossings
                _, v_cross, _ = apply_fn(params, cross.obs)
                cross = cross.replace(td=(1.0 - pc.gamma) * jnp.abs(v_cross))
                cand = jax.tree_util.tree_map(lambda a, b: jnp.concatenate([a, b]), cand, cross)
            buffer = insert(buffer, cand, entry_quota)
            if crossings is not None:
                buffer = count_visits(buffer, crossings[1], jnp.ones(crossings[1].shape, bool))
        _, next_value, _ = apply_fn(params, wake.env.obs)
        adv, ret = compute_gae(out.reward, values, dones, next_value, wake.done, pc.gamma, pc.gae_lambda)

        def flat(x: Array) -> Array:
            return x.reshape(-1, *x.shape[2:])

        batch = PPOBatch(flat(obs), flat(actions), flat(logps), flat(adv), flat(ret), flat(values))
        params, opt_state, stats = ppo_update(apply_fn, tx, params, opt_state, batch, k_update, pc, cfg.n_q_heads)
        stats["wake/td_abs_mean"] = jnp.abs(ret - values).mean()
        episodes = Episodes(out.done, out.ep_return, out.ep_length, out.ep_achievements)
        return params, opt_state, wake, buffer, WakeOut(stats, episodes)

    return jax.jit(iteration)
