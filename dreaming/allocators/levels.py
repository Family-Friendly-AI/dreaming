"""Prerequisite levels: map an achievement record to "how far along the chain g1 < ... < gK" a state is.

Used by splitting, VOI and any allocator whose success signal is "reached the next prerequisite".

The Craftax-Classic chain below is one linearisation of the tech tree hard-coded in
craftax/craftax_classic/game_logic.py (Craftax 1.7.0): stone/coal need a wood pickaxe, iron needs a stone
pickaxe, diamond needs an iron pickaxe; the table needs wood >= 2; the furnace needs stone > 0 (Crafter
needs 4); iron tools need wood, stone, iron and coal plus a nearby table AND furnace. A stage that lists
several achievements is satisfied only when all of them are.

Caveat: achievements are "ever unlocked" flags while resources get consumed, so a state at level k may
still lack the wood/stone it needs. P(g | s) depends on inventory and map too, not only on the level.
"""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

CRAFTAX_CLASSIC_ACHIEVEMENTS: tuple[str, ...] = (
    "collect_wood",  # 0
    "place_table",  # 1
    "eat_cow",  # 2
    "collect_sapling",  # 3
    "collect_drink",  # 4
    "make_wood_pickaxe",  # 5
    "make_wood_sword",  # 6
    "place_plant",  # 7
    "defeat_zombie",  # 8
    "collect_stone",  # 9
    "place_stone",  # 10
    "eat_plant",  # 11
    "defeat_skeleton",  # 12
    "make_stone_pickaxe",  # 13
    "make_stone_sword",  # 14
    "wake_up",  # 15
    "place_furnace",  # 16
    "collect_coal",  # 17
    "collect_iron",  # 18
    "collect_diamond",  # 19
    "make_iron_pickaxe",  # 20
    "make_iron_sword",  # 21
)
_IDX = {name: i for i, name in enumerate(CRAFTAX_CLASSIC_ACHIEVEMENTS)}

# K = 9 stages towards collect_diamond.
DIAMOND_CHAIN: tuple[tuple[str, ...], ...] = (
    ("collect_wood",),
    ("place_table",),
    ("make_wood_pickaxe",),
    ("collect_stone",),
    ("collect_coal", "place_furnace"),
    ("make_stone_pickaxe",),
    ("collect_iron",),
    ("make_iron_pickaxe",),
    ("collect_diamond",),
)


def chain_mask(chain: tuple[tuple[str, ...], ...], names: tuple[str, ...] = CRAFTAX_CLASSIC_ACHIEVEMENTS) -> Array:
    """[K, num_achievements] bool: row k marks the achievements required by stage k + 1."""
    idx = {n: i for i, n in enumerate(names)}
    rows = [[idx[a] for a in stage] for stage in chain]
    mask = jnp.zeros((len(chain), len(names)), bool)
    for k, cols in enumerate(rows):
        mask = mask.at[k, jnp.array(cols)].set(True)
    return mask


def chain_level(achieved: Array, mask: Array) -> Array:
    """Largest k such that stages 1..k are all satisfied (0 = none). achieved: [..., num_achievements] bool.

    This is the "prefix" level: an off-order achievement (e.g. a stone pickaxe without a furnace) does not
    count until every earlier stage is also done.
    """
    stage_done = jnp.all(~mask | achieved[..., None, :], axis=-1)  # [..., K]
    return jnp.cumprod(stage_done.astype(jnp.int32), axis=-1).sum(-1)
