"""Standalone JAX branch allocators for "Learning Where to Dream" (brief milestone 1.2).

One module per allocator; all are pure functions of arrays and can be jitted with static batch size n.
`dreaming.phases.allocate` builds their inputs from the snapshot archive and dispatches on `DreamConfig.selection`.
"""

from dreaming.allocators import (
    common,
    count_based,
    discover,
    dispersion,
    epig_tree,
    learnability,
    levels,
    random_alloc,
    splitting,
    uncertainty,
    voi,
)

__all__ = [
    "common",
    "count_based",
    "discover",
    "dispersion",
    "epig_tree",
    "learnability",
    "levels",
    "random_alloc",
    "splitting",
    "uncertainty",
    "voi",
]
