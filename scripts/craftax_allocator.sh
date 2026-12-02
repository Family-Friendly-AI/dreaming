#!/bin/bash
# Craftax-Classic-Symbolic, method=dream with an archive allocator choosing the branches, single seed (SEED, default 0).
# ALLOC (required): uniform | count | uncertainty | learnability | dispersion | epig | discover | splitting | voi.
# Every allocator dreams the same number of branches per cycle; the wake-step budget matches craftax_dream.sh.
# Allocator options pass through, e.g. `ALLOC=voi scripts/craftax_allocator.sh --dream.voi-nonmyopic`.
: "${ALLOC:?set ALLOC to an archive allocator}"
TAG=${TAG:-${ALLOC}} METHOD=dream BUDGET_AXIS=${BUDGET_AXIS:-wake} \
    exec bash "$(dirname "${BASH_SOURCE[0]}")/craftax_common.sh" --dream.selection "${ALLOC}" "$@"
