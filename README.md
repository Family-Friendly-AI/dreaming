# dreaming

## Install
```bash
uv sync
```

## Run
```bash
python -m dreaming.train

# example
python -m dreaming.train --method random_dream --seed 0 --env.num-envs 64 --total-wake-steps 1000000 --wake-steps-per-cycle 50000 --ppo.lr 3e-4 --dream.budget-frac 2.0 --dream.m-rollouts 16 --dream.horizon 32 --dream.minibatch-size 1024 --log-every 5 --track --video-every 1000000
```

## Branch allocators
`--dream.selection` decides which snapshots (and deviation actions) the dream phase branches from. `targeted` (default) and `random` are the original |TD|-weighted rules. The other nine are the milestone 1.2 allocators in `dreaming/allocators/`, wired to the snapshot archive by `dreaming/phases/allocate.py`:

| selection | allocator | reads from the archive |
|---|---|---|
| `uniform` | random baseline: uniform cell, then state, then action | cell |
| `count` | Go-Explore, weight 1/√(seen + 1) | cell, visit count |
| `uncertainty` | BEACON-inspired: std of the Q-ensemble per (state, action) per cost | cell, branch cost |
| `learnability` | SFL: top-k by p(1 − p) of reaching the next level | per-level success / failure counts |
| `dispersion` | Branch-and-Commit: max − mean of branch returns (ridge prediction when unmeasured) | measured dispersion, cost |
| `epig` | EPIG-Tree Lite: greedy branch counts on the variance of per-action advantages | per-action advantages, cost |
| `discover` | DISCOVER under exact restore: posterior mean + β·std of P(target \| s) | per-level counts |
| `splitting` | fixed-effort splitting from the deepest pool of level-entrance states | level, entrance flag |
| `voi` | value of information: knowledge gradient on a per-level Beta chain | per-level counts, cost |

```bash
ALLOC=voi scripts/craftax_allocator.sh                      # or: python -m dreaming.train --method dream --dream.selection voi
ALLOC=voi scripts/craftax_allocator.sh --dream.voi-nonmyopic
```

The archive (`dreaming/phases/snapshots.py`) stores, per snapshot: its prerequisite level on the `collect_diamond` chain (`--dream.target-depth`, 9 stages), a cell (level × map region × binned inventory), whether it is a level-entrance state, a visit count, and what dreaming from it produced (selections, env steps, deepest level each branch reached, return dispersion, advantage per action). With an archive allocator, wake also captures states right after an env reaches a new level, the dream phase archives the deepest new-level state of each rollout, and `--dream.entry-frac` of the archive is kept for entrance states. Dream stats add `dream/next_level_rate`, `dream/level_gain_mean`, `dream/archive_max_level` and `dream/archive_entries`.
