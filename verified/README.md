# A proved model of the block cache

`BlockHashCache` (`src/posteriorcache/cache/blockhash.py`) decides which KV-cache blocks stay in GPU
memory. If it evicts a block that a running request still needs, or loses count of pins, an engine
gives wrong answers or runs out of memory. This folder proves that its algorithm can't do that.

The proofs are written in AnTT, the proof language of
[Rattle](https://github.com/anthropics/rattle), a Rust-like verified language that Anthropic
released as a research preview in December 2026.

## What is proved

`src/Model.antt` defines the cache's algorithm, one definition for each Python method.
`src/Proofs.antt` proves these theorems, for every capacity, every prompt and every sequence of
requests. They rest on no axioms, and both of AnTT's kernels accept them.

| Theorem | In words |
|---|---|
| `never_over_capacity` | The cache never holds more blocks than it has room for. |
| `no_duplicates` | It never holds two copies of a block. |
| `only_asked_blocks` | A cached block is one that some request asked to cache, so there are no made-up hits. |
| `pinned_blocks_stay` | Making room for a prompt never evicts a block that a running request has pinned. |
| `insert_keeps_pins` | Caching a prompt leaves every block's pin count as it was. |
| `start_pins` | A request that starts pins each of its cached blocks, and nothing else. |
| `finish_undoes_start` | When it finishes, every pin count is back where it was, so pins don't leak. |
| `matched_blocks_are_cached` | Every block that `match_prefix` counts is cached. |
| `match_is_longest` | The block after those isn't, so the match is as long as it can be. |

## How the proofs relate to the code that runs

The theorems are about the model, not about the Python code. Two weaker links tie the rest to it:

- **Python**: `traces.py` records what the Python cache does on random overlapping requests, and
  `src/Traces.antt` states that the model gives the same matches, blocks, order and pins after every
  step. AnTT checks those equations. `tests/test_verified_traces.py` fails in CI if the Python cache
  stops matching the recorded traces.
- **Rattle**: `rattle/` has the same cache written in Rattle. **No proof covers this code.** Rattle's
  bootstrap compiler, which skips proofs, builds it into a Linux executable that agrees with Python
  after each of the 118 steps of a longer trace. `rattle/run.sh` repeats that in about 15 minutes.
  Proving it needs the full `rattle` compiler, which takes 32 GB of memory and hours to build.

That is testing, not proof: a bug on a path that no trace takes could still be in the Python code.

## What is not claimed

- **Hash collisions.** The model names blocks by number. Python names them by a 64-bit `hash()` of the
  block and the one before it, so two different prompts could in principle share a name and hit each
  other's blocks. No theorem here rules that out.
- **The checker.** AnTT is a new, unaudited research preview, and its authors list known holes.

## Checking the proofs

You need x86-64 Linux, `rustup`, a C compiler and about 9 GB of memory. The build takes 15 to 30
minutes, and the check a few seconds.

```bash
git clone https://github.com/anthropics/rattle
(cd rattle && git checkout 3237c1496bb7566637d2bacf51c67d8c984d4e56)
(cd rattle/antt && cargo build --release -p antt)
ANTT_HOME=rattle/antt verified/check.sh    # exit status 0: every proof holds
```

After changing the Python cache, run `python verified/traces.py antt > verified/src/Traces.antt`,
and the same with `rattle` for `verified/rattle/src/trace.rt`. Then check the proofs again. If the
model no longer agrees, `Model.antt` has to follow the new behaviour, and the theorems with it.
