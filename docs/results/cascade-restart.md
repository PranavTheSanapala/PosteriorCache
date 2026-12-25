# The model cascade across a gateway restart

Simulated; the inputs are made up (see the top of the script).

## The small model's server goes silent as the gateway restarts

5 requests/s for the 120 s it stays silent, with the default 120 s timeout and patience of 2. A reply normally takes 0.5 s from the small model and 2 s from the large one.

| after the restart | p50 | p99 | calls to the silent server |
|---|---|---|---|
| usual waits forgotten (before) | 122.0 s | 122.0 s | 586 |
| restored, from 500 replies | 2.0 s | 3.0 s | 26 |
| restored, from 50 replies | 2.0 s | 3.0 s | 26 |

## Nothing is wrong

The small model costs 0.5 of the large one and is good enough for {'faq': 0.95, 'chat': 0.75, 'code': 0.3, 'math': 0.05} of requests, mixed {'faq': 0.4, 'chat': 0.3, 'code': 0.2, 'math': 0.1}. Each of these tasks is one category, or one per product. 4000 requests before the restart; mean of 20 runs. Cost is relative to sending everything to the large model.

| categories | requests since the restart | cost, forgotten | cost, restored | small calls wasted, forgotten | restored |
|---|---|---|---|---|---|
| 4 | 100 | 77.2% | 73.3% | 14.0% | 8.9% |
| 4 | 1000 | 75.1% | 74.4% | 11.3% | 9.6% |
| 4 | 10000 | 74.7% | 74.5% | 9.9% | 9.6% |
| 40 | 100 | 87.2% | 74.0% | 16.1% | 10.8% |
| 40 | 1000 | 79.1% | 75.2% | 14.2% | 10.9% |
| 40 | 10000 | 75.4% | 74.8% | 11.3% | 10.4% |

## The small model was upgraded under the same name

As above with 4 categories, but from the restart on it is good enough for {'faq': 0.95, 'chat': 0.75, 'code': 0.9, 'math': 0.8}.

| `--cascade-restore-weight` | cost, first 1000 requests | first 10000 |
|---|---|---|
| 1 | 73.5% | 67.4% |
| 0.1 | 63.5% | 63.5% |
| 0.01 | 63.3% | 63.5% |
| 0 | 63.5% | 63.5% |

## Findings

- **A silent server right after a deploy was the expensive case.** The usual
  waits are learned from replies, and a silent server sends none, so a gateway
  that had just restarted waited the full timeout for every request. With the
  waits restored the median is the large model's own 2 s.
- 50 replies on record are as good as 500. The slowest requests used to take 8 s
  then, because patience grew during the outage
  ([fixed](cascade-outage.md#few-replies-on-record)).
- When nothing is wrong, forgetting costs little with few categories: about 4
  points of cost over the first 100 requests, under 1 over 1,000. It adds up with
  many categories (40 here: 13 points over the first 100 requests, 4 over 1,000)
  and frequent deploys.
- **Full memory is a handicap after an upgrade under the same name.** The gateway
  goes on avoiding tasks the new model can do: 73.5% cost instead of 63.5% over
  the first 1,000 requests, and still 4 points more over 10,000. Give the new
  model another `--cascade-small-model` name, or restart once with
  `--cascade-restore-weight 0.1`.

## What is kept

`--cache-snapshot PATH` now also writes `PATH.cascade`, with the other snapshots:

| Changed since the save | Acceptance per category | Usual waits | Large model's usual times |
|---|---|---|---|
| nothing, or `--cascade-cost-ratio`, `--cascade-patience`, `--cascade-max-slowdown` | kept | kept | kept |
| `--cascade-large-model` (its URL if it has no name) | kept | kept | dropped |
| `--cascade-small-model` (its URL if it has no name) | dropped | dropped | dropped |
| `--cascade-min-logprob`, `--cascade-trust-formats`, to or from policy `small` | dropped | kept | kept |
| `--cascade-stream-commit` | kept | kept, except for early-commit streams | the same |

- Whether the small server was paused is not kept: it gets a new chance.
- Categories come from a client header, so only the 1,000 with the most evidence
  are written.
- `/stats` shows `snapshot.cascade_restored` and `/metrics`
  `posteriorcache_snapshot_restored_cascade`, the number of categories restored.

Reproduce: `python benchmarks/cascade_restart.py` (about 10 s).
