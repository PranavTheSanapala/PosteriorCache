# The cascade when the small model's server is down

5 requests/s for 300 s; the small model's server is down for 120 s of them. A reply takes 0.5 s from the small model and 2 s from the large one. Answered and latency cover requests sent during the outage; latency includes errors. Simulated, in virtual time.

## connection refused

| setup | answered | p50 | p99 | calls to the dead server | small model back after |
|---|---|---|---|---|---|
| error to the client (before) | 0% | 0.0 s | 0.0 s | 631 | 0.5 s |
| large model takes over | 100% | 2.0 s | 2.0 s | 631 | 0.5 s |
| takes over, small one paused | 100% | 2.0 s | 2.0 s | 15 | 2.9 s |
| paused, large one started early | 100% | 2.0 s | 2.0 s | 15 | 2.9 s |

## host gone, 10 s connect timeout

| setup | answered | p50 | p99 | calls to the dead server | small model back after |
|---|---|---|---|---|---|
| error to the client (before) | 0% | 10.0 s | 10.0 s | 631 | 0.5 s |
| large model takes over | 100% | 12.0 s | 12.0 s | 631 | 0.5 s |
| takes over, small one paused | 100% | 2.0 s | 12.0 s | 55 | 12.4 s |
| paused, large one started early | 100% | 2.0 s | 3.0 s | 20 | 9.4 s |

## server silent, 120 s timeout

| setup | answered | p50 | p99 | calls to the dead server | small model back after |
|---|---|---|---|---|---|
| error to the client (before) | 0% | 120.0 s | 120.0 s | 631 | 0.5 s |
| large model takes over | 100% | 122.0 s | 122.0 s | 631 | 0.5 s |
| takes over, small one paused | 100% | 122.0 s | 122.0 s | 631 | 0.5 s |
| paused, large one started early | 100% | 2.0 s | 3.0 s | 20 | 9.4 s |

## server silent, 5 s timeout

| setup | answered | p50 | p99 | calls to the dead server | small model back after |
|---|---|---|---|---|---|
| error to the client (before) | 0% | 5.0 s | 5.0 s | 631 | 0.5 s |
| large model takes over | 100% | 7.0 s | 7.0 s | 631 | 0.5 s |
| takes over, small one paused | 100% | 2.0 s | 7.0 s | 34 | 6.7 s |
| paused, large one started early | 100% | 2.0 s | 3.0 s | 21 | 12.8 s |

## What patience costs while nothing is wrong

The same traffic without an outage. The small model's median reply takes 0.5 s and its spread is the sigma of a lognormal. Every early start is a large call that was not needed; it is cancelled if the small model still answers first.

| spread | patience | large model started early | small one overtaken | p50 | p99 |
|---|---|---|---|---|---|
| 0.25 | off | 0.0% | 0.0% | 0.50 s | 0.86 s |
| 0.25 | 1 | 5.2% | 0.0% | 0.50 s | 0.86 s |
| 0.25 | 1.5 | 0.1% | 0.0% | 0.50 s | 0.86 s |
| 0.25 | 2 | 0.0% | 0.0% | 0.50 s | 0.86 s |
| 0.25 | 3 | 0.0% | 0.0% | 0.50 s | 0.86 s |
| 0.5 | off | 0.0% | 0.0% | 0.51 s | 1.49 s |
| 0.5 | 1 | 5.2% | 0.0% | 0.51 s | 1.49 s |
| 0.5 | 1.5 | 0.7% | 0.0% | 0.51 s | 1.49 s |
| 0.5 | 2 | 0.3% | 0.0% | 0.51 s | 1.49 s |
| 0.5 | 3 | 0.0% | 0.0% | 0.51 s | 1.49 s |
| 1.0 | off | 0.0% | 0.0% | 0.52 s | 4.46 s |
| 1.0 | 1 | 5.4% | 1.0% | 0.52 s | 4.12 s |
| 1.0 | 1.5 | 1.8% | 0.6% | 0.52 s | 4.46 s |
| 1.0 | 2 | 0.9% | 0.5% | 0.52 s | 4.46 s |
| 1.0 | 3 | 0.5% | 0.3% | 0.52 s | 4.46 s |

## Findings

- Before this, a small model that was down took every cascaded request with it,
  while the large model sat idle. Now all of them are answered.
- Falling back is not enough when failing is slow. With the host gone, every
  request waits 10 s for a connection before the large model starts. Pausing the
  small model after three failures in a row brings the median back to the large
  model's own 2 s and cuts calls to the dead server from 631 to 55.
- **The pause alone does not help against a silent server with the default
  timeout.** The first failure is only known after 120 s, as long as this whole
  outage, so every request waits 122 s.
- **Starting the large model early does.** Once the small model has been silent for
  twice its usual wait (1 s here), the large one is asked too. The slowest request
  takes 3 s, no timeout has to be tuned, and only 20 calls reach the silent server.
- While nothing is wrong this is cheap: at the default patience of 2, under 1% of
  requests start a large call, even when reply times vary a lot (spread 1.0).
  It is meant for outages: it does not shorten the normal tail.
- What is usual has to be learned first. Until the small model has answered 20
  requests, only `--cascade-small-timeout` helps. With `--cache-snapshot` that
  is once, not after every restart ([results](cascade-restart.md)).
- The price of pausing is a slower return: up to one pause plus one timeout after
  the server is back (13 s at worst here), during which the large model is used.

## What counts as what

| Small model's server | Large model answers | Counts towards the pause | Category's posterior |
|---|---|---|---|
| no connection, timeout, 5xx, 429, unreadable reply | yes | yes | unchanged |
| 401, 403, 404, 407, 408 (wrong key, model or path) | yes | yes | unchanged |
| silent until the large model, started early, has answered | yes | yes | unchanged |
| any other 4xx, such as a prompt too long for it | yes | no | a rejection, if the large model accepts the request |

- An outage does not touch the posterior, so the small model gets its old share
  of traffic back as soon as it recovers.
- A request that both models refuse is the client's mistake. It gets the large
  model's error and teaches nothing.
- A stream that breaks after `--cascade-stream-commit` tokens were relayed ends
  with an error event, because the client already has part of the answer.
- `--cascade-policy small` has no large model to fall back on and passes errors on.
- A call that is cut short is billed for its prompt (and, in a stream, for the
  tokens seen), since the server never reports its usage.

Reproduce: `python benchmarks/cascade_outage.py` (about 3 s).
