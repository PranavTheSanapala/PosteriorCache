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
| paused, large one started early | 100% | 2.0 s | 3.0 s | 21 | 2.4 s |

## server silent, 120 s timeout

| setup | answered | p50 | p99 | calls to the dead server | small model back after |
|---|---|---|---|---|---|
| error to the client (before) | 0% | 120.0 s | 120.0 s | 631 | 0.5 s |
| large model takes over | 100% | 122.0 s | 122.0 s | 631 | 0.5 s |
| takes over, small one paused | 100% | 122.0 s | 122.0 s | 631 | 0.5 s |
| paused, large one started early | 100% | 2.0 s | 3.0 s | 21 | 2.4 s |

## server silent, 5 s timeout

| setup | answered | p50 | p99 | calls to the dead server | small model back after |
|---|---|---|---|---|---|
| error to the client (before) | 0% | 5.0 s | 5.0 s | 631 | 0.5 s |
| large model takes over | 100% | 7.0 s | 7.0 s | 631 | 0.5 s |
| takes over, small one paused | 100% | 2.0 s | 7.0 s | 34 | 6.7 s |
| paused, large one started early | 100% | 2.0 s | 3.0 s | 21 | 2.4 s |

## Few replies on record

The small model's server is silent for 600 s after it has answered only this many requests. Patience is what it has grown to by the end; 1 s is right.

| replies on record | overtaken waits | p99 | slowest | patience at the end |
|---|---|---|---|---|
| 20 | counted at once (before) | 78.0 s | 318.0 s | 316.0 s |
| 20 | set aside (now) | 3.0 s | 3.0 s | 1.0 s |
| 50 | counted at once (before) | 38.0 s | 158.0 s | 156.0 s |
| 50 | set aside (now) | 3.0 s | 3.0 s | 1.0 s |
| 500 | counted at once (before) | 3.0 s | 18.0 s | 16.0 s |
| 500 | set aside (now) | 3.0 s | 3.0 s | 1.0 s |

## Slower for good

The small model still answers, but from now on takes longer than 0.5 s. Used again: when the first request it answers in time is sent. Share: of the 600 s of requests, those it answers.

| a reply now takes | replies on record | overtaken waits | used again after | share | p99 |
|---|---|---|---|---|---|
| 2.5 s | 50 | counted at once (before) | 0 s | 100% | 2.5 s |
| 2.5 s | 50 | set aside (now) | 0 s | 100% | 2.5 s |
| 2.5 s | 500 | counted at once (before) | 0 s | 100% | 2.5 s |
| 2.5 s | 500 | set aside (now) | 0 s | 100% | 2.5 s |
| 4.0 s | 50 | counted at once (before) | 17 s | 97% | 4.0 s |
| 4.0 s | 50 | set aside (now) | 17 s | 97% | 4.0 s |
| 4.0 s | 500 | counted at once (before) | 122 s | 79% | 4.0 s |
| 4.0 s | 500 | set aside (now) | 122 s | 79% | 4.0 s |
| 8.0 s | 50 | counted at once (before) | 17 s | 97% | 8.0 s |
| 8.0 s | 50 | set aside (now) | 17 s | 97% | 8.0 s |
| 8.0 s | 500 | counted at once (before) | 122 s | 78% | 8.0 s |
| 8.0 s | 500 | set aside (now) | 122 s | 78% | 8.0 s |

## Slower for good, with a limit

The same with a limit on the small model's time, in multiples of the large model's usual 2 s (`--cascade-max-slowdown`, default 3), and 50 replies on record. Small calls: all that were started, used or not.

| a reply now takes | limit | share | small calls | p50 | p99 | slowest |
|---|---|---|---|---|---|---|
| 2.5 s | none | 100% | 2947 | 2.5 s | 2.5 s | 2.5 s |
| 2.5 s | 1.5 | 100% | 2947 | 2.5 s | 2.5 s | 2.5 s |
| 2.5 s | 3 | 100% | 2947 | 2.5 s | 2.5 s | 2.5 s |
| 4.0 s | none | 97% | 2876 | 4.0 s | 4.0 s | 4.0 s |
| 4.0 s | 1.5 | 0% | 66 | 2.0 s | 2.0 s | 3.0 s |
| 4.0 s | 3 | 97% | 2876 | 4.0 s | 4.0 s | 4.0 s |
| 8.0 s | none | 97% | 2864 | 8.0 s | 8.0 s | 8.0 s |
| 8.0 s | 1.5 | 0% | 66 | 2.0 s | 2.0 s | 3.0 s |
| 8.0 s | 3 | 0% | 66 | 2.0 s | 2.0 s | 3.0 s |

## Slower little by little

The small model answers everything, and over 60 minutes its replies go from 0.5 s to 8 s. The limit is the default 3 times the large model's usual time, which only timing calls can show here (`--cascade-time-large`, default 0.02). Dropped at: how long a small reply took when the large model first answered instead. Latency is for the 10 minutes after that hour; slowest is for all of the time.

| share timed | timing calls | dropped at | p50 | p99 | slowest |
|---|---|---|---|---|---|
| none (before) | 0 of 21038 requests | never | 8.0 s | 8.0 s | 8.0 s |
| 0.02 | 33 of 21038 requests | 6.0 s | 2.0 s | 2.0 s | 6.0 s |

## A large model that gets faster

The large model's replies go from 2 s to 1 s after 30 minutes, while the small one answers everything. 60 minutes later the small one starts to slow down, from 0.5 s to 4 s in 60 minutes, which is over the new limit of 3 x 1 s but not the old one. Times count for: `--cascade-refresh-large`. Latency is for the 10 minutes after that.

| times count for | timing calls | limit follows after | p50 | p99 |
|---|---|---|---|---|
| ever (before) | 20 of 48125 requests | never | 4.0 s | 4.0 s |
| 3600 s | 62 of 48125 requests | 58 min | 1.0 s | 1.0 s |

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
| 1.0 | 3 | 0.5% | 0.4% | 0.52 s | 4.46 s |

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
  takes 3 s, no timeout has to be tuned, and only 21 calls reach the silent server.
- **An outage must not teach what is usual.** Every dropped call used to count as a
  long wait, so patience grew all through an outage: with 50 replies on record the
  slowest request of a 10-minute one took 158 s, and with 500 still 18 s. These
  waits are now set aside until the small model replies and forgotten if it was
  paused by then. The slowest request takes 3 s, however little is on record.
- A server that got slower for good looks silent at first. One dropped call at a
  time is left running for up to 10 times the patience, and a late reply makes the
  waits count after all. The small model is used again as soon as before.
- **That is not always welcome, so there is a limit.** Without one, a small model
  that now takes 8 s gets nearly all its requests back, although the large one
  takes 2 s. By default it may take 3 times as long as the large model usually does
  (`--cascade-max-slowdown`): the median falls from 8 s to 2 s and the slowest
  request takes 3 s. The price is that the large model answers all of them.
- Below the limit nothing changes: 4 s beside 2 s is still used. Set it to 1.5 and
  it is not.
- Testing a model known to be too slow holds nobody up. One request per pause asks
  both models at once, and the small one is used again once it replies in time.
- The limit needs 20 large-model replies in the same category, and there are none
  where the small model answers everything. **So up to 2% of those requests are also
  sent to the large model, only to time it** (`--cascade-time-large`). It takes 20
  calls per category to know the usual time, and it is kept across restarts.
  Categories with fewer than 20 small replies are not timed. The client never waits
  for these calls.
- With that, a small model that slows down over an hour is dropped when it reaches the
  limit of 6 s. Before, it kept every request, and the median went to 8 s.
- **Being overtaken is not enough to find a slow model.** At 7 s it still beats the
  large one, which is started at 6 s and needs 2 s more. Requests then waited 7 s and
  paid for a large call that was thrown away each time. Replies over the limit are
  still used, but three in a row now pause the small model.
- **The large model's times have to stay fresh.** After it got twice as fast, the
  limit stayed at 6 s, and a small model that slowed down to 4 s kept every request
  although the large one needed 1 s. Now only the times of the last hour count, or
  the newest 20 (`--cascade-refresh-large`), and the limit follows within the hour.
- That goes on for as long as the gateway runs: about 20 calls per hour and category,
  on at most 0.2% of the requests (a tenth of `--cascade-time-large`). With a small
  model at a tenth of the price that adds at most about 2% to the cost of its replies.
  With few requests it is the 0.2% that counts, and the limit follows more slowly: at
  1,000 requests a day, replacing 20 times takes 10 days.
- If the large model got slower, the small one is paused too early, but then the large
  one answers and shows its new times.
- While nothing is wrong this is cheap: at the default patience of 2, under 1% of
  requests start a large call, even when reply times vary a lot (spread 1.0).
  It is meant for outages: it does not shorten the normal tail.
- What is usual has to be learned first. Until the small model has answered 20
  requests, only `--cascade-small-timeout` helps. With `--cache-snapshot` that
  is once, not after every restart ([results](cascade-restart.md)).
- The price of pausing is a slower return: up to one pause plus one timeout after
  the server is back (12 s at worst here), during which the large model is used.

## What counts as what

| Small model's server | Large model answers | Counts towards the pause | Category's posterior |
|---|---|---|---|
| no connection, timeout, 5xx, 429, unreadable reply | yes | yes | unchanged |
| 401, 403, 404, 407, 408 (wrong key, model or path) | yes | yes | unchanged |
| silent until the large model, started early, has answered | yes | yes | unchanged |
| slower than `--cascade-max-slowdown` allows | if it is first | yes | unchanged if the large model answers |
| any other 4xx, such as a prompt too long for it | yes | no | a rejection, if the large model accepts the request |

- An outage does not touch the posterior, so the small model gets its old share
  of traffic back as soon as it recovers.
- A request that both models refuse is the client's mistake. It gets the large
  model's error and teaches nothing.
- A stream that breaks after `--cascade-stream-commit` tokens were relayed ends
  with an error event, because the client already has part of the answer.
- `--cascade-policy small` has no large model to fall back on and passes errors on.
- The one dropped call left running does not hold a `--max-concurrency` slot. If it
  answers, `posteriorcache_cascade_small_late_total` goes up: the small model is
  slow, not silent. If it fails, that is not counted a second time.
- A call that is cut short is billed for its prompt (and, in a stream, for the
  tokens seen), since the server never reports its usage.

Reproduce: `python benchmarks/cascade_outage.py` (about 15 s).
