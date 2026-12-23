# Joining a call that is still queued

`python benchmarks/queued_joins.py` (about 1 s, virtual time, the real gateway
app over ASGI). The backend answers every call in 1 s; the gateway runs 8 at a
time and reserves 2 slots for interactive traffic. "Before" is the same script
against commit `a5c67c6`.

- **Chat over batch**: a job submits 400 FAQ entries as batch requests, while
  chat clients ask the same questions at 4 req/s with a 3 s deadline.
- **Stream bursts**: 20 questions, each streamed by 8 clients at the same moment.

| scenario | version | requests | in SLO | p50 (s) | p99 (s) | backend calls |
|---|---|---|---|---|---|---|
| chat over batch | before | 160 | 36.2% | 16.61 | 50.17 | 400 |
| chat over batch | now | 160 | 100.0% | 1.00 | 1.23 | 400 |
| stream bursts | before | 160 | - | 3.50 | 13.00 | 104 |
| stream bursts | now | 160 | - | 2.00 | 3.00 | 20 |

- Coalescing saved the backend call but made chat wait at the batch job's
  priority: a client whose question was 300th in the job waited for the 299
  before it, although sending its own call would have used a reserved slot.
  A joined call now waits as its most urgent client (priority inheritance, as
  in real-time locks), at no extra backend work.
- A streamed miss could only be joined once it had a slot. Under load that is
  exactly when it does not have one yet, so identical streams queued side by
  side and each went upstream.
- Deadlines are per client. When the first caller's deadline passes in the
  queue it gets its 429, and the call stays queued for the clients that still
  want it. The next one in line is billed (`X-PosteriorCache: miss`), so the
  call is neither free nor paid for twice.
- Joining is never refused for a full queue, since it adds no backend work.

This is the best case for the fix: every chat question is also in the batch
job. Traffic that shares nothing with queued work behaves as before.

`/metrics` counts promoted calls as `posteriorcache_batch_promoted_total`.
