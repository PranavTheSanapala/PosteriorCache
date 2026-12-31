# An hour of failing model servers and impatient clients

`python benchmarks/soak.py --minutes 60` runs a real `softmaxx-gateway` process in front
of two stand-in model servers. On purpose, 9% of the calls they get go wrong: errors,
refusals, broken JSON, silence, connections closed before or during the answer. The
clients use chat, completions, the Messages, Responses and Batch APIs and embeddings.
They repeat questions, come at four times the rate for 5 seconds of every minute, and
some leave: in the queue, before the first word, or halfway through an answer.

Every answer names its question, so a mixed-up one is noticed. At the end all clients
stop, and nothing may be left over.

## The hour (Dec 31, 2026, one process, 4 cores shared with clients and servers)

| | |
|---|---:|
| Requests | 270,293 |
| Answered in full | 186,943 |
| Left by the client on purpose | 52,509 |
| Refused with a 429, nearly all because the queue of 200 was full | 28,470 |
| Failed with a proper error, before or during the answer | 2,356 |
| Batches in which some lines failed | 15 of 530 |
| Calls the model servers spoiled | 19,003 |
| **Wrong answers, stuck requests, answers cut off without an error, crashes in the log** | **0** |
| **Places in the queue, model calls or requests left over at the end** | **0** |

| Minute | 1 | 5 | 10 | 20 | 30 | 40 | 50 | 59 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Memory, MB | 77 | 85 | 91 | 92 | 93 | 94 | 96 | 94 |

Memory fills with the caches (2,000 answers, 2,000 embeddings) in the first ten
minutes. After that it still rose by about 5 MB an hour in the second half. Part of that
is meant: finished batches stay listed. An hour is too short to say whether the rest
levels off. Open files peaked at 215 and fell to 19.

## What it found first

The first 90 seconds of the first run already failed. All of this is fixed and has tests:

- **Places kept by clients that had left.** A client that left a stream at the wrong
  moment kept its place under `--max-concurrency` until Python's garbage collector came
  by. A quiet gateway with few places could stand still until then.
- **Empty answers that looked fine.** A model server that answered 200 with broken JSON or
  an empty stream gave streaming clients an empty answer without an error, and others a
  bare 500. That is now a 502 (`upstream_bad_reply`), after trying another server.
- **A page of traceback for every client that left before the first word**: 363 in 90 seconds.
- **Memory that grew with every new question.** The estimate of which questions come back
  kept a record of each one, 215 bytes, forever. It now keeps ten per cache entry.
- **One lost request**, probably on an idle connection the gateway closed after 5 seconds,
  which is also when the OpenAI SDK's client stops reusing one. It now waits 75 seconds. We
  did not catch that race in the act; it has not come back since.

Removing the middleware behind the tracebacks also cut the CPU time of a streamed token
from 75 to about 40 microseconds (`python benchmarks/stream_cpu.py`, old and new version
in turn on the same machine).

## What it does not show

- The model servers are stand-ins: they fail in the ways we thought of.
- One hour on one machine. Leaks slower than a few MB an hour would not stand out.
- Tenants, the model cascade, the semantic cache and PDF reading were switched off.

A one-minute version runs in CI on every change.
