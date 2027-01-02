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

## The parts a plain gateway leaves off (Dec 31, 2026)

`--all-parts` adds tenants with rate limits and caches of their own, a cascade whose small
model breaks the JSON schema in 30% of its answers, the semantic cache by meaning, and PDF
reading, with one PDF in ten broken. Its clients would notice another tenant's answer, the
wrong PDF, JSON that breaks its schema, and a metrics page that Prometheus cannot read.

Half an hour of it on the fixed code, at three quarters of the first run's rate:

| | |
|---|---:|
| Requests | 101,766 |
| Answered in full | 73,324 |
| of those, JSON through the cascade / questions about a PDF | 10,152 / 2,272 |
| Left by the client on purpose | 18,106 |
| Refused with a 429: tenant over its limit, or the queue full | 9,185 |
| Failed with a proper error | 852 |
| Broken PDFs refused with a 400 | 288 |
| Batches in which some lines failed | 11 of 186 |
| Answers served by the semantic cache | 9,403 |
| **Answers of another tenant or question, broken JSON passed on, stuck requests, crashes** | **0** |
| **Places in the queue, model calls or requests left over at the end** | **0** |

It found four mistakes, all fixed and tested:

- **Calls that ran on for nobody.** When a client left a stream that cannot be cached, the
  cascade's calls stayed open, and a real server would have gone on generating: 20 of 20 in
  a test made for it, 0 now. The first half hour ended with 3 such calls. Hedged calls had
  the same mistake.
- **A semantic cache that was mostly off.** One failed call to the embedding server stopped
  all lookups for 5 seconds. With 9% of its calls failing, 640 of 795 questions were never
  looked up. It now takes three failures in a row.
- **A metrics page that one name could break.** A quote in a tenant's or category's name
  made the whole page unreadable for Prometheus.
- **Names that piled up.** Clients choose these names in a header, and each new one was kept
  forever. Now the 10,000 tenants and 1,000 categories used last are (3,000 in the cascade).

## What still grows

We compared the gateway's Python objects between minutes 5 and 7 of a run with small caches.
What had grown were tables that have a limit but fill slowly, above all the estimate of
which questions come back, and finished batches, which stay listed for 90 days: 1.8 KB each,
1 MB an hour in the run above. That does not account for all of the 5 MB an hour. We did not
find the rest among the Python objects, so it may be memory the allocator holds on to.

With `--all-parts` memory rose by 28 MB an hour in the second half. To see why, we ran
three more half hours side by side, at half the rate (67,000 requests each, no mistakes):

| Run | After 15 min | After 30 min | Second half |
|---|---:|---:|---:|
| `--all-parts` | 118 MB | 124 MB | 26 MB an hour |
| `--all-parts --no-new-tenants` | 117 MB | 121 MB | 17 MB an hour |
| `--all-parts`, Python counting every allocation (slower and larger) | | | objects: 23 MB an hour |

So most of the rise is Python objects, not a leak outside them. Of what they grew between
minutes 15 and 30, 5.6 MB:

- **46%: which questions come back.** The table behind cache admission remembers ten questions
  for each entry of `--max-entries`, 20,000 here. It was full just as the run ended.
- **About 16%: new tenants' names**, in the limits, the cascade and the spend ledger. One request
  in fifty comes from a tenant never seen before. The two runs without counting put it
  higher, at a third, but that is one pair of runs a few MB apart.
- **About 20%: connections and requests** that were open when we looked.
- The rest is spread thinly. Finished batches are 1%.

The semantic cache was the largest part of the first 10 minutes, until it held its 5,000
answers. Whether memory stops rising once every table is full is the next section.

The tenant table stops at its limit. The spend ledger does not, because it
is the record of who spent what: with `--usage-ledger`, use `--api-keys`, so that clients
cannot invent tenants.

### Once every table is full

To get there soon, we gave the gateway small tables (`--max-entries 200`) and ran an hour of
each version side by side, at three quarters of the first run's rate. Every table was full
after about 6 minutes, except the prefixes the router remembers of each model server: it
forgets them whenever a server fails, which here is all the time.

| Memory, MB, at minute | 10 | 20 | 30 | 40 | 50 | 59 | Second half |
|---|---:|---:|---:|---:|---:|---:|---:|
| Plain gateway | 76.9 | 77.7 | 77.7 | 78.6 | 78.6 | 78.7 | 0.4 MB an hour |
| `--all-parts --no-new-tenants` | 109.8 | 111.9 | 113.3 | 114.3 | 115.2 | 116.0 | 5.8 MB an hour |

Each run made about 202,700 requests, without a wrong answer, a stuck request or anything
left over.

- **A plain gateway levels off.** It rose by 1.8 MB between minutes 10 and 35 and by 0.1 MB in
  the 24 minutes after that. The finished batches that stay listed explain as much: 417 of
  them, at 1.8 KB each.
- **With every part on it slows down, but we have not seen it stop.** It rose by 12 MB an hour
  between minutes 10 and 25, and by 5 after that. Comparing Python's allocations 10 and 17
  minutes into a separate run found no table that keeps growing. That run was slowed by
  the counting until requests queued, so it would not have shown a small one.

`soak.py` now writes down how full each table is, and how memory moves after the last one
has filled.

### One part at a time (Jan 1, 2027)

`--parts` switches on only some of the parts. Five runs of 45 minutes side by side, with
`--max-entries 200 --no-new-tenants` at half the first run's rate, about 101,000 requests
each and no mistakes:

| Memory, MB, at minute | 5 | 10 | 15 | 20 | 30 | 40 | 44 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `--parts tenants` | 73.6 | 75.8 | 75.8 | 75.9 | 76.0 | 76.0 | 76.9 |
| `--parts pdfs` | 75.2 | 76.3 | 76.6 | 76.6 | 76.7 | 76.7 | 76.8 |
| `--parts cascade` | 75.9 | 77.3 | 77.8 | 77.9 | 78.1 | 78.3 | 79.2 |
| `--parts semantic` | 99.2 | 108.3 | 109.0 | 109.2 | 110.2 | 110.9 | 111.2 |
| all four | 101.9 | 109.7 | 110.4 | 111.1 | 112.3 | 113.3 | 113.5 |

**It is the semantic cache.** With tenants, PDFs or the cascade memory levels off, as it does
for a plain gateway. With the semantic cache it rose by 4.7 MB an hour in the second half, and
with all four by 6.3. That cache was full, at 5,000 answers, after 7 minutes.

We then looked for what it keeps, and did not find it:

- The cache by itself, without a gateway, stayed flat over 100,000 questions.
- Each cached answer was dozens of small Python objects, which could leave the heap full of
  holes. It is now one block of JSON. Live memory for 5,000 short answers fell from 15.4 to
  8.6 MB in a test of the cache alone. In a gateway, side by side for 30 minutes, the
  process was 6 MB smaller (103 instead of 109 MB). But both still rose by 1.0 MB between
  minutes 15 and 29, so the holes were not the reason.
- We traced every allocation for five minutes, in a run with a 500-entry semantic cache. Half
  of the 0.8 MB that Python's objects grew by was the table of which questions come back,
  which was still filling. Nothing in the semantic cache's code was among the 25 lines that
  grew most.

What it was is in [the next section](#holes-not-a-leak-jan-1-2027).

Reading the code for this turned up one table with a limit that did not work for small
things: texts of PDFs were limited by their characters, so millions of one-line PDFs would
have fit. At most 5,000 are kept now. It played no part in the numbers above, where the
gateway had read a few hundred.

### Holes, not a leak (Jan 1, 2027)

The size of a process does not say whether it holds more or only has more holes in it. So
`soak.py --heap` now writes down both, as Python's and the C library's allocators count them.
An hour and a half with the semantic cache on, small tables and no copies to disk,
at 40 requests a second between bursts:

| MB, at minute | 10 | 30 | 50 | 70 | 90 |
|---|---:|---:|---:|---:|---:|
| The process | 100.6 | 102.6 | 104.0 | 105.5 | 107.9 |
| In use, Python's objects | 41.2 | 41.1 | 40.5 | 41.7 | 41.3 |
| In use, C heap | 22.3 | 22.5 | 22.4 | 22.7 | 22.8 |
| **Free, but held, C heap** | **3.0** | **4.7** | **5.8** | **6.9** | **9.1** |

**Nothing leaks: what grows is free space the gateway cannot give back.** The heap shrinks
only from its end, and fills a hole only with something that fits. Each cached vector was
a small block of its own in there, for minutes or hours, among the buffers of requests that
came and went in milliseconds. That is also why no search for objects ever found anything.

We tried five cures side by side, for 20 minutes to an hour each. Free space in the C heap, MB:

| At minute | 10 | 20 | 30 | 50 | |
|---|---:|---:|---:|---:|---|
| As it was | 3.0 | 3.9 | 4.7 | 5.8 | |
| **All vectors in a few large blocks** | 3.1 | 3.5 | 3.7 | 3.8 | no cost in CPU that we could measure |
| Buffers from 16 KB outside the heap (`MALLOC_MMAP_THRESHOLD_`) | 2.5 | 2.7 | 2.7 | 2.8 | about 5 microseconds more for each read from a socket |
| The same from 128 KB | 2.6 | 2.6 | | | the same: the buffers that matter are the 256 KB ones Python reads sockets into. A streamed token cost 47 microseconds instead of 40 to 44 |
| Reading sockets 64 KB at a time | 3.0 | 4.1 | | | no help |
| `malloc_trim` every ten minutes | 3.0 | 4.0 | 4.6 | | no help |

The first is now how the semantic cache works. Old and new again, side by side for 55 minutes,
this time with the cache written to disk every minute, as in the sections above:

| The process, MB, at minute | 10 | 20 | 30 | 40 | 55 | Second half |
|---|---:|---:|---:|---:|---:|---:|
| 100 requests a second, before | 144.6 | 147.6 | 150.5 | 153.0 | 155.4 | 11.8 MB an hour |
| **100 requests a second, now** | 138.4 | 139.5 | 140.4 | 140.4 | 140.4 | **0.0 MB an hour** |
| Realistic sizes, before | 131.7 | 138.0 | 140.6 | 140.8 | 141.8 | |
| **Realistic sizes, now** | 136.9 | 138.9 | 138.9 | 138.9 | 141.2 | |

- **Many requests, small vectors:** the rise is gone. Free space reached 16.7 MB before and
  was still growing; now it stays below 6.
- **Realistic sizes** (35 requests a second, vectors of 1,024 numbers instead of 64, answers of
  200 words instead of 20): no gain in size. Before, free space levelled off by itself after
  half an hour, at 13.5 MB. Now it stays at 8, but the vectors of the last 1,024 questions are in
  memory twice, which takes the difference. The 2 MB at the end came within two minutes, half
  of it one more block for Python's objects, and we did not look into the rest.

The runs at realistic sizes ended with no mistakes, 144,000 requests each. The runs at 100 a
second, 412,000 each, were more than the 16 calls at a time could carry: in both versions 100
batches, which wait for everyone else, were not done within 90 seconds, and before the change so
was one stream. None got a wrong answer. ([Batches now get a slot of their own](batch-overload.md)
after 30 seconds.) We stopped the longer comparisons above by hand,
so they have no such check at the end.

## What it does not show

- The model servers are stand-ins: they fail in the ways we thought of.
- An hour, once an hour and a half, on one machine. Leaks slower than a few MB an hour would not stand out.
- The run with all parts was half an hour, and its embedding model is a stand-in too, so it
  says nothing about how often the semantic cache is right ([that is here](semantic-real.md)).

A minute of each version runs in CI on every change.
