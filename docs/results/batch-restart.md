# Durable batches: Batch API jobs survive gateway restarts

A 24 h batch window spans many deploys. With in-memory state a restart throws
the batch away and the client has to submit it again from line one.
`--batch-state-dir DIR` makes files and batches durable:

- every file and batch object is written to `DIR` (atomic replace, mode 0600,
  since the forwarded `Authorization` header is kept until the batch ends, so that
  resumed lines bill the same tenant);
- file contents are read from `DIR` when needed, not held in memory;
- files are deleted [when their time is up](batch-api.md#how-long-files-are-kept);
- each finished line is appended to a per-batch journal;
- on startup the gateway resumes every unfinished batch and re-sends only the
  lines with no journaled result (a torn last journal line is just re-sent);
  a batch that was being cancelled ends `cancelled`, and one past its 24 h
  window ends `expired` with the results it has, as OpenAI does;
- a graceful shutdown leaves the batch `in_progress` for the next process
  instead of finalizing a partial output as `completed`.

## Benchmark

`python benchmarks/batch_restart.py` (~4 s): 2,000 lines, 16 in flight,
5 ms per line upstream; the gateway restarts when the batch reaches 25%, 50%
and 75% of its lines.

| run | upstream calls | wasted calls | time to output (s) |
|---|---:|---:|---:|
| in-memory, no restart | 2,000 | 0 | 0.71 |
| durable, no restart | 2,000 | 0 | 0.76 |
| in-memory, 3 restarts | 5,040 | 3,040 | 1.83 |
| durable, 3 restarts | 2,032 | 32 | 0.85 |

- Three deploys cost the in-memory gateway 2.5x the GPU calls (3,040 wasted)
  and 2.6x the time to the output file; with a state dir only the 32 lines in
  flight at a restart (at most 16 per restart) are sent twice.
- The journal costs ~7% wall time with no restarts (one appended JSON line per
  result; objects are fsynced, journal lines are not, since a lost line is
  only re-sent).

`/metrics` exports `posteriorcache_batches{status}`,
`posteriorcache_batch_lines_total{status}` and
`posteriorcache_batch_resumed_lines_total{action="resent"|"kept"}`. The
docker-compose stack keeps batches on its data volume (`/data/batches`).
