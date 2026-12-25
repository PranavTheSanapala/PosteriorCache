# Saving the caches without stalling open streams

`python benchmarks/snapshot_pause.py` (~30 s, 4 cores, Python 3.13). The
gateway's caches hold 10,000 answers, 10,000 stored `/v1/responses` and 4,000
embeddings of 1,024 dimensions, 63 MB on disk. They are saved while open
streams each want to send a token every 20 ms (0.1 ms of CPU per token). Delay
is how late a token goes out, over 5 saves. The two stream counts were run
separately (`--streams`).

- `none`: no save, for reference
- `blocking`: serialise and write in one go on the event loop (what the
  gateway used to do)
- `sliced`: on the event loop, yielding every 2 ms
- `thread`: capture on the event loop, serialise and write on a worker thread
  (what it does now)

| Streams | Save | Takes | Median delay | p99 delay | Worst delay |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | none | 0.50 s | 0.2 ms | 0.4 ms | 0.5 ms |
| 1 | blocking | 0.57 s | 552.7 ms | 720.6 ms | 720.6 ms |
| 1 | sliced | 0.70 s | 4.4 ms | 31.3 ms | 38.5 ms |
| 1 | thread | 0.68 s | 0.7 ms | 3.0 ms | 3.7 ms |
| 100 | none | 0.50 s | 0.6 ms | 1.2 ms | 2.3 ms |
| 100 | blocking | 0.61 s | 1.0 ms | 730.4 ms | 732.4 ms |
| 100 | sliced | 0.91 s | 7.0 ms | 28.6 ms | 35.2 ms |
| 100 | thread | 1.44 s | 1.1 ms | 2.6 ms | 8.4 ms |

## Takeaways

- A blocking save froze every stream for over half a second, once per
  `--snapshot-interval`. On the worker thread, p99 delay during a save is
  about 3 ms.
- Slicing was the first design and lost: each slice adds up to 2 ms to a loop
  turn, and the final rename, which frees the old file, still runs on the loop.
- The price is a longer save under load (1.4 s instead of 0.6 s), because the
  thread shares the interpreter lock with the requests.
- Worst cases vary between runs. One earlier run of the thread row had a
  single 91 ms delay; its cause was not found and four later runs stayed under
  9 ms.

## Why the thread is safe

Only references are captured on the event loop. Entries are evicted or
replaced, never changed in place, so the file holds the captured moment. A
`DELETE` of a stored response during the save is added to the file before it
is renamed into place, under a lock, so a crash cannot bring it back. A
shutdown stops a save that is under way and writes a complete one.
