# Keeping daily caps through a crash

`python benchmarks/ledger_journal.py` (~45 s, 50 tenants, 3 models, one row per
tenant, model and hour). The gateway used to save the spend ledger only on a
clean shutdown, so a crash handed every tenant a fresh daily cap. Two ways to
save it every few seconds, measured while a stream wants to send a token every
20 ms and every tenant is active:

- `rewrite`: write the whole ledger on the event loop, as the shutdown save does
- `journal`: append only the rows that changed, on a worker thread, with an
  fsync (what the gateway does now, every `--ledger-interval` seconds)

| Days of history | Rows | Save | Takes (median) | Worst token delay | Written per save |
| ---: | ---: | --- | ---: | ---: | ---: |
| 1 | 3,600 | rewrite | 32.4 ms | 40.7 ms | 892 KB |
| 1 | 3,600 | journal | 3.8 ms | 5.0 ms | 37 KB |
| 30 | 108,000 | rewrite | 760.4 ms | 1,074.1 ms | 26,763 KB |
| 30 | 108,150 | journal | 2.8 ms | 5.5 ms | 34 KB |
| 90 | 324,000 | rewrite | 3,006.8 ms | 3,671.2 ms | 80,287 KB |
| 90 | 324,000 | journal | 3.9 ms | 3.0 ms | 37 KB |

The daily-cap check had the same problem: it summed the tenant's whole history
on every backend-bound request. It now reads a running total for the window.

| Days of history | Rows | Cap check, full scan | Cap check, running total |
| ---: | ---: | ---: | ---: |
| 1 | 3,600 | 0.12 ms | 0.4 us |
| 30 | 108,000 | 8.36 ms | 0.6 us |
| 90 | 324,000 | 26.32 ms | 0.3 us |

## Takeaways

- The journal's cost follows current traffic, not history: 3 to 4 ms per
  flush with 1 or 90 days of rows.
- With 90 days of history the old cap check alone limited one gateway to about
  38 backend-bound requests per second.
- A journal line holds a row's running totals, not an increment. Replaying it
  twice, or after the main file already has it, changes nothing, so a crash at
  any point between the two files cannot double-bill.
- A killed gateway loses at most the last interval of spend. A test sends
  SIGKILL to a real gateway process and checks that the cap still holds after
  the restart.
- Startup after a crash and every shutdown still write the full ledger once.
  Folding old hours into days keeps that small
  ([results](ledger-history.md)).
