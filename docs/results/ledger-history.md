# Keeping the spend ledger small

`python benchmarks/ledger_history.py` (~70 s, 50 tenants, 3 models, all active
every hour). The ledger holds one row per tenant, model and hour, forever, so
restarts and reports get slower every month. The gateway now folds hours older
than `--ledger-hourly-days` (default 31) into one row per UTC day.

| Days | Kept | Rows | File | Save (shutdown) | Load (startup) | One `/v1/usage` |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 90 | hourly | 324,000 | 80.3 MB | 2.59 s | 3.97 s | 64 ms |
| 90 | folded | 123,000 | 30.6 MB | 1.06 s | 1.03 s | 24 ms |
| 365 | hourly | 1,314,000 | 325.6 MB | 9.16 s | 15.32 s | 263 ms |
| 365 | folded | 164,250 | 41.2 MB | 1.72 s | 1.73 s | 37 ms |

`/stats` and `/metrics` also summed every row once per tenant on each scrape,
with the event loop blocked. They now read running totals.

| Days | Rows | One scrape, summing rows | One scrape, running totals |
| ---: | ---: | ---: | ---: |
| 30 | 108,000 | 859 ms | 0.2 ms |
| 90 | 324,000 | 2,412 ms | 0.4 ms |

## Takeaways

- After a year, a restart spends about 3.5 s on the ledger instead of 24 s.
- Nothing is forgotten: totals, caps and per-day sums are the same before and
  after. Only the hour of spend older than 31 days is lost.
- The ledger still grows, 24x slower: 150 rows a day here, about 55,000 a year.
- A running gateway folds once a day and writes the file on a worker thread:
  1.9 s with a year of history, during which the worst token was 150 ms late.
  That one pause is the scan for aged-out rows on the event loop.
- The same step starts a new journal, which used to grow for as long as the
  gateway stayed up.
- A crash between writing the file and dropping the old journal leaves hourly
  lines for days that are already folded. The file records how far it is
  folded, so replay skips them instead of billing them twice.
