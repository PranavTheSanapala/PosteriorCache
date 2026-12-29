# The dashboard

Open `/dashboard` on a running gateway, for example `http://localhost:8080/dashboard`.
It needs no setup and shows, refreshed every three seconds:

- the share of answers that never reached the model, and the tokens and dollars saved
- answers per second, for as long as the page has been open (up to five minutes)
- what happened to each request, with the average time and the time 50% and 95% stayed within
- the queue, the caches, each model server and each tenant
- a warning when a model server is out of rotation, when requests failed because of one, or
  when more than 20% of answers could not be cached

![The dashboard in front of the mock backend, with made-up support-bot traffic](figures/dashboard.png)

*Made-up traffic in front of the mock backend: it shows the page, not what you will save.
For that, run [`softmaxx-estimate`](estimate.md) on your own log.*

## Who may see it

The page itself holds no data and opens for anyone. The numbers come from `/stats` and
follow its rule: open on a gateway without keys, otherwise the page asks for the
`--metrics-token` or the key of a `--ledger-admins` tenant. The key stays in that browser
tab, is sent only to the gateway, and never appears in the address.

The page loads nothing from other sites, so it works on a closed network.

## Reading the numbers

- **Dollars saved** needs `--price-per-mtok`, one price for all tokens, so it is an
  estimate. Without it the page uses the usage ledger's model prices, if there are any.
- **Half within / 95% within** are upper limits from fixed steps (1 ms, 5 ms, 10 ms and so
  on), not exact percentiles.
- The totals start again when the gateway does. The page keeps no history: for that, scrape
  `/metrics` with Prometheus.
- Each gateway process counts for itself. Behind a load balancer the page shows whichever
  process answered.
