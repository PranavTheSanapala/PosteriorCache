# Zero-downtime deploys: readiness and graceful drain

`python benchmarks/rolling_restart.py` (~40 s, real gateway processes).

Two gateways sit behind a small load balancer that probes `/readyz` every
second and sends each streamed request on a new connection, without retries.
Under 80 req/s (Poisson) both gateways are restarted one after the other.
SIGTERM lands right after a probe, so the balancer takes a full interval to
notice: the worst case.

| `--drain-delay` | requests | failed | failed % | slowest shutdown s |
|---:|---:|---:|---:|---:|
| 0 s | 594 | 40 | 6.7% | 0.3 |
| 0.5 s | 626 | 32 | 5.1% | 0.8 |
| 1.5 s | 769 | 0 | 0.0% | 1.6 |

Then one gateway holds a 100,000-token stream, and gets SIGKILL 5 s after
SIGTERM, as an orchestrator would do at the end of its grace period.

| `--drain-timeout` | exit | after s | snapshot saved |
|---:|---|---:|---|
| none (0) | SIGKILL | 5.0 | no |
| 3 | clean | 3.1 | yes |

## Takeaways

- The delay must be longer than the balancer's reaction time. Half a probe
  interval still drops requests; 1.5 intervals drops none.
- Without a drain timeout, a single long stream costs the whole warm-restart
  snapshot. The timeout cuts that stream and saves the cache and the ledger.
- The failure percentage depends on how long the test runs around the two
  restarts. The number that transfers is the exposure: up to one probe interval
  of that gateway's traffic per restart.

## Settings

The delay is off by default, so a local gateway stops at once; the timeout
defaults to 20 s. On SIGTERM `/readyz` turns 503 while `/healthz` stays 200, and
replies carry `Connection: close`. Ctrl-C or a second signal skips the delay.

`/readyz` does not look at upstream health: a gateway whose upstream is down can
still answer from its cache, and one bad upstream would otherwise take every
gateway out of rotation at once.

Kubernetes, with its default 30 s grace period:

```yaml
terminationGracePeriodSeconds: 30   # > drain-delay + drain-timeout
containers:
  - name: gateway
    args: [softmaxx-gateway, --upstream=http://vllm:8000/v1, --host=0.0.0.0, --drain-delay=8, --drain-timeout=18]
    readinessProbe: {httpGet: {path: /readyz, port: 8080}, periodSeconds: 5}
    livenessProbe: {httpGet: {path: /healthz, port: 8080}}
```
