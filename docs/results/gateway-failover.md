# Replica failover: passive health checks and retries

`python benchmarks/gateway_failover.py` (~30 s). Four mock replicas (7B cost
model, wall time scaled by 0.02) sit behind the gateway's `ReplicaRouter`.
Sixteen closed-loop clients send 3,000 unique prompts that share one of 8
system prompts. Replica 0 goes down for the middle half of the run, and each
call to it fails only after a 250 ms connect timeout, which is how a hung or
rebooting server usually looks to a load balancer. Ejection uses
`--fail-threshold 3` and a 0.5 s ejection window, then a half-open probe.

| routing | failover | success % | p50 ms | p99 ms | req/s | calls to dead replica | ejections |
|---|---|---:|---:|---:|---:|---:|---:|
| round_robin | no_failover | 87.5 | 12 | 15 | 336 | 375 | 0 |
| round_robin | retry_only | 100.0 | 12 | 263 | 354 | 402 | 0 |
| round_robin | retry_eject | 100.0 | 12 | 262 | 1015 | 48 | 3 |
| cache_aware | no_failover | 99.1 | 11 | 13 | 1160 | 27 | 0 |
| cache_aware | retry_only | 100.0 | 11 | 18 | 1165 | 27 | 0 |
| cache_aware | retry_eject | 100.0 | 11 | 13 | 1288 | 11 | 2 |

`no_failover` is `--max-attempts 1` with ejection off, `retry_only` retries on
another replica but never ejects, `retry_eject` is the gateway default.

## Takeaways

- Retries alone fix correctness but not throughput: with round robin every
  fourth request still pays the 250 ms timeout before its retry, so the fleet
  serves about a third of its healthy rate. Ejecting the dead replica after
  three failures cuts calls to it 8x (402 to 48) and restores 2.9x the
  throughput, with no failed requests.
- The 48 remaining timeouts come from the half-open probes: every 0.5 s the
  router lets traffic back to the replica to see if it recovered. A longer
  `--eject-seconds` trades slower recovery for fewer probe timeouts.
- Cache-aware routing already avoids most of the damage on its own: a hung
  replica piles up in-flight requests, which trips the router's imbalance
  check and moves traffic to the least loaded replicas. Ejection still halves
  the calls to the dead replica (27 to 11), brings p99 back to the healthy
  level and adds 11% throughput.
- Ejection also clears the router's copy of that replica's prefix cache, since
  a restarted server comes back cold; affinity then rebuilds from scratch
  instead of sending prompts to a replica that no longer holds their prefix.

Design follows [Envoy's outlier detection](https://www.envoyproxy.io/docs/envoy/latest/intro/arch_overview/upstream/outlier) (consecutive 5xx/gateway-failure
ejection with a base ejection time) and its retry policy's "retry on another
host" behaviour; client 4xx errors are never retried or counted.
