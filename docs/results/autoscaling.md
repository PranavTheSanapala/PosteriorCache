# Autoscaling under diurnal load

7B cost model, $2.00/GPU-hour. Load follows a raised cosine from 4 to 48 req/s and back over 30 minutes (46536 chat requests, 0.6K in / 128 out). One replica sustains 6 req/s at 99% SLO attainment (TTFT <= 2 s, TPOT <= 50 ms). Policies decide every 10 s from the last 30 s of arrivals; scale-down waits 60 s.

| cold start | policy | GPU-hours | vs. peak fleet | peak replicas | TTFT p50 (ms) | TTFT p99 (ms) | SLO attainment | $/1M tok |
|---|---|---|---|---|---|---|---|---|
| 5 s | static x8 (peak) | 4.00 | 100% | 8 | 88 | 134 | 100.0% | 1.12 |
| 5 s | static x5 (mean) | 2.50 | 63% | 5 | 39326 | 112545 | 24.4% | 0.70 |
| 5 s | reactive, 80% util | 3.07 | 77% | 11 | 87 | 140 | 100.0% | 0.86 |
| 5 s | reactive, 60% util | 4.03 | 101% | 14 | 85 | 128 | 100.0% | 1.13 |
| 5 s | predictive (oracle forecast), 80% util | 3.12 | 78% | 10 | 87 | 133 | 100.0% | 0.88 |
| 30 s | static x8 (peak) | 4.00 | 100% | 8 | 88 | 134 | 100.0% | 1.12 |
| 30 s | static x5 (mean) | 2.50 | 63% | 5 | 39326 | 112545 | 24.4% | 0.70 |
| 30 s | reactive, 80% util | 3.07 | 77% | 11 | 88 | 149 | 100.0% | 0.86 |
| 30 s | reactive, 60% util | 4.03 | 101% | 14 | 85 | 130 | 100.0% | 1.13 |
| 30 s | predictive (oracle forecast), 80% util | 3.19 | 80% | 10 | 87 | 133 | 100.0% | 0.89 |
| 120 s | static x8 (peak) | 4.00 | 100% | 8 | 88 | 134 | 100.0% | 1.12 |
| 120 s | static x5 (mean) | 2.50 | 63% | 5 | 39326 | 112545 | 24.4% | 0.70 |
| 120 s | reactive, 80% util | 3.07 | 77% | 11 | 91 | 6947 | 89.4% | 0.86 |
| 120 s | reactive, 60% util | 4.03 | 101% | 14 | 86 | 154 | 99.9% | 1.13 |
| 120 s | predictive (oracle forecast), 80% util | 3.40 | 85% | 10 | 87 | 138 | 100.0% | 0.95 |

## Takeaways

- Sizing for the mean is not an option: 5 static replicas cost 63% of the peak fleet but only 24% of requests meet the SLO, because the queue built up during the peak never drains in time.
- Reactive target-utilization scaling at 80% saves 23% of GPU-hours vs. provisioning for the peak with 100% SLO attainment, as long as replicas start within ~30 s.
- With a 120 s cold start (weights pulled from remote storage), the same reactive policy drops to 89% attainment (p99 TTFT 6.9 s): new replicas arrive after the ramp has already overloaded the fleet. Buying headroom (60% util) fixes it but erases the savings.
- Scaling on a forecast one cold start ahead keeps 100% attainment at 85% of the peak fleet's cost. Fast model loading (ServerlessLLM, BlitzScale) and forecasting are substitutes: either one recovers most of the autoscaling win.
