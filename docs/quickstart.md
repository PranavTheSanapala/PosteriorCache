# Quickstart

Three ways to see the gateway work, from zero setup to a real model.

## 1. In-process demo (no GPU, no server)

```bash
pip install -e ".[gateway]"
softmaxx-demo
```

`softmaxx-demo` builds a gateway in front of the mock backend (whose
latency follows the simulator's cost model) and sends 200 support-bot
requests: a shared system prompt, twelve FAQ questions with Zipf popularity,
paraphrases of some of them, one-off order questions nobody asks twice, and
10% streamed. Typical output (seed 0):

| outcome | requests | share | p50 latency |
|---|---:|---:|---:|
| hit | 149 | 74% | 1.6 ms |
| miss | 42 | 21% | 29.5 ms |
| semantic | 9 | 4% | 2.0 ms |

79% of requests never reached the model, and a hit answers about 18x faster
than a miss. The mock runs at `--time-scale 0.05`; with real model latency
(hundreds of ms per miss) the gap is far wider. Add `--json` for the raw
`/stats`.

## 2. Docker compose stack (gateway + Prometheus + demo client)

```bash
docker compose -f examples/docker-compose.yml up --build
```

- Gateway on `http://localhost:8080` with two mock replicas, cache-aware
  routing, posterior admission, the semantic cache and a warm-restart snapshot
  on a named volume (restart the gateway container and the cache survives).
- A live dashboard on `http://localhost:8080/dashboard` ([guide](dashboard.md)).
- Prometheus on `http://localhost:9090`, scraping `/metrics` every 5 s. Useful
  queries: `rate(softmaxx_requests_total[1m])` by outcome,
  `softmaxx_saved_tokens_total`, and the latency histograms.
- The `demo` service waits for the gateway healthcheck, sends 500 requests and
  exits; rerun it with `docker compose -f examples/docker-compose.yml run demo`.

## 3. In front of a real model

```bash
# any OpenAI-compatible server: vLLM, SGLang, a hosted API
SOFTMAXX_UPSTREAM=http://host.docker.internal:8000/v1 \
  docker compose -f examples/docker-compose.yml up --build gateway prometheus
# or without docker
softmaxx-gateway --config examples/gateway.toml
softmaxx-demo --url http://localhost:8080
```

Then point your application's OpenAI base URL at `http://localhost:8080/v1`.
To measure what the gateway changes on your model server, use
`softmaxx-compare` ([gpu-benchmark.md](gpu-benchmark.md)); for one endpoint on
its own, `softmaxx-loadgen` ([live-endpoint.md](live-endpoint.md)); to fit the simulator's cost model to
your hardware, see [calibration.md](calibration.md).
