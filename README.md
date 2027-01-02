# Softmaxx

An OpenAI-compatible gateway that makes LLM serving cheaper and faster. It sits between
your app and your model servers, answers repeated requests from memory, sends every other
request to the server that has already read the start of it, and sheds load before a
queue becomes a timeout. Your app changes one base URL.

**Measured on real models** (Qwen3 on vLLM, on CPUs; a [GPU run](docs/gpu-benchmark.md) is still open):

| | Result | Where it does not help |
|---|---|---|
| [Repeated requests](docs/results/real-model.md) | 1.45x requests per second and 40% less wait for the first token, at 60% repeats | No repeats, no gain (and no clear cost) |
| [Routing over two servers](docs/results/routing-real.md) | 70% of prompt tokens reused instead of 44%, 47% more requests per second | When every server can cache every prompt |
| [Reworded questions](docs/results/semantic-real.md) | 12% of 3,080 real customer questions answered without the model | 2.8% of those got another question's answer, so it is off by default |
| [A small model first](docs/results/cascade-real.md) | 2 to 4 points more right answers than picking a model at random, if the small one is 10x cheaper | Hardly ever otherwise, so only answers a schema can check try it |

Try it, with no GPU and no model:

```bash
pip install "softmaxx[gateway] @ git+https://github.com/PranavTheSanapala/softmaxx"
softmaxx-demo                          # 200 support questions: what was saved, and how fast
```

Then put it in front of your own server, and watch it at `localhost:8080/dashboard`:

```bash
softmaxx-gateway --upstream http://localhost:8000/v1
```

[Quickstart](docs/quickstart.md) · [LangChain, LlamaIndex, Vercel AI SDK](docs/clients.md) · [Everything the gateway does](docs/gateway.md) · [All results](docs/results/README.md)

## Would it save you anything?

Ask your own request log. Nothing is sent anywhere, and no model is needed:

```bash
softmaxx-estimate requests.jsonl --model-prices gpt-4o=2.5/10
```

It replays the log through the gateway's cache code and prints the calls, tokens and
dollars that would have been saved, with what the numbers rest on. [How it works, which
logs it reads, and how to record one](docs/estimate.md).

## What it does

- **Answers repeats from memory.** Exact repeats at temperature 0, streamed or not;
  identical requests in flight share one call; optionally
  [questions that mean the same](docs/results/semantic-real.md).
- **Learns what is worth keeping.** A Beta-Bernoulli posterior on how likely each kind of
  traffic is to come back decides what enters the cache, so one-off jobs do not push out
  the popular answers (`--admission-threshold`).
- **Runs several model servers.** [Cache-aware routing, failover, hedging, price against
  deadline](docs/gateway.md#several-model-servers).
- **Holds up under load.** [Deadlines, early 429s](docs/gateway.md#overload-protection),
  [limits, budgets and private caches per tenant](docs/gateway.md#tenants), and
  [deploys that drop nothing](docs/gateway.md#zero-downtime-deploys).
- **Speaks the APIs you use.** Chat, [Responses](docs/responses-api.md),
  [Anthropic Messages](docs/anthropic-api.md), [completions](docs/completions-api.md),
  embeddings, rerank and [batches](docs/results/batch-api.md).
- **Shows its work.** A [live dashboard](docs/dashboard.md), Prometheus metrics, and
  [a ledger of billed and saved dollars](docs/usage-accounting.md).

There is also a [simulator](docs/simulator.md) of an LLM server, in pure Python, where the
caching and scheduling policies were worked out before they went into the gateway.

## How far to trust the numbers

Every result here says which of these it is:

| | What ran | What it can tell you |
|---|---|---|
| **Real model** | The gateway in front of real model servers, or replaying real models' answers | What happens, at that size and on that hardware |
| **Production trace** | The simulator, on requests real users sent | Whether real traffic repeats enough; the GPU is still a formula |
| **Stand-in model** | The gateway's own code, with a stand-in for the model or none at all | How the gateway behaves; the model's speed, price and quality are assumed |
| **Simulated** | The simulator, on made-up requests | Which policy beats which, not how fast your GPU is |

The table at the top is all real models. These two are the best of the next two kinds,
and [the full list](docs/results/README.md) has the rest, including what did not work.

### Replaying a real production trace

*Production trace.* The first 3,000 requests of Alibaba's published Qwen chat trace on one
simulated GPU, with a 200K-token prefix cache ([details](docs/simulator.md#replaying-a-real-production-trace)).
Keeping only the conversations likely to continue reuses more with the same memory:

| policy | cache hit % | TTFT p50 (ms) | TTFT p99 (ms) |
|---|---|---|---|
| continuous, no cache | 0.0 | 161 | 2,267 |
| continuous + radix | 20.3 | 98 | 2,117 |
| radix + posterior admission | 25.0 | 91 | 2,073 |

### Gateway load test

*Stand-in model.* `python benchmarks/gateway_load.py`: 3,000 requests at 400 per second,
60% of them repeated questions and 40% one-off prompts tagged as such. The cache holds
only 20 answers:

| policy | backend calls | hit rate | mean latency |
|---|---|---|---|
| no cache | 2,456 | 0.0% | 25.7 ms |
| LRU (20 entries) | 1,937 | 31.3% | 18.9 ms |
| LRU + posterior (20 entries) | 1,713 | 40.7% | 16.6 ms |

Sharing calls in flight already removes 18% of the calls in the first row.

## Working on it

```bash
git clone https://github.com/PranavTheSanapala/softmaxx && cd softmaxx
pip install -e ".[dev]"
pytest -q
```

[Where the code is](docs/layout.md) · [Changelog](CHANGELOG.md) · [Roadmap](ROADMAP.md) ·
[Research notes](docs/research-notes.md) · [Machine-checked proofs of the block cache](verified/README.md)

Release candidate for 1.0. MIT license.
