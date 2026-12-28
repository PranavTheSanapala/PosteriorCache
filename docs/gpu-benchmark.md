# Benchmark on your own GPU

`softmaxx-compare` answers one question about a real model server: what
changes when the gateway goes in front of it? It starts a gateway, sends the
same traffic to the server directly and through the gateway, and writes a
report with the hardware, the settings and the spread between rounds.

The numbers elsewhere in this repository are mostly simulated. No GPU results
have been published here yet; this is the tool to produce them. A run against a
small real model on a CPU is [here](results/real-model.md).

## Run it

On the GPU machine, with any OpenAI-compatible server. For example vLLM:

```bash
vllm serve Qwen/Qwen3-8B --port 8000 &

pip install 'softmaxx[gateway] @ git+https://github.com/PranavTheSanapala/softmaxx'
softmaxx-compare --base-url http://localhost:8000 --ignore-eos --gpu-price 2.50
```

This makes 18 runs of 200 requests: 3 rounds, with 0%, 30% and 60% of the
requests repeating an earlier prompt, on both paths. Try
`--requests 40 --rounds 1` first to see that everything works.

- `--ignore-eos` makes every answer `--max-tokens` long, so both paths do equal
  work. vLLM and SGLang accept it; leave it out for servers that refuse it.
- `--gateway-args="--max-concurrency 32"` passes flags to the gateway it starts.
  `--gateway-url` uses one that is already running.
- `--concurrency` matters most: try the value your traffic has, and one high
  enough to fill the GPU.
- `OPENAI_API_KEY` is sent to the server when set. It is not saved, nor is the
  server's address.
- Off the GPU machine, name the hardware with `--hardware "1 x A100 80GB"`.

`comparison/report.md` has the tables and `comparison/runs.json` every run. The
latter is saved after each run, and an existing one is never overwritten.

## How it stays fair

- **The server's own prefix cache.** vLLM keeps the prompts it has seen, so the
  path measured second would find its prompts half done. Every run starts its
  prompts with a tag of its own, so no run can use another's work. Prefixes
  shared *within* a run still count, on both paths.
- **Drift.** Each round measures both paths and they take turns at going first.
  Changes are computed within a round, and the report gives the lowest and
  highest round next to the median. "No clear change" means the rounds disagree
  about the direction.
- **What the gateway costs.** The 0% row has nothing to cache, so it shows the
  latency the gateway adds.
- **Failures.** Broken or refused requests are left out of the numbers and
  reported below them, with the first error.

## Reading the result

The output below is from a **mock server, not a GPU**. It only shows the format
(100 requests per run, 8 at a time, 2 rounds).

| repeats | path | answered by the gateway | joined | req/s | TTFT p50 (ms) | TTFT p99 (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| 0% | direct |  |  | 25.70 | 80 | 186 |
| 0% | gateway | 0% | 0% | 25.43 | 82 | 193 |
| 60% | direct |  |  | 26.43 | 69 | 184 |
| 60% | gateway | 60% | 20% | 41.61 | 59 | 188 |

| repeats | req/s | TTFT p50 | TTFT p99 |
| --- | --- | --- | --- |
| 0% | 0.99x (0.99 to 0.99) | 1.02x (1.00 to 1.03) | 1.04x (1.02 to 1.06) |
| 60% | 1.57x (1.48 to 1.67) | 0.85x (0.60 to 1.10, no clear change) | 1.02x (1.02 to 1.02) |

- "Joined" requests asked for an answer that was still being generated. They are
  part of the answered ones, cost the server nothing, and wait for that answer.
  Short runs have many of them, because repeats come soon after the original.
- p99 hardly moves: the slowest requests are the ones the gateway could not
  answer.
- **The gain depends on the repeat share, which is yours to measure.** The
  default shares are not a claim about real traffic. A gateway in front of your
  application reports its own hit rate in `/stats`.
- Traffic is synthetic: random words, exact repeats, temperature 0. Requests with
  a higher temperature are never cached. The semantic cache is off unless
  `--gateway-args` turns it on.
- With 200 requests per run, p99 is set by the two or three slowest. Raise
  `--requests` before quoting it.
