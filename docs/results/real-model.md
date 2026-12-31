# In front of a real model

The first numbers here from a real model server instead of a stand-in: Qwen3-0.6B
on vLLM 0.19.1, measured with `softmaxx-compare` on Dec 27, 2026. There was no GPU.
The model ran on three cores of a cloud machine, at about 80 tokens a second, so
**the ratios are the result, not the speeds**.

| repeated questions | requests per second | median time to first token |
| --- | --- | --- |
| none | 0.99x (0.91 to 1.19, no clear change) | 1.00x (0.85 to 1.27, no clear change) |
| 30% | 1.09x (1.06 to 1.25) | 0.84x (0.54 to 1.24, no clear change) |
| 60% | **1.45x** (1.29 to 1.51) | **0.60x** (0.47 to 0.78) |

Gateway relative to calling the server directly: the median of three rounds, and
the lowest and highest round.

## What this shows

- With nothing to reuse, no cost from the gateway shows above the noise. The noise
  is large here, so a cost of a few percent could hide in it. Its own work was 78
  microseconds of CPU per streamed token in this run. It is about 40 since Dec 31,
  measured apart with a fast stand-in server (`benchmarks/stream_cpu.py`).
- Answering 60% of requests without the model does not give 2.5x the throughput. In
  a run of 40 requests, half of those repeats came while the original was still being
  written, and had to wait for it. Longer runs have fewer of those.
- Repeats are exact copies at temperature 0. How often your users repeat themselves
  is yours to measure; `/stats` reports it.
- A 0.6B model on a CPU says little about a 70B model on a GPU. That run is
  [still open](../gpu-benchmark.md).

## A trap worth knowing

The first run showed the gateway costing 11% of throughput without repeats, in both
rounds. It was the machine: gateway and client were running on the cores the model
was computing on. With the model on cores 0 to 2 and everything else on core 3, the
loss was gone. Give a CPU model server cores of its own before measuring anything.

## What the real server found

Two bugs that the tests with stand-in servers had missed, both fixed:

- `thinking: disabled` on `/v1/messages` did not stop this vLLM release from
  reasoning. With a short `max_tokens` the whole budget went to hidden reasoning, and
  the client got an empty message.
- `count_tokens` and quotes guessed at 4 characters per token. The guess was 38% low on
  a short question and a quarter of the true count on JSON full of numbers. They now ask
  the server.

`tests/real_server` runs against a real vLLM in CI since then.

## A second server: llama.cpp

On Dec 28, 2026 the same tests ran against llama.cpp (build b12359, Qwen3-0.6B at 8
bits, on a CPU). 11 of 16 passed at once: caching, streams, tools, JSON schemas,
Responses, Messages and cache-aware routing. The failures:

- `count_tokens` and quotes were guesses again (4 tests). llama.cpp has a `/tokenize`
  like vLLM's, but it answered a chat with an empty list instead of an error. The
  gateway now asks the endpoint llama.cpp counts chats with, and the counts are exact.
- The last was the test's mistake: llama.cpp answers a request for a model it does
  not have, with the one it has.

Trying what the tests did not cover found one more: llama.cpp ignores vLLM's name for a
thinking budget. Allowed 1,024 tokens of thinking and 1,500 in all, the model thought for
1,498 and gave no answer. With `--reasoning-control llamacpp` it stopped at 1,023 and
answered. That is one prompt at temperature 0; it is a test now.

SGLang has not been tried.

## Full report

- Hardware: 3 cores of an Intel Xeon (AMX) for the model, 1 for the gateway and the client; no GPU
- Model server: vLLM 0.19.1
- Gateway: softmaxx 1.0.0rc1
- Date: 2026-12-27
- Load: 40 requests per run, 8 at a time, 3 round(s); prompts of about 256 shared + 32 own words, up to 48 output tokens

Repeats are exact copies of an earlier prompt in the same run. Cells are medians over the rounds. "Joined" requests are the part of the answered ones that asked for an answer still being generated: they cost the server nothing, but wait for that answer.

| repeats | path | answered by the gateway | joined | req/s | output tok/s | TTFT p50 (ms) | TTFT p99 (ms) | E2E p50 (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0% | direct |  |  | 1.69 | 81 | 933 | 1,620 | 4,626 |
| 0% | gateway | 0% | 0% | 1.68 | 81 | 1,098 | 1,225 | 4,729 |
| 30% | direct |  |  | 1.75 | 84 | 736 | 1,661 | 4,706 |
| 30% | gateway | 30% | 18% | 1.86 | 89 | 582 | 1,569 | 4,226 |
| 60% | direct |  |  | 1.69 | 81 | 807 | 1,628 | 4,650 |
| 60% | gateway | 60% | 30% | 2.45 | 118 | 520 | 987 | 4,292 |

Gateway relative to direct, compared within each round: median (lowest to highest round). Above 1 is better for req/s, below 1 for latency.

| repeats | req/s | TTFT p50 | TTFT p99 | E2E p50 |
| --- | --- | --- | --- | --- |
| 0% | 0.99x (0.91 to 1.19, no clear change) | 1.00x (0.85 to 1.27, no clear change) | 1.05x (0.59 to 1.57, no clear change) | 1.03x (0.83 to 1.05, no clear change) |
| 30% | 1.09x (1.06 to 1.25) | 0.84x (0.54 to 1.24, no clear change) | 0.96x (0.69 to 1.48, no clear change) | 0.93x (0.84 to 0.98) |
| 60% | 1.45x (1.29 to 1.51) | 0.60x (0.47 to 0.78) | 0.61x (0.39 to 0.84) | 0.92x (0.83 to 1.03, no clear change) |

## Run it again

```bash
docker run -d --network host --shm-size 4g -e VLLM_CPU_KVCACHE_SPACE=3 \
  -e VLLM_CPU_OMP_THREADS_BIND=0-2 vllm/vllm-openai-cpu:v0.19.1-x86_64 \
  --model Qwen/Qwen3-0.6B --max-model-len 8192 --max-num-seqs 32 --enforce-eager
taskset -c 3 softmaxx-compare --base-url http://localhost:8000 --ignore-eos --requests 40 \
  --rounds 3 --concurrency 8 --max-tokens 48 --prefix-tokens 256 --unique-tokens 32
```
