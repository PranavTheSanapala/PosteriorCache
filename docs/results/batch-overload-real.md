# What a batch costs the people who chat, on a real model

Batch requests only start when no chat request waits, so they were meant to cost chat next to
nothing. The [simulation](batch-overload.md) agreed, but there a batch line does not slow down the
answers beside it. On a real server it does, because all running requests share the processor.

**Measured** on Jan 1, 2027: Qwen3-0.6B (8 bit) on llama.cpp, three CPU cores, 8 slots, in front of
it a real gateway with `--max-concurrency 8 --slo-ms 4000`. Streamed chat (16 tokens) arrives at
random while one Batch API job (64 tokens a line) runs behind it. Three rounds each, pooled.
Small and slow hardware, so **the ratios are the result, not the speeds**.

## At half load

1.3 chat requests a second, about half of what this server can do. 165 requests a row.

| Batch lines | Batch work may take | Chat served | by round | First token, median / p95 | Time per token, median | Batch lines a minute |
|---|---|---:|---:|---:|---:|---:|
| none | | 100.0% | 100%, 100%, 100% | 0.36 / 1.15 s | 65 ms | 0 |
| short (30 words) | any free slot (before) | 98.8% | 100%, 100%, 96% | 2.67 / 4.52 s | 130 ms | 23 |
| short (30 words) | **a quarter of the slots (now)** | 100.0% | 100%, 100%, 100% | 0.76 / 2.83 s | 152 ms | 12 |
| long (400 words) | any free slot (before) | 58.2% | 51%, 56%, 67% | 4.47 / 11.42 s | 183 ms | 11 |
| long (400 words) | **a quarter of the slots (now)** | 90.9% | 80%, 98%, 95% | 2.77 / 5.16 s | 194 ms | 6 |

- **A batch was far from free.** It took every free slot, so the next chat request had to wait for
  a line to end: 7 times as long for the first token. With documents to read, a gateway that
  could serve all its chat refused 42% of it.
- **Now batch work takes at most a quarter of the slots while people chat**, or have in the last
  30 seconds. When nobody does, it fills the gateway as before.
- **The price is half of the batch's speed while somebody chats.** `--batch-beside-chat N` sets the
  share, and the value of `--max-concurrency` brings the old behaviour back.
- **Chat still feels the batch.** Words come at about half the speed, and one long prompt can hold
  everybody up while the server reads it. Counting slots cannot fix that, so the
  [next section](#long-documents) counts prompt tokens too.
  `--batch-reserve` goes further: it keeps slots free at all times.

## Long documents

**Measured** on Jan 2, 2027 with the same setup on a faster machine, so compare rows within this
section only. Every batch line now carries a document
of 1,500 words, which this server needs about 6 seconds to read. 1.3 chat requests a second,
177 a row.

| Batch work may take | Chat served | by round | First token, median / p95 | Time per token, median | Batch lines a minute |
|---|---:|---:|---:|---:|---:|
| no batch | 100.0% | 100%, 100%, 100% | 0.20 / 0.48 s | 35 ms | 0 |
| a quarter of the slots (before) | 70.1% | 69%, 71%, 69% | 3.23 / 9.44 s | 167 ms | 5 |
| **also at most 2,048 prompt tokens together (now)** | 84.2% | 83%, 88%, 81% | 1.97 / 7.50 s | 134 ms | 4 |
| the same, and the server reads in steps of 128 tokens | 91.0% | 92%, 90%, 92% | 1.92 / 6.79 s | 142 ms | 4 |

- **Two documents at once are worse than one after the other**: chat waits until the server has read
  both. So while people chat, a second batch request only starts if the prompts of all running ones
  stay within 2,048 tokens together. One may always run, so no document is too long to be served.
- **It halves the chat that is refused, from 30% to 16%**, for a quarter of the batch's speed.
- **It does not close the gap.** One document still holds everybody up, and the gateway could only
  prevent that by not running it beside chat at all. The model server can help by reading in smaller
  steps: `-b 128 -ub 128` on llama.cpp. We expect the same of a smaller `--max-num-batched-tokens`
  on vLLM but have not tried it.
- **2,048 is a choice, not an optimum.** It is what llama.cpp reads in one step by default, and vLLM
  on GPUs below 70 GB ([source](https://github.com/vllm-project/vllm/blob/v0.19.1/vllm/engine/arg_utils.py#L2053)).
  On larger ones vLLM reads 8,192, so a higher limit may do there. Not measured.
- On a slow server try less. Two prompts of 400 words fit under the limit. One at a time
  (`--batch-beside-chat 1`) cut the median first token from 0.85 to 0.50 s and the p95 from 3.77
  to 1.96 s, for 9 instead of 13 lines a minute. All chat was served either way.
- The gateway estimates a prompt's length from its text. Only chat and completion requests are
  counted, not embeddings. `/stats` shows the sum as `active_batch_tokens`.

## Overloaded

3.5 chat requests a second, about 1.3 times what the server can do. 462 requests a row, short
batch lines, measured from 36 seconds on, when lines have waited their 30.

| Batch work has | Chat served | by round | First token, median / p95 | Batch lines a minute |
|---|---:|---:|---:|---:|
| no batch | 76.4% | 77%, 66%, 86% | 4.16 / 5.13 s | 0 |
| no slot of its own (`--batch-min-slots 0`) | 74.9% | 72%, 73%, 79% | 4.25 / 5.21 s | 0 |
| **1 slot after 30 s (default)** | 61.3% | 57%, 72%, 55% | 4.58 / 5.59 s | 4 |

- Without a slot of its own the batch got nothing done, as simulated.
- **The one slot cost chat about 14 points, not the 4.7 of the simulation.** That had 16 slots, so
  one was a sixteenth of them and here it is an eighth. The rest may be the slowdown, but rounds of
  the same setup differ by up to 20 points, so we cannot say how much.
- The default stays: a batch that never ends is worse for most, and it can be switched off. On a
  gateway with 8 to 15 slots that is often overloaded, consider `--batch-min-slots 0`.

## Limits

- One small model on a CPU. A GPU reads prompts much faster, so long ones should hold up
  chat less there. Not measured.
- A quarter is a choice, not an optimum: we tried no other share in these three rounds.

## Run it again

```bash
docker run -d --network host --cpuset-cpus 0-2 -v "$PWD/models:/models:ro" \
  --entrypoint /app/llama-server docker/model-runner:v1.2.11 \
  -m /models/qwen3.gguf --alias Qwen3-0.6B --jinja -c 16384 -np 8 -t 3 --port 8000
B="taskset -c 3 python benchmarks/batch_overload_real.py http://localhost:8000 --model Qwen3-0.6B
   --slots 8 --chat-tokens 16 --line-tokens 64 --slo-ms 4000 --rounds 3"
$B --rate 1.3 --settle 15 --seconds 40 --setups "no batch,any free slot,and 2048 prompt tokens (default)"
$B --rate 1.3 --settle 15 --seconds 40 --line-words 400 --setups "any free slot,and 2048 prompt tokens (default)"
$B --rate 3.5 --settle 36 --seconds 45 --setups "no batch,no slot of its own,and 2048 prompt tokens (default)"
```

For the long documents, start the server with `-c 32768` and, for the last row, `-b 128 -ub 128`:

```bash
$B --rate 1.3 --settle 15 --seconds 45 --line-words 1500 \
  --setups "no batch,a quarter of the slots,and 2048 prompt tokens (default)"
```

The half-load and overload tables were measured before prompts were counted; none of their prompts
is long enough for it to matter. The overload rows were measured just before the limit on slots
went in. It does not touch them: batch work held one slot there, below the limit of two.
