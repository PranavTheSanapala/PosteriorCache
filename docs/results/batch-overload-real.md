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
  everybody up while the server reads it. Counting slots cannot fix that.
  `--batch-reserve` goes further: it keeps slots free at all times.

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
$B --rate 1.3 --settle 15 --seconds 40 --setups "no batch,any free slot,a quarter of the slots (default)"
$B --rate 1.3 --settle 15 --seconds 40 --line-words 400 --setups "any free slot,a quarter of the slots (default)"
$B --rate 3.5 --settle 36 --seconds 45 --setups "no batch,no slot of its own,a quarter of the slots (default)"
```

The overload rows were measured just before the new limit went in. It does not touch them: batch
work held one slot there, below the limit of two.
