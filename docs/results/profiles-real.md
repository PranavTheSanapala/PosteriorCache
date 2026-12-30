# Batch jobs and the timeout, on a real model

Which defaults deserve to change, measured in front of Qwen3-0.6B on vLLM 0.19.1 on
Dec 30, 2026. The model ran on three CPU cores, so **the ratios are the result, not the
speeds**.

## How many lines of a batch to keep in flight

One Batch API job of 128 lines, 24 output tokens each:

| lines in flight | job done (s) | output tok/s | lowest to highest round | failed lines |
| --- | --- | --- | --- | --- |
| 16 (default) | 17 | 183 | 182 to 187 | 0 |
| 64 | 10 | 307 | 302 to 314 | 0 |
| 128 (`--profile batch`) | 9 | 350 | 350 to 350 | 0 |

Medians of three rounds. A model server computes its running requests together, and 16
do not fill it: 128 are **1.9 times as fast**. Going from 64 to 128 added 14%.

The default stays at 16. Behind the same server, a job that fills it slows down everyone
who is chatting ([batch jobs next to live chat](batch-api.md)). `--profile batch` is for
a gateway that only runs offline jobs.

## What the timeout did to long answers

The same job with 400 output tokens a line and 128 lines in flight, one run each:

| `--upstream-timeout` | job done (s) | lines answered | lines lost |
| --- | --- | --- | --- |
| 120 (the old default) | 120 | 72 | **56** |
| 3600 (`--profile batch`) | 142 | 128 | 0 |

A plain reply is silent until it is complete, so the limit counts the whole answer and
any wait inside the model server. The server was never stuck. It was 22 seconds from
finishing when the gateway gave up on 56 lines, and about 38% of the tokens it had
generated were thrown away. A lost line comes back as a failed line, not as a retry.

A chat client that does not stream meets the same limit. OpenAI's Python client
[waits 10 minutes](https://github.com/openai/openai-python#timeouts), so a gateway that
stops at 2 turns answers the client was still waiting for into errors. The default is
now 600 seconds. The price: a server that accepts requests and then hangs is noticed
later. One that refuses connections still fails over at once. In a cascade the small
model still gets at most 120 seconds, so that the large one has time to answer.

## No profile for chat or for RAG

- **Chat**: the candidates were hedging and `--orphan-policy posterior`. Hedging only
  covers calls that are not streamed, and the orphan policy only matters at temperature
  0. Most chat is neither, so such a profile would change nothing for it. This is read
  from the code, not measured.
- **RAG**: `cache_aware` routing [helps on real servers](routing-real.md), but it needs
  several of them, and it is one flag.

## Limits

- One small model on a CPU. A GPU server usually fits more requests at once, so 16 should
  leave more of it idle, but that is not measured.
- 128 lines at 128 in flight is one burst. A long job refills each place as it frees up.
- With 400 tokens a line, 128 lines did not fit in this server's cache memory (37,376
  tokens). It ran 97 and queued the rest, and still finished sooner than 16 at a time
  would at the speed above.

## Run it again

```bash
docker run -d --network host --shm-size 4g -e VLLM_CPU_KVCACHE_SPACE=4 \
  -e VLLM_CPU_OMP_THREADS_BIND=0-2 vllm/vllm-openai-cpu:v0.19.1-x86_64 \
  --model Qwen/Qwen3-0.6B --served-model-name Qwen3-0.6B --max-model-len 4096 \
  --max-num-seqs 128 --enforce-eager
taskset -c 3 python benchmarks/batch_real.py http://localhost:8000 --model Qwen3-0.6B --concurrency 16,64,128
for t in 120 3600; do
  taskset -c 3 python benchmarks/batch_real.py http://localhost:8000 --model Qwen3-0.6B \
    --concurrency 128 --tokens 400 --rounds 1 --timeout $t
done
```
