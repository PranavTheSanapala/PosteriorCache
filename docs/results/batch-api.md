# OpenAI Batch API: offline jobs that never touch the chat SLO

`python benchmarks/batch_api.py` (~12 s, virtual time). The whole gateway app
runs in-process (FastAPI over httpx's ASGI transport) in front of a
`MockBackend` timed by the cost model; the deadline scheduler allows 8
upstream calls at once. Chat arrives Poisson with 64-token answers and a 2 s
SLO for 180 s. At t=0 an eval job starts: 600 requests of 256 tokens over
400 distinct prompts (re-runs repeat prompts).

- **client loop**: a script keeps 16 job requests in flight as ordinary
  gateway calls and retries 429s after 250 ms.
- **Batch API**: the same lines uploaded as JSONL (`POST /v1/files`) and run
  with `POST /v1/batches`; each line is replayed through the gateway as
  `X-Softmaxx-Priority: batch`, 16 at a time, with `r` slots that batch
  work may never take.

| chat req/s | setup | chat in SLO | chat p50 (ms) | chat p99 (ms) | job lines ok | job done (s) | backend calls |
|---|---|---|---|---|---|---|---|
| 6 | chat only | 100.0% | 525 | 588 | - | - | 1126 |
| 6 | client loop | 46.6% | 2048 | inf | 600 | 149 | 1271 |
| 6 | Batch API r=2 | 100.0% | 546 | 1392 | 600 | 199 | 1526 |
| 6 | Batch API r=4 | 100.0% | 525 | 880 | 600 | 274 | 1526 |
| 10 | chat only | 100.0% | 525 | 868 | - | - | 1820 |
| 10 | client loop | 26.3% | 2365 | inf | 600 | 170 | 1510 |
| 10 | Batch API r=2 | 100.0% | 684 | 1471 | 600 | 251 | 2220 |
| 10 | Batch API r=4 | 100.0% | 525 | 1115 | 600 | 326 | 2220 |

(`inf` p99: more than 1% of chat turns were shed with 429.)

- A client-side loop is the default way teams run evals against an endpoint,
  and it is the worst case for chat: job calls hold slots for 2 s each and
  chat in SLO drops to 47% at 6 req/s and 26% at 10 req/s.
- Through the Batch API the same job finishes every line and chat stays at
  100% in SLO, with p50 unchanged at 6 req/s. The price is time, not
  correctness: the job takes 199 to 326 s instead of 149 to 170 s, well
  inside OpenAI's 24 h completion window that clients already plan for.
- `batch_reserve` is the dial: r=2 finishes the job 27% sooner than r=4
  (199 vs 274 s at 6 req/s) for a chat p99 of 1.4 s instead of 0.9 s.
- Repeated prompts are free: the 600 lines cost 400 backend calls (the
  extra 400 calls over chat-only), because batch lines go through the same
  response cache and coalescing as live traffic.
- Lines shed with 429 (`--max-batch-queue`) wait out `Retry-After` and
  retry inside the gateway, so the client never sees overload; the batch
  file is the queue.

## Using it

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8080/v1", api_key="k1")
f = client.files.create(file=open("evals.jsonl", "rb"), purpose="batch")
batch = client.batches.create(
    input_file_id=f.id, endpoint="/v1/chat/completions", completion_window="24h"
)
# ... later
batch = client.batches.retrieve(batch.id)
print(client.files.content(batch.output_file_id).text)
```

A batch may hold lines for `/v1/chat/completions`, `/v1/completions`, `/v1/responses`,
`/v1/embeddings`, `/v1/rerank` or `/v1/score`, one kind per file. Lines for the
last three use the caches per input and per pair, so indexing a corpus from a
batch file only computes the chunks that changed.

Supported: `POST/GET/DELETE /v1/files` (and `GET /v1/files` to list them), `GET /v1/files/{id}/content`,
`POST /v1/batches`, `GET /v1/batches[/{id}]`, `POST /v1/batches/{id}/cancel`,
plus `GET /v1/models`. With API keys, files and batches are private to their
tenant and batch lines count against that tenant's budget. State is in memory
unless `--batch-state-dir` makes it durable ([restarts](batch-restart.md)). `--batch-concurrency N` sets lines in flight (0 turns the
API off); `--batch-reserve` sets the slots chat keeps, `--batch-beside-chat` and `--batch-chat-tokens` how many slots and prompt tokens
batches may take [while people chat](batch-overload-real.md), and `--batch-min-slots`
what batches get [while the gateway is overloaded](batch-overload.md).

### How long files are kept

Uploaded files and batch results are deleted 30 days after they were made, as
OpenAI does for batch files. `--batch-file-days N` changes that; 0 keeps them
until a client deletes them.

- A client can ask for less with `expires_after` on the upload or
  `output_expires_after` on the batch (1 hour to 30 days, `anchor` must be
  `created_at`). A longer time than `--batch-file-days` is cut to it; `expires_at`
  in the reply is what counts.
- A batch that is still running keeps its input, also over a restart.
- A batch stays listed until 90 days after it ended, without its files.
- Expired files are gone for clients at once and deleted from disk within 10
  minutes. `/metrics` has `softmaxx_batch_files`,
  `softmaxx_batch_file_bytes` and `softmaxx_batch_files_expired_total`.

### How much one tenant can use

So that one tenant cannot fill the disk or the queue for all the others:

| Flag | Default | Past it |
|---|---|---|
| `--batch-storage-mb` | 10,240 MB of files, results included | uploads and new batches get a 413, `storage_limit_exceeded` |
| `--batch-max-open` | 100 batches that have not ended | new batches get a 429, `too_many_open_batches` |

0 lifts a limit. Both count OpenAI and Anthropic batches together.

- Results are always written, even if they take the tenant past its storage: the
  model has already been paid. It then has to delete files, or ended message
  batches, before it can upload again.
- Without `--batch-state-dir` the files are in memory. 10 GB is then too much for most
  machines, so set a lower limit.
- The limits are per tenant only with `--api-keys`. A gateway that lets clients name their
  tenant in a header lets them invent a new one, and one without tenants has one
  limit for everybody.
- A single upload is limited by `--max-body-mb`.
