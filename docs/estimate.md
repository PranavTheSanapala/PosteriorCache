# What would the gateway save you?

```bash
softmaxx-estimate requests.jsonl --model-prices gpt-4o=2.5/10,gpt-4o-mini=0.15/0.6
```

This replays requests you have already logged through the gateway's own cache code, by the
log's clock, and reports how many would have been answered without the model. It calls no
model and no server, so nothing leaves the machine. The output, here for made-up
support-bot traffic:

```
400 chat requests replayed, 2025-12-29 06:33 to 2025-12-29 16:43 UTC

                                      as sent  at temperature 0
answered without the model          31 (7.8%)       155 (38.8%)
  repeated, from the cache                 31               155
  joined a call still running               0                 0
tokens saved                     3,255 (7.8%)    16,275 (38.8%)
cost saved, of $0.2970         $0.0230 (7.8%)   $0.1151 (38.7%)
```

Below it stands what the numbers rest on: how many requests could not be cached and why,
how long answers were kept, which token counts were guessed.

**Why two columns.** The gateway only caches requests that ask for `temperature` 0. Many
applications never set it, so on their logs the first column is close to nothing. The
second shows the same log as if every request had asked for 0. If that is close to
nothing too, your users do not repeat themselves and the response cache is not for you.

## Logs it reads

One JSON object per line; `.gz` files, several files and `-` for stdin work too.

| Log | What a line looks like |
|---|---|
| Plain requests | `{"model": ..., "messages": [...], "temperature": 0}` |
| Request in a record | `{"request": {...}, "response": {...}, "timestamp": ..., "latency_ms": ...}` |
| OpenAI batch input | `{"custom_id": ..., "body": {...}}` |
| LiteLLM | its [standard logging payload](https://docs.litellm.ai/docs/proxy/logging_spec) |
| Helicone | rows with `request_body`, `response_body`, `request_created_at` |

The LiteLLM and Helicone readers follow their published field names and have not been
run on an export from a live installation yet.

Failed calls, embeddings and prompts that the logger blanked out are skipped and counted.
Token counts, costs, times and latencies are used if the log has them. With no times,
requests are taken in file order and no answer expires, which flatters the result.

No log yet? This records one from the OpenAI Python client (calls without streaming):

```python
import json, time

def logged(client, path="requests.jsonl"):
    create = client.chat.completions.create

    def wrapper(**request):
        start = time.time()
        response = create(**request)
        record = {"timestamp": start, "latency_ms": (time.time() - start) * 1000,
                  "request": request, "response": response.model_dump()}
        with open(path, "a") as f:
            f.write(json.dumps(record) + "\n")
        return response

    client.chat.completions.create = wrapper
    return client
```

The file then holds your users' prompts, so treat it like any other customer data.

## Options

`--ttl`, `--max-entries`, `--admission-threshold` and `--semantic-threshold` mean what they
mean on `softmaxx-gateway`, with the same defaults, so you can try settings before you
deploy them. `--json` prints the numbers for a script.

Be careful with `--semantic-threshold`: it matches questions by spelling, and two order
numbers look alike. A high number there is a reason to
[check the answers](results/semantic-real.md), not a saving. The comparison by meaning
(`--semantic-embeddings`) needs an embedding server and is not part of the estimate.

Not included either: savings from routing, provider discounts for cached prompts, and
rate limits.

## Is the estimate right?

`python benchmarks/estimate_check.py` records a log of 600 requests sent straight to a
mock model, estimates from it, then sends the same traffic at the same moments through a
running gateway:

| gateway | | hit | coalesced | miss | bypass | tokens saved |
|---|---|---:|---:|---:|---:|---:|
| defaults | estimated | 308 | 24 | 147 | 121 | 33,965 |
| defaults | served | 307 | 25 | 147 | 121 | 33,965 |
| ttl 1 s | estimated | 186 | 99 | 194 | 121 | 29,143 |
| ttl 1 s | served | 185 | 100 | 194 | 121 | 29,143 |
| 5 entries | estimated | 97 | 155 | 227 | 121 | 25,755 |
| 5 entries | served | 97 | 155 | 227 | 121 | 25,755 |

The tokens saved agree exactly. In two rows one request moves between "hit" and
"coalesced": it arrived as the first call was ending, and either way it is free. This checks the replay, not your traffic: the model
is a mock and the questions are made up.
