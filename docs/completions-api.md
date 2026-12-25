# Completions API (`/v1/completions`)

The older OpenAI API takes a raw `prompt` instead of `messages`. Code editors
use it to fill in the middle of a file (`suffix`), base models need it, and
evaluation tools use `echo` with `logprobs` to score given answers.

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8080/v1", api_key="sk-team-a")
reply = client.completions.create(model="my-model", prompt="def add(a, b):", max_tokens=32, temperature=0)
print(reply.choices[0].text)
```

The model server must serve `/v1/completions` itself. The gateway never turns
the prompt into a chat message, because the server's chat template would change
the answer. Options such as `suffix`, `echo`, `best_of` or a server's own are
passed on as they are; whether they work depends on the server and the model
(vLLM, for example, supports `suffix` only for some models).

## What the gateway adds

- **Exact cache**, for `temperature: 0` as with chat. Plain and streamed
  requests share an entry. A raw prompt never shares one with a chat.
- **Lists of prompts** are served one by one, up to 64 at a time (fewer with a
  lower `--max-concurrency`). Prompts seen before are cache hits even if the
  rest of the list is new. The reply then says `X-PosteriorCache: partial`, and
  `usage` sums what was billed and saved. A list counts as one request for
  `--tenant-rps`.
- Coalescing, scheduling, routing, failover, tenant budgets, the spend ledger and
  the [Batch API](results/batch-api.md) (`"endpoint": "/v1/completions"`) work as
  for chat.
- **Errors** are the model server's own ([errors](errors.md)).

## Limits

- The semantic cache is not used: two nearly identical pieces of code can need
  different completions.
- A streamed request takes one prompt. Several are a 400.
- If one prompt of a list fails, the whole request gets that error. The answers
  to the others are billed and, at `temperature: 0`, cached for a retry.
- With `echo`, the model cascade's confidence check also counts the prompt's
  tokens. Name a model directly for scoring runs.
- `/v1/chat/completions/quote` prices chat requests only.

Tested with the OpenAI SDK against a stand-in model server, not yet against a real
vLLM or SGLang server.
