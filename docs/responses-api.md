# OpenAI Responses API (`/v1/responses`)

Clients on the newer OpenAI API work against any chat-completions upstream
(vLLM, SGLang, ...), with the gateway's caches, scheduler, tenants, router and
cascade applied:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8080/v1", api_key="sk-team-a")
first = client.responses.create(model="my-model", input="Summarise our refund policy.", temperature=0)
more = client.responses.create(model="my-model", input="And for gift cards?",
                               previous_response_id=first.id, temperature=0)
```

## How it works

The request is translated to a chat completion (`gateway/responses.py`), served
by the chat route and translated back. The cache key is computed on the
translated body, so Responses, chat and Anthropic clients asking the same thing
share one cached answer. As for chat, only `temperature: 0` requests are cached;
the default temperature is 1.

| Responses | Chat completions |
| --- | --- |
| `instructions` | leading `system` message |
| `input` string or items, `developer` role | `messages`, `system` role |
| `input_text` / `input_image` (URL or data URL) | text / `image_url` |
| `function_call`, `function_call_output` items | `tool_calls`, `tool` messages |
| function `tools`, `tool_choice` | same, nested under `function` |
| `text.format`, `text.verbosity`, `reasoning.effort` | `response_format`, `verbosity`, `reasoning_effort` |
| `max_output_tokens` | `max_completion_tokens` |
| `status: incomplete` | `finish_reason` `length` or `content_filter` |

`stream: true` gives the `response.*` event sequence, for cache hits too. If the
upstream dies mid-stream the client gets `response.failed`, not a truncated
answer marked complete.

## Stored conversations

Finished responses are kept so that `previous_response_id` can continue them and
`GET` / `DELETE /v1/responses/{id}` work. The semantics follow
[OpenAI's](https://developers.openai.com/api/docs/guides/conversation-state?api-mode=responses):

* kept for 30 days by default (`--response-store-days`), unless `store: false`,
* `instructions` apply to one response and are not inherited,
* the whole conversation is sent upstream, and counted as input, on every turn.

Every reply gets its own id, cache hits included, so two clients that got the
same cached answer can continue it independently. A response is visible only to
the tenant whose key created it; to others it is a 404.

The store is in memory (`--response-store-size`, default 10,000, least recently
used out first, `0` to keep none). It does not survive a restart and is not
shared between gateway instances: use sticky routing, or `store: false` and
resend the history.

`/stats` reports `responses.stored`; `/metrics` counts requests as
`posteriorcache_api_requests_total{api="responses"}`.

## Limits

Refused with a 400 naming the field, not silently dropped: hosted tools (web
search, file search, code interpreter, MCP), `background`, `conversation`,
`prompt` templates, `input_file` and `item_reference`. Earlier `reasoning` items
are accepted and dropped, since chat completions has nowhere to put them.
`/v1/responses/{id}/input_items` is not served, and `/v1/batches` takes chat
completion lines only.
