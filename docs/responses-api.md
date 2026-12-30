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
| `input_file` with `file_data` | a `file` part for a PDF ([or its text](anthropic-api.md#pdfs-for-servers-that-cannot-read-them)), [tagged text](anthropic-api.md#documents) for any UTF-8 file |
| `input_audio` | `input_audio`, see [audio.md](audio.md) |
| images and PDFs in a `function_call_output` | the user message after the `tool` messages, labelled with the call id |
| `function_call`, `function_call_output` items | `tool_calls`, `tool` messages |
| `item_reference` | the item it names, from a [stored response](#stored-conversations) |
| `reasoning` items | `reasoning_content` / `reasoning` ([below](#reasoning)) |
| function `tools`, `tool_choice` | same, nested under `function` |
| `text.format`, `text.verbosity`, `reasoning.effort` | `response_format`, `verbosity`, `reasoning_effort` |
| `max_output_tokens` | `max_completion_tokens` |
| `status: incomplete` | `finish_reason` `length` or `content_filter` |

`stream: true` gives the `response.*` event sequence, for cache hits too. If the
upstream dies mid-stream the client gets `response.failed`, not a truncated
answer marked complete.

## Reasoning

What a reasoning model writes before its answer comes back as a `reasoning`
item ahead of the message or function calls, with the text in `content`
(`reasoning_text`) and streamed as `response.reasoning_text.delta` events.
`output_text` in the SDK is the answer alone, as before.

Reasoning is kept with a stored conversation. A client that resends the history
itself should include the `reasoning` items. When the request has `tools`, the
earlier reasoning goes to the model server with it, which some servers
[require](https://api-docs.deepseek.com/guides/thinking_mode); without tools it
is left out. There is no `summary` and no `encrypted_content`, and items that
hold only those, such as OpenAI's own, are accepted and dropped.

`reasoning.effort` is sent as `reasoning_effort`. DeepSeek turns reasoning off
with a field of its own; `--reasoning-control deepseek` uses it for effort
`none` ([table](anthropic-api.md#how-much-the-model-reasons)).

## Stored conversations

Finished responses are kept so that `previous_response_id` can continue them,
`item_reference` can point at their items (the Vercel AI SDK does this after a tool
call) and `GET` / `DELETE /v1/responses/{id}` work. The semantics follow
[OpenAI's](https://developers.openai.com/api/docs/guides/conversation-state?api-mode=responses):

* kept for 30 days by default (`--response-store-days`), unless `store: false`,
* `instructions` apply to one response and are not inherited,
* the whole conversation is sent upstream, and counted as input, on every turn.

Every reply gets its own id, cache hits included, so two clients that got the
same cached answer can continue it independently. A response is visible only to
the tenant whose key created it; to others it is a 404.

The store holds `--response-store-size` responses (default 10,000, least
recently used out first, `0` to keep none). It is not shared between gateway
instances: use sticky routing, or `store: false` and resend the history.

### Across restarts

With `--cache-snapshot PATH` the conversations are saved to `PATH.responses`
with the caches (every `--snapshot-interval` seconds and on shutdown) and
restored at startup, so a `previous_response_id` handed out before a deploy
still works after it. Age counts from creation, so a restart does not extend
the 30 days. Without `--cache-snapshot` the store is memory only.

* Each message is written once and later turns refer to it, so long
  conversations do not cost more than short ones. A full default store (10,000
  responses, about 210 words per turn), `python benchmarks/response_store_snapshot.py`:

  | Turns per conversation | Snapshot | If every response carried its history | Save | Load |
  | ---: | ---: | ---: | ---: | ---: |
  | 1 | 30.6 MB | 29.7 MB | 0.22 s | 0.25 s |
  | 5 | 30.6 MB | 55.8 MB | 0.22 s | 0.23 s |
  | 20 | 30.6 MB | 153.8 MB | 0.23 s | 0.26 s |
  | 50 | 30.6 MB | 349.9 MB | 0.27 s | 0.23 s |

* Periodic saves are written on a worker thread, so open streams keep flowing
  ([results](results/snapshot-pause.md)).
* A crash loses the responses made since the last save, but never brings a
  deleted one back: `DELETE` is noted in the file at once. The deleted text
  itself leaves the file at the next save.
* The file holds users' conversations in plain text and is readable by the
  gateway's user only (mode 0600). Without an `--api-keys` table, tenants are
  identified by their raw key, which is then in the file too.

`/stats` reports `responses.stored` and `snapshot.responses_restored`; `/metrics` counts requests as
`softmaxx_api_requests_total{api="responses"}`.

## Limits

Refused with a 400 naming the field, not silently dropped: hosted tools (web
search, file search, code interpreter, MCP), `background`, `conversation`,
`prompt` templates, and `input_file` with a `file_url` or
`file_id`, or with `file_data` that is neither a PDF nor UTF-8 text (Word
files, spreadsheets).
`/v1/responses/{id}/input_items` is not served.

In a [batch](results/batch-api.md) (`/v1/batches` with `endpoint:
/v1/responses`) `store` defaults to false, unlike OpenAI's API: the store holds a
limited number of answers, and a long batch would push out the conversations of
live clients. Set `store: true` on a line to continue from its answer later.
