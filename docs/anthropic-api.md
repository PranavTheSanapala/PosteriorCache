# Anthropic Messages API (`/v1/messages`)

The gateway speaks both client wire formats. Point an Anthropic SDK at it and
the same caches, scheduler, tenants, router and model cascade apply as for
OpenAI clients, whatever the upstream serves (vLLM, SGLang, any
OpenAI-compatible server):

```python
import anthropic

client = anthropic.Anthropic(base_url="http://localhost:8080", api_key="sk-team-a")
msg = client.messages.create(
    model="my-model", max_tokens=256,
    messages=[{"role": "user", "content": "Summarise our refund policy."}],
)
```

## How it works

`POST /v1/messages` translates the request into a chat completion
(`gateway/anthropic.py`), runs it through the chat route unchanged and
translates the answer back. Because the cache key is computed on the
translated body, **both APIs share one cache**: a prompt answered for an
OpenAI client is a hit for an Anthropic client asking the same thing, and
vice versa (covered by `tests/test_gateway_anthropic.py`).

| Messages | Chat completions |
| --- | --- |
| `system` (string or text blocks) | leading `system` message |
| text / image blocks (base64 or url) | text / `image_url` parts |
| assistant `tool_use` blocks | `tool_calls` |
| `thinking` blocks | `reasoning_content` / `reasoning` ([below](#thinking)) |
| user `tool_result` blocks | `tool` messages (before the user's text) |
| `tools[].input_schema`, `tool_choice` auto/any/none/tool | function tools, `auto`/`required`/`none`/named |
| `stop_sequences`, `metadata.user_id` | `stop`, `user` |
| `x-api-key` header | `Authorization: Bearer` (tenant keys work unchanged) |
| `stop_reason` end_turn / max_tokens / tool_use | `finish_reason` stop / length / tool_calls |
| `usage.cache_read_input_tokens` | `prompt_tokens_details.cached_tokens` |

`stream: true` returns the Messages event sequence (`message_start`, `ping`,
`content_block_start/delta/stop` with `text_delta`, `thinking_delta`,
`signature_delta` or `input_json_delta`,
`message_delta` with stop reason and usage, `message_stop`). Cache hits are
replayed as events too. Gateway headers (`X-PosteriorCache`, `Age`,
`Retry-After`) pass through, and errors use Anthropic's shape
(`{"type": "error", "error": {"type": "rate_limit_error", ...}}`, with load
shedding reported as `overloaded_error`).

`/stats` reports `gateway.requests_by_api` and `/metrics` exports
`posteriorcache_api_requests_total{api="openai"|"anthropic"|"responses"}`.

## Thinking

What a reasoning model writes before its answer comes back as a `thinking`
block ahead of the text, streamed as `thinking_delta` events. The request's
`thinking` setting decides what the client sees:

| `thinking` | reply |
| --- | --- |
| not set, `enabled`, `adaptive`, `between_tools` | `thinking` blocks with the text |
| any of these with `display: "omitted"` | `thinking` blocks with empty text |
| `{"type": "disabled"}` | no `thinking` blocks |

Code that reads `content[0].text` should look for the `text` block instead, or
set `disabled`. The setting is not part of the cache key: one cached answer
serves clients that want the reasoning and clients that do not.

In a tool loop, send the assistant's blocks back unchanged, as with Anthropic's
own API. With `tools` in the request, their reasoning goes to the model server
under both names in use: DeepSeek
[refuses the request without it](https://api-docs.deepseek.com/guides/thinking_mode),
and vLLM uses it for interleaved thinking. Without tools it is left out, so
clients that keep the blocks and clients that drop them share cached answers.
The `signature` proves nothing here. With `display: "omitted"` it carries the
reasoning in base64, readable by the client, so that the loop still works.

## Counting tokens, with a cost preview

`POST /v1/messages/count_tokens` (`client.messages.count_tokens(...)` in the
SDK) returns `{"input_tokens": n}` for a Messages request: system prompt,
turns and tool schemas, counted with the same estimator the gateway uses for
usage (`prompt_tokens`, about 4 characters per token), so it matches the
`usage.input_tokens` the request later reports. It never calls the backend.

The reply also carries `X-PosteriorCache-Preview`:

| value    | meaning                                                            |
|----------|--------------------------------------------------------------------|
| `hit`    | the same body sent to `/v1/messages` now is served from cache (free); `Age` is set |
| `miss`   | it would reach the backend                                         |
| `bypass` | not cacheable (`temperature` > 0, `Cache-Control: no-cache`, ...)  |

Send the full body, `max_tokens` included, for an exact preview: it is part of
the cache key. A preview is read-only (`ResponseCache.peek`), so it never
counts as a hit or as reuse evidence for posterior admission. A client can use
it to budget a batch before sending, or to route uncached work elsewhere.
Tenant API keys apply as on `/v1/messages`. `/stats` reports
`gateway.count_tokens_previews` and `/metrics` exports
`posteriorcache_count_tokens_total{preview=...}`.

## Limits

* `top_k` has no chat-completions equivalent and is dropped.
* A stop caused by one of `stop_sequences` is reported as `end_turn` with
  `stop_sequence: null`: the chat API does not say which sequence fired.
* `thinking` only changes what is shown. It does not turn the model's reasoning
  on or off, and `budget_tokens` is not enforced. Hidden reasoning is still
  generated and billed.
* `redacted_thinking` blocks, and blocks from Anthropic's API whose text was
  omitted, cannot be read here and are dropped.
* Token counts are estimates (about 4 characters per token), not the target
  model's tokenizer; images are not counted.
* The Message Batches API is not translated (use the OpenAI-style
  `/v1/batches`).
