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
| `document` and `search_result` blocks | tagged text, or a `file` part for a PDF ([below](#documents)) |
| assistant `tool_use` blocks | `tool_calls` |
| `thinking` blocks | `reasoning_content` / `reasoning` ([below](#thinking)) |
| user `tool_result` blocks | `tool` messages (before the user's text) |
| images and PDFs in a `tool_result` | the user message after the `tool` messages, labelled with the call id (chat tool messages hold only text) |
| `tools[].input_schema`, `tool_choice` auto/any/none/tool | function tools, `auto`/`required`/`none`/named |
| `tools[].strict` | `strict` on the function |
| `output_config.format` | `response_format` ([below](#structured-outputs)) |
| `stop_sequences`, `metadata.user_id` | `stop`, `user` |
| `x-api-key` header | `Authorization: Bearer` (tenant keys work unchanged) |
| `stop_reason` end_turn / max_tokens / tool_use | `finish_reason` stop / length / tool_calls |
| `usage.cache_read_input_tokens` | `prompt_tokens_details.cached_tokens` |

`stream: true` returns the Messages event sequence (`message_start`, `ping`,
`content_block_start/delta/stop` with `text_delta`, `thinking_delta`,
`signature_delta` or `input_json_delta`,
`message_delta` with stop reason and usage, `message_stop`). Cache hits are
replayed as events too. Gateway headers (`X-Softmaxx`, `Age`,
`Retry-After`) pass through, and errors use Anthropic's shape
(`{"type": "error", "error": {"type": "rate_limit_error", ...}}`, with load
shedding reported as `overloaded_error`).

`/stats` reports `gateway.requests_by_api` and `/metrics` exports
`softmaxx_api_requests_total{api="openai"|"anthropic"|"responses"}`.

## Documents

A `document` block of plain text, or of text and image blocks, goes into the
prompt in the tags Anthropic recommends for long documents, so it works on any
model server:

```
<document>
<source>the block's title</source>
<context>the block's context</context>
<document_content>
...
</document_content>
</document>
```

`search_result` blocks are written the same way. A base64 PDF is sent on as the
chat API's `file` part. The gateway does not read it, so the model server must
be able to (OpenAI's can); one that cannot answers with its own error, unless
the gateway [sends the text instead](#pdfs-for-servers-that-cannot-read-them).
Tools may return documents too.

* PDFs given as a URL or a file id are refused with a 400: the chat API takes
  neither a URL nor another service's id.
* `citations` is ignored. The answer comes back without them.
* The [semantic cache](results/verified-semantic-cache.md) compares only the
  question. The documents must be the same to the letter.

### PDFs for servers that cannot read them

With `--read-pdfs` the gateway sends a PDF's text, in the tags above, in place of
the file. It does so on every chat API, `/v1/chat/completions` and
`/v1/responses` included, and needs `pip install pypdfium2` (the `pdf` extra;
the Docker image has it).

* Pages are marked `[page 1]`, `[page 2]`, so a question can name one.
* **Only text is sent.** Pictures, charts and table layout are lost, and a page
  without text is marked `[page 3: no text]`. Leave the flag off if the model
  server reads PDFs itself.
* A PDF with no text at all (a scan), a damaged or password-protected one, or
  one that takes longer than `--pdf-timeout` (20 s) is a 400 that names the file,
  with the code `unreadable_pdf` on the OpenAI APIs.
* Each PDF is read once, in a process of its own with a time limit, a memory
  limit (1 GB, on Linux) and none of the gateway's API keys, so a file
  that crashes the reader ends only that process. Its text is kept in memory for the next question.
  With `--cache-scope tenant` tenants do not share it.
* `count_tokens`, quotes and all caches see the text. `/stats` (`pdfs`) and
  `softmaxx_pdfs_total` count what was read, reused and refused.

Time added to a request, for generated PDFs with 50 lines of text a page, on the
4-core development container:

| pages | first time | again |
| --- | --- | --- |
| 1 | 79 ms | under 0.1 ms |
| 10 | 84 ms | under 0.1 ms |
| 100 | 208 ms | 0.3 ms |
| 500 | 839 ms | 1.7 ms |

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
set `disabled`. Unless the setting is [sent on](#how-much-the-model-reasons), it
is not part of the cache key: one cached answer serves clients that want the
reasoning and clients that do not.

In a tool loop, send the assistant's blocks back unchanged, as with Anthropic's
own API. With `tools` in the request, their reasoning goes to the model server
under both names in use: DeepSeek
[refuses the request without it](https://api-docs.deepseek.com/guides/thinking_mode),
and vLLM uses it for interleaved thinking. Without tools it is left out, so
clients that keep the blocks and clients that drop them share cached answers.
The `signature` proves nothing here. With `display: "omitted"` it carries the
reasoning in base64, readable by the client, so that the loop still works.

### How much the model reasons

By default those settings stop at the gateway, because a server may refuse
fields it does not know. Say which server you run with `--reasoning-control`
(`reasoning_control` in the TOML file) and they are sent on in its words:

| Messages request | `openai` | `vllm` | `llamacpp` | `deepseek` |
| --- | --- | --- | --- | --- |
| `output_config.effort` | `reasoning_effort` | `reasoning_effort` | `reasoning_effort` | `reasoning_effort` |
| `thinking: disabled` or `between_tools` | `reasoning_effort: "none"` | `reasoning_effort: "none"` and `chat_template_kwargs: {"enable_thinking": false}` | `reasoning_effort: "none"` and `chat_template_kwargs: {"enable_thinking": false}` | `thinking: disabled` |
| `thinking: enabled` with `budget_tokens` | nothing sent | `thinking_token_budget` | `thinking_budget_tokens` | `thinking: enabled` |
| `thinking: adaptive` | nothing sent | nothing sent | nothing sent | `thinking: enabled` |

- Turning thinking off wins over an effort in the same request.
- What is sent is part of the cache key, so an answer the model reasoned about
  is never served to a request that asked for none. `display` is not.
- vLLM follows the same mapping on
  [its own endpoint](https://docs.vllm.ai/en/latest/features/reasoning_outputs/).
  It needs `--reasoning-parser`, and a chat template that knows
  `enable_thinking`; other templates keep reasoning. vLLM 0.19.1 ignores the
  effort `none`, so the template switch is sent with it. 0.19.1 also refuses
  `budget_tokens` with a 400 unless it was started with `--reasoning-config`.
- llama.cpp ignores vLLM's name for the budget and reasons on, so it has a setting of
  its own. Checked on build b12359.
- DeepSeek has [three levels](https://api-docs.deepseek.com/guides/thinking_mode)
  and maps `medium` and `xhigh` to `high`.
- The setting covers every upstream behind the gateway, both cascade models
  included. `/v1/responses` uses it for the wording of `reasoning.effort`, which
  is sent in any case. `/v1/chat/completions` bodies are never rewritten.

With any setting, an unknown `thinking.type` or effort, or a `budget_tokens`
under 1024, is a 400.

## Structured outputs

`output_config.format` is sent on as a strict `response_format`, so the SDK's
`parse` helper works against any model server that enforces JSON schemas:

```python
class Order(pydantic.BaseModel):
    name: str
    seats: int

msg = client.messages.parse(
    model="my-model", max_tokens=256, output_format=Order,
    messages=[{"role": "user", "content": "Ada wants 3 seats"}],
)
msg.parsed_output  # Order(name='Ada', seats=3)
```

- The schema is part of the cache key: an answer is only reused for the same
  schema, in the semantic cache too.
- The gateway does not check answers against the schema, except a small model's
  in the [cascade](results/cascade-formats.md). A server that does not
  know `response_format` may ignore it, or refuse it with an error that reaches
  the client.
- OpenAI's strict mode wants every property in `required` and
  `additionalProperties: false`. It refuses schemas with optional fields that
  Anthropic's API accepts.
- When the model declines, `stop_reason` is `refusal` and the text block holds
  its explanation. Check it before parsing, and check for `max_tokens`, which
  can cut the JSON short.
- The beta's top-level `output_format` is accepted. A format that is not
  `json_schema`, one without a schema, or one combined with a prefilled
  assistant turn is a 400.

## Counting tokens, with a cost preview

`POST /v1/messages/count_tokens` (`client.messages.count_tokens(...)` in the
SDK) returns `{"input_tokens": n}` for a Messages request: system prompt,
turns and tool schemas. It never runs the model.

`X-Softmaxx-Token-Count` says where the number comes from:

- `exact`: the model server counted, with its own chat template and tokenizer.
  This is the number `usage.input_tokens` will report. vLLM and llama.cpp have
  the endpoints for it.
- `estimate`: about 4 characters per token, plus an estimate for images, sound,
  video and files. Used when the server has no such endpoint, takes over 2
  seconds, or the request has media in it. Against Qwen3's tokenizer the
  estimate was 38% low on a one-line question, 11% high on English prose and a
  quarter of the true count on JSON full of numbers.

The reply also carries `X-Softmaxx-Preview`:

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
`softmaxx_count_tokens_total{preview=...}`.

## Message batches

`client.messages.batches` works unchanged: `create`, `retrieve`, `list`,
`results`, `cancel` and `delete` under `/v1/messages/batches`.

```python
batch = client.messages.batches.create(requests=[
    {"custom_id": "doc-1", "params": {"model": "m", "max_tokens": 256,
     "messages": [{"role": "user", "content": "Summarise ..."}]}},
])
# later, once retrieve(batch.id).processing_status == "ended"
for line in client.messages.batches.results(batch.id):
    print(line.custom_id, line.result.type)
```

It runs on the same store as the OpenAI [Batch API](results/batch-api.md):

- Requests run in the batch priority class, so with `--batch-reserve` live chat
  keeps its deadlines. They use the response cache, so a repeated request is free.
- `--batch-state-dir` keeps batches over a restart; only unfinished requests are
  sent again. `--batch-concurrency` sets how many run at once, 0 turns the API off.
- Every request has a result, in the order it was sent: `succeeded`, `errored`,
  `canceled` or `expired` (not sent within 24 hours).
- Problems with `custom_id` (1 to 64 letters, digits, hyphens or underscores, no
  repeats) fail the call. Problems with `params` are in that request's result;
  `stream: true` and `max_tokens: 0` are not allowed in a batch.
- Results can be downloaded for 29 days after the batch was made, or for
  `--batch-file-days` if that is less (0 keeps them until the batch is deleted).
  After that `results_url` is null and `archived_at` is set; the batch itself is
  listed until 90 days after it ended.
- At most 100,000 requests or 256 MB. With API keys a batch is private to its
  tenant, and `/v1/batches` does not show it.

## Limits

* `top_k` has no chat-completions equivalent and is dropped.
* A stop caused by one of `stop_sequences` is reported as `end_turn` with
  `stop_sequence: null`: the chat API does not say which sequence fired.
* Without `--reasoning-control`, `thinking` only changes what is shown: hidden
  reasoning is still generated and billed. `budget_tokens` is only enforced by
  vLLM. Effort set on a single message is not supported.
* Whether a [schema](#structured-outputs) is enforced is up to the model server.
* `redacted_thinking` blocks, and blocks from Anthropic's API whose text was
  omitted, cannot be read here and are dropped.
* Token counts are exact only where the model server can count; otherwise they
  are estimates (about 4 characters per token). An image counts one token per 28x28 pixels, at most 4,784,
  read from the size in its header; one given as a URL is not fetched and counts
  as 1024x1024 (1,369 tokens). Models that shrink or tile images differently
  will bill differently. A PDF counts 3,818 tokens per page, for its text and a
  picture of it; the real figure depends on how full the pages are. With
  `--read-pdfs` its text is counted instead.
* Without `--batch-state-dir`, [message batches](#message-batches) and their
  results are only in memory.
