# Errors

What a client gets when a request fails. Every error is an OpenAI-style
`{"error": {"message", "type", "code", ...}}` object; `/v1/messages` translates
it to Anthropic's shape, so both SDKs raise their usual exceptions.

| What happened | Status | `code` |
| --- | --- | --- |
| Body is not JSON | 400 | `invalid_json` |
| A PDF that `--read-pdfs` cannot read | 400 | `unreadable_pdf` |
| Body is not an object, `messages` unreadable, bad deadline header | 400 | `invalid_request` |
| Model server refused the request (4xx) | the server's own | the server's own, with its message |
| Model server failed (5xx) | the server's own | the server's own, with its message |
| Model server refused the gateway's API key (401, 403, 407) | 502 | `upstream_auth` |
| Model server unreachable | 502 | `upstream_unreachable` |
| Model server answered 200 with something that is no answer: not JSON, or a stream that is empty or stops short | 502 | `upstream_bad_reply` |
| Model server silent for `--upstream-timeout` seconds (default 600) | 504 | `upstream_timeout` |

- With several replicas, a 5xx, a 429 or a connection failure is first retried
  on another replica. The table describes what is left when that fails too.
- In a model cascade, any error from the small model's server sends the request to
  the large model. The table then describes the large model's errors. A request
  that names the small model itself gets that server's error.
- A `Retry-After` header from the model server is passed on.
- Replies carry `X-Softmaxx: upstream_error`, and never name the model
  server's address. The gateway's log does (logger `softmaxx.gateway`).
- Limits set in the gateway itself (queue, tenant rates, spend caps) answer 429.

## Streams

The status line of a stream is held back until the model server sends its first
chunk. A request it refuses, such as a prompt that is too long, therefore gets
the same error reply as a plain request, not a 200 with an empty body.

A stream that breaks after that has already sent its 200, so it ends with an
error event, and without the usual end marker:

| API | Last event |
| --- | --- |
| `/v1/chat/completions` | `data: {"error": {...}}`, no `[DONE]` |
| `/v1/messages` | `event: error` |
| `/v1/responses` | `response.failed` |

Partial answers are never cached.
