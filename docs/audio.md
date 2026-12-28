# Sound: recordings in, spoken answers out

The gateway passes sound through to model servers that take it. This page says
what it does with it on the way. It was tested with a stand-in model server and
files written by ffmpeg, not with a real audio model.

## Recordings in a request

`input_audio` parts (OpenAI: base64 `data` and `format`) and `audio_url` parts
(vLLM) work on `/v1/chat/completions`; `input_audio` also works on
`/v1/responses`.

A recording counts as 12.5 tokens a second in quotes, in cache-aware routing and
in the bill for a stream that ends without the server's own count. Qwen3-Omni
uses that rate; OpenAI's models use 10. A finished reply is billed by the model
server's count.

| Recording | How its length is found |
|---|---|
| WAV, MP3, FLAC | from the file's header, also behind cover art |
| `pcm16` | 24 kHz, one channel |
| anything else (Ogg, M4A, WebM) | guessed from its size at 64 kbit/s, so off by several times for Opus speech |
| a web address | not fetched, counts as 30 seconds |

With `--route cache_aware`, questions about the same recording go to the replica
that has already heard it.

## Spoken answers

With `modalities: ["text", "audio"]` the answer comes with an `audio` object: an
`id`, the sound, its transcript and `expires_at`.

- **Caching.** The next turn of the conversation refers to the answer by its id,
  and the model server refuses it after `expires_at`. So a spoken answer stays in
  the cache for half of the time it has left, never longer than `--ttl`; whoever
  gets it last still has the other half to reply. It is kept out of the semantic
  cache, whose entries do not expire. Without `expires_at` neither limit applies.
- **Streaming.** A cached answer is replayed as a server would stream it: the
  transcript, then the sound in half-second pieces. A streamed answer is put
  back together even if the server encodes each piece on its own.
- **Billing.** When the server reports no usage, or the client leaves early, the
  sound counts as 20 tokens a second (OpenAI's rate), plus its transcript.
  This assumes `pcm16`, the only format OpenAI streams, or a WAV header.
- **Model cascade.** It judges the small model's answer by the transcript.

An earlier spoken answer in a conversation counts as no tokens, as the request
holds only its id.
