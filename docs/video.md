# Video

The gateway passes `video_url` parts on `/v1/chat/completions` through to model
servers that take them, such as vLLM. This page says what it does with them on
the way. It was tested with a stand-in model server and files written by ffmpeg,
not with a real video model.

## What a video counts as

The estimate is used in quotes, in cache-aware routing and in the bill for a
stream that ends without the server's own count. A finished reply is billed by
the model server's count.

It follows Qwen3-VL: two frames a second (at least 4, at most 768), one token
per 32x32 patch for each pair of frames, and at most 12,288 tokens a video. Ten
seconds at 640x360 count as 2,200 tokens. Other models, and servers with their
own `fps` or `num_frames` settings, can differ a lot. The sound of a video is not
counted.

| Video | How its length and size are found |
|---|---|
| MP4, MOV, WebM, Matroska | from the file's index; nothing is decoded |
| a recording without a length (browsers write these) | size from the index, length guessed at 2 Mbit/s |
| anything else (AVI) | guessed at 2 Mbit/s and 1280x720 |
| `data:video/jpeg;base64,` with frames separated by commas | the frames are counted, up to 32, vLLM's default limit |
| a web address | not fetched, counts as 30 seconds at 1280x720 |

With `--route cache_aware`, questions about the same video go to the replica that
has already watched it.

## Media sent once and named afterwards

vLLM lets a client give an image, a sound or a video a `uuid`, and send only that
name in later turns:

```json
{"type": "video_url", "video_url": null, "uuid": "clip-1"}
```

Only a server that still has the media can answer such a turn. With `--route
cache_aware` the gateway sends it to the replica that got the media. That is a
preference, not a guarantee: if that replica is down or much busier than the
others, the turn goes elsewhere and fails, and the client has to send the media
again. The other routing policies ignore the name.

The gateway takes the name at its word, as vLLM does. Two clients that use one
name for different media can get each other's cached answers, so make names unique,
or keep teams apart with `--cache-scope tenant`.
