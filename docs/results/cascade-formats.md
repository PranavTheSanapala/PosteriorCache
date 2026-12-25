# Checking the small model's JSON in the cascade

5000 requests over 5 categories, half with a JSON schema. The small model's JSON matches the schema as often as Llama-3.2-1B's does in [JSONSchemaBench](https://arxiv.org/abs/2501.10868) without constrained decoding: GlaiveAI 90%, GitHub easy 65%, Kubernetes 56%, GitHub medium 38%, GitHub hard 13%. Cost is relative to sending everything to the large model.

## small model at 10% of the large one's price

| setup | JSON that matches the schema | cost | small tried | escalated |
|---|---|---|---|---|
| large only | 100.0% | 100.0% | 0% | 0% |
| confidence only (before) | 51.6% | 15.1% | 100% | 5% |
| check, always try small | 100.0% | 39.3% | 100% | 29% |
| check, one posterior per category | 100.0% | 39.3% | 100% | 29% |
| check, JSON has its own posterior | 100.0% | 39.3% | 100% | 29% |

## small model at 30% of the large one's price

| setup | JSON that matches the schema | cost | small tried | escalated |
|---|---|---|---|---|
| large only | 100.0% | 100.0% | 0% | 0% |
| confidence only (before) | 51.6% | 35.1% | 100% | 5% |
| check, always try small | 100.0% | 59.3% | 100% | 29% |
| check, one posterior per category | 100.0% | 59.3% | 100% | 29% |
| check, JSON has its own posterior | 100.0% | 57.9% | 90% | 21% |

## small model at 50% of the large one's price

| setup | JSON that matches the schema | cost | small tried | escalated |
|---|---|---|---|---|
| large only | 100.0% | 100.0% | 0% | 0% |
| confidence only (before) | 51.6% | 55.1% | 100% | 5% |
| check, always try small | 100.0% | 79.3% | 100% | 29% |
| check, one posterior per category | 100.0% | 79.8% | 95% | 27% |
| check, JSON has its own posterior | 100.0% | 74.9% | 79% | 14% |

Acceptance learned at 50%: GitHub easy 0.89, GitHub easy:json 0.62, GitHub hard 0.91, GitHub hard:json 0.15, GitHub medium 0.90, GitHub medium:json 0.33, GlaiveAI 0.88, GlaiveAI:json 0.89, Kubernetes 0.90, Kubernetes:json 0.55.

## Findings

- Confidence alone let about half of the JSON through broken. The small model is
  sure of its tokens; they are just not the ones the schema asks for.
- Checking the reply fixes that by definition here, since the large model is
  always right in this simulation. What the numbers show is the price: at a 10x
  price gap the bill goes from 15% to 39% of the large model's, still 2.5x
  cheaper than using it for everything.
- JSON needs its own posterior once the price gap narrows. A shared one sees 90%
  good chat and keeps asking for JSON the small model cannot write. At a 2x gap,
  splitting them halves the wasted attempts (27% to 14% escalated) and takes the
  bill from 80% to 75%. At 10x every attempt is worth it and nothing changes.
- The check itself takes about 0.7 ms for a 3 KB reply, on the event loop.

## What is checked

- `response_format`: the reply must be valid JSON and match the schema. A
  Markdown fence around it counts as broken, as it would for the client's parser.
- Tool calls: the tool must be one that was offered and its arguments must match
  its parameters. Before this, every tool call by the small model was escalated.
- Only definite mismatches count. `pattern`, `format`, `not`, `uniqueItems`,
  `patternProperties`, remote `$ref`s and schemas too costly to check pass.
- With `n` > 1, every answer has to pass, and all `n` have to be there.
- The large model's reply is not checked.

With `--cascade-stream-commit`, JSON and tool calls are held back until they have
been checked, so their first token comes when the small reply is complete. Only
an unsure start, or a first character that cannot begin JSON, ends the wait
early. If the small model's server enforces schemas itself,
`--cascade-trust-formats` skips the check and JSON streams as early as text. The
same benchmark paper measured 6% to 100% compliance for servers that do enforce
them, depending on engine and schema, so the check is on by default.

Reproduce: `python benchmarks/cascade_formats.py` (about 1 s).
