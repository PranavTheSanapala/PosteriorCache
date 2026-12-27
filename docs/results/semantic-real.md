# The semantic cache on real questions

**In short: with the built-in text comparison it saves 1 to 9% of the calls, and by the
human labels 4 to 7 of every 100 answers it serves belong to another question. The
version that learns a safe threshold serves nothing. Leave it off unless a slightly
wrong answer is harmless.** Exact repeats are a different cache and are not affected.

Our earlier numbers ([learned threshold](verified-semantic-cache.md),
[judges](semantic-judges.md)) came from questions and answers we had made up. Made-up
answers cannot be wrong in ways we did not think of.

## Setup

- Questions: the 3,080 test questions of
  [BANKING77](https://github.com/PolyAI-LDN/task-specific-datasets) (CC BY 4.0), which
  customers of a banking app asked. People labelled each with one of 77 intents.
- Answers: Qwen3-1.7B on vLLM 0.19.1, temperature 0, one short sentence, on 3 CPU cores.
  Measured on Dec 27, 2026.
- Each question comes once, in random order; results are over 5 orders. A served answer
  counts as wrong if it was written for a question with another intent.
- The model answered every question once. The policies were then replayed over those
  answers. As a check, the first 250 questions also went through a running gateway in
  front of the model at 0.70: it answered 15 from the cache, the same 15 as the replay.

## Fixed threshold (`--semantic-threshold`)

| threshold | calls saved | served answers that were wrong |
| --- | --- | --- |
| 0.95 | 0.3% | 10.0% (1 in 10 per order, too few to say) |
| 0.90 | 1.5% | 6.3% |
| 0.85 | 4.5% | 4.5% |
| 0.80 | 9.2% | 7.2% |
| 0.75 | 14.4% | 10.3% |
| 0.70 | 21.3% | 12.6% |

- No threshold is safe. The most similar pairs are wrong about as often as those at
  0.85, because spelling is not meaning: "Why isn't my card working?" gets the answer to
  "Why isn't my **virtual** card working?", "**Where** are cards delivered to?" the
  answer to "**When** are cards delivered?".
- The labels are stricter than a customer would be. Claude, not a person, read the 20
  wrong pairs of one order at 0.80: about half are real mistakes like those two, and half
  are the same question under two labels ("What are the fees for top-ups?" and "What are
  the fees for top ups?"). Halve the error column for a guess at real mistakes.
- Nobody's traffic is exactly this. An FAQ page with a few popular questions repeats
  more; this data has 40 questions per intent and hardly any repeats.

## Learned threshold (`--semantic-max-error`)

The gateway compares the cached answer with the model's fresh one and learns from which
similarity on they agree. That comparison, the judge, is what fails:

| judge | says "same" when the intent is the same | says "same" when it is not | served, 2% and 5% budget |
| --- | --- | --- | --- |
| jaccard | 7% | 5% | nothing |
| embedding | 15% | 8% | nothing |
| idf | 23% | 15% | nothing |
| anchored (default) | 56% | 28% | nothing |
| human labels | 100% | 0% | nothing |

- A real model words its answer differently for every wording of the question, so the
  judges call 44% or more of the harmless rewordings wrong. In simulation `anchored` was
  right 99.7% of the time.
- It fails safe: it never became sure, so it never served a wrong answer. It also never
  saved a call. In the running gateway, 16 candidates in 250 questions, none served.
- **A perfect judge would not help.** With the human labels as judge it still serves
  nothing at 2% or 5%, rightly, since no similarity is that reliable here. At 10% it
  saves 1.7% of the calls, with 8.2% of them wrong. The text comparison is the limit.
- **Asking the model does not help either, at this size.** Asked whether two questions
  mean the same, Qwen3-1.7B said yes to 250 of 258 rewordings, and also to 33 of 42
  different questions. A larger model may do better; we have not measured one.

What could change this is comparing by meaning, with an embedding model. That is the next
step in the [roadmap](../../ROADMAP.md).

## Run it again

```bash
docker run -d --network host --shm-size 4g -e VLLM_CPU_KVCACHE_SPACE=3 \
  -e VLLM_CPU_OMP_THREADS_BIND=0-2 vllm/vllm-openai-cpu:v0.19.1-x86_64 \
  --model Qwen/Qwen3-1.7B --max-model-len 4096 --max-num-seqs 32 --enforce-eager
python benchmarks/semantic_real.py record --answers answers.jsonl   # about 15 minutes
python benchmarks/semantic_real.py replay --answers answers.jsonl   # under 2 minutes
python benchmarks/semantic_real.py replay --answers answers.jsonl --show 0.8  # the wrong pairs
python benchmarks/semantic_real.py judge                            # ask the model
```
