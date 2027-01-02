# The semantic cache on real questions

**In short: compare questions by meaning, not by spelling. With a small embedding model
(`--semantic-embeddings`) the cache saves 36% of the calls at the error rate where the
built-in text comparison saves 4.5%: by the human labels, 4 to 5 of every 100 served
answers belong to another question. A version that learned a safe threshold
served nothing either way and is gone. No setting is free of wrong answers, so leave the cache off where
one does harm.** Exact repeats are a different cache and are not affected.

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

## By meaning (`--semantic-embeddings`)

Vectors from Qwen3-Embedding-0.6B on the same vLLM and CPU cores, no instruction prefix.

| threshold | calls saved | served answers that were wrong |
| --- | --- | --- |
| 0.98 | 1.9% | 0.0% |
| 0.97 | 4.7% | 2.1% |
| 0.96 | 8.2% | 2.8% |
| 0.95 (default) | 12.3% | 2.8% |
| 0.94 | 16.7% | 2.9% |
| 0.92 | 26.3% | 3.7% |
| 0.90 | 36.2% | 4.4% |
| 0.88 | 45.4% | 5.8% |
| 0.85 | 57.6% | 8.7% |
| 0.80 | 73.9% | 16.0% |

- **The scale belongs to the model.** 0.90 here says nothing about 0.90 with another
  embedding model. Measure on your own questions before going below the default.
- **The labels could flatter this one**, since two different questions can share an intent.
  So Claude, not a person, read 150 served pairs of one order at 0.90, 50 from each of
  three similarity ranges. Three were clear mistakes, two of which the labels had missed:
  "Use credit card to transfer money" got the answer to "Help me transfer money **to** my
  credit card". Most pairs the labels do call wrong are the same question under two
  labels ("How do I find the exchange rate?" and "Where do I find the exchange rate?").
- **What it still gets wrong** are details: "My cash withdrawal was **partly** declined"
  gets the answer for a declined one, an exchange rate at an ATM that for a purchase.
- Numbers are the detail we can check, so the gateway never matches questions whose digits
  differ ("order 1041", "order 1042"). Numbers written as words are not caught.
- **In the running gateway**, with both real models behind it, the first 250 questions at
  0.90 gave 21 answers from the cache. A second run, with the real embedding model and a
  stand-in for the chat model, served exactly the 21 questions the replay does.
- **Cost:** a question that is not an exact repeat waits for its vector, 83 ms on average
  here, on CPU cores shared with the chat model. A match took 65 ms (median) instead of
  3.4 s. Finding the nearest of 5,000 vectors takes 0.9 ms. When the embedding server was
  killed, requests went on as ordinary misses.
- These questions are short and about one bank. Long prompts were not measured.

## By spelling (`--semantic-threshold` alone)

| threshold | calls saved | served answers that were wrong |
| --- | --- | --- |
| 0.95 | 0.3% | 10.0% (1 in 10 per order, too few to say) |
| 0.90 | 1.5% | 6.3% |
| 0.85 | 4.5% | 4.5% |
| 0.80 | 9.2% | 7.2% |
| 0.75 | 14.4% | 10.3% |
| 0.70 | 21.3% | 12.6% |

- Measured before 2026-12-29, when this comparison too stopped matching questions whose
  digits differ. Few of these questions contain any. In made-up support traffic it had
  answered 89 of 291 questions about one order with the answer about another at 0.90, and
  280 at 0.85; now none.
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

## Learned threshold (removed)

With `--semantic-max-error` the gateway compared the cached answer with the model's fresh
one and learned from which similarity on they agree. That comparison, the judge, is what
failed:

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
- Asked whether two questions mean the same, Qwen3-1.7B said yes to 250 of 258 rewordings,
  and also to 33 of 42 different questions. Larger models are measured
  [below](#a-larger-model-as-the-judge).

Comparing the questions by meaning removes that limit, but not the judge's:

| judge, questions compared by meaning | says "same" when the intent is the same | says "same" when it is not | calls saved at a 2%, 5%, 10% budget |
| --- | --- | --- | --- |
| jaccard | 3% | 1% | none |
| embedding | 8% | 2% | none |
| idf | 12% | 5% | none |
| anchored (default) | 34% | 15% | none |
| human labels | 100% | 0% | 0%, 6.5% (4.1% wrong), 40.8% (6.2% wrong) |

- With labels that are right, learning works and stays within its budget. The gateway has
  no source of such labels.
- Comparing the two *answers* by meaning is no way out. At a similarity of 0.85 the
  embedding model calls 51% of the answers to one intent the same, and 43% of the answers
  to two intents: one-sentence answers of a small model look alike whatever was asked.

### A larger model as the judge

Measured on Dec 28, 2026: Qwen3 on llama.cpp (4-bit files, 8-bit for 1.7B; the 4B is the
2507 instruct version), asked for one word, yes or no. 300 pairs of a question and its nearest
earlier one, at a similarity of 0.80 or more, half of them with the same label.

| judge | says "same", same label | says "same", other label | ranks a same pair above another |
| --- | --- | --- | --- |
| Qwen3-1.7B | 73 of 150 | 46 of 150 | 66% |
| Qwen3-4B | 109 of 150 | 61 of 150 | 69% |
| Qwen3-8B | 114 of 150 | 77 of 150 | 69% |
| Qwen3-14B | 112 of 150 | 61 of 150 | 70% |

A coin ranks 50% right. The prompt here is not the one of the 1.7B line above, and neither
are the pairs. From 4B up, a larger model is not a better judge.

Then the 8B model as judge of the learned threshold, for one order of the 3,080 questions,
compared by meaning, from a similarity of 0.88 up:

| policy | calls saved | served answers that were wrong |
| --- | --- | --- |
| learned, 2% or 5% budget | none | |
| learned, 10% budget | 4.8% | 2.0% |
| fixed 0.97, same order | 4.8% | 2.7% |
| fixed 0.95 (default), same order | 12.2% | 2.4% |

- **It loses to the default threshold**, after about 1,500 extra questions to an 8B model.
  At 0.95 and above the judge rejects 8.5% of the pairs, the labels 2.7%, so an error
  budget below that can never be met.
- **The labels are part of the reason.** Claude, not a person, read 50 pairs on which the 14B
  model and the labels disagree. Most where the model said "same" are the same question under two
  labels ("When will my transfer go through?"). Most where it said "different" differ in a
  detail that may or may not change the answer ("Why hasn't my top-up been completed?").
  "Is this the same question?" has no answer sharp enough to learn a 2% limit from.
- Not measured: models above 14B, and models that reason first.

So use a fixed threshold. **The learned one was removed from the gateway on Dec 28, 2026.**
To repeat its rows, check out commit
[`23aaf29`](https://github.com/PranavTheSanapala/softmaxx/tree/23aaf29): `replay` has the built-in judges
and `learn` the 8B one.

## Run it again

```bash
docker run -d --network host --shm-size 4g -e VLLM_CPU_KVCACHE_SPACE=3 \
  -e VLLM_CPU_OMP_THREADS_BIND=0-2 vllm/vllm-openai-cpu:v0.19.1-x86_64 \
  --model Qwen/Qwen3-1.7B --max-model-len 4096 --max-num-seqs 32 --enforce-eager
python benchmarks/semantic_real.py record --answers answers.jsonl   # about 15 minutes
python benchmarks/semantic_real.py replay --answers answers.jsonl   # under 2 minutes
python benchmarks/semantic_real.py replay --answers answers.jsonl --show 0.8  # the wrong pairs
# by meaning: serve Qwen/Qwen3-Embedding-0.6B the same way, with --runner pooling --port 8001
python benchmarks/semantic_real.py embed --base-url http://localhost:8001/v1 \
  --model Qwen/Qwen3-Embedding-0.6B --vectors vectors.npz           # under a minute
python benchmarks/semantic_real.py replay --answers answers.jsonl --vectors vectors.npz
python benchmarks/semantic_real.py replay --answers answers.jsonl --vectors vectors.npz \
  --show 0.9 --sample 150                                           # served pairs, to read
python benchmarks/semantic_real.py judge --vectors vectors.npz --min-sim 0.8  # ask a model
```
