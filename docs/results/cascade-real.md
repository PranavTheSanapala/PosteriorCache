# The model cascade with two real models

Qwen3-0.6B in front of Qwen3-1.7B, measured on Dec 28, 2026. The questions are 600 word
problems with a known numeric answer: 300 random ones from GSM8K (harder) and 300 from
SVAMP (easier). Both models answered all of them once at temperature 0, without
reasoning, on vLLM 0.19.1 on a CPU. The cascade then ran on those recorded answers, so
every setting is judged on the same ones.

**In short: on these questions the cascade is hardly worth having.** With the default
bar it did nothing. With a well-placed bar it beat sending requests to a model at random
by about 2 points when the small model costs a tenth. When it costs a third, the gain was
1 point at best, and most bars lost to random. The [simulated result](model-cascade.md) of "42% of the cost at full
quality" does not hold here, because the simulation gave the cascade a perfect signal.

## The small model does not know when it is wrong

The cascade keeps a small answer if its mean token logprob is above a bar. This is how
often a right answer scores higher than a wrong one: 0.5 is a coin, 1.0 is perfect. In
brackets, the 95% range over resampled questions.

| does it tell right from wrong? | gsm8k | svamp | all |
| --- | --- | --- | --- |
| mean of all tokens (what the cascade uses) | 0.62 (0.57 to 0.68) | 0.64 (0.57 to 0.71) | 0.63 (0.58 to 0.68) |
| mean of the first 16 tokens (`--cascade-stream-commit 16`) | 0.55 (0.49 to 0.62) | 0.59 (0.53 to 0.66) | 0.62 (0.57 to 0.66) |
| least likely token | 0.60 (0.54 to 0.66) | 0.65 (0.57 to 0.73) | 0.64 (0.60 to 0.69) |
| 10th percentile | 0.60 (0.55 to 0.68) | 0.62 (0.55 to 0.69) | 0.62 (0.58 to 0.66) |
| sum over all tokens | 0.58 (0.52 to 0.66) | 0.66 (0.57 to 0.73) | 0.68 (0.63 to 0.72) |
| length alone (shorter = surer) | 0.49 (0.42 to 0.55) | 0.59 (0.51 to 0.67) | 0.62 (0.57 to 0.66) |

It is better than a coin, but not by much, and the other ways to read the same
logprobs are not clearly better. The first 16 tokens, which early-commit streaming
decides on, say less than the whole answer within one kind of question.

## The default bar never triggered

The default `--cascade-min-logprob` is -1.0. The small model's answers had a mean
logprob between -0.32 and -0.02, right and wrong ones alike. So the only answers sent on
were the 2 of 600 that ran out of tokens, and clients got the small model's 57% instead
of the large one's 83%.

No fixed default fits every model. So the gateway now shows what is usual for yours
(`small_logprob` in `/stats`: a bar at `p30` sends 30% on), and logs a warning if none of
the first 200 small replies fell below the bar. The default itself has not changed.

## What a better bar buys

Cost is in tokens times price, and 100% is sending everything to the large model. "Same
cost, by coin" sends a random part of the requests straight to the large model and the
rest to the small one, spending as much. A cascade has to beat that.

The small model costs a tenth as much per token:

| policy | bar | correct | same cost, by coin | gsm8k | svamp | cost | tried small | escalated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| large |  | 83.0% |  | 77.3% | 88.7% | 100% | 0% | 0% |
| small |  | 56.5% |  | 41.3% | 71.7% | 9% | 100% | 0% |
| cascade | -1.0 (default) | 56.8% | 56.7% | 42.0% | 71.7% | 10% | 100% | 0% |
| cascade | -0.211 (10% below) | 62.2% | 59.9% | 48.7% | 75.7% | 21% | 100% | 10% |
| cascade | -0.155 (30% below) | 67.8% | 65.6% | 55.3% | 80.3% | 41% | 100% | 30% |
| cascade | -0.131 (50% below) | 72.8% | 71.4% | 62.7% | 83.0% | 60% | 100% | 50% |
| cascade | -0.110 (70% below) | 77.5% | 77.2% | 70.0% | 85.0% | 80% | 100% | 70% |
| posterior | -1.0 (default) | 56.9% | 56.7% | 42.1% | 71.7% | 10% | 100% | 0% |
| posterior | -0.211 (10% below) | 62.2% | 59.9% | 48.7% | 75.7% | 21% | 100% | 10% |
| posterior | -0.155 (30% below) | 67.9% | 65.7% | 55.4% | 80.3% | 41% | 100% | 30% |
| posterior | -0.131 (50% below) | 72.9% | 71.4% | 62.7% | 83.0% | 60% | 100% | 50% |
| posterior | -0.110 (70% below) | 77.5% | 77.2% | 70.1% | 85.0% | 80% | 99% | 70% |

It costs 0.35 as much, which is the ratio of these two models' sizes:

| policy | bar | correct | same cost, by coin | gsm8k | svamp | cost | tried small | escalated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| large |  | 83.0% |  | 77.3% | 88.7% | 100% | 0% | 0% |
| small |  | 56.5% |  | 41.3% | 71.7% | 32% | 100% | 0% |
| cascade | -1.0 (default) | 56.8% | 56.7% | 42.0% | 71.7% | 33% | 100% | 0% |
| cascade | -0.211 (10% below) | 62.2% | 61.1% | 48.7% | 75.7% | 44% | 100% | 10% |
| cascade | -0.155 (30% below) | 67.8% | 68.8% | 55.3% | 80.3% | 64% | 100% | 30% |
| cascade | -0.131 (50% below) | 72.8% | 76.5% | 62.7% | 83.0% | 83% | 100% | 50% |
| cascade | -0.110 (70% below) | 77.5% | 83.0% | 70.0% | 85.0% | 103% | 100% | 70% |
| posterior | -1.0 (default) | 56.9% | 56.8% | 42.1% | 71.8% | 33% | 100% | 0% |
| posterior | -0.211 (10% below) | 62.3% | 61.2% | 48.8% | 75.8% | 44% | 100% | 10% |
| posterior | -0.155 (30% below) | 68.1% | 69.1% | 55.6% | 80.6% | 65% | 98% | 30% |
| posterior | -0.131 (50% below) | 73.4% | 76.9% | 63.3% | 83.5% | 85% | 94% | 48% |
| posterior | -0.110 (70% below) | 81.3% | 83.0% | 75.1% | 87.6% | 101% | 30% | 21% |

- **At a tenth of the price** the best gain over the coin is about 2 points, with 10% to
  30% sent on. It fades as more is sent on.
- **At a third of the price** it gains 1 point with 10% sent on, and is worse than the coin from 30%: each question that is
  sent on has paid for the small model too, and the signal does not make up for that.
- **Knowing the kind of question does as well or better.** Sending every GSM8K question to the
  large model and every SVAMP question to the small one gets 74.5% right at 64% of the
  cost at a tenth of the price, about what the cascade gets for that money. At 0.35
  it gets the same 74.5% for 73%, where the cascade needs over 83%.
- **The posterior learns how often answers are accepted, not how often they are right.**
  With a bar that accepts everything it is certain that the small model is good.

## What to do with it

- Check your own small model on questions you can grade before turning the cascade on.
- Set the bar by `small_logprob` in `/stats`, not by our default.
- If you know which requests are hard, name the large model in those directly.
- Checks that look at the answer itself are another matter: a schema for JSON and tool
  calls ([results](cascade-formats.md)) does not depend on how sure the model is.

## On the running gateway

40 of the questions also went through the real gateway with both servers up, 4 at a
time, with the bar at -0.131. It answered 21 from the small model, sent 16 on, and sent 3
straight to the large one. For 36 of the 40 the answer came from the model the replay's
bar would choose. We give no response times: the two models shared four CPU cores.

## Limits

- One pair of small models from one family, and only arithmetic. A larger gap between the
  models, or questions of fact, may give a better signal.
- 600 questions: each share correct is good to about 4 points either way. The policies
  saw the same answers, so they compare better with each other than that.
- Some SVAMP questions are odd, and their labels debatable. We changed none.
- The bars were placed by how many answers fall below them, not by which were right.

## Run it again

```bash
docker run -d --network host --shm-size 4g -e VLLM_CPU_OMP_THREADS_BIND=0-2 -e VLLM_CPU_KVCACHE_SPACE=3 \
  vllm/vllm-openai-cpu:v0.19.1-x86_64 --model Qwen/Qwen3-0.6B --served-model-name qwen3-0.6b \
  --port 8000 --max-model-len 2048 --max-num-seqs 32 --enforce-eager
python benchmarks/cascade_real.py record --base-url http://localhost:8000/v1 --model qwen3-0.6b --answers small.jsonl
# the same with Qwen/Qwen3-1.7B as qwen3-1.7b, into large.jsonl; then, without a model:
python benchmarks/cascade_real.py replay --small small.jsonl --large large.jsonl
```

Recording took 4 minutes for the small model and 7 for the large one, the replay 20 seconds.
