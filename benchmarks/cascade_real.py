"""The model cascade with two real models, on questions whose answers can be checked.

``cascade_sweep.py`` invents both the answers and how sure the small model is of
them. Here two real models answer word problems with a known numeric answer: the
harder ones from GSM8K (Cobbe et al., 2021, MIT licence), the easier ones from
SVAMP (Patel et al., 2021, MIT licence). The set a question comes from is its category.

Two steps, so that every policy is judged on the same answers:

    # once per model, with its server running (minutes on 3 CPU cores)
    python benchmarks/cascade_real.py record --base-url http://localhost:8000/v1 \\
        --model qwen3-0.6b --answers small.jsonl
    python benchmarks/cascade_real.py record --base-url http://localhost:8001/v1 \\
        --model qwen3-1.7b --answers large.jsonl
    # then as often as you like, without a model
    python benchmarks/cascade_real.py replay --small small.jsonl --large large.jsonl

``replay`` sends the questions through ``CascadeBackend`` itself, with backends that
return the recorded answers and their token logprobs.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import random
import re
import statistics
import urllib.request

import httpx

from softmaxx.gateway.cascade import CascadeBackend, current_category, mean_logprob

GSM8K = (
    "https://raw.githubusercontent.com/openai/grade-school-math/master/"
    "grade_school_math/data/test.jsonl"
)
SVAMP = "https://raw.githubusercontent.com/arkilpatel/SVAMP/main/SVAMP.json"
SYSTEM = (
    "Solve the problem step by step, briefly. "
    "End with a line that says 'Answer:' and then only the number."
)
NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def fetch(url: str) -> str:
    with urllib.request.urlopen(url) as r:
        return r.read().decode()


def load_questions(per_set: int, seed: int = 0) -> list[dict]:
    """``per_set`` random questions of each set, the same ones for the same seed."""
    hard = [json.loads(line) for line in fetch(GSM8K).splitlines()]
    easy = json.loads(fetch(SVAMP))
    sets = {
        "gsm8k": [(q["question"], q["answer"].rsplit("####", 1)[1]) for q in hard],
        "svamp": [(f"{q['Body'].rstrip(' .')}. {q['Question']}", str(q["Answer"])) for q in easy],
    }
    return [
        {"category": name, "question": question, "answer": float(answer.replace(",", ""))}
        for name, rows in sets.items()
        for question, answer in random.Random(seed).sample(rows, per_set)
    ]


def final_number(text: str) -> float | None:
    """The number after the last 'Answer:', or else the last number in the text."""
    found = NUMBER.findall(text.rsplit("Answer:", 1)[1]) if "Answer:" in text else []
    found = found[:1] or NUMBER.findall(text)[-1:]
    return float(found[0].replace(",", "")) if found else None


def is_correct(response: dict, answer: float) -> bool:
    number = final_number(response["choices"][0]["message"]["content"] or "")
    return number is not None and abs(number - answer) < 1e-3


def chat(question: str, model: str = "auto") -> dict:
    return {"model": model, "temperature": 0, "max_tokens": 512, "messages": [
        {"role": "system", "content": SYSTEM}, {"role": "user", "content": question}],
        "chat_template_kwargs": {"enable_thinking": False}}


async def record(args) -> None:
    done = set(load_answers(args.answers)) if os.path.exists(args.answers) else set()
    todo = [q for q in load_questions(args.per_set) if q["question"] not in done]
    limit = asyncio.Semaphore(args.concurrency)
    with open(args.answers, "a", encoding="utf-8") as out:
        async with httpx.AsyncClient(timeout=900) as client:

            async def ask(q: dict) -> None:
                async with limit:
                    body = {**chat(q["question"], args.model), "logprobs": True}
                    r = await client.post(f"{args.base_url}/chat/completions", json=body)
                    r.raise_for_status()
                reply = r.json()
                choice = reply["choices"][0]
                kept = [{"logprob": t["logprob"]} for t in choice["logprobs"]["content"]]
                out.write(json.dumps({**q, "response": {
                    "model": args.model, "usage": reply["usage"], "choices": [{
                        "index": 0, "finish_reason": choice["finish_reason"],
                        "message": {"role": "assistant", "content": choice["message"]["content"]},
                        "logprobs": {"content": kept}}]}}) + "\n")
                out.flush()

            await asyncio.gather(*(ask(q) for q in todo))


def load_answers(path: str) -> dict[str, dict]:
    with open(path, encoding="utf-8") as f:
        return {row["question"]: row for row in map(json.loads, f)}


class Recorded:
    """A backend that gives the answers one model gave when it was recorded."""

    def __init__(self, answers: dict[str, dict]):
        self.answers = answers

    async def complete(self, body: dict) -> dict:
        # copied as deep as the cascade changes it
        reply = self.answers[body["messages"][-1]["content"]]["response"]
        return {**reply, "choices": [dict(c) for c in reply["choices"]]}


def replay(small: dict, large: dict, seed: int, policy: str, bar: float, ratio: float) -> dict:
    """Every question once, in random order. Cost is in units of large-only."""
    questions = sorted(small.keys() & large.keys())
    random.Random(seed).shuffle(questions)
    cascade = CascadeBackend(
        Recorded(small), Recorded(large), cost_ratio=ratio, policy=policy, min_logprob=bar,
        seed=seed, patience=0, max_slowdown=0, time_large=0,  # recorded answers take no time
    )
    correct = dict.fromkeys(sorted({r["category"] for r in small.values()}), 0)

    async def send_all() -> None:
        for question in questions:
            row = small[question]
            current_category.set(row["category"])
            reply = await cascade.complete(chat(question))
            correct[row["category"]] += is_correct(reply, row["answer"])

    asyncio.run(send_all())
    all_large = sum(large[q]["response"]["usage"]["total_tokens"] for q in questions)
    n = len(questions)
    return {
        "correct": sum(correct.values()) / n,
        "cost": cascade.relative_cost() / all_large,
        "tried": cascade.counts["small_tried"] / n,
        "escalated": cascade.counts["escalated"] / n,
        **{name: hits * len(correct) / n for name, hits in correct.items()},
    }


def token_logprobs(row: dict) -> list[float]:
    return [t["logprob"] for t in row["response"]["choices"][0]["logprobs"]["content"]]


SIGNALS = {
    "mean of all tokens (what the cascade uses)": statistics.fmean,
    "mean of the first 16 tokens (`--cascade-stream-commit 16`)": lambda v: statistics.fmean(v[:16]),
    "least likely token": min,
    "10th percentile": lambda v: sorted(v)[len(v) // 10],
    "sum over all tokens": sum,
    "length alone (shorter = surer)": lambda v: -len(v),
}


def auc(rows: list[dict], signal) -> float:
    """How often a right answer gets a higher value than a wrong one (0.5 = a coin)."""
    right, wrong = [], []
    for row in rows:
        ok = is_correct(row["response"], row["answer"])
        (right if ok else wrong).append(signal(token_logprobs(row)))
    wins = sum((r > w) + (r == w) / 2 for r in right for w in wrong)
    return wins / (len(right) * len(wrong))


def spread(rows: list[dict], signal, draws: int = 200) -> str:
    """The value and the 95% range over resampled questions."""
    rng = random.Random(0)
    values = sorted(auc(rng.choices(rows, k=len(rows)), signal) for _ in range(draws))
    low, high = values[int(draws * 0.025)], values[int(draws * 0.975)]
    return f"{auc(rows, signal):.2f} ({low:.2f} to {high:.2f})"


def report(args) -> None:
    logging.getLogger("softmaxx.gateway.cascade").setLevel(logging.ERROR)  # idle bars are the point
    small, large = load_answers(args.small), load_answers(args.large)
    rows = [small[q] for q in small.keys() & large.keys()]
    names = sorted({r["category"] for r in rows})

    print(f"{len(rows)} questions\n\n| does it tell right from wrong? | "
          + " | ".join(names) + " | all |\n|" + " --- |" * (len(names) + 2))
    for label, signal in SIGNALS.items():
        cells = [spread([r for r in rows if r["category"] == n], signal) for n in names]
        print(f"| {label} | " + " | ".join([*cells, spread(rows, signal)]) + " |")

    means = sorted(mean_logprob(r["response"]) for r in rows)
    print(f"\nmean logprob of the small model's answers: lowest {means[0]:.2f}, "
          f"median {statistics.median(means):.2f}, highest {means[-1]:.2f}")
    bars = [("-1.0 (default)", -1.0)] + [
        (f"{means[int(len(means) * part)]:.3f} ({part:.0%} below)", means[int(len(means) * part)])
        for part in (0.1, 0.3, 0.5, 0.7)
    ]
    for ratio in args.cost_ratio:
        print(f"\nsmall model's price: {ratio:g} of the large one's\n")
        print("| policy | bar | correct | same cost, by coin | " + " | ".join(names)
              + " | cost | tried small | escalated |\n|" + " --- |" * (len(names) + 7))
        runs = [("large", "", -1.0), ("small", "", -1.0)]
        runs += [(p, label, bar) for p in ("cascade", "posterior") for label, bar in bars]
        ends = {}
        for policy, label, bar in runs:
            seeds = range(args.seeds if policy == "posterior" else 1)
            each = [replay(small, large, seed, policy, bar, ratio) for seed in seeds]
            r = {k: statistics.fmean(run[k] for run in each) for k in each[0]}
            ends.setdefault(policy, r)
            coin = ""
            if policy in ("cascade", "posterior"):
                # sending a random part to the large model, the rest to the small one
                cheap, dear = ends["small"], ends["large"]
                part = min(1.0, (r["cost"] - cheap["cost"]) / (dear["cost"] - cheap["cost"]))
                coin = f"{cheap['correct'] + part * (dear['correct'] - cheap['correct']):.1%}"
            print(f"| {policy} | {label} | {r['correct']:.1%} | {coin} | "
                  + " | ".join(f"{r[n]:.1%}" for n in names)
                  + f" | {r['cost']:.0%} | {r['tried']:.0%} | {r['escalated']:.0%} |")
        correct, cost = by_category(small, large, "gsm8k", ratio)
        print(f"\ngsm8k always to the large model, svamp to the small: "
              f"{correct:.1%} correct at {cost:.0%} of the cost")


def by_category(small: dict, large: dict, to_large: str, ratio: float) -> tuple[float, float]:
    """Share correct and cost when one category always goes to the large model and the
    rest to the small one, with no small call wasted."""
    correct = cost = all_large = 0.0
    for question in small.keys() & large.keys():
        is_large = small[question]["category"] == to_large
        row = (large if is_large else small)[question]
        correct += is_correct(row["response"], row["answer"])
        cost += row["response"]["usage"]["total_tokens"] * (1 if is_large else ratio)
        all_large += large[question]["response"]["usage"]["total_tokens"]
    return correct / len(small.keys() & large.keys()), cost / all_large


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="step", required=True)
    rec = sub.add_parser("record", help="ask one model every question")
    rec.add_argument("--base-url", required=True)
    rec.add_argument("--model", required=True)
    rec.add_argument("--answers", required=True)
    rec.add_argument("--per-set", type=int, default=300)
    rec.add_argument("--concurrency", type=int, default=32)
    rep = sub.add_parser("replay", help="send the recorded answers through the cascade")
    rep.add_argument("--small", required=True)
    rep.add_argument("--large", required=True)
    rep.add_argument("--cost-ratio", type=float, nargs="+", default=[0.1, 0.35])
    rep.add_argument("--seeds", type=int, default=10, help="question orders to average over")
    args = ap.parse_args()
    if args.step == "record":
        asyncio.run(record(args))
    else:
        report(args)


if __name__ == "__main__":
    main()
