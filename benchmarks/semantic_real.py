"""The semantic cache on questions people really asked, answered by a real model.

``semantic_verify.py`` invents its questions and its answers. Here the questions
are the 3,080 test questions of BANKING77 (Casanueva et al., 2020, CC BY 4.0):
real customers of a banking app, each labelled by hand with one of 77 intents.
The answers come from a real model server. A cached answer that was written for
a question with another intent counts as wrong.

Two steps, so that every policy is judged on the same answers:

    # once, with a model server running (15 minutes for a 1.7B model on 3 CPU cores)
    python benchmarks/semantic_real.py record --base-url http://localhost:8000/v1 \\
        --model Qwen/Qwen3-1.7B --temperature 0 --answers answers.jsonl
    # then as often as you like, without a model
    python benchmarks/semantic_real.py replay --answers answers.jsonl

``replay`` sends the questions through ``SemanticCache`` in random order, each
question once, and hands a miss the recorded answer. ``--show`` lists the pairs a
fixed threshold gets wrong, to read for yourself: some labels are debatable.
``judge`` asks the model itself which reworded questions mean the same.

To compare by meaning instead of spelling, record the questions' vectors from a
server with ``/v1/embeddings`` (under a minute), and replay with them:

    python benchmarks/semantic_real.py embed --base-url http://localhost:8001/v1 \\
        --model Qwen/Qwen3-Embedding-0.6B --vectors vectors.npz
    python benchmarks/semantic_real.py replay --answers answers.jsonl --vectors vectors.npz
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import io
import json
import os
import random
import statistics
import urllib.request
from concurrent.futures import ProcessPoolExecutor

from softmaxx.gateway.semantic import SemanticCache
from softmaxx.gateway.verified import JUDGES, VerifiedThreshold, make_judge, response_text

QUESTIONS = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/test.csv"
SYSTEM = (
    "You are the support assistant of a banking app. "
    "Answer the customer's question in one short, specific sentence."
)

HUMAN = "human labels"  # a judge that is always right, to tell the judge's faults from the learning's
SAME = (
    "Question 1: {a}\nQuestion 2: {b}\nDo these two questions ask for exactly the same thing, so that a "
    "correct answer to one is a correct answer to the other? If they differ in what is asked, which "
    "product, or which problem, say no. Reply with only yes or no."
)


def load_questions(source: str) -> dict[str, str]:
    """Question -> intent."""
    if source.startswith("https://"):
        with urllib.request.urlopen(source) as r:
            text = r.read().decode()
    else:
        with open(source, encoding="utf-8") as f:
            text = f.read()
    return {row["text"]: row["category"] for row in csv.DictReader(io.StringIO(text))}


def chat(question: str) -> dict:
    return {"model": "m", "temperature": 0, "messages": [
        {"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]}


def load_answers(path: str) -> dict[str, dict]:
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return {r["q"]: {"choices": [{"message": {"role": "assistant", "content": r["a"]}}]} for r in rows}


async def record(args) -> None:
    import httpx

    done = set(load_answers(args.answers)) if os.path.exists(args.answers) else set()
    todo = [q for q in load_questions(args.questions) if q not in done]
    slots = asyncio.Semaphore(args.concurrency)
    print(f"{len(done)} answers already there, asking for {len(todo)}")
    async with httpx.AsyncClient(timeout=600) as client:
        with open(args.answers, "a", encoding="utf-8") as out:

            async def ask(question: str) -> None:
                async with slots:
                    r = await client.post(f"{args.base_url.rstrip('/')}/chat/completions", json={
                        **chat(question), "model": args.model, "temperature": args.temperature,
                        "max_tokens": 80, "chat_template_kwargs": {"enable_thinking": False}})
                r.raise_for_status()
                out.write(json.dumps({"q": question, "a": response_text(r.json())}) + "\n")
                out.flush()

            await asyncio.gather(*map(ask, todo))


async def embed(args) -> None:
    import httpx
    import numpy as np

    questions = list(load_questions(args.questions))
    vectors = []
    async with httpx.AsyncClient(timeout=600) as client:
        for i in range(0, len(questions), 64):
            r = await client.post(f"{args.base_url.rstrip('/')}/embeddings", json={
                "model": args.model, "input": questions[i : i + 64]})
            r.raise_for_status()
            vectors += [d["embedding"] for d in sorted(r.json()["data"], key=lambda d: d["index"])]
    np.savez(args.vectors, questions=questions, vectors=np.asarray(vectors, dtype=np.float32), model=args.model)


def recorded_embedder(path: str):
    """A ServerEmbedder whose server is the file that ``embed`` wrote."""
    import numpy as np

    from softmaxx.gateway.meaning import ServerEmbedder

    with np.load(path) as f:
        known = dict(zip(f["questions"].tolist(), f["vectors"], strict=True))
        model = str(f["model"])

    async def answer(body: dict) -> dict:
        return {"data": [{"embedding": known[body["input"][0]]}]}

    return ServerEmbedder(answer, model)


async def ask_judge(args) -> None:
    """How well the model itself tells a rewording from another question."""
    import httpx

    questions = load_questions(args.questions)
    order = list(questions)
    random.Random(0).shuffle(order)
    cache = SemanticCache(threshold=0.7)
    pairs = []
    for question in order:
        hit = cache.get(chat(question))
        if hit is not None:
            pairs.append((hit[0]["question"], question))
        cache.put(chat(question), {"question": question})
    pairs = random.Random(1).sample(pairs, min(args.pairs, len(pairs)))
    slots = asyncio.Semaphore(8)
    async with httpx.AsyncClient(timeout=600) as client:

        async def ask(pair: tuple[str, str]) -> bool:
            async with slots:
                r = await client.post(f"{args.base_url.rstrip('/')}/chat/completions", json={
                    "model": args.model, "temperature": 0, "max_tokens": 1,
                    "chat_template_kwargs": {"enable_thinking": False},
                    "messages": [{"role": "user", "content": SAME.format(a=pair[0], b=pair[1])}]})
            r.raise_for_status()
            return response_text(r.json()).strip().lower().startswith("yes")

        verdicts = await asyncio.gather(*map(ask, pairs))
    for same in (True, False):
        said = [v for v, (a, b) in zip(verdicts, pairs, strict=True) if (questions[a] == questions[b]) is same]
        print(f"{'same' if same else 'other'} intent: the model says same for {sum(said)} of {len(said)}")


class Scored:
    """A judge whose labels are compared with the human ones."""

    uses_prompts = True

    def __init__(self, name: str, intents: dict[str, str]):
        self.intents = intents
        self.judge = None if name == HUMAN else make_judge(name)
        self.said_same = {True: 0, False: 0}  # by whether the intents are the same
        self.seen = {True: 0, False: 0}

    def __call__(self, cached: dict, fresh: dict, prompts: tuple[str, str]) -> bool:
        extra = (prompts,) if getattr(self.judge, "uses_prompts", False) else ()
        same = self.intents[prompts[0]] == self.intents[prompts[1]]
        ok = same if self.judge is None else self.judge(cached, fresh, *extra)
        self.seen[same] += 1
        self.said_same[same] += ok
        return ok


def replay(questions: dict[str, str], answers: dict[str, dict], seed: int, *, threshold: float = 0.9,
           max_error: float | None = None, judge: str = "anchored", vectors: str | None = None) -> dict:
    order = [q for q in questions if q in answers]
    random.Random(seed).shuffle(order)
    scored = Scored(judge, questions)
    verifier = None if max_error is None else VerifiedThreshold(
        max_error=max_error, judge=scored, rng=random.Random(seed + 1))
    meaning = recorded_embedder(vectors) if vectors else None
    cache = SemanticCache(threshold=threshold, verifier=verifier, meaning=meaning)
    asked: dict[int, str] = {}  # id of a cached answer -> the question it was written for
    served: list[tuple[float, str, str]] = []  # similarity, question, the question it was answered as

    async def send_all() -> None:
        for question in order:
            hit = await cache.lookup(chat(question))
            if hit is None:
                asked[id(answers[question])] = question
                cache.put(chat(question), answers[question])
            else:
                served.append((hit[1], question, asked[id(hit[0])]))

    asyncio.run(send_all())
    wrong = [s for s in served if questions[s[1]] != questions[s[2]]]
    return {"requests": len(order), "served": len(served), "wrong": wrong, "pairs": served,
            "seen": scored.seen, "said_same": scored.said_same}


def row(name: str, runs: list[dict]) -> str:
    share = statistics.mean(r["served"] / r["requests"] for r in runs)
    served, wrong = sum(r["served"] for r in runs), sum(len(r["wrong"]) for r in runs)
    cells = [name, f"{share:.1%}", f"{wrong / served:.1%}" if served else "none served"]
    for same in (True, False):
        seen = sum(r["seen"][same] for r in runs)
        said = sum(r["said_same"][same] for r in runs)
        cells.append(f"{said / seen:.0%}" if seen else "")
    return "| " + " | ".join(cells) + " |"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step", choices=("record", "embed", "replay", "judge"))
    ap.add_argument("--answers", default="answers.jsonl", help="JSON lines file with the model's answers")
    ap.add_argument("--vectors", help="replay: compare by meaning, with the vectors that embed wrote here")
    ap.add_argument("--pairs", type=int, default=300, help="judge: question pairs to ask the model about")
    ap.add_argument("--questions", default=QUESTIONS, help="BANKING77 CSV: an https URL or a file")
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--orders", type=int, default=5, help="random orders to average over")
    ap.add_argument("--jobs", type=int, default=os.cpu_count(), help="processes to replay with")
    ap.add_argument("--sample", type=int, metavar="N",
                    help="with --show: N random served pairs instead, right and wrong")
    ap.add_argument("--show", type=float, metavar="THRESHOLD", help="list the pairs this threshold gets wrong")
    args = ap.parse_args()
    if args.step == "record":
        asyncio.run(record(args))
        return
    if args.step == "embed":
        if not args.vectors:
            ap.error("embed needs --vectors")
        asyncio.run(embed(args))
        return
    if args.step == "judge":
        asyncio.run(ask_judge(args))
        return
    questions, answers = load_questions(args.questions), load_answers(args.answers)
    if args.show is not None:
        run = replay(questions, answers, 0, threshold=args.show, vectors=args.vectors)
        pairs = run["wrong"]
        if args.sample:
            pairs = random.Random(1).sample(run["pairs"], min(args.sample, len(run["pairs"])))
        for sim, question, original in sorted(pairs):
            print(f"{sim:.2f}  {question!r} ({questions[question]})\n"
                  f"      got the answer to {original!r} ({questions[original]})")
        return
    print(f"{len(answers)} questions, {args.orders} random orders\n")
    print("| policy | calls saved | served answers that were wrong | judge says same, same intent |"
          " judge says same, other intent |\n|---|---|---|---|---|")
    thresholds = (0.95, 0.9, 0.85, 0.8, 0.75, 0.7)
    if args.vectors:
        thresholds = (0.98, 0.97, 0.96, 0.95, 0.94, 0.92, 0.9, 0.88, 0.85, 0.8)
    policies = [(f"fixed {t:.2f}", {"threshold": t}) for t in thresholds]
    policies += [(f"learned, {j}, at most {e:.0%} wrong", {"max_error": e, "judge": j})
                 for j in (*JUDGES, HUMAN) for e in (0.02, 0.05, 0.1)]
    with ProcessPoolExecutor(args.jobs) as pool:
        waiting = [(name, [pool.submit(replay, questions, answers, seed, vectors=args.vectors, **options)
                           for seed in range(args.orders)]) for name, options in policies]
        for name, runs in waiting:
            print(row(name, [r.result() for r in runs]), flush=True)


if __name__ == "__main__":
    main()
