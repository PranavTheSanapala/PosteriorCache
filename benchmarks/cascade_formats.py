"""Model cascade on JSON requests: confidence alone, or checking the reply too.

Every category sends half of its requests as plain questions and half with a
JSON schema. How often the small model's JSON matches the schema is measured,
not made up: Llama-3.2-1B without constrained decoding, from JSONSchemaBench
(https://arxiv.org/abs/2501.10868, table 4, "LM only"), one schema collection
per category. Made up: the small model answers 90% of plain questions well, its
logprobs show when it does not, and they show nothing about broken JSON. The
large model is always right. Token counts are fixed, so cost is routing only.

Usage: python benchmarks/cascade_formats.py > docs/results/cascade-formats.md
"""

from __future__ import annotations

import asyncio
import random

from softmaxx.gateway.cascade import CascadeBackend, current_category

COMPLIANCE = {  # schema collection: share of the small model's JSON that matches
    "GlaiveAI": 0.90,
    "GitHub easy": 0.65,
    "Kubernetes": 0.56,
    "GitHub medium": 0.38,
    "GitHub hard": 0.13,
}
PLAIN_QUALITY = 0.9
N = 5000
TOKENS = 400
SCHEMA = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}
AS_JSON = {"type": "json_schema", "json_schema": {"name": "n", "schema": SCHEMA, "strict": True}}


class Model:
    """Replies as the request's ``metadata`` says this model would."""

    def __init__(self, small: bool):
        self.small = small

    async def complete(self, body: dict) -> dict:
        good = body["metadata"]["small_is_good"] or not self.small
        as_json = "response_format" in body
        text = ('{"n": 1}' if good else '{"n": "one"}') if as_json else "an answer"
        logprob = -0.05 if good or as_json else -2.5
        return {
            "good": good,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "logprobs": {"content": [{"token": "t", "logprob": logprob}]},
                "finish_reason": "stop",
            }],
            "usage": {"total_tokens": TOKENS},
        }


class SharedPosterior(CascadeBackend):
    """One posterior per category, whatever format the request wants."""

    def _category(self, body: dict) -> str:
        return current_category.get()


def requests(seed: int = 0):
    rng = random.Random(seed)
    for _ in range(N):
        category = rng.choice(list(COMPLIANCE))
        as_json = rng.random() < 0.5
        good = rng.random() < (COMPLIANCE[category] if as_json else PLAIN_QUALITY)
        body = {"model": "auto", "messages": [], "metadata": {"small_is_good": good}}
        yield category, {**body, "response_format": AS_JSON} if as_json else body


def run(kind: type[CascadeBackend], ratio: float, **kwargs) -> tuple[CascadeBackend, float, float]:
    # No timing calls: a fixed number of them is a cost of short runs only.
    kwargs = {"time_large": 0, **kwargs}
    cascade = kind(Model(small=True), Model(small=False), cost_ratio=ratio, min_logprob=-1.0, **kwargs)
    valid, wanted = 0, 0

    async def go():
        nonlocal valid, wanted
        for category, body in requests():
            current_category.set(category)
            reply = await cascade.complete(body)
            if "response_format" in body:
                wanted += 1
                valid += reply["good"]

    asyncio.run(go())
    return cascade, valid / wanted, cascade.relative_cost() / (N * TOKENS)


SETUPS = {
    "large only": (CascadeBackend, {"policy": "large"}),
    "confidence only (before)": (SharedPosterior, {"check_formats": False}),
    "check, always try small": (CascadeBackend, {"policy": "cascade"}),
    "check, one posterior per category": (SharedPosterior, {}),
    "check, JSON has its own posterior": (CascadeBackend, {}),
}


def main() -> None:
    print("# Checking the small model's JSON in the cascade\n")
    print(f"{N} requests over {len(COMPLIANCE)} categories, half with a JSON schema. The small "
          "model's JSON matches the schema as often as Llama-3.2-1B's does in "
          "[JSONSchemaBench](https://arxiv.org/abs/2501.10868) without constrained decoding: "
          + ", ".join(f"{k} {v:.0%}" for k, v in COMPLIANCE.items())
          + ". Cost is relative to sending everything to the large model.\n")
    learned = {}
    for ratio in (0.1, 0.3, 0.5):
        print(f"## small model at {ratio:.0%} of the large one's price\n")
        print("| setup | JSON that matches the schema | cost | small tried | escalated |")
        print("|---|---|---|---|---|")
        for name, (kind, kwargs) in SETUPS.items():
            c, valid, cost = run(kind, ratio, **kwargs)
            learned = c.cascade_stats()["acceptance"]
            n = c.counts
            print(f"| {name} | {valid:.1%} | {cost:.1%} | {n['small_tried'] / N:.0%} "
                  f"| {n['escalated'] / N:.0%} |")
        print()
    print("Acceptance learned at 50%: " + ", ".join(f"{k} {v:.2f}" for k, v in learned.items()) + ".")


if __name__ == "__main__":
    main()
