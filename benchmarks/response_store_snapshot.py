"""Cost of keeping Responses API conversations across a gateway restart.

Fills the response store to its default size (10,000 responses) with
conversations of 1, 5, 20 and 50 turns (about 60 words asked and 150 words
answered per turn, no two alike), then saves and reloads it. ``full copy`` is
what the same snapshot would weigh if every response carried its whole
history instead of referring to messages already written.

Usage: python benchmarks/response_store_snapshot.py [--responses 10000]
"""

from __future__ import annotations

import argparse
import json
import os
import random
import tempfile
import time

from posteriorcache.gateway.responses import ResponseStore, chat_to_response

WORDS = [f"{a}{b}" for a in ("ka", "lo", "mi", "ren", "sto", "vu") for b in ("na", "ter", "sip", "dor", "el")]


def text(rng: random.Random, n: int) -> str:
    return " ".join(rng.choices(WORDS, k=n))


def fill(responses: int, turns: int, rng: random.Random) -> ResponseStore:
    store = ResponseStore(max_entries=responses)
    history: list[dict] = []
    for i in range(responses):
        if i % turns == 0:
            history = []
        answer = {
            "model": "m",
            "choices": [{"finish_reason": "stop",
                         "message": {"role": "assistant", "content": text(rng, 150)}}],
            "usage": {"prompt_tokens": 80, "completion_tokens": 200, "total_tokens": 280},
        }
        response = chat_to_response(answer, {"model": "m"}, f"resp_{i}", time.time())
        store.put(response, [*history, {"role": "user", "content": text(rng, 60)}])
        history = store.get(f"resp_{i}").conversation
    return store


def full_copy_bytes(store: ResponseStore) -> int:
    size: dict[int, int] = {}  # messages are shared, so measure each one once
    total = 0
    for entry in store._entries.values():
        total += len(json.dumps(entry.response, separators=(",", ":")))
        for m in entry.conversation:
            if id(m) not in size:
                size[id(m)] = len(json.dumps(m, separators=(",", ":"))) + 1
            total += size[id(m)]
    return total


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--responses", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    print("| Turns per conversation | Snapshot | Full copy | Save | Load |")
    print("| ---: | ---: | ---: | ---: | ---: |")
    for turns in (1, 5, 20, 50):
        store = fill(args.responses, turns, random.Random(args.seed))
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "responses")
            t0 = time.perf_counter()
            store.save(path)
            t1 = time.perf_counter()
            restored = ResponseStore(max_entries=args.responses)
            assert restored.load(path) == args.responses
            t2 = time.perf_counter()
            assert restored._entries == store._entries
            mb = os.path.getsize(path) / 1e6
        print(f"| {turns} | {mb:.1f} MB | {full_copy_bytes(store) / 1e6:.1f} MB "
              f"| {t1 - t0:.2f} s | {t2 - t1:.2f} s |")


if __name__ == "__main__":
    main()
