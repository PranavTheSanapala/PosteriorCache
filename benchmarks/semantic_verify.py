"""Fixed semantic-cache thresholds vs. the verified (learned) threshold.

A support assistant gets two kinds of traffic through the gateway:

* **faq**: 48 intents ("How do I reset my password?", "How do I export my
  invoices?", ...) asked in many wordings (typos, filler, "how can I" vs "how
  do I"). Different intents share the template, so "reset my password" and
  "reset my email" are lexically close but need different answers.
* **units**: 120 conversions ("convert 5 km to miles"). Rewordings are mostly
  case and punctuation, but "5 km to miles" vs "15 km to miles" vs "5 miles
  to km" are near-duplicates with different answers.

Intents are drawn Zipf(1.1); 8,000 requests. An exact-match cache sits in
front (as in the gateway), so only reworded or new prompts reach the
semantic cache. Each candidate a policy serves is checked against the true
answer for the request: a different answer is a *wrong hit*.

Policies: fixed cosine thresholds, and ``VerifiedThreshold`` with error
budgets of 1%, 2% and 5% (labels come only from backend answers the gateway
gets anyway, plus a 2% audit of confident hits). Runs in a few seconds.

``--judges`` adds a table of verifier judges (how a cached answer is
compared with the backend's fresh one to label a candidate), with the
backend answering deterministically and with every answer sampled from
several wordings, as an LLM at temperature > 0 does. Label accuracy is
scored against the true intents.

``--restart`` adds a further table: the gateway restarts halfway through and
the semantic cache comes back cold, with entries only (verifier labels at
weight 0) or with entries and labels (``<snapshot>.semantic``).

Usage: python benchmarks/semantic_verify.py [--seed 0] [--requests 8000] [--judges] [--restart]
"""

from __future__ import annotations

import argparse
import os
import random
import tempfile

from posteriorcache.gateway.semantic import SemanticCache
from posteriorcache.gateway.verified import VerifiedThreshold, make_judge, response_text

VERBS = ["reset", "change", "export", "delete", "update", "recover"]
OBJECTS = ["password", "email", "invoices", "profile photo", "billing address",
           "two-factor settings", "username", "payment card"]
UNITS = [("km", "miles", 0.621371), ("miles", "km", 1.609344), ("kg", "lb", 2.204623),
         ("lb", "kg", 0.453592), ("celsius", "fahrenheit", None), ("fahrenheit", "celsius", None)]


def faq_intents():
    return [("faq", v, o) for v in VERBS for o in OBJECTS]


def unit_intents():
    return [("units", n, i) for n in range(1, 21) for i in range(len(UNITS))]


FAQ_STYLES = [
    "Open Settings, choose {o}, then press {v}. Done in {k} steps.",
    "Go to Settings > {o} and tap {v}; it takes {k} steps.",
    "To {v} your {o}: open Settings, pick {o}, select {v}. That's {k} steps in total.",
    "Sure! In Settings, find {o} and click {v} ({k} steps).",
]
UNIT_STYLES = ["{n} {a} is {x} {b}.", "That's {x} {b}.", "{n} {a} = {x} {b}",
               "About {x} {b}.", "Converting {n} {a} gives {x} {b}."]


def answer_text(intent, rng: random.Random | None = None) -> str:
    """The backend's answer. With ``rng`` it is sampled from several
    wordings, as an LLM at temperature > 0 would answer."""
    if intent[0] == "faq":
        _, verb, obj = intent
        style = rng.choice(FAQ_STYLES) if rng is not None else FAQ_STYLES[0]
        return style.format(o=obj, v=verb, k=VERBS.index(verb) + 2)
    _, n, i = intent
    a, b, k = UNITS[i]
    if k is not None:
        value = n * k
    elif a == "celsius":
        value = n * 9 / 5 + 32
    else:
        value = (n - 32) * 5 / 9
    style = rng.choice(UNIT_STYLES) if rng is not None else UNIT_STYLES[0]
    return style.format(n=n, a=a, b=b, x=f"{value:.2f}")


def wording(intent, rng: random.Random) -> str:
    if intent[0] == "faq":
        _, verb, obj = intent
        templates = [
            "How do I {v} my {o}?", "how do i {v} my {o}", "How can I {v} my {o}?",
            "Hi, how do I {v} my {o} please?", "I want to {v} my {o}, how?",
            "What's the way to {v} my {o}?", "how do I {v} the {o} on my account",
        ]
        text = rng.choice(templates).format(v=verb, o=obj)
        if rng.random() < 0.2:  # a typo
            j = rng.randrange(len(text) - 1)
            text = text[:j] + text[j + 1:]
        return text
    _, n, i = intent
    a, b, _ = UNITS[i]
    templates = ["convert {n} {a} to {b}", "Convert {n} {a} to {b}?", "{n} {a} in {b}",
                 "how many {b} is {n} {a}", "convert {n} {a} into {b} please"]
    return rng.choice(templates).format(n=n, a=a, b=b)


def chat(text: str) -> dict:
    return {"model": "m", "temperature": 0, "messages": [{"role": "user", "content": text}]}


def reply(text: str) -> dict:
    return {"choices": [{"message": {"role": "assistant", "content": text}}]}


def zipf_sampler(items, s: float, rng: random.Random):
    weights = [1 / (k + 1) ** s for k in range(len(items))]
    order = items[:]
    rng.shuffle(order)
    return lambda: rng.choices(order, weights)[0]


class LabelAudit:
    """Wraps a judge and scores its labels against the true intents."""

    def __init__(self, judge, intent_of: dict[str, tuple]):
        self.judge = judge
        self.name = getattr(judge, "name", "judge")
        self.intent_of = intent_of
        self.uses_prompts = getattr(judge, "uses_prompts", False)
        self.counts = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}

    def __call__(self, a, b, *prompts) -> bool:
        ok = self.judge(a, b, *prompts)
        same = self.intent_of.get(response_text(a)) == self.intent_of.get(response_text(b))
        self.counts[("t" if ok == same else "f") + ("p" if ok else "n")] += 1
        return ok


def make_cache(policy: str, value: float, seed: int, judge=None) -> SemanticCache:
    if policy == "fixed":
        return SemanticCache(threshold=value)
    return SemanticCache(verifier=VerifiedThreshold(
        max_error=value, min_sim=0.6, audit_rate=0.02, rng=random.Random(seed + 1), judge=judge))


def run(policy: str, value: float, n: int, seed: int, restart: str | None = None,
        judge: str | None = None, paraphrase: bool = False) -> dict:
    """``restart``: None, "cold", "entries" or "labels" (restart at n // 2).
    ``paraphrase``: the backend words each answer differently per call;
    ``judge`` picks the verifier's judge by name (see make_judge)."""
    rng = random.Random(seed)
    answer_rng = random.Random(seed + 99) if paraphrase else None
    intent_of: dict[str, tuple] = {}
    audit = LabelAudit(make_judge(judge or "anchored"), intent_of)
    cache = make_cache(policy, value, seed, judge=audit)
    draw = {"faq": zipf_sampler(faq_intents(), 1.1, rng), "units": zipf_sampler(unit_intents(), 1.1, rng)}
    exact: dict[str, str] = {}
    out = {c: {"requests": 0, "exact": 0, "semantic": 0, "wrong": 0, "backend": 0, "late": 0}
           for c in draw}
    late_semantic = 0
    for step in range(n):
        if restart is not None and step == n // 2:
            fresh = make_cache(policy, value, seed + 7, judge=audit)
            if restart != "cold":
                with tempfile.TemporaryDirectory() as tmp:
                    path = os.path.join(tmp, "snapshot.semantic")
                    cache.save(path)
                    fresh.load(path, verifier_weight=1.0 if restart == "labels" else 0.0)
            cache = fresh
        cat = "faq" if rng.random() < 0.5 else "units"
        intent = draw[cat]()
        text = wording(intent, rng)
        row = out[cat]
        row["requests"] += 1
        if text in exact:
            row["exact"] += 1
            continue
        hit = cache.get(chat(text), category=cat)
        if hit is not None:
            row["semantic"] += 1
            late_semantic += step >= n // 2
            served = hit[0]["choices"][0]["message"]["content"]
            row["wrong"] += intent_of[served] != intent
            continue
        row["backend"] += 1
        row["late"] += step >= n // 2
        truth = answer_text(intent, answer_rng)
        intent_of[truth] = intent
        exact[text] = truth
        cache.put(chat(text), reply(truth))
    out["late_semantic"] = late_semantic
    out["labels"] = dict(audit.counts)
    if cache.verifier is not None:
        out["thresholds"] = cache.verifier.thresholds()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--requests", type=int, default=8000)
    ap.add_argument("--judges", action="store_true", help="also compare verifier judges")
    ap.add_argument("--restart", action="store_true", help="also compare restarts at the halfway point")
    args = ap.parse_args()
    policies = [("fixed", t) for t in (0.75, 0.8, 0.85, 0.9, 0.95)] + [
        ("verified", e) for e in (0.01, 0.02, 0.05)]
    print(f"{args.requests} requests, 50% faq / 50% units, Zipf(1.1), seed {args.seed}\n")
    print("| policy | backend calls | 2nd-half calls | semantic hits | wrong hits | faq wrong | units wrong |"
          " learned threshold (faq / units) |")
    print("|---|---|---|---|---|---|---|---|")
    for policy, value in policies:
        r = run(policy, value, args.requests, args.seed)
        faq, units = r["faq"], r["units"]
        total = args.requests
        backend = faq["backend"] + units["backend"]
        sem = faq["semantic"] + units["semantic"]
        wrong = faq["wrong"] + units["wrong"]
        name = f"fixed {value:.2f}" if policy == "fixed" else f"verified, max error {value:.0%}"
        th = r.get("thresholds")
        th_s = " / ".join(str(th.get(c) or "none") for c in ("faq", "units")) if th else "-"
        late = faq["late"] + units["late"]
        print(f"| {name} | {backend} ({backend / total:.1%}) | {late} | {sem / total:.1%} |"
              f" {wrong / total:.2%} | {faq['wrong'] / max(1, faq['requests']):.2%} |"
              f" {units['wrong'] / max(1, units['requests']):.2%} | {th_s} |")
    if args.judges:
        print_judges(args)
    if args.restart:
        print_restart(args)


def print_judges(args) -> None:
    print("\nVerifier judges (max error 2%)\n")
    print("| backend answers | judge | backend calls | 2nd-half calls | semantic hits | wrong hits |"
          " label accuracy | false 'agree' labels | learned threshold (faq / units) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for paraphrase in (False, True):
        for judge in ("jaccard", "embedding", "idf", "anchored"):
            r = run("verified", 0.02, args.requests, args.seed, judge=judge, paraphrase=paraphrase)
            faq, units, lab = r["faq"], r["units"], r["labels"]
            total = sum(lab.values())
            th = r["thresholds"]
            th_s = " / ".join(str(th.get(c) or "none") for c in ("faq", "units"))
            print(f"| {'sampled wordings' if paraphrase else 'deterministic'} | {judge} |"
                  f" {faq['backend'] + units['backend']} | {faq['late'] + units['late']} |"
                  f" {(faq['semantic'] + units['semantic']) / args.requests:.1%} |"
                  f" {faq['wrong'] + units['wrong']} | {(lab['tp'] + lab['tn']) / max(1, total):.1%} |"
                  f" {lab['fp']} of {total} | {th_s} |")


def print_restart(args) -> None:
    print(f"\nRestart at request {args.requests // 2} (verified, max error 2%; exact cache kept warm)\n")
    print("| semantic cache after restart | 2nd-half backend calls | 2nd-half semantic hits | wrong hits (whole run) |"
          " thresholds at end (faq / units) |")
    print("|---|---|---|---|---|")
    base = run("verified", 0.02, args.requests, args.seed)
    rows = [("no restart", base)] + [
        (label, run("verified", 0.02, args.requests, args.seed, restart=mode))
        for label, mode in (("cold (lost)", "cold"), ("entries, labels relearned (weight 0)", "entries"),
                            ("entries + verifier labels", "labels"))
    ]
    for label, r in rows:
        late = r["faq"]["late"] + r["units"]["late"]
        sem = r["faq"]["semantic"] + r["units"]["semantic"]
        wrong = r["faq"]["wrong"] + r["units"]["wrong"]
        th = r["thresholds"]
        th_s = " / ".join(str(th.get(c) or "none") for c in ("faq", "units"))
        print(f"| {label} | {late} | {r['late_semantic']} | {wrong} | {th_s} |")


if __name__ == "__main__":
    main()
