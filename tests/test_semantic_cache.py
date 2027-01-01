import json
import random

import pytest

from softmaxx.gateway.semantic import NgramEmbedder, SemanticCache, cosine, split_request


def body(text, system="You are helpful.", model="m"):
    return {
        "model": model,
        "temperature": 0,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": text}],
    }


def test_embedder_similarity_orders_sensibly():
    e = NgramEmbedder()
    a = e("How do I reset my password?")
    b = e("how do i reset my password")
    c = e("What is the capital of France?")
    assert cosine(a, a) == pytest.approx(1.0)
    assert cosine(a, b) > 0.95
    assert cosine(a, c) < 0.3


def test_near_duplicate_hits_and_unrelated_misses():
    cache = SemanticCache(threshold=0.85)
    cache.put(body("How do I reset my password?"), {"answer": "reset"})
    hit = cache.get(body("how do I reset my pasword"))
    assert hit is not None and hit[0] == {"answer": "reset"} and hit[1] >= 0.85
    assert cache.get(body("How do I delete my account?")) is None


def test_different_context_never_matches():
    cache = SemanticCache(threshold=0.5)
    cache.put(body("hello there"), {"a": 1})
    assert cache.get(body("hello there", system="You are a pirate.")) is None
    assert cache.get(body("hello there", model="other")) is None


def test_only_plain_user_turns_are_handled():
    assert split_request({"messages": [{"role": "assistant", "content": "x"}]}) is None
    assert split_request({"messages": [{"role": "user", "content": [{"type": "text"}]}]}) is None


def test_lru_bound():
    cache = SemanticCache(max_entries=2)
    for q in ("alpha question", "beta question", "gamma question"):
        cache.put(body(q), {"q": q})
    assert len(cache) == 2
    assert cache.get(body("alpha question")) is None


def about(*parts):
    """A user message made of content parts; plain strings are text."""
    content = [{"type": "text", "text": p} if isinstance(p, str) else p for p in parts]
    return {"model": "m", "messages": [{"role": "user", "content": content}]}


def picture(name, **options):
    return {"type": "image_url", "image_url": {"url": f"https://x/{name}.png", **options}}


ASKED, REWORDED = "What does this chart show for March?", "what does this chart show for march"


def test_reworded_question_hits_only_about_the_same_image():
    cache = SemanticCache(threshold=0.9)
    cache.put(about(picture("a"), ASKED), {"id": "a"})
    assert cache.get(about(picture("a"), REWORDED))[0] == {"id": "a"}
    for other in (
        about(picture("b"), REWORDED),
        about(picture("a", detail="low"), REWORDED),
        about(picture("a"), picture("b"), REWORDED),
        about(REWORDED, picture("a")),
        about(REWORDED),
    ):
        assert cache.get(other) is None


def test_text_parts_match_plain_strings():
    plain = {"model": "m", "messages": [{"role": "user", "content": f"{ASKED}\nBe brief."}]}
    assert split_request(about(ASKED, "Be brief.")) == split_request(plain)


def test_options_on_a_text_part_keep_requests_apart():
    marked = {"type": "text", "text": ASKED, "cache_control": {"type": "ephemeral"}}
    assert split_request(about(marked))[0] != split_request(about(ASKED))[0]


def test_an_image_without_a_question_is_not_handled():
    assert split_request(about(picture("a"))) is None


def test_documents_must_match_exactly_and_only_the_question_is_compared():
    def split(content):
        return split_request({"model": "m", "messages": [{"role": "user", "content": content}]})

    terms = "<document>\nPay in 30 days. </document> is a tag.\n</document>"
    key, question = split(f"{terms}\nWhen do I pay?")
    assert question == "When do I pay?"
    assert split(f"{terms}\nWhen must I pay?")[0] == key
    assert split([{"type": "text", "text": terms}, {"type": "text", "text": "When do I pay?"}]) == (key, question)
    assert split(f"{terms.replace('30', '60')}\nWhen do I pay?")[0] != key
    assert split("When do I pay?")[0] != key
    assert split(terms) is None


def test_different_questions_about_a_long_document_are_not_mixed_up():
    cache = SemanticCache(threshold=0.9)
    words = " ".join(f"clause{i}" for i in range(500))

    def ask(question):
        content = f"<document>\n{words}\n</document>\n{question}"
        return {"model": "m", "messages": [{"role": "user", "content": content}]}

    cache.put(ask("Who signed it?"), {"id": "signed"})
    assert cache.get(ask("When does it end?")) is None
    assert cache.get(ask("Who signed it?"))[0] == {"id": "signed"}


def test_indexed_search_finds_what_comparing_with_every_entry_finds():
    rng = random.Random(3)
    words = "card pin reset change lost top up transfer fee my the how do i when".split()
    embed = NgramEmbedder()
    cache = SemanticCache(threshold=0.6, max_entries=150)
    kept: dict[str, dict] = {}  # what an LRU of 150 holds
    found = 0
    for _ in range(600):
        text = " ".join(rng.choices(words, k=rng.randint(2, 6)))
        best = max((cosine(embed(text), v) for v in kept.values()), default=0.0)
        hit = cache.get(body(text))
        if best >= 0.6:
            found += 1
            assert hit is not None and hit[1] == best
            served = hit[0]["answer"]
            assert cosine(embed(text), embed(served)) == best
            kept[served] = kept.pop(served)
        else:
            assert hit is None
        cache.put(body(text), {"answer": text})
        kept.pop(text, None)
        kept[text] = embed(text)
        if len(kept) > 150:
            del kept[next(iter(kept))]
    assert found > 100
    assert len(cache) == 150


def test_an_answer_changed_after_it_was_cached_stays_as_it_was():
    cache = SemanticCache(threshold=0.9)
    answer = {"usage": {"prompt_tokens": 5}}
    cache.put(body("How do I reset my password?"), answer)
    answer["usage"]["prompt_tokens"] = 0
    served, _ = cache.get(body("how do i reset my password"))
    assert served == {"usage": {"prompt_tokens": 5}}
    served.clear()
    assert cache.get(body("how do i reset my password"))[0] == {"usage": {"prompt_tokens": 5}}


def test_snapshot_round_trip_keeps_live_entries(tmp_path):
    path = tmp_path / "s"
    cache = SemanticCache(threshold=0.9)
    cache.put(body("How do I reset my password?"), {"a": 1})
    assert cache.save(path) == 1
    restored = SemanticCache(threshold=0.9)
    restored.put(body("convert 5 km to miles"), {"a": 2})
    assert restored.load(path) == 1 and len(restored) == 2
    assert restored.get(body("how do i reset my password"))[0] == {"a": 1}
    assert restored.get(body("convert 5 km to miles"))[0] == {"a": 2}


def test_snapshot_written_when_thresholds_were_learned_still_loads(tmp_path):
    cache = SemanticCache(threshold=0.9)
    cache.put(body("hello there"), {"a": 1})
    cache.save(tmp_path / "s")
    header, entries = (tmp_path / "s").read_text().split("\n", 1)
    learned = {"min_sim": 0.7, "bin_width": 0.02, "bins": [["faq", 10, 5, 0]]}
    (tmp_path / "old").write_text(json.dumps({**json.loads(header), "verifier": learned}) + "\n" + entries)
    assert SemanticCache(threshold=0.9).load(tmp_path / "old") == 1


def test_missing_and_foreign_snapshots(tmp_path):
    assert SemanticCache().load(tmp_path / "missing") == 0
    (tmp_path / "bad").write_text('{"version": 9}\n')
    with pytest.raises(ValueError):
        SemanticCache().load(tmp_path / "bad")


def test_snapshot_trims_to_capacity(tmp_path):
    cache = SemanticCache(threshold=0.9)
    for i in range(5):
        cache.put(body(f"question number {i}"), {"a": i})
    cache.save(tmp_path / "s")
    small = SemanticCache(threshold=0.9, max_entries=3)
    assert small.load(tmp_path / "s") == 3
    assert small.get(body("question number 4")) is not None
    assert small.get(body("question number 0")) is None


def test_questions_with_different_numbers_never_match():
    cache = SemanticCache(threshold=0.5)
    cache.put(body("My order #100123 shows status 3, why?"), {"a": 1})
    assert cache.get(body("My order #100124 shows status 3, why?")) is None
    assert cache.get(body("my order 100123 shows status 3 why")) is not None


def test_a_file_from_before_that_rule_does_not_bring_the_old_matches_back(tmp_path):
    cache = SemanticCache(threshold=0.5)
    question = body("Where is order 1041?")
    cache.put(question, {"a": 1})
    path = tmp_path / "semantic.jsonl"
    cache.save(path)
    header, line = path.read_text().splitlines()
    entry = json.loads(line) | {"ctx": split_request(question)[0]}  # as it was stored then
    path.write_text(f"{header}\n{json.dumps(entry)}\n")
    restored = SemanticCache(threshold=0.5)
    restored.load(path)
    assert restored.get(body("Where is order 1042?")) is None
