import pytest

from posteriorcache.gateway.semantic import SemanticCache
from posteriorcache.gateway.verified import (
    AnchoredJudge,
    IdfJudge,
    VerifiedThreshold,
    embedding_equivalent,
    make_judge,
    numbers_agree,
    numbers_in,
    text_equivalent,
)


def answer(text):
    return {"choices": [{"message": {"role": "assistant", "content": text}}]}


def body(text):
    return {"model": "m", "messages": [{"role": "user", "content": text}]}


def test_numbers_normalised_and_subset_agrees():
    assert numbers_in("1,000.50 and 1000.5 and 7") == {"1000.5", "7"}
    assert numbers_agree("5 km is 3.11 miles.", "That's 3.11 miles.")
    assert not numbers_agree("That's 3.11 miles.", "That's 9.32 miles.")
    assert numbers_agree("no numbers", "none here either")


def test_jaccard_numbers_guard():
    loose = text_equivalent(0.5)
    strict = text_equivalent(0.5, numbers=True)
    a, b = answer("Done in 2 steps today."), answer("Done in 3 steps today.")
    assert loose(a, b)
    assert not strict(a, b)


def test_embedding_judge_uses_cosine_and_numbers():
    judge = embedding_equivalent(min_cosine=0.8)
    assert judge(answer("Paris is the capital of France."), answer("paris is the capital of france"))
    assert not judge(answer("It is 3.11 miles"), answer("It is 9.32 miles"))
    assert not judge(answer("Paris is the capital."), answer("Bananas grow on tall plants."))
    assert judge.name == "embedding"


def test_idf_judge_downweights_boilerplate():
    judge = IdfJudge(min_cosine=0.5, min_docs=4)
    corpus = [f"Open Settings, choose {o}, then press save." for o in
              ("email", "password", "username", "photo", "address", "card")]
    for text in corpus:
        judge.learn(text)
    # boilerplate shared by every answer counts for little: unweighted
    # cosine of these two is 6/7 = 0.86
    assert judge.similarity(corpus[0], corpus[1]) < 0.6
    assert judge.similarity(corpus[0], corpus[0]) == pytest.approx(1.0)
    # exact equality is required until min_docs answers were seen
    cold = IdfJudge(min_docs=100)
    assert not cold(answer("a b c"), answer("a b c d"))
    assert cold(answer("a b c"), answer("a b c"))


def test_anchored_judge_compares_what_differs_between_prompts():
    judge = AnchoredJudge()
    reset = answer("Go to Settings > password and tap reset.")
    reworded = answer("Sure! In Settings, find password and click reset (2 steps).")
    change = answer("Open Settings, choose password, then press change.")
    # a rewording of the prompt: any rewording of the answer agrees
    assert judge(reset, reworded, ("How do I reset my password?", "how can i reset my password please"))
    # the prompts differ in reset/change, and so do the answers
    assert not judge(reset, change, ("How do I reset my password?", "How do I change my password?"))
    # numbers still have to agree
    assert not judge(answer("That's 3.11 miles."), answer("That's 9.32 miles."),
                     ("convert 5 km to miles", "convert 15 km to miles"))
    # without prompts it falls back to the Jaccard judge
    assert judge(reset, answer("go to settings > password and tap reset"))
    assert not judge(reset, change)


def test_make_judge_names_and_cutoffs():
    for name in ("jaccard", "embedding", "idf", "anchored"):
        assert make_judge(name).name == name
    assert make_judge("idf", 0.4).min_cosine == 0.4
    with pytest.raises(ValueError):
        make_judge("llm")


def test_verifier_defaults_to_anchored_and_reports_judge():
    v = VerifiedThreshold()
    assert isinstance(v.judge, AnchoredJudge)
    assert v.stats()["judge"] == "anchored"
    assert VerifiedThreshold(judge=make_judge("jaccard")).stats()["judge"] == "jaccard"


def test_semantic_cache_passes_prompts_to_the_judge():
    seen = []

    class Recorder:
        name = "recorder"
        uses_prompts = True

        def __call__(self, a, b, prompts=None):
            seen.append(prompts)
            return True

    cache = SemanticCache(verifier=VerifiedThreshold(min_sim=0.5, judge=Recorder()))
    cache.put(body("How do I reset my password?"), answer("Tap reset."))
    assert cache.get(body("How can I reset my password?")) is None  # not confident yet
    cache.put(body("How can I reset my password?"), answer("Press reset."))
    assert seen == [("How do I reset my password?", "How can I reset my password?")]


def test_gateway_cli_judge_flags_and_metrics():
    from fastapi.testclient import TestClient

    from posteriorcache.gateway.__main__ import build_app, build_parser

    default = build_app(build_parser().parse_args(["--semantic-max-error", "0.02"]))
    assert isinstance(default.state.semantic.verifier.judge, AnchoredJudge)
    args = ["--semantic-max-error", "0.02", "--semantic-judge", "idf", "--semantic-judge-min-sim", "0.5"]
    app = build_app(build_parser().parse_args(args))
    judge = app.state.semantic.verifier.judge
    assert isinstance(judge, IdfJudge) and judge.min_cosine == 0.5
    with TestClient(app) as client:
        assert client.get("/stats").json()["semantic"]["verifier"]["judge"] == "idf"
        assert 'posteriorcache_semantic_judge_info{judge="idf"} 1' in client.get("/metrics").text
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--semantic-judge", "llm"])
