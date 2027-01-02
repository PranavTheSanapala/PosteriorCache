"""The arithmetic behind docs/results/cascade-real.md, on answers small enough to check by hand."""

import importlib.util
import sys
from pathlib import Path

import pytest

PATH = Path(__file__).resolve().parent.parent / "benchmarks" / "cascade_real.py"


@pytest.fixture(scope="module")
def bench():
    spec = importlib.util.spec_from_file_location("cascade_real", PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # its dataclass looks itself up there
    spec.loader.exec_module(mod)
    yield mod
    del sys.modules[spec.name]


def recorded(content, answer, tokens=100, logprob=-0.1, finish="stop"):
    return {"question": "q", "category": "gsm8k", "answer": answer, "response": {
        "usage": {"total_tokens": tokens},
        "choices": [{"finish_reason": finish, "message": {"content": content},
                     "logprobs": {"content": [{"logprob": logprob}]}}]}}


def again(*contents, finish="stop"):
    return {"prompt_tokens": 40, "samples": [
        {"content": c, "tokens": 60, "finish_reason": finish} for c in contents]}


def question(bench, small, others, answer=7.0, logprob=-0.1, finish="stop"):
    return bench.asked(recorded(small, answer, logprob=logprob, finish=finish),
                       recorded(f"Answer: {answer:g}", answer), again(*others))


def test_an_answer_that_comes_back_is_kept_and_another_is_sent_on(bench):
    rows = [question(bench, "Answer: 7", ["so Answer: 7"]), question(bench, "Answer: 8", ["Answer: 7"])]
    r = bench.ask_again(rows, asks=2, needed=2, ratio=0.1)
    assert r["correct"] == 1.0 and r["escalated"] == 0.5 and r["kept_right"] == 1.0
    # both questions paid for two small calls (0.1 each), one for the large call too
    assert r["cost"] == pytest.approx(0.2 + 0.5)


def test_the_same_mistake_twice_is_kept(bench):
    r = bench.ask_again([question(bench, "Answer: 8", ["Answer: 8"])], 2, 2, 0.1)
    assert r["correct"] == 0.0 and r["escalated"] == 0.0


def test_an_answer_that_was_cut_off_agrees_with_nothing(bench):
    cut = question(bench, "3 plus 4 is 7", ["Answer: 7"], finish="length")
    assert bench.ask_again([cut], 2, 2, 0.1)["escalated"] == 1.0


def test_every_choice_of_extra_answers_counts_the_same(bench):
    row = question(bench, "Answer: 7", ["Answer: 7", "Answer: 9"])
    assert bench.ask_again([row], 2, 2, 0.1)["escalated"] == 0.5
    assert bench.ask_again([row], 3, 2, 0.1)["escalated"] == 0.0
    assert bench.ask_again([row], 3, 3, 0.1)["escalated"] == 1.0


def test_what_the_same_money_buys_otherwise(bench):
    rows = [question(bench, "Answer: 8", ["Answer: 8"], logprob=-0.5),
            question(bench, "Answer: 7", ["Answer: 7"], logprob=-0.1)]
    # small only costs 0.1 and gets one of two right, large only costs 1 and gets both
    assert bench.by_coin(rows, 0.1, 0.1) == pytest.approx(0.5)
    assert bench.by_coin(rows, 0.55, 0.1) == pytest.approx(0.75)
    assert bench.by_coin(rows, 3.0, 0.1) == pytest.approx(1.0)
    # the bar can afford one large call, and the least sure answer is the wrong one
    assert bench.by_logprob(rows, 0.59, 0.1) == 0.5
    assert bench.by_logprob(rows, 0.61, 0.1) == 1.0
