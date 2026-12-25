"""Chat requests for several answers at once (``n`` > 1)."""

from fastapi.testclient import TestClient

from posteriorcache.gateway.app import create_app
from posteriorcache.gateway.backends import MockBackend, answer_count

ASK = {"model": "m", "messages": [{"role": "user", "content": "Name a colour"}], "max_tokens": 8}


def texts(response):
    return [c["message"]["content"] for c in response["choices"]]


def test_answer_count_reads_only_real_counts():
    assert [answer_count({"n": n}) for n in (3, 1, 0, -2, None, "2", True, 2.0)] == [3, 1, 1, 1, 1, 1, 1, 1]
    assert answer_count({}) == 1
    assert answer_count({"n": 10**9}) == 128  # never loops on a client's number


def test_mock_backend_sends_different_answers_and_counts_their_tokens():
    client = TestClient(create_app(MockBackend(time_scale=0)))
    out = client.post("/v1/chat/completions", json={**ASK, "n": 3}).json()
    assert len(set(texts(out))) == 3
    assert out["usage"]["completion_tokens"] == 24
