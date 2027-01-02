"""The cascade's checks on JSON and tool calls from the small model."""

import asyncio
import json

import pytest
from cascades import cascade_with_bar
from fastapi.testclient import TestClient

from softmaxx.gateway.__main__ import build_app, build_parser
from softmaxx.gateway.app import create_app
from softmaxx.gateway.cascade import CascadeBackend, current_category

SCHEMA = {"type": "object", "properties": {"seats": {"type": "integer"}}, "required": ["seats"]}
AS_JSON = {"response_format": {"type": "json_schema", "json_schema": {"name": "o", "schema": SCHEMA}}}
TOOLS = {"tools": [{"type": "function", "function": {"name": "book", "parameters": SCHEMA}}]}
GOOD, WRONG = '{"seats": 3}', '{"seats": "three"}'


class Scripted:
    """Always sends the same text or tool call, one character per chunk, sure
    of every token unless told otherwise."""

    def __init__(self, text=None, arguments=None, logprob=-0.05):
        self.text, self.arguments, self.logprob = text, arguments, logprob
        self.calls = self.sent = 0

    def _choice(self, **fields):
        return {"id": "x", "created": 0, "model": "m", "choices": [{"index": 0, **fields}]}

    async def complete(self, body):
        self.calls += 1
        message = {"role": "assistant", "content": self.text}
        if self.arguments is not None:
            function = {"name": "book", "arguments": self.arguments}
            message["tool_calls"] = [{"id": "c", "type": "function", "function": function}]
        lps = {"content": [{"token": "t", "logprob": self.logprob}]}
        out = self._choice(message=message, logprobs=lps, finish_reason=self._finish)
        return {**out, "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10}}

    @property
    def _finish(self):
        return "stop" if self.arguments is None else "tool_calls"

    async def stream(self, body):
        self.calls += 1
        deltas = [{"content": c} for c in self.text or ""]
        if self.arguments is not None:
            head = {"index": 0, "id": "c", "function": {"name": "book", "arguments": ""}}
            deltas.append({"tool_calls": [head]})
            deltas += [{"tool_calls": [{"index": 0, "function": {"arguments": c}}]} for c in self.arguments]
        for delta in deltas:
            self.sent += 1
            yield self._choice(delta=delta, logprobs={"content": [{"token": "t", "logprob": self.logprob}]})
        yield self._choice(delta={}, finish_reason=self._finish)


def cascade(small, **kwargs):
    kwargs.setdefault("policy", "cascade")
    return cascade_with_bar(small, Scripted(GOOD), **kwargs)


def body(**fields):
    return {"model": "auto", "messages": [{"role": "user", "content": "3 seats"}], **fields}


def ask(c, category="faq", **fields):
    async def go():
        current_category.set(category)
        return await c.complete(body(**fields))

    return asyncio.run(go())["choices"][0]["message"]


def stream(c, **fields):
    async def go():
        return [chunk async for chunk in c.stream(body(stream=True, **fields))]

    deltas = [ch["delta"] for chunk in asyncio.run(go()) for ch in chunk["choices"]]
    text = "".join(d.get("content") or "" for d in deltas)
    calls = [t["function"]["arguments"] for d in deltas for t in d.get("tool_calls") or []]
    return text, "".join(calls)


@pytest.mark.parametrize("text", ["Sure! 3 seats.", WRONG, f"```json\n{GOOD}\n```", '{"seats": 3'])
def test_confident_reply_in_the_wrong_format_escalates(text):
    c = cascade(Scripted(text))
    assert ask(c, **AS_JSON)["content"] == GOOD
    assert c.large.calls == 1 and c.counts["format_rejected"] == c.counts["escalated"] == 1
    # The same words are a fine answer when no format was asked for.
    assert ask(c)["content"] == text and c.large.calls == 1


def test_valid_json_is_kept():
    c = cascade(Scripted(GOOD))
    assert ask(c, **AS_JSON)["content"] == GOOD
    assert c.large.calls == 0 and c.counts["format_rejected"] == 0


def test_unsure_reply_is_not_counted_as_a_format_problem():
    c = cascade(Scripted("Sure!", logprob=-4.0))
    ask(c, **AS_JSON)
    assert c.counts["escalated"] == 1 and c.counts["format_rejected"] == 0


def test_small_model_may_call_tools():
    c = cascade(Scripted(arguments=GOOD))
    assert ask(c, **TOOLS)["tool_calls"][0]["function"]["arguments"] == GOOD
    assert c.large.calls == 0
    c = cascade(Scripted(arguments=WRONG))
    assert "tool_calls" not in ask(c, **TOOLS)
    assert c.large.calls == 1 and c.counts["format_rejected"] == 1


def test_json_and_tools_have_their_own_posteriors():
    c = cascade(Scripted("Sure!"), policy="posterior", cost_ratio=0.2)
    for _ in range(60):
        ask(c, **AS_JSON)
    # Bad at JSON: no longer asked for it. Still asked everything else.
    assert c.small.calls < 30
    for _ in range(20):
        ask(c)
        ask(c, **TOOLS)
    acceptance = c.cascade_stats()["acceptance"]
    assert acceptance["faq:json"] < 0.2 < 0.8 < min(acceptance["faq"], acceptance["faq:tools"])


@pytest.mark.parametrize("switch", [{"check_formats": False}, {"policy": "small"}])
def test_checks_can_be_off(switch):
    c = cascade(Scripted(WRONG), stream_commit_tokens=2, **switch)
    assert ask(c, **AS_JSON)["content"] == WRONG
    assert stream(c, **AS_JSON)[0] == WRONG
    assert c.large.calls == 0 and c.counts["stream_committed"] == 1


def test_streamed_json_is_checked_before_the_client_sees_any():
    c = cascade(Scripted(WRONG), stream_commit_tokens=2)
    assert stream(c, **AS_JSON)[0] == GOOD
    assert c.counts["format_rejected"] == 1 and c.counts["stream_committed"] == 0
    c = cascade(Scripted(GOOD), stream_commit_tokens=2)
    assert stream(c, **AS_JSON)[0] == GOOD and c.large.calls == 0


def test_streamed_chatter_is_cut_off_at_the_first_character():
    c = cascade(Scripted("  Sure, here is the JSON you asked for"), stream_commit_tokens=16)
    assert stream(c, **AS_JSON)[0] == GOOD
    assert c.small.sent == 3 and c.counts["stream_aborted"] == 1
    # Without tools, that is: here the text only leads up to a call.
    c = cascade(Scripted("Booking.", arguments=GOOD), stream_commit_tokens=16)
    assert stream(c, **AS_JSON, **TOOLS) == ("Booking.", GOOD) and c.large.calls == 0


def test_unsure_streamed_json_is_still_cut_off_early():
    c = cascade(Scripted(GOOD, logprob=-4.0), stream_commit_tokens=2)
    assert stream(c, **AS_JSON)[0] == GOOD
    assert c.small.sent == 2 and c.counts["format_rejected"] == 0


def test_streamed_tool_call_is_checked():
    c = cascade(Scripted(arguments=WRONG), stream_commit_tokens=2)
    assert stream(c, **TOOLS) == (GOOD, "")
    c = cascade(Scripted(arguments=GOOD), stream_commit_tokens=2)
    assert stream(c, **TOOLS) == ("", GOOD) and c.large.calls == 0


def test_gateway_never_caches_the_rejected_reply():
    c = cascade(Scripted(WRONG))
    client = TestClient(create_app(c))
    # Through the Anthropic API, whose schema becomes a response_format.
    ask_order = {"model": "auto", "max_tokens": 50, "temperature": 0,
                 "messages": [{"role": "user", "content": "3 seats"}],
                 "output_config": {"format": {"type": "json_schema", "schema": SCHEMA}}}
    for _ in range(2):
        r = client.post("/v1/messages", json=ask_order)
        assert json.loads(r.json()["content"][0]["text"]) == {"seats": 3}
    assert r.headers["x-softmaxx"] == "hit" and c.small.calls == c.large.calls == 1
    text = client.get("/metrics").text
    assert "softmaxx_cascade_format_rejected_total 1" in text
    assert 'softmaxx_cascade_acceptance{category="default:json"}' in text


@pytest.mark.parametrize("flags, checks", [([], True), (["--cascade-trust-formats"], False)])
def test_cli_flag(flags, checks):
    app = build_app(build_parser().parse_args(["--cascade-small", "mock", "--cascade-min-logprob", "-1", *flags]))
    assert TestClient(app).get("/stats").json()["cascade"]["check_formats"] is checks


# Without --cascade-min-logprob nothing can tell a bad small answer in free text.


@pytest.mark.parametrize("policy", ["posterior", "cascade"])
def test_free_text_goes_to_the_large_model_by_default(policy):
    c = CascadeBackend(Scripted("small"), Scripted("large"), policy=policy)
    assert ask(c)["content"] == "large"
    assert stream(c)[0] == "large"
    assert c.small.calls == 0
    st = c.cascade_stats()
    assert st["unchecked"] == st["direct_large"] == 2 and st["small_tried"] == 0
    assert st["acceptance"] == {}  # it says nothing about the small model


@pytest.mark.parametrize("asked", [ask, lambda c, **f: {"content": stream(c, **f)[0]}])
def test_json_is_tried_on_the_small_model_by_default(asked):
    c = CascadeBackend(Scripted(GOOD, logprob=-4.0), Scripted("large"))
    assert asked(c, **AS_JSON)["content"] == GOOD  # it matches, however unsure
    assert c.large.calls == 0
    c = CascadeBackend(Scripted(WRONG), Scripted(GOOD))
    assert asked(c, **AS_JSON)["content"] == GOOD
    assert c.counts["format_rejected"] == c.large.calls == 1


def test_by_default_only_a_tool_call_is_kept_when_tools_are_offered():
    c = CascadeBackend(Scripted(arguments=GOOD), Scripted("large"))
    assert ask(c, **TOOLS)["tool_calls"] and stream(c, **TOOLS) == ("", GOOD)
    assert c.large.calls == 0
    c = CascadeBackend(Scripted("I would rather not."), Scripted("large"))
    assert ask(c, **TOOLS)["content"] == "large"
    assert stream(c, **TOOLS)[0] == "large"


def test_your_own_check_or_the_small_policy_judges_free_text():
    c = CascadeBackend(Scripted("42"), Scripted("large"), accept=lambda r: "42" in str(r))
    assert ask(c)["content"] == "42"
    c = CascadeBackend(Scripted("small"), Scripted("large"), policy="small")
    assert ask(c)["content"] == "small"


def test_an_early_commit_needs_a_bar():
    with pytest.raises(ValueError, match="needs min_logprob"):
        CascadeBackend(Scripted(), Scripted(), stream_commit_tokens=8)
    flags = ["--cascade-small", "mock", "--cascade-stream-commit", "8"]
    with pytest.raises(SystemExit, match="--cascade-min-logprob"):
        build_app(build_parser().parse_args(flags))


def test_metrics_count_what_nothing_could_check():
    app = build_app(build_parser().parse_args(["--cascade-small", "mock", "--mock-time-scale", "0"]))
    with TestClient(app) as client:
        client.post("/v1/chat/completions", json=body()).raise_for_status()
        assert client.get("/stats").json()["cascade"]["unchecked"] == 1
        assert "softmaxx_cascade_unchecked_total 1" in client.get("/metrics").text
