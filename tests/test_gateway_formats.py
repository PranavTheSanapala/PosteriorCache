import time

import pytest

from posteriorcache.gateway.formats import (
    cannot_be_json,
    format_problem,
    parse_json,
    schema_problem,
)

ORDER = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "minLength": 1},
        "seats": {"type": "integer", "minimum": 1},
        "class": {"enum": ["economy", "business"]},
        "notes": {"type": ["string", "null"]},
        "legs": {"type": "array", "items": {"$ref": "#/$defs/leg"}, "maxItems": 2},
    },
    "required": ["name", "seats"],
    "additionalProperties": False,
    "$defs": {"leg": {"type": "object", "required": ["to"], "properties": {"to": {"type": "string"}}}},
}


@pytest.mark.parametrize("extra", [
    {}, {"seats": 2.0}, {"class": "business"}, {"notes": None}, {"legs": [{"to": "SFO"}]},
])
def test_values_that_match(extra):
    assert schema_problem({"name": "Ada", "seats": 3, **extra}, ORDER) is None


@pytest.mark.parametrize("value, where", [
    ([], "$ is not of type object"),
    ({"name": "Ada"}, "$.seats is missing"),
    ({"name": "Ada", "seats": "3"}, "$.seats is not of type integer"),
    ({"name": "Ada", "seats": True}, "$.seats is not of type integer"),
    ({"name": "Ada", "seats": 2.5}, "$.seats is not of type integer"),
    ({"name": "Ada", "seats": 0}, "$.seats is outside minimum"),
    ({"name": "", "seats": 1}, "$.name is shorter than minLength"),
    ({"name": "Ada", "seats": 1, "class": "first"}, "$.class is not one of"),
    ({"name": "Ada", "seats": 1, "vip": True}, "$.vip is not allowed"),
    ({"name": "Ada", "seats": 1, "legs": [{"to": "SFO"}, {}]}, "$.legs[1].to is missing"),
    ({"name": "Ada", "seats": 1, "legs": [{"to": "x"}] * 3}, "$.legs is longer than maxItems"),
])
def test_values_that_do_not_match(value, where):
    assert schema_problem(value, ORDER).startswith(where)


def test_combined_schemas():
    either = {"anyOf": [{"type": "string"}, {"type": "null"}]}
    assert schema_problem(None, either) is None
    assert "none of anyOf" in schema_problem(1, either)
    assert schema_problem(1, {"allOf": [{"type": "integer"}, {"maximum": 0}]}) == "$ is outside maximum"
    assert schema_problem(True, {"const": 1}) and schema_problem(1.0, {"const": 1}) is None
    assert schema_problem([1, "a"], {"prefixItems": [{"type": "integer"}], "items": {"type": "integer"}})


@pytest.mark.parametrize("schema", [
    None, True, {}, {"type": "date"}, {"type": [{}]}, {"$ref": "https://example.com/s.json"},
    {"$ref": "#/$defs/missing"}, {"$ref": 3}, {"pattern": "("}, {"properties": []}, {"enum": 3},
    {"additionalProperties": False, "patternProperties": {"^a": {}}}, {"required": [["a"]]},
])
def test_what_cannot_be_checked_is_accepted(schema):
    assert schema_problem({"a": 1}, schema) is None


def test_hostile_schemas_do_not_stall_the_gateway():
    # Each level doubles the work: 2^40 checks if followed to the end.
    defs = {f"d{i}": {"anyOf": [{"$ref": f"#/$defs/d{i + 1}"}] * 2} for i in range(40)}
    doubling = {"$ref": "#/$defs/d0", "$defs": {**defs, "d40": {"type": "string"}}}
    start = time.perf_counter()
    assert schema_problem(1, doubling) is None
    assert schema_problem(1, {"$ref": "#"}) is None
    assert time.perf_counter() - start < 5


def test_parse_json_is_strict():
    for text in ("", "NaN", "{'a': 1}", '{"a": 1', "```json\n{}\n```", "[" * 200_000):
        with pytest.raises(ValueError):
            parse_json(text)


def test_first_characters_rule_out_json():
    assert cannot_be_json("Sure, here") and cannot_be_json("\n```json")
    assert not cannot_be_json("") and not cannot_be_json("  ") and not cannot_be_json(' {"a')


def reply(content=None, calls=None):
    message = {"role": "assistant", "content": content}
    if calls is not None:
        message["tool_calls"] = [
            {"id": "c", "type": "function", "function": {"name": n, "arguments": a}} for n, a in calls
        ]
    return {"choices": [{"index": 0, "message": message, "finish_reason": "stop"}]}


def test_text_is_checked_against_the_response_format():
    strict = {"response_format": {"type": "json_schema", "json_schema": {"name": "o", "schema": ORDER}}}
    assert format_problem(strict, reply('{"name": "Ada", "seats": 3}')) is None
    assert format_problem(strict, reply('{"name": "Ada"}')) == "$.seats is missing"
    assert format_problem(strict, reply("Sure!")) == "not valid JSON"
    assert format_problem(strict, reply()) == "not valid JSON"
    loose = {"response_format": {"type": "json_object"}}
    assert format_problem(loose, reply("{}")) is None
    assert format_problem(loose, reply("[]")) == "not a JSON object"
    for free in ({}, {"response_format": {"type": "text"}}, {"response_format": "json"}):
        assert format_problem(free, reply("Sure!")) is None


def test_every_choice_is_checked():
    two = {"choices": reply("{}")["choices"] + reply("no")["choices"]}
    assert format_problem({"response_format": {"type": "json_object"}}, two) == "not valid JSON"


def test_tool_calls_are_checked_against_the_tools():
    tools = [
        {"type": "function", "function": {"name": "book", "parameters": ORDER}},
        {"type": "function", "function": {"name": "now"}},
    ]
    # A call is not the final answer, so response_format does not apply to it.
    body = {"tools": tools, "response_format": {"type": "json_object"}}
    assert format_problem(body, reply(calls=[("book", '{"name": "Ada", "seats": 1}')])) is None
    assert format_problem(body, reply(calls=[("now", "")])) is None
    assert "$.name is missing" in format_problem(body, reply(calls=[("now", "{}"), ("book", "{}")]))
    assert "not valid JSON" in format_problem(body, reply(calls=[("book", '{"name": ')]))
    assert "not an object" in format_problem(body, reply(calls=[("now", "[]")]))
    assert "not one of the tools" in format_problem(body, reply(calls=[("cancel", "{}")]))
    custom = reply()
    custom["choices"][0]["message"]["tool_calls"] = [{"type": "custom", "custom": {"input": "x"}}]
    assert format_problem(body, custom) is None
