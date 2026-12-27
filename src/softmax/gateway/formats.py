"""Does a model's reply have the format the request asked for?

A model without constrained decoding can be sure of every token and still
write JSON that does not parse or does not match the schema.
:func:`format_problem` looks at the reply itself: the text against
``response_format``, and the arguments of tool calls against the tools.

The schema check covers the keywords the structured-output APIs support. It
reports only definite mismatches: a keyword it does not know, a remote
``$ref``, or a schema that takes too long to check counts as satisfied.
``pattern`` is one of those, since a client's regular expression could take
forever and would stop the event loop.
"""

from __future__ import annotations

import json
from typing import Any

MAX_STEPS = 50_000  # schema nodes visited per reply; about 50 ms
MAX_DEPTH = 100

_JSON_STARTS = '{["-0123456789tfn'  # any JSON value begins with one of these


class _GiveUp(Exception):
    """The schema is too expensive to check."""


def wanted_format(body: dict) -> str | None:
    """``json_object``, ``json_schema`` or None for free text."""
    fmt = body.get("response_format")
    kind = fmt.get("type") if isinstance(fmt, dict) else None
    return kind if kind in ("json_object", "json_schema") else None


def cannot_be_json(text: str) -> bool:
    """True once the first characters of a reply rule out JSON, such as a
    "Sure, here it is" or a Markdown fence."""
    text = text.lstrip()
    return bool(text) and text[0] not in _JSON_STARTS


def format_problem(body: dict, response: dict) -> str | None:
    """Why the reply does not have the format ``body`` asks for, or None."""
    for choice in response.get("choices") or []:
        message = choice.get("message") or {}
        calls = message.get("tool_calls") or []
        problem = _calls_problem(body, calls) if calls else _text_problem(body, message)
        if problem:
            return problem
    return None


def _text_problem(body: dict, message: dict) -> str | None:
    kind = wanted_format(body)
    if kind is None:
        return None
    text = message.get("content")
    try:
        value = parse_json(text if isinstance(text, str) else "")
    except ValueError:
        return "not valid JSON"
    if kind == "json_object":
        return None if isinstance(value, dict) else "not a JSON object"
    spec = body["response_format"].get("json_schema")
    return schema_problem(value, spec.get("schema") if isinstance(spec, dict) else None)


def _calls_problem(body: dict, calls: list) -> str | None:
    offered = {}
    for tool in body.get("tools") or []:
        function = tool.get("function") if isinstance(tool, dict) else None
        if isinstance(function, dict) and isinstance(function.get("name"), str):
            offered[function["name"]] = function.get("parameters")
    for call in calls:
        function = call.get("function")
        if not isinstance(function, dict):
            continue  # a custom tool: its input is free text
        name = function.get("name")
        if name not in offered:
            return f"called {name!r}, which is not one of the tools"
        try:
            # Servers send "" for a tool that takes no arguments.
            arguments = parse_json(function.get("arguments") or "{}")
        except ValueError:
            return f"arguments of {name!r} are not valid JSON"
        if not isinstance(arguments, dict):
            return f"arguments of {name!r} are not an object"
        problem = schema_problem(arguments, offered[name])
        if problem:
            return f"arguments of {name!r}: {problem}"
    return None


def parse_json(text: str) -> Any:
    """``json.loads`` without Python's extras (NaN, Infinity); ValueError for
    anything that is not JSON."""

    def refuse(name: str) -> None:
        raise ValueError(f"{name} is not JSON")

    try:
        return json.loads(text, parse_constant=refuse)
    except RecursionError:
        raise ValueError("nested too deeply") from None


def schema_problem(value: Any, schema: Any) -> str | None:
    """The first place where ``value`` breaks ``schema``, or None."""
    try:
        return _Checker(schema).check(value, schema, "$", 0)
    except _GiveUp:
        return None


_TYPES = {
    "null": lambda v: v is None,
    "boolean": lambda v: isinstance(v, bool),
    "string": lambda v: isinstance(v, str),
    "array": lambda v: isinstance(v, list),
    "object": lambda v: isinstance(v, dict),
    "number": lambda v: _is_number(v),
    "integer": lambda v: _is_number(v) and (isinstance(v, int) or v.is_integer()),
}


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _same(a: Any, b: Any) -> bool:
    """JSON equality: 1 equals 1.0 but not true, which Python's == allows."""
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(v, b[k]) for k, v in a.items())
    return a == b


class _Checker:
    def __init__(self, root: Any):
        self.root = root
        self.steps = 0

    def check(self, value: Any, schema: Any, path: str, depth: int) -> str | None:
        self.steps += 1
        if self.steps > MAX_STEPS or depth > MAX_DEPTH:
            raise _GiveUp
        if schema is False:
            return f"{path} is not allowed"
        if not isinstance(schema, dict):
            return None
        if "$ref" in schema:
            problem = self.check(value, self._resolve(schema["$ref"]), path, depth + 1)
            if problem:
                return problem
        return (
            self._check_value(value, schema, path)
            or self._check_combined(value, schema, path, depth)
            or (self._check_object(value, schema, path, depth) if isinstance(value, dict) else None)
            or (self._check_array(value, schema, path, depth) if isinstance(value, list) else None)
        )

    def _resolve(self, ref: Any) -> Any:
        """The target of a local reference; True (allow all) for others."""
        if not isinstance(ref, str) or not (ref == "#" or ref.startswith("#/")):
            return True
        node = self.root
        for part in ref.split("/")[1:]:
            part = part.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, dict) or part not in node:
                return True
            node = node[part]
        return node

    def _check_value(self, value: Any, schema: dict, path: str) -> str | None:
        types = schema.get("type")
        types = types if isinstance(types, list) else [types]
        known = all(isinstance(t, str) and t in _TYPES for t in types)
        if known and not any(_TYPES[t](value) for t in types):
            return f"{path} is not of type {' or '.join(types)}"
        if isinstance(schema.get("enum"), list):
            self.steps += len(schema["enum"])
            if not any(_same(value, v) for v in schema["enum"]):
                return f"{path} is not one of the allowed values"
        if "const" in schema and not _same(value, schema["const"]):
            return f"{path} is not the required value"
        if _is_number(value):
            return self._check_number(value, schema, path)
        size = len(value) if isinstance(value, (str, list, dict)) else 0
        for kind, least, most in (
            (str, "minLength", "maxLength"),
            (list, "minItems", "maxItems"),
            (dict, "minProperties", "maxProperties"),
        ):
            if isinstance(value, kind):
                low, high = schema.get(least), schema.get(most)
                if _is_number(low) and size < low:
                    return f"{path} is shorter than {least}"
                if _is_number(high) and size > high:
                    return f"{path} is longer than {most}"
        return None

    @staticmethod
    def _check_number(value: float, schema: dict, path: str) -> str | None:
        for key, broken in (
            ("minimum", lambda bound: value < bound),
            ("maximum", lambda bound: value > bound),
            ("exclusiveMinimum", lambda bound: value <= bound),
            ("exclusiveMaximum", lambda bound: value >= bound),
        ):
            if _is_number(schema.get(key)) and broken(schema[key]):
                return f"{path} is outside {key}"
        step = schema.get("multipleOf")
        # Only whole numbers: 0.3 is a multiple of 0.1, but not in floats.
        if isinstance(value, int) and isinstance(step, int) and step > 0 and value % step:
            return f"{path} is not a multiple of {step}"
        return None

    def _check_combined(self, value: Any, schema: dict, path: str, depth: int) -> str | None:
        for part in _list(schema.get("allOf")):
            problem = self.check(value, part, path, depth + 1)
            if problem:
                return problem
        # Only "none matches" is a definite mismatch, for oneOf too: a second
        # part may seem to match because of a keyword skipped here.
        for key in ("anyOf", "oneOf"):
            parts = _list(schema.get(key))
            if parts and all(self.check(value, p, path, depth + 1) for p in parts):
                return f"{path} matches none of {key}"
        return None

    def _check_object(self, value: dict, schema: dict, path: str, depth: int) -> str | None:
        for name in _list(schema.get("required")):
            if isinstance(name, str) and name not in value:
                return f"{path}.{name} is missing"
        properties = schema.get("properties")
        properties = properties if isinstance(properties, dict) else {}
        # patternProperties would decide which names count as additional.
        rest = True if "patternProperties" in schema else schema.get("additionalProperties", True)
        for name, item in value.items():
            problem = self.check(item, properties.get(name, rest), f"{path}.{name}", depth + 1)
            if problem:
                return problem
        return None

    def _check_array(self, value: list, schema: dict, path: str, depth: int) -> str | None:
        first = _list(schema.get("prefixItems"))
        rest = schema.get("items", True)
        if isinstance(rest, list):  # the older spelling of prefixItems
            first, rest = rest, schema.get("additionalItems", True)
        for i, item in enumerate(value):
            part = first[i] if i < len(first) else rest
            problem = self.check(item, part, f"{path}[{i}]", depth + 1)
            if problem:
                return problem
        return None


def _list(value: Any) -> list:
    return value if isinstance(value, list) else []
