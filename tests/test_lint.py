from posteriorcache.gateway.lint import lint_request


def rules(body):
    return [f.rule for f in lint_request(body)]


def test_clean_prompt_has_no_findings():
    body = {
        "messages": [
            {"role": "system", "content": "You are a support bot."},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"},
            {"role": "user", "content": "Today is 2026-12-14 10:30, request_id=abc. Help?"},
        ]
    }
    assert rules(body) == []


def test_timestamp_in_system_prompt_is_flagged():
    body = {
        "messages": [
            {"role": "system", "content": "Current time: 2026-12-14T10:30:00Z. You are helpful."},
            {"role": "user", "content": "Hi"},
        ]
    }
    findings = lint_request(body)
    assert [f.rule for f in findings] == ["dynamic-content-early"]
    assert findings[0].message_index == 0
    assert "ISO timestamp" in findings[0].detail


def test_uuid_and_trace_ids_in_history():
    body = {
        "messages": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "trace_id: 9f1c2d"},
            {"role": "user", "content": "q"},
        ]
    }
    assert rules(body) == ["dynamic-content-early"]
    uuid_body = {"messages": [{"role": "system", "content": "id 123e4567-e89b-12d3-a456-426614174000"}]}
    assert rules(uuid_body) == ["dynamic-content-early"]


def test_unsorted_tools_and_late_system_message():
    body = {
        "messages": [{"role": "user", "content": "a"}, {"role": "system", "content": "s"}],
        "tools": [{"type": "function", "function": {"name": "f"}}],
    }
    assert sorted(rules(body)) == ["system-not-first", "unsorted-tool-schema"]
