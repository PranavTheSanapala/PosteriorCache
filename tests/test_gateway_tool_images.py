"""Images returned by tools (screenshots, charts) on the translated APIs."""

import pytest

from posteriorcache.gateway.anthropic import BadMessagesRequest, messages_to_chat
from posteriorcache.gateway.media import IMAGES_BELOW
from posteriorcache.gateway.responses import BadResponsesRequest, items_to_messages

A, B = ({"type": "image_url", "image_url": {"url": f"https://x/{n}.png"}} for n in "ab")


def label(call_id):
    return {"type": "text", "text": f"[returned by tool call {call_id}]"}


def text(value):
    return {"type": "text", "text": value}


def image_block(name):
    return {"type": "image", "source": {"type": "url", "url": f"https://x/{name}.png"}}


def messages_user_turn(*blocks):
    return messages_to_chat({
        "model": "m", "max_tokens": 8, "messages": [{"role": "user", "content": list(blocks)}],
    })["messages"]


def tool_result(call_id, *content):
    return {"type": "tool_result", "tool_use_id": call_id, "content": list(content)}


def output(call_id, *content):
    return {"type": "function_call_output", "call_id": call_id, "output": list(content)}


INPUT_A, INPUT_B = ({"type": "input_image", "image_url": f"https://x/{n}.png"} for n in "ab")


def test_anthropic_tool_images_follow_all_tool_messages():
    tool1, tool2, user = messages_user_turn(
        tool_result("t1", text("clicked"), image_block("a")),
        tool_result("t2", image_block("b")),
        text("and now?"),
    )
    assert tool1 == {"role": "tool", "tool_call_id": "t1", "content": "clicked"}
    assert tool2 == {"role": "tool", "tool_call_id": "t2", "content": IMAGES_BELOW}
    assert user == {"role": "user", "content": [label("t1"), A, label("t2"), B, text("and now?")]}


def test_anthropic_failed_tool_keeps_its_image():
    tool, user = messages_user_turn(
        {**tool_result("t1", text("no such button"), image_block("a")), "is_error": True})
    assert tool["content"] == "[tool error] no such button"
    assert user["content"] == [label("t1"), A]


def test_anthropic_tool_result_still_refuses_other_blocks():
    with pytest.raises(BadMessagesRequest, match="may only hold text, image, document"):
        messages_user_turn(tool_result("t1", {"type": "tool_reference"}))


def test_responses_tool_images_follow_all_tool_messages():
    messages = items_to_messages([
        output("c1", {"type": "input_text", "text": "clicked"}, INPUT_A),
        output("c2", INPUT_B),
    ])
    assert messages == [
        {"role": "tool", "tool_call_id": "c1", "content": "clicked"},
        {"role": "tool", "tool_call_id": "c2", "content": IMAGES_BELOW},
        {"role": "user", "content": [label("c1"), A, label("c2"), B]},
    ]


@pytest.mark.parametrize("content", ["and now?", [{"type": "input_text", "text": "and now?"}]])
def test_responses_tool_images_join_the_next_user_message(content):
    messages = items_to_messages([output("c1", INPUT_A), {"role": "user", "content": content}])
    assert [m["role"] for m in messages] == ["tool", "user"]
    assert messages[1]["content"] == [label("c1"), A, text("and now?")]


def test_responses_tool_images_come_before_the_next_call():
    call = {"type": "function_call", "call_id": "c2", "name": "click", "arguments": "{}"}
    messages = items_to_messages([output("c1", INPUT_A), call, output("c2", INPUT_B)])
    assert [m["role"] for m in messages] == ["tool", "user", "assistant", "tool", "user"]
    assert messages[1]["content"] == [label("c1"), A] and messages[4]["content"] == [label("c2"), B]


def test_responses_tool_output_still_refuses_other_parts():
    with pytest.raises(BadResponsesRequest):
        items_to_messages([output("c1", {"type": "input_file", "file_id": "f"})])
