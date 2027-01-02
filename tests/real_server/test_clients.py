"""The programs in docs/clients.md, run as printed, except for the gateway's address,
the model's name and a note at the end of each question."""

import importlib.util
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

GUIDE = Path(__file__).parents[2] / "docs" / "clients.md"
# Where `npm ci` put the AI SDK.
NODE_DIR = Path(__file__).parent / "ai_sdk"


def program(section, language):
    text = GUIDE.read_text(encoding="utf-8").split(f"\n## {section}\n")[1].split("\n## ")[0]
    [code] = re.findall(rf"```{language}\n(.*?)```", text, re.S)
    return code


def run(client, command, code, gateway, model, tmp_path, cwd=None):
    """What the program printed, as ``{label: [text, ...]}``."""
    assert "http://localhost:8080/v1" in code and "my-model" in code
    code = code.replace("http://localhost:8080", gateway).replace("my-model", model)
    # The clients can send the very same request, and share a gateway: ask in words of our own.
    # /no_think is Qwen3's switch. Left to reason, the 0.6B model never stopped in about 1 of
    # 16 tries, and stopped without an answer after 4 of 10 tool calls.
    for question in ("Name three colors.", "Invent a person.", "Use the tool."):
        assert question in code
        code = code.replace(question, f"{question} ({client}) /no_think")
    done = subprocess.run(command, input=code, cwd=cwd or tmp_path, capture_output=True,
                          text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-3000:]
    printed = {}
    for label, text in re.findall(r"^(\w+): (.*(?:\n(?!\w+: ).*)*)", done.stdout, re.M):
        printed.setdefault(label, []).append(text.strip())
    return printed


def check_replies(first, second, streamed):
    assert first.startswith("miss ") and second.startswith("hit ")
    words = first.removeprefix("miss ")
    assert words and words == second.removeprefix("hit ") == streamed


def needs(*modules):
    missing = [m for m in modules if importlib.util.find_spec(m) is None]
    # CI sets this, so that a broken install fails there instead of skipping the test.
    if missing and not os.environ.get("SOFTMAXX_CLIENTS"):
        pytest.skip(f"needs {', '.join(missing)}: pip install -r tests/real_server/clients.txt")


def test_langchain(gateway, model, tmp_path):
    needs("langchain", "langchain_openai")
    printed = run("LangChain", [sys.executable, "-"], program("LangChain", "python"), gateway, model, tmp_path)
    [stream] = printed["stream"]
    assert stream.startswith("hit ")
    check_replies(*printed["invoke"], stream.removeprefix("hit "))
    assert re.fullmatch(r"name='.+' age=\d+", printed["structured"][0])
    assert "sunny" in printed["agent"][0].lower()


def test_llamaindex(gateway, model, tmp_path):
    needs("llama_index")
    printed = run("LlamaIndex", [sys.executable, "-"], program("LlamaIndex", "python"), gateway, model, tmp_path)
    check_replies(*printed["complete"], *printed["stream"])
    assert re.fullmatch(r"Person\(name='.+', age=\d+\)", printed["structured"][0])
    assert "sunny" in printed["agent"][0].lower()


@pytest.mark.parametrize("provider", ["openai-compatible", "openai"])
def test_vercel_ai_sdk(gateway, model, tmp_path, provider):
    if not (NODE_DIR / "node_modules").exists() and not os.environ.get("SOFTMAXX_CLIENTS"):
        pytest.skip(f"needs the AI SDK: npm ci --prefix {NODE_DIR}")
    code = program("Vercel AI SDK", "js")
    if provider == "openai":  # the other provider the guide promises
        code = code.replace("createOpenAICompatible", "createOpenAI").replace(
            "@ai-sdk/openai-compatible", "@ai-sdk/openai")
    node = shutil.which("node") or "node"
    printed = run("AI SDK" if provider == "openai-compatible" else "AI SDK, OpenAI",
                  [node, "--input-type=module", "-"], code, gateway, model, tmp_path, cwd=NODE_DIR)
    [stream] = printed["stream"]
    assert stream.startswith("hit ")
    check_replies(*printed["generate"], stream.removeprefix("hit "))
    assert re.fullmatch(r"\{ name: .+, age: \d+ \}", printed["structured"][0])
    assert "sunny" in printed["agent"][0].lower()
