import json

from fastapi.testclient import TestClient

from posteriorcache.gateway.app import create_app
from posteriorcache.gateway.backends import MockBackend
from posteriorcache.gateway.ledger import SpendLedger
from posteriorcache.gateway.tenants import TenantLimiter

KEYS = {"sk-a": "alice", "sk-b": "bob", "sk-ops": "ops"}


def body(text="hi", model="m", **extra):
    return {"model": model, "max_tokens": 16, "temperature": 0,
            "messages": [{"role": "user", "content": text}], **extra}


def auth(key):
    return {"Authorization": f"Bearer {key}"}


def make(ledger, **kw):
    tenants = TenantLimiter(api_keys=KEYS)
    return TestClient(create_app(MockBackend(time_scale=0), tenants=tenants, ledger=ledger,
                                 ledger_admins=["ops"], **kw))


def test_usage_endpoint_books_billed_and_saved_dollars_per_tenant():
    ledger = SpendLedger(prices={"m": (1.0, 2.0)})
    client = make(ledger)
    miss = client.post("/v1/chat/completions", json=body(), headers=auth("sk-a")).json()["usage"]
    client.post("/v1/chat/completions", json=body(), headers=auth("sk-a"))  # hit
    client.post("/v1/chat/completions", json=body("other"), headers=auth("sk-b"))
    expected = (miss["prompt_tokens"] * 1.0 + miss["completion_tokens"] * 2.0) / 1e6

    mine = client.get("/v1/usage", headers=auth("sk-a")).json()
    assert mine["tenant"] == "alice"
    (row,) = mine["data"]
    assert row["model"] == "m" and row["requests"] == 2
    assert row["outcomes"] == {"hit": 1, "miss": 1}
    assert abs(row["billed_dollars"] - expected) < 1e-9
    assert abs(row["saved_dollars"] - expected) < 1e-9
    assert mine["budget"]["cap_dollars"] is None

    # A tenant key cannot read another tenant; an admin key can read everyone.
    assert client.get("/v1/usage?tenant=bob", headers=auth("sk-a")).status_code == 403
    every = client.get("/v1/usage?group_by=tenant", headers=auth("sk-ops")).json()
    assert [r["tenant"] for r in every["data"]] == ["alice", "bob"]
    assert client.get("/v1/usage?group_by=day", headers=auth("sk-ops")).status_code == 400
    assert client.get("/v1/usage").status_code == 401

    stats = client.get("/stats").json()["ledger"]
    assert stats["alice"]["requests"] == 2 and stats["refused"] == 0
    text = client.get("/metrics").text
    assert 'posteriorcache_tenant_dollars_total{tenant="alice",kind="saved"}' in text


def test_dollar_cap_refuses_misses_but_serves_hits():
    ledger = SpendLedger(default_price=(1000.0, 1000.0), default_cap=0.001)
    client = make(ledger)
    assert client.post("/v1/chat/completions", json=body("a"), headers=auth("sk-a")).status_code == 200
    refused = client.post("/v1/chat/completions", json=body("b"), headers=auth("sk-a"))
    assert refused.status_code == 429
    assert refused.json()["error"]["code"] == "spend_cap"
    assert int(refused.headers["retry-after"]) >= 1
    # Cached answers are free and keep flowing; other tenants are unaffected.
    assert client.post("/v1/chat/completions", json=body("a"), headers=auth("sk-a")).status_code == 200
    assert client.post("/v1/chat/completions", json=body("b"), headers=auth("sk-b")).status_code == 200
    assert client.get("/v1/usage", headers=auth("sk-a")).json()["budget"]["remaining_dollars"] == 0
    assert "posteriorcache_spend_cap_refused_total 1" in client.get("/metrics").text


def test_streamed_answers_are_booked_with_their_model():
    ledger = SpendLedger(default_price=(1.0, 1.0))
    client = make(ledger)
    with client.stream("POST", "/v1/chat/completions", json={**body(model="big"), "stream": True},
                       headers=auth("sk-a")) as r:
        # Read to the end: the answer is booked once the stream completes, and
        # leaving the block early (any() stops at the first line) closes it.
        lines = list(r.iter_lines())
    assert any(ln.startswith("data: {") for ln in lines) and "data: [DONE]" in lines
    (row,) = client.get("/v1/usage", headers=auth("sk-a")).json()["data"]
    assert row["model"] == "big" and row["billed_input_tokens"] > 0


def test_ledger_survives_restart(tmp_path):
    path = str(tmp_path / "ledger.json")
    with make(SpendLedger(default_price=(1.0, 1.0), path=path)) as client:
        client.post("/v1/chat/completions", json=body(), headers=auth("sk-a"))
    with make(SpendLedger(default_price=(1.0, 1.0), path=path)) as client:
        (row,) = client.get("/v1/usage", headers=auth("sk-a")).json()["data"]
    assert row["requests"] == 1 and json.load(open(path))["rows"]


def test_cli_builds_ledger(tmp_path):
    from posteriorcache.gateway.__main__ import build_app, build_parser, parse_args

    assert build_app(build_parser().parse_args([])).state.ledger is None
    app = build_app(build_parser().parse_args(
        ["--model-prices", "gpt-4o=2.5/10,mini=0.15/0.6", "--tenant-daily-dollars", "5",
         "--price-per-mtok", "1"]))
    ledger = app.state.ledger
    assert ledger.price_of("gpt-4o-2024") == (2.5, 10.0) and ledger.price_of("x") == (1.0, 1.0)
    assert ledger.cap_of("anyone") == 5 and ledger.path is None
    cfg = tmp_path / "g.toml"
    cfg.write_text(
        f'[gateway]\nusage_ledger = "{tmp_path / "l.json"}"\n'
        "[gateway.model_prices]\nbig = [3.0, 15.0]\n[gateway.tenant_caps]\nteam-x = 20.0\n"
    )
    ledger = build_app(parse_args(["--config", str(cfg)])).state.ledger
    assert ledger.price_of("big") == (3.0, 15.0)
    assert ledger.cap_of("team-x") == 20.0 and ledger.path.endswith("l.json")
