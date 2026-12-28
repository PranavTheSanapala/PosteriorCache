import asyncio
import json

from fastapi.testclient import TestClient
from settling import settle

from softmaxx.gateway.app import create_app
from softmaxx.gateway.backends import MockBackend, prompt_tokens
from softmaxx.gateway.ledger import SpendLedger
from softmaxx.gateway.tenants import TenantLimiter

KEYS = {"sk-a": "alice", "sk-b": "bob", "sk-ops": "ops"}


def body(text="hi", model="m", **extra):
    return {"model": model, "max_tokens": 16, "temperature": 0,
            "messages": [{"role": "user", "content": text}], **extra}


def auth(key):
    return {"Authorization": f"Bearer {key}"}


def make(ledger, **kw):
    tenants = TenantLimiter(api_keys=KEYS)
    return TestClient(create_app(MockBackend(time_scale=0), tenants=tenants, ledger=ledger, metrics_token="metrics",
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

    stats = client.get("/stats", headers=auth("metrics")).json()["ledger"]
    assert stats["alice"]["requests"] == 2 and stats["refused"] == 0
    text = client.get("/metrics", headers=auth("metrics")).text
    assert 'softmaxx_tenant_dollars_total{tenant="alice",kind="saved"}' in text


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
    assert "softmaxx_spend_cap_refused_total 1" in client.get("/metrics", headers=auth("metrics")).text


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
    from softmaxx.gateway.__main__ import build_app, build_parser, parse_args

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


def test_ledger_interval_zero_saves_only_on_shutdown(tmp_path):
    from softmaxx.gateway.__main__ import build_app, build_parser

    argv = ["--usage-ledger", str(tmp_path / "l.json"), "--ledger-interval"]
    for value, expected in (("0", None), ("2", 2.0)):
        with TestClient(build_app(build_parser().parse_args([*argv, value]))) as client:
            assert client.get("/stats").json()["ledger_journal"]["interval_s"] == expected
    with TestClient(build_app(build_parser().parse_args(["--usage-ledger"]))) as client:
        assert "ledger_journal" not in client.get("/stats").json()


async def leave_after_first_chunk(app, request, key="sk-a"):
    """Drive the ASGI app as a client that disconnects once the first SSE
    bytes arrive (TestClient and httpx always read the whole body)."""
    payload = json.dumps(request).encode()
    got_chunk = asyncio.Event()
    asked = False

    async def receive():
        nonlocal asked
        if not asked:
            asked = True
            return {"type": "http.request", "body": payload, "more_body": False}
        await got_chunk.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.body" and message.get("body"):
            got_chunk.set()

    scope = {
        "type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"}, "http_version": "1.1",
        "method": "POST", "scheme": "http", "path": "/v1/chat/completions",
        "raw_path": b"/v1/chat/completions", "query_string": b"", "root_path": "",
        "headers": [(b"content-type", b"application/json"), (b"authorization", f"Bearer {key}".encode())],
        "server": ("gw", 80), "client": ("test", 1),
    }
    await app(scope, receive, send)


def gated_backend(gate):
    backend = MockBackend(time_scale=0)
    real = backend.stream

    async def stream(b):
        first = True
        async for chunk in real(b):
            if not first:
                await gate.wait()
            first = False
            yield chunk

    backend.stream = stream
    return backend


def test_abandoned_uncacheable_stream_bills_what_was_generated():
    ledger = SpendLedger(prices={"m": (1.0, 1.0)})
    tenants = TenantLimiter(api_keys=KEYS)
    app = create_app(
        gated_backend(asyncio.Event()), tenants=tenants, ledger=ledger, metrics_token="metrics")
    req = {**body("tell me a long story", temperature=0.7), "stream": True}
    asyncio.run(asyncio.wait_for(leave_after_first_chunk(app, req), 5))

    (row,) = ledger.query("alice")["data"]
    assert row["outcomes"] == {"bypass": 1}
    assert row["billed_input_tokens"] == prompt_tokens(req) and row["billed_dollars"] > 0
    stats = app.state.metrics.as_dict()
    assert stats["streams_aborted"] == 1 and stats["aborted_streams_billed"] == 1
    assert tenants.usage["alice"].backend_tokens == stats["aborted_billed_tokens"] > 0
    metrics = TestClient(app).get("/metrics", headers=auth("metrics")).text
    assert f"softmaxx_aborted_stream_billed_tokens_total {stats['aborted_billed_tokens']}" in metrics


def test_abandoned_cacheable_stream_bills_full_usage_when_shared_call_ends():
    ledger = SpendLedger(prices={"m": (1.0, 1.0)})
    gate = asyncio.Event()
    app = create_app(gated_backend(gate), tenants=TenantLimiter(api_keys=KEYS), ledger=ledger)
    req = {**body("cache me"), "stream": True}

    async def scenario():
        await asyncio.wait_for(leave_after_first_chunk(app, req), 5)
        assert ledger.query("alice")["data"] == []  # upstream still running: nothing booked yet
        gate.set()
        await settle()

    asyncio.run(scenario())
    (row,) = ledger.query("alice")["data"]
    assert row["outcomes"] == {"miss": 1} and row["billed_output_tokens"] > 0
    # the finished call was cached, so the next client is answered for free
    client = TestClient(app)
    plain = {k: v for k, v in req.items() if k != "stream"}
    reply = client.post("/v1/chat/completions", json=plain, headers=auth("sk-b"))
    assert reply.headers["x-softmaxx"] == "hit"
    full = reply.json()["usage"]
    assert row["billed_input_tokens"] + row["billed_output_tokens"] == full["total_tokens"]


def watched_backend(state):
    """Mock backend whose streams pause after the first chunk and record
    whether the upstream call was closed early."""
    backend = MockBackend(time_scale=0)
    real = backend.stream

    async def stream(b):
        state["calls"] += 1
        try:
            async for chunk in real(b):
                yield chunk
                await asyncio.sleep(0.02)
        except BaseException:
            state["closed"] += 1
            raise

    backend.stream = stream
    return backend


def run_and_leave(app, req, wait=0.5):
    async def scenario():
        await asyncio.wait_for(leave_after_first_chunk(app, req), 5)
        await asyncio.sleep(wait)  # let a finishing upstream call end

    asyncio.run(scenario())


def test_cancel_policy_stops_orphaned_stream_and_bills_partial_usage():
    state = {"calls": 0, "closed": 0}
    ledger = SpendLedger(prices={"m": (1.0, 1.0)})
    app = create_app(watched_backend(state), tenants=TenantLimiter(api_keys=KEYS), ledger=ledger,
                     metrics_token="metrics",
                     orphan_policy="cancel")
    req = {**body("orphan me", max_tokens=200), "stream": True}
    run_and_leave(app, req, wait=0.05)

    assert state == {"calls": 1, "closed": 1}
    (row,) = ledger.query("alice")["data"]
    assert row["outcomes"] == {"miss": 1}
    assert row["billed_input_tokens"] == prompt_tokens(req)
    assert row["billed_output_tokens"] < 200  # only what was generated
    stats = app.state.metrics.as_dict()
    assert stats["orphaned_streams"] == {"cancelled": 1, "finished": 0}
    assert len(app.state.cache) == 0  # a truncated answer is never cached
    metrics = TestClient(app).get("/metrics", headers=auth("metrics")).text
    assert 'softmaxx_orphaned_streams_total{action="cancelled"} 1' in metrics


def test_posterior_policy_finishes_orphans_only_for_requests_likely_to_repeat():
    state = {"calls": 0, "closed": 0}
    app = create_app(watched_backend(state), orphan_policy="posterior", orphan_min_reuse=0.6)
    once = {**body("one-off question", max_tokens=10), "stream": True}
    run_and_leave(app, once, wait=0.05)
    assert state["closed"] == 1  # unseen: the uninformed prior (0.5) is below 0.6

    popular = {**body("popular question", max_tokens=10), "stream": True}
    client = TestClient(app)
    for _ in range(3):  # evidence of reuse, served without caching (no-store)
        client.post("/v1/chat/completions", json=popular, headers={"Cache-Control": "no-store"})
    calls = state["calls"]
    run_and_leave(app, popular)
    assert state["calls"] == calls + 1 and state["closed"] == 1  # ran on to the end
    assert app.state.metrics.as_dict()["orphaned_streams"] == {"cancelled": 1, "finished": 1}
    plain = {k: v for k, v in popular.items() if k != "stream"}
    assert client.post("/v1/chat/completions", json=plain).headers["x-softmaxx"] == "hit"


def test_cli_orphan_policy_flags():
    from softmaxx.gateway.__main__ import build_app, parse_args

    app = build_app(parse_args(["--orphan-policy", "posterior", "--orphan-min-reuse", "0.4"]))
    assert app.state.metrics.as_dict()["orphaned_streams"] == {"cancelled": 0, "finished": 0}


def test_quote_prices_chat_requests_and_previews_the_cache():
    ledger = SpendLedger(prices={"m": (1000.0, 2000.0)}, default_cap=1.0)
    client = make(ledger)
    req = body("price me " * 20, max_tokens=100)
    q = client.post("/v1/chat/completions/quote", json=req, headers=auth("sk-a"))
    assert q.status_code == 200 and q.headers["x-softmaxx-preview"] == "miss"
    quote = q.json()
    n = prompt_tokens(req)
    assert quote["cache"] == "miss" and quote["prompt_tokens"] == n
    assert quote["max_completion_tokens"] == 100
    cost = quote["cost"]
    assert abs(cost["billed_dollars"]["min"] - n * 1e-3) < 1e-9
    assert abs(cost["billed_dollars"]["max"] - (n * 1e-3 + 0.2)) < 1e-9
    assert cost["refused"] is False and cost["budget"]["cap_dollars"] == 1.0

    sent = client.post("/v1/chat/completions", json=req, headers=auth("sk-a")).json()["usage"]
    assert sent["prompt_tokens"] == n  # the quote counted what the backend billed
    hit = client.post("/v1/chat/completions/quote", json=req, headers=auth("sk-a"))
    assert hit.json()["cache"] == "hit" and "age" in hit.headers
    assert hit.json()["cost"]["billed_dollars"] == {"min": 0.0, "max": 0.0}
    assert hit.json()["cost"]["saved_dollars"]["min"] > 0
    hot = client.post("/v1/chat/completions/quote", json={**req, "temperature": 0.7}, headers=auth("sk-a"))
    assert hot.json()["cache"] == "bypass"

    # Quotes book nothing and never count as cache reuse.
    usage = client.get("/v1/usage", headers=auth("sk-a")).json()
    assert usage["data"][0]["requests"] == 1
    assert client.get("/stats", headers=auth("metrics")).json()["cache"]["hits"] == 0
    assert client.get("/stats", headers=auth("metrics")).json()["gateway"]["quote_previews"] == {
        "hit": 1, "coalesced": 0, "miss": 1, "bypass": 1}
    assert 'softmaxx_quotes_total{preview="hit"} 1' in client.get("/metrics", headers=auth("metrics")).text


def test_quote_prices_every_answer_it_asks_for():
    client = make(SpendLedger(prices={"m": (1000.0, 2000.0)}, default_cap=1.0))
    req = {**body("several", max_tokens=300), "n": 3}
    quote = client.post("/v1/chat/completions/quote", json=req, headers=auth("sk-a")).json()
    assert quote["n"] == 3 and quote["max_completion_tokens"] == 300
    n_prompt = prompt_tokens(req)
    assert abs(quote["cost"]["billed_dollars"]["max"] - (n_prompt * 1e-3 + 1.8)) < 1e-9
    assert quote["cost"]["may_exceed_cap"] is True  # one answer would fit
    client.post("/v1/chat/completions", json=req, headers=auth("sk-a"))
    usage = client.get("/v1/usage", headers=auth("sk-a")).json()
    assert abs(usage["data"][0]["billed_dollars"] - quote["cost"]["billed_dollars"]["max"]) < 1e-6


def test_quote_reports_spend_cap_refusal_and_auth():
    ledger = SpendLedger(default_price=(1000.0, 1000.0), default_cap=0.001)
    client = make(ledger)
    client.post("/v1/chat/completions", json=body("a"), headers=auth("sk-a"))  # over the cap now
    miss = client.post("/v1/chat/completions/quote", json=body("b"), headers=auth("sk-a")).json()
    assert miss["cost"]["refused"] is True
    assert client.post("/v1/chat/completions", json=body("b"), headers=auth("sk-a")).status_code == 429
    hit = client.post("/v1/chat/completions/quote", json=body("a"), headers=auth("sk-a")).json()
    assert hit["cache"] == "hit" and hit["cost"]["refused"] is False
    assert client.post("/v1/chat/completions/quote", json=body("b")).status_code == 401
    assert client.post("/v1/chat/completions/quote", json={"model": "m"}, headers=auth("sk-a")).status_code == 400


def test_quote_sees_identical_call_in_flight_as_coalesced():
    gate = asyncio.Event()

    class Slow(MockBackend):
        async def complete(self, b):
            await gate.wait()
            return await super().complete(b)

    app = create_app(Slow(time_scale=0))

    async def run():
        import httpx
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
            sent = asyncio.create_task(c.post("/v1/chat/completions", json=body("x")))
            await settle()
            q = (await c.post("/v1/chat/completions/quote", json=body("x"))).json()
            gate.set()
            await sent
            return q

    quote = asyncio.run(run())
    assert quote["cache"] == "coalesced" and quote["cost"] is None
