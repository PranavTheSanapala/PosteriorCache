"""What one tenant may keep and run through the Batch APIs."""

import asyncio
import json
import threading

import pytest
from fastapi.testclient import TestClient
from test_gateway_batches import URL, jsonl, line

from softmaxx.gateway.__main__ import build_app, build_parser
from softmaxx.gateway.app import create_app
from softmaxx.gateway.backends import MockBackend
from softmaxx.gateway.tenants import TenantLimiter

ANN, BOB = ({"Authorization": f"Bearer {key}"} for key in ("ann-key", "bob-key"))


def gateway(backend=None, **limits):
    tenants = TenantLimiter(api_keys={"ann-key": "ann", "bob-key": "bob"})
    return create_app(backend or MockBackend(time_scale=0), tenants=tenants, **limits)


def upload(client, content, who=ANN):
    return client.post("/v1/files", files={"file": ("in.jsonl", content)}, data={"purpose": "batch"}, headers=who)


def start(client, file_id, who=ANN):
    return client.post("/v1/batches", headers=who, json={
        "input_file_id": file_id, "endpoint": URL, "completion_window": "24h"})


def message_batch(client, who=ANN):
    params = {"model": "m", "max_tokens": 5, "messages": [{"role": "user", "content": "hi"}]}
    return client.post("/v1/messages/batches", headers=who, json={"requests": [{"custom_id": "a", "params": params}]})


class Stuck(MockBackend):
    """Answers nobody until told to."""

    def __init__(self):
        super().__init__(time_scale=0)
        self.go = threading.Event()

    async def complete(self, body):
        while not self.go.is_set():
            await asyncio.sleep(0.005)
        return await super().complete(body)


def ended(client, batch_id, who=ANN):
    while (batch := client.get(f"/v1/batches/{batch_id}", headers=who).json())["status"] not in (
        "completed", "cancelled", "failed",
    ):
        pass
    return batch


def test_uploads_stop_at_the_tenants_limit_and_go_on_after_a_delete():
    content = jsonl(line("a", "hello"))
    with TestClient(gateway(batch_max_stored_bytes=2 * len(content))) as client:
        first = upload(client, content).json()["id"]
        assert upload(client, content).status_code == 200  # exactly full
        r = upload(client, content)
        assert r.status_code == 413 and r.json()["error"]["code"] == "storage_limit_exceeded"
        assert upload(client, content, BOB).status_code == 200  # a limit of ann's, not of everyone
        # A full store would grow by the results of every batch on the same file.
        assert start(client, first).status_code == 413
        r = message_batch(client)
        assert r.status_code == 413 and r.json()["type"] == "error"
        client.delete(f"/v1/files/{first}", headers=ANN)
        assert upload(client, content).status_code == 200


def test_results_are_kept_even_past_the_limit():
    content = jsonl(line("a", "hello"))
    with TestClient(gateway(batch_max_stored_bytes=len(content) + 1)) as client:
        batch = ended(client, start(client, upload(client, content).json()["id"]).json()["id"])
        out = client.get(f"/v1/files/{batch['output_file_id']}/content", headers=ANN)
        assert json.loads(out.text)["response"]["status_code"] == 200
        assert upload(client, b"x").status_code == 413  # and now there is no room


def test_open_batches_are_limited_per_tenant_over_both_apis():
    backend = Stuck()
    with TestClient(gateway(backend, batch_max_open=2)) as client:
        source = upload(client, jsonl(line("a", "hello"))).json()["id"]
        first = start(client, source).json()["id"]
        assert message_batch(client).status_code == 200
        r = start(client, source)
        assert r.status_code == 429 and r.json()["error"]["code"] == "too_many_open_batches"
        r = message_batch(client)
        assert r.status_code == 429 and r.json()["error"]["type"] == "rate_limit_error"
        assert message_batch(client, BOB).status_code == 200
        backend.go.set()
        ended(client, first)
        assert start(client, source).status_code == 200


def test_flags_set_the_limits_and_zero_lifts_them():
    def store(*flags):
        return build_app(build_parser().parse_args(list(flags))).state.batches

    assert (store().max_open, store().max_stored_bytes) == (100, 10 * 2**30)
    limited = store("--batch-max-open", "3", "--batch-storage-mb", "0.5")
    assert (limited.max_open, limited.max_stored_bytes) == (3, 2**19)
    free = store("--batch-max-open", "0", "--batch-storage-mb", "0")
    assert (free.max_open, free.max_stored_bytes) == (None, None)


@pytest.mark.parametrize("limit", ["batch_max_open", "batch_max_stored_bytes"])
def test_a_negative_limit_is_refused_at_the_start(limit):
    """Rather than every batch later on."""
    with pytest.raises(ValueError, match="limits"):
        gateway(**{limit: -1})
