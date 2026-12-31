"""The page at /dashboard: who gets what, and that it matches what /stats sends."""

import re

import pytest
from fastapi.testclient import TestClient

from softmaxx.gateway.app import create_app
from softmaxx.gateway.backends import MockBackend
from softmaxx.gateway.dashboard import FILES, HERE
from softmaxx.gateway.metrics import GatewayMetrics
from softmaxx.gateway.tenants import TenantLimiter

SCRIPT = (HERE / "dashboard.js").read_text()
PAGE = (HERE / "index.html").read_text()


@pytest.fixture
def client():
    tenants = TenantLimiter(api_keys={"sk-a": "secret-team"})
    return TestClient(create_app(MockBackend(time_scale=0), tenants=tenants, metrics_token="t"))


def test_the_page_opens_without_a_key_but_the_numbers_do_not(client):
    page = client.get("/dashboard")
    assert page.status_code == 200 and "secret-team" not in page.text
    assert "script-src 'self'" in page.headers["content-security-policy"]
    assert client.get("/stats").status_code == 401


def test_serves_its_own_files_and_nothing_else(client):
    linked = set(re.findall(r'(?:href|src)="dashboard/([^"]+)"', PAGE))
    fonts = set(re.findall(r"url\(([^)]+)\)", (HERE / "dashboard.css").read_text()))
    assert linked | fonts == set(FILES)
    for name, media_type in FILES.items():
        reply = client.get(f"/dashboard/{name}")
        assert reply.status_code == 200 and reply.headers["content-type"].startswith(media_type)
    for name in ("__init__.py", "nope", "..%2Fapp.py", "%2Fetc%2Fpasswd"):
        assert client.get(f"/dashboard/{name}").status_code == 404


def test_loads_nothing_from_other_sites():
    sources = PAGE + SCRIPT + (HERE / "dashboard.css").read_text()
    assert set(re.findall(r"https?://[^'\"\s)]+", sources)) <= {"http://www.w3.org/2000/svg"}


def test_client_text_never_becomes_markup():
    assert not re.search(r"innerHTML|outerHTML|insertAdjacentHTML|document\.write", SCRIPT)


def test_the_script_knows_every_outcome_and_every_element_it_uses():
    named = SCRIPT.split("const OUTCOMES = {")[1].split("};")[0]
    assert set(re.findall(r"^  (\w+):", named, re.M)) == set(GatewayMetrics().by_outcome)
    used = set(re.findall(r"\$\('([\w-]+)'\)", SCRIPT)) | set(re.findall(r"table\('([\w-]+)'", SCRIPT))
    assert used - set(re.findall(r'id="([\w-]+)"', PAGE)) == {"queue-table"}  # made by the script
