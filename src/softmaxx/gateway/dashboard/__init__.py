"""``/dashboard``: what the gateway is doing now, for whoever runs it.

The page is static and holds no data, so anyone may load it. The numbers come
from ``/stats``, which keeps its own access rule: on a gateway with keys the page
asks for the metrics token or an admin key and sends it with each read. The key
stays in the browser tab. Nothing is loaded from other sites, so the page works
on a closed network.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, Response

HERE = Path(__file__).parent
FILES = {
    "dashboard.css": "text/css",
    "dashboard.js": "text/javascript",
    "instrument-sans-latin-wght-normal.woff2": "font/woff2",
    "geist-mono-latin-wght-normal.woff2": "font/woff2",
}
HEADERS = {
    # Tenant names come from clients. Even if one got into the page as markup,
    # the browser would run no script but ours and send nothing elsewhere.
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self'; style-src 'self'; font-src 'self'; "
        "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-cache",  # so an upgraded gateway shows its own page at once
}


def register_dashboard(app: FastAPI) -> None:
    @app.get("/dashboard", include_in_schema=False)
    async def dashboard() -> Response:
        return FileResponse(HERE / "index.html", media_type="text/html", headers=HEADERS)

    @app.get("/dashboard/{name}", include_in_schema=False)
    async def dashboard_file(name: str) -> Response:
        if name not in FILES:
            return Response(status_code=404)
        fonts = {"Cache-Control": "max-age=86400"} if FILES[name] == "font/woff2" else {}
        return FileResponse(HERE / name, media_type=FILES[name], headers=HEADERS | fonts)
