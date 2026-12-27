"""Refuses request bodies over a size limit with a 413.

Every endpoint reads the whole body into memory, so without a limit one client can
take all of it. A body that announces its size is refused before it is read; one
sent in chunks, as soon as it passes the limit.
"""

from __future__ import annotations

import json


class BodyLimitMiddleware:
    def __init__(self, app, max_bytes: int) -> None:
        self.app, self.max_bytes = app, max_bytes

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        announced = dict(scope["headers"]).get(b"content-length", b"")
        if announced.isdigit() and int(announced) > self.max_bytes:
            await self._refuse(scope, send)
            return

        seen, too_large, started = 0, False, False

        async def counted_receive():
            nonlocal seen, too_large
            if too_large:
                return {"type": "http.disconnect"}
            message = await receive()
            seen += len(message.get("body", b""))
            if seen > self.max_bytes:
                too_large = True
                return {"type": "http.disconnect"}
            return message

        async def guarded_send(message) -> None:
            nonlocal started
            if too_large and not started:
                return  # whatever the app makes of the cut-off body
            started = True
            await send(message)

        try:
            await self.app(scope, counted_receive, guarded_send)
        except Exception:
            if not too_large or started:
                raise
        if too_large and not started:
            await self._refuse(scope, send)

    async def _refuse(self, scope, send) -> None:
        message = f"the request body is over this gateway's limit of {self.max_bytes / 1e6:g} MB"
        if scope["path"].startswith("/v1/messages"):
            body = {"type": "error", "error": {"type": "request_too_large", "message": message}}
        else:
            body = {"error": {"message": message, "type": "invalid_request_error", "code": "request_too_large"}}
        # The rest of the body is not read, so the connection cannot be used again.
        headers = [(b"content-type", b"application/json"), (b"connection", b"close")]
        await send({"type": "http.response.start", "status": 413, "headers": headers})
        await send({"type": "http.response.body", "body": json.dumps(body).encode()})
