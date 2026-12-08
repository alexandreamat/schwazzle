"""Private access: who may use the app, by a key link per person.

Only when `<data>/access.json` exists (made by `add`). Then every request needs the cookie
that opening a key link (/access/<key>) sets, kept for MAX_AGE; without it a short page says
the site is private. Requests from this computer itself, not through a tunnel, need no key.
Keys are stored hashed, with the person they belong to; that person is passed on to the
journal (trace.who), so every recording says whose it is.
"""

import hashlib
import json
import secrets
from http.cookies import SimpleCookie
from pathlib import Path
from typing import Any

from starlette.types import ASGIApp, Receive, Scope, Send

from schwazzle import trace

COOKIE = "schwazzle_key"
MAX_AGE = 400 * 24 * 3600  # s: the longest a browser keeps a cookie
LOCAL = frozenset({"127.0.0.1", "::1"})
DENIED = b"""<!DOCTYPE html><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Schwazzle</title><body style="font: 18px system-ui; text-align: center; padding: 60px 20px">
<p style="font-size: 48px; margin: 0">&#x1F5E3;&#xFE0F;</p><h1>Schwazzle is private</h1>
<p>Open the link you were given to get in.</p></body>"""


def add(data_dir: Path, person: str) -> str:
    """A new key for `person`; returned once, only its hash is kept."""
    key = secrets.token_urlsafe(24)
    path = data_dir / "access.json"
    keys = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    keys[_hash(key)] = person
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(keys, indent=1), encoding="utf-8")
    return key


def _hash(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


class Gate:
    """ASGI middleware: lets through only those with a key (see the module)."""

    def __init__(self, app: ASGIApp, data_dir: Path) -> None:
        self.app = app
        self.path = data_dir / "access.json"

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket") or not self.path.exists():
            return await self.app(scope, receive, send)
        keys: dict[str, str] = json.loads(self.path.read_text(encoding="utf-8"))
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]}
        if scope["type"] == "http" and scope["path"].startswith("/access/"):
            key = scope["path"].removeprefix("/access/")
            if _hash(key) not in keys:
                return await _respond(send, 403, DENIED)
            secure = "; Secure" if headers.get("x-forwarded-proto") == "https" else ""
            cookie = f"{COOKIE}={key}; Max-Age={MAX_AGE}; Path=/; HttpOnly; SameSite=Lax{secure}"
            return await _respond(send, 303, b"", (("location", "/"), ("set-cookie", cookie)))
        client = (scope.get("client") or ("",))[0]
        tunnelled = "cf-connecting-ip" in headers or "x-forwarded-for" in headers
        if client in LOCAL and not tunnelled:
            person: str | None = "this computer"
        else:
            jar: SimpleCookie = SimpleCookie(headers.get("cookie", ""))
            person = keys.get(_hash(jar[COOKIE].value)) if COOKIE in jar else None
        if person is None:
            if scope["type"] == "websocket":
                return await send({"type": "websocket.close", "code": 1008})
            return await _respond(send, 403, DENIED)
        token = trace.who.set(person)
        try:
            await self.app(scope, receive, send)
        finally:
            trace.who.reset(token)


async def _respond(
    send: Send, status: int, body: bytes, headers: tuple[tuple[str, str], ...] = ()
) -> None:
    head: list[Any] = [(k.encode(), v.encode()) for k, v in headers]
    head.append((b"content-type", b"text/html; charset=utf-8"))
    await send({"type": "http.response.start", "status": status, "headers": head})
    await send({"type": "http.response.body", "body": body})
