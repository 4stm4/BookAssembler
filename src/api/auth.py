"""Apply the gateway login to direct REST and WebSocket connections."""

import base64
import hmac
import posixpath
import time
from urllib.parse import urlparse

from starlette.requests import HTTPConnection
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send


class APIAuthMiddleware:
    def __init__(self, app: ASGIApp, *, user: str, password: str) -> None:
        self.app = app
        self.user = user.encode("utf-8")
        self.password = password.encode("utf-8")

    def _valid_session(self, cookie: str) -> bool:
        expiry, sep, signature = cookie.partition(".")
        if not sep or not expiry.isascii() or not expiry.isdigit():
            return False
        try:
            expires_at = int(expiry)
        except ValueError:
            return False
        if expires_at <= int(time.time()):
            return False
        # Match the expiring web gateway session format in server.ts.
        expected = hmac.digest(
            self.password, b"kae-session:" + self.user + b":" + expiry.encode("ascii"), "sha256"
        ).hex()
        return hmac.compare_digest(signature.encode("utf-8"), expected.encode("ascii"))

    def _authenticated(self, connection: HTTPConnection) -> bool:
        if self._valid_session(connection.cookies.get("kae_session", "")):
            return True

        scheme, _, credentials = connection.headers.get("authorization", "").partition(" ")
        if scheme.lower() != "basic":
            return False
        try:
            user, delimiter, password = base64.b64decode(credentials.strip(), validate=True).partition(b":")
        except ValueError:
            return False
        valid_user = hmac.compare_digest(user, self.user)
        valid_password = hmac.compare_digest(password, self.password)
        return bool(delimiter) and valid_user and valid_password

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] in {"http", "websocket"}:
            raw_path = scope["path"]
            root = scope.get("root_path", "").rstrip("/")
            if root and raw_path.startswith(root + "/"):
                raw_path = raw_path[len(root):]
            path = posixpath.normpath(raw_path) if raw_path else "/"
            if not path.startswith("/"):
                path = "/" + path
            # Every route under /api/v1/corpora enforces its own scoped Bearer token.
            has_dot_segments = any(part == ".." for part in raw_path.split("/"))
            is_corpus = not has_dot_segments and (path == "/api/v1/corpora" or path.startswith("/api/v1/corpora/"))
            if (path == "/api/v1" or path.startswith("/api/v1/")) and not is_corpus:
                conn = HTTPConnection(scope)
                if scope["type"] == "websocket":
                    origin = conn.headers.get("origin")
                    host = conn.headers.get("host")
                    if origin and self._valid_session(conn.cookies.get("kae_session", "")):
                        try:
                            origin_host = urlparse(origin).netloc
                        except ValueError:
                            origin_host = ""
                        if not origin_host or origin_host != host:
                            await send({"type": "websocket.close", "code": 1008})
                            return
                if not self._authenticated(conn):
                    if scope["type"] == "websocket":
                        await send({"type": "websocket.close", "code": 1008})
                    else:
                        response = JSONResponse({"detail": "Unauthorized"}, status_code=401, headers={
                            "WWW-Authenticate": 'Basic realm="BookAssembler", charset="UTF-8"',
                        })
                        await response(scope, receive, send)
                    return
        await self.app(scope, receive, send)
