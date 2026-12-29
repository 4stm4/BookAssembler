"""Apply the gateway login to direct REST and WebSocket connections."""

import base64
import hmac
import time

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
            path = scope["path"]
            root = scope.get("root_path", "").rstrip("/")
            if root and path.startswith(root + "/"):
                path = path[len(root):]
            # Every route under /api/v1/corpora enforces its own scoped Bearer token.
            is_corpus = path == "/api/v1/corpora" or path.startswith("/api/v1/corpora/")
            if (path == "/api/v1" or path.startswith("/api/v1/")) and not is_corpus and not self._authenticated(
                HTTPConnection(scope)
            ):
                if scope["type"] == "websocket":
                    await send({"type": "websocket.close", "code": 1008})
                else:
                    response = JSONResponse({"detail": "Unauthorized"}, status_code=401, headers={
                        "WWW-Authenticate": 'Basic realm="BookAssembler", charset="UTF-8"',
                    })
                    await response(scope, receive, send)
                return
        await self.app(scope, receive, send)
