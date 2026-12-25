"""Apply the gateway login to direct REST and WebSocket connections."""

import base64
import hmac

from starlette.requests import HTTPConnection
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send


class APIAuthMiddleware:
    def __init__(self, app: ASGIApp, *, user: str, password: str) -> None:
        self.app = app
        self.user = user.encode("utf-8")
        self.password = password.encode("utf-8")
        # Match the existing web gateway session format in server.ts.
        self.session = hmac.digest(self.password, b"kae-session:" + self.user, "sha256").hex().encode("ascii")

    def _authenticated(self, connection: HTTPConnection) -> bool:
        cookie = connection.cookies.get("kae_session", "").encode("utf-8")
        if hmac.compare_digest(cookie, self.session):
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
            if (path == "/api/v1" or path.startswith("/api/v1/")) and not self._authenticated(HTTPConnection(scope)):
                if scope["type"] == "websocket":
                    await send({"type": "websocket.close", "code": 1008})
                else:
                    response = JSONResponse({"detail": "Unauthorized"}, status_code=401, headers={
                        "WWW-Authenticate": 'Basic realm="BookAssembler", charset="UTF-8"',
                    })
                    await response(scope, receive, send)
                return
        await self.app(scope, receive, send)
