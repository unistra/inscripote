"""Anti-framing response headers (clickjacking protection).

Every HTTP response carries a Content-Security-Policy ``frame-ancestors``
directive and the legacy ``X-Frame-Options`` fallback, so no page of the
application can be embedded in a third-party iframe. Headers already set
downstream (same name) are left untouched.
"""

from starlette.types import ASGIApp, Message, Receive, Scope, Send

FRAME_ANCESTORS_POLICY = "frame-ancestors 'none'"
X_FRAME_OPTIONS_POLICY = "DENY"

_SECURITY_HEADERS: list[tuple[bytes, bytes]] = [
    (b"content-security-policy", FRAME_ANCESTORS_POLICY.encode()),
    (b"x-frame-options", X_FRAME_OPTIONS_POLICY.encode()),
]


class SecurityHeadersMiddleware:
    """Pure ASGI middleware injecting the anti-framing headers."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_security_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = list(message.get("headers") or [])
                present = {name for name, _ in headers}
                headers.extend(
                    header for header in _SECURITY_HEADERS if header[0] not in present
                )
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_with_security_headers)
