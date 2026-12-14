from starlette.datastructures import Headers
from starlette.middleware.gzip import GZipMiddleware, GZipResponder, IdentityResponder
from starlette.types import ASGIApp, Message, Receive, Scope, Send

EXCLUDED_CONTENT_TYPE_PREFIXES: tuple[str, ...] = (
    'text/event-stream',
    'application/zip',
    'application/gzip',
    'application/x-gzip',
    'application/zstd',
    'application/pdf',
    'application/octet-stream',
    'image/png',
    'image/jpeg',
    'image/webp',
    'image/gif',
    'image/avif',
    'video/',
    'audio/',
)


class _SelectiveGZipResponder(GZipResponder):
    """Skip GZip compression for SSE, no-transform, and precompressed binary responses."""

    async def send_with_compression(self, message: Message) -> None:
        """Mark excluded content types and no-transform responses before any body bytes flush."""
        await super().send_with_compression(message)
        if message['type'] == 'http.response.start':
            headers = Headers(raw=self.initial_message['headers'])
            content_type = headers.get('content-type', '').lower()
            cache_control = headers.get('cache-control', '').lower()
            if content_type.startswith(EXCLUDED_CONTENT_TYPE_PREFIXES) or 'no-transform' in cache_control:
                self.content_type_is_excluded = True


class SelectiveGZipMiddleware(GZipMiddleware):
    """Compress compressible HTTP payloads while bypassing SSE and binary media streams."""

    def __init__(self, app: ASGIApp, minimum_size: int = 1024, compresslevel: int = 5) -> None:
        """Configure minimum response size and zlib compression level."""
        super().__init__(app, minimum_size=minimum_size, compresslevel=compresslevel)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Apply selective gzip responder when client advertises gzip support."""
        if scope['type'] != 'http':
            await self.app(scope, receive, send)
            return

        headers = Headers(scope=scope)
        responder: ASGIApp
        if 'gzip' in headers.get('Accept-Encoding', '').lower():
            responder = _SelectiveGZipResponder(self.app, self.minimum_size, compresslevel=self.compresslevel)
        else:
            responder = IdentityResponder(self.app, self.minimum_size)

        await responder(scope, receive, send)
