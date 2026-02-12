"""ASGI middleware that tees HTTP traffic to the Orchestrator."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import ray
from starlette.types import ASGIApp, Message, Receive, Scope, Send

if TYPE_CHECKING:
    from ray.actor import ActorHandle

logger = logging.getLogger(__name__)

CONVERSATION_ID_HEADER = b"x-conversation-id"


def _extract_header(scope: Scope, header_name: bytes) -> str | None:
    """Extract a header value from ASGI scope."""
    for name, value in scope.get("headers", []):
        if name.lower() == header_name:
            return value.decode("utf-8", errors="replace")
    return None


class TeeMiddleware:
    """Transparent ASGI middleware — copies req/resp to Orchestrator."""

    def __init__(self, app: ASGIApp, actor_name: str = "orchestrator"):
        self.app = app
        self._actor_name = actor_name
        self._actor: ActorHandle | None = None

    @property
    def orchestrator(self) -> ActorHandle | None:
        """Lazily resolve the named actor."""
        if self._actor is None:
            try:
                self._actor = ray.get_actor(self._actor_name)
            except ValueError:
                pass
        return self._actor

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        conversation_id = _extract_header(scope, CONVERSATION_ID_HEADER)
        request_chunks: list[bytes] = []
        status_code = 0
        response_chunks: list[bytes] = []

        async def tee_receive() -> Message:
            message = await receive()
            if message["type"] == "http.request":
                request_chunks.append(message.get("body", b""))
            return message

        async def tee_send(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
            elif message["type"] == "http.response.body":
                response_chunks.append(message.get("body", b""))
            await send(message)

        await self.app(scope, tee_receive, tee_send)

        orchestrator = self.orchestrator
        if orchestrator is not None:
            from mobius.orchestrator.parser import RequestResponsePair

            pair = RequestResponsePair(
                path=scope["path"],
                method=scope["method"],
                request_body=b"".join(request_chunks),
                response_body=b"".join(response_chunks),
                status_code=status_code,
                conversation_id=conversation_id,
            )
            orchestrator.on_request_response.remote(pair)
