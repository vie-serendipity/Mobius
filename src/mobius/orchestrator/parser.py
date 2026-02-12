"""Parse OpenAI-compatible chat completions."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field


@dataclass(slots=True)
class RequestResponsePair:
    """A single request-response pair from the proxy."""

    path: str
    method: str
    request_body: bytes
    response_body: bytes
    status_code: int
    conversation_id: str | None = None
    timestamp: float = field(default_factory=time.time)


def build_messages(pairs: list[RequestResponsePair]) -> list[dict]:
    """Build a deduplicated chronological message list from request-response pairs."""
    messages: list[dict] = []
    seen: set[str] = set()

    for pair in pairs:
        # Parse request messages
        try:
            req = json.loads(pair.request_body)
            for msg in req.get("messages", []):
                role = msg.get("role", "")
                content = msg.get("content", "")
                key = f"{role}:{content}"
                if key not in seen:
                    messages.append({"role": role, "content": content})
                    seen.add(key)
        except (json.JSONDecodeError, KeyError):
            pass

        # Parse response
        try:
            resp = json.loads(pair.response_body)
            content = resp["choices"][0]["message"]["content"]
            key = f"assistant:{content}"
            if key not in seen:
                messages.append({"role": "assistant", "content": content})
                seen.add(key)
        except (json.JSONDecodeError, KeyError, IndexError):
            pass

    return messages
