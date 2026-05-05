from __future__ import annotations

import json
import logging
from typing import Any, AsyncGenerator

logger = logging.getLogger(__name__)


class SSEParserTransform:
    """Parses SSE text stream into event objects."""

    def __init__(self) -> None:
        self._buffer = ""

    def feed(self, data: str) -> list[dict[str, Any]]:
        """Feed data into the parser and return parsed events."""
        self._buffer += data
        events = []
        while "\n\n" in self._buffer:
            block, self._buffer = self._buffer.split("\n\n", 1)
            if block.strip():
                event = self._parse_block(block)
                if event:
                    events.append(event)
        return events

    @staticmethod
    def _parse_block(block: str) -> dict[str, Any] | None:
        """Parse a single SSE block."""
        event: dict[str, Any] = {}
        for line in block.split("\n"):
            if line.startswith("data: "):
                data = line[6:]
                try:
                    event["data"] = json.loads(data)
                except json.JSONDecodeError:
                    event["data"] = data
            elif line.startswith("event: "):
                event["event"] = line[7:]
            elif line.startswith("id: "):
                event["id"] = line[4:]
            elif line.startswith("retry: "):
                event["retry"] = int(line[7:])
        return event if event else None


class SSESerializerTransform:
    """Serializes event objects into SSE text stream."""

    @staticmethod
    def serialize(event: dict[str, Any]) -> str:
        """Serialize an event to SSE format."""
        lines = []
        if event.get("id"):
            lines.append(f"id: {event['id']}")
        if event.get("event"):
            lines.append(f"event: {event['event']}")
        if event.get("retry"):
            lines.append(f"retry: {event['retry']}")
        if "data" in event:
            data = event["data"]
            if isinstance(data, str):
                lines.append(f"data: {data}")
            else:
                lines.append(f"data: {json.dumps(data)}")
        lines.append("")
        lines.append("")
        return "\n".join(lines)


async def sse_stream_generator(
    stream: AsyncGenerator[Any, None],
    serializer: SSESerializerTransform | None = None,
) -> AsyncGenerator[str, None]:
    """Wrap a stream into SSE format."""
    serializer = serializer or SSESerializerTransform()
    async for event in stream:
        if isinstance(event, str):
            yield event
        elif isinstance(event, dict):
            yield serializer.serialize(event)
        else:
            yield f"data: {json.dumps(event)}\n\n"
