from __future__ import annotations

import json
import pytest

from app.sse_handler import SSEParserTransform, SSESerializerTransform


class TestSSEParserTransform:
    """Tests for SSE parser."""

    def test_parse_simple_event(self):
        """Test parsing a simple SSE event."""
        parser = SSEParserTransform()
        events = parser.feed("data: {\"type\": \"message_start\"}\n\n")
        assert len(events) == 1
        assert events[0]["data"]["type"] == "message_start"

    def test_parse_event_with_id(self):
        """Test parsing SSE event with id field."""
        parser = SSEParserTransform()
        events = parser.feed("id: 123\ndata: hello\n\n")
        assert len(events) == 1
        assert events[0]["id"] == "123"
        assert events[0]["data"] == "hello"

    def test_parse_event_with_type(self):
        """Test parsing SSE event with event type."""
        parser = SSEParserTransform()
        events = parser.feed("event: content_block_delta\ndata: {\"delta\": \"text\"}\n\n")
        assert len(events) == 1
        assert events[0]["event"] == "content_block_delta"
        assert events[0]["data"]["delta"] == "text"

    def test_parse_multiple_events(self):
        """Test parsing multiple SSE events."""
        parser = SSEParserTransform()
        data = "data: event1\n\ndata: event2\n\n"
        events = parser.feed(data)
        assert len(events) == 2
        assert events[0]["data"] == "event1"
        assert events[1]["data"] == "event2"

    def test_parse_partial_data(self):
        """Test parsing partial data chunks."""
        parser = SSEParserTransform()
        # Feed first part
        events1 = parser.feed("data: {\"type\": \"message_")
        assert len(events1) == 0
        # Feed second part
        events2 = parser.feed("start\"}\n\n")
        assert len(events2) == 1
        assert events2[0]["data"]["type"] == "message_start"


class TestSSESerializerTransform:
    """Tests for SSE serializer."""

    def test_serialize_simple_event(self):
        """Test serializing a simple SSE event."""
        event = {"data": {"type": "message_start"}}
        result = SSESerializerTransform.serialize(event)
        assert 'data: {"type": "message_start"}' in result
        assert result.endswith("\n\n")

    def test_serialize_with_id(self):
        """Test serializing event with id."""
        event = {"id": "123", "data": "hello"}
        result = SSESerializerTransform.serialize(event)
        assert "id: 123" in result
        assert "data: hello" in result

    def test_serialize_with_event_type(self):
        """Test serializing event with type."""
        event = {"event": "content_block_delta", "data": {"delta": "text"}}
        result = SSESerializerTransform.serialize(event)
        assert "event: content_block_delta" in result
        assert "delta" in result

    def test_serialize_string_data(self):
        """Test serializing string data."""
        event = {"data": "simple text"}
        result = SSESerializerTransform.serialize(event)
        assert "data: simple text" in result

    def test_serialize_dict_data(self):
        """Test serializing dict data as JSON."""
        event = {"data": {"key": "value", "nested": {"a": 1}}}
        result = SSESerializerTransform.serialize(event)
        parsed = json.loads(result.split("data: ")[1].split("\n")[0])
        assert parsed["key"] == "value"
        assert parsed["nested"]["a"] == 1
