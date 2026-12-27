"""Thread-safe Server-Sent Events (SSE) event broker."""

from __future__ import annotations

import asyncio
import json
from typing import Any


class EventBroker:
    """Broadcasts JSON events to connected SSE subscribers from async or worker threads."""

    def __init__(self, max_queue_size: int = 200) -> None:
        self._subscribers: set[asyncio.Queue[str]] = set()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._max_queue_size = max_queue_size

    def attach_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        """Capture the running ASGI event loop for thread-safe broadcasts."""
        self._loop = loop

    def subscribe(self) -> asyncio.Queue[str]:
        """Register a new SSE subscriber queue."""
        queue: asyncio.Queue[str] = asyncio.Queue(maxsize=self._max_queue_size)
        self._subscribers.add(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue[str]) -> None:
        """Remove a disconnected SSE subscriber queue."""
        self._subscribers.discard(queue)

    def _enqueue(self, encoded: str) -> None:
        stale: list[asyncio.Queue[str]] = []
        for queue in list(self._subscribers):
            if queue.full():
                try:
                    queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                queue.put_nowait(encoded)
            except asyncio.QueueFull:
                stale.append(queue)
        for q in stale:
            self._subscribers.discard(q)

    def publish_threadsafe(self, event_type: str, payload: dict[str, Any]) -> None:
        """Publish an event safely from either the event loop thread or worker threads."""
        encoded = f"event: {event_type}\ndata: {json.dumps(payload, ensure_ascii=False, default=str)}\n\n"
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is loop:
            self._enqueue(encoded)
        else:
            loop.call_soon_threadsafe(self._enqueue, encoded)


event_broker = EventBroker()
