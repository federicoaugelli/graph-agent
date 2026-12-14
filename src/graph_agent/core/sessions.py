from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

SHARED_SESSION_KEY = "shared"


class ThreadStore(Protocol):
    async def delete_thread(self, thread_id: str) -> None: ...
    async def thread_generations(self, key: str) -> tuple[int, int, float] | None: ...
    async def start_thread(self, thread_id: str) -> None: ...


@dataclass(slots=True)
class _Session:
    generation: int
    last_seen: float


class SessionManager:
    """Owns the single shared LangGraph thread used by every transport.

    All channels (CLI, Telegram, HTTP, realtime, voice) talk to the same brain
    session: thread id = "{key}:{generation}". An explicit reset bumps the
    generation and purges the previous thread's checkpoints; an idle TTL reset
    bumps the generation but keeps the old thread archived. Transports call
    ``touch`` while a run produces events so long active runs never expire.
    """

    def __init__(
        self,
        store: ThreadStore,
        ttl_minutes: int | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.store = store
        self.ttl_seconds = ttl_minutes * 60 if ttl_minutes else None
        self._clock = clock
        self._session: _Session | None = None
        self._highest = 0
        self._lock = asyncio.Lock()

    async def _restore(self) -> None:
        if self._session is not None:
            return
        saved = await self.store.thread_generations(SHARED_SESSION_KEY)
        if saved is not None:
            generation, self._highest, seen = saved
            age = max(0.0, time.time() - seen)
            self._session = _Session(generation, self._clock() - age)

    async def thread_id(self) -> str:
        async with self._lock:
            await self._restore()
            now = self._clock()
            if self._session is None:
                self._highest = 1
                self._session = _Session(1, now)
            elif self._expired(self._session, now):
                return await self._reset(purge=False)
            self._session.last_seen = now
            return self._thread(self._session.generation)

    def touch(self) -> None:
        """Refresh the idle clock while a run is active (call per event)."""
        if self._session is not None:
            self._session.last_seen = self._clock()

    async def reset(self, *, purge: bool = True) -> str:
        async with self._lock:
            await self._restore()
            return await self._reset(purge=purge)

    async def _reset(self, *, purge: bool) -> str:
        generation = self._highest + 1
        if purge:
            previous = self._session.generation if self._session else generation
            await self.store.delete_thread(self._thread(previous))
        await self.store.start_thread(self._thread(generation))
        self._highest = generation
        self._session = _Session(generation=generation, last_seen=self._clock())
        return self._thread(generation)

    def _expired(self, session: _Session, now: float) -> bool:
        if self.ttl_seconds is None:
            return False
        return now - session.last_seen > self.ttl_seconds

    @staticmethod
    def _thread(generation: int) -> str:
        return f"{SHARED_SESSION_KEY}:{generation}"
