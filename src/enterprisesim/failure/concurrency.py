"""
EnterpriseSim Concurrency Barrier Controller.

Provides deterministic concurrency scheduling, rendezvous synchronization,
and thread/task interleaving via named barriers, latches (events), and semaphores
with strict timeout protection against deadlocks.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
import contextlib
from contextlib import contextmanager
from contextvars import ContextVar
import logging
from typing import Any

from enterprisesim.core.exceptions import ConcurrencyTimeoutError

logger = logging.getLogger(__name__)


class ConcurrencyController:
    """
    Deterministic concurrency coordinator managing named synchronization primitives:
    - Named barriers (asyncio.Barrier) for simultaneous rendezvous of N coroutines.
    - Named latches (asyncio.Event) for one-to-many signaling.
    - Named semaphores (asyncio.Semaphore) for controlled resource access.
    - Deterministic turn-based interleaving sequences.
    """

    def __init__(self, default_timeout: float = 10.0) -> None:
        self.default_timeout = default_timeout
        self._barriers: dict[str, asyncio.Barrier] = {}
        self._timeouts: dict[str, float] = {}
        self._latches: dict[str, asyncio.Event] = {}
        self._semaphores: dict[str, asyncio.Semaphore] = {}
        self._current_turn: str | None = None
        self._turn_events: dict[str, asyncio.Event] = {}
        self._lock = asyncio.Lock()

    # --------------------------------------------------------------------------
    # Barrier Management (asyncio.Barrier)
    # --------------------------------------------------------------------------

    def register_barrier(
        self, name: str, parties: int = 2, timeout: float | None = None
    ) -> asyncio.Barrier:
        """Register or return an existing named barrier for N parties."""
        if timeout is not None:
            self._timeouts[name] = timeout
        if name in self._barriers:
            barrier = self._barriers[name]
            if barrier.parties == parties:
                return barrier
            # Parties mismatch; recreate
            logger.warning("Recreating barrier '%s' with parties=%d (was %d)", name, parties, barrier.parties)

        barrier = asyncio.Barrier(parties)
        self._barriers[name] = barrier
        logger.debug("Registered barrier '%s' with parties=%d", name, parties)
        return barrier

    def has_barrier(self, name: str) -> bool:
        """Check whether a named barrier is currently registered."""
        return name in self._barriers

    def get_barrier(self, name: str) -> asyncio.Barrier | None:
        """Retrieve named barrier if registered."""
        return self._barriers.get(name)

    async def wait_barrier(self, name: str, timeout: float | None = None) -> int:
        """
        Wait at named barrier until all parties arrive.
        Raises ConcurrencyTimeoutError if rendezvous does not complete within timeout.
        """
        barrier = self._barriers.get(name)
        if barrier is None:
            raise ValueError(f"Barrier '{name}' has not been registered")

        effective_timeout = (
            timeout
            if timeout is not None
            else self._timeouts.get(name, self.default_timeout)
        )

        try:
            return await asyncio.wait_for(barrier.wait(), timeout=effective_timeout)
        except TimeoutError as err:
            logger.error(
                "Barrier '%s' rendezvous timed out after %.2fs (%d/%d waiting)",
                name,
                effective_timeout,
                barrier.n_waiting,
                barrier.parties,
            )
            # Reset barrier to unblock any other hung tasks
            with contextlib.suppress(Exception):
                await barrier.reset()
            raise ConcurrencyTimeoutError(
                f"Barrier '{name}' timed out after {effective_timeout:.2f}s "
                f"({barrier.n_waiting}/{barrier.parties} waiting)",
                barrier_name=name,
                timeout=effective_timeout,
            ) from err
        except asyncio.BrokenBarrierError as err:
            logger.error("Barrier '%s' broken during wait", name)
            raise ConcurrencyTimeoutError(
                f"Barrier '{name}' broken during wait",
                barrier_name=name,
                timeout=effective_timeout,
            ) from err

    async def reset_barrier(self, name: str) -> None:
        """Reset a named barrier to unblock waiters and clear broken state."""
        barrier = self._barriers.get(name)
        if barrier is not None:
            await barrier.reset()

    # --------------------------------------------------------------------------
    # Latch / Event Management (asyncio.Event)
    # --------------------------------------------------------------------------

    def create_latch(self, name: str) -> asyncio.Event:
        """Create or return an existing named latch."""
        if name not in self._latches:
            self._latches[name] = asyncio.Event()
        return self._latches[name]

    def has_latch(self, name: str) -> bool:
        """Check whether a named latch exists."""
        return name in self._latches

    def signal_latch(self, name: str) -> None:
        """Signal (set) a named latch, waking all waiting coroutines."""
        latch = self.create_latch(name)
        latch.set()
        logger.debug("Signaled latch '%s'", name)

    def clear_latch(self, name: str) -> None:
        """Clear (reset) a named latch."""
        if name in self._latches:
            self._latches[name].clear()

    def is_latch_set(self, name: str) -> bool:
        """Check whether a named latch is currently set."""
        latch = self._latches.get(name)
        return latch.is_set() if latch else False

    async def wait_latch(self, name: str, timeout: float | None = None) -> bool:
        """
        Wait for a named latch to be signaled.
        Raises ConcurrencyTimeoutError if latch is not signaled within timeout.
        """
        latch = self.create_latch(name)
        effective_timeout = timeout if timeout is not None else self.default_timeout

        try:
            await asyncio.wait_for(latch.wait(), timeout=effective_timeout)
            return True
        except TimeoutError as err:
            logger.error("Latch '%s' wait timed out after %.2fs", name, effective_timeout)
            raise ConcurrencyTimeoutError(
                f"Latch '{name}' wait timed out after {effective_timeout:.2f}s",
                barrier_name=name,
                timeout=effective_timeout,
            ) from err

    # --------------------------------------------------------------------------
    # Semaphore Management (asyncio.Semaphore)
    # --------------------------------------------------------------------------

    def get_semaphore(self, name: str, capacity: int = 1) -> asyncio.Semaphore:
        """Get or initialize a named semaphore."""
        if name not in self._semaphores:
            self._semaphores[name] = asyncio.Semaphore(capacity)
        return self._semaphores[name]

    async def acquire_semaphore(self, name: str, timeout: float | None = None) -> bool:
        """Acquire named semaphore with timeout protection."""
        sem = self.get_semaphore(name)
        effective_timeout = timeout if timeout is not None else self.default_timeout

        try:
            await asyncio.wait_for(sem.acquire(), timeout=effective_timeout)
            return True
        except TimeoutError as err:
            raise ConcurrencyTimeoutError(
                f"Semaphore '{name}' acquire timed out after {effective_timeout:.2f}s",
                barrier_name=name,
                timeout=effective_timeout,
            ) from err

    def release_semaphore(self, name: str) -> None:
        """Release named semaphore."""
        if name in self._semaphores:
            self._semaphores[name].release()

    # --------------------------------------------------------------------------
    # Deterministic Turn-Based Interleaving
    # --------------------------------------------------------------------------

    def set_turn(self, party: str) -> None:
        """Set active turn to specified party and wake waiters."""
        self._current_turn = party
        if party in self._turn_events:
            self._turn_events[party].set()

    async def wait_turn(self, party: str, timeout: float | None = None) -> None:
        """Wait until it is the specified party's turn to proceed."""
        if self._current_turn == party:
            return

        if party not in self._turn_events:
            self._turn_events[party] = asyncio.Event()

        event = self._turn_events[party]
        event.clear()

        effective_timeout = timeout if timeout is not None else self.default_timeout
        try:
            await asyncio.wait_for(event.wait(), timeout=effective_timeout)
        except TimeoutError as err:
            raise ConcurrencyTimeoutError(
                f"Turn wait for '{party}' timed out after {effective_timeout:.2f}s "
                f"(current turn is '{self._current_turn}')",
                barrier_name=party,
                timeout=effective_timeout,
            ) from err

    def advance_turn(self, next_party: str) -> None:
        """Advance turn to next designated party."""
        self.set_turn(next_party)

    # --------------------------------------------------------------------------
    # Status & Introspection
    # --------------------------------------------------------------------------

    def get_status(self) -> dict[str, Any]:
        """Return introspection snapshot of all active barriers, latches, semaphores."""
        barriers_info = {
            name: {
                "parties": b.parties,
                "n_waiting": b.n_waiting,
                "broken": b.broken,
            }
            for name, b in self._barriers.items()
        }
        latches_info = {name: latch.is_set() for name, latch in self._latches.items()}
        semaphores_info = {name: s.locked() for name, s in self._semaphores.items()}

        return {
            "barriers": barriers_info,
            "latches": latches_info,
            "semaphores": semaphores_info,
            "current_turn": self._current_turn,
        }

    # --------------------------------------------------------------------------
    # Cleanup & Reset
    # --------------------------------------------------------------------------

    def reset_all(self) -> None:
        """Reset and discard all registered barriers, latches, and semaphores."""
        with contextlib.suppress(RuntimeError):
            loop = asyncio.get_running_loop()
            for barrier in self._barriers.values():
                if barrier.n_waiting > 0:
                    loop.create_task(barrier.reset())
        self._barriers.clear()
        self._timeouts.clear()
        self._latches.clear()
        self._semaphores.clear()
        self._turn_events.clear()
        self._current_turn = None
        logger.debug("Reset all concurrency controller primitives")


# Global singleton instance + ContextVar override for parallel benchmark workers
concurrency_controller = ConcurrencyController()
_scoped_concurrency_controller: ContextVar[ConcurrencyController | None] = ContextVar(
    "scoped_concurrency_controller", default=None
)


@contextmanager
def scoped_concurrency_controller_context(
    controller: ConcurrencyController | None = None,
) -> Iterator[ConcurrencyController]:
    """Bind an isolated ConcurrencyController for a parallel benchmark worker."""
    active = controller or ConcurrencyController()
    tok = _scoped_concurrency_controller.set(active)
    try:
        yield active
    finally:
        active.reset_all()
        _scoped_concurrency_controller.reset(tok)


def get_concurrency_controller() -> ConcurrencyController:
    """Return task-scoped ConcurrencyController if bound, else global singleton."""
    scoped = _scoped_concurrency_controller.get()
    return scoped if scoped is not None else concurrency_controller
