"""Deterministic lock ordering for concurrency-safe account & idempotency operations."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager


class AccountLockManager:
    """Serializes concurrent transfers using sorted lock acquisition to prevent deadlocks.

    When thread 1 transfers A -> B and thread 2 transfers B -> A simultaneously,
    both acquire locks in lexicographical order (A then B), eliminating lock-order inversion.
    """

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self._account_locks: dict[str, threading.Lock] = {}
        self._idempotency_locks: dict[str, threading.Lock] = {}

    def _get_account_lock(self, account_id: str) -> threading.Lock:
        with self._guard:
            lock = self._account_locks.get(account_id)
            if lock is None:
                lock = threading.Lock()
                self._account_locks[account_id] = lock
            return lock

    def _get_idempotency_lock(self, key: str) -> threading.Lock:
        with self._guard:
            lock = self._idempotency_locks.get(key)
            if lock is None:
                lock = threading.Lock()
                self._idempotency_locks[key] = lock
            return lock

    @contextmanager
    def acquire_accounts(self, *account_ids: str) -> Iterator[None]:
        """Acquire locks for unique account IDs in sorted order and release in reverse."""
        ordered_ids = sorted(set(account_ids))
        acquired: list[threading.Lock] = []
        try:
            for acc_id in ordered_ids:
                lock = self._get_account_lock(acc_id)
                lock.acquire()
                acquired.append(lock)
            yield
        finally:
            for lock in reversed(acquired):
                lock.release()

    @contextmanager
    def acquire_idempotency(self, key: str) -> Iterator[None]:
        """Serialize concurrent requests sharing the same Idempotency-Key."""
        lock = self._get_idempotency_lock(key)
        lock.acquire()
        try:
            yield
        finally:
            lock.release()


default_lock_manager = AccountLockManager()
