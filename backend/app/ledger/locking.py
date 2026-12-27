"""Deterministic lock ordering for concurrency-safe account & idempotency operations."""

from __future__ import annotations

import threading
from collections.abc import Iterable, Iterator
from contextlib import contextmanager

from app.config import SYSTEM_FUNDING_ACCOUNT_ID, SYSTEM_SUSPENSE_HOLD_ACCOUNT_ID

# 시스템 계정은 항상 사용자 계좌보다 뒤 순위(rank 1)로 잠궈 2단계 잠금에서도 교착 상태를 피합니다.
SYSTEM_ACCOUNT_IDS = frozenset({SYSTEM_FUNDING_ACCOUNT_ID, SYSTEM_SUSPENSE_HOLD_ACCOUNT_ID})


def canonical_lock_order(account_ids: Iterable[str]) -> list[str]:
    """사용자 계좌(rank 0) -> 시스템 계좌(rank 1) 순으로 정렬된 고유 계좌 ID 목록을 반환합니다."""
    return sorted(set(account_ids), key=lambda aid: (1 if aid in SYSTEM_ACCOUNT_IDS else 0, aid))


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
        """Acquire locks for unique account IDs in canonical order and release in reverse."""
        ordered_ids = canonical_lock_order(account_ids)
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
