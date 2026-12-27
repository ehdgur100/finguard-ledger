"""Double-entry ledger conservation, idempotency, locking, and concurrency invariant tests."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest
from sqlalchemy import func, select

from app.config import SYSTEM_SUSPENSE_HOLD_ACCOUNT_ID
from app.ledger.reconciliation import run_reconciliation
from app.ledger.service import (
    AccountFrozenError,
    CaseAlreadyResolvedError,
    IdempotencyConflictError,
    InsufficientFundsError,
    deposit,
    execute_transfer,
    resolve_fraud_case,
    set_account_freeze,
)
from app.models import Account, JournalEntry


def test_double_entry_conservation_across_lifecycle(isolated_env):
    sf = isolated_env["session_factory"]
    fds = isolated_env["fds_engine"]
    lm = isolated_env["lock_manager"]

    with sf() as db:
        deposit(db, account_id="ACC-A", amount_minor=10_000_000, idempotency_key="dep-a", lock_manager=lm)
        deposit(db, account_id="ACC-B", amount_minor=5_000_000, idempotency_key="dep-b", lock_manager=lm)

        # 1. Normal approved transfer
        res_ok = execute_transfer(
            db,
            sender_account_id="ACC-A",
            receiver_account_id="ACC-B",
            amount_minor=200_000,
            idempotency_key="tx-ok-1",
            fds_engine=fds,
            simulated_hour=14,
            lock_manager=lm,
        )
        assert res_ok.transfer.decision == "APPROVE"
        assert res_ok.transfer.status == "POSTED"

        # 2. High-risk night + new beneficiary + high amount -> HOLD (or BLOCK)
        res_hold = execute_transfer(
            db,
            sender_account_id="ACC-A",
            receiver_account_id="ACC-C",
            amount_minor=3_500_000,
            idempotency_key="tx-hold-1",
            fds_engine=fds,
            simulated_hour=2,
            lock_manager=lm,
        )
        assert res_hold.transfer.decision == "HOLD"
        assert res_hold.transfer.status == "HELD"
        assert res_hold.fraud_case is not None
        assert db.get(Account, SYSTEM_SUSPENSE_HOLD_ACCOUNT_ID).balance_minor == 3_500_000

        # Resolve first hold with APPROVE (release to ACC-C)
        case, tx, _ = resolve_fraud_case(
            db,
            case_id=res_hold.fraud_case.id,
            action="APPROVE",
            reviewer="TEST_OFFICER",
            note="본인 확인 완료",
            lock_manager=lm,
        )
        assert case.status == "APPROVED"
        assert tx.status == "RELEASED"
        assert db.get(Account, "ACC-C").balance_minor == 3_500_000
        assert db.get(Account, SYSTEM_SUSPENSE_HOLD_ACCOUNT_ID).balance_minor == 0

        # Double-resolve should fail with CaseAlreadyResolvedError
        with pytest.raises(CaseAlreadyResolvedError):
            resolve_fraud_case(
                db,
                case_id=case.id,
                action="REJECT",
                reviewer="TEST_OFFICER",
                lock_manager=lm,
            )

        # 3. Another HOLD -> REJECT (reversal back to ACC-B)
        res_hold_2 = execute_transfer(
            db,
            sender_account_id="ACC-B",
            receiver_account_id="ACC-C",
            amount_minor=3_200_000,
            idempotency_key="tx-hold-2",
            fds_engine=fds,
            simulated_hour=3,
            lock_manager=lm,
        )
        assert res_hold_2.transfer.status == "HELD"
        assert res_hold_2.fraud_case is not None
        bal_b_held = db.get(Account, "ACC-B").balance_minor

        resolve_fraud_case(
            db,
            case_id=res_hold_2.fraud_case.id,
            action="REJECT",
            reviewer="TEST_OFFICER",
            note="의심 거래 거절",
            lock_manager=lm,
        )
        assert db.get(Account, "ACC-B").balance_minor == bal_b_held + 3_200_000

        report = run_reconciliation(db)
        assert report.is_balanced is True
        assert report.global_balance_sum_minor == 0
        assert report.suspense_hold_balance_minor == 0
        assert report.discrepancies == []


def test_idempotency_replay_and_payload_conflict(isolated_env):
    sf = isolated_env["session_factory"]
    fds = isolated_env["fds_engine"]
    lm = isolated_env["lock_manager"]

    with sf() as db:
        deposit(db, account_id="ACC-A", amount_minor=1_000_000, idempotency_key="dep-idem", lock_manager=lm)

        first = execute_transfer(
            db,
            sender_account_id="ACC-A",
            receiver_account_id="ACC-B",
            amount_minor=100_000,
            idempotency_key="same-key-001",
            fds_engine=fds,
            memo="정산",
            simulated_hour=14,
            lock_manager=lm,
        )
        assert first.idempotent_replay is False
        entries_after_first = db.scalar(select(func.count(JournalEntry.id)))

        replay = execute_transfer(
            db,
            sender_account_id="ACC-A",
            receiver_account_id="ACC-B",
            amount_minor=100_000,
            idempotency_key="same-key-001",
            fds_engine=fds,
            memo="정산",
            simulated_hour=14,
            lock_manager=lm,
        )
        assert replay.idempotent_replay is True
        assert replay.transfer.id == first.transfer.id
        assert db.scalar(select(func.count(JournalEntry.id))) == entries_after_first
        assert db.get(Account, "ACC-A").balance_minor == 900_000

        # Mutating amount with the same Idempotency-Key must raise conflict
        with pytest.raises(IdempotencyConflictError):
            execute_transfer(
                db,
                sender_account_id="ACC-A",
                receiver_account_id="ACC-B",
                amount_minor=150_000,
                idempotency_key="same-key-001",
                fds_engine=fds,
                memo="정산",
                simulated_hour=14,
                lock_manager=lm,
            )


def test_concurrent_double_spend_prevention(isolated_env):
    sf = isolated_env["session_factory"]
    fds = isolated_env["fds_engine"]
    lm = isolated_env["lock_manager"]

    with sf() as db:
        deposit(db, account_id="ACC-A", amount_minor=1_000_000, idempotency_key="dep-race", lock_manager=lm)

    def attempt(idx: int) -> str:
        with sf() as wdb:
            try:
                execute_transfer(
                    wdb,
                    sender_account_id="ACC-A",
                    receiver_account_id="ACC-B",
                    amount_minor=700_000,
                    idempotency_key=f"race-key-{idx}",
                    fds_engine=fds,
                    simulated_hour=13,
                    lock_manager=lm,
                )
                return "OK"
            except InsufficientFundsError:
                return "INSUFFICIENT"

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(attempt, range(8)))

    assert results.count("OK") == 1
    assert results.count("INSUFFICIENT") == 7

    with sf() as db:
        assert db.get(Account, "ACC-A").balance_minor == 300_000
        report = run_reconciliation(db)
        assert report.is_balanced is True


def test_bidirectional_concurrent_transfers_no_deadlock(isolated_env):
    sf = isolated_env["session_factory"]
    fds = isolated_env["fds_engine"]
    lm = isolated_env["lock_manager"]

    with sf() as db:
        deposit(db, account_id="ACC-A", amount_minor=2_000_000, idempotency_key="dep-bi-a", lock_manager=lm)
        deposit(db, account_id="ACC-B", amount_minor=2_000_000, idempotency_key="dep-bi-b", lock_manager=lm)

    def worker(idx: int) -> None:
        sender, receiver = ("ACC-A", "ACC-B") if idx % 2 == 0 else ("ACC-B", "ACC-A")
        with sf() as wdb:
            execute_transfer(
                wdb,
                sender_account_id=sender,
                receiver_account_id=receiver,
                amount_minor=50_000,
                idempotency_key=f"bi-tx-{idx}",
                fds_engine=fds,
                simulated_hour=14,
                lock_manager=lm,
            )

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(worker, range(20)))

    with sf() as db:
        bal_a = db.get(Account, "ACC-A").balance_minor
        bal_b = db.get(Account, "ACC-B").balance_minor
        assert bal_a + bal_b == 4_000_000
        assert run_reconciliation(db).is_balanced is True


def test_frozen_account_cannot_send(isolated_env):
    sf = isolated_env["session_factory"]
    fds = isolated_env["fds_engine"]
    lm = isolated_env["lock_manager"]

    with sf() as db:
        deposit(db, account_id="ACC-A", amount_minor=500_000, idempotency_key="dep-freeze", lock_manager=lm)
        set_account_freeze(db, account_id="ACC-A", frozen=True, actor="TEST", reason="탈취 의심", lock_manager=lm)

        with pytest.raises(AccountFrozenError):
            execute_transfer(
                db,
                sender_account_id="ACC-A",
                receiver_account_id="ACC-B",
                amount_minor=50_000,
                idempotency_key="frozen-tx-1",
                fds_engine=fds,
                lock_manager=lm,
            )
