"""Idempotent database seeding with realistic Korean banking accounts and initial FDS cases."""

from __future__ import annotations

from datetime import timedelta

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import (
    BLACKLISTED_ACCOUNT_ID,
    DEFAULT_FDS_CONFIG,
    SYSTEM_FUNDING_ACCOUNT_ID,
    SYSTEM_SUSPENSE_HOLD_ACCOUNT_ID,
)
from app.fds.engine import HybridFdsEngine
from app.ledger.service import deposit, execute_transfer, record_audit_log
from app.models import Account, FdsConfig, JournalEntry, LedgerPosting, TransferRequest, utc_now

INITIAL_USER_ACCOUNTS: list[tuple[str, str, int, bool]] = [
    ("ACC-1001", "김민준", 12_000_000, False),
    ("ACC-1002", "이서연", 8_500_000, False),
    ("ACC-1003", "박지훈", 6_200_000, False),
    ("ACC-1004", "최유진", 15_000_000, False),
    ("ACC-1005", "정도현", 4_300_000, False),
    ("ACC-1006", "한소희", 9_800_000, False),
    ("ACC-1007", "강태우", 3_500_000, False),
    (BLACKLISTED_ACCOUNT_ID, "요주의계좌(제재대상)", 0, True),
]


def seed_database(db: Session, fds_engine: HybridFdsEngine) -> bool:
    """Seed accounts, baseline history, 2 OPEN fraud cases, and 1 BLOCK sample if DB is empty."""
    existing_count = db.scalar(select(Account.id).limit(1))
    if existing_count is not None:
        # Ensure singleton FdsConfig exists
        if db.get(FdsConfig, 1) is None:
            db.add(FdsConfig(id=1, updated_at=utc_now(), **DEFAULT_FDS_CONFIG))
            db.commit()
        return False

    now = utc_now()
    db.add(FdsConfig(id=1, updated_at=now, **DEFAULT_FDS_CONFIG))
    db.add(
        Account(
            id=SYSTEM_FUNDING_ACCOUNT_ID,
            owner_name="시스템 자금원(발행계정)",
            account_type="SYSTEM_FUNDING",
            balance_minor=0,
            version=0,
            status="ACTIVE",
            is_blacklisted=False,
            created_at=now,
        )
    )
    db.add(
        Account(
            id=SYSTEM_SUSPENSE_HOLD_ACCOUNT_ID,
            owner_name="FDS 보류 에스크로 계정",
            account_type="SUSPENSE_HOLD",
            balance_minor=0,
            version=0,
            status="ACTIVE",
            is_blacklisted=False,
            created_at=now,
        )
    )
    for acc_id, owner_name, _balance, blacklisted in INITIAL_USER_ACCOUNTS:
        db.add(
            Account(
                id=acc_id,
                owner_name=owner_name,
                account_type="USER",
                balance_minor=0,
                version=0,
                status="ACTIVE",
                is_blacklisted=blacklisted,
                created_at=now,
            )
        )
    db.commit()

    # Initial balances posted strictly through double-entry DEPOSIT entries
    for acc_id, owner_name, initial_balance, _ in INITIAL_USER_ACCOUNTS:
        if initial_balance > 0:
            deposit(
                db,
                account_id=acc_id,
                amount_minor=initial_balance,
                idempotency_key=f"seed-deposit-{acc_id}",
                description=f"{owner_name} 초기 개설 입금",
                actor="SEED",
            )

    # 18 realistic baseline normal transfers (backdated so they don't trip 1m/10m velocity limits)
    normal_transfers = [
        ("ACC-1001", "ACC-1002", 180_000, "점심 정산", 13),
        ("ACC-1001", "ACC-1002", 240_000, "모임 회비", 18),
        ("ACC-1001", "ACC-1003", 150_000, "도서 공동구매", 11),
        ("ACC-1002", "ACC-1001", 95_000, "커피값 정산", 14),
        ("ACC-1002", "ACC-1004", 320_000, "숙소 예약 분담", 19),
        ("ACC-1002", "ACC-1004", 210_000, "선물 정산", 16),
        ("ACC-1003", "ACC-1005", 130_000, "운동 레슨비", 10),
        ("ACC-1003", "ACC-1001", 280_000, "생활비 분담", 20),
        ("ACC-1004", "ACC-1006", 420_000, "스터디 공간 대관", 15),
        ("ACC-1004", "ACC-1006", 190_000, "식비 정산", 12),
        ("ACC-1004", "ACC-1002", 310_000, "장비 대여료", 17),
        ("ACC-1005", "ACC-1003", 85_000, "주차비 정산", 9),
        ("ACC-1005", "ACC-1007", 145_000, "식재료 분담", 18),
        ("ACC-1006", "ACC-1004", 260_000, "디자인 외주 잔금", 15),
        ("ACC-1006", "ACC-1001", 175_000, "교통비 정산", 13),
        ("ACC-1007", "ACC-1005", 120_000, "식사 정산", 12),
        ("ACC-1007", "ACC-1003", 160_000, "영화 티켓 정산", 19),
        ("ACC-1001", "ACC-1003", 200_000, "정기 생활비", 14),
    ]

    for idx, (sender_id, receiver_id, amount, memo, hour) in enumerate(normal_transfers, start=1):
        result = execute_transfer(
            db,
            sender_account_id=sender_id,
            receiver_account_id=receiver_id,
            amount_minor=amount,
            idempotency_key=f"seed-normal-{idx:03d}",
            fds_engine=fds_engine,
            memo=memo,
            simulated_hour=hour,
            actor="SEED",
        )
        # Backdate historical baseline transactions by hours so real-time velocity starts fresh
        backdated = now - timedelta(hours=36 - idx)
        result.transfer.created_at = backdated
        if result.assessment is not None:
            result.assessment.created_at = backdated
        if result.transfer.journal_entry_id:
            je = db.get(JournalEntry, result.transfer.journal_entry_id)
            if je:
                je.created_at = backdated
            for p in db.scalars(
                select(LedgerPosting).where(LedgerPosting.entry_id == result.transfer.journal_entry_id)
            ).all():
                p.created_at = backdated
        db.commit()

    feature_store = getattr(fds_engine, "feature_store", None)
    if feature_store is not None:
        try:
            feature_store.flush_prefix()
            feature_store.sync_from_db(db)
        except Exception:
            pass

    # Retrain ML model with normal seeded baselines
    fds_engine.retrain_from_history(db)

    # Seed 2 realistic HOLD transfers (so Case Workbench starts with actionable cases)
    execute_transfer(
        db,
        sender_account_id="ACC-1001",
        receiver_account_id="ACC-1006",
        amount_minor=3_400_000,
        idempotency_key="seed-hold-001",
        fds_engine=fds_engine,
        memo="신규 거래처 급송금",
        simulated_hour=2,
        actor="SEED",
    )
    execute_transfer(
        db,
        sender_account_id="ACC-1004",
        receiver_account_id="ACC-1007",
        amount_minor=3_200_000,
        idempotency_key="seed-hold-002",
        fds_engine=fds_engine,
        memo="중고 설비 계약금",
        simulated_hour=3,
        actor="SEED",
    )

    # Seed 1 BLOCK transfer against sanctioned/blacklisted account
    execute_transfer(
        db,
        sender_account_id="ACC-1003",
        receiver_account_id=BLACKLISTED_ACCOUNT_ID,
        amount_minor=1_500_000,
        idempotency_key="seed-block-001",
        fds_engine=fds_engine,
        memo="외부 대행 계좌 송금",
        simulated_hour=23,
        actor="SEED",
    )

    # Ensure seeded normal account baselines stay clean
    record_audit_log(
        db,
        event_type="SYSTEM_SEEDED",
        actor="SEED",
        target_type="LEDGER",
        target_id="GLOBAL",
        detail={"accounts": len(INITIAL_USER_ACCOUNTS), "normal_transfers": len(normal_transfers)},
    )
    db.commit()
    return True
