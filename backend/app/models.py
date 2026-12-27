"""SQLAlchemy 2.0 ORM models for FinGuard Ledger.

All monetary values use integer minor units (`amount_minor`, KRW 원 단위).
Uniform balance formula across every account:
    balance_minor = SUM(CREDIT) - SUM(DEBIT)
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base


def utc_now() -> datetime:
    """Return naive UTC datetime for consistent SQLite/Postgres storage & comparison."""
    return datetime.now(UTC).replace(tzinfo=None)


def new_uuid() -> str:
    """Generate a UUID4 string identifier."""
    return str(uuid.uuid4())


class Account(Base):
    __tablename__ = "accounts"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    owner_name: Mapped[str] = mapped_column(String(120), nullable=False)
    account_type: Mapped[str] = mapped_column(String(32), nullable=False)  # SYSTEM_FUNDING | SUSPENSE_HOLD | USER
    balance_minor: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    version: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="ACTIVE")  # ACTIVE | FROZEN
    is_blacklisted: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utc_now)

    __table_args__ = (
        CheckConstraint(
            "account_type IN ('SYSTEM_FUNDING', 'SUSPENSE_HOLD', 'USER')",
            name="ck_accounts_type",
        ),
        CheckConstraint("status IN ('ACTIVE', 'FROZEN')", name="ck_accounts_status"),
    )


class JournalEntry(Base):
    __tablename__ = "journal_entries"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=new_uuid)
    idempotency_key: Mapped[str | None] = mapped_column(String(160), unique=True, nullable=True)
    entry_type: Mapped[str] = mapped_column(
        String(32), nullable=False
    )  # DEPOSIT | TRANSFER | TRANSFER_HOLD | HOLD_RELEASE | HOLD_REVERSAL
    reference_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    description: Mapped[str] = mapped_column(String(255), nullable=False, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utc_now, index=True)

    postings: Mapped[list[LedgerPosting]] = relationship(
        back_populates="entry",
        cascade="all, delete-orphan",
        order_by="LedgerPosting.id",
    )

    __table_args__ = (
        CheckConstraint(
            "entry_type IN ('DEPOSIT', 'TRANSFER', 'TRANSFER_HOLD', 'HOLD_RELEASE', 'HOLD_REVERSAL')",
            name="ck_journal_entry_type",
        ),
    )


class LedgerPosting(Base):
    __tablename__ = "ledger_postings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    entry_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("journal_entries.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    account_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("accounts.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    direction: Mapped[str] = mapped_column(String(8), nullable=False)  # DEBIT | CREDIT
    amount_minor: Mapped[int] = mapped_column(BigInteger, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utc_now)

    entry: Mapped[JournalEntry] = relationship(back_populates="postings")

    __table_args__ = (
        CheckConstraint("direction IN ('DEBIT', 'CREDIT')", name="ck_postings_direction"),
        CheckConstraint("amount_minor > 0", name="ck_postings_positive_amount"),
    )


class TransferRequest(Base):
    __tablename__ = "transfer_requests"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=new_uuid)
    idempotency_key: Mapped[str] = mapped_column(String(160), unique=True, nullable=False, index=True)
    request_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    sender_account_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("accounts.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    receiver_account_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("accounts.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    amount_minor: Mapped[int] = mapped_column(BigInteger, nullable=False)
    memo: Mapped[str] = mapped_column(String(255), nullable=False, default="")
    simulated_hour: Mapped[int | None] = mapped_column(Integer, nullable=True)
    decision: Mapped[str] = mapped_column(String(16), nullable=False)  # APPROVE | HOLD | BLOCK
    status: Mapped[str] = mapped_column(
        String(16), nullable=False
    )  # POSTED | HELD | RELEASED | REVERSED | BLOCKED | FAILED
    journal_entry_id: Mapped[str | None] = mapped_column(
        String(64), ForeignKey("journal_entries.id", ondelete="RESTRICT"), nullable=True
    )
    response_snapshot_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utc_now, index=True)

    assessment: Mapped[RiskAssessment | None] = relationship(
        back_populates="transfer_request", uselist=False
    )
    fraud_case: Mapped[FraudCase | None] = relationship(
        back_populates="transfer_request", uselist=False
    )

    __table_args__ = (
        CheckConstraint("amount_minor > 0", name="ck_transfer_positive_amount"),
        CheckConstraint("decision IN ('APPROVE', 'HOLD', 'BLOCK')", name="ck_transfer_decision"),
        CheckConstraint(
            "status IN ('POSTED', 'HELD', 'RELEASED', 'REVERSED', 'BLOCKED', 'FAILED')",
            name="ck_transfer_status",
        ),
        Index("ix_transfer_sender_created", "sender_account_id", "created_at"),
    )


class RiskAssessment(Base):
    __tablename__ = "risk_assessments"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=new_uuid)
    transfer_request_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("transfer_requests.id", ondelete="CASCADE"), unique=True, nullable=False
    )
    final_score: Mapped[int] = mapped_column(Integer, nullable=False)
    rule_score: Mapped[int] = mapped_column(Integer, nullable=False)
    ml_score: Mapped[int] = mapped_column(Integer, nullable=False)
    decision: Mapped[str] = mapped_column(String(16), nullable=False)
    reason_codes_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    feature_snapshot_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utc_now)

    transfer_request: Mapped[TransferRequest] = relationship(back_populates="assessment")


class FraudCase(Base):
    __tablename__ = "fraud_cases"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=new_uuid)
    transfer_request_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("transfer_requests.id", ondelete="RESTRICT"), unique=True, nullable=False
    )
    assessment_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("risk_assessments.id", ondelete="RESTRICT"), nullable=False
    )
    hold_entry_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("journal_entries.id", ondelete="RESTRICT"), nullable=False
    )
    resolution_entry_id: Mapped[str | None] = mapped_column(
        String(64), ForeignKey("journal_entries.id", ondelete="RESTRICT"), nullable=True
    )
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="OPEN", index=True)
    reviewer: Mapped[str | None] = mapped_column(String(120), nullable=True)
    resolution_note: Mapped[str | None] = mapped_column(String(500), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utc_now, index=True)
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)

    transfer_request: Mapped[TransferRequest] = relationship(back_populates="fraud_case")
    assessment: Mapped[RiskAssessment] = relationship()

    __table_args__ = (
        CheckConstraint("status IN ('OPEN', 'APPROVED', 'REJECTED')", name="ck_fraud_case_status"),
    )


class FdsConfig(Base):
    __tablename__ = "fds_config"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, default=1)
    hold_threshold: Mapped[int] = mapped_column(Integer, nullable=False, default=50)
    block_threshold: Mapped[int] = mapped_column(Integer, nullable=False, default=80)
    high_amount_threshold: Mapped[int] = mapped_column(BigInteger, nullable=False, default=3_000_000)
    very_high_amount_threshold: Mapped[int] = mapped_column(BigInteger, nullable=False, default=8_000_000)
    velocity_1m_limit: Mapped[int] = mapped_column(Integer, nullable=False, default=3)
    cumulative_10m_limit: Mapped[int] = mapped_column(BigInteger, nullable=False, default=5_000_000)
    structuring_ratio_min: Mapped[float] = mapped_column(Float, nullable=False, default=0.75)
    new_beneficiary_high_amount: Mapped[int] = mapped_column(BigInteger, nullable=False, default=1_000_000)
    night_high_amount: Mapped[int] = mapped_column(BigInteger, nullable=False, default=1_000_000)
    zscore_threshold: Mapped[float] = mapped_column(Float, nullable=False, default=3.0)
    updated_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utc_now)


class AuditLog(Base):
    __tablename__ = "audit_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_type: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    actor: Mapped[str] = mapped_column(String(120), nullable=False, default="SYSTEM")
    target_type: Mapped[str] = mapped_column(String(64), nullable=False)
    target_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    detail_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utc_now, index=True)
