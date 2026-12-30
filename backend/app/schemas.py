"""Pydantic v2 API schemas for FinGuard Ledger."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class AccountOut(BaseModel):
    id: str
    owner_name: str
    account_type: str
    balance_minor: int
    version: int
    status: str
    is_blacklisted: bool
    created_at: datetime


class DepositIn(BaseModel):
    amount_minor: int = Field(gt=0, le=1_000_000_000)
    idempotency_key: str = Field(min_length=4, max_length=160)
    description: str = Field(default="계좌 입금", max_length=255)


class AccountActionIn(BaseModel):
    actor: str = Field(default="RISK_OFFICER", max_length=120)
    reason: str = Field(default="운영자 요청", max_length=255)


class TransferIn(BaseModel):
    sender_account_id: str = Field(min_length=1, max_length=64)
    receiver_account_id: str = Field(min_length=1, max_length=64)
    amount_minor: int = Field(gt=0, le=1_000_000_000)
    memo: str = Field(default="", max_length=255)
    idempotency_key: str | None = Field(default=None, min_length=4, max_length=160)
    simulated_hour: int | None = Field(default=None, ge=0, le=23)


class RiskAssessmentOut(BaseModel):
    id: str
    final_score: int
    rule_score: int
    ml_score: int
    decision: str
    reason_codes: list[str]
    reason_labels: list[str]
    feature_snapshot: dict[str, Any]
    ml_explanation: dict[str, Any] | None = None
    created_at: datetime


class TransferOut(BaseModel):
    id: str
    idempotency_key: str
    sender_account_id: str
    sender_name: str
    receiver_account_id: str
    receiver_name: str
    amount_minor: int
    memo: str
    simulated_hour: int | None
    decision: str
    status: str
    journal_entry_id: str | None
    fraud_case_id: str | None = None
    idempotent_replay: bool = False
    assessment: RiskAssessmentOut | None = None
    created_at: datetime


class FraudCaseOut(BaseModel):
    id: str
    transfer_request_id: str
    hold_entry_id: str
    resolution_entry_id: str | None
    status: str
    reviewer: str | None
    resolution_note: str | None
    sender_account_id: str
    sender_name: str
    sender_status: str
    receiver_account_id: str
    receiver_name: str
    amount_minor: int
    memo: str
    simulated_hour: int | None
    assessment: RiskAssessmentOut
    created_at: datetime
    resolved_at: datetime | None


class CaseResolveIn(BaseModel):
    action: Literal["APPROVE", "REJECT"]
    reviewer: str = Field(default="김심사(FDS)", min_length=1, max_length=120)
    note: str = Field(default="", max_length=500)
    freeze_sender: bool = False


class PostingOut(BaseModel):
    id: int
    account_id: str
    owner_name: str
    direction: str
    amount_minor: int


class JournalEntryOut(BaseModel):
    id: str
    idempotency_key: str | None
    entry_type: str
    reference_id: str
    description: str
    debit_total: int
    credit_total: int
    is_balanced: bool
    postings: list[PostingOut]
    created_at: datetime


class ReconciliationCheck(BaseModel):
    name: str
    label: str
    passed: bool
    detail: str


class ReconciliationReport(BaseModel):
    is_balanced: bool
    checked_at: datetime
    journal_entry_count: int
    posting_count: int
    account_count: int
    open_case_count: int
    total_debits_minor: int
    total_credits_minor: int
    global_balance_sum_minor: int
    suspense_hold_balance_minor: int
    open_cases_amount_sum_minor: int
    checks: list[ReconciliationCheck]
    discrepancies: list[str]


class FdsConfigOut(BaseModel):
    hold_threshold: int
    block_threshold: int
    high_amount_threshold: int
    very_high_amount_threshold: int
    velocity_1m_limit: int
    cumulative_10m_limit: int
    structuring_ratio_min: float
    new_beneficiary_high_amount: int
    night_high_amount: int
    zscore_threshold: float
    updated_at: datetime
    ml_model: dict[str, Any]


class FdsConfigPatch(BaseModel):
    hold_threshold: int | None = Field(default=None, ge=10, le=95)
    block_threshold: int | None = Field(default=None, ge=20, le=100)
    high_amount_threshold: int | None = Field(default=None, gt=0)
    very_high_amount_threshold: int | None = Field(default=None, gt=0)
    velocity_1m_limit: int | None = Field(default=None, ge=1, le=50)
    cumulative_10m_limit: int | None = Field(default=None, gt=0)
    structuring_ratio_min: float | None = Field(default=None, ge=0.5, le=0.99)
    new_beneficiary_high_amount: int | None = Field(default=None, gt=0)
    night_high_amount: int | None = Field(default=None, gt=0)
    zscore_threshold: float | None = Field(default=None, ge=1.0, le=10.0)

    @model_validator(mode="after")
    def validate_pairs(self) -> FdsConfigPatch:
        for field_name in self.model_fields_set:
            if getattr(self, field_name) is None:
                raise ValueError(f"{field_name} 필드에 null 값은 허용되지 않습니다.")
        if (
            self.hold_threshold is not None
            and self.block_threshold is not None
            and self.hold_threshold >= self.block_threshold
        ):
            raise ValueError("hold_threshold must be less than block_threshold")
        if (
            self.high_amount_threshold is not None
            and self.very_high_amount_threshold is not None
            and self.high_amount_threshold >= self.very_high_amount_threshold
        ):
            raise ValueError("high_amount_threshold must be less than very_high_amount_threshold")
        return self


class AuditLogOut(BaseModel):
    id: int
    event_type: str
    actor: str
    target_type: str
    target_id: str
    detail: dict[str, Any]
    created_at: datetime


class ScenarioResult(BaseModel):
    scenario: str
    title: str
    summary: str
    metrics: dict[str, Any]
    highlights: list[str]
    created_transfers: list[dict[str, Any]]
