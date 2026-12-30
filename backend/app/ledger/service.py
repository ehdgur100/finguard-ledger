"""Core double-entry ledger service enforcing balance, idempotency, and concurrency invariants."""

from __future__ import annotations

import hashlib
import json
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Protocol

from sqlalchemy import case, select, update
from sqlalchemy.orm import Session

from app.config import REASON_CODE_LABELS, SYSTEM_FUNDING_ACCOUNT_ID, SYSTEM_SUSPENSE_HOLD_ACCOUNT_ID
from app.ledger.locking import (
    SYSTEM_ACCOUNT_IDS,
    AccountLockManager,
    canonical_lock_order,
    default_lock_manager,
)
from app.models import (
    Account,
    AuditLog,
    FraudCase,
    JournalEntry,
    LedgerPosting,
    RiskAssessment,
    TransferRequest,
    new_uuid,
    utc_now,
)


def _acquire_db_row_locks(db: Session, account_ids: list[str]) -> None:
    """PostgreSQL 환경에서 사용자 계좌(0) -> 시스템 계좌(1) 순으로 SELECT ... FOR UPDATE 행 잠금을 잡습니다."""
    bind = db.get_bind()
    if bind is None or bind.dialect.name != "postgresql":
        return
    ordered = canonical_lock_order(account_ids)
    if not ordered:
        return
    # 잠금 순서를 계층화해 A->B/B->A 및 보류 계정 2단계 잠금 시 교착 상태를 피합니다.
    db.scalars(
        select(Account)
        .where(Account.id.in_(ordered))
        .order_by(case((Account.id.in_(SYSTEM_ACCOUNT_IDS), 1), else_=0), Account.id)
        .with_for_update()
        .execution_options(populate_existing=True)
    ).all()


class LedgerError(Exception):
    """Base domain error for ledger operations."""


class AccountNotFoundError(LedgerError):
    """Raised when an account ID does not exist."""


class InvalidTransferError(LedgerError):
    """Raised for invalid transfer parameters (same account, non-positive amount, etc.)."""


class InsufficientFundsError(LedgerError):
    """Raised when a USER or SUSPENSE_HOLD account lacks sufficient balance."""


class AccountFrozenError(LedgerError):
    """Raised when attempting to send money from a frozen account."""


class IdempotencyConflictError(LedgerError):
    """Raised when reusing an Idempotency-Key with a different request payload."""


class OptimisticLockError(LedgerError):
    """Raised when an account row version changed concurrently during posting."""


class CaseNotFoundError(LedgerError):
    """Raised when a fraud case ID does not exist."""


class CaseAlreadyResolvedError(LedgerError):
    """Raised when attempting to resolve a case that is no longer OPEN."""


@dataclass(frozen=True)
class FdsEvaluation:
    """Result returned by the FDS engine."""

    final_score: int
    rule_score: int
    ml_score: int
    decision: str  # APPROVE | HOLD | BLOCK
    reason_codes: list[str]
    feature_snapshot: dict[str, Any]


class FdsEvaluator(Protocol):
    """Protocol decoupling ledger posting logic from concrete FDS implementation."""

    def evaluate(
        self,
        db: Session,
        *,
        sender_account: Account,
        receiver_account: Account,
        amount_minor: int,
        simulated_hour: int | None = None,
    ) -> FdsEvaluation: ...


@dataclass(frozen=True)
class TransferResult:
    """Internal result returned by execute_transfer."""

    transfer: TransferRequest
    assessment: RiskAssessment | None
    fraud_case: FraudCase | None
    idempotent_replay: bool


MIN_IDEMPOTENCY_KEY_LEN = 4
MAX_IDEMPOTENCY_KEY_LEN = 160


def _validate_idempotency_key(key: str) -> str:
    cleaned = key.strip()
    if len(cleaned) < MIN_IDEMPOTENCY_KEY_LEN or len(cleaned) > MAX_IDEMPOTENCY_KEY_LEN:
        raise InvalidTransferError(
            f"Idempotency-Key 길이는 {MIN_IDEMPOTENCY_KEY_LEN}~{MAX_IDEMPOTENCY_KEY_LEN}자여야 합니다."
        )
    return cleaned


def _deposit_journal_key(ext_key: str) -> str:
    digest = hashlib.sha256(ext_key.encode("utf-8")).hexdigest()
    return f"je:deposit:{digest}"


def compute_request_hash(
    *,
    sender_account_id: str,
    receiver_account_id: str,
    amount_minor: int,
    memo: str,
    simulated_hour: int | None = None,
) -> str:
    """Compute a canonical SHA-256 hash of a transfer payload for idempotency verification."""
    canonical = json.dumps(
        {
            "sender_account_id": sender_account_id,
            "receiver_account_id": receiver_account_id,
            "amount_minor": int(amount_minor),
            "memo": memo or "",
            "simulated_hour": None if simulated_hour is None else int(simulated_hour),
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def record_audit_log(
    db: Session,
    *,
    event_type: str,
    target_type: str,
    target_id: str,
    detail: dict[str, Any],
    actor: str = "SYSTEM",
) -> AuditLog:
    """Append an immutable audit log entry inside the active transaction."""
    log = AuditLog(
        event_type=event_type,
        actor=actor,
        target_type=target_type,
        target_id=target_id,
        detail_json=json.dumps(detail, ensure_ascii=False),
        created_at=utc_now(),
    )
    db.add(log)
    return log


def post_journal_entry(
    db: Session,
    *,
    idempotency_key: str | None,
    entry_type: str,
    postings: list[tuple[str, str, int]],
    reference_id: str,
    description: str,
) -> JournalEntry:
    """Create a balanced journal entry and update account balances with optimistic locking.

    Each posting tuple is `(account_id, direction, amount_minor)`.
    Enforces:
      - at least 2 postings
      - strictly positive integer amounts
      - SUM(DEBIT) == SUM(CREDIT)
      - optimistic version match on every touched account
      - non-negative balance for USER and SUSPENSE_HOLD accounts
    """
    if len(postings) < 2:
        raise InvalidTransferError("복식부기 전표는 최소 2개 이상의 분개(차변/대변)가 필요합니다.")

    debit_total = 0
    credit_total = 0
    account_deltas: dict[str, int] = {}

    for account_id, direction, amount_minor in postings:
        if not isinstance(amount_minor, int) or isinstance(amount_minor, bool) or amount_minor <= 0:
            raise InvalidTransferError("분개 금액은 양의 정수(원 단위)여야 합니다.")
        if direction == "DEBIT":
            debit_total += amount_minor
            account_deltas[account_id] = account_deltas.get(account_id, 0) - amount_minor
        elif direction == "CREDIT":
            credit_total += amount_minor
            account_deltas[account_id] = account_deltas.get(account_id, 0) + amount_minor
        else:
            raise InvalidTransferError(f"알 수 없는 분개 방향입니다: {direction}")

    if debit_total != credit_total:
        raise InvalidTransferError(
            f"대차 불일치 오류: 차변({debit_total}) != 대변({credit_total})"
        )

    # Lock order already sorted by caller; read & update deterministically by account_id
    for account_id in sorted(account_deltas):
        account = db.get(Account, account_id)
        if account is None:
            raise AccountNotFoundError(f"계좌를 찾을 수 없습니다: {account_id}")
        delta = account_deltas[account_id]
        new_balance = account.balance_minor + delta
        if account.account_type in ("USER", "SUSPENSE_HOLD") and new_balance < 0:
            raise InsufficientFundsError(
                f"잔액이 부족합니다: {account.id} (현재 {account.balance_minor:,}원)"
            )
        current_version = account.version
        res = db.execute(
            update(Account)
            .where(Account.id == account.id, Account.version == current_version)
            .values(balance_minor=new_balance, version=current_version + 1)
        )
        if res.rowcount != 1:
            raise OptimisticLockError(f"계좌 동시 수정 충돌이 발생했습니다: {account.id}")
        # Refresh in identity map so callers see updated balance/version immediately
        db.expire(account)

    now = utc_now()
    entry = JournalEntry(
        id=new_uuid(),
        idempotency_key=idempotency_key,
        entry_type=entry_type,
        reference_id=reference_id,
        description=description,
        created_at=now,
    )
    db.add(entry)
    db.flush()

    for account_id, direction, amount_minor in postings:
        db.add(
            LedgerPosting(
                entry_id=entry.id,
                account_id=account_id,
                direction=direction,
                amount_minor=amount_minor,
                created_at=now,
            )
        )
    db.flush()
    return entry


def deposit(
    db: Session,
    *,
    account_id: str,
    amount_minor: int,
    idempotency_key: str,
    description: str = "계좌 입금",
    actor: str = "SYSTEM",
    lock_manager: AccountLockManager | None = None,
    use_process_locks: bool = True,
) -> tuple[JournalEntry, bool]:
    """Deposit funds into a user account (DEBIT SYS-FUNDING, CREDIT account)."""
    if not isinstance(amount_minor, int) or isinstance(amount_minor, bool) or amount_minor <= 0:
        raise InvalidTransferError("입금액은 양의 정수(원 단위)여야 합니다.")
    clean_key = _validate_idempotency_key(idempotency_key)
    journal_key = _deposit_journal_key(clean_key)
    lm = lock_manager or default_lock_manager
    idem_ctx = lm.acquire_idempotency(f"deposit:{clean_key}") if use_process_locks else nullcontext()
    acct_ctx = lm.acquire_accounts(SYSTEM_FUNDING_ACCOUNT_ID, account_id) if use_process_locks else nullcontext()

    with idem_ctx:
        with acct_ctx:
            _acquire_db_row_locks(db, [SYSTEM_FUNDING_ACCOUNT_ID, account_id])
            existing = db.scalar(
                select(JournalEntry).where(
                    JournalEntry.entry_type == "DEPOSIT",
                    JournalEntry.idempotency_key.in_((journal_key, clean_key)),
                )
            )
            if existing is not None:
                credit_posting = db.scalar(
                    select(LedgerPosting).where(
                        LedgerPosting.entry_id == existing.id,
                        LedgerPosting.direction == "CREDIT",
                    )
                )
                if (
                    existing.reference_id != account_id
                    or credit_posting is None
                    or credit_posting.account_id != account_id
                    or credit_posting.amount_minor != amount_minor
                ):
                    raise IdempotencyConflictError(
                        "동일한 Idempotency-Key가 서로 다른 입금 계좌 또는 금액으로 재사용되었습니다."
                    )
                return existing, True

            account = db.get(Account, account_id)
            if account is None:
                raise AccountNotFoundError(f"계좌를 찾을 수 없습니다: {account_id}")
            if account.account_type != "USER":
                raise InvalidTransferError("일반 사용자 계좌에만 입금할 수 있습니다.")

            entry = post_journal_entry(
                db,
                idempotency_key=journal_key,
                entry_type="DEPOSIT",
                postings=[
                    (SYSTEM_FUNDING_ACCOUNT_ID, "DEBIT", amount_minor),
                    (account_id, "CREDIT", amount_minor),
                ],
                reference_id=account_id,
                description=description,
            )
            record_audit_log(
                db,
                event_type="ACCOUNT_DEPOSIT",
                actor=actor,
                target_type="ACCOUNT",
                target_id=account_id,
                detail={"amount_minor": amount_minor, "entry_id": entry.id, "idempotency_key": clean_key},
            )
            db.commit()
            return entry, False


def execute_transfer(
    db: Session,
    *,
    sender_account_id: str,
    receiver_account_id: str,
    amount_minor: int,
    idempotency_key: str,
    fds_engine: FdsEvaluator,
    memo: str = "",
    simulated_hour: int | None = None,
    actor: str = "USER",
    lock_manager: AccountLockManager | None = None,
    use_process_locks: bool = True,
) -> TransferResult:
    """Execute an idempotent, concurrency-safe transfer gated by real-time FDS scoring."""
    if not isinstance(amount_minor, int) or isinstance(amount_minor, bool) or amount_minor <= 0:
        raise InvalidTransferError("송금액은 양의 정수(원 단위)여야 합니다.")
    if sender_account_id == receiver_account_id:
        raise InvalidTransferError("동일한 계좌로는 송금할 수 없습니다.")
    clean_key = _validate_idempotency_key(idempotency_key)

    payload_hash = compute_request_hash(
        sender_account_id=sender_account_id,
        receiver_account_id=receiver_account_id,
        amount_minor=amount_minor,
        memo=memo,
        simulated_hour=simulated_hour,
    )
    lm = lock_manager or default_lock_manager
    idem_ctx = lm.acquire_idempotency(f"transfer:{clean_key}") if use_process_locks else nullcontext()
    # 일반 승인 경로에서는 보류 계정 잠금을 잡지 않고 사용자 계좌(rank 0)만 먼저 잠급니다.
    acct_ctx = (
        lm.acquire_accounts(sender_account_id, receiver_account_id)
        if use_process_locks
        else nullcontext()
    )

    with idem_ctx:
        with acct_ctx:
            _acquire_db_row_locks(db, [sender_account_id, receiver_account_id])
            existing = db.scalar(
                select(TransferRequest).where(TransferRequest.idempotency_key == clean_key)
            )
            if existing is not None:
                if existing.request_hash != payload_hash:
                    raise IdempotencyConflictError(
                        "동일한 Idempotency-Key가 서로 다른 송금 요청 페이로드로 재사용되었습니다."
                    )
                assessment = db.scalar(
                    select(RiskAssessment).where(RiskAssessment.transfer_request_id == existing.id)
                )
                case = db.scalar(
                    select(FraudCase).where(FraudCase.transfer_request_id == existing.id)
                )
                return TransferResult(
                    transfer=existing,
                    assessment=assessment,
                    fraud_case=case,
                    idempotent_replay=True,
                )

            sender = db.get(Account, sender_account_id)
            receiver = db.get(Account, receiver_account_id)
            if sender is None:
                raise AccountNotFoundError(f"송금 계좌를 찾을 수 없습니다: {sender_account_id}")
            if receiver is None:
                raise AccountNotFoundError(f"수취 계좌를 찾을 수 없습니다: {receiver_account_id}")
            if sender.account_type != "USER" or receiver.account_type != "USER":
                raise InvalidTransferError("일반 사용자 계좌 간에만 송금할 수 있습니다.")
            if sender.status == "FROZEN":
                raise AccountFrozenError(f"송금 계좌가 동결 상태입니다: {sender.id}")
            if sender.balance_minor < amount_minor:
                raise InsufficientFundsError(
                    f"잔액이 부족합니다: 보유 {sender.balance_minor:,}원 / 요청 {amount_minor:,}원"
                )

            # Evaluate risk using hybrid FDS engine inside lock so rapid velocity bursts are exact
            evaluation = fds_engine.evaluate(
                db,
                sender_account=sender,
                receiver_account=receiver,
                amount_minor=amount_minor,
                simulated_hour=simulated_hour,
            )

            now = utc_now()
            tx_id = new_uuid()
            journal_entry: JournalEntry | None = None
            status = "BLOCKED"

            if evaluation.decision == "APPROVE":
                status = "POSTED"
                journal_entry = post_journal_entry(
                    db,
                    idempotency_key=f"je:transfer:{tx_id}",
                    entry_type="TRANSFER",
                    postings=[
                        (sender_account_id, "DEBIT", amount_minor),
                        (receiver_account_id, "CREDIT", amount_minor),
                    ],
                    reference_id=tx_id,
                    description=memo or f"송금 {sender_account_id} → {receiver_account_id}",
                )
            elif evaluation.decision == "HOLD":
                status = "HELD"
                # 보류 판정일 때만 시스템 보류 계정(rank 1) 잠금을 2단계로 획득합니다.
                hold_ctx = (
                    lm.acquire_accounts(SYSTEM_SUSPENSE_HOLD_ACCOUNT_ID)
                    if use_process_locks
                    else nullcontext()
                )
                with hold_ctx:
                    _acquire_db_row_locks(db, [SYSTEM_SUSPENSE_HOLD_ACCOUNT_ID])
                    journal_entry = post_journal_entry(
                        db,
                        idempotency_key=f"je:hold:{tx_id}",
                        entry_type="TRANSFER_HOLD",
                        postings=[
                            (sender_account_id, "DEBIT", amount_minor),
                            (SYSTEM_SUSPENSE_HOLD_ACCOUNT_ID, "CREDIT", amount_minor),
                        ],
                        reference_id=tx_id,
                        description=f"[FDS 보류 격리] {sender_account_id} → {receiver_account_id}",
                    )

            transfer = TransferRequest(
                id=tx_id,
                idempotency_key=clean_key,
                request_hash=payload_hash,
                sender_account_id=sender_account_id,
                receiver_account_id=receiver_account_id,
                amount_minor=amount_minor,
                memo=memo,
                simulated_hour=simulated_hour,
                decision=evaluation.decision,
                status=status,
                journal_entry_id=journal_entry.id if journal_entry else None,
                response_snapshot_json="{}",
                created_at=now,
            )
            db.add(transfer)
            db.flush()

            assessment = RiskAssessment(
                id=new_uuid(),
                transfer_request_id=transfer.id,
                final_score=evaluation.final_score,
                rule_score=evaluation.rule_score,
                ml_score=evaluation.ml_score,
                decision=evaluation.decision,
                reason_codes_json=json.dumps(evaluation.reason_codes, ensure_ascii=False),
                feature_snapshot_json=json.dumps(evaluation.feature_snapshot, ensure_ascii=False),
                created_at=now,
            )
            db.add(assessment)
            db.flush()

            fraud_case: FraudCase | None = None
            if evaluation.decision == "HOLD" and journal_entry is not None:
                fraud_case = FraudCase(
                    id=new_uuid(),
                    transfer_request_id=transfer.id,
                    assessment_id=assessment.id,
                    hold_entry_id=journal_entry.id,
                    status="OPEN",
                    created_at=now,
                )
                db.add(fraud_case)
                db.flush()

            snapshot = {
                "transfer_id": transfer.id,
                "decision": transfer.decision,
                "status": transfer.status,
                "final_score": assessment.final_score,
                "reason_codes": evaluation.reason_codes,
                "journal_entry_id": transfer.journal_entry_id,
                "fraud_case_id": fraud_case.id if fraud_case else None,
            }
            transfer.response_snapshot_json = json.dumps(snapshot, ensure_ascii=False)

            record_audit_log(
                db,
                event_type=f"TRANSFER_{status}",
                actor=actor,
                target_type="TRANSFER",
                target_id=transfer.id,
                detail={
                    "sender_account_id": sender_account_id,
                    "receiver_account_id": receiver_account_id,
                    "amount_minor": amount_minor,
                    "decision": evaluation.decision,
                    "final_score": evaluation.final_score,
                    "reason_codes": evaluation.reason_codes,
                    "reason_labels": [REASON_CODE_LABELS.get(c, c) for c in evaluation.reason_codes],
                },
            )
            db.commit()

            feature_store = getattr(fds_engine, "feature_store", None)
            if feature_store is not None:
                try:
                    feature_store.record_transfer_attempt(
                        sender_id=transfer.sender_account_id,
                        amount_minor=transfer.amount_minor,
                        tx_id=transfer.id,
                    )
                    if transfer.status == "POSTED":
                        feature_store.record_completed_transfer(
                            sender_id=transfer.sender_account_id,
                            receiver_id=transfer.receiver_account_id,
                            amount_minor=transfer.amount_minor,
                            tx_id=transfer.id,
                        )
                except Exception:
                    pass

            return TransferResult(
                transfer=transfer,
                assessment=assessment,
                fraud_case=fraud_case,
                idempotent_replay=False,
            )


def resolve_fraud_case(
    db: Session,
    *,
    case_id: str,
    action: str,
    reviewer: str,
    note: str = "",
    freeze_sender: bool = False,
    lock_manager: AccountLockManager | None = None,
    use_process_locks: bool = True,
    feature_store: Any | None = None,
) -> tuple[FraudCase, TransferRequest, JournalEntry]:
    """Resolve an OPEN fraud case by releasing funds to receiver or reversing back to sender."""
    if action not in ("APPROVE", "REJECT"):
        raise InvalidTransferError(f"유효하지 않은 심사 결과입니다: {action}")

    case_probe = db.get(FraudCase, case_id)
    if case_probe is None:
        raise CaseNotFoundError(f"심사 케이스를 찾을 수 없습니다: {case_id}")
    tx_probe = db.get(TransferRequest, case_probe.transfer_request_id)
    if tx_probe is None:
        raise CaseNotFoundError("연결된 송금 요청을 찾을 수 없습니다.")

    lm = lock_manager or default_lock_manager
    lock_ids = [
        SYSTEM_SUSPENSE_HOLD_ACCOUNT_ID,
        tx_probe.sender_account_id,
        tx_probe.receiver_account_id,
    ]
    acct_ctx = lm.acquire_accounts(*lock_ids) if use_process_locks else nullcontext()
    with acct_ctx:
        _acquire_db_row_locks(db, lock_ids)
        db.expire_all()
        case = db.get(FraudCase, case_id)
        if case is None:
            raise CaseNotFoundError(f"심사 케이스를 찾을 수 없습니다: {case_id}")
        if case.status != "OPEN":
            raise CaseAlreadyResolvedError(f"이미 처리된 케이스입니다 (상태: {case.status}).")

        transfer = db.get(TransferRequest, case.transfer_request_id)
        assert transfer is not None

        if action == "APPROVE":
            entry = post_journal_entry(
                db,
                idempotency_key=f"je:release:{transfer.id}",
                entry_type="HOLD_RELEASE",
                postings=[
                    (SYSTEM_SUSPENSE_HOLD_ACCOUNT_ID, "DEBIT", transfer.amount_minor),
                    (transfer.receiver_account_id, "CREDIT", transfer.amount_minor),
                ],
                reference_id=transfer.id,
                description=f"[심사 승인 정산] {transfer.sender_account_id} → {transfer.receiver_account_id}",
            )
            case.status = "APPROVED"
            transfer.status = "RELEASED"
        else:
            entry = post_journal_entry(
                db,
                idempotency_key=f"je:reversal:{transfer.id}",
                entry_type="HOLD_REVERSAL",
                postings=[
                    (SYSTEM_SUSPENSE_HOLD_ACCOUNT_ID, "DEBIT", transfer.amount_minor),
                    (transfer.sender_account_id, "CREDIT", transfer.amount_minor),
                ],
                reference_id=transfer.id,
                description=f"[심사 거절 역분개] {transfer.sender_account_id} 환원",
            )
            case.status = "REJECTED"
            transfer.status = "REVERSED"
            if freeze_sender:
                sender = db.get(Account, transfer.sender_account_id)
                if sender is not None and sender.status != "FROZEN":
                    sender.status = "FROZEN"
                    sender.version += 1
                    record_audit_log(
                        db,
                        event_type="ACCOUNT_FROZEN",
                        actor=reviewer,
                        target_type="ACCOUNT",
                        target_id=sender.id,
                        detail={"reason": f"FDS 케이스 거절 후 자동 동결 ({case.id})"},
                    )

        case.resolution_entry_id = entry.id
        case.reviewer = reviewer
        case.resolution_note = note
        case.resolved_at = utc_now()

        record_audit_log(
            db,
            event_type=f"CASE_{case.status}",
            actor=reviewer,
            target_type="FRAUD_CASE",
            target_id=case.id,
            detail={
                "transfer_request_id": transfer.id,
                "action": action,
                "resolution_entry_id": entry.id,
                "note": note,
                "freeze_sender": freeze_sender,
            },
        )
        db.commit()

        if action == "APPROVE" and feature_store is not None:
            try:
                feature_store.record_completed_transfer(
                    sender_id=transfer.sender_account_id,
                    receiver_id=transfer.receiver_account_id,
                    amount_minor=transfer.amount_minor,
                    tx_id=transfer.id,
                )
            except Exception:
                pass

        return case, transfer, entry


def set_account_freeze(
    db: Session,
    *,
    account_id: str,
    frozen: bool,
    actor: str = "RISK_OFFICER",
    reason: str = "운영자 요청",
    lock_manager: AccountLockManager | None = None,
    use_process_locks: bool = True,
) -> Account:
    """Freeze or unfreeze a user account with optimistic version increment and audit log."""
    lm = lock_manager or default_lock_manager
    acct_ctx = lm.acquire_accounts(account_id) if use_process_locks else nullcontext()
    with acct_ctx:
        _acquire_db_row_locks(db, [account_id])
        account = db.get(Account, account_id)
        if account is None:
            raise AccountNotFoundError(f"계좌를 찾을 수 없습니다: {account_id}")
        if account.account_type != "USER":
            raise InvalidTransferError("시스템 계좌는 동결할 수 없습니다.")
        target_status = "FROZEN" if frozen else "ACTIVE"
        if account.status != target_status:
            account.status = target_status
            account.version += 1
            record_audit_log(
                db,
                event_type="ACCOUNT_FROZEN" if frozen else "ACCOUNT_UNFROZEN",
                actor=actor,
                target_type="ACCOUNT",
                target_id=account.id,
                detail={"reason": reason},
            )
            db.commit()
        return account
