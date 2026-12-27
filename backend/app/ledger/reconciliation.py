"""Ledger reconciliation verifying all 5 double-entry accounting invariants."""

from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.config import SYSTEM_SUSPENSE_HOLD_ACCOUNT_ID
from app.ledger.service import record_audit_log
from app.models import Account, FraudCase, JournalEntry, LedgerPosting, TransferRequest, utc_now
from app.schemas import ReconciliationCheck, ReconciliationReport


def run_reconciliation(db: Session, *, actor: str = "RECONCILER", write_audit: bool = True) -> ReconciliationReport:
    """Verify ledger conservation invariants across all entries, postings, accounts, and open holds."""
    discrepancies: list[str] = []

    accounts = list(db.scalars(select(Account).order_by(Account.id)).all())
    entries = list(db.scalars(select(JournalEntry).order_by(JournalEntry.created_at)).all())
    postings = list(db.scalars(select(LedgerPosting)).all())

    # 1. Per-journal entry balance check (SUM(DEBIT) == SUM(CREDIT), count >= 2)
    entry_totals: dict[str, list[int]] = {}  # entry_id -> [debits, credits, count]
    total_debits = 0
    total_credits = 0
    account_calc: dict[str, int] = {acc.id: 0 for acc in accounts}

    for p in postings:
        bucket = entry_totals.setdefault(p.entry_id, [0, 0, 0])
        bucket[2] += 1
        if p.direction == "DEBIT":
            bucket[0] += p.amount_minor
            total_debits += p.amount_minor
            account_calc[p.account_id] = account_calc.get(p.account_id, 0) - p.amount_minor
        else:
            bucket[1] += p.amount_minor
            total_credits += p.amount_minor
            account_calc[p.account_id] = account_calc.get(p.account_id, 0) + p.amount_minor

    unbalanced_entries = 0
    for entry in entries:
        debits, credits, cnt = entry_totals.get(entry.id, [0, 0, 0])
        if cnt < 2 or debits != credits:
            unbalanced_entries += 1
            discrepancies.append(
                f"전표 {entry.id} 불일치: 차변={debits:,}, 대변={credits:,}, 분개수={cnt}"
            )

    check_entries_balanced = ReconciliationCheck(
        name="journal_entry_balance",
        label="전표별 차변/대변 일치",
        passed=unbalanced_entries == 0 and total_debits == total_credits,
        detail=(
            f"검사 전표 {len(entries)}건 모두 일치 (총 {total_debits:,}원)"
            if unbalanced_entries == 0 and total_debits == total_credits
            else f"불일치 전표 {unbalanced_entries}건 발생"
        ),
    )

    # 2. Cached account balance matches posting sum
    mismatched_accounts = 0
    for acc in accounts:
        expected = account_calc.get(acc.id, 0)
        if acc.balance_minor != expected:
            mismatched_accounts += 1
            discrepancies.append(
                f"계좌 {acc.id} 잔액 불일치: 캐시={acc.balance_minor:,}, 분개합={expected:,}"
            )

    check_account_cache = ReconciliationCheck(
        name="account_balance_cache",
        label="계좌 잔액 캐시 vs 분개 원장 합계 일치",
        passed=mismatched_accounts == 0,
        detail=(
            f"전체 {len(accounts)}개 계좌 잔액과 분개 합계 100% 일치"
            if mismatched_accounts == 0
            else f"불일치 계좌 {mismatched_accounts}건"
        ),
    )

    # 3. Global zero-sum invariant across ALL accounts (funding + suspense + user)
    global_sum = sum(acc.balance_minor for acc in accounts)
    if global_sum != 0:
        discrepancies.append(f"전체 계좌 잔액 합계 0원 위배: {global_sum:,}원")

    check_global_zero = ReconciliationCheck(
        name="global_zero_sum",
        label="전체 계좌 합계 0원(Zero-Sum) 불변성",
        passed=global_sum == 0,
        detail=f"전체 잔액 합계: {global_sum:,}원",
    )

    # 4. Non-negative balance for USER and SUSPENSE_HOLD accounts
    negative_accounts = [
        acc.id
        for acc in accounts
        if acc.account_type in ("USER", "SUSPENSE_HOLD") and acc.balance_minor < 0
    ]
    for acc_id in negative_accounts:
        discrepancies.append(f"음수 잔액 금지 위배: {acc_id}")

    check_non_negative = ReconciliationCheck(
        name="no_negative_balances",
        label="사용자·보류 계좌 음수 잔액 0건",
        passed=len(negative_accounts) == 0,
        detail="음수 잔액 계좌 0건" if not negative_accounts else f"음수 계좌: {', '.join(negative_accounts)}",
    )

    # 5. Suspense hold account matches SUM(OPEN fraud cases)
    suspense_account = db.get(Account, SYSTEM_SUSPENSE_HOLD_ACCOUNT_ID)
    suspense_balance = suspense_account.balance_minor if suspense_account else 0
    open_case_rows = list(
        db.execute(
            select(func.count(FraudCase.id), func.coalesce(func.sum(TransferRequest.amount_minor), 0))
            .join(TransferRequest, FraudCase.transfer_request_id == TransferRequest.id)
            .where(FraudCase.status == "OPEN")
        ).all()
    )
    open_case_count = int(open_case_rows[0][0]) if open_case_rows else 0
    open_cases_sum = int(open_case_rows[0][1]) if open_case_rows else 0
    if suspense_balance != open_cases_sum:
        discrepancies.append(
            f"에스크로 보류 잔액 불일치: 보류계정={suspense_balance:,}, 미처리케이스합={open_cases_sum:,}"
        )

    check_suspense = ReconciliationCheck(
        name="suspense_hold_match",
        label="보류 에스크로 잔액 vs 미처리 심사 건 합계 일치",
        passed=suspense_balance == open_cases_sum,
        detail=f"보류계정 {suspense_balance:,}원 / 미처리 {open_case_count}건 합계 {open_cases_sum:,}원",
    )

    checks = [
        check_entries_balanced,
        check_account_cache,
        check_global_zero,
        check_non_negative,
        check_suspense,
    ]
    is_balanced = all(c.passed for c in checks) and not discrepancies

    if write_audit:
        record_audit_log(
            db,
            event_type="RECONCILIATION_RUN",
            actor=actor,
            target_type="LEDGER",
            target_id="GLOBAL",
            detail={
                "is_balanced": is_balanced,
                "journal_entry_count": len(entries),
                "posting_count": len(postings),
                "total_debits_minor": total_debits,
                "discrepancies": discrepancies,
            },
        )
        db.commit()

    return ReconciliationReport(
        is_balanced=is_balanced,
        checked_at=utc_now(),
        journal_entry_count=len(entries),
        posting_count=len(postings),
        account_count=len(accounts),
        open_case_count=open_case_count,
        total_debits_minor=total_debits,
        total_credits_minor=total_credits,
        global_balance_sum_minor=global_sum,
        suspense_hold_balance_minor=suspense_balance,
        open_cases_amount_sum_minor=open_cases_sum,
        checks=checks,
        discrepancies=discrepancies,
    )
