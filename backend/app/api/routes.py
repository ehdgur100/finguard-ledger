"""REST and Server-Sent Events (SSE) API routes for FinGuard Ledger."""

from __future__ import annotations

import asyncio
import json
import uuid
from typing import Any

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, status
from fastapi.responses import StreamingResponse
from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session, joinedload

from app.config import REASON_CODE_LABELS, SYSTEM_SUSPENSE_HOLD_ACCOUNT_ID
from app.events import EventBroker
from app.fds.engine import HybridFdsEngine, get_or_create_fds_config
from app.ledger.reconciliation import run_reconciliation
from app.ledger.service import (
    AccountFrozenError,
    AccountNotFoundError,
    CaseAlreadyResolvedError,
    CaseNotFoundError,
    IdempotencyConflictError,
    InsufficientFundsError,
    InvalidTransferError,
    OptimisticLockError,
    deposit,
    execute_transfer,
    record_audit_log,
    resolve_fraud_case,
    set_account_freeze,
)
from app.models import (
    Account,
    AuditLog,
    FraudCase,
    JournalEntry,
    RiskAssessment,
    TransferRequest,
    utc_now,
)
from app.schemas import (
    AccountActionIn,
    AccountOut,
    AuditLogOut,
    CaseResolveIn,
    DepositIn,
    FdsConfigOut,
    FdsConfigPatch,
    FraudCaseOut,
    JournalEntryOut,
    PostingOut,
    ReconciliationReport,
    RiskAssessmentOut,
    ScenarioResult,
    TransferIn,
    TransferOut,
)
from app.simulator.engine import TrafficSimulator, run_scenario, serialize_transfer_event

router = APIRouter(prefix="/api")


def get_session(request: Request):
    session_factory = request.app.state.session_factory
    db: Session = session_factory()
    try:
        yield db
    finally:
        db.close()


def get_fds(request: Request) -> HybridFdsEngine:
    return request.app.state.fds_engine


def get_broker(request: Request) -> EventBroker:
    return request.app.state.event_broker


def get_simulator(request: Request) -> TrafficSimulator:
    return request.app.state.traffic_simulator


def _map_ledger_error(exc: Exception) -> HTTPException:
    if isinstance(exc, (AccountNotFoundError, CaseNotFoundError)):
        return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    if isinstance(exc, (IdempotencyConflictError, CaseAlreadyResolvedError, OptimisticLockError)):
        return HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc))
    if isinstance(exc, (InsufficientFundsError, AccountFrozenError, InvalidTransferError)):
        return HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc))
    return HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))


def _serialize_assessment(assessment: RiskAssessment) -> RiskAssessmentOut:
    reasons: list[str] = json.loads(assessment.reason_codes_json)
    snapshot: dict[str, Any] = json.loads(assessment.feature_snapshot_json)
    ml_exp = snapshot.get("ml_explanation")
    return RiskAssessmentOut(
        id=assessment.id,
        final_score=assessment.final_score,
        rule_score=assessment.rule_score,
        ml_score=assessment.ml_score,
        decision=assessment.decision,
        reason_codes=reasons,
        reason_labels=[REASON_CODE_LABELS.get(c, c) for c in reasons],
        feature_snapshot=snapshot,
        ml_explanation=ml_exp if isinstance(ml_exp, dict) else None,
        created_at=assessment.created_at,
    )


def _serialize_transfer(
    transfer: TransferRequest,
    account_names: dict[str, str],
    *,
    idempotent_replay: bool = False,
) -> TransferOut:
    assessment_out = _serialize_assessment(transfer.assessment) if transfer.assessment else None
    case_id = transfer.fraud_case.id if transfer.fraud_case else None
    return TransferOut(
        id=transfer.id,
        idempotency_key=transfer.idempotency_key,
        sender_account_id=transfer.sender_account_id,
        sender_name=account_names.get(transfer.sender_account_id, transfer.sender_account_id),
        receiver_account_id=transfer.receiver_account_id,
        receiver_name=account_names.get(transfer.receiver_account_id, transfer.receiver_account_id),
        amount_minor=transfer.amount_minor,
        memo=transfer.memo,
        simulated_hour=transfer.simulated_hour,
        decision=transfer.decision,
        status=transfer.status,
        journal_entry_id=transfer.journal_entry_id,
        fraud_case_id=case_id,
        idempotent_replay=idempotent_replay,
        assessment=assessment_out,
        created_at=transfer.created_at,
    )


def _account_name_map(db: Session) -> dict[str, str]:
    return {a.id: a.owner_name for a in db.scalars(select(Account)).all()}


@router.get("/health")
def health(request: Request, db: Session = Depends(get_session)) -> dict[str, Any]:
    account_count = db.scalar(select(func.count(Account.id))) or 0
    return {
        "status": "ok",
        "service": "finguard-ledger",
        "account_count": int(account_count),
        "simulator_running": request.app.state.traffic_simulator.running,
        "infra": {
            "db_dialect": request.app.state.engine.dialect.name,
            "redis_enabled": request.app.state.feature_store is not None,
            "kafka_enabled": request.app.state.kafka_producer is not None,
            "onnx_enabled": request.app.state.onnx_scorer is not None,
        },
    }


@router.get("/overview")
def overview(
    request: Request,
    db: Session = Depends(get_session),
) -> dict[str, Any]:
    total_transfers = int(db.scalar(select(func.count(TransferRequest.id))) or 0)
    total_volume_minor = int(
        db.scalar(
            select(func.coalesce(func.sum(TransferRequest.amount_minor), 0)).where(
                TransferRequest.status.in_(("POSTED", "RELEASED", "HELD"))
            )
        )
        or 0
    )
    decision_rows = db.execute(
        select(TransferRequest.decision, func.count(TransferRequest.id)).group_by(
            TransferRequest.decision
        )
    ).all()
    decision_counts = {"APPROVE": 0, "HOLD": 0, "BLOCK": 0}
    for decision, count in decision_rows:
        decision_counts[decision] = int(count)

    open_cases = int(
        db.scalar(select(func.count(FraudCase.id)).where(FraudCase.status == "OPEN")) or 0
    )
    suspense = db.get(Account, SYSTEM_SUSPENSE_HOLD_ACCOUNT_ID)
    suspense_balance = suspense.balance_minor if suspense else 0
    recon = run_reconciliation(db, write_audit=False)

    return {
        "total_transfers": total_transfers,
        "total_volume_minor": total_volume_minor,
        "decision_counts": decision_counts,
        "open_cases": open_cases,
        "suspense_hold_balance_minor": suspense_balance,
        "is_balanced": recon.is_balanced,
        "journal_entry_count": recon.journal_entry_count,
        "simulator_running": request.app.state.traffic_simulator.running,
        "ml_model": request.app.state.fds_engine.ml_model.metadata(),
        "infra": {
            "db_dialect": request.app.state.engine.dialect.name,
            "redis_enabled": request.app.state.feature_store is not None,
            "kafka_enabled": request.app.state.kafka_producer is not None,
            "onnx_enabled": request.app.state.onnx_scorer is not None,
        },
    }


@router.get("/accounts", response_model=list[AccountOut])
def list_accounts(db: Session = Depends(get_session)) -> list[AccountOut]:
    rows = db.scalars(select(Account).order_by(Account.account_type.desc(), Account.id)).all()
    return [
        AccountOut(
            id=a.id,
            owner_name=a.owner_name,
            account_type=a.account_type,
            balance_minor=a.balance_minor,
            version=a.version,
            status=a.status,
            is_blacklisted=a.is_blacklisted,
            created_at=a.created_at,
        )
        for a in rows
    ]


@router.post("/accounts/{account_id}/deposit")
def deposit_account(
    account_id: str,
    body: DepositIn,
    db: Session = Depends(get_session),
    broker: EventBroker = Depends(get_broker),
) -> dict[str, Any]:
    try:
        entry, replayed = deposit(
            db,
            account_id=account_id,
            amount_minor=body.amount_minor,
            idempotency_key=body.idempotency_key,
            description=body.description,
            actor="API_USER",
        )
    except Exception as exc:
        if isinstance(
            exc,
            (
                AccountNotFoundError,
                InvalidTransferError,
                InsufficientFundsError,
                OptimisticLockError,
            ),
        ):
            raise _map_ledger_error(exc) from exc
        raise
    account = db.get(Account, account_id)
    assert account is not None
    broker.publish_threadsafe(
        "account_updated",
        {"account_id": account.id, "balance_minor": account.balance_minor, "status": account.status},
    )
    return {
        "entry_id": entry.id,
        "account_id": account.id,
        "balance_minor": account.balance_minor,
        "idempotent_replay": replayed,
    }


@router.post("/accounts/{account_id}/freeze", response_model=AccountOut)
def freeze_account(
    account_id: str,
    body: AccountActionIn,
    db: Session = Depends(get_session),
    broker: EventBroker = Depends(get_broker),
) -> AccountOut:
    try:
        acc = set_account_freeze(
            db, account_id=account_id, frozen=True, actor=body.actor, reason=body.reason
        )
    except (AccountNotFoundError, InvalidTransferError) as exc:
        raise _map_ledger_error(exc) from exc
    broker.publish_threadsafe(
        "account_updated", {"account_id": acc.id, "balance_minor": acc.balance_minor, "status": acc.status}
    )
    return AccountOut(
        id=acc.id,
        owner_name=acc.owner_name,
        account_type=acc.account_type,
        balance_minor=acc.balance_minor,
        version=acc.version,
        status=acc.status,
        is_blacklisted=acc.is_blacklisted,
        created_at=acc.created_at,
    )


@router.post("/accounts/{account_id}/unfreeze", response_model=AccountOut)
def unfreeze_account(
    account_id: str,
    body: AccountActionIn,
    db: Session = Depends(get_session),
    broker: EventBroker = Depends(get_broker),
) -> AccountOut:
    try:
        acc = set_account_freeze(
            db, account_id=account_id, frozen=False, actor=body.actor, reason=body.reason
        )
    except (AccountNotFoundError, InvalidTransferError) as exc:
        raise _map_ledger_error(exc) from exc
    broker.publish_threadsafe(
        "account_updated", {"account_id": acc.id, "balance_minor": acc.balance_minor, "status": acc.status}
    )
    return AccountOut(
        id=acc.id,
        owner_name=acc.owner_name,
        account_type=acc.account_type,
        balance_minor=acc.balance_minor,
        version=acc.version,
        status=acc.status,
        is_blacklisted=acc.is_blacklisted,
        created_at=acc.created_at,
    )


@router.post("/transfers", response_model=TransferOut)
def create_transfer(
    request: Request,
    body: TransferIn,
    idempotency_key_header: str | None = Header(default=None, alias="Idempotency-Key"),
    db: Session = Depends(get_session),
    fds_engine: HybridFdsEngine = Depends(get_fds),
    broker: EventBroker = Depends(get_broker),
) -> TransferOut:
    idem_key = (idempotency_key_header or body.idempotency_key or f"tx-{uuid.uuid4().hex}").strip()
    if len(idem_key) < 4:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Idempotency-Key는 최소 4자 이상이어야 합니다.",
        )

    try:
        res = execute_transfer(
            db,
            sender_account_id=body.sender_account_id,
            receiver_account_id=body.receiver_account_id,
            amount_minor=body.amount_minor,
            idempotency_key=idem_key,
            fds_engine=fds_engine,
            memo=body.memo,
            simulated_hour=body.simulated_hour,
            actor="API_USER",
        )
    except (
        AccountNotFoundError,
        InvalidTransferError,
        InsufficientFundsError,
        AccountFrozenError,
        IdempotencyConflictError,
        OptimisticLockError,
    ) as exc:
        raise _map_ledger_error(exc) from exc

    if not res.idempotent_replay:
        payload = serialize_transfer_event(db, res)
        broker.publish_threadsafe("transfer", payload)

        # Redis 피처 스토어 갱신 (실패해도 이미 커밋된 원장 응답은 정상 반환)
        feature_store = request.app.state.feature_store
        if feature_store is not None:
            try:
                feature_store.record_transfer_attempt(
                    sender_id=res.transfer.sender_account_id,
                    amount_minor=res.transfer.amount_minor,
                    tx_id=res.transfer.id,
                )
                if res.transfer.status == "POSTED":
                    feature_store.record_completed_transfer(
                        sender_id=res.transfer.sender_account_id,
                        receiver_id=res.transfer.receiver_account_id,
                        amount_minor=res.transfer.amount_minor,
                    )
            except Exception:
                pass

        # Redpanda(Kafka) 비동기 이벤트 발행
        producer = request.app.state.kafka_producer
        if producer is not None:
            try:
                producer.publish(payload)
            except Exception:
                pass

    loaded = db.scalar(
        select(TransferRequest)
        .options(joinedload(TransferRequest.assessment), joinedload(TransferRequest.fraud_case))
        .where(TransferRequest.id == res.transfer.id)
    )
    assert loaded is not None
    return _serialize_transfer(loaded, _account_name_map(db), idempotent_replay=res.idempotent_replay)


@router.get("/transfers", response_model=list[TransferOut])
def list_transfers(
    limit: int = Query(default=60, ge=1, le=200),
    decision: str | None = Query(default=None),
    db: Session = Depends(get_session),
) -> list[TransferOut]:
    stmt = (
        select(TransferRequest)
        .options(joinedload(TransferRequest.assessment), joinedload(TransferRequest.fraud_case))
        .order_by(desc(TransferRequest.created_at))
        .limit(limit)
    )
    if decision in ("APPROVE", "HOLD", "BLOCK"):
        stmt = stmt.where(TransferRequest.decision == decision)
    rows = db.scalars(stmt).unique().all()
    names = _account_name_map(db)
    return [_serialize_transfer(t, names) for t in rows]


@router.get("/cases", response_model=list[FraudCaseOut])
def list_cases(
    status_filter: str | None = Query(default=None, alias="status"),
    db: Session = Depends(get_session),
) -> list[FraudCaseOut]:
    stmt = (
        select(FraudCase)
        .options(joinedload(FraudCase.transfer_request), joinedload(FraudCase.assessment))
        .order_by(desc(FraudCase.created_at))
    )
    if status_filter in ("OPEN", "APPROVED", "REJECTED"):
        stmt = stmt.where(FraudCase.status == status_filter)
    rows = db.scalars(stmt).unique().all()
    accounts = {a.id: a for a in db.scalars(select(Account)).all()}
    out: list[FraudCaseOut] = []
    for c in rows:
        tx = c.transfer_request
        sender = accounts.get(tx.sender_account_id)
        receiver = accounts.get(tx.receiver_account_id)
        out.append(
            FraudCaseOut(
                id=c.id,
                transfer_request_id=c.transfer_request_id,
                hold_entry_id=c.hold_entry_id,
                resolution_entry_id=c.resolution_entry_id,
                status=c.status,
                reviewer=c.reviewer,
                resolution_note=c.resolution_note,
                sender_account_id=tx.sender_account_id,
                sender_name=sender.owner_name if sender else tx.sender_account_id,
                sender_status=sender.status if sender else "ACTIVE",
                receiver_account_id=tx.receiver_account_id,
                receiver_name=receiver.owner_name if receiver else tx.receiver_account_id,
                amount_minor=tx.amount_minor,
                memo=tx.memo,
                simulated_hour=tx.simulated_hour,
                assessment=_serialize_assessment(c.assessment),
                created_at=c.created_at,
                resolved_at=c.resolved_at,
            )
        )
    return out


@router.post("/cases/{case_id}/resolve")
def resolve_case(
    case_id: str,
    body: CaseResolveIn,
    db: Session = Depends(get_session),
    broker: EventBroker = Depends(get_broker),
) -> dict[str, Any]:
    try:
        case, transfer, entry = resolve_fraud_case(
            db,
            case_id=case_id,
            action=body.action,
            reviewer=body.reviewer,
            note=body.note,
            freeze_sender=body.freeze_sender,
        )
    except (CaseNotFoundError, CaseAlreadyResolvedError, InvalidTransferError, InsufficientFundsError) as exc:
        raise _map_ledger_error(exc) from exc

    broker.publish_threadsafe(
        "case_resolved",
        {
            "case_id": case.id,
            "case_status": case.status,
            "transfer_id": transfer.id,
            "transfer_status": transfer.status,
            "resolution_entry_id": entry.id,
        },
    )
    return {
        "case_id": case.id,
        "status": case.status,
        "transfer_id": transfer.id,
        "transfer_status": transfer.status,
        "resolution_entry_id": entry.id,
        "reviewer": case.reviewer,
        "resolved_at": case.resolved_at,
    }


@router.get("/ledger/entries", response_model=list[JournalEntryOut])
def list_journal_entries(
    limit: int = Query(default=60, ge=1, le=200),
    db: Session = Depends(get_session),
) -> list[JournalEntryOut]:
    entries = (
        db.scalars(
            select(JournalEntry)
            .options(joinedload(JournalEntry.postings))
            .order_by(desc(JournalEntry.created_at))
            .limit(limit)
        )
        .unique()
        .all()
    )
    names = _account_name_map(db)
    out: list[JournalEntryOut] = []
    for e in entries:
        debit_total = sum(p.amount_minor for p in e.postings if p.direction == "DEBIT")
        credit_total = sum(p.amount_minor for p in e.postings if p.direction == "CREDIT")
        out.append(
            JournalEntryOut(
                id=e.id,
                idempotency_key=e.idempotency_key,
                entry_type=e.entry_type,
                reference_id=e.reference_id,
                description=e.description,
                debit_total=debit_total,
                credit_total=credit_total,
                is_balanced=debit_total == credit_total and len(e.postings) >= 2,
                postings=[
                    PostingOut(
                        id=p.id,
                        account_id=p.account_id,
                        owner_name=names.get(p.account_id, p.account_id),
                        direction=p.direction,
                        amount_minor=p.amount_minor,
                    )
                    for p in e.postings
                ],
                created_at=e.created_at,
            )
        )
    return out


@router.post("/ledger/reconcile", response_model=ReconciliationReport)
def reconcile_ledger(
    db: Session = Depends(get_session),
    broker: EventBroker = Depends(get_broker),
) -> ReconciliationReport:
    report = run_reconciliation(db, actor="API_USER", write_audit=True)
    broker.publish_threadsafe(
        "reconciled", {"is_balanced": report.is_balanced, "checked_at": report.checked_at.isoformat()}
    )
    return report


@router.get("/fds/config", response_model=FdsConfigOut)
def get_fds_config(
    db: Session = Depends(get_session),
    fds_engine: HybridFdsEngine = Depends(get_fds),
) -> FdsConfigOut:
    cfg = get_or_create_fds_config(db)
    return FdsConfigOut(
        hold_threshold=cfg.hold_threshold,
        block_threshold=cfg.block_threshold,
        high_amount_threshold=cfg.high_amount_threshold,
        very_high_amount_threshold=cfg.very_high_amount_threshold,
        velocity_1m_limit=cfg.velocity_1m_limit,
        cumulative_10m_limit=cfg.cumulative_10m_limit,
        structuring_ratio_min=cfg.structuring_ratio_min,
        new_beneficiary_high_amount=cfg.new_beneficiary_high_amount,
        night_high_amount=cfg.night_high_amount,
        zscore_threshold=cfg.zscore_threshold,
        updated_at=cfg.updated_at,
        ml_model=fds_engine.ml_model.metadata(),
    )


@router.patch("/fds/config", response_model=FdsConfigOut)
def patch_fds_config(
    body: FdsConfigPatch,
    db: Session = Depends(get_session),
    fds_engine: HybridFdsEngine = Depends(get_fds),
) -> FdsConfigOut:
    cfg = get_or_create_fds_config(db)
    updates = body.model_dump(exclude_unset=True)
    next_hold = updates.get("hold_threshold", cfg.hold_threshold)
    next_block = updates.get("block_threshold", cfg.block_threshold)
    if next_hold >= next_block:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="보류 임계치(hold_threshold)는 차단 임계치(block_threshold)보다 작아야 합니다.",
        )
    next_high = updates.get("high_amount_threshold", cfg.high_amount_threshold)
    next_very_high = updates.get("very_high_amount_threshold", cfg.very_high_amount_threshold)
    if next_high >= next_very_high:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="고액 기준은 초고액 기준보다 작아야 합니다.",
        )

    for key, value in updates.items():
        setattr(cfg, key, value)
    cfg.updated_at = utc_now()
    record_audit_log(
        db,
        event_type="FDS_CONFIG_UPDATED",
        actor="RISK_OFFICER",
        target_type="FDS_CONFIG",
        target_id="1",
        detail=updates,
    )
    db.commit()
    db.refresh(cfg)
    return FdsConfigOut(
        hold_threshold=cfg.hold_threshold,
        block_threshold=cfg.block_threshold,
        high_amount_threshold=cfg.high_amount_threshold,
        very_high_amount_threshold=cfg.very_high_amount_threshold,
        velocity_1m_limit=cfg.velocity_1m_limit,
        cumulative_10m_limit=cfg.cumulative_10m_limit,
        structuring_ratio_min=cfg.structuring_ratio_min,
        new_beneficiary_high_amount=cfg.new_beneficiary_high_amount,
        night_high_amount=cfg.night_high_amount,
        zscore_threshold=cfg.zscore_threshold,
        updated_at=cfg.updated_at,
        ml_model=fds_engine.ml_model.metadata(),
    )


@router.post("/fds/retrain")
def retrain_fds_model(
    db: Session = Depends(get_session),
    fds_engine: HybridFdsEngine = Depends(get_fds),
) -> dict[str, Any]:
    meta = fds_engine.retrain_from_history(db)
    record_audit_log(
        db,
        event_type="FDS_MODEL_RETRAINED",
        actor="RISK_OFFICER",
        target_type="ML_MODEL",
        target_id="isolation_forest",
        detail=meta,
    )
    db.commit()
    return {"status": "retrained", "ml_model": meta}


@router.get("/audit-logs", response_model=list[AuditLogOut])
def list_audit_logs(
    limit: int = Query(default=80, ge=1, le=200),
    db: Session = Depends(get_session),
) -> list[AuditLogOut]:
    rows = db.scalars(select(AuditLog).order_by(desc(AuditLog.id)).limit(limit)).all()
    return [
        AuditLogOut(
            id=r.id,
            event_type=r.event_type,
            actor=r.actor,
            target_type=r.target_type,
            target_id=r.target_id,
            detail=json.loads(r.detail_json),
            created_at=r.created_at,
        )
        for r in rows
    ]


@router.post("/simulator/start")
def start_simulator(simulator: TrafficSimulator = Depends(get_simulator)) -> dict[str, bool]:
    changed = simulator.start()
    return {"running": simulator.running, "started": changed}


@router.post("/simulator/stop")
def stop_simulator(simulator: TrafficSimulator = Depends(get_simulator)) -> dict[str, bool]:
    changed = simulator.stop()
    return {"running": simulator.running, "stopped": changed}


@router.post("/simulator/scenario/{scenario_name}", response_model=ScenarioResult)
async def trigger_scenario(
    scenario_name: str,
    request: Request,
) -> ScenarioResult:
    try:
        return await asyncio.to_thread(
            run_scenario,
            scenario_name,
            session_factory=request.app.state.session_factory,
            fds_engine=request.app.state.fds_engine,
            broker=request.app.state.event_broker,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get("/stream")
async def stream_events(request: Request, broker: EventBroker = Depends(get_broker)) -> StreamingResponse:
    """Server-Sent Events stream with 15s keepalive heartbeats."""
    queue = broker.subscribe()

    async def event_generator():
        try:
            yield f"event: connected\ndata: {json.dumps({'status': 'connected'})}\n\n"
            while True:
                if await request.is_disconnected():
                    break
                try:
                    message = await asyncio.wait_for(queue.get(), timeout=15.0)
                    yield message
                except TimeoutError:
                    yield ": keepalive\n\n"
        finally:
            broker.unsubscribe(queue)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


def _load_artifact_json(filename: str) -> dict[str, Any] | None:
    from app.config import BASE_DIR

    path = BASE_DIR / "docs" / "artifacts" / filename
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


@router.get("/fds/ieee-samples")
def list_ieee_samples(request: Request) -> list[dict[str, Any]]:
    scorer = getattr(request.app.state, "ieee_scorer", None)
    if scorer is None:
        return []
    return scorer.list_samples()


@router.post("/fds/score-ieee-sample")
def score_ieee_sample(body: dict[str, Any], request: Request) -> dict[str, Any]:
    scorer = getattr(request.app.state, "ieee_scorer", None)
    if scorer is None or not scorer.available():
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="IEEE-CIS 샘플 데이터를 찾을 수 없습니다.")
    sample_id = str(body.get("sample_id", "")).strip()
    if not sample_id:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="sample_id가 필요합니다.")
    try:
        return scorer.score_sample(sample_id)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get("/analytics/benchmarks")
def get_analytics_benchmarks(request: Request) -> dict[str, Any]:
    """Phase 1~7 저장된 실험 결과 JSON과 현재 실행 중인 인프라 상태를 함께 반환합니다."""
    onnx_scorer = request.app.state.onnx_scorer
    ieee_scorer = getattr(request.app.state, "ieee_scorer", None)
    return {
        "phase1_eda": _load_artifact_json("phase1_eda_metrics.json"),
        "phase2_models": _load_artifact_json("phase2_benchmark_results.json"),
        "phase2_serving": _load_artifact_json("phase2_serving_benchmark.json"),
        "phase2_explain_drift": _load_artifact_json("phase2_explain_and_drift.json"),
        "phase3_infra": _load_artifact_json("phase3_infra_benchmark.json"),
        "phase5_calibration": _load_artifact_json("phase5_calibration_report.json"),
        "phase6_ieee_cis": _load_artifact_json("phase6_ieee_cis_report.json"),
        "runtime_infra": {
            "db_dialect": request.app.state.engine.dialect.name,
            "redis_enabled": request.app.state.feature_store is not None,
            "kafka_enabled": request.app.state.kafka_producer is not None,
            "onnx_enabled": onnx_scorer is not None,
            "ieee_onnx_enabled": bool(ieee_scorer is not None and ieee_scorer.onnx_loaded()),
            "onnx_metadata": onnx_scorer.metadata() if onnx_scorer is not None else None,
        },
    }

