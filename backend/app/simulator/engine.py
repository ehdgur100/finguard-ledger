"""Background traffic simulator and one-click attack/concurrency scenario runners."""

from __future__ import annotations

import asyncio
import random
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from sqlalchemy.orm import Session, sessionmaker

from app.config import BLACKLISTED_ACCOUNT_ID, REASON_CODE_LABELS
from app.events import EventBroker
from app.fds.engine import HybridFdsEngine
from app.ledger.service import (
    AccountFrozenError,
    InsufficientFundsError,
    TransferResult,
    deposit,
    execute_transfer,
    set_account_freeze,
)
from app.models import Account
from app.schemas import ScenarioResult

NORMAL_ACCOUNT_IDS = [
    "ACC-1001",
    "ACC-1002",
    "ACC-1003",
    "ACC-1004",
    "ACC-1005",
    "ACC-1006",
    "ACC-1007",
]

NORMAL_MEMOS = [
    "점심 식대 정산",
    "카페 음료 정산",
    "모임 회비 납부",
    "공동구매 송금",
    "생활비 분담",
    "도서 구입 정산",
    "교통비 정산",
    "스터디 회비",
    "정기 용돈",
    "장보기 정산",
]


def serialize_transfer_event(db: Session, res: TransferResult) -> dict[str, Any]:
    """Build compact SSE payload for a processed transfer."""
    sender = db.get(Account, res.transfer.sender_account_id)
    receiver = db.get(Account, res.transfer.receiver_account_id)
    assessment = res.assessment
    import json

    reason_codes = json.loads(assessment.reason_codes_json) if assessment else []
    return {
        "id": res.transfer.id,
        "idempotency_key": res.transfer.idempotency_key,
        "sender_account_id": res.transfer.sender_account_id,
        "sender_name": sender.owner_name if sender else res.transfer.sender_account_id,
        "receiver_account_id": res.transfer.receiver_account_id,
        "receiver_name": receiver.owner_name if receiver else res.transfer.receiver_account_id,
        "amount_minor": res.transfer.amount_minor,
        "memo": res.transfer.memo,
        "simulated_hour": res.transfer.simulated_hour,
        "decision": res.transfer.decision,
        "status": res.transfer.status,
        "journal_entry_id": res.transfer.journal_entry_id,
        "fraud_case_id": res.fraud_case.id if res.fraud_case else None,
        "idempotent_replay": res.idempotent_replay,
        "final_score": assessment.final_score if assessment else 0,
        "rule_score": assessment.rule_score if assessment else 0,
        "ml_score": assessment.ml_score if assessment else 0,
        "reason_codes": reason_codes,
        "reason_labels": [REASON_CODE_LABELS.get(c, c) for c in reason_codes],
        "created_at": res.transfer.created_at.isoformat(),
    }


def _ensure_balance(
    session_factory: sessionmaker[Session],
    account_id: str,
    minimum_minor: int,
    top_up_minor: int,
) -> bool:
    """활성 데모 계좌의 잔액이 부족할 때만 복식부기 입금으로 보충하며, 동결 계좌는 건드리지 않습니다."""
    with session_factory() as db:
        acc = db.get(Account, account_id)
        if acc is None or acc.status == "FROZEN":
            return False
        if acc.balance_minor < minimum_minor:
            deposit(
                db,
                account_id=account_id,
                amount_minor=top_up_minor,
                idempotency_key=f"sim-topup-{account_id}-{uuid.uuid4().hex[:8]}",
                description="시뮬레이터 테스트 자금 충전",
                actor="SIMULATOR",
            )
        return True


def _get_or_create_demo_race_account(session_factory: sessionmaker[Session]) -> str:
    """운영자가 동결한 계좌를 해제하지 않기 위한 경합 테스트 전용 데모 계좌를 반환합니다."""
    demo_id = "ACC-DEMO-RACE"
    with session_factory() as db:
        acc = db.get(Account, "ACC-1007")
        if acc is not None and acc.status == "ACTIVE":
            return "ACC-1007"
        demo = db.get(Account, demo_id)
        if demo is None:
            db.add(
                Account(
                    id=demo_id,
                    owner_name="동시성 데모 계좌",
                    account_type="USER",
                    balance_minor=0,
                    version=0,
                    status="ACTIVE",
                    is_blacklisted=False,
                )
            )
            db.commit()
    return demo_id


class TrafficSimulator:
    """Generates live retail transfers every 2.5s (85% normal, 15% suspicious)."""

    def __init__(
        self,
        session_factory: sessionmaker[Session],
        fds_engine: HybridFdsEngine,
        broker: EventBroker,
    ) -> None:
        self._session_factory = session_factory
        self._fds_engine = fds_engine
        self._broker = broker
        self._task: asyncio.Task[None] | None = None
        self._running = False
        self._rng = random.Random(2026)

    @property
    def running(self) -> bool:
        return bool(self._running and self._task is not None and not self._task.done())

    def start(self) -> bool:
        if self.running:
            return False
        # 실행 중인 이벤트 루프를 먼저 확인해 실패 시 running 플래그가 켜지거나 미대기 코루틴이 생기지 않게 합니다.
        loop = asyncio.get_running_loop()
        self._running = True
        try:
            task = loop.create_task(self._loop())
        except Exception:
            self._running = False
            self._task = None
            raise
        self._task = task
        self._broker.publish_threadsafe("simulator_status", {"running": True})
        return True

    def stop(self) -> bool:
        was_active = self._running or (self._task is not None and not self._task.done())
        self._running = False
        task = self._task
        self._task = None
        if task is not None and not task.done():
            task.cancel()
        if was_active:
            self._broker.publish_threadsafe("simulator_status", {"running": False})
        return was_active

    async def stop_async(self) -> bool:
        was_active = self._running or (self._task is not None and not self._task.done())
        self._running = False
        task = self._task
        self._task = None
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        if was_active:
            self._broker.publish_threadsafe("simulator_status", {"running": False})
        return was_active

    def _emit_one(self) -> None:
        with self._session_factory() as db:
            active_ids = [
                a.id
                for a in db.query(Account)
                .filter(Account.id.in_(NORMAL_ACCOUNT_IDS), Account.status == "ACTIVE")
                .all()
            ]
        if len(active_ids) < 2:
            return
        sender_id, receiver_id = self._rng.sample(active_ids, 2)
        suspicious = self._rng.random() < 0.15
        if suspicious:
            amount = self._rng.choice([2_650_000, 3_100_000, 3_450_000])
            sim_hour = self._rng.choice([1, 2, 3])
            memo = "긴급 고액 송금 테스트"
            if self._rng.random() < 0.30:
                receiver_id = BLACKLISTED_ACCOUNT_ID
                amount = 900_000
                memo = "요주의 계좌 송금 시도"
        else:
            amount = self._rng.randint(3, 35) * 10_000
            sim_hour = self._rng.randint(9, 21)
            memo = self._rng.choice(NORMAL_MEMOS)

        if not _ensure_balance(self._session_factory, sender_id, max(amount, 1_500_000), 6_000_000):
            return

        with self._session_factory() as db:
            try:
                res = execute_transfer(
                    db,
                    sender_account_id=sender_id,
                    receiver_account_id=receiver_id,
                    amount_minor=amount,
                    idempotency_key=f"live-{uuid.uuid4().hex[:12]}",
                    fds_engine=self._fds_engine,
                    memo=memo,
                    simulated_hour=sim_hour,
                    actor="LIVE_SIM",
                )
                payload = serialize_transfer_event(db, res)
                self._broker.publish_threadsafe("transfer", payload)
            except (InsufficientFundsError, AccountFrozenError):
                return

    async def _loop(self) -> None:
        try:
            while self._running:
                await asyncio.to_thread(self._emit_one)
                if not self._running:
                    break
                await asyncio.sleep(2.5)
        except asyncio.CancelledError:
            pass
        finally:
            self._running = False


def run_scenario(
    scenario_name: str,
    *,
    session_factory: sessionmaker[Session],
    fds_engine: HybridFdsEngine,
    broker: EventBroker,
) -> ScenarioResult:
    """Execute one of 5 deterministic showcase scenarios verifying FDS and ledger invariants."""
    tag = uuid.uuid4().hex[:6]

    if scenario_name == "account_takeover":
        sender_id = "ACC-1002"
        receiver_id = "ACC-1007"
        _ensure_balance(session_factory, sender_id, 6_000_000, 10_000_000)
        amounts = [1_200_000, 1_450_000, 1_800_000, 2_200_000]
        created: list[dict[str, Any]] = []
        counts = {"APPROVE": 0, "HOLD": 0, "BLOCK": 0}
        with session_factory() as db:
            for i, amt in enumerate(amounts, start=1):
                res = execute_transfer(
                    db,
                    sender_account_id=sender_id,
                    receiver_account_id=receiver_id,
                    amount_minor=amt,
                    idempotency_key=f"scn-ato-{tag}-{i}",
                    fds_engine=fds_engine,
                    memo=f"계정 탈취 의심 연쇄송금 #{i}",
                    simulated_hour=2,
                    actor="SCENARIO",
                )
                counts[res.transfer.decision] += 1
                item = serialize_transfer_event(db, res)
                created.append(item)
                broker.publish_threadsafe("transfer", item)

        return ScenarioResult(
            scenario=scenario_name,
            title="계정 탈취 연쇄송금 시나리오",
            summary=(
                f"새벽 2시 신규 수취인({receiver_id})으로 4건 연속 송금 시도 → "
                f"승인 {counts['APPROVE']}건, 보류 {counts['HOLD']}건, 차단 {counts['BLOCK']}건"
            ),
            metrics={"total_attempts": len(amounts), **counts},
            highlights=[
                "심야 시간대(02시) + 신규 수취인 + 단시간 연속 송금 급증(Velocity) 패턴 결합",
                "고위험 건은 보류 계정(SYS-SUSPENSE-HOLD)으로 격리되거나 즉시 기표 차단됨",
                "FDS 심사 콘솔에서 보류 건을 승인 정산하거나 거절 역분개할 수 있습니다.",
            ],
            created_transfers=created,
        )

    if scenario_name == "structuring":
        sender_id = "ACC-1006"
        receiver_id = "ACC-1005"
        _ensure_balance(session_factory, sender_id, 9_000_000, 12_000_000)
        created = []
        counts = {"APPROVE": 0, "HOLD": 0, "BLOCK": 0}
        with session_factory() as db:
            for i in range(1, 4):
                res = execute_transfer(
                    db,
                    sender_account_id=sender_id,
                    receiver_account_id=receiver_id,
                    amount_minor=2_650_000,
                    idempotency_key=f"scn-struct-{tag}-{i}",
                    fds_engine=fds_engine,
                    memo=f"한도 직전 쪼개기 송금 #{i}",
                    simulated_hour=15,
                    actor="SCENARIO",
                )
                counts[res.transfer.decision] += 1
                item = serialize_transfer_event(db, res)
                created.append(item)
                broker.publish_threadsafe("transfer", item)

        return ScenarioResult(
            scenario=scenario_name,
            title="한도 직전 쪼개기 송금(Structuring) 시나리오",
            summary=(
                f"300만원 고액 임계치 직전 금액(2,650,000원)을 3회 연속 송금 → "
                f"승인 {counts['APPROVE']}건, 보류 {counts['HOLD']}건, 차단 {counts['BLOCK']}건"
            ),
            metrics={"total_attempts": 3, "amount_each_minor": 2_650_000, **counts},
            highlights=[
                "단일 고액 기준(300만원) 미만으로 쪼개어 우회를 시도하는 패턴 감지",
                "2~3회차에서 STRUCTURING_PATTERN 및 10분 누적 한도 초과 사유가 자동 부여됨",
            ],
            created_transfers=created,
        )

    if scenario_name == "blacklist_hit":
        sender_id = "ACC-1004"
        _ensure_balance(session_factory, sender_id, 2_000_000, 5_000_000)
        with session_factory() as db:
            res = execute_transfer(
                db,
                sender_account_id=sender_id,
                receiver_account_id=BLACKLISTED_ACCOUNT_ID,
                amount_minor=1_250_000,
                idempotency_key=f"scn-bl-{tag}",
                fds_engine=fds_engine,
                memo="블랙리스트 계좌 송금 테스트",
                simulated_hour=14,
                actor="SCENARIO",
            )
            item = serialize_transfer_event(db, res)
            broker.publish_threadsafe("transfer", item)

        return ScenarioResult(
            scenario=scenario_name,
            title="제재/블랙리스트 계좌 송금 차단",
            summary=f"요주의 계좌({BLACKLISTED_ACCOUNT_ID})로 1,250,000원 송금 시도 → 즉시 BLOCK (점수 {item['final_score']})",
            metrics={"decision": item["decision"], "final_score": item["final_score"]},
            highlights=[
                "BLACKLISTED_ACCOUNT 하드 룰 발동으로 원장 전표 생성 없이 즉시 차단",
                "송금 계좌와 수취 계좌의 잔액 변동 0원 유지",
            ],
            created_transfers=[item],
        )

    if scenario_name == "double_spend_race":
        sender_id = _get_or_create_demo_race_account(session_factory)
        receiver_id = "ACC-1001"
        target_balance = 3_500_000
        amount_each = 2_500_000
        with session_factory() as db:
            acc = db.get(Account, sender_id)
            assert acc is not None
            if acc.balance_minor < target_balance:
                deposit(
                    db,
                    account_id=sender_id,
                    amount_minor=target_balance - acc.balance_minor,
                    idempotency_key=f"scn-race-topup-{tag}",
                    description="동시 중복송금 경합 테스트 자금 충전",
                    actor="SCENARIO",
                )
            start_balance = db.get(Account, sender_id).balance_minor  # type: ignore[union-attr]

        def worker(idx: int) -> tuple[str, dict[str, Any] | str]:
            with session_factory() as wdb:
                try:
                    res = execute_transfer(
                        wdb,
                        sender_account_id=sender_id,
                        receiver_account_id=receiver_id,
                        amount_minor=amount_each,
                        idempotency_key=f"scn-race-{tag}-{idx}",
                        fds_engine=fds_engine,
                        memo=f"동시 중복송금 경합 #{idx}",
                        simulated_hour=13,
                        actor="CONCURRENCY_TEST",
                    )
                    payload = serialize_transfer_event(wdb, res)
                    broker.publish_threadsafe("transfer", payload)
                    return str(res.transfer.decision), payload
                except InsufficientFundsError as exc:
                    return "REJECTED", str(exc)

        with ThreadPoolExecutor(max_workers=5) as pool:
            outcomes = list(pool.map(worker, range(1, 6)))

        approved = [p for kind, p in outcomes if kind == "APPROVE" and isinstance(p, dict)]
        held = [p for kind, p in outcomes if kind == "HOLD" and isinstance(p, dict)]
        blocked = [p for kind, p in outcomes if kind == "BLOCK" and isinstance(p, dict)]
        debited = approved + held
        all_processed = [p for kind, p in outcomes if kind != "REJECTED" and isinstance(p, dict)]
        rejected = [msg for kind, msg in outcomes if kind == "REJECTED"]

        with session_factory() as db:
            end_balance = db.get(Account, sender_id).balance_minor  # type: ignore[union-attr]

        return ScenarioResult(
            scenario=scenario_name,
            title="동시 중복송금(Double-Spend) 경합 방어",
            summary=(
                f"초기 잔액 {start_balance:,}원 계좌에서 2,500,000원 송금 5건을 동시 요청 → "
                f"승인 {len(approved)}건, 보류 {len(held)}건, FDS 차단 {len(blocked)}건, "
                f"잔액부족 거절 {len(rejected)}건 (최종 잔액 {end_balance:,}원)"
            ),
            metrics={
                "concurrent_requests": 5,
                "succeeded": len(debited),
                "approved": len(approved),
                "held": len(held),
                "blocked_by_fds": len(blocked),
                "rejected_insufficient_funds": len(rejected),
                "sender_account_id": sender_id,
                "start_balance_minor": start_balance,
                "end_balance_minor": end_balance,
                "negative_balance_occurred": end_balance < 0,
            },
            highlights=[
                "정렬된 계좌 잠금(Deadlock-Free Locking) + 낙관적 버전 검사로 경합 직렬화",
                "잔액이 마이너스(-)로 내려가지 않고 승인·보류·차단·잔액 부족을 분리 집계함",
            ],
            created_transfers=all_processed,
        )

    if scenario_name == "idempotency_replay":
        sender_id = "ACC-1005"
        receiver_id = "ACC-1003"
        shared_key = f"scn-idem-{tag}"
        _ensure_balance(session_factory, sender_id, 1_000_000, 3_000_000)

        def worker(_idx: int) -> dict[str, Any]:
            with session_factory() as wdb:
                res = execute_transfer(
                    wdb,
                    sender_account_id=sender_id,
                    receiver_account_id=receiver_id,
                    amount_minor=150_000,
                    idempotency_key=shared_key,
                    fds_engine=fds_engine,
                    memo="따닥 중복 클릭 멱등성 테스트",
                    simulated_hour=13,
                    actor="IDEMPOTENCY_TEST",
                )
                return serialize_transfer_event(wdb, res)

        with ThreadPoolExecutor(max_workers=5) as pool:
            items = list(pool.map(worker, range(5)))

        fresh = [x for x in items if not x["idempotent_replay"]]
        replayed = [x for x in items if x["idempotent_replay"]]
        if fresh:
            broker.publish_threadsafe("transfer", fresh[0])

        return ScenarioResult(
            scenario=scenario_name,
            title="멱등성(Idempotency-Key) 중복 요청 검증",
            summary=(
                f"동일 번호표({shared_key})로 5건 동시 송금 요청 → "
                f"실제 원장 기표 {len(fresh)}건, 동일 응답 재사용(Replay) {len(replayed)}건"
            ),
            metrics={
                "shared_idempotency_key": shared_key,
                "concurrent_requests": 5,
                "posted_count": len(fresh),
                "replayed_count": len(replayed),
            },
            highlights=[
                "송금 버튼을 여러 번 누르거나 네트워크 재전송이 발생해도 정확히 1번만 출금됨",
                "동일 키로 금액을 변조해 재요청하면 HTTP 409 Conflict로 차단됨",
            ],
            created_transfers=fresh,
        )

    raise ValueError(f"알 수 없는 시나리오입니다: {scenario_name}")
