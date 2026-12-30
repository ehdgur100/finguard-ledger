"""Phase 3 분산 인프라 통합 테스트 (PostgreSQL 16, Redis 7, ONNX Runtime, Redpanda)."""

from __future__ import annotations

import os
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from sqlalchemy import text
from sqlalchemy.engine.url import make_url

from app.config import SYSTEM_FUNDING_ACCOUNT_ID, SYSTEM_SUSPENSE_HOLD_ACCOUNT_ID
from app.database import create_db_engine, create_session_factory, init_db
from app.fds.engine import HybridFdsEngine, get_or_create_fds_config
from app.fds.feature_store import RedisFeatureStore
from app.fds.features import extract_features
from app.fds.onnx_scorer import OnnxRiskScorer
from app.ledger.reconciliation import run_reconciliation
from app.ledger.service import FdsEvaluation, InsufficientFundsError, deposit, execute_transfer
from app.models import Account
from app.streaming.consumer import TransferEventConsumer
from app.streaming.producer import TransferEventProducer

import json

ROOT_DIR = Path(__file__).resolve().parents[1]
PG_URL = os.getenv("FINGUARD_TEST_PG_URL", "").strip()
REDIS_URL = os.getenv("FINGUARD_TEST_REDIS_URL", "redis://127.0.0.1:6379/1").strip()
KAFKA_BOOTSTRAP = os.getenv("FINGUARD_TEST_KAFKA_BOOTSTRAP", "127.0.0.1:19092").strip()


def _assert_safe_pg_target(pg_url: str) -> None:
    """앱 DB(finguard)나 FINGUARD_DATABASE_URL 대상에 TRUNCATE가 실행되지 않도록 차단합니다."""
    if not pg_url:
        raise RuntimeError("FINGUARD_TEST_PG_URL이 설정되지 않았습니다.")
    target = make_url(pg_url)
    t_host = target.host or target.query.get("host", "")
    t_port = target.port or 5432
    t_db = target.database or ""
    is_tmp_socket = isinstance(t_host, str) and t_host.startswith("/tmp/")

    app_url_raw = os.getenv("FINGUARD_DATABASE_URL", "").strip()
    if app_url_raw:
        app_url = make_url(app_url_raw)
        a_host = app_url.host or app_url.query.get("host", "")
        a_port = app_url.port or 5432
        a_db = app_url.database or ""
        if (t_host, t_port, t_db) == (a_host, a_port, a_db):
            raise RuntimeError(
                f"안전 중단: 테스트 DB({t_db})가 FINGUARD_DATABASE_URL과 동일한 대상입니다."
            )
    if t_db == "finguard" and not is_tmp_socket:
        raise RuntimeError(
            "안전 중단: 기본 앱 DB명 'finguard'는 테스트 초기화 대상으로 허용되지 않습니다. "
            "별도 격리 DB(예: finguard_test)를 FINGUARD_TEST_PG_URL에 지정하세요."
        )


def _resolve_behavior_onnx_path() -> Path:
    serving_json = ROOT_DIR / "docs" / "artifacts" / "phase2_serving_benchmark.json"
    if serving_json.is_file():
        try:
            data = json.loads(serving_json.read_text(encoding="utf-8"))
            rel = data.get("paysim_behavior_only", {}).get("onnx_file")
            if rel:
                return ROOT_DIR / rel
        except Exception:
            pass
    return ROOT_DIR / "models" / "paysim_behavior_only__catboost.onnx"


ONNX_MODEL_PATH = _resolve_behavior_onnx_path()


class _StubApproveFds:
    def evaluate(self, db, *, sender_account, receiver_account, amount_minor, simulated_hour=None):
        return FdsEvaluation(
            final_score=5,
            rule_score=5,
            ml_score=5,
            decision="APPROVE",
            reason_codes=[],
            feature_snapshot={"amount_minor": amount_minor},
        )


def _pg_available() -> bool:
    if not PG_URL:
        return False
    _assert_safe_pg_target(PG_URL)
    try:
        eng = create_db_engine(PG_URL)
        with eng.connect() as conn:
            conn.execute(text("SELECT 1"))
        eng.dispose()
        return True
    except Exception:
        return False


def _redis_available() -> bool:
    if not REDIS_URL:
        return False
    try:
        return RedisFeatureStore(REDIS_URL, key_prefix="finguard_probe").ping()
    except Exception:
        return False


def _kafka_available() -> bool:
    if not KAFKA_BOOTSTRAP:
        return False
    try:
        from confluent_kafka.admin import AdminClient

        admin = AdminClient({"bootstrap.servers": KAFKA_BOOTSTRAP})
        md = admin.list_topics(timeout=2.0)
        return len(md.brokers) > 0
    except Exception:
        return False


def _reset_pg_tables(eng) -> None:
    _assert_safe_pg_target(str(eng.url))
    init_db(eng)
    with eng.begin() as conn:
        conn.execute(
            text(
                "TRUNCATE TABLE audit_logs, fraud_cases, risk_assessments, "
                "transfer_requests, ledger_postings, journal_entries, accounts, fds_config "
                "RESTART IDENTITY CASCADE"
            )
        )


@pytest.mark.skipif(
    not PG_URL or not _pg_available(),
    reason="FINGUARD_TEST_PG_URL 미설정 또는 격리 테스트 PostgreSQL 미실행(앱 DB 보호).",
)
def test_postgres_row_lock_double_spend_and_deadlock_free() -> None:
    eng = create_db_engine(PG_URL)
    sf = create_session_factory(eng)
    try:
        _reset_pg_tables(eng)
        with sf() as db:
            for aid, owner, atype in [
                (SYSTEM_FUNDING_ACCOUNT_ID, "시스템 자금원", "SYSTEM_FUNDING"),
                (SYSTEM_SUSPENSE_HOLD_ACCOUNT_ID, "시스템 보류 계좌", "SUSPENSE_HOLD"),
                ("PG-A", "계좌 A", "USER"),
                ("PG-B", "계좌 B", "USER"),
                ("PG-HOT", "동시 출금 테스트", "USER"),
            ]:
                db.add(Account(id=aid, owner_name=owner, account_type=atype, balance_minor=0, version=0, status="ACTIVE"))
            db.commit()
            get_or_create_fds_config(db)
            deposit(db, account_id="PG-A", amount_minor=1_000_000, idempotency_key="pg-dep-a", use_process_locks=False)
            deposit(db, account_id="PG-B", amount_minor=1_000_000, idempotency_key="pg-dep-b", use_process_locks=False)
            deposit(db, account_id="PG-HOT", amount_minor=100_000, idempotency_key="pg-dep-hot", use_process_locks=False)

        fds = _StubApproveFds()

        # 1) 프로세스 락 없이 순수 PostgreSQL SELECT FOR UPDATE로 단일 계좌 이중 출금 차단 검증
        def _try_drain(idx: int) -> str:
            with sf() as db:
                try:
                    execute_transfer(
                        db,
                        sender_account_id="PG-HOT",
                        receiver_account_id="PG-A",
                        amount_minor=100_000,
                        idempotency_key=f"pg-ds-{idx}",
                        fds_engine=fds,
                        use_process_locks=False,
                    )
                    return "OK"
                except InsufficientFundsError:
                    return "INSUFFICIENT"

        with ThreadPoolExecutor(max_workers=8) as pool:
            outcomes = list(pool.map(_try_drain, range(10)))

        assert outcomes.count("OK") == 1
        assert outcomes.count("INSUFFICIENT") == 9

        # 2) A->B, B->A 역방향 동시 송금 교착 상태(deadlock) 미발생 검증
        def _bidi_transfer(idx: int) -> None:
            sender, receiver = ("PG-A", "PG-B") if idx % 2 == 0 else ("PG-B", "PG-A")
            with sf() as db:
                execute_transfer(
                    db,
                    sender_account_id=sender,
                    receiver_account_id=receiver,
                    amount_minor=10_000,
                    idempotency_key=f"pg-bidi-{idx}",
                    fds_engine=fds,
                    use_process_locks=False,
                )

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(_bidi_transfer, range(24)))

        with sf() as db:
            hot = db.get(Account, "PG-HOT")
            assert hot is not None and hot.balance_minor == 0
            recon = run_reconciliation(db, write_audit=False)
            assert recon.is_balanced, recon.discrepancies
    finally:
        eng.dispose()


class _MixedDecisionFds:
    """송금액 끝자리로 APPROVE와 HOLD를 섞어 2단계 잠금 경합을 재현하는 FDS 스텁."""

    def evaluate(self, db, *, sender_account, receiver_account, amount_minor, simulated_hour=None):
        is_hold = (amount_minor % 2000) == 1000
        return FdsEvaluation(
            final_score=65 if is_hold else 15,
            rule_score=65 if is_hold else 15,
            ml_score=15,
            decision="HOLD" if is_hold else "APPROVE",
            reason_codes=["HIGH_SINGLE_AMOUNT"] if is_hold else [],
            feature_snapshot={"amount_minor": amount_minor},
        )


@pytest.mark.skipif(
    not PG_URL or not _pg_available(),
    reason="FINGUARD_TEST_PG_URL 미설정 또는 격리 테스트 PostgreSQL 미실행(앱 DB 보호).",
)
def test_postgres_two_phase_hold_and_resolve_deadlock_free() -> None:
    from app.ledger.service import resolve_fraud_case
    from app.models import FraudCase
    from sqlalchemy import select

    eng = create_db_engine(PG_URL)
    sf = create_session_factory(eng)
    try:
        _reset_pg_tables(eng)
        acc_ids = [f"PG-U{i:02d}" for i in range(8)]
        with sf() as db:
            db.add(Account(id=SYSTEM_FUNDING_ACCOUNT_ID, owner_name="시스템 자금원", account_type="SYSTEM_FUNDING", balance_minor=0, version=0, status="ACTIVE"))
            db.add(Account(id=SYSTEM_SUSPENSE_HOLD_ACCOUNT_ID, owner_name="시스템 보류 계좌", account_type="SUSPENSE_HOLD", balance_minor=0, version=0, status="ACTIVE"))
            for aid in acc_ids:
                db.add(Account(id=aid, owner_name=f"테스트 {aid}", account_type="USER", balance_minor=0, version=0, status="ACTIVE"))
            db.commit()
            get_or_create_fds_config(db)
            for aid in acc_ids:
                deposit(db, account_id=aid, amount_minor=2_000_000, idempotency_key=f"tp-dep-{aid}", use_process_locks=False)

        fds = _MixedDecisionFds()

        def _send(idx: int) -> str | None:
            s_id = acc_ids[idx % len(acc_ids)]
            r_id = acc_ids[(idx + 3) % len(acc_ids)]
            amt = 11_000 if idx % 2 == 0 else 10_000
            with sf() as db:
                res = execute_transfer(
                    db,
                    sender_account_id=s_id,
                    receiver_account_id=r_id,
                    amount_minor=amt,
                    idempotency_key=f"tp-tx-{idx}",
                    fds_engine=fds,
                    use_process_locks=False,
                )
                return res.fraud_case.id if res.fraud_case is not None else None

        with ThreadPoolExecutor(max_workers=10) as pool:
            case_ids = [cid for cid in pool.map(_send, range(48)) if cid is not None]

        assert len(case_ids) == 24

        # HOLD 심사 처리와 일반 APPROVE 송금을 동시에 섞어 교착 상태 없이 정산 대사가 맞는지 확인
        def _mixed_op(idx: int) -> None:
            if idx < len(case_ids):
                action = "APPROVE" if idx % 2 == 0 else "REJECT"
                with sf() as db:
                    resolve_fraud_case(
                        db,
                        case_id=case_ids[idx],
                        action=action,
                        reviewer="RISK_TEST",
                        note="동시성 테스트",
                        use_process_locks=False,
                    )
            else:
                s_id = acc_ids[idx % len(acc_ids)]
                r_id = acc_ids[(idx + 1) % len(acc_ids)]
                with sf() as db:
                    execute_transfer(
                        db,
                        sender_account_id=s_id,
                        receiver_account_id=r_id,
                        amount_minor=10_000,
                        idempotency_key=f"tp-post-{idx}",
                        fds_engine=fds,
                        use_process_locks=False,
                    )

        with ThreadPoolExecutor(max_workers=10) as pool:
            list(pool.map(_mixed_op, range(48)))

        with sf() as db:
            open_cases = db.scalars(select(FraudCase).where(FraudCase.status == "OPEN")).all()
            assert len(open_cases) == 0
            recon = run_reconciliation(db, write_audit=False)
            assert recon.is_balanced, recon.discrepancies
    finally:
        eng.dispose()


@pytest.mark.skipif(not _redis_available(), reason="Redis 7 컨테이너가 실행 중이지 않습니다.")
def test_redis_feature_store_sliding_window_accuracy() -> None:
    prefix = f"finguard_test_{uuid.uuid4().hex[:6]}"
    store = RedisFeatureStore(REDIS_URL, key_prefix=prefix)
    try:
        store.flush_prefix()
        now_ms = int(time.time() * 1000)

        # 12분 전(윈도우 밖), 5분 전(10분 안), 20초 전(1분 안) 거래 적재
        store.record_transfer_attempt(sender_id="U1", amount_minor=100_000, tx_id="old", now_ms=now_ms - 12 * 60 * 1000)
        store.record_transfer_attempt(sender_id="U1", amount_minor=2_500_000, tx_id="m5", now_ms=now_ms - 5 * 60 * 1000)
        store.record_transfer_attempt(sender_id="U1", amount_minor=300_000, tx_id="s20", now_ms=now_ms - 20 * 1000)
        store.record_completed_transfer(sender_id="U1", receiver_id="KNOWN", amount_minor=200_000)

        stats_known = store.get_sender_window_stats(
            sender_id="U1",
            receiver_id="KNOWN",
            near_limit_floor=2_250_000,
            high_amount_threshold=3_000_000,
            now_ms=now_ms,
        )
        assert stats_known["tx_count_1m"] == 1
        assert stats_known["tx_count_10m"] == 2
        assert stats_known["amount_sum_10m"] == 2_800_000
        assert stats_known["near_limit_count_10m"] == 1
        assert stats_known["is_new_beneficiary"] == 0
        assert stats_known["prior_tx_count"] == 1

        stats_new = store.get_sender_window_stats(
            sender_id="U1",
            receiver_id="NEW_ACC",
            near_limit_floor=2_250_000,
            high_amount_threshold=3_000_000,
            now_ms=now_ms,
        )
        assert stats_new["is_new_beneficiary"] == 1
    finally:
        store.flush_prefix()


@pytest.mark.skipif(not ONNX_MODEL_PATH.exists(), reason="Phase 2 ONNX 모델 파일이 없습니다.")
def test_onnx_risk_scorer_returns_valid_score(isolated_env) -> None:
    scorer = OnnxRiskScorer(ONNX_MODEL_PATH)
    with isolated_env["session_factory"]() as db_session:
        cfg = get_or_create_fds_config(db_session)
        fv = extract_features(
            db_session,
            sender_id="ACC-A",
            receiver_id="ACC-B",
            amount_minor=450_000,
            cfg=cfg,
            simulated_hour=14,
        )
        score = scorer.score(fv)
        assert isinstance(score, int)
        assert 0 <= score <= 100

        engine = HybridFdsEngine(onnx_scorer=scorer)
        sender = db_session.get(Account, "ACC-A")
        receiver = db_session.get(Account, "ACC-B")
        assert sender is not None and receiver is not None
        ev = engine.evaluate(
            db_session,
            sender_account=sender,
            receiver_account=receiver,
            amount_minor=450_000,
            simulated_hour=14,
        )
        assert 0 <= ev.ml_score <= 100
        assert 0 <= ev.final_score <= 100
        assert ev.decision in ("APPROVE", "HOLD", "BLOCK")


@pytest.mark.skipif(not _kafka_available(), reason="Redpanda 컨테이너가 실행 중이지 않습니다.")
def test_redpanda_produce_consume_roundtrip() -> None:
    from confluent_kafka.admin import AdminClient, NewTopic

    run_id = uuid.uuid4().hex[:8]
    topic = f"finguard.test.events.{run_id}"
    group_id = f"finguard-test-grp-{run_id}"
    admin = AdminClient({"bootstrap.servers": KAFKA_BOOTSTRAP})
    for _t, fut in admin.create_topics([NewTopic(topic, num_partitions=2, replication_factor=1)]).items():
        fut.result(timeout=10)

    received: list[dict] = []
    ready = threading.Event()
    result_box: dict = {}

    def _consume() -> None:
        consumer = TransferEventConsumer(
            bootstrap_servers=KAFKA_BOOTSTRAP,
            topic=topic,
            group_id=group_id,
            auto_offset_reset="earliest",
        )

        def _handler(payload: dict) -> None:
            if payload.get("warmup"):
                ready.set()
                return
            received.append(payload)

        res = consumer.consume_loop(max_messages=6, idle_timeout_sec=10.0, handler=_handler)
        result_box.update(res)

    try:
        thread = threading.Thread(target=_consume, daemon=True)
        thread.start()

        producer = TransferEventProducer(KAFKA_BOOTSTRAP, topic=topic)
        producer.publish({"warmup": True, "sender_account_id": "WARMUP"})
        producer.flush(5.0)
        assert ready.wait(timeout=12.0), "Redpanda 컨슈머 워밍업 타임아웃"

        for i in range(5):
            producer.publish(
                {"transfer_id": f"t-{i}", "sender_account_id": f"ACC-{i % 2}", "amount_minor": 1000 * (i + 1)}
            )
        assert producer.flush(5.0) == 0

        thread.join(timeout=15.0)
        assert len(received) == 5
        assert {item["transfer_id"] for item in received} == {f"t-{i}" for i in range(5)}
        assert result_box["consumed"] == 6
    finally:
        try:
            for _t, fut in admin.delete_topics([topic]).items():
                fut.result(timeout=10)
        except Exception:
            pass


def test_pg_safety_guard_blocks_app_db(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FINGUARD_DATABASE_URL", raising=False)
    with pytest.raises(RuntimeError):
        _assert_safe_pg_target("postgresql+psycopg://finguard:finguard_dev@127.0.0.1:5432/finguard")
    # /tmp 소켓 임시 인스턴스는 허용
    _assert_safe_pg_target("postgresql+psycopg://audit@/finguard?host=/tmp/pg_tmp&port=57438")
    # 별도 격리 DB명 finguard_test는 허용
    _assert_safe_pg_target("postgresql+psycopg://finguard_test:finguard_test_dev@127.0.0.1:5432/finguard_test")
    # FINGUARD_DATABASE_URL과 동일 대상이면 DB명과 무관하게 차단
    monkeypatch.setenv("FINGUARD_DATABASE_URL", "postgresql+psycopg://u:p@127.0.0.1:5432/custom_app_db")
    with pytest.raises(RuntimeError):
        _assert_safe_pg_target("postgresql+psycopg://u:p@127.0.0.1:5432/custom_app_db")
