"""Phase 3 분산 인프라 비교 벤치마크 스크립트.

Docker Compose로 띄운 PostgreSQL 16, Redis 7, Redpanda와 기존 로컬 방식(SQLite WAL,
SQL 윈도우 집계, 동기 인라인 처리)을 동일한 워크로드로 비교 측정하고
`docs/artifacts/phase3_infra_benchmark.json`에 결과를 저장합니다.

실행 예시:
    PYTHONPATH=backend:. .venv/bin/python -m benchmarks.infra_benchmark
"""

from __future__ import annotations

import json
import multiprocessing
import os
import random
import statistics
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy import insert, text
from sqlalchemy.engine.url import make_url
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from app.config import SYSTEM_FUNDING_ACCOUNT_ID, SYSTEM_SUSPENSE_HOLD_ACCOUNT_ID
from app.database import create_db_engine, create_session_factory, init_db
from app.fds.engine import get_or_create_fds_config
from app.fds.feature_store import RedisFeatureStore
from app.fds.features import extract_features
from app.ledger.reconciliation import run_reconciliation
from app.ledger.service import (
    FdsEvaluation,
    InsufficientFundsError,
    OptimisticLockError,
    deposit,
    execute_transfer,
)
from app.models import Account, TransferRequest, new_uuid, utc_now
from app.streaming.consumer import TransferEventConsumer
from app.streaming.producer import TransferEventProducer

ROOT_DIR = Path(__file__).resolve().parents[1]
ARTIFACT_PATH = ROOT_DIR / "docs" / "artifacts" / "phase3_infra_benchmark.json"

PG_URL = os.getenv("FINGUARD_BENCH_PG_URL", "").strip()
REDIS_URL = os.getenv("FINGUARD_BENCH_REDIS_URL", "redis://127.0.0.1:6379/1").strip()
KAFKA_BOOTSTRAP = os.getenv("FINGUARD_BENCH_KAFKA_BOOTSTRAP", "127.0.0.1:19092").strip()


def _assert_safe_pg_target(pg_url: str) -> None:
    """앱 DB(finguard)나 FINGUARD_DATABASE_URL 대상에 TRUNCATE가 실행되지 않도록 차단합니다."""
    if not pg_url:
        raise RuntimeError(
            "안전 중단: FINGUARD_BENCH_PG_URL이 설정되지 않았습니다. "
            "별도 격리 DB(예: postgresql+psycopg://finguard_bench:finguard_bench_dev@127.0.0.1:5432/finguard_bench)를 지정하세요."
        )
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
                f"안전 중단: 벤치마크 DB({t_db})가 FINGUARD_DATABASE_URL과 동일한 대상입니다."
            )
    if t_db == "finguard" and not is_tmp_socket:
        raise RuntimeError(
            "안전 중단: 기본 앱 DB명 'finguard'는 벤치마크 초기화 대상으로 허용되지 않습니다. "
            "별도 격리 DB(예: finguard_bench)를 FINGUARD_BENCH_PG_URL에 지정하세요."
        )


def _percentiles(values_ms: list[float]) -> dict[str, float]:
    if not values_ms:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    arr = np.asarray(values_ms, dtype=np.float64)
    return {
        "mean": round(float(np.mean(arr)), 3),
        "p50": round(float(np.percentile(arr, 50)), 3),
        "p95": round(float(np.percentile(arr, 95)), 3),
        "p99": round(float(np.percentile(arr, 99)), 3),
        "max": round(float(np.max(arr)), 3),
    }


class StubApproveFds:
    """순수 DB 잠금/쓰기 성능을 분리 측정하기 위한 고정 승인 FDS 스텁."""

    def evaluate(
        self,
        db: Session,
        *,
        sender_account: Account,
        receiver_account: Account,
        amount_minor: int,
        simulated_hour: int | None = None,
    ) -> FdsEvaluation:
        return FdsEvaluation(
            final_score=10,
            rule_score=10,
            ml_score=10,
            decision="APPROVE",
            reason_codes=[],
            feature_snapshot={"amount_minor": amount_minor},
        )


def _reset_tables(engine, is_postgres: bool) -> None:
    if is_postgres:
        _assert_safe_pg_target(str(engine.url))
    init_db(engine)
    if is_postgres:
        with engine.begin() as conn:
            conn.execute(
                text(
                    "TRUNCATE TABLE audit_logs, fraud_cases, risk_assessments, "
                    "transfer_requests, ledger_postings, journal_entries, accounts, fds_config "
                    "RESTART IDENTITY CASCADE"
                )
            )
    else:
        with engine.begin() as conn:
            for tbl in (
                "audit_logs",
                "fraud_cases",
                "risk_assessments",
                "transfer_requests",
                "ledger_postings",
                "journal_entries",
                "accounts",
                "fds_config",
            ):
                conn.execute(text(f"DELETE FROM {tbl}"))


def _seed_ledger_accounts(session_factory, num_accounts: int = 20, initial_balance: int = 50_000_000) -> list[str]:
    account_ids = [f"ACC-B{i:02d}" for i in range(num_accounts)]
    with session_factory() as db:
        db.add(
            Account(
                id=SYSTEM_FUNDING_ACCOUNT_ID,
                owner_name="시스템 자금원",
                account_type="SYSTEM_FUNDING",
                balance_minor=0,
                version=0,
                status="ACTIVE",
            )
        )
        db.add(
            Account(
                id=SYSTEM_SUSPENSE_HOLD_ACCOUNT_ID,
                owner_name="시스템 보류 계좌",
                account_type="SUSPENSE_HOLD",
                balance_minor=0,
                version=0,
                status="ACTIVE",
            )
        )
        for acc_id in account_ids:
            db.add(
                Account(
                    id=acc_id,
                    owner_name=f"벤치마크 사용자 {acc_id}",
                    account_type="USER",
                    balance_minor=0,
                    version=0,
                    status="ACTIVE",
                )
            )
        db.commit()
        get_or_create_fds_config(db)
        for acc_id in account_ids:
            deposit(
                db,
                account_id=acc_id,
                amount_minor=initial_balance,
                idempotency_key=f"seed-dep-{acc_id}",
            )
    return account_ids


def _run_db_concurrency_level(
    engine_url: str,
    *,
    is_postgres: bool,
    use_process_locks: bool,
    concurrency: int,
    total_transfers: int = 160,
    num_accounts: int = 20,
) -> dict[str, Any]:
    eng = create_db_engine(engine_url)
    session_factory = create_session_factory(eng)
    _reset_tables(eng, is_postgres=is_postgres)
    acc_ids = _seed_ledger_accounts(session_factory, num_accounts=num_accounts)
    fds = StubApproveFds()

    pairs = []
    for i in range(total_transfers):
        s_idx = i % num_accounts
        r_idx = (s_idx + 1 + (i % (num_accounts - 1))) % num_accounts
        pairs.append((acc_ids[s_idx], acc_ids[r_idx], f"bench-c{concurrency}-{i}-{uuid.uuid4().hex[:8]}"))

    def worker(item: tuple[str, str, str]) -> tuple[bool, float, str]:
        sender_id, receiver_id, idem_key = item
        t0 = time.perf_counter()
        try:
            with session_factory() as db:
                execute_transfer(
                    db,
                    sender_account_id=sender_id,
                    receiver_account_id=receiver_id,
                    amount_minor=10_000,
                    idempotency_key=idem_key,
                    fds_engine=fds,
                    memo="동시성 벤치마크",
                    use_process_locks=use_process_locks,
                )
            return True, (time.perf_counter() - t0) * 1000.0, ""
        except Exception as exc:
            return False, (time.perf_counter() - t0) * 1000.0, type(exc).__name__

    latencies: list[float] = []
    succeeded = 0
    errors: dict[str, int] = {}

    t_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(worker, p) for p in pairs]
        for fut in as_completed(futures):
            ok, ms, err = fut.result()
            latencies.append(ms)
            if ok:
                succeeded += 1
            else:
                errors[err] = errors.get(err, 0) + 1
    elapsed = time.perf_counter() - t_start

    with session_factory() as db:
        recon = run_reconciliation(db, write_audit=False)
        balanced = bool(recon.is_balanced)
    eng.dispose()

    return {
        "concurrency": concurrency,
        "total_requests": total_transfers,
        "succeeded": succeeded,
        "failed": total_transfers - succeeded,
        "errors": errors,
        "elapsed_sec": round(elapsed, 4),
        "tps": round(succeeded / elapsed, 2) if elapsed > 0 else 0.0,
        "latency_ms": _percentiles(latencies),
        "is_balanced": balanced,
    }


def _mp_withdraw_worker(args: tuple[str, bool, str]) -> str:
    db_url, use_process_locks, idem_key = args
    eng = create_db_engine(db_url)
    sf = create_session_factory(eng)
    fds = StubApproveFds()
    try:
        with sf() as db:
            execute_transfer(
                db,
                sender_account_id="ACC-HOT",
                receiver_account_id="ACC-DST",
                amount_minor=100_000,
                idempotency_key=idem_key,
                fds_engine=fds,
                memo="멀티프로세스 이중출금 테스트",
                use_process_locks=use_process_locks,
            )
        return "SUCCEEDED"
    except InsufficientFundsError:
        return "INSUFFICIENT_FUNDS"
    except OptimisticLockError:
        return "OPTIMISTIC_CONFLICT"
    except OperationalError:
        return "DB_LOCKED_ERROR"
    except Exception as exc:
        return f"OTHER:{type(exc).__name__}"
    finally:
        eng.dispose()


def _run_multiprocess_double_spend(
    engine_url: str, *, is_postgres: bool, use_process_locks: bool, attempts: int = 12, procs: int = 4
) -> dict[str, Any]:
    eng = create_db_engine(engine_url)
    sf = create_session_factory(eng)
    _reset_tables(eng, is_postgres=is_postgres)
    with sf() as db:
        for aid, owner, atype in [
            (SYSTEM_FUNDING_ACCOUNT_ID, "시스템 자금원", "SYSTEM_FUNDING"),
            (SYSTEM_SUSPENSE_HOLD_ACCOUNT_ID, "시스템 보류 계좌", "SUSPENSE_HOLD"),
            ("ACC-HOT", "단일 경합 출금 계좌", "USER"),
            ("ACC-DST", "단일 수취 계좌", "USER"),
        ]:
            db.add(Account(id=aid, owner_name=owner, account_type=atype, balance_minor=0, version=0, status="ACTIVE"))
        db.commit()
        get_or_create_fds_config(db)
        deposit(db, account_id="ACC-HOT", amount_minor=100_000, idempotency_key="hot-seed-dep")
    eng.dispose()

    ctx = multiprocessing.get_context("spawn")
    tasks = [(engine_url, use_process_locks, f"mp-ds-{i}-{uuid.uuid4().hex[:6]}") for i in range(attempts)]
    t0 = time.perf_counter()
    with ctx.Pool(processes=procs) as pool:
        outcomes = pool.map(_mp_withdraw_worker, tasks)
    elapsed = time.perf_counter() - t0

    counts: dict[str, int] = {}
    for outcome in outcomes:
        counts[outcome] = counts.get(outcome, 0) + 1

    eng = create_db_engine(engine_url)
    sf = create_session_factory(eng)
    with sf() as db:
        hot = db.get(Account, "ACC-HOT")
        dst = db.get(Account, "ACC-DST")
        recon = run_reconciliation(db, write_audit=False)
        hot_bal = int(hot.balance_minor) if hot else -1
        dst_bal = int(dst.balance_minor) if dst else -1
        balanced = bool(recon.is_balanced)
    eng.dispose()

    return {
        "processes": procs,
        "attempts": attempts,
        "use_process_locks": use_process_locks,
        "outcomes": counts,
        "elapsed_sec": round(elapsed, 4),
        "hot_account_balance_minor": hot_bal,
        "dst_account_balance_minor": dst_bal,
        "negative_balance_occurred": hot_bal < 0,
        "is_balanced": balanced,
    }


def benchmark_db_concurrency() -> dict[str, Any]:
    print("[1/3] DB 동시성 벤치마크 실행 중 (SQLite WAL vs PostgreSQL 16 SELECT FOR UPDATE)...")
    with tempfile.TemporaryDirectory(prefix="finguard_bench_") as tmpdir:
        sqlite_path = Path(tmpdir) / "bench.db"
        sqlite_url = f"sqlite:///{sqlite_path}"

        sqlite_levels = []
        pg_levels = []
        for c in (1, 8, 16):
            s_res = _run_db_concurrency_level(
                sqlite_url, is_postgres=False, use_process_locks=True, concurrency=c, total_transfers=160
            )
            p_res = _run_db_concurrency_level(
                PG_URL, is_postgres=True, use_process_locks=False, concurrency=c, total_transfers=160
            )
            sqlite_levels.append(s_res)
            pg_levels.append(p_res)
            print(
                f"  - c={c:2d} | SQLite TPS={s_res['tps']:7.2f} p99={s_res['latency_ms']['p99']:7.2f}ms bal={s_res['is_balanced']}"
                f" | PG16 TPS={p_res['tps']:7.2f} p99={p_res['latency_ms']['p99']:7.2f}ms bal={p_res['is_balanced']}"
            )

        sqlite_mp = _run_multiprocess_double_spend(
            sqlite_url, is_postgres=False, use_process_locks=False, attempts=12, procs=4
        )
        pg_mp = _run_multiprocess_double_spend(
            PG_URL, is_postgres=True, use_process_locks=False, attempts=12, procs=4
        )
        print(
            f"  - 4프로세스 이중출금 | SQLite outcomes={sqlite_mp['outcomes']} bal={sqlite_mp['is_balanced']}"
            f" | PG16 outcomes={pg_mp['outcomes']} bal={pg_mp['is_balanced']}"
        )

    return {
        "workload": {"accounts": 20, "transfers_per_level": 160, "concurrency_levels": [1, 8, 16], "fds_mode": "stub_approve"},
        "sqlite_wal_process_lock": sqlite_levels,
        "postgres16_row_lock": pg_levels,
        "multiprocess_double_spend": {
            "sqlite_wal_no_process_lock": sqlite_mp,
            "postgres16_select_for_update": pg_mp,
        },
        "notes": (
            "2단계 계층 잠금(사용자 계좌 rank 0 -> 시스템 보류 계정 rank 1) 적용 후 재측정. "
            "APPROVE 경로는 SYS-SUSPENSE-HOLD 잠금을 획득하지 않아 서로 다른 사용자 계좌 쌍이 병렬 처리됩니다."
        ),
    }


def benchmark_feature_lookup() -> dict[str, Any]:
    print("[2/3] 피처 조회 벤치마크 실행 중 (PostgreSQL SQL 집계 vs Redis 7 파이프라인)...")
    rng = random.Random(42)
    num_accounts = 200
    total_rows = 15_000
    num_lookups = 1_000
    redis_prefix = f"finguard_bench_{uuid.uuid4().hex[:6]}"

    eng = create_db_engine(PG_URL)
    sf = create_session_factory(eng)
    _reset_tables(eng, is_postgres=True)

    acc_ids = [f"ACC-F{i:03d}" for i in range(num_accounts)]
    store = RedisFeatureStore(REDIS_URL, key_prefix=redis_prefix)
    store.flush_prefix()

    now = utc_now()
    now_ms = int(time.time() * 1000)

    # 계좌 및 기본 설정 적재
    with sf() as db:
        db.add(
            Account(
                id=SYSTEM_FUNDING_ACCOUNT_ID,
                owner_name="시스템 자금원",
                account_type="SYSTEM_FUNDING",
                balance_minor=0,
                version=0,
                status="ACTIVE",
            )
        )
        db.add(
            Account(
                id=SYSTEM_SUSPENSE_HOLD_ACCOUNT_ID,
                owner_name="시스템 보류 계좌",
                account_type="SUSPENSE_HOLD",
                balance_minor=0,
                version=0,
                status="ACTIVE",
            )
        )
        for aid in acc_ids:
            db.add(
                Account(
                    id=aid,
                    owner_name=f"피처 계좌 {aid}",
                    account_type="USER",
                    balance_minor=10_000_000,
                    version=0,
                    status="ACTIVE",
                )
            )
        db.commit()
        cfg = get_or_create_fds_config(db)

    # 15,000건 중 최근 10분 이내(60~180초 전) 800건, 과거(60분~30일 전) 14,200건 배치
    tx_rows: list[dict[str, Any]] = []
    redis_pipe = store.client.pipeline(transaction=False)
    for i in range(total_rows):
        sender = acc_ids[i % num_accounts]
        receiver = acc_ids[(i * 13 + 7) % num_accounts]
        if sender == receiver:
            receiver = acc_ids[(i + 1) % num_accounts]
        amount = rng.choice([50_000, 120_000, 250_000, 480_000, 900_000, 2_400_000, 2_700_000])
        is_recent = i >= (total_rows - 800)
        if is_recent:
            offset_sec = rng.randint(60, 180)
            created_at = now - timedelta(seconds=offset_sec)
            ts_ms = now_ms - (offset_sec * 1000)
        else:
            offset_sec = rng.randint(3_600, 30 * 86_400)
            created_at = now - timedelta(seconds=offset_sec)
            ts_ms = now_ms - (offset_sec * 1000)

        tx_id = new_uuid()
        tx_rows.append(
            {
                "id": tx_id,
                "idempotency_key": f"feat-{i}-{tx_id[:8]}",
                "request_hash": "0" * 64,
                "sender_account_id": sender,
                "receiver_account_id": receiver,
                "amount_minor": amount,
                "memo": "피처 벤치마크",
                "simulated_hour": 14,
                "decision": "APPROVE",
                "status": "POSTED",
                "journal_entry_id": None,
                "response_snapshot_json": "{}",
                "created_at": created_at,
            }
        )

        # Redis 구조 미러링
        if is_recent:
            redis_pipe.zadd(store._window_key(sender), {f"{tx_id}:{amount}": ts_ms})
            redis_pipe.expire(store._window_key(sender), store.KEY_TTL_SEC)
        redis_pipe.sadd(store._benef_key(sender), receiver)
        redis_pipe.hincrby(store._hist_key(sender), "count", 1)
        redis_pipe.hincrbyfloat(store._hist_key(sender), "sum", float(amount))
        redis_pipe.hincrbyfloat(store._hist_key(sender), "sum_sq", float(amount) * float(amount))

        if (i + 1) % 1000 == 0:
            redis_pipe.execute()
    redis_pipe.execute()

    with eng.begin() as conn:
        for start in range(0, len(tx_rows), 2500):
            conn.execute(insert(TransferRequest), tx_rows[start : start + 2500])

    # 조회 대상 1,000건 샘플 (워밍업 20건 별도)
    lookup_queries = [
        (acc_ids[rng.randrange(num_accounts)], acc_ids[rng.randrange(num_accounts)], rng.randint(50_000, 3_500_000))
        for _ in range(num_lookups)
    ]

    sql_latencies: list[float] = []
    redis_latencies: list[float] = []
    parity_ok = 0
    parity_mismatches = 0

    with sf() as db:
        cfg = get_or_create_fds_config(db)
        for s, r, a in lookup_queries[:20]:
            extract_features(db, sender_id=s, receiver_id=r, amount_minor=a, cfg=cfg, simulated_hour=14, feature_store=None)
            extract_features(db, sender_id=s, receiver_id=r, amount_minor=a, cfg=cfg, simulated_hour=14, feature_store=store)

        t_sql_start = time.perf_counter()
        sql_results = []
        for s, r, a in lookup_queries:
            t0 = time.perf_counter()
            fv = extract_features(db, sender_id=s, receiver_id=r, amount_minor=a, cfg=cfg, simulated_hour=14, feature_store=None)
            sql_latencies.append((time.perf_counter() - t0) * 1000.0)
            sql_results.append(fv)
        sql_elapsed = time.perf_counter() - t_sql_start

        t_redis_start = time.perf_counter()
        redis_results = []
        for s, r, a in lookup_queries:
            t0 = time.perf_counter()
            fv = extract_features(db, sender_id=s, receiver_id=r, amount_minor=a, cfg=cfg, simulated_hour=14, feature_store=store)
            redis_latencies.append((time.perf_counter() - t0) * 1000.0)
            redis_results.append(fv)
        redis_elapsed = time.perf_counter() - t_redis_start

    for s_fv, r_fv in zip(sql_results, redis_results):
        if (
            s_fv.tx_count_10m == r_fv.tx_count_10m
            and s_fv.amount_sum_10m == r_fv.amount_sum_10m
            and s_fv.prior_tx_count == r_fv.prior_tx_count
            and s_fv.is_new_beneficiary == r_fv.is_new_beneficiary
        ):
            parity_ok += 1
        else:
            parity_mismatches += 1

    store.flush_prefix()
    eng.dispose()

    sql_pct = _percentiles(sql_latencies)
    redis_pct = _percentiles(redis_latencies)
    speedup_p50 = round(sql_pct["p50"] / redis_pct["p50"], 2) if redis_pct["p50"] > 0 else 0.0
    speedup_p99 = round(sql_pct["p99"] / redis_pct["p99"], 2) if redis_pct["p99"] > 0 else 0.0
    print(
        f"  - SQL p50={sql_pct['p50']:.3f}ms p99={sql_pct['p99']:.3f}ms"
        f" | Redis p50={redis_pct['p50']:.3f}ms p99={redis_pct['p99']:.3f}ms"
        f" | p50 가속 {speedup_p50}x, 정합성 {parity_ok}/{num_lookups}"
    )

    return {
        "workload": {"accounts": num_accounts, "seeded_transfers": total_rows, "recent_10m_transfers": 800, "lookups": num_lookups},
        "postgres_sql_window": {
            "elapsed_sec": round(sql_elapsed, 4),
            "lookups_per_sec": round(num_lookups / sql_elapsed, 2),
            "latency_ms": sql_pct,
        },
        "redis7_pipeline": {
            "elapsed_sec": round(redis_elapsed, 4),
            "lookups_per_sec": round(num_lookups / redis_elapsed, 2),
            "latency_ms": redis_pct,
        },
        "speedup_p50": speedup_p50,
        "speedup_p99": speedup_p99,
        "parity_exact_matches": parity_ok,
        "parity_mismatches": parity_mismatches,
    }


def benchmark_event_processing() -> dict[str, Any]:
    from confluent_kafka.admin import AdminClient, NewTopic

    print("[3/3] 이벤트 처리 벤치마크 실행 중 (동기 인라인 vs Redpanda 비동기)...")
    num_events = 300
    enrichment_sleep_sec = 0.012
    run_id = uuid.uuid4().hex[:8]
    topic = f"finguard.bench.events.{run_id}"
    group_id = f"finguard-bench-grp-{run_id}"

    admin = AdminClient({"bootstrap.servers": KAFKA_BOOTSTRAP})
    fs = admin.create_topics([NewTopic(topic, num_partitions=3, replication_factor=1)])
    for _t, fut in fs.items():
        fut.result(timeout=10)

    # 1) 동기 인라인 기준선
    sync_latencies: list[float] = []
    t_sync_start = time.perf_counter()
    for i in range(num_events):
        t0 = time.perf_counter()
        time.sleep(enrichment_sleep_sec)
        sync_latencies.append((time.perf_counter() - t0) * 1000.0)
    sync_elapsed = time.perf_counter() - t_sync_start

    # 2) Redpanda 비동기 프로듀서 + 컨슈머 워커
    ready_event = threading.Event()
    consumer_result: dict[str, Any] = {}
    t_consumer_done = {"ts": 0.0}

    def consumer_thread_fn() -> None:
        consumer = TransferEventConsumer(
            bootstrap_servers=KAFKA_BOOTSTRAP,
            topic=topic,
            group_id=group_id,
            auto_offset_reset="earliest",
        )

        def _handle(payload: dict[str, Any]) -> None:
            if payload.get("warmup"):
                ready_event.set()
                return
            time.sleep(enrichment_sleep_sec)

        res = consumer.consume_loop(max_messages=num_events + 1, idle_timeout_sec=10.0, handler=_handle)
        t_consumer_done["ts"] = time.perf_counter()
        consumer_result.update(res)

    worker_thread = threading.Thread(target=consumer_thread_fn, daemon=True)
    worker_thread.start()

    producer = TransferEventProducer(KAFKA_BOOTSTRAP, topic=topic)
    # 워밍업 메시지로 컨슈머 그룹 파티션 할당이 끝난 뒤 실제 측정을 시작합니다.
    deadline = time.monotonic() + 15.0
    producer.publish({"warmup": True, "sender_account_id": "WARMUP"})
    producer.flush(5.0)
    while not ready_event.is_set() and time.monotonic() < deadline:
        time.sleep(0.05)

    pub_latencies: list[float] = []
    t_async_start = time.perf_counter()
    for i in range(num_events):
        t0 = time.perf_counter()
        producer.publish(
            {
                "transfer_id": f"tx-{i}",
                "sender_account_id": f"ACC-S{i % 20:02d}",
                "amount_minor": 100_000 + i * 1000,
                "decision": "APPROVE",
            }
        )
        pub_latencies.append((time.perf_counter() - t0) * 1000.0)
    t_flush_start = time.perf_counter()
    remaining = producer.flush(10.0)
    flush_ms = (time.perf_counter() - t_flush_start) * 1000.0
    caller_elapsed = time.perf_counter() - t_async_start

    worker_thread.join(timeout=30.0)
    consumer_total_elapsed = (
        t_consumer_done["ts"] - t_async_start if t_consumer_done["ts"] > 0 else 0.0
    )

    # 임시 토픽 정리
    try:
        del_fs = admin.delete_topics([topic])
        for _t, fut in del_fs.items():
            fut.result(timeout=10)
    except Exception:
        pass

    # 워밍업 1건을 제외한 실제 300건 기준
    total_consumed_raw = int(consumer_result.get("consumed", 0))
    actual_consumed = max(0, total_consumed_raw - 1) if ready_event.is_set() else total_consumed_raw
    lags = list(consumer_result.get("lags_ms", []))
    if ready_event.is_set() and lags:
        lags = lags[1:]

    sync_pct = _percentiles(sync_latencies)
    pub_pct = _percentiles(pub_latencies)
    lag_pct = _percentiles(lags)
    speedup_p50 = round(sync_pct["p50"] / pub_pct["p50"], 2) if pub_pct["p50"] > 0 else 0.0
    speedup_p99 = round(sync_pct["p99"] / pub_pct["p99"], 2) if pub_pct["p99"] > 0 else 0.0
    print(
        f"  - Sync p50={sync_pct['p50']:.3f}ms TPS={num_events / sync_elapsed:.2f}"
        f" | Redpanda caller p50={pub_pct['p50']:.3f}ms p99={pub_pct['p99']:.3f}ms"
        f" consumed={actual_consumed}/{num_events} lag_p50={lag_pct['p50']:.1f}ms"
    )

    return {
        "workload": {"events": num_events, "downstream_enrichment_ms": int(enrichment_sleep_sec * 1000), "partitions": 3},
        "sync_inline": {
            "elapsed_sec": round(sync_elapsed, 4),
            "tps": round(num_events / sync_elapsed, 2),
            "caller_latency_ms": sync_pct,
        },
        "redpanda_async": {
            "warmup_ready": ready_event.is_set(),
            "caller_elapsed_sec": round(caller_elapsed, 4),
            "caller_tps": round(num_events / caller_elapsed, 2) if caller_elapsed > 0 else 0.0,
            "flush_ms": round(flush_ms, 3),
            "unflushed_count": remaining,
            "caller_latency_ms": pub_pct,
            "produced": num_events,
            "consumed": actual_consumed,
            "consumer_total_elapsed_sec": round(consumer_total_elapsed, 4),
            "consumer_lag_ms": lag_pct,
        },
        "caller_speedup_p50": speedup_p50,
        "caller_speedup_p99": speedup_p99,
    }


def main() -> None:
    _assert_safe_pg_target(PG_URL)
    t0 = time.perf_counter()
    results = {
        "generated_at_utc": utc_now().isoformat() + "Z",
        "environment": {
            "postgres_url": PG_URL.split("@")[-1],
            "redis_url": REDIS_URL,
            "kafka_bootstrap": KAFKA_BOOTSTRAP,
        },
        "db_concurrency": benchmark_db_concurrency(),
        "feature_lookup": benchmark_feature_lookup(),
        "event_processing": benchmark_event_processing(),
    }
    results["total_benchmark_sec"] = round(time.perf_counter() - t0, 2)

    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    ARTIFACT_PATH.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n벤치마크 결과 저장 완료: {ARTIFACT_PATH} ({results['total_benchmark_sec']}초)")


if __name__ == "__main__":
    main()
