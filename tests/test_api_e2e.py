"""End-to-end FastAPI tests covering REST routes, idempotency headers, cases, scenarios, and reconciliation."""

from __future__ import annotations

import pytest


def test_health_overview_and_initial_reconciliation(api_client):
    health = api_client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    overview = api_client.get("/api/overview")
    assert overview.status_code == 200
    data = overview.json()
    assert data["is_balanced"] is True
    assert data["open_cases"] >= 2

    recon = api_client.post("/api/ledger/reconcile")
    assert recon.status_code == 200
    report = recon.json()
    assert report["is_balanced"] is True
    assert report["global_balance_sum_minor"] == 0
    assert all(c["passed"] for c in report["checks"])


def test_transfer_idempotency_header_and_conflict(api_client):
    payload = {
        "sender_account_id": "ACC-1001",
        "receiver_account_id": "ACC-1002",
        "amount_minor": 125_000,
        "memo": "API 멱등성 테스트",
        "simulated_hour": 14,
    }
    headers = {"Idempotency-Key": "api-idem-test-001"}
    r1 = api_client.post("/api/transfers", json=payload, headers=headers)
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["idempotent_replay"] is False
    assert d1["decision"] == "APPROVE"
    assert d1["assessment"]["ml_explanation"] is not None
    assert len(d1["assessment"]["ml_explanation"]["top_contributors"]) == 5
    assert "dest_prior_tx_count" in d1["assessment"]["feature_snapshot"]

    r2 = api_client.post("/api/transfers", json=payload, headers=headers)
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["idempotent_replay"] is True
    assert d2["id"] == d1["id"]

    # Mutate payload with same key -> HTTP 409
    bad_payload = {**payload, "amount_minor": 999_000}
    r3 = api_client.post("/api/transfers", json=bad_payload, headers=headers)
    assert r3.status_code == 409


def test_case_resolution_approve_and_reject(api_client):
    cases_res = api_client.get("/api/cases?status=OPEN")
    assert cases_res.status_code == 200
    cases = cases_res.json()
    assert len(cases) >= 2
    assert cases[0]["assessment"]["ml_explanation"] is not None

    r_approve = api_client.post(
        f"/api/cases/{cases[0]['id']}/resolve",
        json={"action": "APPROVE", "reviewer": "심사팀장", "note": "고객 본인 확인 완료"},
    )
    assert r_approve.status_code == 200
    assert r_approve.json()["status"] == "APPROVED"

    r_reject = api_client.post(
        f"/api/cases/{cases[1]['id']}/resolve",
        json={"action": "REJECT", "reviewer": "심사팀장", "note": "보이스피싱 의심", "freeze_sender": True},
    )
    assert r_reject.status_code == 200
    assert r_reject.json()["status"] == "REJECTED"

    # Reconcile must stay 100% balanced after release + reversal
    recon = api_client.post("/api/ledger/reconcile")
    assert recon.status_code == 200
    assert recon.json()["is_balanced"] is True


def test_fds_config_patch_and_retrain(api_client):
    cfg = api_client.get("/api/fds/config")
    assert cfg.status_code == 200

    patched = api_client.patch("/api/fds/config", json={"hold_threshold": 45, "block_threshold": 78})
    assert patched.status_code == 200
    assert patched.json()["hold_threshold"] == 45
    assert patched.json()["block_threshold"] == 78

    retrain = api_client.post("/api/fds/retrain")
    assert retrain.status_code == 200
    assert retrain.json()["status"] == "retrained"
    assert retrain.json()["ml_model"]["sample_count"] >= 800


@pytest.mark.parametrize(
    "scenario_name",
    ["account_takeover", "structuring", "blacklist_hit", "double_spend_race", "idempotency_replay"],
)
def test_all_scenarios_keep_ledger_balanced(api_client, scenario_name: str):
    res = api_client.post(f"/api/simulator/scenario/{scenario_name}")
    assert res.status_code == 200
    body = res.json()
    assert body["scenario"] == scenario_name

    if scenario_name == "double_spend_race":
        assert body["metrics"]["succeeded"] == 1
        assert body["metrics"]["rejected_insufficient_funds"] == 4
        assert body["metrics"]["negative_balance_occurred"] is False
    if scenario_name == "idempotency_replay":
        assert body["metrics"]["posted_count"] == 1
        assert body["metrics"]["replayed_count"] == 4
    if scenario_name == "blacklist_hit":
        assert body["metrics"]["decision"] == "BLOCK"

    recon = api_client.post("/api/ledger/reconcile")
    assert recon.status_code == 200
    assert recon.json()["is_balanced"] is True


def test_analytics_benchmarks_endpoint(api_client):
    res = api_client.get("/api/analytics/benchmarks")
    assert res.status_code == 200
    body = res.json()
    for key in (
        "phase1_eda",
        "phase2_models",
        "phase2_serving",
        "phase2_explain_drift",
        "phase3_infra",
        "phase5_calibration",
        "phase6_ieee_cis",
        "runtime_infra",
    ):
        assert key in body
    assert "db_dialect" in body["runtime_infra"]
    assert "onnx_enabled" in body["runtime_infra"]
    assert "ieee_onnx_enabled" in body["runtime_infra"]
    if body["phase2_models"] is not None:
        assert "ulb_real_world" in body["phase2_models"]["tracks"]
    if body["phase3_infra"] is not None:
        assert "feature_lookup" in body["phase3_infra"]


def test_ieee_cis_endpoints(api_client):
    samples_res = api_client.get("/api/fds/ieee-samples")
    assert samples_res.status_code == 200
    samples = samples_res.json()
    if not samples:
        pytest.skip("IEEE-CIS 샘플 JSON이 아직 생성되지 않았습니다.")

    assert len(samples) == 12
    sid = samples[0]["sample_id"]
    score_res = api_client.post("/api/fds/score-ieee-sample", json={"sample_id": sid})
    assert score_res.status_code == 200
    body = score_res.json()
    assert body["sample_id"] == sid
    assert 0.0 <= body["calibrated_prob"] <= 1.0
    assert body["decision"] in ("APPROVE", "HOLD", "BLOCK")

    miss = api_client.post("/api/fds/score-ieee-sample", json={"sample_id": "TX-MISSING"})
    assert miss.status_code == 404


def test_idempotency_boundaries_conflicts_and_cross_op(api_client):
    # 길이 경계값: 3자/161자는 422, 4/151/152/155/160자는 모두 정상 처리
    base_payload = {
        "sender_account_id": "ACC-1001",
        "receiver_account_id": "ACC-1002",
        "amount_minor": 1_000,
        "simulated_hour": 13,
    }
    assert api_client.post("/api/transfers", headers={"Idempotency-Key": "a" * 3}, json=base_payload).status_code == 422
    assert api_client.post("/api/transfers", headers={"Idempotency-Key": "a" * 161}, json=base_payload).status_code == 422
    for key_len in (4, 151, 152, 160):
        r = api_client.post("/api/transfers", headers={"Idempotency-Key": "k" * key_len}, json=base_payload)
        assert r.status_code == 200, (key_len, r.text)

    # 155자 키로 보류 건 생성 후 승인 정산 및 거절 역분개 모두 성공
    hold_payload_1 = {
        "sender_account_id": "ACC-1006",
        "receiver_account_id": "ACC-1005",
        "amount_minor": 3_200_000,
        "simulated_hour": 2,
        "idempotency_key": "h" * 155,
    }
    rh1 = api_client.post("/api/transfers", json=hold_payload_1)
    assert rh1.status_code == 200 and rh1.json()["status"] == "HELD"
    case_id_1 = rh1.json()["fraud_case_id"]
    ra = api_client.post(f"/api/cases/{case_id_1}/resolve", json={"action": "APPROVE", "reviewer": "audit", "note": "ok"})
    assert ra.status_code == 200 and ra.json()["status"] == "APPROVED"

    hold_payload_2 = {
        "sender_account_id": "ACC-1006",
        "receiver_account_id": "ACC-1005",
        "amount_minor": 3_200_000,
        "simulated_hour": 2,
        "idempotency_key": "r" * 155,
    }
    rh2 = api_client.post("/api/transfers", json=hold_payload_2)
    assert rh2.status_code == 200 and rh2.json()["status"] == "HELD"
    case_id_2 = rh2.json()["fraud_case_id"]
    rr = api_client.post(f"/api/cases/{case_id_2}/resolve", json={"action": "REJECT", "reviewer": "audit", "note": "deny"})
    assert rr.status_code == 200 and rr.json()["status"] == "REJECTED"

    # 입금 동일 키 + 다른 계좌/금액 -> 409 Conflict
    d1 = api_client.post("/api/accounts/ACC-1001/deposit", json={"idempotency_key": "audit-dep-key", "amount_minor": 1_000})
    assert d1.status_code == 200 and d1.json()["idempotent_replay"] is False
    d_same = api_client.post("/api/accounts/ACC-1001/deposit", json={"idempotency_key": "audit-dep-key", "amount_minor": 1_000})
    assert d_same.status_code == 200 and d_same.json()["idempotent_replay"] is True
    d_diff = api_client.post("/api/accounts/ACC-1002/deposit", json={"idempotency_key": "audit-dep-key", "amount_minor": 2_000})
    assert d_diff.status_code == 409

    # 송금 동일 키 + simulated_hour 변경 -> 409 Conflict
    t13 = api_client.post("/api/transfers", headers={"Idempotency-Key": "audit-hour-key"}, json={**base_payload, "simulated_hour": 13})
    assert t13.status_code == 200 and t13.json()["idempotent_replay"] is False
    t02 = api_client.post("/api/transfers", headers={"Idempotency-Key": "audit-hour-key"}, json={**base_payload, "simulated_hour": 2})
    assert t02.status_code == 409

    # 입금 키와 송금 내부 전표 키 교차 충돌 없음
    dc = api_client.post("/api/accounts/ACC-1001/deposit", json={"idempotency_key": "audit-cross:transfer", "amount_minor": 1_000})
    assert dc.status_code == 200
    tc = api_client.post("/api/transfers", headers={"Idempotency-Key": "audit-cross"}, json={**base_payload, "simulated_hour": 14})
    assert tc.status_code == 200

    assert api_client.post("/api/ledger/reconcile").json()["is_balanced"] is True


def test_config_null_422_and_blocked_race_metrics(api_client):
    assert api_client.patch("/api/fds/config", json={"hold_threshold": None}).status_code == 422
    assert api_client.patch("/api/fds/config", json={"hold_threshold": 10, "block_threshold": 20}).status_code == 200

    # ACC-1007을 동결해 두면 경합 시나리오가 동결을 해제하지 않고 별도 데모 계좌를 사용해야 합니다.
    fr = api_client.post("/api/accounts/ACC-1007/freeze", json={"actor": "OP", "reason": "동결 유지 검증"})
    assert fr.status_code == 200 and fr.json()["status"] == "FROZEN"

    res = api_client.post("/api/simulator/scenario/double_spend_race")
    assert res.status_code == 200
    body = res.json()
    assert body["metrics"]["succeeded"] == 0
    assert body["metrics"]["blocked_by_fds"] == 5
    assert body["metrics"]["sender_account_id"] != "ACC-1007"
    assert "성공" not in body["summary"]
    assert "FDS 차단 5건" in body["summary"]

    accs = {a["id"]: a for a in api_client.get("/api/accounts").json()}
    assert accs["ACC-1007"]["status"] == "FROZEN"


def test_simulator_start_emit_and_stop(api_client):
    import time

    before = len(api_client.get("/api/transfers?limit=200").json())
    r_start = api_client.post("/api/simulator/start")
    assert r_start.status_code == 200
    assert r_start.json() == {"running": True, "started": True}

    r_dup = api_client.post("/api/simulator/start")
    assert r_dup.status_code == 200
    assert r_dup.json() == {"running": True, "started": False}

    # 첫 _emit_one 실행 완료 대기
    deadline = time.time() + 3.0
    while time.time() < deadline:
        if len(api_client.get("/api/transfers?limit=200").json()) > before:
            break
        time.sleep(0.05)
    after_start = len(api_client.get("/api/transfers?limit=200").json())
    assert after_start > before

    r_stop = api_client.post("/api/simulator/stop")
    assert r_stop.status_code == 200
    assert r_stop.json() == {"running": False, "stopped": True}

    stopped_count = len(api_client.get("/api/transfers?limit=200").json())
    time.sleep(0.2)
    assert len(api_client.get("/api/transfers?limit=200").json()) == stopped_count


def test_feature_store_hydration_and_structuring_parity(tmp_path):
    from datetime import UTC
    import math
    import time
    from pathlib import Path
    from fastapi.testclient import TestClient
    from app.main import create_app

    class _MemoryFeatureStore:
        def __init__(self) -> None:
            self.attempts: dict[str, list[tuple[str, int, int]]] = {}
            self.completed_ids: set[str] = set()
            self.benef: dict[str, set[str]] = {}
            self.hist: dict[str, list[int]] = {}
            self.dest_hist: dict[str, list[int]] = {}
            self._hydrated = False

        def is_hydrated(self) -> bool:
            return self._hydrated

        def mark_hydrated(self) -> None:
            self._hydrated = True

        def flush_prefix(self) -> int:
            self.attempts.clear()
            self.completed_ids.clear()
            self.benef.clear()
            self.hist.clear()
            self.dest_hist.clear()
            self._hydrated = False
            return 1

        def sync_from_db(self, db) -> None:
            from datetime import timedelta
            from sqlalchemy import select
            from app.models import TransferRequest, utc_now

            cutoff = utc_now() - timedelta(minutes=10)
            for t in db.scalars(
                select(TransferRequest).where(TransferRequest.created_at >= cutoff, TransferRequest.status != "FAILED")
            ).all():
                ts_ms = int(t.created_at.replace(tzinfo=UTC).timestamp() * 1000)
                self.record_transfer_attempt(sender_id=t.sender_account_id, amount_minor=t.amount_minor, tx_id=t.id, now_ms=ts_ms)
            for t in db.scalars(
                select(TransferRequest).where(TransferRequest.status.in_(("POSTED", "RELEASED")))
            ).all():
                self.record_completed_transfer(sender_id=t.sender_account_id, receiver_id=t.receiver_account_id, amount_minor=t.amount_minor, tx_id=t.id)
            self._hydrated = True

        def record_transfer_attempt(self, *, sender_id: str, amount_minor: int, tx_id: str | None = None, now_ms: int | None = None) -> None:
            ts = now_ms if now_ms is not None else int(time.time() * 1000)
            bucket = self.attempts.setdefault(sender_id, [])
            tid = tx_id or str(len(bucket))
            if all(existing_id != tid for existing_id, _, _ in bucket):
                bucket.append((tid, amount_minor, ts))

        def record_completed_transfer(self, *, sender_id: str, receiver_id: str, amount_minor: int, tx_id: str | None = None) -> None:
            if tx_id is not None:
                if tx_id in self.completed_ids:
                    return
                self.completed_ids.add(tx_id)
            self.benef.setdefault(sender_id, set()).add(receiver_id)
            self.hist.setdefault(sender_id, []).append(amount_minor)
            self.dest_hist.setdefault(receiver_id, []).append(amount_minor)

        def get_sender_window_stats(self, *, sender_id: str, receiver_id: str, near_limit_floor: int, high_amount_threshold: int, now_ms: int | None = None):
            ts = now_ms if now_ms is not None else int(time.time() * 1000)
            c10 = ts - 600_000
            c1 = ts - 60_000
            rows = [r for r in self.attempts.get(sender_id, []) if r[2] >= c10]
            hvals = self.hist.get(sender_id, [])
            mean = sum(hvals) / len(hvals) if hvals else 0.0
            std = math.sqrt(sum((v - mean) ** 2 for v in hvals) / len(hvals)) if len(hvals) >= 3 else 0.0
            dvals = self.dest_hist.get(receiver_id, [])
            return {
                "tx_count_1m": sum(1 for r in rows if r[2] >= c1),
                "tx_count_10m": len(rows),
                "amount_sum_10m": sum(r[1] for r in rows),
                "near_limit_count_10m": sum(1 for r in rows if near_limit_floor <= r[1] < high_amount_threshold),
                "is_new_beneficiary": 0 if receiver_id in self.benef.get(sender_id, set()) else 1,
                "prior_tx_count": len(hvals),
                "prior_mean_amount": mean,
                "prior_std_amount": std,
                "dest_prior_tx_count": len(dvals),
                "dest_prior_amount_sum": sum(dvals),
                "dest_prior_mean_amount": (sum(dvals) / len(dvals)) if dvals else 0.0,
            }

    app = create_app(database_url=f"sqlite:///{tmp_path / 'mem_store.db'}", dist_dir=Path(tmp_path) / "nodist", redis_url="", kafka_bootstrap="", onnx_model_path="")
    store = _MemoryFeatureStore()
    app.state.feature_store = store
    app.state.fds_engine.feature_store = store
    with TestClient(app) as client:
        res = client.post("/api/simulator/scenario/structuring")
        assert res.status_code == 200
        decisions = [t["decision"] for t in res.json()["created_transfers"]]
        assert decisions == ["APPROVE", "HOLD", "HOLD"], decisions
        # 캐시 유실 직후 다음 송금에서도 DB에서 자동 복구되는지 확인(시나리오로 잔액 소진된 계좌 보충)
        assert client.post("/api/accounts/ACC-1006/deposit", json={"idempotency_key": "hydrate-topup", "amount_minor": 5_000_000}).status_code == 200
        store.flush_prefix()
        r_after = client.post("/api/transfers", json={"sender_account_id": "ACC-1006", "receiver_account_id": "ACC-1005", "amount_minor": 2_650_000, "simulated_hour": 15})
        assert r_after.status_code == 200
        assert "STRUCTURING_PATTERN" in r_after.json()["assessment"]["reason_codes"]



