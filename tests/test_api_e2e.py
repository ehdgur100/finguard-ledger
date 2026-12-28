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


