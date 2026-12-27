"""Tests for Hybrid FDS rules, IsolationForest anomaly scoring, and dynamic threshold updates."""

from __future__ import annotations

import math

from app.config import BLACKLISTED_ACCOUNT_ID
from app.fds.engine import get_or_create_fds_config
from app.fds.features import FeatureVector
from app.ledger.service import deposit, execute_transfer
from app.models import Account


def test_normal_daytime_known_recipient_approved(isolated_env):
    sf = isolated_env["session_factory"]
    fds = isolated_env["fds_engine"]
    lm = isolated_env["lock_manager"]

    with sf() as db:
        deposit(db, account_id="ACC-A", amount_minor=2_000_000, idempotency_key="fds-dep-1", lock_manager=lm)
        res1 = execute_transfer(
            db,
            sender_account_id="ACC-A",
            receiver_account_id="ACC-B",
            amount_minor=120_000,
            idempotency_key="fds-norm-1",
            fds_engine=fds,
            simulated_hour=14,
            lock_manager=lm,
        )
        assert res1.transfer.decision == "APPROVE"
        assert res1.assessment is not None
        assert res1.assessment.final_score < 50


def test_blacklist_account_hard_blocked(isolated_env):
    sf = isolated_env["session_factory"]
    fds = isolated_env["fds_engine"]
    lm = isolated_env["lock_manager"]

    with sf() as db:
        deposit(db, account_id="ACC-A", amount_minor=1_000_000, idempotency_key="fds-dep-bl", lock_manager=lm)
        res = execute_transfer(
            db,
            sender_account_id="ACC-A",
            receiver_account_id=BLACKLISTED_ACCOUNT_ID,
            amount_minor=100_000,
            idempotency_key="fds-bl-1",
            fds_engine=fds,
            simulated_hour=14,
            lock_manager=lm,
        )
        assert res.transfer.decision == "BLOCK"
        assert res.transfer.status == "BLOCKED"
        assert res.transfer.journal_entry_id is None
        assert db.get(Account, "ACC-A").balance_minor == 1_000_000
        assert "BLACKLISTED_ACCOUNT" in res.assessment.reason_codes_json


def test_structuring_pattern_detected(isolated_env):
    sf = isolated_env["session_factory"]
    fds = isolated_env["fds_engine"]
    lm = isolated_env["lock_manager"]

    with sf() as db:
        deposit(db, account_id="ACC-A", amount_minor=10_000_000, idempotency_key="fds-dep-st", lock_manager=lm)
        results = []
        for i in range(3):
            res = execute_transfer(
                db,
                sender_account_id="ACC-A",
                receiver_account_id="ACC-B",
                amount_minor=2_650_000,
                idempotency_key=f"fds-st-{i}",
                fds_engine=fds,
                simulated_hour=15,
                lock_manager=lm,
            )
            results.append(res)

        assert any("STRUCTURING_PATTERN" in r.assessment.reason_codes_json for r in results[1:])
        assert results[-1].transfer.decision in ("HOLD", "BLOCK")


def test_account_takeover_escalates_risk(isolated_env):
    sf = isolated_env["session_factory"]
    fds = isolated_env["fds_engine"]
    lm = isolated_env["lock_manager"]

    with sf() as db:
        deposit(db, account_id="ACC-A", amount_minor=12_000_000, idempotency_key="fds-dep-ato", lock_manager=lm)
        decisions = []
        for i, amt in enumerate([1_100_000, 1_300_000, 1_500_000, 1_900_000]):
            res = execute_transfer(
                db,
                sender_account_id="ACC-A",
                receiver_account_id="ACC-C",
                amount_minor=amt,
                idempotency_key=f"fds-ato-{i}",
                fds_engine=fds,
                simulated_hour=2,
                lock_manager=lm,
            )
            decisions.append(res.transfer.decision)

        assert any(d in ("HOLD", "BLOCK") for d in decisions)
        assert decisions[-1] in ("HOLD", "BLOCK")


def test_isolation_forest_separates_outlier_from_normal(isolated_env):
    fds = isolated_env["fds_engine"]
    normal = FeatureVector(
        amount_minor=150_000,
        amount_log=math.log1p(150_000),
        tx_count_1m=0,
        tx_count_10m=0,
        amount_sum_10m=0,
        amount_sum_10m_log=0.0,
        near_limit_count_10m=0,
        amount_zscore=0.1,
        is_new_beneficiary=0,
        hour_kst=14,
        is_night_hour=0,
        prior_tx_count=10,
        prior_mean_amount=140_000.0,
    )
    outlier = FeatureVector(
        amount_minor=9_500_000,
        amount_log=math.log1p(9_500_000),
        tx_count_1m=6,
        tx_count_10m=9,
        amount_sum_10m=18_000_000,
        amount_sum_10m_log=math.log1p(18_000_000),
        near_limit_count_10m=3,
        amount_zscore=9.5,
        is_new_beneficiary=1,
        hour_kst=2,
        is_night_hour=1,
        prior_tx_count=10,
        prior_mean_amount=140_000.0,
    )

    normal_score = fds.ml_model.score(normal)
    outlier_score = fds.ml_model.score(outlier)
    assert normal_score < 35
    assert outlier_score > normal_score + 40
    assert outlier_score >= 65


def test_dynamic_threshold_tuning(isolated_env):
    sf = isolated_env["session_factory"]
    fds = isolated_env["fds_engine"]
    lm = isolated_env["lock_manager"]

    with sf() as db:
        deposit(db, account_id="ACC-A", amount_minor=5_000_000, idempotency_key="fds-dep-cfg", lock_manager=lm)
        cfg = get_or_create_fds_config(db)
        cfg.hold_threshold = 20
        cfg.high_amount_threshold = 500_000
        db.commit()

        res = execute_transfer(
            db,
            sender_account_id="ACC-A",
            receiver_account_id="ACC-B",
            amount_minor=600_000,
            idempotency_key="fds-cfg-tx",
            fds_engine=fds,
            simulated_hour=14,
            lock_manager=lm,
        )
        assert res.transfer.decision in ("HOLD", "BLOCK")
