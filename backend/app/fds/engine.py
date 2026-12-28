"""Hybrid FDS engine combining configurable rules and IsolationForest anomaly scoring."""

from __future__ import annotations

import math
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import DEFAULT_FDS_CONFIG
from app.fds.features import extract_features
from app.fds.ml_model import FdsAnomalyModel
from app.fds.rules import evaluate_rules
from app.ledger.service import FdsEvaluation
from app.models import Account, FdsConfig, TransferRequest, utc_now


def get_or_create_fds_config(db: Session) -> FdsConfig:
    """Return singleton FdsConfig row (id=1), creating it with defaults if missing."""
    cfg = db.get(FdsConfig, 1)
    if cfg is None:
        cfg = FdsConfig(id=1, updated_at=utc_now(), **DEFAULT_FDS_CONFIG)
        db.add(cfg)
        db.commit()
        db.refresh(cfg)
    return cfg


class HybridFdsEngine:
    """Scores transfer requests using rule engine (70%) + ML layer (30%)."""

    def __init__(
        self,
        ml_model: FdsAnomalyModel | None = None,
        *,
        feature_store: Any | None = None,
        onnx_scorer: Any | None = None,
    ) -> None:
        self.ml_model = ml_model or FdsAnomalyModel()
        self.feature_store = feature_store
        self.onnx_scorer = onnx_scorer

    def evaluate(
        self,
        db: Session,
        *,
        sender_account: Account,
        receiver_account: Account,
        amount_minor: int,
        simulated_hour: int | None = None,
    ) -> FdsEvaluation:
        cfg = get_or_create_fds_config(db)
        features = extract_features(
            db,
            sender_id=sender_account.id,
            receiver_id=receiver_account.id,
            amount_minor=amount_minor,
            cfg=cfg,
            simulated_hour=simulated_hour,
            feature_store=self.feature_store,
        )
        rule_score, reason_codes, hard_block = evaluate_rules(
            features, sender_account, receiver_account, cfg
        )
        iso_score = self.ml_model.score(features)
        ml_explanation: dict[str, Any]
        if self.onnx_scorer is not None:
            # ONNX GBDT 보정 점수를 주력 ML 점수로 두고 IsolationForest를 보조 신호로 결합합니다.
            exp = self.onnx_scorer.explain_local(features, top_k=5)
            onnx_score = int(exp["score"])
            ml_score = min(100, int(round(0.70 * onnx_score + 0.30 * iso_score)))
            ml_explanation = {
                **exp,
                "iso_score": iso_score,
                "blended_ml_score": ml_score,
                "runtime": "ONNX GBDT + IsolationForest",
            }
        else:
            ml_score = iso_score
            ml_explanation = {
                "method": "isolation_forest_fallback",
                "model_file": "IsolationForest",
                "raw_prob": round(iso_score / 100.0, 4),
                "calibrated_prob": round(iso_score / 100.0, 4),
                "calibrator_method": "raw",
                "score": iso_score,
                "iso_score": iso_score,
                "blended_ml_score": ml_score,
                "runtime": "IsolationForest",
                "latency_ms": 0.0,
                "top_contributors": [
                    {"feature": "amount_zscore", "label": "금액 Z-score 이탈", "value": round(float(features.amount_zscore), 3), "contribution": round(max(-0.5, float(features.amount_zscore) * 0.3), 4)},
                    {"feature": "tx_count_1m", "label": "1분 내 이전 송금", "value": float(features.tx_count_1m), "contribution": round(float(features.tx_count_1m) * 0.4, 4)},
                    {"feature": "is_night_hour", "label": "심야 거래 여부", "value": float(features.is_night_hour), "contribution": round(float(features.is_night_hour) * 0.5, 4)},
                    {"feature": "is_new_beneficiary", "label": "신규 수취인 여부", "value": float(features.is_new_beneficiary), "contribution": round(float(features.is_new_beneficiary) * 0.45, 4)},
                    {"feature": "amount_minor", "label": "송금 금액(원)", "value": float(features.amount_minor), "contribution": round(math.log1p(max(0.0, float(features.amount_minor))) * 0.05, 4)},
                ],
            }

        if ml_score >= 65 and "ML_ANOMALY_DETECTED" not in reason_codes:
            reason_codes.append("ML_ANOMALY_DETECTED")

        if hard_block:
            final_score = max(90, rule_score)
            decision = "BLOCK"
        else:
            final_score = min(100, int(round(0.70 * rule_score + 0.30 * ml_score)))
            if final_score >= cfg.block_threshold:
                decision = "BLOCK"
            elif final_score >= cfg.hold_threshold:
                decision = "HOLD"
            else:
                decision = "APPROVE"

        snapshot = features.to_snapshot()
        snapshot["ml_explanation"] = ml_explanation

        return FdsEvaluation(
            final_score=final_score,
            rule_score=rule_score,
            ml_score=ml_score,
            decision=decision,
            reason_codes=reason_codes,
            feature_snapshot=snapshot,
        )

    def retrain_from_history(self, db: Session) -> dict[str, Any]:
        """Retrain IsolationForest using baseline normal distribution + approved DB transfers."""
        approved = list(
            db.scalars(
                select(TransferRequest).where(
                    TransferRequest.status.in_(("POSTED", "RELEASED")),
                    TransferRequest.decision == "APPROVE",
                )
            ).all()
        )
        extra_rows: list[list[float]] = []
        for tx in approved:
            hour = tx.simulated_hour if tx.simulated_hour is not None else (tx.created_at.hour + 9) % 24
            is_night = 1.0 if hour in (0, 1, 2, 3, 4, 5) else 0.0
            extra_rows.append(
                [
                    math.log1p(float(tx.amount_minor)),
                    0.0,
                    0.5,
                    math.log1p(float(tx.amount_minor) * 0.5),
                    0.2,
                    0.0,
                    is_night,
                ]
            )
        return self.ml_model.train(extra_rows=extra_rows if extra_rows else None)
