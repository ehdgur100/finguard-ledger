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
        if self.onnx_scorer is not None:
            # ONNX GBDT 모델을 주력 ML 점수로 두고 IsolationForest를 보조 신호로 결합합니다.
            onnx_score = self.onnx_scorer.score(features)
            ml_score = min(100, int(round(0.70 * onnx_score + 0.30 * iso_score)))
        else:
            ml_score = iso_score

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

        return FdsEvaluation(
            final_score=final_score,
            rule_score=rule_score,
            ml_score=ml_score,
            decision=decision,
            reason_codes=reason_codes,
            feature_snapshot=features.to_snapshot(),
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
