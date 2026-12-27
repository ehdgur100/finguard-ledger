"""Feature extraction for real-time transfer risk evaluation."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from datetime import timedelta
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import FdsConfig, TransferRequest, utc_now

# Fallback behavioral baseline when an account has fewer than 3 historical transfers
FALLBACK_MEAN_AMOUNT = 180_000.0
FALLBACK_STD_AMOUNT = 220_000.0

FEATURE_NAMES = [
    "amount_log",
    "tx_count_1m",
    "tx_count_10m",
    "amount_sum_10m_log",
    "amount_zscore",
    "is_new_beneficiary",
    "is_night_hour",
]


@dataclass(frozen=True)
class FeatureVector:
    """Extracted behavioral and velocity features for a single transfer attempt."""

    amount_minor: int
    amount_log: float
    tx_count_1m: int
    tx_count_10m: int
    amount_sum_10m: int
    amount_sum_10m_log: float
    near_limit_count_10m: int
    amount_zscore: float
    is_new_beneficiary: int
    hour_kst: int
    is_night_hour: int
    prior_tx_count: int
    prior_mean_amount: float

    def to_model_row(self) -> list[float]:
        """Return ordered numerical vector for IsolationForest."""
        return [
            self.amount_log,
            float(self.tx_count_1m),
            float(self.tx_count_10m),
            self.amount_sum_10m_log,
            self.amount_zscore,
            float(self.is_new_beneficiary),
            float(self.is_night_hour),
        ]

    def to_snapshot(self) -> dict[str, Any]:
        """Return human-friendly JSON-serializable snapshot."""
        data = asdict(self)
        data["amount_log"] = round(self.amount_log, 3)
        data["amount_sum_10m_log"] = round(self.amount_sum_10m_log, 3)
        data["amount_zscore"] = round(self.amount_zscore, 2)
        data["prior_mean_amount"] = round(self.prior_mean_amount)
        return data


def extract_features(
    db: Session,
    *,
    sender_id: str,
    receiver_id: str,
    amount_minor: int,
    cfg: FdsConfig,
    simulated_hour: int | None = None,
) -> FeatureVector:
    """Extract velocity, structuring, beneficiary familiarity, and Z-score features."""
    now = utc_now()
    one_min_ago = now - timedelta(minutes=1)
    ten_min_ago = now - timedelta(minutes=10)

    recent_10m = list(
        db.scalars(
            select(TransferRequest).where(
                TransferRequest.sender_account_id == sender_id,
                TransferRequest.created_at >= ten_min_ago,
                TransferRequest.status != "FAILED",
            )
        ).all()
    )

    near_limit_floor = int(cfg.structuring_ratio_min * cfg.high_amount_threshold)
    tx_count_1m = sum(1 for t in recent_10m if t.created_at >= one_min_ago)
    tx_count_10m = len(recent_10m)
    amount_sum_10m = sum(t.amount_minor for t in recent_10m)
    near_limit_count_10m = sum(
        1 for t in recent_10m if near_limit_floor <= t.amount_minor < cfg.high_amount_threshold
    )

    # Prior completed transfers for baseline statistics & beneficiary familiarity
    prior_completed = list(
        db.scalars(
            select(TransferRequest).where(
                TransferRequest.sender_account_id == sender_id,
                TransferRequest.status.in_(("POSTED", "RELEASED")),
            )
        ).all()
    )
    prior_tx_count = len(prior_completed)

    if prior_tx_count >= 3:
        amounts = [float(t.amount_minor) for t in prior_completed]
        mean = sum(amounts) / len(amounts)
        variance = sum((a - mean) ** 2 for a in amounts) / len(amounts)
        std = math.sqrt(variance)
        # Apply floor so uniform prior transfers don't cause absurdly huge z-scores on small bumps
        effective_std = max(std, 80_000.0)
    else:
        mean = FALLBACK_MEAN_AMOUNT
        effective_std = FALLBACK_STD_AMOUNT

    amount_zscore = max(-3.0, min(20.0, (float(amount_minor) - mean) / effective_std))

    known_recipient = any(t.receiver_account_id == receiver_id for t in prior_completed)
    is_new_beneficiary = 0 if known_recipient else 1

    if simulated_hour is not None:
        hour_kst = int(simulated_hour) % 24
    else:
        hour_kst = (now.hour + 9) % 24
    is_night_hour = 1 if hour_kst in (0, 1, 2, 3, 4, 5) else 0

    return FeatureVector(
        amount_minor=amount_minor,
        amount_log=math.log1p(float(amount_minor)),
        tx_count_1m=tx_count_1m,
        tx_count_10m=tx_count_10m,
        amount_sum_10m=amount_sum_10m,
        amount_sum_10m_log=math.log1p(float(amount_sum_10m)),
        near_limit_count_10m=near_limit_count_10m,
        amount_zscore=amount_zscore,
        is_new_beneficiary=is_new_beneficiary,
        hour_kst=hour_kst,
        is_night_hour=is_night_hour,
        prior_tx_count=prior_tx_count,
        prior_mean_amount=mean,
    )
