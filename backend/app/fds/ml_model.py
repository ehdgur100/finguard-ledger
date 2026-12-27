"""IsolationForest unsupervised anomaly detector for transfer feature vectors."""

from __future__ import annotations

import math
import threading
from datetime import UTC, datetime
from typing import Any

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from app.fds.features import FEATURE_NAMES, FeatureVector


def generate_normal_baseline(n: int = 800, seed: int = 42) -> np.ndarray:
    """Generate realistic normal Korean retail transfer feature vectors."""
    rng = np.random.default_rng(seed)

    # Normal amounts cluster around 50k–450k KRW (log-normal)
    amounts = np.clip(rng.lognormal(mean=11.9, sigma=0.75, size=n), 10_000, 1_500_000)
    amount_logs = np.log1p(amounts)

    tx_count_1m = rng.choice([0, 1], size=n, p=[0.88, 0.12]).astype(float)
    tx_count_10m = np.clip(tx_count_1m + rng.poisson(0.6, size=n), 0, 3).astype(float)

    extra_sum = tx_count_10m * np.clip(rng.lognormal(mean=11.7, sigma=0.65, size=n), 10_000, 900_000)
    amount_sum_10m_log = np.log1p(extra_sum)

    amount_zscore = np.clip(rng.normal(loc=0.1, scale=0.85, size=n), -2.0, 2.6)
    is_new_beneficiary = rng.choice([0.0, 1.0], size=n, p=[0.78, 0.22])
    is_night_hour = rng.choice([0.0, 1.0], size=n, p=[0.90, 0.10])

    return np.column_stack(
        [
            amount_logs,
            tx_count_1m,
            tx_count_10m,
            amount_sum_10m_log,
            amount_zscore,
            is_new_beneficiary,
            is_night_hour,
        ]
    )


class FdsAnomalyModel:
    """Thread-safe IsolationForest wrapper returning calibrated 0..100 anomaly scores."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._scaler = StandardScaler()
        self._model = IsolationForest(
            n_estimators=120,
            contamination=0.04,
            random_state=42,
        )
        self._normal_p50: float = 0.08
        self._normal_p05: float = -0.02
        self._outlier_floor: float = -0.18
        self._trained_at: str | None = None
        self._sample_count: int = 0
        self.train()

    def train(self, extra_rows: list[list[float]] | None = None) -> dict[str, Any]:
        """Fit scaler and IsolationForest on synthetic normal baseline plus optional normal DB rows."""
        base = generate_normal_baseline(n=800, seed=42)
        if extra_rows:
            extra_arr = np.asarray(extra_rows, dtype=float)
            if extra_arr.ndim == 2 and extra_arr.shape[1] == len(FEATURE_NAMES):
                data = np.vstack([base, extra_arr])
            else:
                data = base
        else:
            data = base

        scaler = StandardScaler()
        scaled = scaler.fit_transform(data)
        model = IsolationForest(
            n_estimators=120,
            contamination=0.04,
            random_state=42,
        )
        model.fit(scaled)

        # Calibrate decision_function scores so typical inliers map to ~0..25 and severe outliers to ~70..100
        train_scores = model.decision_function(scaled)
        p50 = float(np.percentile(train_scores, 50))
        p05 = float(np.percentile(train_scores, 5))
        outlier_floor = min(p05 - 0.14, -0.16)

        with self._lock:
            self._scaler = scaler
            self._model = model
            self._normal_p50 = p50
            self._normal_p05 = p05
            self._outlier_floor = outlier_floor
            self._trained_at = datetime.now(UTC).isoformat()
            self._sample_count = int(data.shape[0])

        return self.metadata()

    def score(self, features: FeatureVector) -> int:
        """Compute anomaly score in [0, 100]; higher means more anomalous."""
        row = np.asarray([features.to_model_row()], dtype=float)
        with self._lock:
            scaled = self._scaler.transform(row)
            raw = float(self._model.decision_function(scaled)[0])
            p50 = self._normal_p50
            floor = self._outlier_floor

        # Linearly map raw decision score from [p50 .. floor] -> [5 .. 100]
        if math.isclose(p50, floor):
            return 50
        normalized = (p50 - raw) / (p50 - floor)
        # Mild boost for extreme z-score / amount outside training manifold
        scaled_score = 5.0 + 95.0 * max(0.0, min(1.0, normalized))
        return int(round(max(0.0, min(100.0, scaled_score))))

    def metadata(self) -> dict[str, Any]:
        """Return model metadata for dashboard transparency."""
        with self._lock:
            return {
                "algorithm": "IsolationForest (scikit-learn)",
                "features": FEATURE_NAMES,
                "n_estimators": 120,
                "contamination": 0.04,
                "sample_count": self._sample_count,
                "trained_at": self._trained_at,
            }
