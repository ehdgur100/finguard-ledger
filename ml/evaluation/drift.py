"""Population Stability Index(PSI) 기반 데이터·예측 점수 드리프트 감시 모듈.

실무 해석 기준(금융권 표준):
- PSI < 0.10      : 안정 (학습 분포와 운영 분포가 유사함)
- 0.10 <= PSI < 0.25 : 주의 (분포 변화 감지, 모니터링 강화 필요)
- PSI >= 0.25     : 드리프트 경보 (재학습 및 임계치 재보정 권장)
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def classify_psi_status(psi: float) -> str:
    """PSI 수치를 한국어 운영 상태로 변환합니다."""
    if psi < 0.10:
        return "안정"
    if psi < 0.25:
        return "주의"
    return "드리프트 경보"


def compute_psi(expected: np.ndarray, actual: np.ndarray, *, bins: int = 10, eps: float = 1e-6) -> float:
    """학습 분포(expected)의 분위수 경계를 기준으로 실제 분포(actual)의 PSI를 계산합니다."""
    exp = np.asarray(expected, dtype=np.float64)
    act = np.asarray(actual, dtype=np.float64)
    exp = exp[np.isfinite(exp)]
    act = act[np.isfinite(act)]
    if len(exp) == 0 or len(act) == 0:
        return 0.0

    # 이진 피처나 고유값이 적은 피처는 중복 분위수 경계가 생기므로 unique로 정리합니다.
    edges = np.unique(np.quantile(exp, np.linspace(0.0, 1.0, bins + 1)))
    if len(edges) < 2:
        return 0.0

    # 범위를 벗어난 극단값이 누락되지 않도록 양 끝 경계를 무한대로 확장합니다.
    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(exp, bins=edges)
    act_counts, _ = np.histogram(act, bins=edges)

    exp_pct = np.clip(exp_counts / max(1, exp_counts.sum()), eps, 1.0)
    act_pct = np.clip(act_counts / max(1, act_counts.sum()), eps, 1.0)
    psi = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return round(max(0.0, psi), 5)


def audit_dataset_drift(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    *,
    train_scores: np.ndarray | None = None,
    test_scores: np.ndarray | None = None,
    bins: int = 10,
) -> dict[str, Any]:
    """Train 대비 Test의 피처별·예측점수별 PSI를 계산해 드리프트 요약 리포트를 반환합니다."""
    feature_psi: list[dict[str, Any]] = []
    for col in feature_cols:
        val = compute_psi(
            train_df[col].to_numpy(dtype=np.float64),
            test_df[col].to_numpy(dtype=np.float64),
            bins=bins,
        )
        feature_psi.append(
            {
                "feature": col,
                "psi": val,
                "status": classify_psi_status(val),
            }
        )
    feature_psi.sort(key=lambda x: x["psi"], reverse=True)

    alert_count = sum(1 for item in feature_psi if item["psi"] >= 0.25)
    warn_count = sum(1 for item in feature_psi if 0.10 <= item["psi"] < 0.25)

    result: dict[str, Any] = {
        "feature_count": len(feature_psi),
        "alert_feature_count": alert_count,
        "warning_feature_count": warn_count,
        "top_drifted_features": feature_psi[:8],
        "all_feature_psi": feature_psi,
    }
    if train_scores is not None and test_scores is not None:
        score_psi = compute_psi(train_scores, test_scores, bins=bins)
        result["prediction_score_psi"] = {
            "psi": score_psi,
            "status": classify_psi_status(score_psi),
        }
    return result
