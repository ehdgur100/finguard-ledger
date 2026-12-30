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
    """학습 분포(expected) 기준으로 실제 분포(actual)의 PSI를 계산합니다.

    이진·저카디널리티 입력은 값별 빈도로 집계하고, 결측값과 신규값은 별도 버킷으로 분리합니다.
    """
    exp = np.asarray(expected, dtype=np.float64)
    act = np.asarray(actual, dtype=np.float64)
    if len(exp) == 0 or len(act) == 0:
        return 0.0

    exp_fin = exp[np.isfinite(exp)]
    act_fin = act[np.isfinite(act)]
    exp_miss = int(len(exp) - len(exp_fin))
    act_miss = int(len(act) - len(act_fin))

    uniq_exp = np.unique(exp_fin) if len(exp_fin) > 0 else np.array([], dtype=np.float64)
    if len(uniq_exp) == 0 and exp_miss == 0:
        return 0.0

    if len(uniq_exp) <= bins:
        exp_counts_list: list[int] = []
        act_counts_list: list[int] = []
        for val in uniq_exp:
            exp_counts_list.append(int(np.sum(exp_fin == val)))
            act_counts_list.append(int(np.sum(act_fin == val)))
        unseen_act = int(np.sum(~np.isin(act_fin, uniq_exp))) if len(act_fin) > 0 else 0
        if unseen_act > 0:
            exp_counts_list.append(0)
            act_counts_list.append(unseen_act)
        if exp_miss > 0 or act_miss > 0:
            exp_counts_list.append(exp_miss)
            act_counts_list.append(act_miss)
        if len(exp_counts_list) < 2:
            return 0.0
        exp_counts = np.asarray(exp_counts_list, dtype=np.float64)
        act_counts = np.asarray(act_counts_list, dtype=np.float64)
    else:
        edges = np.unique(np.quantile(exp_fin, np.linspace(0.0, 1.0, bins + 1)))
        if len(edges) < 3:
            lo = float(np.min(exp_fin))
            hi = float(np.max(exp_fin))
            if hi <= lo:
                return 0.0
            edges = np.linspace(lo, hi, bins + 1)
        edges[0] = -np.inf
        edges[-1] = np.inf
        ec, _ = np.histogram(exp_fin, bins=edges)
        ac, _ = np.histogram(act_fin, bins=edges)
        exp_counts = ec.astype(np.float64)
        act_counts = ac.astype(np.float64)
        if exp_miss > 0 or act_miss > 0:
            exp_counts = np.append(exp_counts, float(exp_miss))
            act_counts = np.append(act_counts, float(act_miss))

    exp_pct = np.clip(exp_counts / max(1.0, float(len(exp))), eps, 1.0)
    act_pct = np.clip(act_counts / max(1.0, float(len(act))), eps, 1.0)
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
