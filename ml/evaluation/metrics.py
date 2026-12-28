"""극단적 클래스 불균형 금융 FDS 모델을 위한 공통 정량 평가 지표 모듈.

왜 Accuracy 대신 PR-AUC와 Recall@FPR=1%를 핵심 지표로 쓰나요?
- 사기 비율이 0.17%(ULB) ~ 0.30%(PaySim)인 환경에서는 모든 거래를 "정상"이라고만 찍어도
  정확도(Accuracy)가 99.7% 이상 나옵니다.
- 따라서 양성(사기) 탐지 정밀도와 재현율의 균형을 요약하는 PR-AUC(Average Precision)와,
  실무에서 고객 불편(오탐률)을 1% 이하로 묶어둘 때 사기를 몇 % 잡는가(Recall@FPR=1%)를 함께 봅니다.
- 임계치(threshold)는 반드시 검증셋(VAL)에서만 찾아 테스트셋(TEST)에 고정 적용해 평가 누수를 막습니다.
"""

from __future__ import annotations

import time
from typing import Any, Callable

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


def find_optimal_thresholds(
    y_val: np.ndarray,
    score_val: np.ndarray,
    *,
    cost_fn: float = 100.0,
    cost_fp: float = 5.0,
) -> dict[str, float]:
    """검증셋(VAL)에서 F1 최대화 임계치와 기대 금융 손실 최소화 임계치를 탐색합니다.

    비용 가정(기본값):
    - FN(사기 미탐): 건당 손실 100 (부정 송금 직접 피해)
    - FP(정상 오탐): 건당 손실 5   (추가 본인확인·심사 인력 비용 및 고객 이탈)
    실무 도메인에 맞춰 비율을 조정하면 보수적/공격적 운영 정책을 손쉽게 비교할 수 있습니다.
    """
    y = np.asarray(y_val, dtype=np.int8)
    s = np.asarray(score_val, dtype=np.float64)

    # 1) F1 최대화 임계치: 정밀도-재현율 곡선 위의 실제 변화점만 계산해 속도와 정확도를 확보합니다.
    precision, recall, pr_thresholds = precision_recall_curve(y, s)
    if len(pr_thresholds) == 0:
        return {"threshold_f1": 0.5, "threshold_cost": 0.5}

    p = precision[:-1]
    r = recall[:-1]
    denom = p + r
    f1 = np.where(denom > 0, 2.0 * p * r / denom, 0.0)
    best_f1_idx = int(np.argmax(f1))
    threshold_f1 = float(pr_thresholds[best_f1_idx])

    # 2) 비용 최소화 임계치: PR 곡선 후보와 분위수 후보를 섞어 균일하게 탐색합니다.
    total_pos = float(y.sum())
    total_neg = float(len(y) - total_pos)

    if len(pr_thresholds) > 2000:
        # 수십만 행 검증셋에서는 2,000개 후보로 샘플링해 연산 속도를 유지합니다.
        pick = np.linspace(0, len(pr_thresholds) - 1, 2000, dtype=int)
        cand_thresholds = np.unique(np.concatenate([pr_thresholds[pick], np.quantile(s, np.linspace(0.5, 0.9995, 300))]))
    else:
        cand_thresholds = np.unique(pr_thresholds)

    # 정렬된 스코어에 searchsorted를 사용하면 후보별 TP/FP/FN을 O(N log N)에 정확히 계산할 수 있습니다.
    order = np.argsort(s)
    s_sorted = s[order]
    y_sorted = y[order]
    pos_cum_from_right = np.cumsum(y_sorted[::-1])[::-1]

    best_cost = float("inf")
    threshold_cost = threshold_f1
    n = len(s_sorted)
    for thr in cand_thresholds:
        idx = int(np.searchsorted(s_sorted, thr, side="left"))
        pred_pos = n - idx
        tp = float(pos_cum_from_right[idx]) if idx < n else 0.0
        fp = pred_pos - tp
        fn = total_pos - tp
        cost = fn * cost_fn + fp * cost_fp
        if cost < best_cost and pred_pos <= total_pos + total_neg:
            best_cost = cost
            threshold_cost = float(thr)

    return {
        "threshold_f1": round(threshold_f1, 6),
        "threshold_cost": round(threshold_cost, 6),
    }


def _recall_at_fpr(y_true: np.ndarray, y_score: np.ndarray, max_fpr: float) -> tuple[float, float]:
    """허용 오탐률(FPR <= max_fpr) 안에서 달성 가능한 최대 재현율과 그때의 정밀도를 계산합니다."""
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    valid = np.where(fpr <= max_fpr)[0]
    if len(valid) == 0:
        return 0.0, 0.0
    best_idx = int(valid[np.argmax(tpr[valid])])
    recall_val = float(tpr[best_idx])
    thr = float(thresholds[best_idx])

    pred = (y_score >= thr).astype(np.int8)
    tp = float(np.sum((pred == 1) & (y_true == 1)))
    pred_pos = float(np.sum(pred == 1))
    prec_val = tp / pred_pos if pred_pos > 0 else 0.0
    return recall_val, prec_val


def compute_calibration_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    n_bins: int = 10,
) -> dict[str, float]:
    """확률 캘리브레이션 품질 지표(Brier Score, Expected Calibration Error)를 계산합니다."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    brier = float(np.mean((p - y) ** 2))

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(1, len(y))
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            avg_conf = float(np.mean(p[mask]))
            avg_acc = float(np.mean(y[mask]))
            ece += (cnt / n) * abs(avg_acc - avg_conf)

    return {
        "brier_score": round(brier, 6),
        "ece": round(float(ece), 6),
    }


def compute_classification_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    threshold_f1: float,
    threshold_cost: float,
    cost_fn: float = 100.0,
    cost_fp: float = 5.0,
) -> dict[str, Any]:
    """모든 후보 모델에 동일한 잣대를 적용하는 핵심 평가 지표를 계산합니다."""
    y = np.asarray(y_true, dtype=np.int8)
    s = np.asarray(y_score, dtype=np.float64)

    pr_auc = float(average_precision_score(y, s))
    roc_auc = float(roc_auc_score(y, s))
    recall_1pct, prec_1pct = _recall_at_fpr(y, s, 0.01)
    recall_0_5pct, _ = _recall_at_fpr(y, s, 0.005)
    cal = compute_calibration_metrics(y, s)

    # F1 임계치 기준 성능
    pred_f1 = (s >= threshold_f1).astype(np.int8)
    tn_f, fp_f, fn_f, tp_f = confusion_matrix(y, pred_f1, labels=[0, 1]).ravel()
    prec_f1 = float(tp_f / (tp_f + fp_f)) if (tp_f + fp_f) > 0 else 0.0
    rec_f1 = float(tp_f / (tp_f + fn_f)) if (tp_f + fn_f) > 0 else 0.0
    f1_val = float(2 * prec_f1 * rec_f1 / (prec_f1 + rec_f1)) if (prec_f1 + rec_f1) > 0 else 0.0

    # 비용 최소화 임계치 기준 기대 손실 (거래 1만 건당 환산)
    pred_cost = (s >= threshold_cost).astype(np.int8)
    tn_c, fp_c, fn_c, tp_c = confusion_matrix(y, pred_cost, labels=[0, 1]).ravel()
    expected_cost_10k = float((fn_c * cost_fn + fp_c * cost_fp) / len(y) * 10000.0)

    return {
        "pr_auc": round(pr_auc, 5),
        "roc_auc": round(roc_auc, 5),
        "brier_score": cal["brier_score"],
        "ece": cal["ece"],
        "recall_at_fpr_1pct": round(recall_1pct, 5),
        "precision_at_fpr_1pct": round(prec_1pct, 5),
        "recall_at_fpr_0_5pct": round(recall_0_5pct, 5),
        "threshold_f1": round(float(threshold_f1), 6),
        "f1_at_val_threshold": round(f1_val, 5),
        "precision_at_val_threshold": round(prec_f1, 5),
        "recall_at_val_threshold": round(rec_f1, 5),
        "threshold_cost": round(float(threshold_cost), 6),
        "expected_cost_per_10k_tx": round(expected_cost_10k, 2),
        "confusion_matrix_cost_opt": {
            "tn": int(tn_c),
            "fp": int(fp_c),
            "fn": int(fn_c),
            "tp": int(tp_c),
        },
    }


def benchmark_single_row_latency(
    predict_one_fn: Callable[[np.ndarray], Any],
    sample_rows: np.ndarray,
    *,
    n_iters: int = 400,
    warmup: int = 20,
) -> dict[str, float]:
    """실시간 단건 거래 추론 지연시간(p50/p95/p99 ms)을 측정합니다."""
    rows = np.asarray(sample_rows, dtype=np.float32)
    n_samples = len(rows)

    # JIT 초기화나 캐시 미스 영향을 빼기 위해 워밍업 호출을 먼저 수행합니다.
    for i in range(warmup):
        predict_one_fn(rows[i % n_samples : (i % n_samples) + 1])

    latencies_ms: list[float] = []
    for i in range(n_iters):
        x = rows[i % n_samples : (i % n_samples) + 1]
        t0 = time.perf_counter()
        predict_one_fn(x)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "p99_ms": round(float(np.percentile(arr, 99)), 4),
        "mean_ms": round(float(np.mean(arr)), 4),
    }
