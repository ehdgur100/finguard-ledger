"""PaySim 및 ULB Credit Card Fraud 정량 비교 EDA & 타겟 누수(Target Leakage) 감사 스크립트.

실행 예시:
    python -m ml.data.eda

산출물:
- docs/artifacts/phase1_eda_metrics.json : 실제 데이터에서 계산된 정량 지표 JSON
- docs/EDA-phase1-report.md              : 포트폴리오/리뷰용 한국어 EDA 리포트

핵심 점검 포인트:
1) PaySim은 사기 거래 후 잔액이 0으로 초기화되는 등 사후(post-tx) 컬럼 누수가 유명합니다.
   - 이를 말로만 설명하지 않고 단일 피처 ROC-AUC / PR-AUC 및 비율로 직접 수치화합니다.
2) 두 데이터셋 모두 시간순 60/20/20 분할 시 사기율 드리프트(Temporal Drift)가 발생하는지 확인합니다.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = REPO_ROOT / "data" / "raw"
DOCS_DIR = REPO_ROOT / "docs"
ARTIFACTS_DIR = DOCS_DIR / "artifacts"

PAYSIM_PATH = RAW_DATA_DIR / "paysim.parquet"
ULB_PATH = RAW_DATA_DIR / "ulb_creditcard.parquet"
METRICS_JSON_PATH = ARTIFACTS_DIR / "phase1_eda_metrics.json"
REPORT_MD_PATH = DOCS_DIR / "EDA-phase1-report.md"


def _compute_single_feature_auc(y_true: np.ndarray, values: np.ndarray) -> dict[str, float]:
    """단일 피처의 방향성(양/음 상관)을 고려한 ROC-AUC와 PR-AUC를 계산합니다.

    누수(Leakage) 검증 시 피처 값이 작을수록 사기인 경우(예: newbalanceOrig == 0)도
    공정하게 위험도를 비교하기 위해 -values 방향까지 함께 확인해 더 높은 점수를 기록합니다.
    """
    finite_mask = np.isfinite(values)
    y = y_true[finite_mask]
    v = values[finite_mask].astype(np.float64)

    roc_pos = float(roc_auc_score(y, v))
    roc_neg = float(roc_auc_score(y, -v))
    if roc_neg > roc_pos:
        best_dir = "lower_is_fraud"
        score = -v
        best_roc = roc_neg
    else:
        best_dir = "higher_is_fraud"
        score = v
        best_roc = roc_pos

    pr_auc = float(average_precision_score(y, score))
    return {
        "roc_auc": round(best_roc, 4),
        "pr_auc": round(pr_auc, 4),
        "direction": best_dir,
    }


def _find_non_overlapping_step_cutoffs(steps: pd.Series) -> tuple[int, int]:
    """동일 시간(step)이 여러 분할에 걸치지 않도록 60/20/20 목표에 맞는 step 경계를 찾습니다."""
    step_counts = steps.value_counts().sort_index()
    cum_ratio = step_counts.cumsum() / len(steps)
    train_end_step = int(cum_ratio[cum_ratio >= 0.60].index[0])
    val_end_step = int(cum_ratio[cum_ratio >= 0.80].index[0])
    return train_end_step, val_end_step


def analyze_paysim(path: Path) -> dict[str, Any]:
    """PaySim 전체 통계, 거래 유형별 사기율, 시간축 드리프트, 타겟 누수 감사를 수행합니다."""
    print("[EDA] PaySim 분석 중...")
    df = pd.read_parquet(path)
    total_rows = int(len(df))
    total_fraud = int(df["isFraud"].sum())
    size_mb = round(path.stat().st_size / (1024 * 1024), 2)
    null_counts = {k: int(v) for k, v in df.isna().sum().items()}

    # 1. 거래 유형별 분포: 사기가 TRANSFER와 CASH_OUT에서만 발생하는지 실측 확인
    type_stats: list[dict[str, Any]] = []
    for tx_type, grp in df.groupby("type", observed=True):
        cnt = int(len(grp))
        fraud = int(grp["isFraud"].sum())
        type_stats.append(
            {
                "type": str(tx_type),
                "rows": cnt,
                "share_pct": round(cnt * 100.0 / total_rows, 2),
                "fraud_count": fraud,
                "fraud_rate_pct": round(fraud * 100.0 / cnt, 4) if cnt else 0.0,
            }
        )
    type_stats.sort(key=lambda x: x["rows"], reverse=True)

    # 사기가 실제로 존재하는 TRANSFER / CASH_OUT 부분집합만 대상으로 이후 누수·시간축 분석 수행
    sub = df[df["type"].isin(["TRANSFER", "CASH_OUT"])].copy()
    sub_rows = int(len(sub))
    sub_fraud = int(sub["isFraud"].sum())

    # 2. 시간축(step) 비중첩 60/20/20 분할 통계 및 사기율 드리프트 점검
    train_end, val_end = _find_non_overlapping_step_cutoffs(sub["step"])
    splits_meta: dict[str, dict[str, Any]] = {}
    split_masks = {
        "train": sub["step"] <= train_end,
        "val": (sub["step"] > train_end) & (sub["step"] <= val_end),
        "test": sub["step"] > val_end,
    }
    for name, mask in split_masks.items():
        part = sub[mask]
        cnt = int(len(part))
        fraud = int(part["isFraud"].sum())
        splits_meta[name] = {
            "step_min": int(part["step"].min()),
            "step_max": int(part["step"].max()),
            "rows": cnt,
            "share_pct": round(cnt * 100.0 / sub_rows, 2),
            "fraud_count": fraud,
            "fraud_rate_pct": round(fraud * 100.0 / cnt, 4) if cnt else 0.0,
        }

    # 3. 타겟 누수(Target Leakage) 정량 감사
    y = sub["isFraud"].to_numpy(dtype=np.int8)
    fraud_mask = y == 1
    normal_mask = y == 0

    old_orig = sub["oldbalanceOrg"].to_numpy(dtype=np.float64)
    new_orig = sub["newbalanceOrig"].to_numpy(dtype=np.float64)
    old_dest = sub["oldbalanceDest"].to_numpy(dtype=np.float64)
    new_dest = sub["newbalanceDest"].to_numpy(dtype=np.float64)
    amount = sub["amount"].to_numpy(dtype=np.float64)
    step = sub["step"].to_numpy(dtype=np.float64)

    # (a) 송금 전 잔액이 있었는데 거래 후 잔액이 정확히 0원이 된 비율
    orig_zero_after = (old_orig > 0) & (new_orig == 0)
    # (b) 거래 전 잔액과 요청 금액이 거의 동일한 전액 인출 요청(사전 상태 시뮬레이터 아티팩트)
    exact_drain = (old_orig > 0) & (np.abs(old_orig - amount) < 1e-2)
    # (c) 회계 등식 불일치(errorBalanceOrig): 사후 잔액(newbalanceOrig)이 들어가므로 대표적 누수 지표
    err_bal_orig = (old_orig - amount) - new_orig
    err_bal_orig_flag = np.abs(err_bal_orig) > 1e-2
    # (d) 수취 계좌 거래 전후 잔액이 모두 0원(금액 > 0) — 사후 잔액 포함 누수 지표
    dest_zero_after = (old_dest == 0) & (new_dest == 0) & (amount > 0)

    def _pair_rate(cond: np.ndarray) -> dict[str, float]:
        return {
            "fraud_pct": round(float(cond[fraud_mask].mean() * 100.0), 2),
            "normal_pct": round(float(cond[normal_mask].mean() * 100.0), 2),
        }

    # (e) 사후 누수 컬럼 vs 순수 사전(pre-tx) 컬럼의 단일 피처 변별력 비교
    # 277만 행 전체에서 정확히 계산하되, PR-AUC/ROC-AUC는 빠르게 벡터 연산됩니다.
    amount_to_orig_ratio = np.clip(amount / (old_orig + 1.0), 0.0, 10.0)
    hour_of_day = step % 24.0

    single_feature_auc = {
        "newbalanceOrig_post_tx_LEAK": _compute_single_feature_auc(y, new_orig),
        "abs_errorBalanceOrig_post_tx_LEAK": _compute_single_feature_auc(y, np.abs(err_bal_orig)),
        "exact_drain_request_artifact_PRE_TX": _compute_single_feature_auc(y, exact_drain.astype(np.float64)),
        "amount_PRE_TX": _compute_single_feature_auc(y, amount),
        "oldbalanceOrg_PRE_TX": _compute_single_feature_auc(y, old_orig),
        "amount_to_orig_bal_ratio_PRE_TX": _compute_single_feature_auc(y, amount_to_orig_ratio),
        "hour_of_day_PRE_TX": _compute_single_feature_auc(y, hour_of_day),
    }

    # 금액 분포 요약 (사기 vs 정상)
    amount_summary = {
        "fraud_median": round(float(np.median(amount[fraud_mask])), 2),
        "fraud_mean": round(float(np.mean(amount[fraud_mask])), 2),
        "fraud_p95": round(float(np.percentile(amount[fraud_mask], 95)), 2),
        "normal_median": round(float(np.median(amount[normal_mask])), 2),
        "normal_mean": round(float(np.mean(amount[normal_mask])), 2),
        "normal_p95": round(float(np.percentile(amount[normal_mask], 95)), 2),
    }

    return {
        "dataset": "PaySim (Synthetic Mobile Money)",
        "parquet_size_mb": size_mb,
        "total_rows": total_rows,
        "columns": list(df.columns),
        "column_count": int(len(df.columns)),
        "null_total": int(sum(null_counts.values())),
        "null_counts": null_counts,
        "step_min": int(df["step"].min()),
        "step_max": int(df["step"].max()),
        "step_span_days": round(float(df["step"].max() - df["step"].min()) / 24.0, 1),
        "unique_orig_accounts": int(df["nameOrig"].nunique()),
        "unique_dest_accounts": int(df["nameDest"].nunique()),
        "total_fraud_count": total_fraud,
        "total_fraud_rate_pct": round(total_fraud * 100.0 / total_rows, 4),
        "total_imbalance_ratio": f"1 : {int(round((total_rows - total_fraud) / max(1, total_fraud)))}",
        "type_breakdown": type_stats,
        "transfer_cashout_subset": {
            "rows": sub_rows,
            "share_of_total_pct": round(sub_rows * 100.0 / total_rows, 2),
            "fraud_count": sub_fraud,
            "fraud_rate_pct": round(sub_fraud * 100.0 / sub_rows, 4),
            "imbalance_ratio": f"1 : {int(round((sub_rows - sub_fraud) / max(1, sub_fraud)))}",
            "amount_summary": amount_summary,
            "temporal_splits_60_20_20": splits_meta,
            "leakage_audit": {
                "orig_zero_after_tx_post": _pair_rate(orig_zero_after),
                "exact_drain_request_pre_tx_artifact": _pair_rate(exact_drain),
                "error_balance_orig_mismatch_post": _pair_rate(err_bal_orig_flag),
                "dest_zero_before_and_after_post": _pair_rate(dest_zero_after),
                "is_flagged_fraud_count": int(sub["isFlaggedFraud"].sum()),
                "is_flagged_fraud_recall_pct": round(
                    float(sub.loc[fraud_mask, "isFlaggedFraud"].sum() * 100.0 / max(1, sub_fraud)), 2
                ),
                "single_feature_auc": single_feature_auc,
            },
        },
    }


def analyze_ulb(path: Path) -> dict[str, Any]:
    """ULB Credit Card Fraud 기본 규모, 시간축 드리프트, 금액 및 PCA 상관 피처를 분석합니다."""
    print("[EDA] ULB Credit Card Fraud 분석 중...")
    df = pd.read_parquet(path).sort_values("Time", kind="mergesort").reset_index(drop=True)
    total_rows = int(len(df))
    total_fraud = int(df["Class"].sum())
    size_mb = round(path.stat().st_size / (1024 * 1024), 2)
    null_total = int(df.isna().sum().sum())

    # 시간순 60/20/20 분할 통계
    n_train = int(total_rows * 0.60)
    n_val = int(total_rows * 0.80)
    split_frames = {
        "train": df.iloc[:n_train],
        "val": df.iloc[n_train:n_val],
        "test": df.iloc[n_val:],
    }
    splits_meta: dict[str, dict[str, Any]] = {}
    for name, part in split_frames.items():
        cnt = int(len(part))
        fraud = int(part["Class"].sum())
        splits_meta[name] = {
            "time_min_hr": round(float(part["Time"].min()) / 3600.0, 2),
            "time_max_hr": round(float(part["Time"].max()) / 3600.0, 2),
            "rows": cnt,
            "share_pct": round(cnt * 100.0 / total_rows, 2),
            "fraud_count": fraud,
            "fraud_rate_pct": round(fraud * 100.0 / cnt, 4) if cnt else 0.0,
        }

    # 금액 분포 (사기 vs 정상)
    y = df["Class"].to_numpy(dtype=np.int8)
    fraud_mask = y == 1
    normal_mask = y == 0
    amount = df["Amount"].to_numpy(dtype=np.float64)
    amount_summary = {
        "fraud_median": round(float(np.median(amount[fraud_mask])), 2),
        "fraud_mean": round(float(np.mean(amount[fraud_mask])), 2),
        "fraud_p95": round(float(np.percentile(amount[fraud_mask], 95)), 2),
        "normal_median": round(float(np.median(amount[normal_mask])), 2),
        "normal_mean": round(float(np.mean(amount[normal_mask])), 2),
        "normal_p95": round(float(np.percentile(amount[normal_mask], 95)), 2),
    }

    # 시간대별(0~23시) 사기 건수 및 사기율 상위 시간대
    hours = ((df["Time"] // 3600) % 24).astype(int)
    hour_stats = (
        pd.DataFrame({"hour": hours, "Class": df["Class"]})
        .groupby("hour")["Class"]
        .agg(rows="count", fraud="sum")
    )
    hour_stats["fraud_rate_pct"] = hour_stats["fraud"] * 100.0 / hour_stats["rows"]
    top_risk_hours = [
        {
            "hour": int(idx),
            "rows": int(row["rows"]),
            "fraud_count": int(row["fraud"]),
            "fraud_rate_pct": round(float(row["fraud_rate_pct"]), 4),
        }
        for idx, row in hour_stats.sort_values("fraud_rate_pct", ascending=False).head(5).iterrows()
    ]

    # Point-biserial 상관계수(|r|) 기준 상위 5개 V* PCA 피처 추출
    v_cols = [c for c in df.columns if c.startswith("V")]
    corrs = []
    for col in v_cols:
        r = float(np.corrcoef(df[col].to_numpy(dtype=np.float64), y)[0, 1])
        corrs.append({"feature": col, "corr": round(r, 4), "abs_corr": round(abs(r), 4)})
    corrs.sort(key=lambda x: x["abs_corr"], reverse=True)

    return {
        "dataset": "ULB Credit Card Fraud (OpenML 1597)",
        "parquet_size_mb": size_mb,
        "total_rows": total_rows,
        "columns": list(df.columns),
        "column_count": int(len(df.columns)),
        "null_total": null_total,
        "time_span_hours": round(float(df["Time"].max() - df["Time"].min()) / 3600.0, 2),
        "total_fraud_count": total_fraud,
        "total_fraud_rate_pct": round(total_fraud * 100.0 / total_rows, 4),
        "total_imbalance_ratio": f"1 : {int(round((total_rows - total_fraud) / max(1, total_fraud)))}",
        "amount_summary": amount_summary,
        "temporal_splits_60_20_20": splits_meta,
        "top_risk_hours": top_risk_hours,
        "top_5_pca_features": corrs[:5],
    }


def render_markdown_report(metrics: dict[str, Any]) -> str:
    """실측 EDA JSON 결과를 바탕으로 사람이 읽기 쉬운 한국어 Markdown 리포트를 생성합니다."""
    ps = metrics["paysim"]
    ps_sub = ps["transfer_cashout_subset"]
    leak = ps_sub["leakage_audit"]
    ulb = metrics["ulb"]

    type_rows = "\n".join(
        f"| `{t['type']}` | {t['rows']:,} | {t['share_pct']:.2f}% | {t['fraud_count']:,} | {t['fraud_rate_pct']:.4f}% |"
        for t in ps["type_breakdown"]
    )
    ps_split_rows = "\n".join(
        f"| {k.upper()} | {v['step_min']} ~ {v['step_max']} | {v['rows']:,} ({v['share_pct']:.1f}%) | {v['fraud_count']:,} | {v['fraud_rate_pct']:.4f}% |"
        for k, v in ps_sub["temporal_splits_60_20_20"].items()
    )
    ulb_split_rows = "\n".join(
        f"| {k.upper()} | {v['time_min_hr']:.2f}h ~ {v['time_max_hr']:.2f}h | {v['rows']:,} ({v['share_pct']:.1f}%) | {v['fraud_count']:,} | {v['fraud_rate_pct']:.4f}% |"
        for k, v in ulb["temporal_splits_60_20_20"].items()
    )
    auc_rows = "\n".join(
        f"| `{name}` | {info['roc_auc']:.4f} | {info['pr_auc']:.4f} | `{info['direction']}` |"
        for name, info in leak["single_feature_auc"].items()
    )
    pca_rows = "\n".join(
        f"| `{item['feature']}` | {item['corr']:+.4f} |"
        for item in ulb["top_5_pca_features"]
    )
    ulb_hour_rows = "\n".join(
        f"| {h['hour']:02d}시 | {h['rows']:,} | {h['fraud_count']:,} | {h['fraud_rate_pct']:.4f}% |"
        for h in ulb["top_risk_hours"]
    )

    return f"""# Phase 1 EDA 리포트: 공개 금융 이상거래 데이터셋 비교 및 누수 감사

본 문서는 `ml/data/eda.py` 실행 결과(`docs/artifacts/phase1_eda_metrics.json`)에서 자동 생성된 실측 분석 리포트입니다.

---

## 1. 두 데이터셋 규모 및 기본 품질 비교

| 항목 | 기존 v1 가상 데이터 | PaySim (전체) | PaySim (`TRANSFER`+`CASH_OUT`) | ULB Credit Card Fraud |
| :--- | :---: | :---: | :---: | :---: |
| 성격 | 단순 랜덤 생성 | 모바일 계좌 송금 시뮬레이터 | 계좌 송금·현금인출 필터링 | 실제 유럽 카드 거래(PCA 익명화) |
| 행 수 | 800 | {ps['total_rows']:,} | {ps_sub['rows']:,} | {ulb['total_rows']:,} |
| 컬럼 수 | 7 (피처) | {ps['column_count']} | {ps['column_count']} | {ulb['column_count']} |
| Parquet 용량 | - | {ps['parquet_size_mb']} MB | - | {ulb['parquet_size_mb']} MB |
| 결측치 | 0 | {ps['null_total']} | 0 | {ulb['null_total']} |
| 기간 | 없음 | 약 {ps['step_span_days']}일 (`step` {ps['step_min']}~{ps['step_max']}) | 약 {ps['step_span_days']}일 | 약 {ulb['time_span_hours']}시간 (~2일) |
| 사기 건수 | 가상 | {ps['total_fraud_count']:,} | {ps_sub['fraud_count']:,} | {ulb['total_fraud_count']:,} |
| 사기율 | - | {ps['total_fraud_rate_pct']:.4f}% | {ps_sub['fraud_rate_pct']:.4f}% | {ulb['total_fraud_rate_pct']:.4f}% |
| 불균형 비율 | - | {ps['total_imbalance_ratio']} | {ps_sub['imbalance_ratio']} | {ulb['total_imbalance_ratio']} |

---

## 2. PaySim 거래 유형별 분포

| 거래 유형 | 건수 | 전체 비중 | 사기 건수 | 유형 내 사기율 |
| :--- | ---: | ---: | ---: | ---: |
{type_rows}

- 전체 사기 **{ps['total_fraud_count']:,}건 중 100%**가 `TRANSFER`(계좌이체)와 `CASH_OUT`(현금인출)에서만 발생합니다.
- 따라서 나머지 3개 유형(`PAYMENT`, `CASH_IN`, `DEBIT`)은 사기 판정 학습 시 불필요한 노이즈가 되며, 모델 학습/평가는 `TRANSFER + CASH_OUT`(**{ps_sub['rows']:,}건**)을 대상으로 진행합니다.
- 고유 송금 계좌 수: **{ps['unique_orig_accounts']:,}개**, 고유 수취 계좌 수: **{ps['unique_dest_accounts']:,}개**.

---

## 3. PaySim 타겟 누수(Target Leakage) 정량 감사 — 핵심 발견

많은 공개 예제들이 PaySim의 사후 잔액(`newbalanceOrig`, `newbalanceDest`)을 그대로 모델에 넣어 **ROC-AUC 0.999** 같은 허수 성능을 보고합니다. 하지만 실제 송금 승인 시점에는 **아직 출금이 실행되기 전이므로 사후 잔액을 알 수 없습니다.**

실제 데이터에서 측정한 누수/아티팩트 지표는 아래와 같습니다.

| 점검 조건 | 사기 거래 비중 | 정상 거래 비중 | 성격 |
| :--- | :---: | :---: | :--- |
| `oldbalanceOrg > 0` 이고 **`newbalanceOrig == 0`** | **{leak['orig_zero_after_tx_post']['fraud_pct']:.2f}%** | {leak['orig_zero_after_tx_post']['normal_pct']:.2f}% | **사후 누수 (제거 필수)** |
| `oldbalanceOrg > 0` 이고 **`|oldbalanceOrg - amount| < 0.01`** | **{leak['exact_drain_request_pre_tx_artifact']['fraud_pct']:.2f}%** | {leak['exact_drain_request_pre_tx_artifact']['normal_pct']:.2f}% | **사전 시뮬레이터 아티팩트 (분리 실험 필수)** |
| `|(oldbalanceOrg - amount) - newbalanceOrig| > 0.01` | {leak['error_balance_orig_mismatch_post']['fraud_pct']:.2f}% | {leak['error_balance_orig_mismatch_post']['normal_pct']:.2f}% | **사후 누수 (제거 필수)** |
| `oldbalanceDest == 0` & `newbalanceDest == 0` & `amount > 0` | {leak['dest_zero_before_and_after_post']['fraud_pct']:.2f}% | {leak['dest_zero_before_and_after_post']['normal_pct']:.2f}% | **사후 누수 (제거 필수)** |

- 원본의 기본 룰 플래그(`isFlaggedFraud`) 탐지 실적: **{leak['is_flagged_fraud_count']}건** (실제 사기 재현율 **{leak['is_flagged_fraud_recall_pct']:.2f}%** — 사실상 거의 탐지 못함).

### 단일 피처 ROC-AUC / PR-AUC 비교 (누수 vs 순수 사전 피처)

| 피처명 | ROC-AUC | PR-AUC | 방향 |
| :--- | :---: | :---: | :--- |
{auc_rows}

> **해석 포인트**: `newbalanceOrig`나 `errorBalanceOrig` 같은 사후 컬럼은 거래 결과가 반영된 뒤의 값이라 제거하지 않으면 모델이 사실상 "정답지"를 보고 예측하게 됩니다. 반대로 사전 상태인 `exact_drain_request`("전액 털기 요청") 역시 PaySim 시뮬레이터 특유의 강한 신호이므로, Phase 2에서는 **`strict_pre_tx_features`(사전 잔액 포함)**와 **`no_drain_artifact_features`(전액 인출 신호까지 제거한 보수적 버전)** 두 세트를 모두 비교(Ablation)합니다.

---

## 4. 시간순 분할(60 / 20 / 20) 및 사기율 드리프트(Temporal Drift)

무작위 셔플 분할은 미래 패턴이 학습 데이터에 섞이므로, **엄격한 시간순 분할**을 적용했습니다.

### PaySim (`TRANSFER + CASH_OUT`, 동일 `step` 비중첩 경계)
| 분할 | `step` 범위 (시간) | 건수 (비중) | 사기 건수 | 사기율 |
| :--- | :---: | ---: | ---: | ---: |
{ps_split_rows}

### ULB Credit Card Fraud (`Time` 오름차순)
| 분할 | 시간 범위 | 건수 (비중) | 사기 건수 | 사기율 |
| :--- | :---: | ---: | ---: | ---: |
{ulb_split_rows}

---

## 5. 금액 분포 & ULB 주요 특징

### 거래 금액 요약 (사기 vs 정상)
- **PaySim (`TRANSFER+CASH_OUT`)**:
  - 사기 중앙값 `{ps_sub['amount_summary']['fraud_median']:,.2f}` / 평균 `{ps_sub['amount_summary']['fraud_mean']:,.2f}` / 상위 95% `{ps_sub['amount_summary']['fraud_p95']:,.2f}`
  - 정상 중앙값 `{ps_sub['amount_summary']['normal_median']:,.2f}` / 평균 `{ps_sub['amount_summary']['normal_mean']:,.2f}` / 상위 95% `{ps_sub['amount_summary']['normal_p95']:,.2f}`
- **ULB Credit Card**:
  - 사기 중앙값 `{ulb['amount_summary']['fraud_median']:,.2f}` / 평균 `{ulb['amount_summary']['fraud_mean']:,.2f}` / 상위 95% `{ulb['amount_summary']['fraud_p95']:,.2f}`
  - 정상 중앙값 `{ulb['amount_summary']['normal_median']:,.2f}` / 평균 `{ulb['amount_summary']['normal_mean']:,.2f}` / 상위 95% `{ulb['amount_summary']['normal_p95']:,.2f}`

### ULB `Class`와 상관관계가 가장 높은 PCA 피처 Top 5
| 피처 | 상관계수 (`r`) |
| :--- | :---: |
{pca_rows}

### ULB 사기율 상위 5개 시간대
| 시간대 | 거래 건수 | 사기 건수 | 사기율 |
| :--- | ---: | ---: | ---: |
{ulb_hour_rows}

---

## 6. 결론 요약
1. **PaySim**은 계좌 ID(`nameOrig`, `nameDest`)와 거래 전 잔액, 송금·출금 유형이 있어 우리 `FinGuard Ledger`(복식부기 원장) 도메인과 구조적으로 가장 잘 맞습니다. 다만 **사후 누수 컬럼을 완벽히 차단**하고, **전액 인출 시뮬레이터 아티팩트까지 Ablation으로 검증**해야 합니다.
2. **ULB Credit Card Fraud**는 실제 유럽 카드 거래이며 0.17% 수준의 진짜 극단 불균형을 지녔지만, PCA 익명화(`V1..V28`) 때문에 계좌 기반 피처·SHAP 도메인 해석에 한계가 있습니다.
3. 따라서 **Dual-Track 전략** (Primary: PaySim 누수 차단 버전 / Secondary: ULB 실제 카드사기 일반화 검증)을 추천하며, 상세 결정 근거는 [`docs/ADR-001-dataset-selection.md`](./ADR-001-dataset-selection.md)에 기록합니다.
"""


def main() -> None:
    if not PAYSIM_PATH.exists() or not ULB_PATH.exists():
        raise FileNotFoundError(
            "원본 Parquet 파일이 없습니다. 먼저 `python -m ml.data.download`를 실행해 주세요."
        )

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    metrics = {
        "paysim": analyze_paysim(PAYSIM_PATH),
        "ulb": analyze_ulb(ULB_PATH),
    }

    METRICS_JSON_PATH.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    REPORT_MD_PATH.write_text(render_markdown_report(metrics), encoding="utf-8")

    print(f"[완료] 정량 지표 JSON 저장: {METRICS_JSON_PATH}")
    print(f"[완료] EDA 리포트 저장: {REPORT_MD_PATH}")


if __name__ == "__main__":
    main()
