"""누수 차단(Leak-Free) 시간순 분할 및 Parquet 피처 엔지니어링 파이프라인.

실행 예시:
    python -m ml.features.pipeline

핵심 설계 원칙:
1) 사후 정보(Post-Transaction Leakage) 완벽 제거
   - PaySim의 `newbalanceOrig`, `newbalanceDest`, `isFlaggedFraud`, `isFraud`는
     절대 피처 컬럼으로 사용할 수 없도록 상수 목록으로 금지하고 assert로 검증합니다.
2) 엄격한 시간순 분할(Chronological Split)
   - 무작위 셔플 분할 시 미래 사기 패턴이 학습에 섞이므로 금지합니다.
   - PaySim은 동일 `step`(시간)이 서로 다른 분할에 겹치지 않도록 정수 step 경계로 나눕니다.
3) 학습(Train) 기준 통계량만 사용 (Fit on Train Only)
   - 거래 유형별 중앙값(`amount_vs_train_type_median`), ULB 금액 Z-score 평균/표준편차는
     반드시 Train 분할에서만 계산해 Val/Test에 동일하게 적용합니다.
4) 인과적(Causal) 누적 행동 피처
   - 수취/송금 계좌 과거 거래 횟수 및 누적 입금액은 시간순 정렬 후
     현재 행을 제외한 과거 행만 누적(`shift` / `cumcount`)해 미래 정보가 절대 섞이지 않습니다.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = REPO_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = REPO_ROOT / "data" / "processed"

PAYSIM_RAW_PATH = RAW_DATA_DIR / "paysim.parquet"
ULB_RAW_PATH = RAW_DATA_DIR / "ulb_creditcard.parquet"

PAYSIM_OUT_DIR = PROCESSED_DATA_DIR / "paysim"
ULB_OUT_DIR = PROCESSED_DATA_DIR / "ulb"

# PaySim에서 절대 피처로 들어가면 안 되는 사후 컬럼 및 타겟 컬럼
FORBIDDEN_PAYSIM_COLUMNS = frozenset(
    {"newbalanceOrig", "newbalanceDest", "isFlaggedFraud", "isFraud"}
)

# Phase 2 비교 실험(Ablation)용 두 가지 피처 세트:
# - strict_pre_tx_features: 송금 승인 직전에 알 수 있는 모든 사전 피처(전액 인출 여부 포함)
# - no_drain_artifact_features: PaySim 시뮬레이터 특유의 "전액 인출 패턴"까지 제거한 보수적 버전
PAYSIM_STRICT_PRE_TX_FEATURES = [
    "type_is_transfer",
    "amount",
    "amount_log1p",
    "hour_of_day",
    "is_night_hour",
    "day_of_month",
    "hour_sin",
    "hour_cos",
    "oldbalanceOrg_log1p",
    "orig_bal_is_zero",
    "amount_to_orig_bal_ratio",
    "orig_bal_minus_amount_ratio",
    "oldbalanceDest_log1p",
    "dest_bal_is_zero",
    "exact_drain_request",
    "orig_prior_tx_count",
    "dest_prior_tx_count",
    "dest_prior_amount_sum_log1p",
    "dest_prior_mean_amount_log1p",
    "amount_vs_train_type_median",
]

PAYSIM_NO_DRAIN_ARTIFACT_FEATURES = [
    col
    for col in PAYSIM_STRICT_PRE_TX_FEATURES
    if col not in ("exact_drain_request", "orig_bal_minus_amount_ratio")
]


def _find_step_cutoffs(steps: pd.Series) -> tuple[int, int]:
    """행 수 기준 약 60% / 20% / 20%에 가까우면서 step이 겹치지 않는 정수 경계를 반환합니다."""
    step_counts = steps.value_counts().sort_index()
    cum_ratio = step_counts.cumsum() / len(steps)
    train_end = int(cum_ratio[cum_ratio >= 0.60].index[0])
    val_end = int(cum_ratio[cum_ratio >= 0.80].index[0])
    if val_end <= train_end:
        raise ValueError(f"유효하지 않은 step 경계입니다: train_end={train_end}, val_end={val_end}")
    return train_end, val_end


def compute_causal_account_features(df: pd.DataFrame) -> pd.DataFrame:
    """시간순으로 정렬된 PaySim DataFrame에 과거 행만 반영하는 인과적 행동 피처를 계산합니다.

    단위 테스트에서 재사용할 수 있도록 분리한 순수 함수입니다.
    입력 DataFrame은 반드시 `step` 오름차순으로 정렬되어 있어야 합니다.
    """
    # 동일 계좌의 현재 거래 직전까지 몇 번 등장했는지(0부터 시작하므로 현재 거래 미포함)
    orig_prior_count = df.groupby("nameOrig", observed=True).cumcount().astype(np.float32)
    dest_prior_count = df.groupby("nameDest", observed=True).cumcount().astype(np.float32)

    # 수취 계좌의 누적 입금액 계산 시 cumsum()에서 현재 amount를 빼면
    # Python 루프나 느린 groupby().shift() 없이도 벡터 연산으로 '이전 거래 누적합'을 정확히 구할 수 있습니다.
    amt_f64 = df["amount"].to_numpy(dtype=np.float64)
    dest_cum_incl = df.groupby("nameDest", observed=True)["amount"].cumsum().to_numpy(dtype=np.float64)
    dest_prior_sum = np.maximum(0.0, dest_cum_incl - amt_f64)

    prior_cnt_f64 = dest_prior_count.to_numpy(dtype=np.float64)
    dest_prior_mean = np.where(prior_cnt_f64 > 0, dest_prior_sum / np.maximum(prior_cnt_f64, 1.0), 0.0)

    out = pd.DataFrame(index=df.index)
    out["orig_prior_tx_count"] = orig_prior_count.to_numpy(dtype=np.float32)
    out["dest_prior_tx_count"] = dest_prior_count.to_numpy(dtype=np.float32)
    out["dest_prior_amount_sum_log1p"] = np.log1p(dest_prior_sum).astype(np.float32)
    out["dest_prior_mean_amount_log1p"] = np.log1p(dest_prior_mean).astype(np.float32)
    return out


def _assert_clean_matrix(df: pd.DataFrame, feature_cols: list[str], name: str) -> None:
    """결측치(NaN)나 무한대(Inf)가 피처 행렬에 없는지 검증합니다."""
    values = df[feature_cols].to_numpy(dtype=np.float64)
    if np.isnan(values).any():
        raise ValueError(f"[{name}] 피처에 NaN이 포함되어 있습니다.")
    if np.isinf(values).any():
        raise ValueError(f"[{name}] 피처에 Inf가 포함되어 있습니다.")


def _split_summary(df: pd.DataFrame, target_col: str, time_col: str) -> dict[str, Any]:
    """분할별 건수, 사기 건수, 사기율, 시간 범위를 요약합니다."""
    fraud = int(df[target_col].sum())
    rows = int(len(df))
    return {
        "rows": rows,
        "fraud_count": fraud,
        "fraud_rate_pct": round(fraud * 100.0 / rows, 4) if rows else 0.0,
        f"{time_col}_min": float(df[time_col].min()),
        f"{time_col}_max": float(df[time_col].max()),
    }


def build_paysim_splits(
    raw_path: Path = PAYSIM_RAW_PATH,
    out_dir: Path = PAYSIM_OUT_DIR,
) -> dict[str, Any]:
    """PaySim TRANSFER/CASH_OUT 데이터를 누수 없이 시간순 분할하고 Parquet으로 저장합니다."""
    print("[피처] PaySim 누수 차단 파이프라인 시작...")
    # 금지된 사후 컬럼(newbalanceOrig, newbalanceDest, isFlaggedFraud)은 아예 읽지 않아 실수를 원천 차단합니다.
    read_cols = [
        "step",
        "type",
        "amount",
        "nameOrig",
        "oldbalanceOrg",
        "nameDest",
        "oldbalanceDest",
        "isFraud",
    ]
    df = pd.read_parquet(raw_path, columns=read_cols)

    # Phase 1 EDA 결과: 전체 사기의 100%가 TRANSFER/CASH_OUT에서만 발생
    df = df[df["type"].isin(["TRANSFER", "CASH_OUT"])].copy()
    # 안정 정렬(mergesort)로 원본 순서를 보존하면서 step 오름차순으로 정렬
    df = df.sort_values("step", kind="mergesort").reset_index(drop=True)

    train_end, val_end = _find_step_cutoffs(df["step"])
    train_mask = df["step"] <= train_end
    val_mask = (df["step"] > train_end) & (df["step"] <= val_end)
    test_mask = df["step"] > val_end

    # 거래 유형별 기준 중앙값은 오직 Train 분할에서만 계산합니다 (미래 통계 누수 방지).
    type_medians = (
        df.loc[train_mask]
        .groupby("type", observed=True)["amount"]
        .median()
        .to_dict()
    )
    type_medians_clean = {str(k): max(float(v), 1.0) for k, v in type_medians.items()}

    # 벡터화 기반 사전(pre-tx) 피처 생성
    amount = df["amount"].to_numpy(dtype=np.float64)
    old_orig = df["oldbalanceOrg"].to_numpy(dtype=np.float64)
    old_dest = df["oldbalanceDest"].to_numpy(dtype=np.float64)
    step = df["step"].to_numpy(dtype=np.float64)
    tx_type_str = df["type"].astype(str)

    hour = step % 24.0
    hour_rad = 2.0 * np.pi * hour / 24.0

    # 인과적 계좌 누적 행동 피처
    causal_df = compute_causal_account_features(df)

    # 거래 유형별 Train 중앙값 대비 금액 배수
    type_med_arr = tx_type_str.map(type_medians_clean).to_numpy(dtype=np.float64)

    feat_df = pd.DataFrame(
        {
            "step": df["step"].to_numpy(dtype=np.int32),
            "isFraud": df["isFraud"].to_numpy(dtype=np.int8),
            "type_is_transfer": (tx_type_str == "TRANSFER").to_numpy(dtype=np.int8),
            "amount": amount.astype(np.float32),
            "amount_log1p": np.log1p(np.maximum(0.0, amount)).astype(np.float32),
            "hour_of_day": hour.astype(np.float32),
            "is_night_hour": ((hour >= 0) & (hour <= 5)).astype(np.int8),
            "day_of_month": (step // 24.0).astype(np.float32),
            "hour_sin": np.sin(hour_rad).astype(np.float32),
            "hour_cos": np.cos(hour_rad).astype(np.float32),
            "oldbalanceOrg_log1p": np.log1p(np.maximum(0.0, old_orig)).astype(np.float32),
            "orig_bal_is_zero": (old_orig <= 0.0).astype(np.int8),
            "amount_to_orig_bal_ratio": np.clip(amount / (old_orig + 1.0), 0.0, 10.0).astype(np.float32),
            "orig_bal_minus_amount_ratio": np.clip(
                (old_orig - amount) / (old_orig + 1.0), -5.0, 1.0
            ).astype(np.float32),
            "oldbalanceDest_log1p": np.log1p(np.maximum(0.0, old_dest)).astype(np.float32),
            "dest_bal_is_zero": (old_dest <= 0.0).astype(np.int8),
            "exact_drain_request": ((old_orig > 0.0) & (np.abs(old_orig - amount) < 1e-2)).astype(np.int8),
            "orig_prior_tx_count": causal_df["orig_prior_tx_count"].to_numpy(dtype=np.float32),
            "dest_prior_tx_count": causal_df["dest_prior_tx_count"].to_numpy(dtype=np.float32),
            "dest_prior_amount_sum_log1p": causal_df["dest_prior_amount_sum_log1p"].to_numpy(dtype=np.float32),
            "dest_prior_mean_amount_log1p": causal_df["dest_prior_mean_amount_log1p"].to_numpy(dtype=np.float32),
            "amount_vs_train_type_median": np.clip(amount / type_med_arr, 0.0, 100.0).astype(np.float32),
        }
    )

    # 사후 누수 컬럼 및 타겟이 피처 목록에 절대 포함되지 않았는지 이중 검증
    leaked_in_strict = set(PAYSIM_STRICT_PRE_TX_FEATURES) & FORBIDDEN_PAYSIM_COLUMNS
    leaked_in_no_drain = set(PAYSIM_NO_DRAIN_ARTIFACT_FEATURES) & FORBIDDEN_PAYSIM_COLUMNS
    assert not leaked_in_strict and not leaked_in_no_drain, "금지된 사후 누수 컬럼이 피처에 포함되었습니다."

    _assert_clean_matrix(feat_df, PAYSIM_STRICT_PRE_TX_FEATURES, "PaySim")

    out_dir.mkdir(parents=True, exist_ok=True)
    splits = {
        "train": feat_df.loc[train_mask].reset_index(drop=True),
        "val": feat_df.loc[val_mask].reset_index(drop=True),
        "test": feat_df.loc[test_mask].reset_index(drop=True),
    }

    # 시간 경계가 겹치지 않는지 최종 assert
    assert int(splits["train"]["step"].max()) < int(splits["val"]["step"].min())
    assert int(splits["val"]["step"].max()) < int(splits["test"]["step"].min())

    split_meta = {}
    for name, part in splits.items():
        target_path = out_dir / f"{name}.parquet"
        part.to_parquet(target_path, engine="pyarrow", compression="snappy", index=False)
        split_meta[name] = _split_summary(part, "isFraud", "step")
        print(
            f"  - PaySim {name}: {split_meta[name]['rows']:,}행, "
            f"사기 {split_meta[name]['fraud_count']:,}건 ({split_meta[name]['fraud_rate_pct']:.4f}%), "
            f"step {int(split_meta[name]['step_min'])}~{int(split_meta[name]['step_max'])}"
        )

    metadata = {
        "dataset": "paysim",
        "target_col": "isFraud",
        "time_col": "step",
        "forbidden_columns": sorted(FORBIDDEN_PAYSIM_COLUMNS),
        "strict_pre_tx_features": PAYSIM_STRICT_PRE_TX_FEATURES,
        "no_drain_artifact_features": PAYSIM_NO_DRAIN_ARTIFACT_FEATURES,
        "train_type_medians": type_medians_clean,
        "step_cutoffs": {"train_end_step": train_end, "val_end_step": val_end},
        "splits": split_meta,
    }
    (out_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[완료] PaySim 메타데이터 저장: {out_dir / 'metadata.json'}")
    return metadata


def build_ulb_splits(
    raw_path: Path = ULB_RAW_PATH,
    out_dir: Path = ULB_OUT_DIR,
) -> dict[str, Any]:
    """ULB Credit Card Fraud 데이터를 시간순 60/20/20 분할하고 Train 기준 스케일 피처를 저장합니다."""
    print("[피처] ULB Credit Card Fraud 파이프라인 시작...")
    df = pd.read_parquet(raw_path).sort_values("Time", kind="mergesort").reset_index(drop=True)

    total_rows = len(df)
    n_train = int(total_rows * 0.60)
    n_val = int(total_rows * 0.80)

    # 금액 표준화 파라미터는 반드시 Train 분할에서만 적합합니다.
    train_amount = df.iloc[:n_train]["Amount"].to_numpy(dtype=np.float64)
    amount_mean = float(np.mean(train_amount))
    amount_std = max(float(np.std(train_amount)), 1e-6)

    time_arr = df["Time"].to_numpy(dtype=np.float64)
    amount_arr = df["Amount"].to_numpy(dtype=np.float64)
    hour = (time_arr // 3600.0) % 24.0
    hour_rad = 2.0 * np.pi * hour / 24.0

    # 직전 거래와의 시간 간격(첫 행은 0초 처리) — 미래 정보 없이 과거 시점 차이만 계산
    time_diff = np.diff(time_arr, prepend=time_arr[0])
    time_diff = np.maximum(0.0, time_diff)

    v_cols = [c for c in df.columns if c.startswith("V")]
    feat_data: dict[str, np.ndarray] = {
        "Time": time_arr.astype(np.float32),
        "Class": df["Class"].to_numpy(dtype=np.int8),
    }
    for col in v_cols:
        feat_data[col] = df[col].to_numpy(dtype=np.float32)

    derived_cols = [
        "amount_log1p",
        "amount_zscore_train",
        "hour_of_day",
        "is_night_hour",
        "hour_sin",
        "hour_cos",
        "time_since_prev_tx_log1p",
    ]
    feat_data["amount_log1p"] = np.log1p(np.maximum(0.0, amount_arr)).astype(np.float32)
    feat_data["amount_zscore_train"] = ((amount_arr - amount_mean) / amount_std).astype(np.float32)
    feat_data["hour_of_day"] = hour.astype(np.float32)
    feat_data["is_night_hour"] = ((hour >= 0) & (hour <= 5)).astype(np.int8)
    feat_data["hour_sin"] = np.sin(hour_rad).astype(np.float32)
    feat_data["hour_cos"] = np.cos(hour_rad).astype(np.float32)
    feat_data["time_since_prev_tx_log1p"] = np.log1p(time_diff).astype(np.float32)

    feat_df = pd.DataFrame(feat_data)
    feature_cols = v_cols + derived_cols
    _assert_clean_matrix(feat_df, feature_cols, "ULB")

    out_dir.mkdir(parents=True, exist_ok=True)
    splits = {
        "train": feat_df.iloc[:n_train].reset_index(drop=True),
        "val": feat_df.iloc[n_train:n_val].reset_index(drop=True),
        "test": feat_df.iloc[n_val:].reset_index(drop=True),
    }
    assert float(splits["train"]["Time"].max()) <= float(splits["val"]["Time"].min())
    assert float(splits["val"]["Time"].max()) <= float(splits["test"]["Time"].min())

    split_meta = {}
    for name, part in splits.items():
        target_path = out_dir / f"{name}.parquet"
        part.to_parquet(target_path, engine="pyarrow", compression="snappy", index=False)
        split_meta[name] = _split_summary(part, "Class", "Time")
        print(
            f"  - ULB {name}: {split_meta[name]['rows']:,}행, "
            f"사기 {split_meta[name]['fraud_count']:,}건 ({split_meta[name]['fraud_rate_pct']:.4f}%), "
            f"Time {split_meta[name]['Time_min']:.0f}~{split_meta[name]['Time_max']:.0f}s"
        )

    metadata = {
        "dataset": "ulb",
        "target_col": "Class",
        "time_col": "Time",
        "feature_cols": feature_cols,
        "train_amount_scaler": {"mean": round(amount_mean, 4), "std": round(amount_std, 4)},
        "splits": split_meta,
    }
    (out_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[완료] ULB 메타데이터 저장: {out_dir / 'metadata.json'}")
    return metadata


def main() -> None:
    if not PAYSIM_RAW_PATH.exists() or not ULB_RAW_PATH.exists():
        raise FileNotFoundError(
            "원본 Parquet 파일이 없습니다. 먼저 `python -m ml.data.download`를 실행해 주세요."
        )
    build_paysim_splits()
    build_ulb_splits()
    print("[전체 완료] Dual-Track 누수 차단 Parquet 피처 생성이 끝났습니다.")


if __name__ == "__main__":
    main()
