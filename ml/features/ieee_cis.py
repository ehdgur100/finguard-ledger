"""IEEE-CIS 실제 전자상거래 결제 사기(Vesta Corp, 590,540건) 시간순 전처리 및 인과 피처 파이프라인.

원칙:
1. TransactionDT 오름차순 정렬 후 엄격한 시간순 70% Train / 15% Val / 15% Test 분할 (시점 겹침 0건).
2. raw TransactionID 및 단조 증가하는 원본 TransactionDT는 모델 피처에서 제외하고 주기 피처(시·요일)만 추출.
3. 모든 엔티티 집계(card1, uid 과거 거래 수·평균 금액·직전 경과 시간·24시간 빈도)는 과거 행만 참조(인과성 보장).
4. 범주형 빈도 인코딩, 결측률 85% 초과·영분산 V-피처 제거, LightGBM gain 상위 50개 V-피처 선별,
   중앙값 대치는 모두 Train 분할에만 적합해 Val/Test에 적용(누수 차단).

실행 예시:
    .venv/bin/python -u -m ml.features.ieee_cis
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = REPO_ROOT / "data" / "raw" / "ieee_cis.parquet"
OUT_DIR = REPO_ROOT / "data" / "processed" / "ieee_cis"

FREQ_CAT_COLS = [
    "ProductCD",
    "card4",
    "card6",
    "P_emaildomain",
    "R_emaildomain",
    "DeviceType",
    "DeviceInfo",
    "M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9",
    "id_12", "id_15", "id_16", "id_28", "id_29", "id_30", "id_31",
]
CORE_NUM_COLS = [
    "TransactionAmt", "card1", "card2", "card3", "card5", "addr1", "addr2", "dist1", "dist2",
    "C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9", "C10", "C11", "C12", "C13", "C14",
    "D1", "D2", "D3", "D4", "D5", "D8", "D9", "D10", "D11", "D15",
    "id_01", "id_02", "id_05", "id_06", "id_11", "id_13", "id_17", "id_19", "id_20",
]


def _count_prior_24h(dt_arr: np.ndarray, key_codes: np.ndarray) -> np.ndarray:
    """정렬된 (key, dt)에서 직전 24시간(86,400초) 이내 과거 거래 건수를 인과적으로 계산합니다."""
    n = len(dt_arr)
    out = np.zeros(n, dtype=np.float32)
    order = np.lexsort((dt_arr, key_codes))
    k_sorted = key_codes[order]
    t_sorted = dt_arr[order]
    left = 0
    for i in range(n):
        if i > 0 and k_sorted[i] != k_sorted[i - 1]:
            left = i
        limit = t_sorted[i] - 86_400
        while left < i and t_sorted[left] < limit:
            left += 1
        out[order[i]] = float(i - left)
    return out


def _build_causal_entity_features(df: pd.DataFrame) -> pd.DataFrame:
    """시간순 정렬된 전체 DataFrame에서 과거 행만 참조하는 엔티티 행동 피처를 생성합니다."""
    amt = df["TransactionAmt"].to_numpy(dtype=np.float64)
    dt = df["TransactionDT"].to_numpy(dtype=np.int64)

    card1_str = df["card1"].fillna(-1).astype("int64").astype(str)
    addr1_str = df["addr1"].fillna(-1).astype("int64").astype(str)
    p_mail = df["P_emaildomain"].astype("string").fillna("NA")
    uid_str = card1_str + "_" + addr1_str + "_" + p_mail

    card1_codes = pd.Categorical(card1_str).codes.astype(np.int64)
    uid_codes = pd.Categorical(uid_str).codes.astype(np.int64)

    tmp = pd.DataFrame({"card1_k": card1_codes, "uid_k": uid_codes, "amt": amt, "dt": dt})
    g_c = tmp.groupby("card1_k", sort=False)
    g_u = tmp.groupby("uid_k", sort=False)

    c_cnt = g_c.cumcount().to_numpy(dtype=np.float32)
    c_cumsum_prev = g_c["amt"].cumsum().to_numpy(dtype=np.float64) - amt
    c_prev_mean = np.where(c_cnt > 0, c_cumsum_prev / np.maximum(c_cnt, 1.0), np.nan)
    c_ratio = np.where(c_cnt > 0, amt / np.maximum(c_prev_mean, 1.0), 1.0).astype(np.float32)
    c_prev_dt = g_c["dt"].shift(1).to_numpy(dtype=np.float64)
    c_dt_diff = np.where(np.isnan(c_prev_dt), -1.0, np.clip(dt - c_prev_dt, 0.0, 1e7)).astype(np.float32)

    u_cnt = g_u.cumcount().to_numpy(dtype=np.float32)
    u_prev_dt = g_u["dt"].shift(1).to_numpy(dtype=np.float64)
    u_dt_diff = np.where(np.isnan(u_prev_dt), -1.0, np.clip(dt - u_prev_dt, 0.0, 1e7)).astype(np.float32)

    c_24h = _count_prior_24h(dt, card1_codes)

    return pd.DataFrame(
        {
            "card1_prior_tx_count": c_cnt,
            "card1_amt_vs_prior_mean": np.clip(c_ratio, 0.0, 50.0).astype(np.float32),
            "card1_sec_since_prev": np.log1p(np.maximum(0.0, c_dt_diff)).astype(np.float32),
            "card1_has_prev": (c_cnt > 0).astype(np.float32),
            "card1_tx_count_24h": c_24h,
            "uid_prior_tx_count": u_cnt,
            "uid_sec_since_prev": np.log1p(np.maximum(0.0, u_dt_diff)).astype(np.float32),
            "uid_has_prev": (u_cnt > 0).astype(np.float32),
        }
    )


def build_ieee_cis() -> dict[str, Any]:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(RAW_PATH)
    df = df.sort_values(["TransactionDT", "TransactionID"]).reset_index(drop=True)

    n = len(df)
    all_v_cols = [c for c in df.columns if c.startswith("V")]
    id_cols_all = [c for c in df.columns if c.startswith("id_")]
    tx_core_cols = [c for c in df.columns if c in CORE_NUM_COLS and not c.startswith("id_")]

    # 시간·금액·이메일·결측 요약 피처
    dt = df["TransactionDT"].to_numpy(dtype=np.int64)
    hour = ((dt // 3600) % 24).astype(np.float32)
    dow = ((dt // 86400) % 7).astype(np.float32)
    amt = df["TransactionAmt"].to_numpy(dtype=np.float32)
    p_mail = df["P_emaildomain"].astype("string").fillna("__NA__")
    r_mail = df["R_emaildomain"].astype("string").fillna("__NA__")

    basic_df = pd.DataFrame(
        {
            "TransactionAmt": amt,
            "TransactionAmt_log1p": np.log1p(np.maximum(0.0, amt)).astype(np.float32),
            "TransactionAmt_decimal": (amt - np.floor(amt)).astype(np.float32),
            "hour_of_day": hour,
            "day_of_week": dow,
            "is_night_hour": ((hour >= 0) & (hour <= 5)).astype(np.float32),
            "hour_sin": np.sin(2.0 * np.pi * hour / 24.0).astype(np.float32),
            "hour_cos": np.cos(2.0 * np.pi * hour / 24.0).astype(np.float32),
            "email_domain_match": ((p_mail != "__NA__") & (p_mail == r_mail)).astype(np.float32),
            "has_identity": df["DeviceType"].notna().astype(np.float32),
            "missing_count_tx": df[tx_core_cols].isna().sum(axis=1).astype(np.float32),
            "missing_count_id": df[id_cols_all].isna().sum(axis=1).astype(np.float32),
            "missing_count_v": df[all_v_cols].isna().sum(axis=1).astype(np.float32),
        }
    )

    causal_df = _build_causal_entity_features(df)

    # 엄격한 시간순 70/15/15 분할
    i_tr_end = int(n * 0.70)
    i_va_end = int(n * 0.85)
    tr_slice = slice(0, i_tr_end)
    va_slice = slice(i_tr_end, i_va_end)
    te_slice = slice(i_va_end, n)

    y_all = df["isFraud"].to_numpy(dtype=np.int8)
    dt_train_max = int(dt[i_tr_end - 1])
    dt_val_min = int(dt[i_tr_end])
    dt_val_max = int(dt[i_va_end - 1])
    dt_test_min = int(dt[i_va_end])
    assert dt_train_max <= dt_val_min and dt_val_max <= dt_test_min

    # Train 기준 범주형 빈도 인코딩
    cat_feat_dict: dict[str, np.ndarray] = {}
    for col in FREQ_CAT_COLS:
        if col not in df.columns:
            continue
        ser = df[col].astype("string").fillna("__NA__")
        freq = ser.iloc[tr_slice].value_counts(normalize=True)
        cat_feat_dict[f"{col}_freq"] = ser.map(freq).fillna(0.0).to_numpy(dtype=np.float32)
    cat_df = pd.DataFrame(cat_feat_dict)

    # Train 기준 V1..V339 선별 (결측>85% 및 상수 제거 -> 빠른 LightGBM gain 상위 50개)
    tr_v = df[all_v_cols].iloc[tr_slice]
    miss_rate = tr_v.isna().mean()
    std_vals = tr_v.std(skipna=True).fillna(0.0)
    cand_v = [c for c in all_v_cols if miss_rate[c] <= 0.85 and std_vals[c] > 1e-6]
    print(f"[선별] V-피처 후보: {len(all_v_cols)} -> {len(cand_v)}개 (결측≤85%, 비상수)")

    quick_lgb = lgb.LGBMClassifier(
        n_estimators=120, learning_rate=0.07, num_leaves=31, subsample=0.7,
        colsample_bytree=0.5, random_state=42, n_jobs=4, verbose=-1,
    )
    quick_lgb.fit(tr_v[cand_v].to_numpy(np.float32), y_all[tr_slice])
    gains = quick_lgb.booster_.feature_importance(importance_type="gain")
    top_k = min(50, len(cand_v))
    top_v_cols = [cand_v[int(i)] for i in np.argsort(gains)[::-1][:top_k]]
    print(f"  -> Train gain 상위 {len(top_v_cols)}개 V-피처 채택: {top_v_cols[:10]}...")

    core_present = [c for c in CORE_NUM_COLS if c in df.columns and c != "TransactionAmt"]
    num_df = df[core_present + top_v_cols].astype("float32")
    full_x = pd.concat([basic_df, causal_df, cat_df, num_df], axis=1)
    feat_cols = full_x.columns.tolist()

    # Train 분할 중앙값으로만 대치 (GBDT/PyTorch/ONNX/TreeSHAP 수치 완전 일치 보장)
    train_medians = full_x.iloc[tr_slice].median(numeric_only=True).fillna(0.0)
    full_x_imp = full_x.fillna(train_medians).astype("float32")
    assert np.isfinite(full_x_imp.to_numpy(np.float32)).all(), "NaN/Inf 잔존"

    def _save_split(name: str, sl: slice) -> dict[str, Any]:
        part = full_x_imp.iloc[sl].copy()
        part["isFraud"] = y_all[sl]
        part["TransactionID"] = df["TransactionID"].iloc[sl].to_numpy(np.int32)
        part["ProductCD_raw"] = df["ProductCD"].astype("string").fillna("NA").iloc[sl].to_numpy()
        part["card4_raw"] = df["card4"].astype("string").fillna("NA").iloc[sl].to_numpy()
        part["P_emaildomain_raw"] = df["P_emaildomain"].astype("string").fillna("NA").iloc[sl].to_numpy()
        part["DeviceType_raw"] = df["DeviceType"].astype("string").fillna("NA").iloc[sl].to_numpy()
        out_path = OUT_DIR / f"{name}.parquet"
        part.to_parquet(out_path, engine="pyarrow", compression="snappy", index=False)
        pos = int(y_all[sl].sum())
        rows = int(len(part))
        return {
            "rows": rows,
            "fraud_count": pos,
            "fraud_rate_pct": round(pos * 100.0 / max(1, rows), 4),
            "dt_min": int(dt[sl].min()),
            "dt_max": int(dt[sl].max()),
        }

    splits_meta = {
        "train": _save_split("train", tr_slice),
        "val": _save_split("val", va_slice),
        "test": _save_split("test", te_slice),
    }

    meta = {
        "source": "IEEE-CIS Fraud Detection (Vesta Corp, 590,540건)",
        "total_rows": n,
        "total_fraud": int(y_all.sum()),
        "identity_join_pct": round(float(df["DeviceType"].notna().mean() * 100.0), 2),
        "temporal_span_days": round(float((dt.max() - dt.min()) / 86400.0), 1),
        "feature_count": len(feat_cols),
        "feature_cols": feat_cols,
        "selected_v_cols": top_v_cols,
        "splits": splits_meta,
        "leakage_checks": {
            "strict_chronological_split": True,
            "raw_transaction_id_excluded": True,
            "raw_transaction_dt_excluded": True,
            "train_only_medians_and_freq": True,
            "train_only_v_selection": True,
            "causal_entity_history": True,
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (OUT_DIR / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[완료] IEEE-CIS 전처리 저장: {len(feat_cols)}개 피처 | "
        f"train={splits_meta['train']['rows']:,} ({splits_meta['train']['fraud_rate_pct']}%) | "
        f"val={splits_meta['val']['rows']:,} ({splits_meta['val']['fraud_rate_pct']}%) | "
        f"test={splits_meta['test']['rows']:,} ({splits_meta['test']['fraud_rate_pct']}%) | "
        f"{meta['elapsed_sec']}초"
    )
    return meta


if __name__ == "__main__":
    build_ieee_cis()
