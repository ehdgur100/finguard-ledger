"""ML 데이터·피처 파이프라인의 누수 방지 및 시간순 분할 무결성 테스트."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml.features.pipeline import (
    FORBIDDEN_PAYSIM_COLUMNS,
    PAYSIM_NO_DRAIN_ARTIFACT_FEATURES,
    PAYSIM_OUT_DIR,
    PAYSIM_STRICT_PRE_TX_FEATURES,
    ULB_OUT_DIR,
    compute_causal_account_features,
)


def test_causal_account_features_never_see_future_rows():
    """인과적 계좌 행동 피처가 현재·미래 거래 금액을 전혀 참조하지 않는지 단위 검증합니다."""
    sample = pd.DataFrame(
        {
            "step": [1, 2, 3, 4],
            "nameOrig": ["C1", "C2", "C1", "C3"],
            "nameDest": ["M1", "M1", "M2", "M1"],
            "amount": [100.0, 200.0, 500.0, 9999.0],
        }
    )
    feats = compute_causal_account_features(sample)

    # 1번째 행: 송금/수취 모두 최초 등장 -> 이전 거래 수 0, 누적액 0
    assert feats.loc[0, "orig_prior_tx_count"] == 0.0
    assert feats.loc[0, "dest_prior_tx_count"] == 0.0
    assert feats.loc[0, "dest_prior_amount_sum_log1p"] == pytest.approx(0.0)

    # 2번째 행(M1 수취 2회차): 이전 1건(100.0)만 반영되고 현재 200.0이나 미래 9999.0은 배제됨
    assert feats.loc[1, "dest_prior_tx_count"] == 1.0
    assert feats.loc[1, "dest_prior_amount_sum_log1p"] == pytest.approx(np.log1p(100.0), rel=1e-5)
    assert feats.loc[1, "dest_prior_mean_amount_log1p"] == pytest.approx(np.log1p(100.0), rel=1e-5)

    # 3번째 행(C1 송금 2회차, M2 최초 수취)
    assert feats.loc[2, "orig_prior_tx_count"] == 1.0
    assert feats.loc[2, "dest_prior_tx_count"] == 0.0

    # 4번째 행(M1 수취 3회차): 이전 2건(100 + 200 = 300, 평균 150)만 반영
    assert feats.loc[3, "dest_prior_tx_count"] == 2.0
    assert feats.loc[3, "dest_prior_amount_sum_log1p"] == pytest.approx(np.log1p(300.0), rel=1e-5)
    assert feats.loc[3, "dest_prior_mean_amount_log1p"] == pytest.approx(np.log1p(150.0), rel=1e-5)


def test_forbidden_columns_absent_from_feature_lists():
    """금지된 사후 누수 컬럼 및 타겟 컬럼이 PaySim 피처 목록에 없는지 검증합니다."""
    assert not (set(PAYSIM_STRICT_PRE_TX_FEATURES) & FORBIDDEN_PAYSIM_COLUMNS)
    assert not (set(PAYSIM_NO_DRAIN_ARTIFACT_FEATURES) & FORBIDDEN_PAYSIM_COLUMNS)
    # 보수적 피처 세트는 전액 인출 아티팩트 플래그도 반드시 제외해야 함
    assert "exact_drain_request" not in PAYSIM_NO_DRAIN_ARTIFACT_FEATURES
    assert "orig_bal_minus_amount_ratio" not in PAYSIM_NO_DRAIN_ARTIFACT_FEATURES


@pytest.mark.parametrize(
    "track_dir,time_col,target_col,feature_key",
    [
        (PAYSIM_OUT_DIR, "step", "isFraud", "strict_pre_tx_features"),
        (ULB_OUT_DIR, "Time", "Class", "feature_cols"),
    ],
)
def test_processed_splits_temporal_order_and_cleanliness(
    track_dir: Path,
    time_col: str,
    target_col: str,
    feature_key: str,
):
    """생성된 Parquet 분할 파일이 시간순 비중첩·결측/무한대 0건·메타데이터 일치를 만족하는지 확인합니다."""
    meta_path = track_dir / "metadata.json"
    if not meta_path.exists():
        pytest.skip(f"전처리 산출물이 아직 생성되지 않았습니다: {meta_path}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    feature_cols: list[str] = meta[feature_key]

    frames: dict[str, pd.DataFrame] = {}
    for split_name in ("train", "val", "test"):
        pq_path = track_dir / f"{split_name}.parquet"
        assert pq_path.exists(), f"누락된 분할 파일: {pq_path}"
        df = pd.read_parquet(pq_path)
        frames[split_name] = df

        # 금지된 사후 컬럼이 실제 Parquet 스키마에도 존재하지 않아야 함
        if track_dir == PAYSIM_OUT_DIR:
            leak_in_schema = (set(df.columns) - {target_col}) & FORBIDDEN_PAYSIM_COLUMNS
            assert not leak_in_schema, f"Parquet 스키마에 금지 컬럼 존재: {leak_in_schema}"

        # 메타데이터 건수·사기 건수 일치 확인
        assert len(df) == meta["splits"][split_name]["rows"]
        fraud_cnt = int(df[target_col].sum())
        assert fraud_cnt == meta["splits"][split_name]["fraud_count"]
        assert fraud_cnt > 0, f"{split_name} 분할에 사기 샘플이 0건입니다."

        # NaN / Inf 0건 확인
        arr = df[feature_cols].to_numpy(dtype=np.float64)
        assert not np.isnan(arr).any(), f"{split_name} 피처에 NaN 발생"
        assert not np.isinf(arr).any(), f"{split_name} 피처에 Inf 발생"

    # 엄격한 시간순 경계 검증 (PaySim은 동일 step도 겹치지 않음)
    if track_dir == PAYSIM_OUT_DIR:
        assert frames["train"][time_col].max() < frames["val"][time_col].min()
        assert frames["val"][time_col].max() < frames["test"][time_col].min()
    else:
        assert frames["train"][time_col].max() <= frames["val"][time_col].min()
        assert frames["val"][time_col].max() <= frames["test"][time_col].min()
