"""Configuration settings for FinGuard Ledger."""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = BASE_DIR / "finguard.db"
DATABASE_URL = os.getenv("FINGUARD_DATABASE_URL", f"sqlite:///{DEFAULT_DB_PATH}")
FRONTEND_DIST_DIR = BASE_DIR / "frontend" / "dist"

import json

# Phase 3·5 분산 인프라 및 ONNX 자동 연동 설정
REDIS_URL = os.getenv("FINGUARD_REDIS_URL", "")
KAFKA_BOOTSTRAP = os.getenv("FINGUARD_KAFKA_BOOTSTRAP", "")
KAFKA_TRANSFER_TOPIC = os.getenv("FINGUARD_KAFKA_TRANSFER_TOPIC", "finguard.transfers.events")
ONNX_MODEL_PATH = os.getenv("FINGUARD_ONNX_MODEL_PATH", "")
DEFAULT_ONNX_MODEL_PATH = BASE_DIR / "models" / "paysim_behavior_only__catboost.onnx"
DEFAULT_CALIBRATOR_PATH = BASE_DIR / "models" / "paysim_behavior_calibrator.json"
DEFAULT_SHAP_BUNDLE_PATH = BASE_DIR / "models" / "best_paysim_behavior.joblib"


def resolve_default_onnx_path() -> str:
    """환경변수 또는 서빙 벤치마크 메타데이터에서 로컬 ONNX 모델 경로를 자동 탐색합니다."""
    env_val = os.getenv("FINGUARD_ONNX_MODEL_PATH", "").strip()
    if env_val.lower() in ("off", "none", "false", "0"):
        return ""
    if env_val:
        return env_val
    serving_meta = BASE_DIR / "docs" / "artifacts" / "phase2_serving_benchmark.json"
    if serving_meta.is_file():
        try:
            data = json.loads(serving_meta.read_text(encoding="utf-8"))
            rel = data.get("paysim_behavior_only", {}).get("onnx_file")
            if rel and (BASE_DIR / rel).is_file():
                return str(BASE_DIR / rel)
        except Exception:
            pass
    if DEFAULT_ONNX_MODEL_PATH.is_file():
        return str(DEFAULT_ONNX_MODEL_PATH)
    return ""


SYSTEM_FUNDING_ACCOUNT_ID = "SYS-FUNDING"
SYSTEM_SUSPENSE_HOLD_ACCOUNT_ID = "SYS-SUSPENSE-HOLD"
BLACKLISTED_ACCOUNT_ID = "ACC-9999"

# Default FDS thresholds (single source of truth for DB seed & tests)
DEFAULT_FDS_CONFIG = {
    "hold_threshold": 50,
    "block_threshold": 80,
    "high_amount_threshold": 3_000_000,
    "very_high_amount_threshold": 8_000_000,
    "velocity_1m_limit": 3,
    "cumulative_10m_limit": 5_000_000,
    "structuring_ratio_min": 0.75,
    "new_beneficiary_high_amount": 1_000_000,
    "night_high_amount": 1_000_000,
    "zscore_threshold": 3.0,
}

# Korean explanations for reason codes returned by FDS
REASON_CODE_LABELS = {
    "BLACKLISTED_ACCOUNT": "제재/요주의(블랙리스트) 계좌 연루",
    "VERY_HIGH_SINGLE_AMOUNT": "초고액 단일 송금 임계치 초과",
    "HIGH_SINGLE_AMOUNT": "고액 단일 송금 임계치 초과",
    "VELOCITY_BURST_1M": "1분 내 단시간 연속 송금 급증",
    "CUMULATIVE_AMOUNT_10M": "10분 누적 송금 한도 초과",
    "STRUCTURING_PATTERN": "한도 직전 쪼개기 송금(Structuring) 의심",
    "NEW_BENEFICIARY_HIGH_AMOUNT": "신규 수취인 대상 고액 첫 송금",
    "NIGHT_HIGH_AMOUNT": "심야 시간대(00~05시) 고액 송금",
    "ACCOUNT_ZSCORE_SPIKE": "계좌 평소 송금 패턴 대비 급격한 금액 이탈(Z-score)",
    "ML_ANOMALY_DETECTED": "ML 이상거래 모델(ONNX GBDT / IsolationForest) 고위험 탐지",
}
