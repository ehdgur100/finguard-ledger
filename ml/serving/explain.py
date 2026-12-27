"""우승 GBDT 모델의 SHAP 전역·개별 설명(XAI) 및 Train vs Test PSI 드리프트 감사 스크립트.

실행 예시:
    python -m ml.serving.explain

산출물:
- docs/artifacts/phase2_explain_and_drift.json
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap

from ml.evaluation.drift import audit_dataset_drift

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data" / "processed"
MODELS_DIR = REPO_ROOT / "models"
ARTIFACTS_DIR = REPO_ROOT / "docs" / "artifacts"
MANIFEST_JSON_PATH = MODELS_DIR / "registry_manifest.json"
EXPLAIN_JSON_PATH = ARTIFACTS_DIR / "phase2_explain_and_drift.json"


def _sample_stratified_indices(y: np.ndarray, *, max_pos: int = 400, max_neg: int = 1600) -> np.ndarray:
    """SHAP TreeExplainer 속도·균형을 위해 사기 최대 400건 + 정상 최대 1,600건을 재현 가능하게 추출합니다."""
    rng = np.random.default_rng(42)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    if len(pos_idx) > max_pos:
        pos_idx = rng.choice(pos_idx, size=max_pos, replace=False)
    if len(neg_idx) > max_neg:
        neg_idx = rng.choice(neg_idx, size=max_neg, replace=False)
    return np.sort(np.concatenate([pos_idx, neg_idx]))


def _extract_positive_shap(shap_values: Any) -> np.ndarray:
    """SHAP 버전에 따라 리스트([neg, pos]) 또는 단일 배열로 반환되는 값을 클래스 1 기준으로 통일합니다."""
    if isinstance(shap_values, list):
        return np.asarray(shap_values[1], dtype=np.float64)
    arr = np.asarray(shap_values, dtype=np.float64)
    if arr.ndim == 3:
        return arr[:, :, 1]
    return arr


def _explain_track(track_name: str, data_dir: Path, artifact_path: Path) -> dict[str, Any]:
    bundle = joblib.load(artifact_path)
    model = bundle["model"]
    model_name = bundle["model_name"]
    feat_cols: list[str] = bundle["feature_cols"]
    target_col: str = bundle["target_col"]

    print(f"[SHAP/PSI] {track_name} ({model_name}) 분석 중...")
    tr_df = pd.read_parquet(data_dir / "train.parquet", columns=feat_cols)
    te_df = pd.read_parquet(data_dir / "test.parquet", columns=feat_cols + [target_col])

    X_test_all = te_df[feat_cols].to_numpy(dtype=np.float32)
    y_test_all = te_df[target_col].to_numpy(dtype=np.int8)

    # 1) PSI 드리프트 감사 (대규모 PaySim Train/Test도 고속 분위수 연산으로 전수 검사)
    rng = np.random.default_rng(42)
    tr_sample_idx = rng.choice(len(tr_df), size=min(100_000, len(tr_df)), replace=False)
    te_sample_idx = rng.choice(len(te_df), size=min(100_000, len(te_df)), replace=False)
    tr_score_sample = model.predict_proba(tr_df.iloc[tr_sample_idx][feat_cols].to_numpy(dtype=np.float32))[:, 1]
    te_score_sample = model.predict_proba(te_df.iloc[te_sample_idx][feat_cols].to_numpy(dtype=np.float32))[:, 1]

    drift_report = audit_dataset_drift(
        tr_df,
        te_df[feat_cols],
        feat_cols,
        train_scores=tr_score_sample,
        test_scores=te_score_sample,
    )

    # 2) SHAP TreeExplainer 전역/개별 설명
    sample_idx = _sample_stratified_indices(y_test_all, max_pos=400, max_neg=1600)
    X_shap = X_test_all[sample_idx]
    y_shap = y_test_all[sample_idx]
    probs_shap = model.predict_proba(X_shap)[:, 1]

    explainer = shap.TreeExplainer(model)
    raw_shap = explainer.shap_values(X_shap)
    shap_pos = _extract_positive_shap(raw_shap)

    mean_abs = np.mean(np.abs(shap_pos), axis=0)
    order = np.argsort(mean_abs)[::-1]
    global_top10 = [
        {"feature": feat_cols[i], "mean_abs_shap": round(float(mean_abs[i]), 5)}
        for i in order[:10]
    ]

    # 고위험 실제 사기 사례 상위 3건의 개별 SHAP 기여도 Top 5
    fraud_positions = np.where(y_shap == 1)[0]
    top_fraud_order = fraud_positions[np.argsort(probs_shap[fraud_positions])[::-1][:3]]
    local_examples: list[dict[str, Any]] = []
    for pos in top_fraud_order:
        sv = shap_pos[pos]
        feat_order = np.argsort(np.abs(sv))[::-1][:5]
        local_examples.append(
            {
                "test_row_index": int(sample_idx[pos]),
                "true_label": int(y_shap[pos]),
                "predicted_prob": round(float(probs_shap[pos]), 5),
                "top_contributors": [
                    {
                        "feature": feat_cols[i],
                        "feature_value": round(float(X_shap[pos, i]), 4),
                        "shap_value": round(float(sv[i]), 5),
                    }
                    for i in feat_order
                ],
            }
        )

    print(
        f"  - Top 3 SHAP: {', '.join(x['feature'] for x in global_top10[:3])} "
        f"| 점수 PSI={drift_report['prediction_score_psi']['psi']} ({drift_report['prediction_score_psi']['status']}) "
        f"| 경보 피처={drift_report['alert_feature_count']}개"
    )
    return {
        "track": track_name,
        "model_name": model_name,
        "shap_sample_rows": int(len(X_shap)),
        "global_top_10_shap": global_top10,
        "local_fraud_examples": local_examples,
        "drift_audit": drift_report,
    }


def main() -> None:
    if not MANIFEST_JSON_PATH.exists():
        raise FileNotFoundError("모델 매니페스트가 없습니다. 먼저 `python -m ml.training.benchmark`를 실행하세요.")

    manifest = json.loads(MANIFEST_JSON_PATH.read_text(encoding="utf-8"))
    track_data_dirs = {
        "ulb_real_world": DATA_DIR / "ulb",
        "paysim_strict_pre_tx": DATA_DIR / "paysim",
        "paysim_behavior_only": DATA_DIR / "paysim",
    }

    report = {
        track: _explain_track(track, track_data_dirs[track], Path(info["best_gbdt_artifact"]))
        for track, info in manifest.items()
    }

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    EXPLAIN_JSON_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[완료] SHAP·PSI 리포트 JSON 저장: {EXPLAIN_JSON_PATH}")


if __name__ == "__main__":
    main()
