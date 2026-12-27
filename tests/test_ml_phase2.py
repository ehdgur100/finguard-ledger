"""Phase 2 평가 지표·PSI 드리프트·PyTorch·ONNX 동등성 및 아티팩트 무결성 테스트."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd
import pytest

from ml.evaluation.drift import classify_psi_status, compute_psi
from ml.evaluation.metrics import compute_classification_metrics, find_optimal_thresholds
from ml.training.pytorch_model import PyTorchFraudClassifier

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = REPO_ROOT / "models"
ARTIFACTS_DIR = REPO_ROOT / "docs" / "artifacts"


def test_metrics_and_threshold_selection():
    """잘 분리된 합성 예측 점수에서 PR-AUC·Recall@FPR=1%·비용 계산이 정확한지 확인합니다."""
    y_true = np.array([0] * 100 + [1] * 20, dtype=np.int8)
    y_score = np.concatenate(
        [np.linspace(0.01, 0.25, 100), np.linspace(0.75, 0.99, 20)]
    )
    thrs = find_optimal_thresholds(y_true, y_score, cost_fn=100.0, cost_fp=5.0)
    metrics = compute_classification_metrics(
        y_true,
        y_score,
        threshold_f1=thrs["threshold_f1"],
        threshold_cost=thrs["threshold_cost"],
        cost_fn=100.0,
        cost_fp=5.0,
    )
    assert metrics["pr_auc"] == pytest.approx(1.0)
    assert metrics["roc_auc"] == pytest.approx(1.0)
    assert metrics["recall_at_fpr_1pct"] == pytest.approx(1.0)
    assert metrics["expected_cost_per_10k_tx"] == pytest.approx(0.0)


def test_psi_drift_detection():
    """동일 분포는 PSI 낮음(안정), 크게 이동한 분포는 PSI 높음(드리프트 경보)으로 판별되는지 확인합니다."""
    rng = np.random.default_rng(7)
    base = rng.normal(0.0, 1.0, size=5000)
    same = rng.normal(0.0, 1.0, size=5000)
    shifted = rng.normal(1.8, 1.2, size=5000)

    psi_same = compute_psi(base, same)
    psi_shifted = compute_psi(base, shifted)

    assert psi_same < 0.05
    assert classify_psi_status(psi_same) == "안정"
    assert psi_shifted > 0.25
    assert classify_psi_status(psi_shifted) == "드리프트 경보"


def test_pytorch_fraud_classifier_probability_bounds():
    """PyTorch TabularResNet이 짧은 학습 후 (0, 1) 범위 확률을 정상 반환하는지 확인합니다."""
    rng = np.random.default_rng(42)
    X_tr = rng.normal(size=(240, 8)).astype(np.float32)
    y_tr = (X_tr[:, 0] + X_tr[:, 1] > 1.2).astype(np.int8)
    X_va = rng.normal(size=(80, 8)).astype(np.float32)
    y_va = (X_va[:, 0] + X_va[:, 1] > 1.2).astype(np.int8)

    clf = PyTorchFraudClassifier(in_features=8, hidden_dim=32, epochs=2, batch_size=64, device="cpu")
    clf.fit(X_tr, y_tr, X_va, y_va, verbose=False)
    probs = clf.predict_proba(X_va)

    assert probs.shape == (80,)
    assert np.all(np.isfinite(probs))
    assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_phase2_artifacts_and_onnx_parity():
    """생성된 벤치마크 JSON·ONNX 모델의 존재 여부와 Native 대비 수치 동등성(< 1e-4)을 검증합니다."""
    bench_path = ARTIFACTS_DIR / "phase2_benchmark_results.json"
    serving_path = ARTIFACTS_DIR / "phase2_serving_benchmark.json"
    explain_path = ARTIFACTS_DIR / "phase2_explain_and_drift.json"

    if not bench_path.exists():
        pytest.skip("Phase 2 벤치마크 아티팩트가 아직 생성되지 않았습니다.")

    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    for track_key in ("ulb_real_world", "paysim_strict_pre_tx", "paysim_behavior_only"):
        assert track_key in bench["tracks"]
        models = bench["tracks"][track_key]["models"]
        assert len(models) >= 6
        for m in models:
            assert np.isfinite(m["pr_auc"])
            assert 0.0 <= m["pr_auc"] <= 1.0
            assert np.isfinite(m["roc_auc"])

    manifest_path = MODELS_DIR / "registry_manifest.json"
    if serving_path.exists() and manifest_path.exists():
        serving = json.loads(serving_path.read_text(encoding="utf-8"))
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for track_key in ("ulb_real_world", "paysim_strict_pre_tx", "paysim_behavior_only"):
            info = serving[track_key]
            assert info["parity_passed"] is True
            assert info["max_abs_diff_vs_native"] < 1e-4

            # 실제 ONNX 파일 및 테스트 분할이 모두 있을 때 단건 추론 동등성을 재확인합니다.
            onnx_file = REPO_ROOT / info["onnx_file"]
            artifact_file = REPO_ROOT / manifest[track_key]["best_gbdt_artifact"]
            data_dir = REPO_ROOT / "data" / "processed" / ("ulb" if track_key == "ulb_real_world" else "paysim")
            test_pq = data_dir / "test.parquet"
            if not (onnx_file.exists() and artifact_file.exists() and test_pq.exists()):
                continue

            bundle = joblib.load(artifact_file)
            X_small = pd.read_parquet(test_pq, columns=bundle["feature_cols"]).iloc[:20].to_numpy(np.float32)

            sess = ort.InferenceSession(str(onnx_file), providers=["CPUExecutionProvider"])
            inp_name = sess.get_inputs()[0].name
            from ml.serving.export_onnx import _extract_ort_positive_proba

            outputs = sess.run(None, {inp_name: X_small})
            onnx_p = _extract_ort_positive_proba(outputs)
            nat_p = bundle["model"].predict_proba(X_small)[:, 1]
            assert float(np.max(np.abs(onnx_p - nat_p))) < 1e-4

    if explain_path.exists():
        explain = json.loads(explain_path.read_text(encoding="utf-8"))
        for track_key in ("ulb_real_world", "paysim_strict_pre_tx", "paysim_behavior_only"):
            assert len(explain[track_key]["global_top_10_shap"]) == 10
            assert "prediction_score_psi" in explain[track_key]["drift_audit"]
