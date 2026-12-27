"""우승 GBDT 모델 및 PyTorch 모델의 ONNX 변환 · 수치 동등성 검증 · 레이턴시 비교 스크립트.

실행 예시:
    python -m ml.serving.export_onnx

왜 ONNX Runtime 비교가 필요한가요?
- 학습 프레임워크(LightGBM/XGBoost/CatBoost/PyTorch)가 서로 달라도
  단일 `onnxruntime` 추론 엔진으로 통일하면 배포 의존성이 가벼워지고,
  단건 실시간 결제선(batch=1)에서의 p99 지연시간 차이를 정량적으로 확인할 수 있습니다.
"""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd

from ml.training.pytorch_model import PyTorchFraudClassifier

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data" / "processed"
MODELS_DIR = REPO_ROOT / "models"
ARTIFACTS_DIR = REPO_ROOT / "docs" / "artifacts"
MANIFEST_JSON_PATH = MODELS_DIR / "registry_manifest.json"
BENCHMARK_JSON_PATH = ARTIFACTS_DIR / "phase2_benchmark_results.json"
SERVING_JSON_PATH = ARTIFACTS_DIR / "phase2_serving_benchmark.json"


def _export_gbdt_to_onnx(model_name: str, model: Any, n_features: int, onnx_path: Path) -> None:
    """LightGBM / XGBoost / CatBoost 우승 모델을 단일 ONNX 파일로 변환합니다."""
    onnx_path.parent.mkdir(parents=True, exist_ok=True)

    if model_name == "catboost":
        # CatBoost는 공식 네이티브 ONNX 익스포터를 제공합니다.
        model.save_model(str(onnx_path), format="onnx")
        return

    from onnxmltools import convert_lightgbm, convert_xgboost
    from onnxmltools.convert.common.data_types import FloatTensorType

    initial_types = [("float_input", FloatTensorType([None, n_features]))]

    if model_name == "lightgbm":
        # LightGBM은 onnxmltools 최신 버전에서 zipmap=False 인자를 직접 받지 않으므로 기본 옵션으로 변환합니다.
        onnx_model = convert_lightgbm(
            model,
            initial_types=initial_types,
            target_opset=15,
        )
        onnx_path.write_bytes(onnx_model.SerializeToString())
        return

    if model_name == "xgboost":
        # XGBoost는 feature_name이 f0..fN 형식이어야 onnxmltools가 안전하게 매핑합니다.
        # (onnxmltools 1.17 convert_xgboost는 zipmap 인자 없이도 float32 [N, 2] 확률 텐서를 출력합니다.)
        cloned = copy.deepcopy(model)
        booster = cloned.get_booster()
        booster.feature_names = [f"f{i}" for i in range(n_features)]
        onnx_model = convert_xgboost(
            cloned,
            initial_types=initial_types,
            target_opset=15,
        )
        onnx_path.write_bytes(onnx_model.SerializeToString())
        return

    raise ValueError(f"ONNX 변환을 지원하지 않는 GBDT 모델입니다: {model_name}")


def _extract_ort_positive_proba(outputs: list[Any]) -> np.ndarray:
    """ONNX Runtime 출력에서 클래스 1(사기) 확률 배열을 안정적으로 꺼냅니다."""
    # 확률 출력 텐서는 보통 두 번째 출력(outputs[1])에 위치합니다.
    prob_out = outputs[1] if len(outputs) > 1 else outputs[0]
    if isinstance(prob_out, list) and prob_out and isinstance(prob_out[0], dict):
        return np.asarray([row[1] for row in prob_out], dtype=np.float32)
    arr = np.asarray(prob_out, dtype=np.float32)
    if arr.ndim == 2 and arr.shape[1] >= 2:
        return arr[:, 1]
    return arr.reshape(-1)


def _benchmark_native_vs_onnx(
    *,
    label: str,
    model_name: str,
    native_predict_fn: Any,
    onnx_path: Path,
    X_sample: np.ndarray,
    single_iters: int = 1000,
    batch_iters: int = 100,
) -> dict[str, Any]:
    """수치 동등성(max_abs_diff)과 단건(batch=1)·마이크로배치(batch=512) 속도를 비교합니다."""
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess_opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    X_eval = np.asarray(X_sample[:1000], dtype=np.float32)
    native_probs = np.asarray(native_predict_fn(X_eval), dtype=np.float32).reshape(-1)
    onnx_probs = _extract_ort_positive_proba(session.run(None, {input_name: X_eval}))
    max_abs_diff = float(np.max(np.abs(native_probs - onnx_probs)))

    # 1) 단건 실시간 추론 지연시간 (batch=1)
    for i in range(30):
        x1 = X_eval[i % len(X_eval) : (i % len(X_eval)) + 1]
        native_predict_fn(x1)
        session.run(None, {input_name: x1})

    native_lat: list[float] = []
    onnx_lat: list[float] = []
    for i in range(single_iters):
        x1 = X_eval[i % len(X_eval) : (i % len(X_eval)) + 1]
        t0 = time.perf_counter()
        native_predict_fn(x1)
        native_lat.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        session.run(None, {input_name: x1})
        onnx_lat.append((time.perf_counter() - t1) * 1000.0)

    nat_arr = np.asarray(native_lat, dtype=np.float64)
    ort_arr = np.asarray(onnx_lat, dtype=np.float64)

    # 2) 마이크로배치 처리량 (batch=512)
    batch_x = X_eval[:512]
    t0 = time.perf_counter()
    for _ in range(batch_iters):
        native_predict_fn(batch_x)
    nat_batch_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    for _ in range(batch_iters):
        session.run(None, {input_name: batch_x})
    ort_batch_sec = time.perf_counter() - t1

    total_rows = 512 * batch_iters
    nat_rps = total_rows / max(1e-9, nat_batch_sec)
    ort_rps = total_rows / max(1e-9, ort_batch_sec)
    nat_p99 = float(np.percentile(nat_arr, 99))
    ort_p99 = float(np.percentile(ort_arr, 99))

    result = {
        "track": label,
        "model_name": model_name,
        "onnx_file": str(onnx_path.relative_to(REPO_ROOT)),
        "onnx_size_kb": round(onnx_path.stat().st_size / 1024.0, 2),
        "max_abs_diff_vs_native": round(max_abs_diff, 7),
        "parity_passed": max_abs_diff < 1e-4,
        "single_row_native": {
            "p50_ms": round(float(np.percentile(nat_arr, 50)), 4),
            "p95_ms": round(float(np.percentile(nat_arr, 95)), 4),
            "p99_ms": round(nat_p99, 4),
        },
        "single_row_onnx": {
            "p50_ms": round(float(np.percentile(ort_arr, 50)), 4),
            "p95_ms": round(float(np.percentile(ort_arr, 95)), 4),
            "p99_ms": round(ort_p99, 4),
        },
        "single_p99_speedup": round(nat_p99 / max(1e-9, ort_p99), 2),
        "batch512_native_rows_per_sec": round(nat_rps, 1),
        "batch512_onnx_rows_per_sec": round(ort_rps, 1),
        "batch512_speedup": round(ort_rps / max(1e-9, nat_rps), 2),
    }

    print(
        f"  [{label:22s} | {model_name:10s}] diff={max_abs_diff:.2e} "
        f"| 단건 p99: Native {nat_p99:.4f}ms -> ONNX {ort_p99:.4f}ms ({result['single_p99_speedup']}x) "
        f"| 배치512: {ort_rps:,.0f} rows/s ({result['batch512_speedup']}x)"
    )
    return result


def main() -> None:
    if not MANIFEST_JSON_PATH.exists():
        raise FileNotFoundError("모델 매니페스트가 없습니다. 먼저 `python -m ml.training.benchmark`를 실행하세요.")

    manifest = json.loads(MANIFEST_JSON_PATH.read_text(encoding="utf-8"))
    serving_results: dict[str, Any] = {}

    track_data_dirs = {
        "ulb_real_world": DATA_DIR / "ulb",
        "paysim_strict_pre_tx": DATA_DIR / "paysim",
        "paysim_behavior_only": DATA_DIR / "paysim",
    }

    print("[ONNX] 우승 모델 ONNX 변환 및 Python Native vs ONNX Runtime 비교 시작...")
    for track_name, info in manifest.items():
        bundle = joblib.load(info["best_gbdt_artifact"])
        model = bundle["model"]
        model_name = bundle["model_name"]
        feat_cols = bundle["feature_cols"]

        X_test = pd.read_parquet(
            track_data_dirs[track_name] / "test.parquet",
            columns=feat_cols,
        ).to_numpy(dtype=np.float32)

        onnx_path = MODELS_DIR / f"{track_name}__{model_name}.onnx"
        _export_gbdt_to_onnx(model_name, model, len(feat_cols), onnx_path)

        res = _benchmark_native_vs_onnx(
            label=track_name,
            model_name=model_name,
            native_predict_fn=lambda x, m=model: m.predict_proba(x)[:, 1],
            onnx_path=onnx_path,
            X_sample=X_test,
        )
        serving_results[track_name] = res

    # ULB PyTorch TabularResNet도 함께 ONNX 변환·속도 비교
    ulb_pt_path = manifest["ulb_real_world"].get("pytorch_artifact")
    if ulb_pt_path and Path(ulb_pt_path).exists():
        pt_clf = PyTorchFraudClassifier.load(Path(ulb_pt_path), device="cpu")
        pt_onnx_path = MODELS_DIR / "ulb_real_world__pytorch_tabular_resnet.onnx"
        pt_clf.export_onnx(pt_onnx_path)
        X_ulb_test = pd.read_parquet(
            DATA_DIR / "ulb" / "test.parquet",
            columns=manifest["ulb_real_world"]["feature_cols"],
        ).to_numpy(dtype=np.float32)
        serving_results["ulb_pytorch_tabular_resnet"] = _benchmark_native_vs_onnx(
            label="ulb_pytorch",
            model_name="pytorch_tabular_resnet",
            native_predict_fn=lambda x, c=pt_clf: c.predict_proba(x),
            onnx_path=pt_onnx_path,
            X_sample=X_ulb_test,
            single_iters=600,
            batch_iters=60,
        )

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    SERVING_JSON_PATH.write_text(
        json.dumps(serving_results, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    if BENCHMARK_JSON_PATH.exists():
        bench = json.loads(BENCHMARK_JSON_PATH.read_text(encoding="utf-8"))
        bench["serving_onnx_benchmark"] = serving_results
        BENCHMARK_JSON_PATH.write_text(
            json.dumps(bench, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    print(f"[완료] ONNX 서빙 벤치마크 결과 저장: {SERVING_JSON_PATH}")


if __name__ == "__main__":
    main()
