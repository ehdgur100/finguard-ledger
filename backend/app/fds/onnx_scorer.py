"""Phase 2·5 ONNX 모델을 실시간 단건(batch=1) 결제선에서 추론·보정·설명(SHAP)하는 스코어러.

- 단일 스레드 ONNX Runtime 세션으로 p99 0.1ms 수준의 단건 추론을 제공합니다.
- `paysim_behavior_calibrator.json`이 있으면 NumPy만으로 Platt/Isotonic 확률 보정을 적용합니다.
- `best_paysim_behavior.joblib`과 `shap`이 있으면 거래별 실시간 TreeSHAP Top-5 기여도를 계산하고,
  없는 환경(CI 등)에서는 결정적 피처 편차 기여도로 폴백합니다.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from app.fds.features import FeatureVector

# paysim_behavior_only 우승 GBDT 모델이 학습한 12개 피처 순서 (day_of_month 제외)
BEHAVIOR_ONNX_FEATURES = [
    "type_is_transfer",
    "amount",
    "amount_log1p",
    "hour_of_day",
    "is_night_hour",
    "hour_sin",
    "hour_cos",
    "orig_prior_tx_count",
    "dest_prior_tx_count",
    "dest_prior_amount_sum_log1p",
    "dest_prior_mean_amount_log1p",
    "amount_vs_train_type_median",
]

FEATURE_LABELS_KO: dict[str, str] = {
    "type_is_transfer": "송금 유형 여부",
    "amount": "송금 금액(원)",
    "amount_log1p": "송금 금액(로그)",
    "hour_of_day": "거래 시각(시)",
    "is_night_hour": "심야 거래 여부",
    "hour_sin": "시간 주기(sin)",
    "hour_cos": "시간 주기(cos)",
    "orig_prior_tx_count": "송금인 누적 거래수",
    "dest_prior_tx_count": "수취인 누적 거래수",
    "dest_prior_amount_sum_log1p": "수취인 누적 입금액(로그)",
    "dest_prior_mean_amount_log1p": "수취인 평균 입금액(로그)",
    "amount_vs_train_type_median": "중앙값 대비 금액 배수",
}

DEFAULT_TRAIN_TRANSFER_MEDIAN = 441_368.72


def _extract_positive_shap(raw: Any) -> np.ndarray:
    if isinstance(raw, list):
        arr = np.asarray(raw[1] if len(raw) > 1 else raw[0], dtype=np.float64)
    else:
        arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim == 3:
        return arr[0, :, 1]
    if arr.ndim == 2:
        return arr[0]
    return arr.reshape(-1)


class OnnxRiskScorer:
    """ONNX Runtime 단일 스레드 추론기 + 확률 보정 + 거래별 TreeSHAP 설명기."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        calibrator_path: str | Path | None = None,
        shap_bundle_path: str | Path | None = None,
    ) -> None:
        import onnxruntime as ort

        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"ONNX 모델 파일을 찾을 수 없습니다: {self.model_path}")

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(self.model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._input_name = self._session.get_inputs()[0].name
        self._last_latency_ms: float = 0.0

        models_dir = self.model_path.parent
        cal_file = Path(calibrator_path) if calibrator_path is not None else models_dir / "paysim_behavior_calibrator.json"
        self._calibrator: dict[str, Any] = {"method": "raw"}
        if cal_file.is_file():
            try:
                loaded = json.loads(cal_file.read_text(encoding="utf-8"))
                if isinstance(loaded, dict) and loaded.get("method") in ("raw", "platt", "beta", "isotonic"):
                    self._calibrator = loaded
            except Exception:
                self._calibrator = {"method": "raw"}

        self._shap_bundle_path = (
            Path(shap_bundle_path) if shap_bundle_path is not None else models_dir / "best_paysim_behavior.joblib"
        )
        self._shap_explainer: Any | None = None
        self._shap_init_attempted = False

    def _ensure_shap_explainer(self) -> Any | None:
        if self._shap_init_attempted:
            return self._shap_explainer
        self._shap_init_attempted = True
        if not self._shap_bundle_path.is_file():
            return None
        try:
            import joblib
            import shap

            bundle = joblib.load(self._shap_bundle_path)
            if list(bundle.get("feature_cols", [])) != BEHAVIOR_ONNX_FEATURES:
                return None
            self._shap_explainer = shap.TreeExplainer(bundle["model"])
        except Exception:
            self._shap_explainer = None
        return self._shap_explainer

    def _to_vector(self, features: FeatureVector) -> np.ndarray:
        """실시간 FeatureVector를 12차원 float32 배열로 변환합니다."""
        hour = float(features.hour_kst)
        hour_rad = 2.0 * math.pi * hour / 24.0
        amt = float(features.amount_minor)
        prior_cnt = float(features.prior_tx_count)
        dest_cnt = float(getattr(features, "dest_prior_tx_count", 0))
        dest_sum = float(getattr(features, "dest_prior_amount_sum", 0))
        dest_mean = float(getattr(features, "dest_prior_mean_amount", 0.0))

        row = [
            1.0,
            amt,
            math.log1p(max(0.0, amt)),
            hour,
            float(features.is_night_hour),
            math.sin(hour_rad),
            math.cos(hour_rad),
            prior_cnt,
            dest_cnt,
            math.log1p(max(0.0, dest_sum)),
            math.log1p(max(0.0, dest_mean)),
            min(100.0, max(0.0, amt / DEFAULT_TRAIN_TRANSFER_MEDIAN)),
        ]
        return np.asarray([row], dtype=np.float32)

    def _extract_prob(self, outputs: list[Any]) -> float:
        prob_out = outputs[1] if len(outputs) > 1 else outputs[0]
        if isinstance(prob_out, list) and prob_out and isinstance(prob_out[0], dict):
            return float(prob_out[0][1])
        arr = np.asarray(prob_out, dtype=np.float32)
        if arr.ndim == 2 and arr.shape[1] >= 2:
            return float(arr[0, 1])
        return float(arr.reshape(-1)[0])

    def _calibrate_prob(self, raw_prob: float) -> float:
        p = max(0.0, min(1.0, float(raw_prob)))
        method = self._calibrator.get("method", "raw")
        eps = 1e-6
        if method == "platt":
            pc = min(1.0 - eps, max(eps, p))
            logit = math.log(pc / (1.0 - pc))
            z = float(self._calibrator["coef"]) * logit + float(self._calibrator["intercept"])
            z = max(-30.0, min(30.0, z))
            return float(1.0 / (1.0 + math.exp(-z)))
        if method == "beta":
            pc = min(1.0 - eps, max(eps, p))
            z = (
                float(self._calibrator["a"]) * math.log(pc)
                + float(self._calibrator["b"]) * (-math.log(1.0 - pc))
                + float(self._calibrator["intercept"])
            )
            z = max(-30.0, min(30.0, z))
            return float(1.0 / (1.0 + math.exp(-z)))
        if method == "isotonic":
            xs = np.asarray(self._calibrator["x_thresholds"], dtype=np.float64)
            ys = np.asarray(self._calibrator["y_thresholds"], dtype=np.float64)
            return float(np.clip(np.interp(p, xs, ys), 0.0, 1.0))
        return p

    def _prob_to_risk_score(self, cal_prob: float) -> int:
        """불균형 사기 확률(기저율 ~0.13%)을 운영 임계치 기준 0~100 위험 점수로 단조 매핑합니다."""
        def _logit(x: float) -> float:
            xc = min(1.0 - 1e-6, max(1e-6, float(x)))
            return math.log(xc / (1.0 - xc))

        base_rate = float(self._calibrator.get("base_rate", 0.0013))
        thr_cost = max(base_rate * 1.5, float(self._calibrator.get("threshold_cost", 0.015)))
        thr_f1 = max(thr_cost * 1.5, float(self._calibrator.get("threshold_f1", 0.15)))
        high_p = max(thr_f1 + 0.05, 0.95)
        anchors_x = [_logit(1e-5), _logit(base_rate), _logit(thr_cost), _logit(thr_f1), _logit(high_p)]
        anchors_y = [0.0, 10.0, 55.0, 85.0, 99.0]
        score = float(np.interp(_logit(cal_prob), anchors_x, anchors_y))
        return int(round(max(0.0, min(100.0, score))))

    def predict_proba_detail(self, features: FeatureVector) -> dict[str, Any]:
        """단건 추론 원본 확률, 보정 확률, 임계치 앵커 기반 0~100 점수, 지연시간을 반환합니다."""
        vec = self._to_vector(features)
        t0 = time.perf_counter()
        outputs = self._session.run(None, {self._input_name: vec})
        self._last_latency_ms = (time.perf_counter() - t0) * 1000.0
        raw_prob = max(0.0, min(1.0, self._extract_prob(outputs)))
        cal_prob = self._calibrate_prob(raw_prob)
        thr_cost = float(self._calibrator.get("threshold_cost", 0.015))
        return {
            "raw_prob": round(raw_prob, 6),
            "calibrated_prob": round(cal_prob, 6),
            "threshold_cost": round(thr_cost, 6),
            "score": self._prob_to_risk_score(cal_prob),
            "latency_ms": round(self._last_latency_ms, 4),
            "calibrator_method": str(self._calibrator.get("method", "raw")),
            "vector": vec,
        }

    def score(self, features: FeatureVector) -> int:
        """0~100 범위의 임계치 앵커 기반 ONNX 모델 이상거래 점수를 반환합니다."""
        return int(self.predict_proba_detail(features)["score"])

    def explain_local(self, features: FeatureVector, *, top_k: int = 5) -> dict[str, Any]:
        """거래 1건에 대한 보정 확률 및 상위 기여 피처(TreeSHAP 또는 편차 폴백)를 반환합니다."""
        detail = self.predict_proba_detail(features)
        vec = detail["vector"]
        row_vals = vec[0]

        explainer = self._ensure_shap_explainer()
        method = "feature_deviation"
        attribs: np.ndarray | None = None
        if explainer is not None:
            try:
                sv = explainer.shap_values(vec)
                parsed = _extract_positive_shap(sv)
                if parsed.shape[0] == len(BEHAVIOR_ONNX_FEATURES) and np.all(np.isfinite(parsed)):
                    attribs = parsed
                    method = "tree_shap"
            except Exception:
                attribs = None

        if attribs is None:
            # 폴백: 휴리스틱 표준 편차 기반 기여도
            fallback_scores = np.array(
                [
                    0.05,
                    0.0,
                    max(0.0, (row_vals[2] - 12.5) * 0.25),
                    0.0,
                    row_vals[4] * 0.9,
                    row_vals[5] * 0.15,
                    -row_vals[6] * 0.1,
                    -min(1.0, row_vals[7] * 0.08),
                    -min(1.0, row_vals[8] * 0.08),
                    -min(0.8, max(0.0, (row_vals[9] - 12.0) * 0.05)),
                    -min(0.6, max(0.0, (row_vals[10] - 12.0) * 0.05)),
                    min(3.0, max(-0.4, (row_vals[11] - 1.0) * 0.35)),
                ],
                dtype=np.float64,
            )
            attribs = fallback_scores

        order = np.argsort(np.abs(attribs))[::-1][:top_k]
        top_contributors = [
            {
                "feature": BEHAVIOR_ONNX_FEATURES[int(i)],
                "label": FEATURE_LABELS_KO.get(BEHAVIOR_ONNX_FEATURES[int(i)], BEHAVIOR_ONNX_FEATURES[int(i)]),
                "value": round(float(row_vals[int(i)]), 4),
                "contribution": round(float(attribs[int(i)]), 5),
            }
            for i in order
        ]
        return {
            "method": method,
            "model_file": self.model_path.name,
            "raw_prob": detail["raw_prob"],
            "calibrated_prob": detail["calibrated_prob"],
            "threshold_cost": detail["threshold_cost"],
            "calibrator_method": detail["calibrator_method"],
            "score": detail["score"],
            "latency_ms": detail["latency_ms"],
            "top_contributors": top_contributors,
        }

    def metadata(self) -> dict[str, Any]:
        return {
            "runtime": "ONNX Runtime (CPU, single-thread)",
            "model_file": self.model_path.name,
            "calibrator_method": str(self._calibrator.get("method", "raw")),
            "shap_available": self._shap_bundle_path.is_file(),
            "features": BEHAVIOR_ONNX_FEATURES,
            "last_latency_ms": round(self._last_latency_ms, 4),
        }
