"""IEEE-CIS 실제 전자상거래 결제 사기(Vesta Corp, 590,540건) ONNX 실시간 추론·보정·설명기.

git으로 추적하지 않는 `models/ieee_cis__*.onnx`가 없는 환경(CI 등)에서는
`sample_ieee_transactions.json`의 캐시 보정 확률과 사전 계산 TreeSHAP 기여도로 안전하게 폴백합니다.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from app.config import BASE_DIR

DEFAULT_SAMPLE_PATH = Path(__file__).resolve().parents[1] / "data" / "sample_ieee_transactions.json"
DEFAULT_MODELS_DIR = BASE_DIR / "models"


def _apply_calibrator(raw_prob: float, cal: dict[str, Any]) -> float:
    p = max(0.0, min(1.0, float(raw_prob)))
    method = str(cal.get("method", "raw"))
    eps = 1e-6
    pc = min(1.0 - eps, max(eps, p))
    if method == "platt":
        logit = math.log(pc / (1.0 - pc))
        z = max(-30.0, min(30.0, float(cal["coef"]) * logit + float(cal["intercept"])))
        return float(1.0 / (1.0 + math.exp(-z)))
    if method == "beta":
        z = max(
            -30.0,
            min(
                30.0,
                float(cal["a"]) * math.log(pc)
                + float(cal["b"]) * (-math.log(1.0 - pc))
                + float(cal["intercept"]),
            ),
        )
        return float(1.0 / (1.0 + math.exp(-z)))
    return p


class IeeeCisScorer:
    """IEEE-CIS 테스트 실거래 샘플 ONNX Runtime 단건 추론 및 보정·SHAP 응답기."""

    def __init__(
        self,
        *,
        sample_path: Path | None = None,
        models_dir: Path | None = None,
    ) -> None:
        self.sample_path = sample_path or DEFAULT_SAMPLE_PATH
        self.models_dir = models_dir or DEFAULT_MODELS_DIR
        self._samples: list[dict[str, Any]] = []
        self._sample_map: dict[str, dict[str, Any]] = {}
        self._feature_cols: list[str] = []
        self._calibrator: dict[str, Any] = {"method": "raw"}
        self._model_name = "unavailable"
        self._onnx_file = ""
        self._session: Any | None = None
        self._input_name = ""

        if not self.sample_path.is_file():
            return

        payload = json.loads(self.sample_path.read_text(encoding="utf-8"))
        self._model_name = str(payload.get("model_name", "unknown"))
        self._onnx_file = str(payload.get("onnx_file", ""))
        self._calibrator = dict(payload.get("calibrator", {"method": "raw"}))
        self._feature_cols = list(payload.get("feature_cols", []))
        self._samples = list(payload.get("samples", []))
        self._sample_map = {str(s["sample_id"]): s for s in self._samples}

        onnx_path = self.models_dir / Path(self._onnx_file).name if self._onnx_file else None
        if onnx_path and onnx_path.is_file():
            try:
                import onnxruntime as ort

                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 1
                opts.inter_op_num_threads = 1
                self._session = ort.InferenceSession(
                    str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
                )
                self._input_name = self._session.get_inputs()[0].name
            except Exception:
                self._session = None

    def available(self) -> bool:
        return bool(self._samples)

    def onnx_loaded(self) -> bool:
        return self._session is not None

    def list_samples(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for s in self._samples:
            out.append(
                {
                    "sample_id": s["sample_id"],
                    "group_tag": s["group_tag"],
                    "true_fraud": int(s["true_fraud"]),
                    "amount_usd": float(s["amount_usd"]),
                    "product_cd": s["product_cd"],
                    "card_network": s["card_network"],
                    "email_domain": s["email_domain"],
                    "device_type": s["device_type"],
                    "cached_cal_prob": float(s["cached_cal_prob"]),
                }
            )
        return out

    def score_sample(self, sample_id: str) -> dict[str, Any]:
        sample = self._sample_map.get(sample_id)
        if sample is None:
            raise KeyError(f"IEEE-CIS 샘플 거래를 찾을 수 없습니다: {sample_id}")

        t0 = time.perf_counter()
        if self._session is not None and self._feature_cols:
            vec = np.asarray(
                [[float(sample["features"].get(c, 0.0)) for c in self._feature_cols]],
                dtype=np.float32,
            )
            outputs = self._session.run(None, {self._input_name: vec})
            prob_out = outputs[1] if len(outputs) > 1 else outputs[0]
            if isinstance(prob_out, list) and prob_out and isinstance(prob_out[0], dict):
                raw_prob = float(prob_out[0][1])
            else:
                arr = np.asarray(prob_out, dtype=np.float32)
                raw_prob = float(arr[0, 1] if arr.ndim == 2 and arr.shape[1] >= 2 else arr.reshape(-1)[0])
            cal_prob = _apply_calibrator(raw_prob, self._calibrator)
            runtime = f"ONNX Runtime ({Path(self._onnx_file).name})"
        else:
            cal_prob = float(sample["cached_cal_prob"])
            raw_prob = cal_prob
            runtime = "Cached Baseline Fallback"

        latency_ms = (time.perf_counter() - t0) * 1000.0
        thr_cost = float(self._calibrator.get("threshold_cost", 0.02))
        thr_f1 = float(self._calibrator.get("threshold_f1", 0.35))
        if cal_prob >= thr_f1:
            decision = "BLOCK"
        elif cal_prob >= thr_cost:
            decision = "HOLD"
        else:
            decision = "APPROVE"

        return {
            "sample_id": sample["sample_id"],
            "group_tag": sample["group_tag"],
            "true_fraud": int(sample["true_fraud"]),
            "amount_usd": float(sample["amount_usd"]),
            "product_cd": sample["product_cd"],
            "card_network": sample["card_network"],
            "email_domain": sample["email_domain"],
            "device_type": sample["device_type"],
            "model_name": self._model_name,
            "calibrator_method": str(self._calibrator.get("method", "raw")),
            "raw_prob": round(raw_prob, 6),
            "calibrated_prob": round(cal_prob, 6),
            "threshold_cost": round(thr_cost, 6),
            "threshold_f1": round(thr_f1, 6),
            "decision": decision,
            "runtime": runtime,
            "latency_ms": round(latency_ms, 4),
            "top_contributors": sample.get("top_contributors", []),
        }
