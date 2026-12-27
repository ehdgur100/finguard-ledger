"""Phase 2 ONNX 모델을 실시간 단건(batch=1) 결제선에서 추론하는 스코어러.

ADR-002에서 측정한 것처럼 단건 추론(batch=1)은 단일 스레드 ONNX Runtime 세션이
Python Native 호출 오버헤드를 줄여 p99 지연시간이 3.3x~11.8x 짧습니다.
`onnxruntime`이나 모델 파일이 없는 환경에서는 None으로 비활성화되어 기존 동작을 유지합니다.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from app.fds.features import FeatureVector

# paysim_behavior_only__catboost.onnx가 학습한 13개 피처 순서와 동일하게 유지합니다.
BEHAVIOR_ONNX_FEATURES = [
    "type_is_transfer",
    "amount",
    "amount_log1p",
    "hour_of_day",
    "is_night_hour",
    "day_of_month",
    "hour_sin",
    "hour_cos",
    "orig_prior_tx_count",
    "dest_prior_tx_count",
    "dest_prior_amount_sum_log1p",
    "dest_prior_mean_amount_log1p",
    "amount_vs_train_type_median",
]

# PaySim Train 분할의 TRANSFER 중앙값(단위 보정용 기준값)
DEFAULT_TRAIN_TRANSFER_MEDIAN = 441_368.72


class OnnxRiskScorer:
    """ONNX Runtime 단일 스레드 세션을 감싼 경량 추론기."""

    def __init__(self, model_path: str | Path) -> None:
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

    def _to_vector(self, features: FeatureVector) -> np.ndarray:
        """실시간 FeatureVector를 13차원 float32 배열로 변환합니다."""
        hour = float(features.hour_kst)
        hour_rad = 2.0 * math.pi * hour / 24.0
        amt = float(features.amount_minor)
        prior_cnt = float(features.prior_tx_count)
        prior_mean = float(features.prior_mean_amount) if features.prior_mean_amount > 0 else amt
        prior_sum = prior_mean * prior_cnt

        row = [
            1.0,  # 송금 요청(TRANSFER)
            amt,
            math.log1p(max(0.0, amt)),
            hour,
            float(features.is_night_hour),
            15.0,  # 운영 중 절대 날짜 드리프트를 피하기 위한 중간값 고정
            math.sin(hour_rad),
            math.cos(hour_rad),
            prior_cnt,
            prior_cnt * 0.5,
            math.log1p(max(0.0, prior_sum * 0.5)),
            math.log1p(max(0.0, prior_mean)),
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

    def score(self, features: FeatureVector) -> int:
        """0~100 범위의 ONNX 모델 이상거래 점수를 반환합니다."""
        vec = self._to_vector(features)
        t0 = time.perf_counter()
        outputs = self._session.run(None, {self._input_name: vec})
        self._last_latency_ms = (time.perf_counter() - t0) * 1000.0
        prob = max(0.0, min(1.0, self._extract_prob(outputs)))
        return int(round(prob * 100.0))

    def metadata(self) -> dict[str, Any]:
        return {
            "runtime": "ONNX Runtime (CPU, single-thread)",
            "model_file": self.model_path.name,
            "features": BEHAVIOR_ONNX_FEATURES,
            "last_latency_ms": round(self._last_latency_ms, 4),
        }
