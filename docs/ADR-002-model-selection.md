# ADR-002: 이상거래 탐지(FDS) 모델 및 서빙 런타임 선정

- 상태: 채택 (Phase 2)
- 참고 자료: [`docs/BENCHMARK-phase2-report.md`](./BENCHMARK-phase2-report.md), [`docs/artifacts/phase2_benchmark_results.json`](./artifacts/phase2_benchmark_results.json), [`docs/artifacts/phase2_serving_benchmark.json`](./artifacts/phase2_serving_benchmark.json), [`docs/artifacts/phase2_explain_and_drift.json`](./artifacts/phase2_explain_and_drift.json)

## 1. 배경

v1은 `IsolationForest`(30%)와 정적 룰(70%) 조합이었습니다. Phase 2에서 실제 카드 거래(ULB)로 측정해 보니 `IsolationForest` 단독 PR-AUC는 0.06461, 단건 p99는 15.542ms로 성능과 속도 모두 부족했습니다. 비교 수치를 근거로 Phase 3 분산 서빙에 올릴 모델과 런타임을 정합니다.

## 2. 결정 사항

### 1) 주력 모델: GBDT (`XGBoost` / `CatBoost`)
- 실제 거래(`ulb_real_world`): `XGBoost` (VAL PR-AUC 0.78978, TEST PR-AUC 0.79646, ROC-AUC 0.98163, 단건 ONNX 0.115ms).
- 행동/원장 패턴(`paysim_behavior_only`): `CatBoost` (VAL PR-AUC 0.35947, TEST PR-AUC 0.52917, Recall@FPR=1% 0.6012, 단건 ONNX 0.111ms).
- `PyTorch TabularResNet`을 1차 주력으로 두지 않은 이유: ULB TEST PR-AUC(0.80826)와 비용(288.79)은 좋았으나 VAL PR-AUC(0.75669) 변동이 더 컸고, CPU 운영과 `SHAP TreeExplainer` 적용 면에서 GBDT가 다루기 편했습니다. `notebooks/train_pytorch_gpu.ipynb`는 GPU 환경에서의 챌린저 모델 실험용으로 남겨 둡니다.

### 2) 실시간 추론 런타임: `ONNX Runtime` (`batch=1`)
- Python Native 대비 최대 오차가 `1e-7` 수준으로 같으면서 단건 p99가 3.38x ~ 11.86x 빨랐습니다 (0.044ms ~ 0.176ms).
- 학습 라이브러리가 달라도 추론 서버는 `onnxruntime` 하나로 통일할 수 있습니다.
- 야간 대량 재채점(`batch=512+`)에서는 단일 스레드 ONNX보다 멀티스레드 Native GBDT가 빨랐으므로, 단건 실시간 경로와 배치 경로를 나눠서 씁니다.

### 3) 적용할 4단계 구조
1. Rule Guardrail: 제재 계좌, 한도 초과 등 명확한 규칙 먼저 차단.
2. 지도 학습 GBDT (`ONNX Runtime`): 과거 행동과 거래 패턴 기반 리스크 점수 계산 (0.04~0.12ms).
3. 비지도 보조 모델 (`IsolationForest`): 라벨이 없는 새 패턴의 보조 신호로만 사용 (단독 차단 없음).
4. SHAP 설명 및 PSI 감시: `HOLD`/`BLOCK` 건에 한해 비동기로 Top-5 SHAP 사유를 남기고, 점수 PSI가 0.25 이상(PaySim 실측 0.33748)이면 재학습과 임계치 재보정을 수행합니다.

## 3. 후속 작업 (Phase 3 연계)
- `day_of_month`처럼 시간순 분할에서 값이 계속 한쪽으로 흐르는 절대 날짜 피처는 운영 입력에서 빼고 순환/상대 시간 피처만 유지합니다.
- `LightGBM` 튜닝 시 `scale_pos_weight`도 Optuna 탐색 범위에 넣습니다.
- Phase 3에서는 Docker Compose 환경에서 SQLite vs PostgreSQL, DB 집계 vs Redis 피처 스토어, 동기 처리 vs Redpanda(Kafka) 비동기 처리를 부하 테스트로 비교합니다.
