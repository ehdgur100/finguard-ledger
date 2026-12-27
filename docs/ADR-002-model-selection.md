# ADR-002: 이상거래 탐지(FDS) 프로덕션 모델 및 서빙 런타임 선정

- **상태**: 채택 완료 (Accepted — Phase 2)
- **근거 리포트**: [`docs/BENCHMARK-phase2-report.md`](./BENCHMARK-phase2-report.md), [`docs/artifacts/phase2_benchmark_results.json`](./artifacts/phase2_benchmark_results.json), [`docs/artifacts/phase2_serving_benchmark.json`](./artifacts/phase2_serving_benchmark.json), [`docs/artifacts/phase2_explain_and_drift.json`](./artifacts/phase2_explain_and_drift.json)

---

## 1. 배경 (Context)

기존 v1은 `IsolationForest` 단독(30%) + 정적 룰(70%) 구조였으나, Phase 2 실측 결과 **실제 유럽 카드 사기(ULB)에서 `IsolationForest` 단독 PR-AUC는 `0.06461`, 단건 p99 지연시간은 `15.542ms`**로 운영 기준에 크게 미달했습니다.  
따라서 정량 비교 결과를 토대로 **실제 운영(Phase 3 분산 서빙)에 투입할 모델 스택과 추론 런타임**을 확정합니다.

---

## 2. 결정 사항 (Decision)

### (1) 주력 탐지 모델: **GBDT 계열 채택 (`XGBoost` / `CatBoost`)**
- **실제 거래 일반화 (`ulb_real_world`)**: **`XGBoost`** (`VAL PR-AUC 0.78978` 1위, `TEST PR-AUC 0.79646`, `ROC-AUC 0.98163`, 단건 ONNX `0.115ms`).
- **행동·원장 패턴 (`paysim_behavior_only`)**: **`CatBoost`** (`VAL PR-AUC 0.35947` 1위, `TEST PR-AUC 0.52917`, `Recall@FPR=1% 0.6012`, 단건 ONNX `0.111ms`).
- **왜 `PyTorch TabularResNet`을 당장 1차 주력으로 두지 않나?**
  - ULB `TEST PR-AUC`(`0.80826`)와 기대비용(`288.79`)이 매우 우수했으나 `VAL PR-AUC`(`0.75669`) 변동성이 GBDT보다 컸고, CPU 학습/유지보수·`SHAP TreeExplainer` 즉시 설명성 측면에서 **1차 운영 모델은 GBDT가 더 유리**합니다.
  - 대신 `notebooks/train_pytorch_gpu.ipynb`(RTX 4060 Ti / Colab GPU)를 유지해 2차 앙상블/챌린저 모델로 활용합니다.

### (2) 실시간 추론 런타임: **`ONNX Runtime` 채택 (단건 결제선 `batch=1`)**
- Python Native 대비 최대 오차 **`1e-7` 수준(완전 동등)**을 유지하면서 단건 p99 지연시간이 **3.38x ~ 11.86x 빨라집니다** (`0.044ms ~ 0.176ms`).
- 학습 프레임워크(`XGBoost`, `CatBoost`, `PyTorch`)가 달라도 서빙 서버는 **`onnxruntime` 단일 의존성**으로 통일할 수 있습니다.
- *(트레이드오프 명시)* 야간 대량 배치 재채점(`batch=512+`)에는 단일 스레드 ONNX 대신 멀티스레드 Native GBDT를 사용하는 이원화 원칙을 적용합니다.

### (3) 4계층 하이브리드 방어 아키텍처 (Production Stack)
단일 모델만 쓰지 않고 각 계층의 강점을 조합합니다.
1. **Deterministic Rule Guardrail**: 제재 계좌·한도 초과 등 규제상 반드시 막아야 하는 규칙을 최우선 즉시 차단.
2. **Primary Supervised GBDT (`ONNX Runtime`)**: 알려진 패턴과 과거 계좌 행동 기반 정밀 리스크 채점 (`0.04~0.12ms`).
3. **Zero-Day Unsupervised Companion (`IsolationForest`)**: 정답 라벨이 없는 신종 이상 패턴 보조 경보(단독 차단 금지, 심사 가중치로만 제한).
4. **Explainability & Monitoring (`SHAP TreeExplainer` + `PSI`)**: `HOLD`/`BLOCK` 발생 건에 한해 비동기로 Top-5 SHAP 기여 사유를 기록하고, 예측 점수 **PSI ≥ 0.25**(PaySim 실측 `0.33748` 경보 확인) 시 재학습·임계치 재보정을 트리거.

---

## 3. 후속 보완 과제 (Phase 3 연계)
- 절대 날짜 피처(`day_of_month`) 등 시간순 구조상 필연적으로 드리프트하는 컬럼은 운영 피처에서 제거하고 순환/상대 시간 피처만 사용.
- `LightGBM` 튜닝 시 `scale_pos_weight`도 Optuna 탐색 범위에 포함해 확률 포화를 방지.
- **Phase 3 (인프라 비교·구축)**: `Docker Compose` 위에서 `SQLite vs PostgreSQL`, `DB 집계 vs Redis 온라인 피처 스토어`, `동기 처리 vs Redpanda(Kafka) 비동기 스트리밍`을 정량 부하테스트(TPS · p95/p99)로 비교·선정.
