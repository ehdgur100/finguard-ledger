# ADR-002: 이상거래 탐지(FDS) 모델 및 서빙 런타임 선정

- 상태: 채택·갱신 (Phase 2 Optuna HPO 및 드리프트 피처 정리 반영)
- 참고 자료: [`docs/BENCHMARK-phase2-report.md`](./BENCHMARK-phase2-report.md), [`docs/artifacts/phase2_benchmark_results.json`](./artifacts/phase2_benchmark_results.json), [`docs/artifacts/phase2_serving_benchmark.json`](./artifacts/phase2_serving_benchmark.json), [`docs/artifacts/phase2_explain_and_drift.json`](./artifacts/phase2_explain_and_drift.json)

## 1. 배경

v1은 `IsolationForest`(30%)와 정적 룰(70%) 조합이었습니다. 실제 카드 거래(ULB) 측정에서 `IsolationForest` 단독 PR-AUC는 0.06461, 단건 p99는 16.356ms로 성능과 속도 모두 부족했습니다. Optuna로 `scale_pos_weight`와 규제 파라미터를 탐색하고, `paysim_behavior_only`에서 `day_of_month`(절대 날짜 드리프트 PSI 11.27)를 제거해 운영 모델과 서빙 런타임을 다시 선정했습니다.

## 2. 결정 사항

### 1) 주력 모델: GBDT (`XGBoost` / `CatBoost`)
- 실제 거래(`ulb_real_world`): `XGBoost` (`VAL PR-AUC 0.78978 -> 0.79168`, `TEST PR-AUC 0.79646 -> 0.79721`, `ROC-AUC 0.98699`, `Cost/10k 306.34`, 단건 ONNX `0.0622ms`).
- 행동/원장 패턴(`paysim_behavior_only`, 12피처): `CatBoost` (`TEST PR-AUC 0.52917 -> 0.55316`, `Rec@1%FPR 0.6012 -> 0.6235`, `Cost/10k 4,550.46 -> 4,028.93`, 단건 ONNX `0.1106ms`, 예측 점수 `PSI 0.11331 -> 0.00656 안정`, 경보·주의 피처 `0개`).
- `paysim_strict_pre_tx`에서는 GBDT 3종과 PyTorch가 모두 `VAL PR-AUC 1.00000`을 기록했습니다. `xgboost`는 `best_iteration=5`에서 조기 종료되어 임계치 보정이 무너진 반면(`F1=0.0`), `lightgbm`(`Cost/10k 2.17`, ONNX `0.0860ms`)과 `catboost`(`Cost/10k 4.98`, `F1=0.9983`)는 안정적인 비용과 보정을 보였습니다.
- `gbdt_blend_ensemble`은 3개 트랙 모두 단일 우승 모델 가중치 `1.0`으로 수렴해, 서빙 복잡도를 늘리지 않고 단일 ONNX 모델로 유지합니다.
- `LightGBM` `scale_pos_weight` 튜닝 결과: `paysim_behavior_only`에서 `TEST PR-AUC`가 `0.24026 -> 0.53255`로 크게 올랐습니다.
- `PyTorch TabularResNet`: `paysim_behavior_only`에서도 `TEST PR-AUC 0.51275`까지 올라왔지만 CPU 추론과 `SHAP TreeExplainer` 적용 면에서 GBDT를 주력으로 유지합니다.

### 2) 실시간 추론 런타임: `ONNX Runtime` (`batch=1`)
- Python Native 대비 최대 오차가 `1.0e-7 ~ 3.0e-7`로 같으면서 단건 p99가 `2.87x ~ 21.83x` 빨랐습니다(`0.0622ms ~ 0.1900ms`).
- 야간 대량 재채점(`batch=512+`)에서는 단일 스레드 ONNX보다 멀티스레드 Native GBDT가 빨랐으므로, 단건 실시간 경로와 배치 경로를 분리해 사용합니다.

### 3) 적용할 4단계 구조
1. Rule Guardrail: 제재 계좌, 한도 초과 등 명확한 규칙 먼저 차단.
2. 지도 학습 GBDT (`ONNX Runtime`): 과거 행동과 거래 패턴 기반 리스크 점수 계산 (`0.06~0.11ms`).
3. 비지도 보조 모델 (`IsolationForest`): 라벨이 없는 새 패턴의 보조 신호로만 사용 (단독 차단 없음).
4. SHAP 설명 및 PSI 감시: `HOLD`/`BLOCK` 건에 한해 비동기로 Top-5 SHAP 사유를 남기고, 점수 PSI가 0.25 이상이면 재학습과 임계치 재보정을 수행합니다.

## 3. 운영 유의점
- `VAL PR-AUC`가 `1.00000`으로 동점이 날 수 있는 쉬운 트랙에서는 PR-AUC 단독 선정 대신 기대 비용(`Cost/10k`)과 Brier/캘리브레이션 지표를 타이브레이커로 함께 확인해야 합니다.
- `day_of_month` 제거 이후 `paysim_behavior_only` 점수 PSI가 `0.00656(안정)`으로 내려가 시간순 드리프트 영향이 크게 줄었습니다.
