# Phase 2 벤치마크 리포트: 3개 트랙 x 7종 모델 비교, ONNX, SHAP, PSI

수치는 로컬 MLflow(`mlruns/mlflow.db`)와 JSON 아티팩트(`docs/artifacts/phase2_*.json`)에서 측정한 값입니다.

- 선정 기준: 테스트셋(TEST) 누수를 피하기 위해 Optuna 탐색, 조기 종료, 임계치(F1/비용) 탐색, 우승 모델 선정은 모두 검증셋(VAL)만 사용했습니다.
- 비용 가정: 사기 미탐(FN) 100, 정상 오탐(FP) 5 (거래 10,000건당 기대 손실로 환산).

## 1. Track 1: `ulb_real_world` (실제 유럽 카드 사기 284,807건)
- Train 170,884건 (사기 360) / Val 56,961건 (사기 57) / Test 56,962건 (사기 75), 피처 35개

| 모델 | 계열 | VAL PR-AUC | TEST PR-AUC | ROC-AUC | Rec@1%FPR | F1 (VAL 임계치) | 기대비용 / 1만건 | 단건 p99 (ms) | 학습(s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `rule_baseline` | Rule | 0.64170 | 0.64540 | 0.95176 | 0.8533 | 0.6491 | 380.96 | 0.052 | 0.01 |
| `isolation_forest` (v1 방식) | Unsupervised | 0.03036 | 0.06461 | 0.95434 | 0.5867 | 0.1705 | 1,317.55 | 15.542 | 1.85 |
| `logistic_regression` | Linear | 0.77717 | 0.77891 | 0.98133 | 0.8667 | 0.7786 | 351.99 | 0.431 | 1.30 |
| `lightgbm` (Optuna 10회) | GBDT | 0.77937 | 0.77466 | 0.96288 | 0.8533 | 0.8000 | 352.87 | 1.301 | 46.11 |
| `xgboost` (VAL 우승) | GBDT | 0.78978 | 0.79646 | 0.98163 | 0.8533 | 0.8088 | 323.02 | 0.217 | 3.87 |
| `catboost` | GBDT | 0.77583 | 0.78870 | 0.95921 | 0.8533 | 0.7786 | 314.24 | 0.389 | 10.17 |
| `pytorch_tabular_resnet` | DeepLearning | 0.75669 | 0.80826 | 0.96664 | 0.8533 | 0.8217 | 288.79 | 0.670 | 32.60 |

정리:
- 기존 v1의 `IsolationForest` 단독은 ROC-AUC만 보면 0.954지만, 불균형 환경에서 보는 PR-AUC는 0.06461이었습니다. `xgboost`는 PR-AUC가 0.79646(약 12.3배)이고 단건 p99는 0.217ms(약 71배 빠름)였습니다.
- VAL PR-AUC 기준 우승자는 `xgboost`입니다. 다만 `pytorch_tabular_resnet`이 TEST PR-AUC(0.80826)와 기대비용(288.79)에서 가장 좋게 나와서, RTX 4060 Ti / Colab GPU 노트북(`notebooks/train_pytorch_gpu.ipynb`)으로 더 돌려볼 여지가 있습니다.

## 2. Track 2: `paysim_strict_pre_tx` (원장 사전 피처 20개, 277만 건)
- Train 1,672,907건 / Val 544,998건 / Test 552,504건 (사기 4,258)

| 모델 | VAL PR-AUC | TEST PR-AUC | ROC-AUC | Rec@1%FPR | F1 | 기대비용 / 1만건 | 단건 p99 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `rule_baseline` | 0.99306 | 0.99503 | 0.99726 | 0.9967 | 0.9859 | 188.87 | 0.054 |
| `isolation_forest` (20만 샘플) | 0.32043 | 0.63734 | 0.98302 | 0.7313 | 0.5095 | 4,445.04 | 15.841 |
| `logistic_regression` | 0.62641 | 0.99860 | 0.99984 | 0.9988 | 0.8929 | 403.62 | 0.337 |
| `lightgbm` (Optuna 8회) | 0.99625 | 0.99934 | 0.99995 | 0.9998 | 0.9981 | 22.17 | 1.022 |
| `xgboost` (VAL 동점 우승) | 1.00000 | 0.99977 | 0.99981 | 0.9998 | 0.9859 | 213.57 | 0.145 |
| `catboost` (동점, 최저 비용) | 1.00000 | 0.99985 | 1.00000 | 1.0000 | 0.9982 | 19.46 | 0.333 |
| `pytorch_tabular_resnet` (CPU 샘플) | 0.99999 | 0.99896 | 0.99974 | 0.9993 | 0.9928 | 31.31 | 1.438 |

Phase 1에서 확인한 `exact_drain_request`(잔액 전액 인출 요청, 사기 97.63% vs 정상 0.00%) 때문에 `rule_baseline`도 PR-AUC 0.995가 나왔고, `xgboost`는 `best_iteration=1`(트리 2개, ONNX 2.61KB)에서 조기 종료되었습니다. 순위 지표(PR-AUC)는 1.0에 가깝지만 확률 보정이 덜 돼서 기대비용은 `catboost`(19.46)가 `xgboost`(213.57)보다 훨씬 낮았습니다.

## 3. Track 3: `paysim_behavior_only` (잔액 피처 제거 Ablation, 13개)
시뮬레이터 잔액 특성을 빼고 거래 유형, 금액, 시간, 과거 행동 피처 13개만으로 비교했습니다.

| 모델 | VAL PR-AUC | TEST PR-AUC | ROC-AUC | Rec@1%FPR | F1 | 기대비용 / 1만건 | 단건 p99 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `rule_baseline` | 0.00671 | 0.07146 | 0.81331 | 0.0975 | 0.0653 | 7,479.76 | 0.077 |
| `isolation_forest` (20만 샘플) | 0.02330 | 0.21300 | 0.89020 | 0.3333 | 0.1555 | 7,335.42 | 17.177 |
| `logistic_regression` | 0.03074 | 0.41209 | 0.90354 | 0.5080 | 0.2553 | 7,138.41 | 0.335 |
| `lightgbm` (Optuna 6회) | 0.15523 | 0.24026 | 0.89915 | 0.4901 | 0.3766 | 4,981.50 | 1.023 |
| `xgboost` | 0.34585 | 0.49073 | 0.93919 | 0.5890 | 0.4731 | 3,986.85 | 0.263 |
| `catboost` (VAL 우승) | 0.35947 | 0.52917 | 0.93970 | 0.6012 | 0.5099 | 4,550.46 | 0.375 |

- 잔액 힌트를 제거하자 규칙 기반은 0.995에서 0.071로 떨어졌습니다. `catboost`는 순수 행동, 시간, 과거 수취 이력만으로 PR-AUC 0.52917, Rec@1%FPR 60.12%를 기록했습니다.
- `lightgbm`이 낮게 나온 이유는 300k 샘플링에 `scale_pos_weight=100`이 고정되어 확률이 포화(`threshold_f1=1.0`)되었기 때문으로 보입니다. 이후에는 `scale_pos_weight`도 Optuna 탐색 대상에 넣어야 합니다.

## 4. 서빙 런타임 비교: Python Native vs ONNX Runtime

| 트랙 / 모델 | ONNX 크기 | 최대 오차 (`max_abs_diff`) | 단건 p99 Native | 단건 p99 ONNX | 단건 가속비 | 배치512 가속비 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ulb_real_world` / `xgboost` | 503.51 KB | `1.19e-07` | 0.4183 ms | 0.1150 ms | 3.64x | 0.16x |
| `paysim_strict_pre_tx` / `xgboost` | 2.61 KB | `5.96e-08` | 0.1775 ms | 0.0444 ms | 4.00x | 3.94x |
| `paysim_behavior_only` / `catboost` | 572.96 KB | `1.49e-07` | 0.3764 ms | 0.1113 ms | 3.38x | 0.18x |
| `ulb_pytorch` / `TabularResNet` | 287.24 KB | `1.08e-07` | 2.0900 ms | 0.1762 ms | 11.86x | 1.27x |

- 모든 모델에서 Native 대비 최대 오차가 `1e-6` 미만으로 일치했습니다.
- 단건 추론(`batch=1`)에서는 단일 스레드 ONNX Runtime이 Python 호출 오버헤드를 줄여 3.38x ~ 11.86x 빨랐습니다.
- 대량 배치(`batch=512`)에서는 멀티스레드 Native XGBoost/CatBoost가 더 빠르므로, 실시간 단건 경로에는 ONNX Runtime을 쓰고 오프라인 대량 배치에는 Native를 쓰는 구성이 알맞습니다.

## 5. SHAP 기여도 및 PSI 드리프트 점검

| 트랙 (모델) | 전역 SHAP Top 3 피처 | 예측 점수 PSI | 상태 | 비고 |
| :--- | :--- | :---: | :---: | :--- |
| `ulb_real_world` (`xgboost`) | `V14`, `V4`, `V12` | 0.07080 | 안정 | 개별 시간대 피처는 변했지만 점수 분포는 안정 |
| `paysim_strict_pre_tx` (`xgboost`) | `exact_drain_request`, `amount_vs_train_type_median`, `oldbalanceOrg_log1p` | 0.33748 | 드리프트 경보 | Test 사기율 상승(0.19% -> 0.77%) 반영 |
| `paysim_behavior_only` (`catboost`) | `type_is_transfer`, `dest_prior_amount_sum_log1p`, `dest_prior_mean_amount_log1p` | 0.11331 | 주의 | 잔액 없이도 수취 계좌 과거 이력 피처가 주요 판별 근거로 쓰임 |

- 시간순 분할 특성상 절대 날짜(`day_of_month`, PaySim PSI 11.27)와 `hour_of_day`(2일짜리 ULB, PSI 7.05)는 분포 차이가 크게 나타납니다. 운영 모델에서는 절대 날짜 대신 순환/상대 시간 피처를 쓰는 편이 낫습니다.
- 사례 확인 (`paysim_behavior_only` `catboost` #514469, 예측 확률 0.99996): `hour_of_day = 5.0` (SHAP +2.59), `amount_vs_train_type_median = 16.43x` (SHAP +2.09), `amount = 2,433,009` (SHAP +0.97).
