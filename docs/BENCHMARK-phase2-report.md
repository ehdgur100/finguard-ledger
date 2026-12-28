# Phase 2 벤치마크 리포트: 3개 트랙 x 최대 8종 모델 비교, ONNX, SHAP, PSI

수치는 로컬 MLflow(`mlruns/mlflow.db`)와 JSON 아티팩트(`docs/artifacts/phase2_*.json`)에서 측정한 값입니다.

- 선정 기준: 테스트셋(TEST) 누수를 피하기 위해 Optuna 탐색(`scale_pos_weight` 포함), 조기 종료, 임계치(F1/비용) 탐색, 블렌드 가중치 최적화, 우승 모델 선정은 모두 검증셋(VAL)만 사용했습니다.
- 비용 가정: 사기 미탐(FN) 100, 정상 오탐(FP) 5 (거래 10,000건당 기대 손실로 환산).
- 개선 작업: GBDT 3종(LightGBM, XGBoost, CatBoost) 모두 Optuna로 `scale_pos_weight`(1.0~25.0)와 규제 파라미터를 탐색하고, `paysim_behavior_only`에서 `day_of_month`(절대 날짜 드리프트 PSI 11.27)를 제거했으며, PyTorch TabularResNet 확장 학습과 `gbdt_blend_ensemble`(VAL PR-AUC 기준 가중 평균)을 추가했습니다.

## 1. Track 1: `ulb_real_world` (실제 유럽 카드 사기 284,807건)
- Train 170,884건 (사기 360) / Val 56,961건 (사기 57) / Test 56,962건 (사기 75), 피처 35개

| 모델 | 계열 | VAL PR-AUC | TEST PR-AUC | ROC-AUC | Rec@1%FPR | F1 (VAL 임계치) | 기대비용 / 1만건 | 단건 p99 (ms) | 학습(s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `rule_baseline` | Rule | 0.64170 | 0.64540 | 0.95176 | 0.8533 | 0.6491 | 380.96 | 0.055 | 0.01 |
| `isolation_forest` (v1 방식) | Unsupervised | 0.03036 | 0.06461 | 0.95434 | 0.5867 | 0.1705 | 1,317.55 | 16.356 | 2.00 |
| `logistic_regression` | Linear | 0.77717 | 0.77891 | 0.98133 | 0.8667 | 0.7786 | 351.99 | 4.405 | 1.40 |
| `lightgbm` (Optuna 24회) | GBDT | 0.79020 | 0.80069 | 0.98575 | 0.8800 | 0.8116 | 304.59 | 0.819 | 82.00 |
| `xgboost` (Optuna 24회, VAL 우승) | GBDT | 0.79168 | 0.79721 | 0.98699 | 0.8667 | 0.8092 | 306.34 | 0.582 | 41.30 |
| `catboost` (Optuna 12회) | GBDT | 0.78726 | 0.80576 | 0.98598 | 0.8667 | 0.8244 | 309.86 | 0.417 | 88.80 |
| `pytorch_tabular_resnet` (h=192) | DeepLearning | 0.76661 | 0.80756 | 0.97717 | 0.8667 | 0.8175 | 346.72 | 0.692 | 55.40 |
| `gbdt_blend_ensemble` (0/1/0) | Ensemble | 0.79168 | 0.79721 | 0.98699 | 0.8667 | 0.8092 | 306.34 | 0.582 | 0.10 |

튜닝 전 vs 튜닝 후 비교 (`ulb_real_world`):

| 모델 | 튜닝 전 VAL PR-AUC | 튜닝 후 VAL PR-AUC | 튜닝 전 TEST PR-AUC | 튜닝 후 TEST PR-AUC | 튜닝 전 비용/1만건 | 튜닝 후 비용/1만건 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `lightgbm` | 0.77937 | 0.79020 (+0.01083) | 0.77466 | 0.80069 (+0.02603) | 352.87 | 304.59 |
| `xgboost` | 0.78978 | 0.79168 (+0.00190) | 0.79646 | 0.79721 (+0.00075) | 323.02 | 306.34 |
| `catboost` | 0.77583 | 0.78726 (+0.01143) | 0.78870 | 0.80576 (+0.01706) | 314.24 | 309.86 |
| `pytorch_tabular_resnet` | 0.75669 | 0.76661 (+0.00992) | 0.80826 | 0.80756 (-0.00070) | 288.79 | 346.72 |

정리:
- GBDT 3종과 PyTorch 모델 모두 VAL PR-AUC가 올랐고, `xgboost`는 `ROC-AUC 0.98699`, `Rec@1%FPR 0.8667`, `Cost/10k 306.34`로 개선되었습니다.
- ONNX 변환 후 `xgboost` 파일 크기는 `503.51 KB -> 91.65 KB`로 줄었고 단건 p99는 `0.1150ms -> 0.0622ms`로 더 빨라졌습니다.

## 2. Track 2: `paysim_strict_pre_tx` (원장 사전 피처 20개, 277만 건)
- Train 1,672,907건 / Val 544,998건 / Test 552,504건 (사기 4,258)

| 모델 | VAL PR-AUC | TEST PR-AUC | ROC-AUC | Rec@1%FPR | F1 | 기대비용 / 1만건 | 단건 p99 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `rule_baseline` | 0.99306 | 0.99503 | 0.99726 | 0.9967 | 0.9859 | 188.87 | 0.056 |
| `isolation_forest` (20만 샘플) | 0.32043 | 0.63734 | 0.98302 | 0.7313 | 0.5095 | 4,445.04 | 14.034 |
| `logistic_regression` | 0.62641 | 0.99860 | 0.99984 | 0.9988 | 0.8929 | 403.62 | 0.660 |
| `lightgbm` (Optuna 10회, VAL 동점 우승) | 1.00000 | 0.99977 | 0.99995 | 0.9998 | 0.8591 | 2.17 | 0.921 |
| `xgboost` (Optuna 10회, `best_iteration=5`) | 1.00000 | 0.99874 | 0.99987 | 0.9998 | 0.0000 | 7,706.73 | 0.141 |
| `catboost` (Optuna 6회) | 1.00000 | 0.99998 | 1.00000 | 1.0000 | 0.9983 | 4.98 | 0.560 |
| `pytorch_tabular_resnet` (25만 샘플) | 1.00000 | 0.99966 | 0.99983 | 0.9998 | 0.9985 | 14.48 | 0.821 |
| `gbdt_blend_ensemble` (0/0/1) | 1.00000 | 0.99998 | 1.00000 | 1.0000 | 0.9983 | 4.98 | 0.560 |

정리:
- Phase 1에서 확인한 `exact_drain_request` 때문에 GBDT 3종과 PyTorch 모두 `VAL PR-AUC 1.00000`에 도달했습니다.
- `lightgbm`은 튜닝 전 `VAL 0.99625 / Cost 22.17`에서 `VAL 1.00000 / TEST 0.99977 / Cost 2.17`로 크게 개선됐고, `catboost`는 `TEST 0.99998 / Cost 4.98 / F1 0.9983`을 기록했습니다.
- `xgboost`는 `best_iteration=5`에서 VAL 순위 지표가 포화(`VAL PR-AUC 1.00000`)되면서 확률 보정 임계치가 치우쳐 `F1=0.0`, `Cost=7,706.73`이 발생했습니다. 실제 운영에서는 PR-AUC와 함께 비용·캘리브레이션 지표를 동점 타이브레이커로 두어야 합니다.

## 3. Track 3: `paysim_behavior_only` (잔액·날짜 드리프트 피처 제거 Ablation, 12개)
시뮬레이터 잔액 특성과 `day_of_month`(절대 날짜 드리프트 PSI 11.27)를 빼고 순수 행동, 순환 시간, 금액 피처 12개만으로 비교했습니다.

| 모델 | VAL PR-AUC | TEST PR-AUC | ROC-AUC | Rec@1%FPR | F1 | 기대비용 / 1만건 | 단건 p99 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `rule_baseline` | 0.00671 | 0.07146 | 0.81331 | 0.0975 | 0.0653 | 7,479.76 | 0.058 |
| `isolation_forest` (20만 샘플) | 0.05020 | 0.27293 | 0.89642 | 0.3650 | 0.2143 | 6,699.50 | 13.547 |
| `logistic_regression` | 0.03061 | 0.42801 | 0.91174 | 0.5310 | 0.2569 | 7,129.36 | 1.009 |
| `lightgbm` (Optuna 18회) | 0.29276 | 0.53255 | 0.94022 | 0.6170 | 0.4177 | 4,025.40 | 0.870 |
| `xgboost` (Optuna 18회) | 0.28748 | 0.52571 | 0.93083 | 0.6005 | 0.4674 | 3,848.93 | 0.222 |
| `catboost` (Optuna 10회, VAL 우승) | 0.35026 | 0.55316 | 0.94116 | 0.6235 | 0.5174 | 4,028.93 | 0.406 |
| `pytorch_tabular_resnet` (35만 샘플, h=192) | 0.34545 | 0.51275 | 0.94110 | 0.6057 | 0.4692 | 4,237.07 | 0.597 |
| `gbdt_blend_ensemble` (0/0/1) | 0.35026 | 0.55316 | 0.94116 | 0.6235 | 0.5174 | 4,028.93 | 0.406 |

튜닝 전 vs 튜닝 후 비교 (`paysim_behavior_only`):

| 모델 | 튜닝 전 TEST PR-AUC | 튜닝 후 TEST PR-AUC | 튜닝 전 Rec@1%FPR | 튜닝 후 Rec@1%FPR | 튜닝 전 비용/1만건 | 튜닝 후 비용/1만건 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `lightgbm` | 0.24026 | 0.53255 (+0.29229) | 0.4901 | 0.6170 | 4,981.50 | 4,025.40 |
| `xgboost` | 0.49073 | 0.52571 (+0.03498) | 0.5890 | 0.6005 | 3,986.85 | 3,848.93 |
| `catboost` | 0.52917 | 0.55316 (+0.02399) | 0.6012 | 0.6235 | 4,550.46 | 4,028.93 |
| `pytorch_tabular_resnet` | 미실행 | 0.51275 | - | 0.6057 | - | 4,237.07 |

- `scale_pos_weight`를 Optuna 탐색 범위에 넣자 `lightgbm`이 `1.45` 근처를 선택하며 확률 포화가 풀렸고, `TEST PR-AUC`가 `0.24026 -> 0.53255`로 2배 이상 뛰었습니다.
- `day_of_month`를 제외하자 `catboost` 예측 점수 `PSI`가 `0.11331(주의) -> 0.00656(안정)`으로 내려갔고 드리프트 경보·주의 피처가 모두 `0개`가 되었습니다.

## 4. 서빙 런타임 비교: Python Native vs ONNX Runtime

| 트랙 / 모델 | ONNX 크기 | 최대 오차 (`max_abs_diff`) | 단건 p99 Native | 단건 p99 ONNX | 단건 가속비 | 배치512 가속비 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ulb_real_world` / `xgboost` | 91.65 KB | `3.00e-07` | 0.1782 ms | 0.0622 ms | 2.87x | 0.18x |
| `paysim_strict_pre_tx` / `lightgbm` | 156.43 KB | `1.00e-07` | 1.8772 ms | 0.0860 ms | 21.83x | 0.97x |
| `paysim_behavior_only` / `catboost` | 709.73 KB | `1.00e-07` | 0.5170 ms | 0.1106 ms | 4.68x | 0.54x |
| `ulb_pytorch` / `TabularResNet` | 619.99 KB | `1.27e-07` | 0.8606 ms | 0.1900 ms | 4.53x | 0.78x |

- 모든 모델에서 Native 대비 최대 오차가 `1e-6` 미만으로 일치했습니다.
- 단건 추론(`batch=1`)에서는 단일 스레드 ONNX Runtime이 2.87x ~ 21.83x 빨랐고(`0.0622ms ~ 0.1900ms`), 대량 배치(`batch=512`)에서는 멀티스레드 Native GBDT가 더 빨랐습니다.

## 5. SHAP 기여도 및 PSI 드리프트 점검

| 트랙 (모델) | 전역 SHAP Top 3 피처 | 예측 점수 PSI | 상태 | 경보/주의 피처 |
| :--- | :--- | :---: | :---: | :---: |
| `ulb_real_world` (`xgboost`) | `V4`, `V14`, `V12` | 0.10193 | 주의 | 경보 10개 / 주의 9개 |
| `paysim_strict_pre_tx` (`lightgbm`) | `exact_drain_request`, `oldbalanceOrg_log1p`, `amount_vs_train_type_median` | 0.15152 | 주의 | 경보 1개 / 주의 0개 |
| `paysim_behavior_only` (`catboost`) | `type_is_transfer`, `dest_prior_amount_sum_log1p`, `amount_vs_train_type_median` | 0.00656 | 안정 | 경보 0개 / 주의 0개 |

- 사례 확인 (`paysim_behavior_only` `catboost` #514469, 예측 확률 0.99897): `amount_vs_train_type_median = 16.431` (SHAP +3.12905), `hour_of_day = 5.0` (SHAP +2.26095), `hour_sin = 0.9659` (SHAP +1.99339), `is_night_hour = 1.0` (SHAP +1.01805), `amount = 2,433,009.25` (SHAP +0.98492).

## 6. Phase 5: 확률 캘리브레이션, 보정 앙상블, 비용·Brier 타이브레이커

원본 JSON: [`docs/artifacts/phase5_calibration_report.json`](artifacts/phase5_calibration_report.json)
실행 스크립트: `ml/training/calibration.py`
방법: 검증셋(VAL) 내부 5-fold Stratified OOF로 원본(`raw`), `platt`, `isotonic`을 비교해 OOF Brier가 가장 낮은 보정기를 고르고, Platt 보정된 확률 위에서 볼록 가중치 블렌드(`calibrated_gbdt_blend`, ULB는 PyTorch 포함 `calibrated_gbdt_pt_blend`)를 탐색했습니다. 또한 XGBoost 조기 종료 기준을 `logloss`로 바꿔 포화 트랙의 과소학습을 막았습니다.

| 트랙 / 모델 | 선정 보정 | 보정 TEST PR-AUC | Brier (원본 -> 보정) | ECE (원본 -> 보정) | F1 (원본 -> 보정) | 비용/1만건 (원본 -> 보정) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ulb` / `lightgbm` | isotonic | 0.78245 | 0.000390 -> 0.000412 | 0.000145 -> 0.000177 | 0.8116 -> 0.8116 | 296.7 -> 305.5 |
| `ulb` / `xgboost` | platt | 0.79772 | 0.000407 -> 0.000396 | 0.000633 -> 0.000177 | 0.8092 -> 0.8092 | 312.5 -> 313.4 |
| `ulb` / `catboost` | isotonic | 0.78668 | 0.000468 -> 0.000369 | 0.001375 -> 0.000124 | 0.8244 -> 0.8358 | 309.9 -> 336.2 |
| `ulb` / `pytorch_tabular_resnet` | isotonic | 0.77570 | 0.001558 -> 0.000394 | 0.002488 -> 0.000107 | 0.8175 -> 0.8175 | 346.7 -> 338.8 |
| `ulb` / `calibrated_gbdt_blend` (0.1/0.6/0.3) | platt blend | 0.80274 | 0.000387 | - | - | 302.0 |
| `ulb` / `calibrated_gbdt_pt_blend` (0.8 XGB + 0.2 PT) | platt blend | 0.80631 | 0.000387 | - | - | 308.1 |
| `paysim_strict` / `lightgbm` | isotonic | 0.99674 | 0.000004 -> 0.000026 | 0.000028 -> 0.000029 | 0.8591 -> 0.9977 | 2.5 -> 36.2 |
| `paysim_strict` / `xgboost` (`logloss`) | isotonic | 0.99790 | 0.000016 -> 0.000019 | 0.000013 -> 0.000024 | 0.9947 -> 0.9949 | 5.1 -> 77.8 |
| `paysim_strict` / `catboost` | isotonic | 0.99767 | 0.000007 -> 0.000020 | 0.000026 -> 0.000021 | 0.9983 -> 0.9983 | 5.0 -> 25.3 |
| `paysim_strict` / `calibrated_gbdt_blend` (0.95 XGB + 0.05 CB) | platt blend | 0.99991 | 0.000015 | - | - | 3.9 |
| `paysim_behavior` / `lightgbm` | isotonic | 0.51313 | 0.005019 -> 0.005412 | 0.003147 -> 0.004478 | 0.4068 -> 0.4076 | 3,938.3 -> 3,919.7 |
| `paysim_behavior` / `xgboost` | isotonic | 0.51989 | 0.006022 -> 0.005204 | 0.010028 -> 0.004446 | 0.4898 -> 0.4898 | 4,111.6 -> 4,312.1 |
| `paysim_behavior` / `catboost` | isotonic | 0.52863 | 0.005205 -> 0.005048 | 0.006119 -> 0.004087 | 0.5171 -> 0.5174 | 4,029.1 -> 4,815.6 |
| `paysim_behavior` / `calibrated_gbdt_blend` (0/0/1) | platt blend | 0.55316 | 0.005341 | - | - | 3,991.2 |

정리:
- 확률 스케일이 제각각이던 `ulb_real_world`에서 Platt 보정 후 블렌딩하자 기존 `[0, 1, 0]` 단일 선택 대신 `0.8 XGB + 0.2 PyTorch TabularResNet`(`VAL PR-AUC 0.79411`, `TEST PR-AUC 0.80631`)과 `0.1 LGB + 0.6 XGB + 0.3 CB`(`TEST PR-AUC 0.80274`, `Cost/10k 302.0`)가 의미 있게 결합되었습니다.
- `ulb_real_world` PyTorch TabularResNet은 Isotonic 보정으로 Brier `0.001558 -> 0.000394`(-74.7%), ECE `0.002488 -> 0.000107`(-95.7%)로 줄었습니다. 다만 Isotonic은 구간별 계단 함수 특성상 동점 확률이 생겨 순위 지표(PR-AUC)는 단조 매끄러운 Platt 보정 쪽이 더 잘 유지됩니다.
- `paysim_strict_pre_tx` `xgboost`는 `eval_metric="logloss"`로 바꾸자 조기 종료 문제가 사라져 `F1 0.0000 -> 0.9947`, `Cost/10k 7,706.73 -> 5.1`로 정상화되었습니다.
- `paysim_behavior_only` 우승 `catboost`는 Isotonic 보정 시 Brier(`0.005205 -> 0.005048`)·ECE(`0.006119 -> 0.004087`)·F1(`0.5171 -> 0.5174`)이 개선됐지만, 계단형 임계치 특성상 비용 기준 손실(`4,029.1 -> 4,815.6`)은 다소 늘었습니다. 실시간 서빙 스코어러는 `models/paysim_behavior_calibrator.json`을 NumPy로 직접 적용합니다.
