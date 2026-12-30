# Phase 7 IEEE-CIS 실거래 결제 사기 벤치마크 리포트

FinGuard Ledger의 기존 데이터셋(ULB PCA 익명 28.4만 건, PaySim 시뮬레이션 277만 건)을 보완하기 위해 Vesta Corp 실제 전자상거래 결제 데이터(`IEEE-CIS Fraud Detection`, `590,540`건, 사기 `20,663`건 = `3.50%`, 182일 기간)를 시간순 비중첩 분할로 검증했습니다.

산출물 원본:
- [`docs/artifacts/phase6_ieee_cis_report.json`](artifacts/phase6_ieee_cis_report.json)

## 1. 시간순 분할 및 누수 점검

| 분할 | 건수 | 사기 건수 | 사기율 | TransactionDT 구간 |
| --- | ---: | ---: | ---: | --- |
| `train` (70%) | 413,378 | 14,538 | 3.5169% | 86,400 ~ 10,437,996 |
| `val` (15%) | 88,581 | 3,042 | 3.4341% | 10,438,003 ~ 13,151,840 |
| `test` (15%) | 88,581 | 3,083 | 3.4804% | 13,151,880 ~ 15,811,131 |

누수 방지 점검 항목:
- `TransactionID` 및 단조 증가하는 원본 `TransactionDT`는 모델 피처에서 제외하고 주기 피처(`hour_sin`, `hour_cos`, `day_of_week`)만 사용했습니다.
- `card1`, `uid` 기반 과거 거래 수·금액 비율·직전 경과 시간·24시간 빈도는 현재 시점보다 앞선 행만 참조했습니다.
- 범주형 빈도 인코딩(`ProductCD`, `card4`, `card6`, `P_emaildomain`, `R_emaildomain`, `DeviceType`, `DeviceInfo`, `M1~M9`, `id_12~id_31`), `V1~V339` 중 결측 85% 이하·비상수 `338`개에서 `LightGBM` gain 상위 `50`개 선별(`V258, V257, V187, V283, V294...`), 중앙값 대치는 모두 `train` 분할에만 적합했습니다.
- Identity 테이블 조인율: `23.84%` (`ProductCD 100.0%`, `card4 99.7%`, `card6 99.7%`, `P_emaildomain 84.0%`, `DeviceType 23.8%`), 전체 피처 수 `135`개.
- 데이터 적재 시 `pandas 3.0`의 `StringDtype`이 `dtype == "object"` 비교를 통과하지 못해 31개 문자열 컬럼이 결측으로 바뀌는 버그를 수정(`is_string_dtype` / `is_object_dtype` 사용)한 뒤 전 과정을 재실행했습니다. 복원 전 대비 앙상블 `TEST PR-AUC`가 `0.52806 -> 0.54321`, `비용/1만건`이 `9,840.9 -> 8,840.3`(-1,000.6)으로 개선됐습니다.

## 2. 8종 모델 비교 및 단조 확률 보정 (비용: FN=100, FP=2)

보정 선택은 검증셋(`val`) 내부 5-Fold OOF에서 `raw`, `platt`, `beta` 단조 연속형 후보 중 `(Brier, ECE, 비용)` 최소 기준으로 고르고 `isotonic`은 비교 기준치로만 남겼습니다.

| 모델 | 보정 | VAL PR-AUC | TEST PR-AUC | ROC-AUC | Rec@1%FPR | F1 | Brier (원본 -> 보정) | ECE (원본 -> 보정) | 비용/1만건 (원본 -> 보정) | 학습(초) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | ---: |
| `rule_baseline` | `beta` | 0.06284 | 0.06837 | 0.65596 | 0.00% | 0.1598 | 0.12152 -> 0.03302 | 0.26052 -> 0.00184 | 19,303.9 -> 19,303.9 | 0.00 |
| `logistic_regression` | `platt` | 0.39905 | 0.16361 | 0.82045 | 0.00% | 0.3078 | 0.17617 -> 0.04228 | 0.32130 -> 0.01955 | 12,860.5 -> 12,878.4 | 24.06 |
| `pytorch_tabular_resnet` | `beta` | 0.47630 | 0.40800 | 0.84169 | 37.04% | 0.4475 | 0.04949 -> 0.02535 | 0.06855 -> 0.00198 | 12,559.4 -> 12,592.8 | 140.55 |
| `catboost` | `beta` | 0.57324 | 0.48168 | 0.89181 | 38.31% | 0.4402 | 0.02432 -> 0.02508 | 0.00607 -> 0.00861 | 9,775.9 -> 9,767.6 | 360.40 |
| `lightgbm` (단일 ONNX) | `beta` | 0.62279 | 0.53505 | 0.90646 | 45.25% | 0.5168 | 0.02215 -> 0.02258 | 0.00554 -> 0.00632 | 9,002.4 -> 9,002.6 | 379.00 |
| `xgboost` | `beta` | 0.61702 | 0.53967 | 0.90649 | 45.09% | 0.5197 | 0.02199 -> 0.02238 | 0.00556 -> 0.00572 | 9,336.5 -> 9,186.4 | 243.04 |
| `calibrated_gbdt_blend` | `ensemble` | 0.62528 | 0.54113 | 0.90841 | 44.92% | 0.5254 | 0.02231 | 0.00529 | 8,961.7 | 0.00 |
| `calibrated_gbdt_pt_blend` | `ensemble` | 0.62709 | 0.54321 | 0.90872 | 45.48% | 0.5270 | 0.02205 | 0.00379 | 8,840.3 | 0.00 |

`calibrated_gbdt_blend` 가중치는 `lightgbm 0.60 + xgboost 0.40`이며, `calibrated_gbdt_pt_blend`는 `lightgbm 0.60 + xgboost 0.30 + pytorch_tabular_resnet 0.10`입니다. 이종 모델(`TabularResNet`)을 10% 섞은 블렌드가 모든 단일 모델과 GBDT 단독 블렌드를 넘어 `TEST PR-AUC 0.54321`, `ROC-AUC 0.90872`, `Rec@1%FPR 45.48%`, `비용/1만건 8,840.3`을 기록했습니다.

## 3. ONNX 서빙, TreeSHAP 및 PSI 드리프트 점검

- ONNX 서빙 (`models/ieee_cis__lightgbm.onnx`): 크기 `4,549.89 KB`, Native 대비 최대 오차 `1e-06`, 단건 추론 `p50 0.0727ms` / `p99 0.1700ms`.
- 전역 TreeSHAP 상위 8개 피처 (단일 `lightgbm` 기준): `C13 (0.25371)`, `TransactionAmt (0.23983)`, `card1_prior_tx_count (0.18102)`, `card1 (0.14305)`, `C1 (0.13958)`, `D1 (0.12047)`, `card2 (0.12031)`, `V70 (0.11930)`.
- 예측 점수 PSI (`val` vs `test`, 단일 `lightgbm` 기준): `0.0089` (`안정`).
- 피처별 PSI (`train` vs `test`): `card1_prior_tx_count`만 `0.3375`로 높았는데, 182일 기간 동안 과거 누적 거래 수가 시간에 따라 자연스럽게 증가하기 때문입니다. 나머지 주요 피처(`C13 0.0248`, `D1 0.0225`, `C1 0.0127`, `card2 0.0081`, `TransactionAmt 0.0048`, `card1 0.0040`, `V70 0.0035`)는 모두 `0.03` 미만의 안정 구간입니다.
- 대시보드 `BenchmarksView`에서 실제 테스트 거래 12건(`backend/app/data/sample_ieee_transactions.json`: `ProductCD`, `card4`, `P_emaildomain`, `DeviceType` 포함)의 실시간 ONNX 추론과 거래별 TreeSHAP 기여도 확인을 지원합니다.
