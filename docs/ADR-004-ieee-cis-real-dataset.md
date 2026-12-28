# ADR-004: IEEE-CIS 실거래 결제 사기 트랙 도입 및 서빙 구조

## 배경

기존 FinGuard Ledger 벤치마크는 ULB(PCA 익명 28개 피처, 2일)와 PaySim(합성 시뮬레이션) 두 축으로 구성되어 있어, 장기간(6개월) 전자상거래 결제의 결측·도메인 범주·카드 단위 행동 변화가 반영된 실제 결제 검증이 비어 있었습니다.

## 결정

1. Vesta Corp `IEEE-CIS Fraud Detection` (`590,540`건, `182`일, Identity 조인율 `23.84%`) 트랙을 Phase 7로 추가합니다.
   - `TransactionDT` 기준 엄격한 시간순 `70/15/15` 분할(`train 413,378`, `val 88,581`, `test 88,581`, 시점 겹침 `0`건).
   - `pandas 3.0`의 `StringDtype` 호환을 위해 `pd.api.types.is_string_dtype` / `is_object_dtype`로 문자열 컬럼을 안전하게 판별해 `ProductCD`, `card4`, `card6`, `P_emaildomain`, `DeviceType` 등 31개 범주형·문자열 컬럼 손실을 방지했습니다.
   - `V1~V339`는 `train` 분할 gain 상위 `50`개만 선별해 과적합과 서빙 지연시간을 줄이고, 원시 `TransactionID`/`TransactionDT`는 모델 입력에서 제외합니다.

2. 단일 ONNX 서빙 모델로 `lightgbm` 채택, 이종 앙상블(`calibrated_gbdt_pt_blend`)은 벤치마크에 병기
   - `VAL PR-AUC` 기준 단일 GBDT 우승은 `lightgbm`(`0.62279`, `xgboost 0.61702`, `catboost 0.57324`).
   - `models/ieee_cis__lightgbm.onnx`는 최대 수치 오차 `1e-06`, 단건 `p50 0.0869ms` / `p99 1.3760ms`로 실시간 응답 조건을 충족해 `IeeeCisScorer`와 `/api/fds/score-ieee-sample`에 연결합니다.
   - 이종 앙상블(`0.6 LGB + 0.3 XGB + 0.1 PyTorch TabularResNet`)은 `TEST PR-AUC 0.54321`, `비용/1만건 8,840.3`으로 최고 성능을 기록해 비교표에 선정 모델로 표시합니다.

3. 관측된 한계 및 후속 개선 여지 기록
   - 누적 카운트 피처(`card1_prior_tx_count`)는 시간 경과에 따라 단조 증가해 `train` vs `test` PSI가 `0.3375`로 측정됐습니다. 장기 운영 재학습 시에는 고정 시간창(`card1_tx_count_24h`, 최근 7일/30일 빈도) 비중을 높이는 것이 유리합니다.
   - 현재 범주형 컬럼은 `train` 빈도 인코딩만 적용했으므로, GPU 환경에서 CatBoost/LightGBM 네이티브 범주형 처리나 Out-of-Fold 타깃 인코딩을 추가 비교할 여지가 있습니다.
