# ADR-001: 이상거래 탐지(FDS) 데이터셋 비교 및 선정

- 상태: 채택 (Phase 1)
- 관련 문서 및 코드: [`docs/EDA-phase1-report.md`](./EDA-phase1-report.md), [`docs/artifacts/phase1_eda_metrics.json`](./artifacts/phase1_eda_metrics.json), [`ml/data/eda.py`](../ml/data/eda.py), [`ml/features/pipeline.py`](../ml/features/pipeline.py)

## 1. 배경

초기 v1에서는 `IsolationForest`에 코드로 만든 800건 랜덤 데이터를 넣어 학습했습니다. 이 상태로는 실제 금융 거래의 소비 패턴, 시간대별 변동, 낮은 사기 비율을 반영하기 어렵고, `Recall@FPR=1%`나 `PR-AUC`, 시간축 드리프트 같은 지표를 측정할 수도 없습니다. 모델 비교의 근거를 만들려면 공개 데이터셋을 직접 받아서 같은 기준으로 점검해야 합니다.

## 2. 후보 데이터셋 비교

| 평가 기준 | 기존 v1 가상 데이터 | PaySim (전체 / `TRANSFER`+`CASH_OUT`) | ULB Credit Card Fraud (OpenML 1597) |
| :--- | :--- | :--- | :--- |
| 성격 | 코드 내 난수 생성 | 모바일 계좌 송금/출금 시뮬레이터 | 실제 유럽 카드 거래 (PCA 익명화) |
| 행 수 | 800건 | 6,362,620건 / 2,770,409건 | 284,807건 |
| 기간 | 없음 | 약 30.9일 (`step` 1~743시간) | 약 48.0시간 (약 2일) |
| 사기 건수 / 비율 | 가상 | 8,213건 / 0.1291% (필터 후 0.2965%) | 492건 / 0.1727% |
| 불균형 비율 | - | 1 : 774 (필터 후 1 : 336) | 1 : 578 |
| 결측치 | 0 | 0 | 0 |
| 계좌/원장 적합성 | 낮음 | 높음 (`nameOrig`, `nameDest`, 거래 유형, 거래 전 잔액) | 낮음 (계좌 ID 없음, `V1..V28`) |
| SHAP 도메인 해석 | 제한적 | 높음 (금액, 비율, 시간, 과거 이력 등) | 낮음 (`V17`, `V14` 등 의미 비공개) |
| 누수 위험 | - | 높음 (사후 잔액 누수 + 전액 인출 시뮬레이터 특성) | 낮음 (단, 카드 ID 부재로 누적 피처 불가) |

## 3. PaySim 타겟 누수 점검 결과

`TRANSFER` + `CASH_OUT` 2,770,409건에서 사후 컬럼과 시뮬레이터 특성을 직접 수치로 확인했습니다.

| 점검 항목 | 사기 거래 비중 | 정상 거래 비중 | 단일 피처 ROC-AUC | 조치 |
| :--- | :---: | :---: | :---: | :--- |
| `newbalanceOrig == 0` (`oldbalanceOrg > 0`) | 97.55% | 42.72% | 0.5388 (`newbalanceOrig`) | 사후 누수, 로딩 단계에서 제외 |
| `|(oldbalanceOrg - amount) - newbalanceOrig| > 0.01` | 1.42% | 91.60% | 0.9772 (`abs_errorBalanceOrig`) | 사후 누수, 사용 금지 |
| `oldbalanceDest == 0` & `newbalanceDest == 0` | 49.56% | 0.06% | - | 사후 누수, 사용 금지 |
| `|oldbalanceOrg - amount| < 0.01` (`oldbalanceOrg > 0`) | 97.63% | 0.00% | 0.9881 (PR-AUC 0.9763) | 사전 시뮬레이터 특성, 별도 분리 실험 |

### 시간순 분할 시 사기율 변화
- PaySim (`step` 비중첩 경계):
  - `TRAIN` (`step 1~281`): 1,672,907건 / 사기 3,193건 (0.1909%)
  - `VAL` (`step 282~354`): 544,998건 / 사기 762건 (0.1398%)
  - `TEST` (`step 355~743`): 552,504건 / 사기 4,258건 (0.7707%, 학습 대비 약 4배)
- ULB Credit Card:
  - `TRAIN` (`0.00~33.44h`): 170,884건 / 사기 360건 (0.2107%)
  - `VAL` (`33.44~40.35h`): 56,961건 / 사기 57건 (0.1001%)
  - `TEST` (`40.35~48.00h`): 56,962건 / 사기 75건 (0.1317%)

원본 `isFlaggedFraud` 플래그는 전체 8,213건 중 16건(0.19%)만 잡았습니다. 후반부로 갈수록 사기율이 크게 바뀌기 때문에 무작위 분할 대신 시간순 분할과 `VAL` 기준 임계치 조정이 필요합니다.

## 4. 결정: Dual-Track 평가

한쪽 데이터셋만 쓰면 장단점이 치우치므로 두 트랙을 함께 사용합니다.

1. Primary Track: PaySim 누수 제거 버전 (`data/processed/paysim/`)
   - 송금/현금인출 유형, 송수취 계좌 ID, 거래 전 잔액이 있어 복식부기 원장 구조와 맞고 SHAP 설명이 직관적입니다.
   - `newbalanceOrig`, `newbalanceDest`, `isFlaggedFraud`는 파일 읽기 단계에서 제외하고, 동일 `step`이 경계에 걸치지 않게 분할했습니다(`1~281` / `282~354` / `355~743`).
   - Phase 2에서는 사전 잔액 포함 버전(`strict_pre_tx_features`)과 잔액 정보를 뺀 행동 피처 전용 버전을 따로 비교합니다.
2. Secondary Track: ULB Credit Card Fraud (`data/processed/ulb/`)
   - 실제 유럽 카드 거래에서 낮은 사기율(0.1727%), 심야 시간대 집중(`02시` 1.7127%, `04시` 1.0412%), 소액 테스트 거래(사기 중앙값 `9.25` vs 정상 `22.00`)를 상대로 모델 일반화 성능을 확인합니다.

## 5. 영향 및 다음 단계

- 장점: 사후 누수로 부풀려진 지표 없이 비교할 수 있고, 원장 도메인 적합성과 실제 거래 검증을 함께 챙길 수 있습니다.
- 단점: 파이프라인 두 개를 관리해야 하며, PaySim 해석 시 시뮬레이터 특유의 잔액 분포를 같이 명시해야 합니다.
- 다음 단계(Phase 2): 같은 시간순 분할에서 `Rule-Only`, `IsolationForest`, `LogisticRegression`, `LightGBM`, `XGBoost`, `CatBoost`, `PyTorch TabularResNet`을 MLflow로 비교합니다.
