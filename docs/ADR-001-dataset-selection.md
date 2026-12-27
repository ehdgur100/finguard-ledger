# ADR-001: 이상거래 탐지(FDS) 데이터셋 비교 및 선정

- **상태**: 채택 완료 (Accepted — Phase 1)
- **관련 산출물**: [`docs/EDA-phase1-report.md`](./EDA-phase1-report.md), [`docs/artifacts/phase1_eda_metrics.json`](./artifacts/phase1_eda_metrics.json), [`ml/data/eda.py`](../ml/data/eda.py), [`ml/features/pipeline.py`](../ml/features/pipeline.py)

---

## 1. 배경 (Context)

초기 v1 프로토타입은 `scikit-learn` `IsolationForest`에 **코드로 생성한 800건 랜덤 데이터**를 넣고 학습했습니다. 하지만 이 방식은 다음과 같은 명확한 한계가 있습니다.

1. 고객·계좌별 소비 리듬, 시간대별 변동, 극단적 클래스 불균형 등 실제 금융 거래 특성이 반영되지 않음.
2. 오탐률 제약 하의 실제 탐지율(`Recall@FPR=1%`), `PR-AUC`, 시간축 드리프트(Temporal Drift) 같은 정량 평가가 불가능함.
3. 모델 간 성능 비교(`Rule` vs 비지도 ML vs 지도 트리 모델 vs 딥러닝)의 객관적 근거가 없음.

따라서 실제 공개 벤치마크 데이터셋 2종을 직접 수집해 **동일한 정량 기준으로 비교·감사**한 뒤 학습/평가 데이터 전략을 확정합니다.

---

## 2. 후보 데이터셋 정량 비교

| 평가 기준 | 기존 v1 가상 데이터 | PaySim (전체 / `TRANSFER`+`CASH_OUT`) | ULB Credit Card Fraud (OpenML 1597) |
| :--- | :--- | :--- | :--- |
| **데이터 성격** | 코드 내 단순 난수 생성 | 모바일 계좌 송금·출금 시뮬레이터 | **실제 유럽 카드 거래** (PCA 익명화) |
| **규모 (행 수)** | 800건 | 6,362,620건 / **2,770,409건** | **284,807건** |
| **기간** | 없음 | 약 30.9일 (`step` 1~743시간) | 약 48.0시간 (약 2일) |
| **사기 건수 / 비율** | 가상 | 8,213건 / **0.1291%** (필터 후 **0.2965%**) | 492건 / **0.1727%** |
| **클래스 불균형** | - | `1 : 774` (필터 후 `1 : 336`) | `1 : 578` |
| **결측치** | 0 | 0 | 0 |
| **계좌·원장 적합성** | 낮음 | **높음** (`nameOrig`, `nameDest`, 거래 유형, 거래 전 잔액 보유) | 낮음 (계좌 ID 없음, PCA `V1..V28`) |
| **SHAP 도메인 해석** | 제한적 | **높음** (금액·비율·시간·과거 이력 등 직관적 설명 가능) | 낮음 (`V17`, `V14` 등 의미 비공개) |
| **누수·아티팩트 위험** | - | **매우 높음** (사후 잔액 누수 + 전액 인출 시뮬레이터 특성) | 낮음 (단, 카드 ID 부재로 계좌 누적 피처 불가) |

---

## 3. PaySim 타겟 누수(Target Leakage) 실측 감사 결과

단순히 "PaySim을 쓰겠다"고 결정하는 대신, 실제 2,770,409건(`TRANSFER` + `CASH_OUT`)에서 **누수와 시뮬레이터 특성을 직접 수치로 검증**했습니다.

| 점검 항목 | 사기 거래 비중 | 정상 거래 비중 | 단일 피처 ROC-AUC | 판정 및 조치 |
| :--- | :---: | :---: | :---: | :--- |
| `newbalanceOrig == 0` (`oldbalanceOrg > 0`) | 97.55% | 42.72% | 0.5388 (`newbalanceOrig`) | **사후 누수** → 원본 컬럼 읽기 단계부터 제외 |
| `|(oldbalanceOrg - amount) - newbalanceOrig| > 0.01` | 1.42% | 91.60% | **0.9772** (`abs_errorBalanceOrig`) | **사후 누수** → 절대 사용 금지 |
| `oldbalanceDest == 0` & `newbalanceDest == 0` | 49.56% | 0.06% | - | **사후 누수** → 절대 사용 금지 |
| `|oldbalanceOrg - amount| < 0.01` (`oldbalanceOrg > 0`) | **97.63%** | **0.00%** | **0.9881** (PR-AUC **0.9763**) | **사전 시뮬레이터 아티팩트** → 별도 Ablation 실험 분리 |

### 시간순 분할 시 사기율 드리프트(Temporal Drift) 발견
- **PaySim** (`step` 비중첩 경계):
  - `TRAIN` (`step 1~281`): 1,672,907건 / 사기 3,193건 (**0.1909%**)
  - `VAL` (`step 282~354`): 544,998건 / 사기 762건 (**0.1398%**)
  - `TEST` (`step 355~743`): 552,504건 / 사기 4,258건 (**0.7707%** — 학습 대비 약 4배 급증!)
- **ULB Credit Card**:
  - `TRAIN` (`0.00~33.44h`): 170,884건 / 사기 360건 (**0.2107%**)
  - `VAL` (`33.44~40.35h`): 56,961건 / 사기 57건 (**0.1001%**)
  - `TEST` (`40.35~48.00h`): 56,962건 / 사기 75건 (**0.1317%**)

> **실무 인사이트**: PaySim 원본의 내장 규칙 플래그(`isFlaggedFraud`)는 전체 8,213건 중 **단 16건(0.19%)**만 탐지했습니다. 또한 PaySim은 후반부로 갈수록 사기율이 크게 달라지므로, **무작위 분할이 아닌 시간순 분할 + `VAL` 기반 임계치 튜닝**이 필수입니다.

---

## 4. 결정 사항 (Decision): Dual-Track 평가 전략 채택

두 데이터셋의 강점과 한계가 서로 보완적이므로, 단일 데이터셋만 고집하지 않고 **Dual-Track 평가 전략**을 채택합니다.

1. **Primary Track — PaySim 누수 차단 버전 (`data/processed/paysim/`)**
   - **선정 이유**: 송금/현금인출 유형, 송·수취 계좌 ID, 거래 전 잔액이 있어 **`FinGuard Ledger` 복식부기 원장 구조와 직접 연결**되고 SHAP 사유 설명이 직관적임.
   - **안전장치**:
     - `newbalanceOrig`, `newbalanceDest`, `isFlaggedFraud`는 파일 로딩 단계에서부터 배제.
     - 동일 `step`이 분할 경계에 걸치지 않는 엄격한 시간순 분할(`1~281` / `282~354` / `355~743`).
     - Phase 2에서 **두 가지 피처 세트를 모두 비교(Ablation)**:
       - `strict_pre_tx_features` (사전 잔액 비율·전액 인출 여부 포함)
       - `no_drain_artifact_features` (`exact_drain_request`, `orig_bal_minus_amount_ratio` 제외; 단, `amount_to_orig_bal_ratio`가 여전히 강한 사전 신호(단일 ROC-AUC 0.8999)를 유지하므로 Phase 2 SHAP 리포트에서 잔액 계열 피처 기여도를 투명하게 공개)
2. **Secondary Track — ULB Credit Card Fraud (`data/processed/ulb/`)**
   - **선정 이유**: 시뮬레이터가 아닌 **실제 금융 거래** 데이터에서 0.1727% 극단 불균형, 심야 위험 집중(`02시` 사기율 **1.7127%**, `04시` **1.0412%**), 소액 카드 테스트 패턴(사기 중앙값 `9.25` vs 정상 `22.00`)을 대상으로 모델 일반화 성능을 교차 검증하기 위함.

---

## 5. 결과 및 다음 단계 (Phase 2 계획)

- **장점**: 허수 지표(ROC-AUC 0.999) 없이 재현 가능한 공정 비교 기반을 확보했고, 원장 도메인 적합성과 실제 거래 일반화 검증을 모두 충족.
- **트레이드오프**: 데이터 파이프라인 2개를 유지해야 하며, PaySim은 시뮬레이터 기반 잔액 특성을 해석 시 반드시 병기해야 함.
- **다음 단계 (Phase 2)**:
  - 동일 시간순 분할에서 **`Rule-Only` vs `IsolationForest` vs `LogisticRegression` vs `LightGBM` vs `XGBoost` vs `CatBoost` vs PyTorch 딥러닝 모델(RTX 4060 Ti / Colab 학습 노트북)** 정량 비교 (`MLflow` 추적, `PR-AUC`, `Recall@FPR=1%`, 추론 지연시간, `SHAP`).
