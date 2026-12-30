# FinGuard Ledger

복식부기 원장(Double-Entry Ledger)과 실시간 이상거래 탐지(FDS)를 묶어서 구현한 프로젝트입니다. 외부 유료 API 없이 Python 3.12로 원장 처리, 동시성 제어, 공개 금융 데이터 기반 ML 비교, React 운영 화면까지 로컬에서 재현할 수 있게 구성했습니다.

## 구조

```mermaid
flowchart LR
    Client["송금 요청 (Idempotency-Key)"] --> Idem["멱등성 검증<br/>SHA-256 페이로드 대조"]
    Idem -->|중복 키 + 동일 요청| Replay["기존 응답 반환 (재기표 없음)"]
    Idem -->|중복 키 + 변조 요청| Conflict["HTTP 409 Conflict"]
    Idem -->|신규 요청| Lock["정렬된 계좌 잠금"]
    Lock --> FDS["실시간 하이브리드 FDS<br/>룰 + ONNX 보정 CatBoost/TreeSHAP + IF"]
    FDS -->|APPROVE 0~49| Post["TRANSFER 전표 기표<br/>송금인 차변 / 수취인 대변"]
    FDS -->|HOLD 50~79| Hold["TRANSFER_HOLD 격리 기표<br/>송금인 차변 / 보류 에스크로 대변"]
    FDS -->|BLOCK 80~100| Block["즉시 차단 (전표 미생성)"]
    Hold --> Case["FDS 심사 케이스<br/>승인(HOLD_RELEASE) / 거절(HOLD_REVERSAL)"]
    Post --> Recon["정산 대사<br/>5가지 불변조건 검사"]
    Case --> Recon
```

```text
finguard-ledger/
├── pyproject.toml
├── backend/app/
│   ├── config.py               # 시스템 계정 ID, FDS 기본 임계치, 사유코드 한글 라벨
│   ├── database.py             # SQLAlchemy 2.0 + SQLite WAL/FK/busy_timeout
│   ├── models.py               # accounts, journal_entries, ledger_postings, transfer_requests 등
│   ├── schemas.py              # Pydantic v2 요청/응답 스키마
│   ├── events.py               # 스레드 안전 SSE 브로커
│   ├── main.py                 # FastAPI 앱 팩토리 및 정적 SPA 서빙
│   ├── ledger/
│   │   ├── locking.py          # 정렬된 다중 계좌 잠금, 멱등키 잠금
│   │   ├── service.py          # 복식부기 기표, 송금, 보류, 승인정산/역분개, 계좌동결
│   │   └── reconciliation.py   # 5가지 회계 불변조건 정산 대사
│   ├── fds/
│   │   ├── features.py         # Velocity, Structuring, Z-score, 수취인 이력(dest_prior_*)
│   │   ├── feature_store.py    # Redis 7 슬라이딩 윈도우 피처 스토어 (SQL 폴백 지원)
│   │   ├── rules.py            # 동적 임계치 기반 룰 평가기
│   │   ├── ml_model.py         # IsolationForest 이상치 탐지기
│   │   ├── onnx_scorer.py      # PaySim ONNX Runtime 추론, Beta/Platt 보정, TreeSHAP
│   │   ├── ieee_scorer.py      # IEEE-CIS 실거래 샘플 ONNX 추론 및 보정·SHAP 응답기
│   │   └── engine.py           # 룰 + ONNX 보정 점수/IF 하이브리드 FDS 엔진
│   ├── data/
│   │   └── sample_ieee_transactions.json # IEEE-CIS 테스트 실거래 샘플 12건
│   ├── simulator/
│   │   ├── seed.py             # 초기 계좌 10개 및 시드 거래 생성
│   │   └── engine.py           # 실시간 트래픽 생성기 및 5가지 시나리오 실행기
│   └── api/
│       └── routes.py           # REST, SSE, IEEE-CIS 및 벤치마크 엔드포인트
├── ml/
│   ├── data/                   # PaySim, ULB, IEEE-CIS 수집 및 EDA/누수 점검
│   ├── features/               # pipeline.py(ULB/PaySim), ieee_cis.py(시간순 135피처)
│   ├── evaluation/             # PR-AUC, Recall@FPR, Brier/ECE, 비용 지표, PSI 드리프트
│   ├── training/               # benchmark.py, calibration.py, benchmark_ieee_cis.py, PyTorch
│   └── serving/                # ONNX 변환 및 레이턴시 측정, SHAP 설명기
├── notebooks/
│   └── train_pytorch_gpu.ipynb # RTX 4060 Ti / Colab GPU 학습용 노트북
├── frontend/                   # React + TypeScript + Vite + Vanilla CSS 운영 콘솔
└── tests/
    ├── conftest.py
    ├── test_ledger_invariants.py
    ├── test_fds_engine.py
    ├── test_api_e2e.py
    ├── test_ml_pipeline.py
    ├── test_ml_phase2.py
    └── test_phase3_infra.py
```

## 주요 구현 내용

1. 복식부기 원장 (`backend/app/ledger/`)
   - 출금(DEBIT 차변)과 입금(CREDIT 대변)을 항상 한 쌍의 분개로 기록하고, 차변 합계와 대변 합계가 다르면 저장하지 않습니다.
   - `SYS-FUNDING`(발행 계정), `SYS-SUSPENSE-HOLD`(보류 에스크로 계정), 사용자 계좌 잔액을 모두 더하면 항상 0원이 됩니다.
2. 멱등성 및 동시성 제어 (`locking.py`, `service.py`)
   - 요청마다 `Idempotency-Key`와 페이로드 SHA-256 해시를 저장합니다. 같은 키로 동일 요청이 오면 재기표 없이 기존 응답을 돌려주고, 내용이 바뀌어 오면 `409 Conflict`를 반환합니다.
   - 계좌 ID를 정렬한 순서로 잠금을 잡고 DB 업데이트 시 `version` 컬럼으로 낙관적 잠금을 확인해 동시 출금 경합과 데드락을 방지합니다.
3. 보류 격리 및 역분개 (`service.py`)
   - FDS에서 보류(`HOLD`) 판정이 난 거래는 플래그만 남기지 않고 `SYS-SUSPENSE-HOLD` 계정으로 금액을 옮겨 잠급니다.
   - 심사 승인 시 수취인에게 정산(`HOLD_RELEASE`), 거절 시 송금인에게 되돌리는 역분개(`HOLD_REVERSAL`) 전표를 새로 추가합니다.
4. 이상거래 탐지 (`backend/app/fds/`)
   - v1 API 데모에서는 동적 룰(70%)과 `IsolationForest`(30%)를 묶어 0~100점 위험도와 사유 코드를 반환합니다.
   - 실제 대용량 데이터 기준 모델 비교와 ONNX 서빙 검토는 아래 Phase 1, Phase 2에서 따로 진행했습니다.

## 설계 메모

- 금액은 부동소수점 오차(`0.1 + 0.2 != 0.3`)를 피하려고 정수(`amount_minor`, 원 단위)로만 저장합니다.
- 보류(`HOLD`) 거래도 실제 전표로 에스크로 계정에 격리해야 보류 중인 잔액을 다른 거래로 다시 빼가는 일을 막고 감사 기록을 남길 수 있습니다.
- 기존 전표는 수정하거나 삭제하지 않고 역분개 전표를 추가해 이력을 보존합니다.

## 실행 방법

백엔드 환경 및 테스트:

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/pytest -v
```

ML·인프라 의존성까지 함께 설치할 때는 아래 명령을 사용합니다.

```bash
uv pip install --python .venv/bin/python -e ".[dev,ml,infra]"
```

프론트엔드 빌드:

```bash
npm --prefix frontend install
npm --prefix frontend run build
```

통합 서버 실행 (API + 대시보드):

```bash
PYTHONPATH=backend .venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000
```

## 테스트 항목

- `test_ledger_invariants.py`: 입금, 송금, 보류, 승인정산, 거절역분개 이후 5가지 정산 대사 조건 통과, 멱등키 재요청 및 409 충돌, 8개 스레드 동시 중복송금(1건 성공/7건 거절), 양방향 20건 동시 송금 데드락 없음, 동결 계좌 송금 차단.
- `test_fds_engine.py`: 정상 거래 승인, 블랙리스트 차단, 쪼개기 송금 감지, 계정 탈취 패턴 점수 상승, `IsolationForest` 분리 확인, 동적 임계치 반영.
- `test_api_e2e.py`: REST 엔드포인트, `Idempotency-Key` 헤더와 409 응답, 케이스 승인/거절, 설정 PATCH 및 재학습, 5가지 시나리오 실행 후 원장 일치 확인.
- `test_ml_pipeline.py`: 금지 컬럼 미포함, 인과적 피처의 미래 행 미참조, 시간순 분할 비중첩, 결측/무한대 없음.
- `test_ml_phase2.py`: 평가지표 계산, PSI 드리프트 판별, PyTorch 출력 범위, ONNX 수치 동등성(`max_abs_diff < 1e-4`).

## Phase 1: 공개 데이터셋 비교, 누수 점검, 피처 파이프라인

초기 800건 가상 데이터 대신 공개 금융 데이터셋 2종(PaySim 636만 건, ULB 실제 카드 사기 28.4만 건)을 받아 비교하고, 사후 컬럼 누수를 제외한 시간순 분할 파이프라인을 만들었습니다.

- EDA 리포트: [`docs/EDA-phase1-report.md`](docs/EDA-phase1-report.md)
- 데이터셋 선정 기록: [`docs/ADR-001-dataset-selection.md`](docs/ADR-001-dataset-selection.md)
- 지표 JSON: [`docs/artifacts/phase1_eda_metrics.json`](docs/artifacts/phase1_eda_metrics.json)

```bash
# 공개 데이터셋 다운로드 및 Parquet 변환 (data/raw/, git 추적 제외)
.venv/bin/python -m ml.data.download

# 비교 EDA 및 타겟 누수 점검
.venv/bin/python -m ml.data.eda

# 시간순 분할 및 Parquet 피처 생성 (data/processed/)
.venv/bin/python -m ml.features.pipeline
```

## Phase 2: 최대 8종 모델 비교, ONNX 서빙, SHAP, PSI

같은 시간순 분할에서 3개 트랙(ULB 실제 카드 사기, PaySim 사전 잔액 포함, PaySim 잔액·`day_of_month` 제거 Ablation)으로 최대 8종 모델(규칙, 비지도, 선형, Optuna GBDT 3종, PyTorch TabularResNet, GBDT 블렌드 앙상블)을 비교하고, MLflow, Optuna, ONNX Runtime, SHAP, PSI 결과를 기록했습니다.

- `ulb_real_world`: `xgboost` 선정 (`VAL PR-AUC 0.78978 -> 0.79168`, `ROC-AUC 0.98699`, `Cost/10k 306.34`, ONNX `p99 0.0622ms`).
- `paysim_behavior_only`: `day_of_month` 제거 및 `scale_pos_weight` 탐색으로 `lightgbm`이 `TEST PR-AUC 0.24026 -> 0.53255`로 개선되었고, 우승 `catboost`는 `TEST PR-AUC 0.52917 -> 0.55316`, `Rec@1%FPR 0.6235`, 예측 점수 `PSI 0.11331 -> 0.00656(안정)`(경보·주의 피처 `0개`)을 기록했습니다.
- 벤치마크 리포트: [`docs/BENCHMARK-phase2-report.md`](docs/BENCHMARK-phase2-report.md)
- 모델/런타임 선정 기록: [`docs/ADR-002-model-selection.md`](docs/ADR-002-model-selection.md)
- RTX 4060 Ti / Colab GPU 학습 노트북: [`notebooks/train_pytorch_gpu.ipynb`](notebooks/train_pytorch_gpu.ipynb)

```bash
# ML 선택 의존성 설치
uv pip install --python .venv/bin/python -e ".[ml]"

# 3개 트랙 x 최대 8종 모델 벤치마크 (MLflow SQLite: mlruns/mlflow.db)
.venv/bin/python -m ml.training.benchmark

# 우승 모델 ONNX 변환 및 Python Native vs ONNX Runtime 레이턴시 비교
.venv/bin/python -m ml.serving.export_onnx

# SHAP 전역/개별 기여도 및 Train vs Test PSI 드리프트 점검
.venv/bin/python -m ml.serving.explain
```

## Phase 3: 분산 인프라 연동 및 비교 벤치마크

기존 SQLite 로컬 모드를 그대로 유지하면서, 선택 환경변수로 PostgreSQL 16, Redis 7, Redpanda, ONNX Runtime을 연결할 수 있게 확장했습니다. 3가지 워크로드(DB 동시성/이중 출금, 15,000건 피처 조회, 비동기 이벤트 처리)를 Docker 컨테이너로 실측해 비교했습니다.

- 벤치마크 리포트: [`docs/BENCHMARK-phase3-infra.md`](docs/BENCHMARK-phase3-infra.md)
- 인프라 선정 기록: [`docs/ADR-003-infra-selection.md`](docs/ADR-003-infra-selection.md)
- 지표 JSON: [`docs/artifacts/phase3_infra_benchmark.json`](docs/artifacts/phase3_infra_benchmark.json)
- 통합 테스트: `tests/test_phase3_infra.py` (PostgreSQL 행 잠금 이중 출금/데드락 방지, Redis 슬라이딩 윈도우 정합성, ONNX 스코어러, Redpanda 송수신 왕복)

```bash
# 인프라 선택 의존성 설치
uv pip install --python .venv/bin/python -e ".[infra]"

# PostgreSQL 16, Redis 7, Redpanda 기동
docker compose up -d postgres redis redpanda

# 3종 인프라 비교 벤치마크 실행 (별도 격리 DB 지정 필수: 앱 DB finguard 보호)
FINGUARD_BENCH_PG_URL=postgresql+psycopg://finguard_bench:finguard_bench_dev@127.0.0.1:5432/finguard_bench \
PYTHONPATH=backend:. .venv/bin/python -m benchmarks.infra_benchmark

# 전체 테스트 (별도 격리 테스트 DB 지정 시 PostgreSQL 통합 테스트까지 실행)
FINGUARD_TEST_PG_URL=postgresql+psycopg://finguard_test:finguard_test_dev@127.0.0.1:5432/finguard_test \
PYTHONPATH=backend:. .venv/bin/pytest -v

# 컨테이너 종료
docker compose down
```

앱 컨테이너까지 함께 띄울 때는 `.env.example`을 참고해 `docker compose --profile app up --build`를 사용합니다.

## Phase 4: 운영 대시보드 연동, 2단계 잠금 분리, CI

- 보류 계정 잠금 분리 (`locking.py`, `service.py`): `canonical_lock_order`(사용자 계좌 `rank 0` -> 시스템 계정 `rank 1`)를 적용하고 `APPROVE` 경로에서 `SYS-SUSPENSE-HOLD` 선잠금을 제거했습니다. 재측정 결과 PostgreSQL 16 `c=8` 처리량이 `53.58 -> 74.45 TPS`(+39.0%), `c=16`이 `47.92 -> 68.36 TPS`(+42.7%)로 올랐고 p99 지연은 각각 `27.5%`, `28.7%` 줄었습니다.
- 대시보드 벤치마크 탭 (`GET /api/analytics/benchmarks`, `BenchmarksView.tsx`): Phase 2(트랙별 최대 8종 모델 비교표, ONNX `batch=1` 지연시간, SHAP 상위 피처, PSI 드리프트)와 Phase 3(PostgreSQL/SQLite 동시성, Redis 파이프라인, Redpanda 이벤트 처리) 결과를 운영 화면 5번째 탭에서 바로 확인할 수 있습니다.
- CI (`.github/workflows/ci.yml`): `main` 브랜치 푸시·PR마다 Python 3.12 `pytest`와 Node 22 프론트엔드 빌드를 자동 실행합니다.

## Phase 5: 확률 캘리브레이션, 실시간 ONNX 자동 연동, 거래별 TreeSHAP

- 비용·Brier 동점 타이브레이커 및 `logloss` 조기 종료: `ml/evaluation/metrics.py`에 Brier·ECE를 추가하고 `ml/training/benchmark.py`에서 `VAL PR-AUC` 동점 시 기대 비용과 Brier로 선정하도록 변경했습니다.
- 단조 연속형 5-fold OOF 확률 보정 (`ml/training/calibration.py`): `raw`, `platt`, `beta`, `isotonic` 4종을 비교하되 동률 계단 함수로 비용이 급등하는 `isotonic`은 비교 기준으로만 두고 운영 선정은 `(raw, platt, beta)`로 제한했습니다. `ulb_real_world`에서 PyTorch TabularResNet Beta 보정이 Brier `0.001558 -> 0.000395`(-74.6%), ECE `0.002488 -> 0.000123`(-95.1%), 비용/1만건 `346.7 -> 312.5`로 개선됐고, 연속형 블렌드(`0.1 LGB + 0.7 XGB + 0.2 PT`)가 `TEST PR-AUC 0.80608`, `비용/1만건 299.3`을 기록했습니다. `paysim_behavior_only` 서빙 `catboost`는 Beta 보정으로 `TEST PR-AUC 0.55316`을 유지하며 비용 `4,029.1 -> 3,992.5`로 줄었습니다.
- 실시간 ONNX·TreeSHAP 및 수취인 이력 연동 (`backend/app/fds/features.py`, `feature_store.py`, `onnx_scorer.py`): 실제 수취인 입금 이력(`dest_prior_*`)을 SQL/Redis 양쪽에서 반영하고 운영 임계치 앵커 매핑(`_prob_to_risk_score`)을 적용해 정상(`score=1`)과 계정 탈취형(`score=98`)을 뚜렷하게 구분합니다.
- 캘리브레이션 재실행: `PYTHONPATH=backend:. .venv/bin/python -u -m ml.training.calibration`

## Phase 7: IEEE-CIS 실거래 결제 사기 트랙 (59만 건, 시간순 분할)

- 데이터셋: Vesta Corp `IEEE-CIS Fraud Detection` (`590,540`건, 사기 `20,663`건 = `3.50%`, `182`일, Identity 조인 `23.84%`). 엄격한 시간순 `70/15/15` 분할과 과거 행만 참조하는 `card1`/`uid` 행동 피처, `train` 기준 `V` 피처 상위 `50`개 선별(`135`개 피처)을 적용했습니다. `pandas 3.0` `StringDtype` 판별 버그를 수정해 31개 범주형·문자열 컬럼을 복원한 결과입니다.
- 결과 요약 (`docs/BENCHMARK-phase7-ieee-cis.md`, `docs/ADR-004-ieee-cis-real-dataset.md`):
  - `rule_baseline` (`beta`): `TEST PR-AUC 0.06837`, `비용/1만건 19,303.9`
  - `logistic_regression` (`platt`): `TEST PR-AUC 0.16361`, `비용/1만건 12,878.4`
  - `pytorch_tabular_resnet` (`beta`): `TEST PR-AUC 0.40800`, `Brier 0.04949 -> 0.02535`, `비용/1만건 12,592.8`
  - `catboost` (`beta`): `TEST PR-AUC 0.48168`, `비용/1만건 9,767.6`
  - `lightgbm` (`beta`, 단일 ONNX): `TEST PR-AUC 0.53505`, `비용/1만건 9,002.6`, ONNX `diff=1e-06`, `p99 0.1700ms`, 단일 모델 점수 PSI `0.0089(안정)`
  - `xgboost` (`beta`): `TEST PR-AUC 0.53967`, `비용/1만건 9,186.4`
  - `calibrated_gbdt_blend` (`0.6 LGB + 0.4 XGB`): `TEST PR-AUC 0.54113`, `비용/1만건 8,961.7`
  - `calibrated_gbdt_pt_blend` (`0.6 LGB + 0.3 XGB + 0.1 PT`): `TEST PR-AUC 0.54321`, `ROC-AUC 0.90872`, `비용/1만건 8,840.3`
- 대시보드 연동: `BenchmarksView` 하단 Phase 7 섹션에서 모델 비교표, TreeSHAP 상위 8개, 실제 테스트 거래 12건(`GET /api/fds/ieee-samples`, `POST /api/fds/score-ieee-sample`) ONNX 추론을 제공합니다.

```bash
# IEEE-CIS 다운로드·전처리·단계별 학습 (각 단계 캐시 저장)
.venv/bin/python -u -m ml.data.download
.venv/bin/python -u -m ml.features.ieee_cis
for st in base lgb xgb cb pt report; do
  PYTHONPATH=backend:. .venv/bin/python -u -m ml.training.benchmark_ieee_cis --stage "$st"
done
```
