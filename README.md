# FinGuard Ledger

**복식부기 원장(Double-Entry Ledger) & 실시간 이상거래 탐지(FDS) 플랫폼**

외부 유료 API 없이 Python 3.12만으로 **금융권 핵심 정합성(복식부기·멱등성·동시성 제어·정산 대사)**과 **실시간 하이브리드 FDS(룰 엔진 + scikit-learn `IsolationForest`)**, 그리고 **운영 콘솔(React + TypeScript + SSE)**까지 구현한 포트폴리오 프로젝트입니다.

---

## 핵심 아키텍처

```mermaid
flowchart LR
    Client["송금 요청 (Idempotency-Key)"] --> Idem["멱등성 검증<br/>SHA-256 페이로드 대조"]
    Idem -->|중복 키 + 동일 요청| Replay["기존 응답 반환 (재기표 없음)"]
    Idem -->|중복 키 + 변조 요청| Conflict["HTTP 409 Conflict"]
    Idem -->|신규 요청| Lock["정렬된 계좌 잠금<br/>(Deadlock-Free)"]
    Lock --> FDS["실시간 하이브리드 FDS<br/>룰 70% + IsolationForest 30%"]
    FDS -->|APPROVE 0~49| Post["TRANSFER 전표 기표<br/>송금인 차변 / 수취인 대변"]
    FDS -->|HOLD 50~79| Hold["TRANSFER_HOLD 격리 기표<br/>송금인 차변 / 보류 에스크로 대변"]
    FDS -->|BLOCK 80~100| Block["즉시 차단 (전표 미생성)"]
    Hold --> Case["FDS 심사 케이스<br/>승인(HOLD_RELEASE) / 거절(HOLD_REVERSAL)"]
    Post --> Recon["정산 대사 엔진<br/>5대 불변조건 검증"]
    Case --> Recon
```

---

## 초보자도 한눈에 이해하는 핵심 금융 개념 5가지

1. **복식부기 원장 (Double-Entry Ledger)**
   - 돈이 한쪽에서 빠지면(`DEBIT` 차변) 다른 한쪽에는 **무조건 같은 금액이 들어옵니다(`CREDIT` 대변)**.
   - 모든 금액은 부동소수점 오차를 없애기 위해 정수(`amount_minor`, 원 단위)로만 저장합니다.
   - `SYS-FUNDING`(발행 계정) + `SYS-SUSPENSE-HOLD`(보류 에스크로 계정) + 모든 사용자 계좌 잔액을 더하면 **언제나 정확히 `0원`**입니다.
2. **멱등성 (`Idempotency-Key`)**
   - 송금 버튼을 실수로 두 번 눌러도 요청마다 붙는 번호표(`Idempotency-Key`)를 확인해 **딱 한 번만 송금**합니다.
   - 같은 번호표로 금액이나 수취인을 바꿔 보내면 `409 Conflict`로 차단합니다.
3. **동시성 제어 (Double-Spend & Deadlock 방어)**
   - 잔액 100만 원 계좌에서 동시에 70만 원 송금 8건이 몰려도, **정렬된 계좌 단위 잠금(`AccountLockManager`) + 낙관적 버전 잠금(`version`)**으로 정확히 1건만 성공하고 7건은 잔액 부족으로 거절됩니다.
   - `A → B`와 `B → A` 송금이 동시에 들어와도 계좌 ID를 정렬한 순서로 잠그기 때문에 데드락이 생기지 않습니다.
4. **보류 격리(`HOLD`) & 역분개(`REVERSAL`)**
   - 수상한 거래를 그냥 취소하거나 그냥 통과시키는 대신, 돈을 **보류 에스크로 계정(`SYS-SUSPENSE-HOLD`)**으로 먼저 옮겨 잠급니다.
   - 심사역이 **승인**하면 수취인에게 정산(`HOLD_RELEASE`), **거절**하면 송금인에게 되돌려주고(`HOLD_REVERSAL`) 필요 시 계좌를 동결합니다.
5. **하이브리드 FDS (룰 엔진 + 비지도 ML)**
   - **동적 룰 엔진(70%)**: 블랙리스트, 고액/초고액, 1분 내 연속 송금 급증(Velocity), 10분 누적 한도, 한도 직전 쪼개기 송금(Structuring), 신규 수취인, 심야 시간대, 계좌 Z-score 이탈.
   - **ML 모델(30%)**: `scikit-learn` `IsolationForest`로 정상 송금 분포에서 벗어난 이상치를 점수화(0~100)하고, 모든 판정에 사유 코드(`reason_codes`)와 피처 스냅샷을 함께 저장합니다.

---

## 프로젝트 구조

```text
finguard-ledger/
├── pyproject.toml
├── backend/app/
│   ├── config.py               # 시스템 계정 ID, FDS 기본 임계치, 사유코드 한글 라벨
│   ├── database.py             # SQLAlchemy 2.0 + SQLite WAL/FK/busy_timeout
│   ├── models.py               # accounts, journal_entries, ledger_postings, transfer_requests 등
│   ├── schemas.py              # Pydantic v2 요청/응답 스키마
│   ├── events.py               # 스레드 안전 SSE 브로커
│   ├── main.py                 # FastAPI 앱 팩토리 & 정적 SPA 서빙
│   ├── ledger/
│   │   ├── locking.py          # 정렬된 다중 계좌 잠금 & 멱등키 잠금
│   │   ├── service.py          # 복식부기 기표, 송금, 보류, 승인정산/역분개, 계좌동결
│   │   └── reconciliation.py   # 5대 회계 불변조건 정산 대사 엔진
│   ├── fds/
│   │   ├── features.py         # Velocity, Structuring, Z-score, 심야/신규 수취인 피처 추출
│   │   ├── rules.py            # 동적 임계치 기반 룰 평가기
│   │   ├── ml_model.py         # calibrated IsolationForest 이상치 탐지기
│   │   └── engine.py           # 룰(70%) + ML(30%) 하이브리드 FDS 엔진
│   ├── simulator/
│   │   ├── seed.py             # 초기 계좌 8개 + 정상 거래 18건 + 보류 2건 + 차단 1건 시드
│   │   └── engine.py           # 실시간 트래픽 생성기 & 원클릭 5대 시나리오 실행기
│   └── api/
│       └── routes.py           # REST & SSE 엔드포인트
├── frontend/                   # React + TypeScript + Vite + Vanilla CSS 운영 콘솔
└── tests/
    ├── conftest.py
    ├── test_ledger_invariants.py
    ├── test_fds_engine.py
    └── test_api_e2e.py
```

---

## 실행 방법

### 1) 백엔드 환경 & 테스트
```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python fastapi "uvicorn[standard]" "sqlalchemy>=2.0" "pydantic>=2.0" numpy scikit-learn httpx pytest python-multipart
.venv/bin/pytest -v
```

### 2) 프론트엔드 빌드
```bash
npm --prefix frontend install
npm --prefix frontend run build
```

### 3) 통합 서버 실행 (API + 대시보드)
```bash
PYTHONPATH=backend .venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000
```

---

## 자동화 검증(`pytest`) 항목
- `test_ledger_invariants.py`:
  - 입금·송금·보류·승인정산·거절역분개 전체 생명주기 후 5대 대사 불변조건 100% 통과
  - 동일 `Idempotency-Key` 재요청 시 재기표 0건, 페이로드 변조 시 `IdempotencyConflictError`(409)
  - 8개 스레드 동시 중복송금 경합 시 정확히 1건 성공 / 7건 거절 (음수 잔액 0건)
  - `A → B`, `B → A` 양방향 20건 동시 송금 시 데드락 0건 및 총액 보존
  - 동결 계좌 송금 차단
- `test_fds_engine.py`:
  - 정상 주간/기존 수취인 송금 승인, 블랙리스트 하드 차단, 쪼개기 송금(`STRUCTURING_PATTERN`), 계정 탈취(ATO) 에스컬레이션, `IsolationForest` 정상/이상 분리, 동적 임계치 반영
- `test_api_e2e.py`:
  - 전체 REST 엔드포인트, HTTP `Idempotency-Key` 헤더/409 충돌, 케이스 승인/거절, 설정 PATCH 및 모델 재학습, 5대 시나리오 실행 후 원장 100% 일치 확인

---

## 면접 어필 포인트
- **왜 `float` 대신 정수(`amount_minor`)를 썼는가?** → 이진 부동소수점 오차(`0.1 + 0.2 != 0.3`)로 인한 원장 1원 불일치를 원천 차단하기 위해.
- **왜 보류(`HOLD`) 거래도 전표로 기표하는가?** → 단순 플래그만 두면 고객이 보류된 금액을 다른 곳으로 중복 출금(Double-Spend)할 수 있으므로, `SYS-SUSPENSE-HOLD` 에스크로 계정으로 자금을 실제 격리해 정산·역분개까지 감사 추적성을 보장.
- **어떻게 동시성 경합과 데드락을 모두 막았는가?** → 계좌 ID를 사전순으로 정렬해 잠금을 획득하고, DB 업데이트 시 `version` 컬럼 기반 낙관적 잠금(Optimistic Locking)을 이중으로 적용.

---

## Phase 1: 실제 공개 데이터셋 비교 · 누수 감사 · 피처 파이프라인

v1의 800건 가상 데이터를 넘어, 실제 공개 금융 데이터셋 2종(**PaySim 636만 건**, **ULB 실제 카드사기 28.4만 건**)을 정량 비교하고 타겟 누수를 차단한 시간순 학습/검증/테스트 파이프라인을 구축했습니다.

- EDA 상세 리포트: [`docs/EDA-phase1-report.md`](docs/EDA-phase1-report.md)
- 데이터셋 비교·선정 근거: [`docs/ADR-001-dataset-selection.md`](docs/ADR-001-dataset-selection.md)
- 정량 지표 JSON: [`docs/artifacts/phase1_eda_metrics.json`](docs/artifacts/phase1_eda_metrics.json)

```bash
# 1) 공개 데이터셋 다운로드 및 Parquet 변환 (data/raw/, git 추적 제외)
.venv/bin/python -m ml.data.download

# 2) 정량 비교 EDA 및 타겟 누수 감사 실행
.venv/bin/python -m ml.data.eda

# 3) 누수 차단 시간순 분할 및 Parquet 피처 생성 (data/processed/)
.venv/bin/python -m ml.features.pipeline
```

---

## Phase 2: 7종 모델 비교 벤치마크 · ONNX 서빙 · SHAP · PSI

동일한 시간순 분할 위에서 **3개 트랙(`ULB 실제 카드사기`, `PaySim 사전 잔액 포함`, `PaySim 잔액 제거 Ablation`) × 최대 7종 모델**을 비교하고, `MLflow`·`Optuna`·`ONNX Runtime`·`SHAP`·`PSI` 실측 결과를 문서화했습니다.

- 벤치마크 상세 리포트: [`docs/BENCHMARK-phase2-report.md`](docs/BENCHMARK-phase2-report.md)
- 모델·런타임 선정 근거: [`docs/ADR-002-model-selection.md`](docs/ADR-002-model-selection.md)
- RTX 4060 Ti / Colab GPU 학습 노트북: [`notebooks/train_pytorch_gpu.ipynb`](notebooks/train_pytorch_gpu.ipynb)

```bash
# 1) ML 패키지 설치 (선택 의존성)
uv pip install --python .venv/bin/python -e ".[ml]"

# 2) 3개 트랙 × 최대 7종 모델 벤치마크 실행 (MLflow SQLite: mlruns/mlflow.db)
.venv/bin/python -m ml.training.benchmark

# 3) 우승 모델 ONNX 변환 및 Python Native vs ONNX Runtime 레이턴시 비교
.venv/bin/python -m ml.serving.export_onnx

# 4) SHAP 전역/개별 설명 및 Train vs Test PSI 드리프트 감사
.venv/bin/python -m ml.serving.explain
```
