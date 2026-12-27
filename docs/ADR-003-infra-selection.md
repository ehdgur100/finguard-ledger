# ADR-003: 분산 인프라 및 실시간 서빙 스택 선정

상태: 채택 (2026-12-27)
근거 문서: [`docs/BENCHMARK-phase3-infra.md`](BENCHMARK-phase3-infra.md), [`docs/artifacts/phase3_infra_benchmark.json`](artifacts/phase3_infra_benchmark.json), [`docs/ADR-002-model-selection.md`](ADR-002-model-selection.md)

## 배경

v1은 단일 프로세스 SQLite WAL, SQL 테이블 기반 피처 집계, 동기 인라인 이벤트 처리로 동작합니다. 로컬 실행에는 단순하지만 여러 API 인스턴스 배포, 거래 이력 누적 시 조회 지연 증가, 후속 분석 작업으로 인한 결제 응답 지연 문제가 생깁니다. Phase 3에서는 동일한 워크로드로 각 계층 대안을 비교 측정해 운영 모드 스택과 로컬 폴백 구조를 정합니다.

## 결정 요약

| 계층 | 로컬 기본값 | 운영(Docker Compose) 채택 | 선정 이유 |
| --- | --- | --- | --- |
| 원장 DB | SQLite WAL + `AccountLockManager` | PostgreSQL 16 (`SELECT ... FOR UPDATE` + `version`) | 단일 노드 TPS는 SQLite가 높으나(`109.6` vs `52.64`), 다중 컨테이너 수평 확장/행 잠금/복제/백업을 위해 PostgreSQL 필요 |
| 온라인 피처 스토어 | SQL 집계 폴백 | Redis 7 파이프라인 (`ZSET`, `SET`, `HASH`) | 15,000건 기준 p50 `12.48배`, p99 `4.76배` 단축 및 `1000/1000` 정합성 일치 |
| 비동기 이벤트 버스 | 인메모리 SSE만 사용 | Redpanda (Kafka 호환) | 호출자 p50 `12.203ms` -> `0.006ms` 분리, 300/300 소비, JVM/ZooKeeper 없이 단일 컨테이너 512MB 구동 |
| 실시간 ML 런타임 | `IsolationForest` | ONNX Runtime 단일 스레드 CPU + `IsolationForest` 보조 | ADR-002 기준 `batch=1` p99 `3.38배~11.86배` 단축 (`paysim_behavior_only__catboost.onnx` `0.1113ms`) |

## 비교 검토

### 1. 원장 DB: SQLite WAL vs PostgreSQL 16

- 측정 결과 (2단계 계층 잠금 전 -> 후):
  - 잠금 분리 전: `c=1/8/16`에서 SQLite WAL `109.60 / 103.54 / 107.72 TPS`, PostgreSQL 16 `52.64 / 53.58 / 47.92 TPS` (`p99 51.47 / 300.30 / 925.92ms`).
  - 잠금 분리 후(`canonical_lock_order`: 사용자 계좌 `rank 0` -> 시스템 계정 `rank 1`): SQLite WAL `107.18 / 79.72 / 79.24 TPS` (`p99 23.20 / 372.32 / 877.14ms`), PostgreSQL 16 `50.26 / 74.45 / 68.36 TPS` (`p99 36.03 / 217.61 / 659.91ms`).
  - 4프로세스 이중 출금 경합(`ACC-HOT` 10만 원, 12건 동시 출금)에서는 양쪽 모두 1건 성공, 11건 거절, 음수 잔액 0건, 정산 대사 통과였으며 소요 시간은 PostgreSQL(`2.3422초`)이 SQLite(`2.5767초`)보다 짧았습니다.
- 결정:
  - 단일 프로세스 로컬 개발/테스트에는 설정이 없는 SQLite WAL을 그대로 유지합니다.
  - 다중 API 인스턴스 운영 환경에서는 PostgreSQL 16과 2단계 계층 잠금을 채택합니다.
  - `HOLD` 비중이 매우 높은 트래픽으로 확장할 때는 `SYS-SUSPENSE-HOLD` 계정을 여러 샤드로 분리해 경합을 줄입니다.

### 2. 실시간 피처 조회: PostgreSQL SQL 집계 vs Redis 7

- 측정 결과:
  - 15,000건(200계좌)에서 SQL 집계는 p50 `3.154ms`, p99 `3.985ms`, max `4.528ms`였습니다.
  - Redis 7 단일 파이프라인은 p50 `0.249ms`, p99 `0.816ms`, max `3.456ms`로 p50 기준 `12.67배` 빨랐고, 1,000건 전체에서 SQL 결과와 100% 일치했습니다.
- 결정:
  - 결제선 피처 조회는 Redis 7을 우선 사용하고, Redis 연결 실패나 타임아웃 시 `features.py`에서 SQL 집계로 폴백합니다.
  - 키 구조는 `tx10m:{sender_id}`(Sorted Set, TTL 900초), `benef:{sender_id}`(Set), `hist:{sender_id}`(Hash)로 제한해 메모리 증가를 제어합니다.

### 3. 이벤트 브로커: 동기 인라인 vs Redpanda (Kafka 호환)

- 대안 검토:
  - Apache Kafka(JVM 기반): 운영 사례가 가장 많지만 개발 환경 메모리 요구가 크고 설정이 무겁습니다.
  - Redpanda: Kafka API 및 `confluent-kafka` 클라이언트와 호환되면서 C++ 단일 바이너리(컨테이너 `--memory 512M`)로 빠르게 기동됩니다.
- 측정 결과:
  - 후속 작업 `12ms` 기준 동기 인라인 호출자 지연은 p50 `12.225ms`(`81.77 TPS`)였습니다.
  - Redpanda 비동기 발행은 호출자 p50 `0.005ms`, 300건 전체 발행+플러시 `4.5ms`(flush `2.451ms`, 미전송 0건), 소비 `300/300`이었습니다.
  - 단, 단일 컨슈머 처리 시간은 `3.7123초`, p99 lag는 `3655.257ms`였습니다.
- 결정:
  - 감사 집계, 설명 생성, 알림 등 응답 경로 밖의 작업은 Redpanda 토픽(`finguard.transfers.events`, 파티션 키=`sender_account_id`)으로 분리합니다.
  - 프로세스 강제 종료 시 이벤트 유실을 막아야 하는 운영 환경에서는 Transactional Outbox 테이블과 `acks=all` 구성을 추가합니다.

### 4. 호환성 원칙

환경변수(`FINGUARD_DATABASE_URL`, `FINGUARD_REDIS_URL`, `FINGUARD_KAFKA_BOOTSTRAP`, `FINGUARD_ONNX_MODEL_PATH`)를 비워 두면 Docker 없이도 기존 SQLite WAL과 인메모리 락/SQL 피처/IsolationForest로 그대로 동작합니다.

## 후속 과제

- `HOLD` 트래픽 집중 시 `SYS-SUSPENSE-HOLD` 샤딩 검토
- Redpanda 3개 컨슈머 병렬 실행 시 lag 감소폭 측정
- Transactional Outbox 패턴 기반 발행 보장 추가
