"""Redpanda(Kafka 호환) 거래 이벤트 프로듀서.

계좌 ID(`sender_account_id`)를 파티션 키로 지정해 같은 계좌에서 발생한 거래의 순서를 유지합니다.
`published_at_ms` 타임스탬프를 함께 넣어 컨슈머 워커가 종단간 지연시간(lag)을 계산할 수 있게 합니다.
"""

from __future__ import annotations

import json
import time
from typing import Any


class TransferEventProducer:
    """confluent-kafka 기반 비동기 거래 이벤트 발행기."""

    def __init__(self, bootstrap_servers: str, topic: str = "finguard.transfers.events") -> None:
        from confluent_kafka import Producer

        self.bootstrap_servers = bootstrap_servers
        self.topic = topic
        self._producer = Producer(
            {
                "bootstrap.servers": bootstrap_servers,
                "linger.ms": 2,
                "acks": "1",
                "message.timeout.ms": 5000,
            }
        )
        self.published_count = 0

    def publish(self, event: dict[str, Any], *, key: str | None = None, topic: str | None = None) -> None:
        """거래 완료 이벤트를 JSON으로 직렬화해 토픽에 비동기 적재합니다."""
        payload = {**event}
        payload.setdefault("published_at_ms", int(time.time() * 1000))
        partition_key = key or str(event.get("sender_account_id", "unknown"))
        target_topic = topic or self.topic

        self._producer.produce(
            target_topic,
            key=partition_key.encode("utf-8"),
            value=json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8"),
        )
        self._producer.poll(0)
        self.published_count += 1

    def flush(self, timeout: float = 5.0) -> int:
        """버퍼에 남은 메시지를 브로커로 전송 완료하고 미전송 건수를 반환합니다."""
        return int(self._producer.flush(timeout))
