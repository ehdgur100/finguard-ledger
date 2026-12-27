"""Redpanda(Kafka 호환) 비동기 거래 이벤트 컨슈머 워커.

API 서버가 송금 응답을 먼저 반환한 뒤, 후속 감사 집계나 모델 분석(예: SHAP/지표 누적)을
별도 워커 프로세스에서 처리하기 위한 컨슈머입니다.

실행 예시:
    PYTHONPATH=backend python -m app.streaming.consumer --max-messages 100
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any, Callable


class TransferEventConsumer:
    """지정된 토픽에서 거래 이벤트를 소비하고 종단간 lag 및 처리 건수를 기록합니다."""

    def __init__(
        self,
        bootstrap_servers: str,
        topic: str = "finguard.transfers.events",
        group_id: str = "finguard-risk-worker",
        *,
        auto_offset_reset: str = "earliest",
        redis_url: str = "",
        key_prefix: str = "finguard",
    ) -> None:
        from confluent_kafka import Consumer

        self.bootstrap_servers = bootstrap_servers
        self.topic = topic
        self.group_id = group_id
        self.key_prefix = key_prefix
        self._redis = None
        if redis_url:
            import redis

            self._redis = redis.Redis.from_url(redis_url, decode_responses=True)

        self._consumer = Consumer(
            {
                "bootstrap.servers": bootstrap_servers,
                "group.id": group_id,
                "auto.offset.reset": auto_offset_reset,
                "enable.auto.commit": True,
                "session.timeout.ms": 10000,
            }
        )
        self._consumer.subscribe([topic])

    def consume_loop(
        self,
        *,
        max_messages: int | None = None,
        idle_timeout_sec: float = 5.0,
        handler: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """메시지를 소비해 handler를 실행하고 처리 건수와 lag 통계를 반환합니다."""
        consumed = 0
        lags_ms: list[float] = []
        last_msg_at = time.monotonic()

        try:
            while True:
                if max_messages is not None and consumed >= max_messages:
                    break
                msg = self._consumer.poll(0.2)
                if msg is None:
                    if idle_timeout_sec > 0 and (time.monotonic() - last_msg_at) >= idle_timeout_sec:
                        break
                    continue
                if msg.error():
                    continue

                last_msg_at = time.monotonic()
                payload = json.loads(msg.value().decode("utf-8"))
                pub_ms = payload.get("published_at_ms")
                if pub_ms is not None:
                    lags_ms.append(max(0.0, time.time() * 1000.0 - float(pub_ms)))

                if handler is not None:
                    handler(payload)

                if self._redis is not None:
                    self._redis.incr(f"{self.key_prefix}:stream:consumed_count")

                consumed += 1
        finally:
            self._consumer.close()

        summary: dict[str, Any] = {"consumed": consumed, "lags_ms": lags_ms}
        return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="FinGuard Ledger Redpanda 컨슈머 워커")
    parser.add_argument("--bootstrap", default=os.getenv("FINGUARD_KAFKA_BOOTSTRAP", "127.0.0.1:19092"))
    parser.add_argument("--topic", default=os.getenv("FINGUARD_KAFKA_TRANSFER_TOPIC", "finguard.transfers.events"))
    parser.add_argument("--group-id", default="finguard-risk-worker")
    parser.add_argument("--max-messages", type=int, default=None)
    parser.add_argument("--idle-timeout", type=float, default=5.0)
    args = parser.parse_args()

    worker = TransferEventConsumer(
        bootstrap_servers=args.bootstrap,
        topic=args.topic,
        group_id=args.group_id,
        redis_url=os.getenv("FINGUARD_REDIS_URL", ""),
    )
    result = worker.consume_loop(max_messages=args.max_messages, idle_timeout_sec=args.idle_timeout)
    print(f"[컨슈머 종료] 처리 건수: {result['consumed']}")


if __name__ == "__main__":
    main()
