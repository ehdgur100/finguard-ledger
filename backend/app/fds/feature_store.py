"""Redis 기반 온라인 피처 스토어 (슬라이딩 윈도우 및 누적 통계).

SQL 테이블에서 매 요청마다 최근 10분 거래와 과거 전체 완료 거래를 집계하면
이력이 쌓일수록 조회 지연시간이 커집니다. Redis를 붙이면 다음 구조로 O(1)/O(log N) 조회를 처리합니다.
- `{prefix}:tx10m:{sender_id}` (Sorted Set): score=epoch_ms, member=`{tx_id}:{amount_minor}`.
  10분 이전 항목은 ZREMRANGEBYSCORE로 정리하고 TTL 900초를 걸어 메모리를 제한합니다.
- `{prefix}:benef:{sender_id}` (Set): 이미 송금 완료된 수취인 ID 목록.
- `{prefix}:hist:{sender_id}` (Hash): count, sum, sum_sq를 유지해 평균과 표준편차를 즉시 계산합니다.
"""

from __future__ import annotations

import math
import time
import uuid
from typing import Any, Protocol


class OnlineFeatureStore(Protocol):
    """온라인 피처 스토어 인터페이스."""

    def get_sender_window_stats(
        self,
        *,
        sender_id: str,
        receiver_id: str,
        near_limit_floor: int,
        high_amount_threshold: int,
        now_ms: int | None = None,
    ) -> dict[str, Any]: ...

    def record_transfer_attempt(
        self,
        *,
        sender_id: str,
        amount_minor: int,
        tx_id: str | None = None,
        now_ms: int | None = None,
    ) -> None: ...

    def record_completed_transfer(
        self,
        *,
        sender_id: str,
        receiver_id: str,
        amount_minor: int,
        tx_id: str | None = None,
    ) -> None: ...


class RedisFeatureStore:
    """Redis 7 파이프라인 기반 실시간 슬라이딩 윈도우 피처 스토어."""

    WINDOW_1M_MS = 60 * 1000
    WINDOW_10M_MS = 10 * 60 * 1000
    KEY_TTL_SEC = 900

    def __init__(self, redis_url: str, key_prefix: str = "finguard") -> None:
        import redis

        self.redis_url = redis_url
        self.key_prefix = key_prefix
        self.client = redis.Redis.from_url(
            redis_url,
            decode_responses=True,
            socket_connect_timeout=2.0,
            socket_timeout=2.0,
        )

    def _window_key(self, sender_id: str) -> str:
        return f"{self.key_prefix}:tx10m:{sender_id}"

    def _benef_key(self, sender_id: str) -> str:
        return f"{self.key_prefix}:benef:{sender_id}"

    def _hist_key(self, sender_id: str) -> str:
        return f"{self.key_prefix}:hist:{sender_id}"

    def _dest_hist_key(self, receiver_id: str) -> str:
        return f"{self.key_prefix}:dest_hist:{receiver_id}"

    def _completed_set_key(self) -> str:
        return f"{self.key_prefix}:completed_tx"

    def _hydrated_key(self) -> str:
        return f"{self.key_prefix}:meta:hydrated"

    def ping(self) -> bool:
        try:
            return bool(self.client.ping())
        except Exception:
            return False

    def is_hydrated(self) -> bool:
        return bool(self.client.exists(self._hydrated_key()))

    def mark_hydrated(self) -> None:
        self.client.set(self._hydrated_key(), "1")

    def sync_from_db(self, db: Any) -> None:
        """빈 Redis 또는 캐시 유실 직후 DB 원장 이력에서 윈도우·누적 통계를 복구합니다."""
        from datetime import UTC, timedelta
        from sqlalchemy import select
        from app.models import TransferRequest, utc_now

        now = utc_now()
        cutoff_10m = now - timedelta(minutes=10)
        recent_rows = list(
            db.scalars(
                select(TransferRequest).where(
                    TransferRequest.created_at >= cutoff_10m,
                    TransferRequest.status != "FAILED",
                )
            ).all()
        )
        for t in recent_rows:
            ts_ms = int(t.created_at.replace(tzinfo=UTC).timestamp() * 1000)
            self.record_transfer_attempt(
                sender_id=t.sender_account_id,
                amount_minor=t.amount_minor,
                tx_id=t.id,
                now_ms=ts_ms,
            )

        completed_rows = list(
            db.scalars(
                select(TransferRequest).where(
                    TransferRequest.status.in_(("POSTED", "RELEASED"))
                )
            ).all()
        )
        for t in completed_rows:
            self.record_completed_transfer(
                sender_id=t.sender_account_id,
                receiver_id=t.receiver_account_id,
                amount_minor=t.amount_minor,
                tx_id=t.id,
            )
        self.mark_hydrated()

    def get_sender_window_stats(
        self,
        *,
        sender_id: str,
        receiver_id: str,
        near_limit_floor: int,
        high_amount_threshold: int,
        now_ms: int | None = None,
    ) -> dict[str, Any]:
        """단일 Redis 파이프라인 왕복으로 1분/10분 빈도, 누적액, 수취인 이력, 과거 평균/표준편차를 조회합니다."""
        ts_ms = now_ms if now_ms is not None else int(time.time() * 1000)
        cutoff_10m = ts_ms - self.WINDOW_10M_MS
        cutoff_1m = ts_ms - self.WINDOW_1M_MS

        w_key = self._window_key(sender_id)
        b_key = self._benef_key(sender_id)
        h_key = self._hist_key(sender_id)
        d_key = self._dest_hist_key(receiver_id)

        pipe = self.client.pipeline(transaction=False)
        pipe.zremrangebyscore(w_key, "-inf", cutoff_10m - 1)
        pipe.zrangebyscore(w_key, cutoff_10m, "+inf", withscores=True)
        pipe.sismember(b_key, receiver_id)
        pipe.hmget(h_key, "count", "sum", "sum_sq")
        pipe.hmget(d_key, "count", "sum")
        _, entries, is_known, hist_vals, dest_vals = pipe.execute()

        tx_count_1m = 0
        tx_count_10m = 0
        amount_sum_10m = 0
        near_limit_count_10m = 0

        for member, score in entries:
            try:
                amount = int(str(member).rsplit(":", 1)[-1])
            except ValueError:
                continue
            tx_count_10m += 1
            amount_sum_10m += amount
            if score >= cutoff_1m:
                tx_count_1m += 1
            if near_limit_floor <= amount < high_amount_threshold:
                near_limit_count_10m += 1

        prior_tx_count = int(float(hist_vals[0])) if hist_vals and hist_vals[0] is not None else 0
        total_sum = float(hist_vals[1]) if hist_vals and hist_vals[1] is not None else 0.0
        total_sum_sq = float(hist_vals[2]) if hist_vals and hist_vals[2] is not None else 0.0

        prior_mean = total_sum / prior_tx_count if prior_tx_count > 0 else 0.0
        if prior_tx_count >= 3:
            variance = max(0.0, (total_sum_sq / prior_tx_count) - (prior_mean * prior_mean))
            prior_std = math.sqrt(variance)
        else:
            prior_std = 0.0

        dest_prior_count = int(float(dest_vals[0])) if dest_vals and dest_vals[0] is not None else 0
        dest_prior_sum = int(float(dest_vals[1])) if dest_vals and dest_vals[1] is not None else 0
        dest_prior_mean = float(dest_prior_sum) / dest_prior_count if dest_prior_count > 0 else 0.0

        return {
            "tx_count_1m": tx_count_1m,
            "tx_count_10m": tx_count_10m,
            "amount_sum_10m": amount_sum_10m,
            "near_limit_count_10m": near_limit_count_10m,
            "is_new_beneficiary": 0 if bool(is_known) else 1,
            "prior_tx_count": prior_tx_count,
            "prior_mean_amount": prior_mean,
            "prior_std_amount": prior_std,
            "dest_prior_tx_count": dest_prior_count,
            "dest_prior_amount_sum": dest_prior_sum,
            "dest_prior_mean_amount": dest_prior_mean,
        }

    def record_transfer_attempt(
        self,
        *,
        sender_id: str,
        amount_minor: int,
        tx_id: str | None = None,
        now_ms: int | None = None,
    ) -> None:
        """FAILED를 제외한 송금 시도를 10분 슬라이딩 윈도우에 기록합니다."""
        ts_ms = now_ms if now_ms is not None else int(time.time() * 1000)
        member_id = tx_id or uuid.uuid4().hex
        w_key = self._window_key(sender_id)

        pipe = self.client.pipeline(transaction=False)
        pipe.zadd(w_key, {f"{member_id}:{int(amount_minor)}": ts_ms})
        pipe.zremrangebyscore(w_key, "-inf", ts_ms - self.WINDOW_10M_MS - 1)
        pipe.expire(w_key, self.KEY_TTL_SEC)
        pipe.execute()

    def record_completed_transfer(
        self,
        *,
        sender_id: str,
        receiver_id: str,
        amount_minor: int,
        tx_id: str | None = None,
    ) -> None:
        """POSTED/RELEASED 완료 거래를 수취인 집합과 누적 평균/분산 및 수취인 입금 해시에 반영합니다."""
        if tx_id is not None:
            added = int(self.client.sadd(self._completed_set_key(), tx_id))
            if added == 0:
                return
        amt = float(amount_minor)
        b_key = self._benef_key(sender_id)
        h_key = self._hist_key(sender_id)
        d_key = self._dest_hist_key(receiver_id)

        pipe = self.client.pipeline(transaction=False)
        pipe.sadd(b_key, receiver_id)
        pipe.hincrby(h_key, "count", 1)
        pipe.hincrbyfloat(h_key, "sum", amt)
        pipe.hincrbyfloat(h_key, "sum_sq", amt * amt)
        pipe.hincrby(d_key, "count", 1)
        pipe.hincrbyfloat(d_key, "sum", amt)
        pipe.execute()

    def flush_prefix(self) -> int:
        """테스트나 벤치마크 초기화 시 현재 prefix 하위 키만 삭제합니다."""
        deleted = 0
        batch: list[str] = []
        for key in self.client.scan_iter(match=f"{self.key_prefix}:*", count=500):
            batch.append(key)
            if len(batch) >= 500:
                deleted += int(self.client.delete(*batch))
                batch.clear()
        if batch:
            deleted += int(self.client.delete(*batch))
        return deleted
