"""Result and telemetry publisher for the Aether Worker Pool.

:class:`ResultPublisher` is responsible for writing completed
:class:`~models.job.JobResult` objects and arbitrary metric dictionaries
to the Redis keys consumed downstream by the telemetry pipeline.

Redis key schema
----------------
- ``aether:worker:results:{session_id}``  — LPUSH list of JSON-encoded results.
- ``aether:telemetry:metrics``            — LPUSH list of JSON-encoded metrics.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

import redis.asyncio as aioredis

from core.logging import get_logger
from models.job import JobResult

logger = get_logger(__name__)

_RESULTS_KEY_PREFIX: str = "aether:worker:results"
_METRICS_KEY: str = "aether:telemetry:metrics"

# TTL for result lists — 24 hours.  Prevents unbounded Redis growth.
_RESULT_TTL_SECONDS: int = 86_400


class ResultPublisher:
    """Publishes job results and telemetry metrics to Redis.

    Args:
        redis_client: An initialised :class:`redis.asyncio.Redis` client.
    """

    def __init__(self, redis_client: aioredis.Redis) -> None:
        self._redis: aioredis.Redis = redis_client

    async def publish_result(self, result: JobResult) -> None:
        """Serialise and push a :class:`JobResult` to the session result list.

        The result is pushed with ``LPUSH`` so that the most recent results
        surface at the head of the list.  A TTL of :data:`_RESULT_TTL_SECONDS`
        is (re)set on every write.

        Args:
            result: The job result to publish.

        Raises:
            redis.RedisError: On connectivity or serialisation failure.
        """
        key = f"{_RESULTS_KEY_PREFIX}:{result.session_id}"

        payload = self._serialise_result(result)

        try:
            pipeline = self._redis.pipeline(transaction=False)
            pipeline.lpush(key, payload)
            pipeline.expire(key, _RESULT_TTL_SECONDS)
            await pipeline.execute()

            logger.info(
                "result_published",
                job_id=str(result.job_id),
                session_id=result.session_id,
                redis_key=key,
            )
        except Exception as exc:  # pylint: disable=broad-except
            logger.error(
                "result_publish_failed",
                job_id=str(result.job_id),
                session_id=result.session_id,
                error=str(exc),
                exc_info=True,
            )
            raise

    async def publish_metric(self, metric: dict[str, Any]) -> None:
        """Push a raw metric dictionary to the shared telemetry metrics list.

        Automatically injects a UTC timestamp (``ts_ms``) if absent.

        Args:
            metric: Arbitrary metric dictionary.

        Raises:
            redis.RedisError: On connectivity failure.
        """
        metric.setdefault("ts_ms", int(datetime.now(timezone.utc).timestamp() * 1000))

        payload = json.dumps(metric, default=str)

        try:
            await self._redis.lpush(_METRICS_KEY, payload)

            logger.debug(
                "metric_published",
                metric_keys=list(metric.keys()),
            )
        except Exception as exc:  # pylint: disable=broad-except
            logger.error(
                "metric_publish_failed",
                error=str(exc),
                exc_info=True,
            )
            raise

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _serialise_result(result: JobResult) -> str:
        """Serialise a :class:`JobResult` to a JSON string.

        Uses Pydantic's ``model_dump`` so that all field types (UUID,
        datetime, etc.) are correctly coerced to JSON-safe primitives.

        Args:
            result: The result to serialise.

        Returns:
            A JSON string.
        """
        data = result.model_dump(mode="json")
        return json.dumps(data)
