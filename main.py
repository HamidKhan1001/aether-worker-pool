"""Entry point for the Aether Worker Pool service.

Bootstraps configuration, structured logging, Redis connectivity, and the
:class:`~workers.llm_worker.LLMWorker`.  Registers SIGTERM / SIGINT signal
handlers for graceful shutdown so that in-flight jobs can complete before
the process exits.

Usage::

    python main.py
    # or via the Makefile:
    make run
"""

from __future__ import annotations

import asyncio
import signal
import sys
from typing import Optional

import redis.asyncio as aioredis

from core.config import get_settings
from core.logging import configure_logging, get_logger
from workers.llm_worker import LLMWorker

# Logger is obtained after configure_logging() is called inside main().
logger: Optional[object] = None


async def _create_redis_client(redis_url: str) -> aioredis.Redis:
    """Create and validate an async Redis client.

    Args:
        redis_url: Full Redis connection URL.

    Returns:
        A live :class:`redis.asyncio.Redis` instance.

    Raises:
        redis.exceptions.ConnectionError: If the broker is unreachable.
    """
    client: aioredis.Redis = aioredis.from_url(
        redis_url,
        encoding="utf-8",
        decode_responses=False,
        socket_connect_timeout=5,
        socket_timeout=5,
        retry_on_timeout=True,
    )
    await client.ping()
    return client


async def main() -> None:
    """Async application entry point.

    Lifecycle:
    1. Load and validate :class:`~core.config.Settings`.
    2. Configure structured JSON logging.
    3. Connect to Redis and verify connectivity.
    4. Instantiate :class:`~workers.llm_worker.LLMWorker`.
    5. Register OS signal handlers for graceful shutdown.
    6. Start the worker polling loop.
    7. On shutdown: stop worker, drain in-flight tasks, close Redis.
    """
    # ------------------------------------------------------------------ #
    # 1. Settings                                                          #
    # ------------------------------------------------------------------ #
    settings = get_settings()

    # ------------------------------------------------------------------ #
    # 2. Logging                                                           #
    # ------------------------------------------------------------------ #
    configure_logging(log_level=settings.LOG_LEVEL)
    log = get_logger(__name__)

    log.info(
        "service_starting",
        model=settings.MODEL,
        max_concurrent_workers=settings.MAX_CONCURRENT_WORKERS,
        queue_poll_interval_ms=settings.QUEUE_POLL_INTERVAL_MS,
        log_level=settings.LOG_LEVEL,
    )

    # ------------------------------------------------------------------ #
    # 3. Redis                                                             #
    # ------------------------------------------------------------------ #
    try:
        redis_client = await _create_redis_client(settings.REDIS_URL)
        log.info("redis_connected", url=settings.REDIS_URL)
    except Exception as exc:  # pylint: disable=broad-except
        log.error("redis_connection_failed", error=str(exc), url=settings.REDIS_URL)
        sys.exit(1)

    # ------------------------------------------------------------------ #
    # 4. Worker                                                            #
    # ------------------------------------------------------------------ #
    worker = LLMWorker(redis_client=redis_client, settings=settings)

    # ------------------------------------------------------------------ #
    # 5. Signal handlers                                                   #
    # ------------------------------------------------------------------ #
    loop = asyncio.get_running_loop()

    def _on_signal(sig: signal.Signals) -> None:
        log.info("shutdown_signal_received", signal=sig.name)
        asyncio.ensure_future(worker.stop())

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, _on_signal, sig)
        except NotImplementedError:
            # Windows does not support add_signal_handler.
            signal.signal(sig, lambda s, f: asyncio.ensure_future(worker.stop()))

    # ------------------------------------------------------------------ #
    # 6. Run                                                               #
    # ------------------------------------------------------------------ #
    log.info("worker_loop_starting")
    try:
        await worker.run()
    except Exception as exc:  # pylint: disable=broad-except
        log.error("worker_loop_crashed", error=str(exc), exc_info=True)
        sys.exit(1)
    finally:
        # ----------------------------------------------------------------#
        # 7. Cleanup                                                        #
        # ----------------------------------------------------------------#
        log.info("closing_redis_connection")
        try:
            await redis_client.aclose()
        except Exception as exc:  # pylint: disable=broad-except
            log.warning("redis_close_error", error=str(exc))

        log.info("service_stopped")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
