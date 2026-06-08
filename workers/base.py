"""Abstract base class for all Aether worker implementations.

Workers are long-running asyncio coroutines that continuously poll a Redis
queue, dequeue jobs, and delegate processing to a concrete ``process``
implementation.  Concurrency is bounded by an :class:`asyncio.Semaphore` so
that no more than ``MAX_CONCURRENT_WORKERS`` jobs execute simultaneously.

Subclass contract
-----------------
Implementors must override :meth:`process` and may optionally override
:meth:`_handle_error` to customise error handling behaviour.
"""

from __future__ import annotations

import abc
import asyncio
import signal
from datetime import datetime, timezone
from typing import Optional

import redis.asyncio as aioredis

from core.config import Settings, get_settings
from core.logging import get_logger
from models.job import Job, JobResult, JobStatus

logger = get_logger(__name__)


class BaseWorker(abc.ABC):
    """Abstract worker that polls Redis and processes jobs concurrently.

    Args:
        redis_client: An initialised async Redis client.
        settings: Application settings; defaults to the global singleton.

    Attributes:
        _redis: Async Redis client used for queue polling and publishing.
        _settings: Validated application configuration.
        _semaphore: Concurrency gate limiting simultaneous active coroutines.
        _running: Flag controlling the main event loop.
        _active_tasks: Set of in-flight asyncio tasks for graceful shutdown.
    """

    def __init__(
        self,
        redis_client: aioredis.Redis,
        settings: Optional[Settings] = None,
    ) -> None:
        self._redis: aioredis.Redis = redis_client
        self._settings: Settings = settings or get_settings()
        self._semaphore: asyncio.Semaphore = asyncio.Semaphore(
            self._settings.MAX_CONCURRENT_WORKERS
        )
        self._running: bool = False
        self._active_tasks: set[asyncio.Task[None]] = set()

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @abc.abstractmethod
    async def process(self, job: Job) -> JobResult:
        """Execute the core processing logic for a single job.

        Args:
            job: The dequeued job to process.

        Returns:
            A :class:`JobResult` encapsulating the processing output.

        Raises:
            Exception: Any exception raised here is caught by :meth:`_handle_error`.
        """
        ...

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def run(self) -> None:
        """Start the main polling loop.

        Runs indefinitely until :meth:`stop` is called or the process
        receives SIGTERM / SIGINT.  Individual job coroutines are spawned
        as independent asyncio tasks so that slow jobs do not block polling.
        """
        self._running = True
        worker_name = type(self).__name__
        logger.info(
            "worker_starting",
            worker=worker_name,
            max_concurrent=self._settings.MAX_CONCURRENT_WORKERS,
            poll_interval_ms=self._settings.QUEUE_POLL_INTERVAL_MS,
        )

        try:
            await self._poll_loop()
        finally:
            await self._drain()
            logger.info("worker_stopped", worker=worker_name)

    async def stop(self) -> None:
        """Signal the polling loop to terminate after the current iteration."""
        logger.info("worker_stop_requested", worker=type(self).__name__)
        self._running = False

    # ------------------------------------------------------------------
    # Internal implementation
    # ------------------------------------------------------------------

    async def _poll_loop(self) -> None:
        """Core polling loop.  Continuously scans ``aether:ingest:*`` keys."""
        poll_interval = self._settings.queue_poll_interval_seconds

        while self._running:
            try:
                await self._poll_once()
            except asyncio.CancelledError:
                logger.info("poll_loop_cancelled")
                break
            except Exception as exc:  # pylint: disable=broad-except
                logger.error(
                    "poll_loop_unexpected_error",
                    error=str(exc),
                    exc_info=True,
                )

            await asyncio.sleep(poll_interval)

    async def _poll_once(self) -> None:
        """Scan Redis for ingest keys and attempt to dequeue one frame per key."""
        try:
            ingest_keys: list[bytes] = await self._redis.keys("aether:ingest:*")
        except Exception as exc:  # pylint: disable=broad-except
            logger.error("redis_keys_scan_failed", error=str(exc))
            return

        for raw_key in ingest_keys:
            key = raw_key.decode() if isinstance(raw_key, bytes) else raw_key

            try:
                raw_frame: Optional[bytes] = await self._redis.rpop(key)
            except Exception as exc:  # pylint: disable=broad-except
                logger.warning("redis_rpop_failed", key=key, error=str(exc))
                continue

            if raw_frame is None:
                continue

            try:
                job = self._deserialise_frame(raw_frame, source_key=key)
            except Exception as exc:  # pylint: disable=broad-except
                logger.error(
                    "frame_deserialisation_failed",
                    key=key,
                    error=str(exc),
                    raw_frame=raw_frame[:200] if raw_frame else None,
                )
                continue

            task = asyncio.create_task(self._run_job(job))
            self._active_tasks.add(task)
            task.add_done_callback(self._active_tasks.discard)

    def _deserialise_frame(self, raw_frame: bytes, source_key: str) -> Job:
        """Parse a raw Redis frame into a :class:`Job`.

        The default implementation expects JSON-encoded job data.  Override
        to support alternative serialisation formats.

        Args:
            raw_frame: Raw bytes popped from the Redis list.
            source_key: Redis key the frame was dequeued from.

        Returns:
            A populated :class:`Job` instance.
        """
        import json

        data = json.loads(raw_frame.decode("utf-8"))

        # Derive session_id and source_app from the key when not embedded.
        parts = source_key.split(":")
        data.setdefault("session_id", parts[-1] if len(parts) >= 3 else "unknown")
        data.setdefault("source_app", "unknown")

        return Job.model_validate(data)

    async def _run_job(self, job: Job) -> None:
        """Acquire the concurrency semaphore, run the job, handle errors."""
        async with self._semaphore:
            job.mark_running()
            logger.info(
                "job_started",
                job_id=str(job.id),
                session_id=job.session_id,
                source_app=job.source_app,
            )

            try:
                result = await self.process(job)
                job.mark_done(result=result)
                logger.info(
                    "job_completed",
                    job_id=str(job.id),
                    session_id=job.session_id,
                    latency_ms=result.latency_ms,
                    token_count=result.token_count,
                )
            except Exception as exc:  # pylint: disable=broad-except
                await self._handle_error(job, exc)

    async def _handle_error(self, job: Job, exc: Exception) -> None:
        """Default error handler: marks the job as FAILED and logs the event.

        Override this method in subclasses to add alerting, dead-letter
        queue pushes, or custom retry strategies beyond what ``process``
        already implements.

        Args:
            job: The job that raised an exception.
            exc: The exception that was raised.
        """
        error_msg = f"{type(exc).__name__}: {exc}"
        job.mark_failed(error=error_msg)
        logger.error(
            "job_failed",
            job_id=str(job.id),
            session_id=job.session_id,
            error=error_msg,
            exc_info=True,
        )

    async def _drain(self) -> None:
        """Wait for all in-flight tasks to complete before exiting."""
        if self._active_tasks:
            logger.info("worker_draining", pending_tasks=len(self._active_tasks))
            await asyncio.gather(*self._active_tasks, return_exceptions=True)
            logger.info("worker_drain_complete")

    # ------------------------------------------------------------------
    # Signal handling helpers (used by main.py)
    # ------------------------------------------------------------------

    def install_signal_handlers(self, loop: asyncio.AbstractEventLoop) -> None:
        """Register SIGTERM and SIGINT handlers on the given event loop.

        Args:
            loop: The running event loop to attach signal handlers to.
        """

        def _handle_signal(sig: signal.Signals) -> None:
            logger.info("signal_received", signal=sig.name)
            loop.create_task(self.stop())

        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, _handle_signal, sig)
