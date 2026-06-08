"""LLM-backed worker implementation for the Aether Worker Pool.

:class:`LLMWorker` delegates job processing to the Anthropic Claude API.
It applies exponential-backoff retry logic for transient API failures and
publishes each :class:`JobResult` to Redis via :class:`ResultPublisher`.

Prompt caching is enabled via the ``anthropic-beta: prompt-caching-2024-07-31``
header so that the static system prompt is cached on Anthropic's servers,
reducing latency and cost on repeat calls.
"""

from __future__ import annotations

import asyncio
import time
from datetime import datetime, timezone
from typing import Optional

import anthropic
import redis.asyncio as aioredis

from core.config import Settings, get_settings
from core.logging import get_logger
from models.job import Job, JobResult
from processors.context_processor import ContextProcessor
from processors.result_publisher import ResultPublisher
from workers.base import BaseWorker

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = (
    "You are an Aether context analyst. "
    "Analyze the workspace context and provide a concise technical summary "
    "with key insights, detected patterns, and recommended actions."
)

_MAX_RETRY_ATTEMPTS: int = 3
_RETRY_BASE_DELAY_SECONDS: float = 1.0
_RETRY_BACKOFF_FACTOR: float = 2.0

# Anthropic error types that are worth retrying.
_RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 529})


class LLMWorker(BaseWorker):
    """Worker that processes :class:`Job` instances through the Claude LLM.

    Args:
        redis_client: Initialised async Redis client.
        settings: Application settings; defaults to global singleton.
        anthropic_client: Optional pre-built Anthropic async client (useful
            for testing / dependency injection).
    """

    def __init__(
        self,
        redis_client: aioredis.Redis,
        settings: Optional[Settings] = None,
        anthropic_client: Optional[anthropic.AsyncAnthropic] = None,
    ) -> None:
        super().__init__(redis_client=redis_client, settings=settings)
        self._anthropic: anthropic.AsyncAnthropic = anthropic_client or anthropic.AsyncAnthropic(
            api_key=self._settings.ANTHROPIC_API_KEY,
        )
        self._context_processor: ContextProcessor = ContextProcessor()
        self._result_publisher: ResultPublisher = ResultPublisher(redis_client=redis_client)

    # ------------------------------------------------------------------
    # BaseWorker contract
    # ------------------------------------------------------------------

    async def process(self, job: Job) -> JobResult:
        """Process a job by invoking the Claude API and publishing the result.

        Args:
            job: The job to process.

        Returns:
            A :class:`JobResult` containing the LLM summary, token counts,
            and end-to-end latency.

        Raises:
            anthropic.APIError: If all retry attempts are exhausted.
        """
        content = self._context_processor.extract_content(job.payloads)
        prompt = self._context_processor.build_prompt(content)

        result = await self._call_llm_with_retry(job=job, prompt=prompt)
        await self._result_publisher.publish_result(result)

        return result

    # ------------------------------------------------------------------
    # LLM call with retry
    # ------------------------------------------------------------------

    async def _call_llm_with_retry(self, job: Job, prompt: str) -> JobResult:
        """Invoke the Claude API with exponential-backoff retry.

        Args:
            job: Source job (used for result construction).
            prompt: Fully assembled user prompt.

        Returns:
            A :class:`JobResult` on success.

        Raises:
            anthropic.APIError: After exhausting all retry attempts.
        """
        last_exc: Optional[Exception] = None

        for attempt in range(1, _MAX_RETRY_ATTEMPTS + 1):
            try:
                return await self._call_llm(job=job, prompt=prompt)
            except anthropic.APIStatusError as exc:
                if exc.status_code not in _RETRYABLE_STATUS_CODES:
                    logger.error(
                        "llm_non_retryable_error",
                        job_id=str(job.id),
                        status_code=exc.status_code,
                        error=str(exc),
                    )
                    raise

                last_exc = exc
                delay = _RETRY_BASE_DELAY_SECONDS * (_RETRY_BACKOFF_FACTOR ** (attempt - 1))
                logger.warning(
                    "llm_retryable_error",
                    job_id=str(job.id),
                    attempt=attempt,
                    max_attempts=_MAX_RETRY_ATTEMPTS,
                    status_code=exc.status_code,
                    retry_in_seconds=delay,
                )
                await asyncio.sleep(delay)

            except anthropic.APIConnectionError as exc:
                last_exc = exc
                delay = _RETRY_BASE_DELAY_SECONDS * (_RETRY_BACKOFF_FACTOR ** (attempt - 1))
                logger.warning(
                    "llm_connection_error",
                    job_id=str(job.id),
                    attempt=attempt,
                    max_attempts=_MAX_RETRY_ATTEMPTS,
                    retry_in_seconds=delay,
                    error=str(exc),
                )
                await asyncio.sleep(delay)

        logger.error(
            "llm_all_retries_exhausted",
            job_id=str(job.id),
            max_attempts=_MAX_RETRY_ATTEMPTS,
        )
        raise last_exc  # type: ignore[misc]

    async def _call_llm(self, job: Job, prompt: str) -> JobResult:
        """Make a single (non-retried) call to the Claude messages API.

        Prompt caching is requested via the ``anthropic-beta`` header.
        The system prompt is annotated with ``cache_control`` so the API
        can cache it across requests sharing the same prompt prefix.

        Args:
            job: Source job for metadata propagation.
            prompt: User-turn prompt text.

        Returns:
            A populated :class:`JobResult`.
        """
        start_ns = time.perf_counter_ns()

        response = await self._anthropic.beta.prompt_caching.messages.create(
            model=self._settings.MODEL,
            max_tokens=self._settings.MAX_TOKENS,
            system=[
                {
                    "type": "text",
                    "text": _SYSTEM_PROMPT,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
        )

        latency_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0

        summary = self._extract_text(response)
        token_count = self._extract_token_count(response)

        logger.debug(
            "llm_response_received",
            job_id=str(job.id),
            model=self._settings.MODEL,
            input_tokens=getattr(response.usage, "input_tokens", 0),
            output_tokens=getattr(response.usage, "output_tokens", 0),
            cache_read_tokens=getattr(response.usage, "cache_read_input_tokens", 0),
            cache_creation_tokens=getattr(response.usage, "cache_creation_input_tokens", 0),
            latency_ms=round(latency_ms, 2),
        )

        return JobResult(
            job_id=job.id,
            session_id=job.session_id,
            summary=summary,
            token_count=token_count,
            latency_ms=round(latency_ms, 2),
        )

    # ------------------------------------------------------------------
    # Response parsing helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_text(response: anthropic.types.Message) -> str:
        """Extract the first text block from a Claude response."""
        for block in response.content:
            if hasattr(block, "text"):
                return block.text
        return ""

    @staticmethod
    def _extract_token_count(response: anthropic.types.Message) -> int:
        """Return total token consumption (input + output)."""
        usage = response.usage
        input_tokens = getattr(usage, "input_tokens", 0) or 0
        output_tokens = getattr(usage, "output_tokens", 0) or 0
        return input_tokens + output_tokens
