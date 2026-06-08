"""Context processor for transforming raw job payloads into LLM-ready prompts.

The :class:`ContextProcessor` is a stateless utility class responsible for:

1. **Extracting** textual content from heterogeneous payload dictionaries.
2. **Building** a structured prompt string ready for submission to the LLM.
3. **Estimating** token counts without incurring an API round-trip.
"""

from __future__ import annotations

from typing import Any


class ContextProcessor:
    """Transforms raw job payloads into structured LLM prompts.

    This class is intentionally stateless so that a single instance can be
    safely shared across concurrent coroutines.
    """

    # Payload types whose ``content`` field should be labelled prominently.
    _KNOWN_TYPES: frozenset[str] = frozenset(
        {
            "code",
            "diff",
            "log",
            "config",
            "comment",
            "documentation",
            "error",
            "stacktrace",
            "file",
            "message",
        }
    )

    # Separator inserted between payload blocks.
    _BLOCK_SEPARATOR: str = "\n" + "─" * 60 + "\n"

    def extract_content(self, payloads: list[dict[str, Any]]) -> str:
        """Extract and label textual content from a list of payload dicts.

        Each payload is expected to carry at minimum a ``content`` key.  An
        optional ``type`` key is used to produce a human-readable section
        header.  Additional metadata keys (``file``, ``language``, ``source``)
        are appended when present.

        Args:
            payloads: List of payload dictionaries from a :class:`~models.job.Job`.

        Returns:
            A single string with all payloads concatenated, each block
            prefixed by its type label and any available metadata.

        Example::

            processor = ContextProcessor()
            text = processor.extract_content([
                {"type": "code", "content": "def foo(): pass", "language": "python"},
                {"type": "log", "content": "ERROR: connection refused"},
            ])
        """
        if not payloads:
            return ""

        blocks: list[str] = []

        for index, payload in enumerate(payloads, start=1):
            block_lines: list[str] = []

            payload_type = str(payload.get("type", "unknown")).lower()
            label = payload_type.upper() if payload_type in self._KNOWN_TYPES else "CONTENT"

            # Header line
            header = f"[{label} {index}]"
            metadata_parts: list[str] = []

            if language := payload.get("language"):
                metadata_parts.append(f"language={language}")
            if file_path := payload.get("file"):
                metadata_parts.append(f"file={file_path}")
            if source := payload.get("source"):
                metadata_parts.append(f"source={source}")

            if metadata_parts:
                header += f" ({', '.join(metadata_parts)})"

            block_lines.append(header)

            # Content body
            content = payload.get("content", "")
            if not isinstance(content, str):
                content = str(content)

            if content.strip():
                block_lines.append(content.strip())
            else:
                block_lines.append("<empty>")

            blocks.append("\n".join(block_lines))

        return self._BLOCK_SEPARATOR.join(blocks)

    def build_prompt(self, content: str) -> str:
        """Wrap extracted content in a structured analysis request.

        The prompt instructs the LLM to produce a technical summary with
        three mandatory sections: **Key Insights**, **Detected Patterns**,
        and **Recommended Actions**.

        Args:
            content: Pre-processed content string from :meth:`extract_content`.

        Returns:
            A fully-formed user-turn prompt string.
        """
        if not content.strip():
            return (
                "No workspace context was provided. "
                "Please describe the current state of the project."
            )

        return (
            "Please analyze the following workspace context and provide a structured "
            "technical summary.\n\n"
            "Your response MUST include these three sections:\n"
            "1. **Key Insights** – The most important observations about the code or context.\n"
            "2. **Detected Patterns** – Recurring patterns, anti-patterns, or architectural "
            "themes.\n"
            "3. **Recommended Actions** – Prioritised, actionable next steps.\n\n"
            "=== WORKSPACE CONTEXT ===\n\n"
            f"{content}\n\n"
            "=== END OF CONTEXT ===\n\n"
            "Begin your analysis:"
        )

    def estimate_tokens(self, text: str) -> int:
        """Estimate the number of tokens in a text string.

        Uses the heuristic of ``len(text) / 4`` which approximates the
        average token length for English and code content.  This is
        intentionally cheap to compute — use only for pre-flight checks.

        Args:
            text: The text to estimate.

        Returns:
            An integer token estimate (minimum 0).
        """
        if not text:
            return 0
        return max(0, len(text) // 4)
