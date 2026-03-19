"""Structured logging configuration for VozID.

Uses ``structlog`` to produce JSON-formatted log events suitable for
ingestion by centralised log aggregators (ELK, Datadog, etc.).
"""

from __future__ import annotations

import structlog


def configure_logging(*, json_output: bool = True, log_level: str = "INFO") -> None:
    """Bootstrap structlog with sensible production defaults.

    Args:
        json_output: Emit JSON lines when ``True``; human-readable when ``False``.
        log_level: Minimum severity (DEBUG, INFO, WARNING, ERROR, CRITICAL).
    """
    shared_processors: list[structlog.types.Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.UnicodeDecoder(),
    ]

    if json_output:
        renderer: structlog.types.Processor = structlog.processors.JSONRenderer()
    else:
        renderer = structlog.dev.ConsoleRenderer()

    structlog.configure(
        processors=[*shared_processors, renderer],
        wrapper_class=structlog.stdlib.BoundLogger,
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    """Return a named, bound logger instance.

    Args:
        name: Typically ``__name__`` of the calling module.
    """
    return structlog.get_logger(name)
