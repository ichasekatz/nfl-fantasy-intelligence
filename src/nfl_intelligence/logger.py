"""Logging configuration for the NFL Intelligence Engine.

Uses loguru for structured, leveled logging with optional JSON file output
and human-readable console output. Call setup_logger() once at application
startup; all submodules then use `from loguru import logger` directly.
"""

from __future__ import annotations

import sys
from pathlib import Path

from loguru import logger


def setup_logger(level: str = "INFO", log_file: Path | None = None) -> None:
    """Configure loguru with console and optional file sinks.

    Removes any existing handlers before adding new ones, so this function
    is safe to call multiple times (e.g. in tests that reset config).

    Args:
        level (str): Minimum log level for the console sink. One of
            DEBUG, INFO, WARNING, ERROR, CRITICAL.
        log_file (Path | None): If provided, also write JSON-formatted logs
            to this path. The file is rotated at 50 MB and retained for
            7 days.
    """
    logger.remove()

    console_format = (
        "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
        "<level>{level: <8}</level> | "
        "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> — "
        "<level>{message}</level>"
    )
    logger.add(sys.stderr, format=console_format, level=level, colorize=True)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        logger.add(
            str(log_file),
            format="{time} {level} {name} {function} {line} {message}",
            level=level,
            rotation="50 MB",
            retention="7 days",
            serialize=True,  # JSON output
        )

    logger.debug("Logger configured: level={}, file={}", level, log_file)
