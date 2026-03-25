"""Logging configuration for vOUT Pipeline."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional

try:
    import colorlog
    HAS_COLORLOG = True
except ImportError:
    HAS_COLORLOG = False

DEFAULT_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DEFAULT_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

COLORED_FORMAT = (
    "%(asctime)s | %(log_color)s%(levelname)-8s%(reset)s | "
    "%(name)s | %(message)s"
)

LOG_COLORS = {
    'DEBUG': 'cyan',
    'INFO': 'green',
    'WARNING': 'yellow',
    'ERROR': 'red',
    'CRITICAL': 'red,bg_white',
}

ROOT_LOGGER_NAME = "votu_pipeline"


def setup_logging(
    level: int = logging.INFO,
    log_file: Optional[Path] = None,
    log_file_level: Optional[int] = None,
    colored: bool = True,
) -> logging.Logger:
    """Configure logging for vOUT Pipeline."""
    logger = logging.getLogger(ROOT_LOGGER_NAME)
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()

    # Console handler
    console = logging.StreamHandler(sys.stderr)
    console.setLevel(level)

    if colored and HAS_COLORLOG:
        formatter = colorlog.ColoredFormatter(
            COLORED_FORMAT, datefmt=DEFAULT_DATE_FORMAT, log_colors=LOG_COLORS,
        )
    else:
        formatter = logging.Formatter(DEFAULT_FORMAT, datefmt=DEFAULT_DATE_FORMAT)
    console.setFormatter(formatter)
    logger.addHandler(console)

    # File handler
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, mode='a', encoding='utf-8')
        fh.setLevel(log_file_level or level)
        fh.setFormatter(logging.Formatter(DEFAULT_FORMAT, datefmt=DEFAULT_DATE_FORMAT))
        logger.addHandler(fh)

    logger.propagate = False

    # Quiet external loggers
    for name in ("urllib3", "matplotlib", "PIL"):
        logging.getLogger(name).setLevel(logging.WARNING)

    return logger


def get_logger(name: str) -> logging.Logger:
    """Get a logger under the votu_pipeline hierarchy."""
    if name.startswith(ROOT_LOGGER_NAME):
        return logging.getLogger(name)
    return logging.getLogger(f"{ROOT_LOGGER_NAME}.{name}")
