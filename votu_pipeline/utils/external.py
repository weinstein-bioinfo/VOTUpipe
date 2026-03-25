"""Subprocess wrapper for external bioinformatics tools."""

from __future__ import annotations

import logging
import os
import subprocess
from pathlib import Path
from typing import Optional, Sequence

from votu_pipeline.core.exceptions import ExternalToolError

logger = logging.getLogger(__name__)


def get_threads(config_threads: int = 4) -> int:
    """Return thread count from SLURM env or config fallback."""
    slurm = os.environ.get("SLURM_CPUS_PER_TASK")
    if slurm:
        try:
            return int(slurm)
        except ValueError:
            pass
    return config_threads


def run_tool(
    cmd: Sequence[str],
    name: str,
    cwd: Optional[Path] = None,
    timeout: Optional[int] = None,
) -> subprocess.CompletedProcess:
    """Run an external tool and raise ExternalToolError on failure.

    Parameters
    ----------
    cmd : sequence of strings
        Command and arguments.
    name : str
        Tool name for error messages.
    cwd : Path, optional
        Working directory.
    timeout : int, optional
        Timeout in seconds.
    """
    cmd_str = " ".join(str(c) for c in cmd)
    logger.info("Running %s: %s", name, cmd_str)

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            cwd=cwd,
            timeout=timeout,
        )
    except FileNotFoundError:
        raise ExternalToolError(
            f"{name} not found in PATH. Is the module loaded?",
            tool=name,
        )
    except subprocess.TimeoutExpired:
        raise ExternalToolError(
            f"{name} timed out after {timeout}s",
            tool=name,
        )

    if result.returncode != 0:
        stderr_snippet = result.stderr[:2000] if result.stderr else ""
        raise ExternalToolError(
            f"{name} failed",
            tool=name,
            returncode=result.returncode,
            stderr=stderr_snippet,
        )

    if result.stdout:
        for line in result.stdout.strip().split("\n")[:5]:
            logger.debug("[%s stdout] %s", name, line)

    return result
