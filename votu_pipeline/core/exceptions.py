"""Custom exceptions for vOUT Pipeline.

All pipeline-specific exceptions inherit from VoutError to allow
catching all errors with a single except clause.
"""

from __future__ import annotations


class VoutError(Exception):
    """Base exception for all vOUT Pipeline errors."""


class ProjectNotInitializedError(VoutError):
    """Raised when accessing an uninitialized VoutProject."""


class VoutFileNotFoundError(VoutError):
    """Raised when a required file is missing."""


class ValidationError(VoutError):
    """Raised when input validation fails for a pipeline step."""


class ExternalToolError(VoutError):
    """Raised when an external tool (MMseqs2, CheckV, etc.) fails.

    Attributes:
        tool: Name of the external tool that failed
        returncode: Exit code from the tool
        stderr: Standard error output from the tool
    """

    def __init__(
        self,
        message: str,
        tool: str = "",
        returncode: int | None = None,
        stderr: str = ""
    ):
        super().__init__(message)
        self.tool = tool
        self.returncode = returncode
        self.stderr = stderr

    def __str__(self) -> str:
        msg = super().__str__()
        if self.tool:
            msg = f"[{self.tool}] {msg}"
        if self.returncode is not None:
            msg = f"{msg} (exit code: {self.returncode})"
        return msg


class ConfigurationError(VoutError):
    """Raised for configuration-related errors."""


class StepNotFoundError(VoutError):
    """Raised when an unknown pipeline step is requested."""

    def __init__(self, step_name: str, available_steps: list[str] | None = None):
        self.step_name = step_name
        self.available_steps = available_steps or []

        message = f"Unknown pipeline step: '{step_name}'"
        if self.available_steps:
            message += f"\nAvailable steps: {', '.join(self.available_steps)}"

        super().__init__(message)


class DependencyError(VoutError):
    """Raised when a required external dependency is not available."""

    def __init__(self, tool: str, install_hint: str = ""):
        self.tool = tool
        self.install_hint = install_hint

        message = f"Required tool not found: {tool}"
        if install_hint:
            message += f"\n{install_hint}"

        super().__init__(message)


class MetadataError(VoutError):
    """Raised for metadata CSV validation errors."""
