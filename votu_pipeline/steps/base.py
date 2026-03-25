"""Abstract base class for pipeline steps."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Optional

from votu_pipeline.core.exceptions import ValidationError

if TYPE_CHECKING:
    from votu_pipeline.core.config import VoutConfig
    from votu_pipeline.core.project import VoutProject


class PipelineStep(ABC):
    """Abstract base class for all pipeline steps.

    Each step operates on a VoutProject and returns the (possibly modified)
    project. Steps should be stateless — all state is stored in the project.
    """

    step_name: str = "base"
    step_description: str = "Base pipeline step"

    def __init__(
        self,
        config: VoutConfig,
        logger: Optional[logging.Logger] = None,
    ):
        self.config = config
        self.logger = logger or logging.getLogger(
            f"votu_pipeline.steps.{self.step_name}"
        )

    @abstractmethod
    def run(self, project: VoutProject, **kwargs: Any) -> VoutProject:
        """Execute the pipeline step."""

    @abstractmethod
    def validate_inputs(self, project: VoutProject, **kwargs: Any) -> bool:
        """Validate inputs before running step."""

    def pre_run(self, project: VoutProject, **kwargs: Any) -> None:
        """Hook for pre-execution tasks."""
        self.logger.info("Starting step: %s", self.step_name)

    def post_run(self, project: VoutProject, **kwargs: Any) -> None:
        """Hook for post-execution tasks."""
        self.logger.info("Completed step: %s", self.step_name)

    def execute(self, project: VoutProject, **kwargs: Any) -> VoutProject:
        """Full execution pipeline with validation and hooks."""
        if not self.validate_inputs(project, **kwargs):
            raise ValidationError(
                f"Input validation failed for step: {self.step_name}"
            )

        self.pre_run(project, **kwargs)
        project = self.run(project, **kwargs)
        self.post_run(project, **kwargs)

        return project
