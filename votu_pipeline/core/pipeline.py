"""Pipeline orchestration for running step sequences."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from votu_pipeline.core.config import VoutConfig
from votu_pipeline.core.project import VoutProject
from votu_pipeline.core.status import PipelineStatus
from votu_pipeline.steps import STEP_REGISTRY, StepName
from votu_pipeline.steps.base import PipelineStep

# Predefined workflows
WORKFLOWS: Dict[str, List[StepName]] = {
    'main': [
        StepName.DATA,
        StepName.VOTU,
        StepName.QUAL,
        StepName.RPKM,
        StepName.STAT,
        StepName.CLAS,
        StepName.PACK,
    ],
    'stats': [
        StepName.STAT,
        StepName.CLAS,
        StepName.PACK,
    ],
    'classify': [
        StepName.CLAS,
    ],
    'figures': [
        StepName.PACK,
    ],
}


class Pipeline:
    """Orchestrates pipeline step execution."""

    def __init__(
        self,
        config: VoutConfig,
        logger: Optional[logging.Logger] = None,
    ):
        self.config = config
        self.logger = logger or logging.getLogger("votu_pipeline.pipeline")
        self._steps: Dict[StepName, PipelineStep] = {}
        self._initialize_steps()

    def _initialize_steps(self) -> None:
        for step_name, step_cls in STEP_REGISTRY.items():
            self._steps[step_name] = step_cls(self.config)

    def get_step(self, step_name: StepName) -> PipelineStep:
        if step_name not in self._steps:
            raise ValueError(f"Unknown step: {step_name}")
        return self._steps[step_name]

    def run(
        self,
        project: VoutProject,
        steps: List[StepName],
        **kwargs: Any,
    ) -> VoutProject:
        """Run a sequence of pipeline steps."""
        self.logger.info("Running %d steps on '%s'", len(steps), project.name)

        status = PipelineStatus.from_project(project)
        status.load()

        for step_name in steps:
            # Skip CheckV when disabled
            if (step_name is StepName.QUAL
                    and not self.config.quality.enabled):
                self.logger.warning(
                    "Skipping %s: quality assessment is disabled",
                    step_name.value,
                )
                continue

            step = self.get_step(step_name)

            status.set_running(step_name.value)
            try:
                project = step.execute(project, **kwargs)
                status.set_success(step_name.value)
            except Exception as exc:
                status.set_error(step_name.value, str(exc))
                raise

        self.logger.info("Pipeline completed successfully")
        return project

    def run_workflow(
        self,
        project: VoutProject,
        workflow: str,
        **kwargs: Any,
    ) -> VoutProject:
        """Run a predefined workflow."""
        if workflow not in WORKFLOWS:
            available = ', '.join(WORKFLOWS.keys())
            raise ValueError(
                f"Unknown workflow: '{workflow}'. Available: {available}"
            )
        return self.run(project, WORKFLOWS[workflow], **kwargs)

    @staticmethod
    def parse_steps(step_string: str) -> List[StepName]:
        """Parse comma-separated step string to list of StepName."""
        steps = []
        for name in step_string.split(','):
            name = name.strip()
            try:
                steps.append(StepName(name))
            except ValueError as exc:
                raise ValueError(
                    f"Unknown step: '{name}'. "
                    f"Available: {[s.value for s in StepName]}"
                ) from exc
        return steps
