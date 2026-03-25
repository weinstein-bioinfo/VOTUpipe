"""Pipeline step registry and imports."""

from enum import Enum
from typing import Dict, Type

from votu_pipeline.steps.base import PipelineStep

# flake8: noqa: E402


class StepName(str, Enum):
    """Available pipeline steps.

    Each step corresponds to a phase in the vOTU analysis pipeline.
    The value is the CLI name used with the -p/--pipe option.
    """

    DATA = 'data'    # Phase 1: Data Aggregation & Filtering
    VOTU = 'votu'    # Phase 2: Species-Level Clustering
    QUAL = 'qual'    # Phase 3: Quality Assessment
    RPKM = 'rpkm'    # Phase 4: Abundance Matrix Generation
    STAT = 'stat'    # Phase 5: Statistical Association
    CLAS = 'clas'    # Phase 6: Predictive Modelling
    PACK = 'pack'    # Phase 7: Results Packaging


# Step registry — populated when steps are imported
STEP_REGISTRY: Dict[StepName, Type[PipelineStep]] = {}


def register_step(step_name: StepName):
    """Decorator to register a step class.

    Example:
        @register_step(StepName.DATA)
        class DataAggregationStep(PipelineStep):
            ...
    """
    def decorator(cls: Type[PipelineStep]):
        STEP_REGISTRY[step_name] = cls
        return cls
    return decorator


# Import all step implementations to trigger registration.
# These imports must come after STEP_REGISTRY and register_step are defined.
from votu_pipeline.steps.data import DataAggregationStep  # noqa: E402
from votu_pipeline.steps.votu import ClusteringStep  # noqa: E402
from votu_pipeline.steps.qual import QualityAssessmentStep  # noqa: E402
from votu_pipeline.steps.rpkm import AbundanceMatrixStep  # noqa: E402
from votu_pipeline.steps.stat import StatisticalAssociationStep  # noqa: E402
from votu_pipeline.steps.clas import ClassificationStep  # noqa: E402
from votu_pipeline.steps.pack import PackagingStep  # noqa: E402

__all__ = [
    'StepName',
    'STEP_REGISTRY',
    'register_step',
    'PipelineStep',
    'DataAggregationStep',
    'ClusteringStep',
    'QualityAssessmentStep',
    'AbundanceMatrixStep',
    'StatisticalAssociationStep',
    'ClassificationStep',
    'PackagingStep',
]
