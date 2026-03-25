"""VoutProject — central data object managing directories and file paths."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

from votu_pipeline.core.exceptions import ProjectNotInitializedError

logger = logging.getLogger(__name__)

# Subdirectory names for each phase
PHASE_DIRS = {
    "logs": "00_logs",
    "data": "01_data",
    "votu": "02_votu",
    "qual": "03_qual",
    "rpkm": "04_rpkm",
    "stat": "05_stat",
    "clas": "06_clas",
    "pack": "07_pack",
}


@dataclass
class VoutProjectFiles:
    """File paths for one filter prefix within a project.

    All paths are lazily constructed from base_dir and prefix.
    """

    prefix: str
    base_dir: Path

    # -- Phase 1: Data --
    @property
    def merged_fasta(self) -> Path:
        return self.base_dir / PHASE_DIRS["data"] / f"{self.prefix}_all_cohorts.fasta"

    @property
    def read_counts(self) -> Path:
        return self.base_dir / PHASE_DIRS["data"] / f"{self.prefix}_read_counts.csv"

    @property
    def sample_metadata(self) -> Path:
        return self.base_dir / PHASE_DIRS["data"] / f"{self.prefix}_sample_metadata.csv"

    @property
    def cohort_fasta_dir(self) -> Path:
        return self.base_dir / PHASE_DIRS["data"] / "cohort_fasta"

    # -- Phase 2: Clustering --
    @property
    def cluster_tsv(self) -> Path:
        return self.base_dir / PHASE_DIRS["votu"] / f"{self.prefix}_vOTU_cluster.tsv"

    @property
    def cluster_rep_fasta(self) -> Path:
        return self.base_dir / PHASE_DIRS["votu"] / f"{self.prefix}_vOTU_rep_seq.fasta"

    @property
    def cluster_stats(self) -> Path:
        return self.base_dir / PHASE_DIRS["votu"] / f"{self.prefix}_vOTU.stats"

    # -- Phase 3: Quality --
    @property
    def qual_dir(self) -> Path:
        return self.base_dir / PHASE_DIRS["qual"] / self.prefix

    @property
    def quality_summary(self) -> Path:
        return self.qual_dir / "quality_summary.tsv"

    @property
    def quality_counts(self) -> Path:
        return self.qual_dir / "vOTU_quality_counts.tsv"

    @property
    def hqmq_list(self) -> Path:
        return self.qual_dir / "vOTU_hq_mq.list"

    # -- Phase 4: RPKM --
    @property
    def rpkm_dir(self) -> Path:
        return self.base_dir / PHASE_DIRS["rpkm"] / self.prefix

    @property
    def rpkm_matrix(self) -> Path:
        return self.rpkm_dir / "vOTU_RPKM_matrix.csv"

    @property
    def rpkm_matrix_hqmq(self) -> Path:
        return self.rpkm_dir / "vOTU_RPKM_matrix_hqmq.csv"

    @property
    def votu_annotations(self) -> Path:
        return self.rpkm_dir / "vOTU_annotations.tsv"

    @property
    def sample_groups(self) -> Path:
        return self.rpkm_dir / "sample_groups.tsv"

    # -- Phase 5: Stats --
    @property
    def stat_dir(self) -> Path:
        return self.base_dir / PHASE_DIRS["stat"] / self.prefix

    def stat_contrast_path(self, contrast_label: str) -> Path:
        return self.stat_dir / f"phase5_{contrast_label}.tsv"

    @property
    def stat_summary(self) -> Path:
        return self.stat_dir / "phase5_summary.tsv"

    # -- Phase 6: Classification --
    @property
    def clas_dir(self) -> Path:
        return self.base_dir / PHASE_DIRS["clas"] / self.prefix

    # -- Phase 7: Packaging --
    @property
    def pack_dir(self) -> Path:
        return self.base_dir / PHASE_DIRS["pack"] / self.prefix

    def sig_votus_path(self, contrast_label: str) -> Path:
        return self.pack_dir / f"sig_vOTUs_{contrast_label}.tsv"


class VoutProject:
    """Central data object for one pipeline analysis run.

    Manages the output directory tree and provides prefix-aware
    file path access via files_for(prefix).
    """

    def __init__(self, name: str, output_dir: str | Path):
        self.name = name
        self.output_dir = Path(output_dir)
        self.base_dir = self.output_dir / name
        self._initialized = False
        self._file_cache: Dict[str, VoutProjectFiles] = {}

    def initialize(self) -> None:
        """Create the output directory tree."""
        for subdir in PHASE_DIRS.values():
            (self.base_dir / subdir).mkdir(parents=True, exist_ok=True)
        self._initialized = True
        logger.info("Project initialized: %s", self.base_dir)

    def _check_initialized(self) -> None:
        if not self._initialized and not self.base_dir.exists():
            raise ProjectNotInitializedError(
                f"Project not initialized. Call initialize() first "
                f"or ensure {self.base_dir} exists."
            )

    def files_for(self, prefix: str) -> VoutProjectFiles:
        """Get file paths for a specific filter prefix."""
        if prefix not in self._file_cache:
            self._file_cache[prefix] = VoutProjectFiles(
                prefix=prefix, base_dir=self.base_dir,
            )
        return self._file_cache[prefix]

    @property
    def log_dir(self) -> Path:
        return self.base_dir / PHASE_DIRS["logs"]

    @property
    def status_path(self) -> Path:
        return self.base_dir / f"{self.name}.status.json"

    def has_file(self, path: Path) -> bool:
        """Check if a file exists and is non-empty."""
        return path.exists() and path.stat().st_size > 0
