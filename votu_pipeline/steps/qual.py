"""Phase 3 — Quality Assessment with CheckV.

Runs CheckV end_to_end on representative sequences and parses
quality results into tier classifications.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from votu_pipeline.core.project import VoutProject
from votu_pipeline.steps import register_step, StepName
from votu_pipeline.steps.base import PipelineStep
from votu_pipeline.utils.external import get_threads, run_tool


# Display order for quality tiers
TIER_ORDER = [
    "Complete", "High-quality", "Medium-quality",
    "Low-quality", "Not-determined",
]


@register_step(StepName.QUAL)
class QualityAssessmentStep(PipelineStep):
    """Phase 3: Quality Assessment (CheckV)."""

    step_name = "qual"
    step_description = "Quality Assessment (CheckV)"

    def validate_inputs(self, project: VoutProject, **kwargs: Any) -> bool:
        if not self.config.quality.enabled:
            return True  # Will be skipped by pipeline

        for filt in self.config.filters:
            files = project.files_for(filt.name)
            if not project.has_file(files.cluster_rep_fasta):
                self.logger.error(
                    "Representative FASTA not found for %s: %s",
                    filt.name, files.cluster_rep_fasta,
                )
                return False
        return True

    def run(self, project: VoutProject, **kwargs: Any) -> VoutProject:
        if not self.config.quality.enabled:
            self.logger.info("CheckV is disabled — skipping")
            return project

        threads = get_threads(self.config.clustering.threads)

        for filt in self.config.filters:
            files = project.files_for(filt.name)
            self._run_checkv(project, files, threads)
            self._parse_quality(files)

        return project

    def _run_checkv(self, project, files, threads: int) -> None:
        """Run checkv end_to_end."""
        files.qual_dir.mkdir(parents=True, exist_ok=True)

        cmd = [
            "checkv", "end_to_end",
            str(files.cluster_rep_fasta),
            str(files.qual_dir),
            "-d", self.config.quality.checkv_db,
            "-t", str(threads),
        ]

        self.logger.info("Running CheckV on %s ...", files.prefix)
        run_tool(cmd, name="checkv")

    def _parse_quality(self, files) -> None:
        """Parse CheckV quality_summary.tsv and write tier counts + HQ/MQ list."""
        quality_tsv = files.quality_summary
        if not quality_tsv.exists():
            self.logger.warning(
                "CheckV quality_summary.tsv not found: %s", quality_tsv,
            )
            return

        df = pd.read_csv(quality_tsv, sep="\t")
        n_total = len(df)

        passing_tiers = set(self.config.quality.passing_tiers)

        # Quality tier counts
        tier_counts = df["checkv_quality"].value_counts()
        self.logger.info("CheckV quality tiers for %s:", files.prefix)
        for tier in TIER_ORDER:
            n = tier_counts.get(tier, 0)
            pct = 100 * n / n_total if n_total else 0
            flag = " *" if tier in passing_tiers else ""
            self.logger.info("  %-25s %6d  %5.1f%%%s", tier, n, pct, flag)

        # Write counts table
        counts_df = (
            tier_counts
            .reindex(TIER_ORDER)
            .fillna(0)
            .astype(int)
            .rename_axis("checkv_quality")
            .reset_index(name="count")
        )
        counts_df.to_csv(files.quality_counts, sep="\t", index=False)

        # Extract passing contig IDs
        passing = df.loc[
            df["checkv_quality"].isin(passing_tiers), "contig_id"
        ]
        passing.to_csv(files.hqmq_list, index=False, header=False)

        n_pass = len(passing)
        self.logger.info(
            "%s: %d / %d vOTUs pass MIUViG threshold",
            files.prefix, n_pass, n_total,
        )
