"""Phase 4 — RPKM Abundance Matrix Generation.

Joins Phase 1-3 outputs to build a vOTU x sample RPKM matrix.

RPKM = read_count / (rep_length_kb * assembly_size_Mb)
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Optional, Set

import pandas as pd

from votu_pipeline.core.project import VoutProject
from votu_pipeline.steps import register_step, StepName
from votu_pipeline.steps.base import PipelineStep


@register_step(StepName.RPKM)
class AbundanceMatrixStep(PipelineStep):
    """Phase 4: Abundance Matrix Generation."""

    step_name = "rpkm"
    step_description = "RPKM Abundance Matrix Generation"

    def validate_inputs(self, project: VoutProject, **kwargs: Any) -> bool:
        for filt in self.config.filters:
            files = project.files_for(filt.name)
            if not project.has_file(files.read_counts):
                self.logger.error("Read counts not found: %s", files.read_counts)
                return False
            if not project.has_file(files.cluster_tsv):
                self.logger.error("Cluster TSV not found: %s", files.cluster_tsv)
                return False
        return True

    def run(self, project: VoutProject, **kwargs: Any) -> VoutProject:
        for filt in self.config.filters:
            files = project.files_for(filt.name)
            self._build_matrix(project, files)
        return project

    def _build_matrix(self, project, files) -> None:
        """Build RPKM matrix for one prefix."""
        cfg = self.config.rpkm
        prefix = files.prefix

        self.logger.info("Building RPKM matrix for %s ...", prefix)

        # Load Phase 1 read counts
        reads_df = pd.read_csv(files.read_counts)
        self.logger.info(
            "  %d contig-sample rows, %d samples, %d contigs",
            len(reads_df), reads_df["sample_id"].nunique(),
            reads_df["contig_id"].nunique(),
        )

        # Load Phase 2 cluster map
        cluster_df = pd.read_csv(
            files.cluster_tsv, sep="\t", header=None,
            names=["votu_id", "contig_id"],
        )
        cluster_map = cluster_df.set_index("contig_id")["votu_id"]
        n_votus = cluster_map.nunique()
        self.logger.info("  %d mappings -> %d vOTUs", len(cluster_map), n_votus)

        # Apply cluster size filter
        cluster_sizes = cluster_map.value_counts()
        passing_votus = cluster_sizes[cluster_sizes >= cfg.min_cluster_size].index
        cluster_map = cluster_map[cluster_map.isin(passing_votus)]
        self.logger.info(
            "  Cluster size filter (>=%d): %d vOTUs retained, %d removed",
            cfg.min_cluster_size, len(passing_votus), n_votus - len(passing_votus),
        )

        # Drop reads for excluded contigs
        reads_df = reads_df[reads_df["contig_id"].isin(cluster_map.index)]

        # Load Phase 3 quality (optional)
        quality_df: Optional[pd.DataFrame] = None
        hqmq_ids: Optional[Set[str]] = None

        if files.quality_summary.exists():
            self.logger.info("  Loading Phase 3 CheckV quality ...")
            cols = ["contig_id", "contig_length", "checkv_quality",
                    "completeness", "completeness_method", "contamination"]
            quality_df = pd.read_csv(
                files.quality_summary, sep="\t", usecols=cols,
            ).set_index("contig_id")
            self.logger.info("  %d representative sequences assessed", len(quality_df))

            if files.hqmq_list.exists():
                with files.hqmq_list.open() as fh:
                    hqmq_ids = {line.strip() for line in fh if line.strip()}
                self.logger.info("  %d HQ/MQ vOTUs", len(hqmq_ids))
        else:
            self.logger.info("  Phase 3 not available — quality columns set to NA")

        # Build RPKM matrix
        matrix = _build_rpkm_matrix(
            reads_df, cluster_map, quality_df, cfg.min_read_count, self.logger,
        )
        self.logger.info(
            "  Matrix shape: %d vOTUs x %d samples", matrix.shape[0], matrix.shape[1],
        )

        # Save
        files.rpkm_dir.mkdir(parents=True, exist_ok=True)
        matrix.to_csv(files.rpkm_matrix)
        self.logger.info("  Saved: %s", files.rpkm_matrix)

        # HQ+MQ sub-matrix
        if hqmq_ids is not None:
            hqmq_in_matrix = [i for i in matrix.index if i in hqmq_ids]
            matrix_hqmq = matrix.loc[hqmq_in_matrix]
            matrix_hqmq.to_csv(files.rpkm_matrix_hqmq)
            self.logger.info(
                "  Saved HQ+MQ: %s (%d vOTUs)",
                files.rpkm_matrix_hqmq, len(matrix_hqmq),
            )

        # Annotations
        annot = _build_annotations(quality_df, cluster_map, reads_df)
        annot.to_csv(files.votu_annotations, sep="\t")
        self.logger.info("  Saved annotations: %s", files.votu_annotations)

        # Sample groups
        sample_groups = (
            reads_df[["sample_id", "group"]]
            .drop_duplicates()
            .sort_values("sample_id")
        )
        sample_groups.to_csv(files.sample_groups, sep="\t", index=False)
        self.logger.info("  Saved sample groups: %s", files.sample_groups)


def _build_rpkm_matrix(
    reads_df: pd.DataFrame,
    cluster_map: pd.Series,
    quality_df: Optional[pd.DataFrame],
    min_readn: int,
    logger,
) -> pd.DataFrame:
    """Build vOTU x sample RPKM matrix."""
    df = reads_df.copy()
    df["votu_id"] = df["contig_id"].map(cluster_map)

    n_unmapped = df["votu_id"].isna().sum()
    if n_unmapped:
        logger.warning("  %d contigs not in cluster map — dropped", n_unmapped)
    df = df.dropna(subset=["votu_id"])

    # Per-sample assembly size
    sample_assembly_bp = df.groupby("sample_id")["assembly_size_bp"].first()

    # Sum reads per (sample_id, votu_id)
    agg = (df
           .groupby(["sample_id", "votu_id"])["reads_mapped"]
           .sum()
           .reset_index())

    # Min read filter
    if min_readn > 0:
        n_before = len(agg)
        agg = agg[agg["reads_mapped"] >= min_readn]
        n_zeroed = n_before - len(agg)
        if n_zeroed:
            logger.info("  %d vOTU-sample pairs dropped (reads < %d)", n_zeroed, min_readn)

    # Representative sequence length
    if quality_df is not None:
        agg["rep_length_bp"] = agg["votu_id"].map(quality_df["contig_length"])
    else:
        rep_lengths = (reads_df.drop_duplicates("contig_id")
                       .set_index("contig_id")["length_bp"])
        agg["rep_length_bp"] = agg["votu_id"].map(rep_lengths)

    agg = agg.dropna(subset=["rep_length_bp"])
    agg["assembly_size_bp"] = agg["sample_id"].map(sample_assembly_bp)
    agg = agg.dropna(subset=["assembly_size_bp"])

    # RPKM calculation
    rep_len_kb = agg["rep_length_bp"] / 1_000
    assembly_size_mb = agg["assembly_size_bp"] / 1_000_000
    agg["rpkm"] = agg["reads_mapped"] / (rep_len_kb * assembly_size_mb)

    # Pivot
    matrix = pd.pivot_table(
        agg, index="votu_id", columns="sample_id",
        values="rpkm", aggfunc="sum", fill_value=0.0,
    )
    matrix.columns.name = None
    matrix.index.name = "votu_id"

    return matrix


def _build_annotations(
    quality_df: Optional[pd.DataFrame],
    cluster_map: pd.Series,
    reads_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build per-vOTU annotation table."""
    quality_cols = [
        "checkv_quality", "completeness",
        "completeness_method", "contamination", "contig_length",
    ]

    rep_division = (
        reads_df.drop_duplicates("contig_id")
        .set_index("contig_id")["division"]
    )

    if quality_df is not None:
        annot = quality_df[[c for c in quality_cols if c in quality_df.columns]].copy()
    else:
        votu_ids = pd.Index(cluster_map.unique(), name="votu_id")
        annot = pd.DataFrame(index=votu_ids, columns=quality_cols, dtype=object)

    annot["division"] = rep_division
    annot.index.name = "votu_id"
    return annot
