"""Phase 1 — Data Aggregation & Filtering.

Collects and filters viral/phage contigs from LazypipeX results across
all samples defined in the metadata CSV. For each filter profile, writes:
  - merged FASTA
  - per-contig read counts with taxonomy
  - per-sample metadata
  - optionally, per-cohort-combination FASTA files
"""

from __future__ import annotations

import csv
import io
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from votu_pipeline.core.config import FilterProfile
from votu_pipeline.core.project import VoutProject
from votu_pipeline.io.fasta import extract_contigs, write_fasta
from votu_pipeline.io.lazypipe import (
    get_filtered_contig_ids,
    load_idxstats,
    parse_assembly_stats,
)
from votu_pipeline.io.metadata import (
    load_metadata,
    print_summary,
    validate_samples,
)
from votu_pipeline.steps import register_step, StepName
from votu_pipeline.steps.base import PipelineStep


@register_step(StepName.DATA)
class DataAggregationStep(PipelineStep):
    """Phase 1: Data Aggregation & Filtering."""

    step_name = "data"
    step_description = "Data Aggregation & Filtering"

    def validate_inputs(self, project: VoutProject, **kwargs: Any) -> bool:
        csv_path = Path(self.config.data.metadata_csv)
        if not csv_path.exists():
            self.logger.error("Metadata CSV not found: %s", csv_path)
            return False
        return True

    def run(self, project: VoutProject, **kwargs: Any) -> VoutProject:
        cfg = self.config
        dry_run = kwargs.get("dry_run", False)
        skip_fasta = kwargs.get("skip_fasta", False)

        # Load and validate metadata
        df = load_metadata(
            cfg.data.metadata_csv,
            cfg.data.path_column,
            cfg.data.cohort_columns,
        )

        # Add contigs.fa to required files if not skipping FASTA
        required = list(cfg.data.required_files)
        if not skip_fasta and "contigs.fa" not in required:
            required.append("contigs.fa")

        validation = validate_samples(df, cfg.data.path_column, required)
        print_summary(df, cfg.data.cohort_columns, validation)

        if dry_run:
            self.logger.info("Dry run — skipping processing")
            return project

        if not validation.all_passed:
            # Filter to only valid samples
            valid_ids = {r.sample_id for r in validation.results if r.valid}
            n_before = len(df)
            df = df[df["sample_id"].isin(valid_ids)]
            self.logger.warning(
                "Dropped %d invalid samples, proceeding with %d",
                n_before - len(df), len(df),
            )

        if df.empty:
            self.logger.error("No valid samples to process")
            return project

        # Process each filter profile
        for filt in cfg.filters:
            self._process_prefix(project, df, filt, skip_fasta)

        # Optional: write per-cohort FASTA files
        if cfg.data.write_cohort_fasta and cfg.data.cohort_fasta_path_format:
            for filt in cfg.filters:
                self._write_cohort_fastas(project, df, filt)

        return project

    def _process_prefix(
        self,
        project: VoutProject,
        df: pd.DataFrame,
        filt: FilterProfile,
        skip_fasta: bool,
    ) -> None:
        """Process one filter profile across all samples."""
        cfg = self.config
        files = project.files_for(filt.name)
        prefix = filt.name
        tax_fields = cfg.data.taxonomy_fields

        self.logger.info(
            "Filter profile: %s (vi>=%d, ph>=%d, qcov>=%.2f, bits>=%.0f)",
            prefix, filt.vi_clen, filt.ph_clen, filt.qcov, filt.bitscore,
        )

        # Truncate output files
        if not skip_fasta:
            files.merged_fasta.parent.mkdir(parents=True, exist_ok=True)
            files.merged_fasta.open("w").close()

        tax_header = ",".join(tax_fields)
        with files.read_counts.open("w") as fh:
            fh.write(
                f"sample_id,group,contig_id,"
                f"length_bp,reads_mapped,assembly_size_bp,"
                f"division,{tax_header}\n"
            )

        with files.sample_metadata.open("w") as fh:
            fh.write(
                "sample_id,group,assembly_size_bp,reads_hgflt,"
                "contigs_total,filtered_count\n"
            )

        total_filtered = 0

        for _, row in df.iterrows():
            sample_path = Path(row[cfg.data.path_column])
            sample_id = str(row["sample_id"])

            # Use first cohort column as the primary group label
            group = str(row[cfg.data.cohort_columns[0]])

            # Filter contigs
            contig_ids = get_filtered_contig_ids(
                sample_path / "annot_table.tsv",
                filt.vi_clen, filt.ph_clen, filt.qcov, filt.bitscore,
                tax_fields,
            )
            n_filtered = len(contig_ids)

            # Assembly metadata
            stats = parse_assembly_stats(sample_path / "assembly.stats.tsv")
            assembly_size = stats.get("sum", "NA")
            reads_hgflt = stats.get("reads.hgflt", "NA")
            contigs_total = stats.get("contigs", "NA")

            if n_filtered > 0:
                idxstats = load_idxstats(sample_path / "contigs.idxstats")

                if skip_fasta:
                    with files.read_counts.open("a") as tsv_out:
                        for orig_id, hit in contig_ids.items():
                            renamed_id = f"{sample_id}.{orig_id}"
                            length, mapped = idxstats.get(orig_id, (0, 0))
                            _write_counts_row(
                                tsv_out, sample_id, group, renamed_id,
                                hit, length, mapped, assembly_size, tax_fields,
                            )
                else:
                    with (files.merged_fasta.open("a") as fa_out,
                          files.read_counts.open("a") as tsv_out):
                        for renamed_id, hit, seq in extract_contigs(
                                sample_path / "contigs.fa", contig_ids, sample_id):
                            orig_id = renamed_id[len(sample_id) + 1:]
                            length, mapped = idxstats.get(orig_id, (len(seq), 0))
                            fa_out.write(f">{renamed_id}\n{seq}\n")
                            _write_counts_row(
                                tsv_out, sample_id, group, renamed_id,
                                hit, length, mapped, assembly_size, tax_fields,
                            )

                total_filtered += n_filtered

            # Sample metadata row
            with files.sample_metadata.open("a") as fh:
                fh.write(
                    f"{sample_id},{group},{assembly_size},"
                    f"{reads_hgflt},{contigs_total},{n_filtered}\n"
                )

            self.logger.debug(
                "  %s [%s]: %d contigs passed", sample_id, group, n_filtered,
            )

        self.logger.info(
            "%s: %d total contigs filtered from %d samples",
            prefix, total_filtered, len(df),
        )

    def _write_cohort_fastas(
        self,
        project: VoutProject,
        df: pd.DataFrame,
        filt: FilterProfile,
    ) -> None:
        """Write per-cohort-combination FASTA files.

        Uses cohort_fasta_path_format to create hierarchical directories.
        E.g. format='location/species' creates:
          cohort_fasta/{location}/{species}/{location}_{species}.fasta
        """
        cfg = self.config
        files = project.files_for(filt.name)
        fmt = cfg.data.cohort_fasta_path_format
        columns = [c.strip() for c in fmt.split("/")]

        # Validate columns exist
        for col in columns:
            if col not in df.columns:
                self.logger.warning(
                    "cohort_fasta_path_format column '%s' not in metadata — skipping",
                    col,
                )
                return

        if not files.merged_fasta.exists():
            self.logger.warning("Merged FASTA not found — skipping cohort FASTA")
            return

        # Group samples by combination
        groups: Dict[tuple, List[str]] = defaultdict(list)
        for _, row in df.iterrows():
            key = tuple(str(row[c]) for c in columns)
            groups[key].append(str(row["sample_id"]))

        # Load all contig IDs per sample from the merged FASTA
        from votu_pipeline.io.fasta import iter_fasta

        contigs_by_sample: Dict[str, List[tuple]] = defaultdict(list)
        for seq_id, seq in iter_fasta(files.merged_fasta):
            sample_id = seq_id.split(".")[0]
            contigs_by_sample[sample_id].append((seq_id, seq))

        # Write per-combination FASTA
        for combo, sample_ids in groups.items():
            # Build path: cohort_fasta/{col1_val}/{col2_val}/{col1_val}_{col2_val}.fasta
            rel_parts = list(combo)
            out_dir = files.cohort_fasta_dir
            for part in rel_parts:
                out_dir = out_dir / part
            out_dir.mkdir(parents=True, exist_ok=True)

            fname = "_".join(rel_parts) + ".fasta"
            out_path = out_dir / fname

            records = []
            for sid in sample_ids:
                records.extend(contigs_by_sample.get(sid, []))

            if records:
                write_fasta(records, out_path)
                self.logger.info(
                    "  Cohort FASTA: %s (%d contigs)",
                    out_path.relative_to(project.base_dir), len(records),
                )


def _write_counts_row(
    fh,
    sample_id: str,
    group: str,
    renamed_id: str,
    hit: dict,
    length: int,
    mapped: int,
    assembly_size: str,
    tax_fields: list,
) -> None:
    """Write one row to the read-counts CSV.

    Uses csv.writer to correctly quote any field values that contain commas
    (e.g. NCBI species names such as 'Candidatus X, sp.').
    """
    row = [
        sample_id, group, renamed_id,
        length, mapped, assembly_size,
        hit["division"],
    ] + [hit.get(f, "") for f in tax_fields]

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(row)
    fh.write(buf.getvalue())
