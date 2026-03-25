"""Phase 2 — Species-Level Clustering (vOTU generation).

Runs MMseqs2 easy-cluster on filtered contigs and produces:
  - cluster TSV (representative -> member mapping)
  - representative sequence FASTA
  - cluster size statistics
"""

from __future__ import annotations

import statistics
from collections import Counter
from pathlib import Path
from typing import Any

from votu_pipeline.core.project import VoutProject
from votu_pipeline.io.fasta import iter_fasta, write_fasta
from votu_pipeline.steps import register_step, StepName
from votu_pipeline.steps.base import PipelineStep
from votu_pipeline.utils.external import get_threads, run_tool


@register_step(StepName.VOTU)
class ClusteringStep(PipelineStep):
    """Phase 2: Species-Level Clustering."""

    step_name = "votu"
    step_description = "Species-Level Clustering (vOTU generation)"

    def validate_inputs(self, project: VoutProject, **kwargs: Any) -> bool:
        for filt in self.config.filters:
            files = project.files_for(filt.name)
            if not project.has_file(files.merged_fasta):
                self.logger.error(
                    "Merged FASTA not found for %s: %s",
                    filt.name, files.merged_fasta,
                )
                return False
        return True

    def run(self, project: VoutProject, **kwargs: Any) -> VoutProject:
        cfg = self.config.clustering
        threads = get_threads(cfg.threads)

        for filt in self.config.filters:
            files = project.files_for(filt.name)
            self._cluster_prefix(project, files, threads)

        return project

    def _cluster_prefix(self, project, files, threads: int) -> None:
        """Run MMseqs2 clustering for one prefix."""
        cfg = self.config.clustering
        prefix = files.prefix

        self.logger.info("Clustering %s ...", prefix)

        # MMseqs2 output prefix (it appends _cluster.tsv, _rep_seq.fasta, etc.)
        out_prefix = files.cluster_tsv.parent / f"{prefix}_vOTU"
        files.cluster_tsv.parent.mkdir(parents=True, exist_ok=True)

        # Temp dir for MMseqs2
        tmp_dir = files.cluster_tsv.parent / "tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)

        cmd = [
            "mmseqs", "easy-cluster",
            str(files.merged_fasta),
            str(out_prefix),
            str(tmp_dir),
            "--min-seq-id", str(cfg.min_seq_id),
            "-c", str(cfg.coverage),
            "--cov-mode", str(cfg.cov_mode),
            "--threads", str(threads),
        ]

        run_tool(cmd, name="mmseqs2")

        # MMseqs2 writes: {out_prefix}_cluster.tsv, {out_prefix}_rep_seq.fasta
        # Rename to our expected paths if needed
        mmseqs_cluster = Path(f"{out_prefix}_cluster.tsv")
        mmseqs_rep = Path(f"{out_prefix}_rep_seq.fasta")

        if mmseqs_cluster.exists() and mmseqs_cluster != files.cluster_tsv:
            mmseqs_cluster.rename(files.cluster_tsv)
        if mmseqs_rep.exists() and mmseqs_rep != files.cluster_rep_fasta:
            mmseqs_rep.rename(files.cluster_rep_fasta)

        # Generate cluster statistics
        self._write_cluster_stats(files)

        self.logger.info(
            "%s clustering done: %s", prefix, files.cluster_tsv,
        )

    def _write_cluster_stats(self, files) -> None:
        """Compute and write cluster size statistics."""
        if not files.cluster_tsv.exists():
            return

        rep_counts: Counter = Counter()
        with files.cluster_tsv.open() as fh:
            for line in fh:
                parts = line.rstrip("\n").split("\t")
                if parts:
                    rep_counts[parts[0]] += 1

        sizes = list(rep_counts.values())
        if not sizes:
            return

        total_seq = sum(sizes)
        total_clusters = len(sizes)
        mean_size = total_seq / total_clusters
        median_size = statistics.median(sizes)
        max_size = max(sizes)
        size_counter = Counter(sizes)

        def pct(n: int, total: int) -> str:
            return f"{100 * n / total:.1f}%" if total else "N/A"

        lines = [
            f"# vOTU clustering statistics",
            f"# Input : {files.cluster_tsv}",
            f"#",
            f"# {'Total sequences':<30} {total_seq}",
            f"# {'Total clusters':<30} {total_clusters}",
            f"# {'Mean cluster size':<30} {mean_size:.2f}",
            f"# {'Median cluster size':<30} {median_size}",
            f"# {'Max cluster size':<30} {max_size}",
            f"#",
            f"# {'Threshold':<12} {'n_clusters':>12} {'%_clusters':>12}",
            f"# {'-'*12} {'-'*12} {'-'*12}",
        ]

        singletons = size_counter.get(1, 0)
        lines.append(
            f"# {'singletons':<12} {singletons:>12} {pct(singletons, total_clusters):>12}"
        )
        for threshold in [2, 4, 6, 8, 10, 15, 20]:
            n_cl = sum(c for s, c in size_counter.items() if s >= threshold)
            lines.append(
                f"# {f'>={threshold}':<12} {n_cl:>12} {pct(n_cl, total_clusters):>12}"
            )

        lines.append(f"#")
        lines.append(f"cluster_size\tn_clusters")
        for size in sorted(size_counter):
            lines.append(f"{size}\t{size_counter[size]}")

        files.cluster_stats.write_text("\n".join(lines) + "\n")
        self.logger.info("  Cluster stats: %s", files.cluster_stats)
