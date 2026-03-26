"""Configuration management using Pydantic for validation.

Supports loading from YAML files with environment variable expansion.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Literal, Optional

import yaml
from pydantic import BaseModel, Field, field_validator


# =============================================================================
# Config section models
# =============================================================================

class ProjectConfig(BaseModel):
    """Project-level settings."""

    name: str = Field(
        default="vout_analysis",
        description="Project name, used for output directory naming and status files",
    )
    output_dir: str = Field(
        default="./results",
        description="Root output directory for all pipeline outputs",
    )

    @field_validator("output_dir", mode="before")
    @classmethod
    def expand_output_dir(cls, v: str) -> str:
        return os.path.expandvars(str(v))


class DataConfig(BaseModel):
    """Phase 1: Data aggregation & filtering settings."""

    metadata_csv: str = Field(
        description="Path to metadata CSV file with sample paths and cohort labels",
    )
    path_column: str = Field(
        default="lazypipe_path",
        description="CSV column containing paths to LazypipeX result directories",
    )
    cohort_columns: List[str] = Field(
        default_factory=lambda: ["group"],
        description="CSV columns used as cohort labels (e.g. location, species, year)",
    )
    required_files: List[str] = Field(
        default_factory=lambda: [
            "annot_table.tsv", "contigs.idxstats", "assembly.stats.tsv",
        ],
        description="Files required in each LazypipeX sample directory",
    )
    taxonomy_fields: List[str] = Field(
        default_factory=lambda: [
            "class", "order", "family", "genus", "species", "staxid",
        ],
        description="Taxonomy columns to extract from annot_table.tsv",
    )
    skip_dirs: List[str] = Field(
        default_factory=lambda: ["logs"],
        description="Subdirectory names to skip when scanning sample directories",
    )
    write_cohort_fasta: bool = Field(
        default=False,
        description="Write separate FASTA files for each cohort combination",
    )
    cohort_fasta_path_format: str = Field(
        default="",
        description=(
            "Hierarchical path format for cohort FASTA output, "
            "constructed from cohort_columns. "
            "E.g. 'location/species' creates "
            "cohort_fasta/{location}/{species}/{location}_{species}.fasta"
        ),
    )

    @field_validator("metadata_csv", mode="before")
    @classmethod
    def expand_metadata_csv(cls, v: str) -> str:
        return os.path.expandvars(str(v))


class FilterProfile(BaseModel):
    """One filter stringency profile for Phase 1."""

    name: str = Field(
        description="Prefix for output filenames (e.g. 'vi2000_ph2000')",
    )
    vi_clen: int = Field(
        default=1000,
        description="Minimum contig length for Viruses (bp)",
    )
    ph_clen: int = Field(
        default=2000,
        description="Minimum contig length for Phages (bp)",
    )
    qcov: float = Field(
        default=0.50,
        description="Minimum query coverage (0-1)",
    )
    bitscore: float = Field(
        default=400,
        description="Minimum bitscore",
    )


class ClusteringConfig(BaseModel):
    """Phase 2: MMseqs2 clustering parameters."""

    min_seq_id: float = Field(
        default=0.95,
        description="MMseqs2 --min-seq-id (ANI threshold)",
    )
    coverage: float = Field(
        default=0.85,
        description="MMseqs2 -c (coverage threshold)",
    )
    cov_mode: int = Field(
        default=1,
        description="MMseqs2 --cov-mode (1 = coverage of shorter sequence)",
    )
    threads: int = Field(
        default=32,
        description="MMseqs2 --threads (overridden by SLURM_CPUS_PER_TASK)",
    )


class QualityConfig(BaseModel):
    """Phase 3: CheckV quality assessment settings."""

    enabled: bool = Field(
        default=True,
        description="Set false to skip CheckV entirely",
    )
    checkv_db: str = Field(
        default="$CHECKV_DB",
        description="Path to CheckV database directory (supports env vars)",
    )
    passing_tiers: List[str] = Field(
        default_factory=lambda: ["Complete", "High-quality", "Medium-quality"],
        description="CheckV quality tiers that pass the MIUViG threshold",
    )

    @field_validator("checkv_db", mode="before")
    @classmethod
    def expand_checkv_db(cls, v: str) -> str:
        return os.path.expandvars(str(v))


class RpkmConfig(BaseModel):
    """Phase 4: RPKM abundance matrix settings."""

    min_cluster_size: int = Field(
        default=8,
        description="Minimum cluster members for a vOTU to be included",
    )
    min_read_count: int = Field(
        default=10,
        description="Minimum reads mapped per vOTU-sample pair",
    )


class ContrastDef(BaseModel):
    """Definition of one statistical contrast."""

    column: str = Field(
        description="Cohort column to use for grouping (from cohort_columns)",
    )
    group_a: str = Field(
        description="First group label",
    )
    group_b: str = Field(
        description="Second group label",
    )

    @property
    def label(self) -> str:
        return f"{self.group_a}_vs_{self.group_b}"


class StatsConfig(BaseModel):
    """Phase 5: Statistical association settings."""

    contrasts: List[ContrastDef] = Field(
        default_factory=list,
        description="List of pairwise contrasts to test",
    )
    n_bootstrap: int = Field(
        default=100,
        description="Bootstrap iterations for Wilcoxon test",
    )
    sparse_threshold: float = Field(
        default=0.10,
        description="Prevalence below which Fisher's test is applied",
    )
    fdr_alpha: float = Field(
        default=0.01,
        description="Benjamini-Hochberg FDR significance cutoff",
    )
    presence_threshold: float = Field(
        default=0.0,
        description="RPKM above which a vOTU is considered present",
    )


class FeatureSetDef(BaseModel):
    """Definition of one feature set for classification."""

    label: str = Field(description="Feature set name (e.g. 'cs8', 'sig_all')")
    type: Literal["cluster_size", "significant"] = Field(
        description="'cluster_size' filters by min_size; 'significant' uses sig vOTUs",
    )
    min_size: Optional[int] = Field(
        default=None,
        description="Minimum cluster size (for type='cluster_size')",
    )
    contrast: Optional[str] = Field(
        default=None,
        description="'any' or a specific contrast label (for type='significant')",
    )
    source_prefix: Optional[str] = Field(
        default=None,
        description="Filter prefix to source significant vOTUs from",
    )


class ClassTargetDef(BaseModel):
    """Definition of one classification target."""

    label: str = Field(description="Target name (e.g. 'LC_vs_CTRL', '3class')")
    column: str = Field(description="Cohort column for grouping")
    groups: List[str] = Field(description="Group values to include")


class ClassificationConfig(BaseModel):
    """Phase 6: Classification settings."""

    feature_sets: List[FeatureSetDef] = Field(
        default_factory=list,
        description="Feature set definitions",
    )
    targets: List[ClassTargetDef] = Field(
        default_factory=list,
        description="Classification target definitions",
    )
    cv_folds: int = Field(
        default=5,
        description="Cross-validation folds",
    )
    cv_repeats: int = Field(
        default=3,
        description="Cross-validation repeats",
    )
    bin_threshold: float = Field(
        default=0.5,
        description="RPKM binarization threshold for BernoulliNB",
    )
    epsilon: float = Field(
        default=1e-4,
        description="Epsilon for log transform: log(RPKM + epsilon)",
    )


class PackConfig(BaseModel):
    """Phase 7: Results packaging settings."""

    formats: List[str] = Field(
        default_factory=lambda: ["tar.gz"],
        description="Archive format(s)",
    )
    include_figures: bool = Field(
        default=True,
        description="Include generated figures in archive",
    )
    include_logs: bool = Field(
        default=False,
        description="Include log files in archive",
    )
    votu_label_style: Literal["full_id", "suffix_species"] = Field(
        default="full_id",
        description=(
            "Label style for vOTUs in figures. "
            "'full_id' uses the full vOTU ID; "
            "'suffix_species' uses the numeric suffix (e.g. '42' from 'vOTU_42') "
            "plus the species name from taxonomy."
        ),
    )
    heatmap_cohort_strips: List[str] = Field(
        default_factory=list,
        description=(
            "Cohort columns (from sample_groups.tsv) to render as colour strips "
            "along the top of the heatmap figure. Leave empty to omit strips."
        ),
    )


class RuntimeConfig(BaseModel):
    """Runtime settings."""

    num_threads: int = Field(
        default=4,
        description="Default thread count for external tools",
    )
    log_level: str = Field(
        default="INFO",
        description="Logging level (DEBUG, INFO, WARNING, ERROR)",
    )
    tmp_dir: Optional[str] = Field(
        default=None,
        description="Temporary directory (defaults to $LOCAL_SCRATCH or ./tmp)",
    )

    @field_validator("tmp_dir", mode="before")
    @classmethod
    def expand_tmp_dir(cls, v: Optional[str]) -> Optional[str]:
        if v is not None:
            return os.path.expandvars(str(v))
        return v


# =============================================================================
# Top-level config
# =============================================================================

class VoutConfig(BaseModel):
    """Top-level pipeline configuration."""

    project: ProjectConfig = Field(default_factory=ProjectConfig)
    data: DataConfig
    filters: List[FilterProfile] = Field(
        default_factory=lambda: [
            FilterProfile(name="vi1000_ph1000", vi_clen=1000, ph_clen=1000),
        ],
    )
    clustering: ClusteringConfig = Field(default_factory=ClusteringConfig)
    quality: QualityConfig = Field(default_factory=QualityConfig)
    rpkm: RpkmConfig = Field(default_factory=RpkmConfig)
    stats: StatsConfig = Field(default_factory=StatsConfig)
    classification: ClassificationConfig = Field(default_factory=ClassificationConfig)
    pack: PackConfig = Field(default_factory=PackConfig)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> VoutConfig:
        """Load config from a YAML file."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")

        with open(path) as fh:
            raw = yaml.safe_load(fh)

        if raw is None:
            raw = {}

        return cls(**raw)


# =============================================================================
# Default config template
# =============================================================================

DEFAULT_CONFIG_YAML = """\
# vOUT Pipeline Configuration
# ============================

# --- Project ---
project:
  name: "my_votu_analysis"
  output_dir: "./results"              # supports $ENV_VARS

# --- Phase 1: Data Aggregation & Filtering ---
data:
  metadata_csv: "samples.csv"          # CSV with sample paths and cohort labels
  path_column: "lazypipe_path"         # column with paths to LazypipeX results
  cohort_columns:                      # metadata columns for cohort labels
    - "group"
  required_files:                      # files expected in each sample directory
    - "annot_table.tsv"
    - "contigs.idxstats"
    - "assembly.stats.tsv"
  taxonomy_fields:
    - "class"
    - "order"
    - "family"
    - "genus"
    - "species"
    - "staxid"
  write_cohort_fasta: false            # write per-cohort FASTA files
  cohort_fasta_path_format: ""         # e.g. "location/species"

# --- Filter Profiles ---
# Each profile generates a separate output set through all phases.
filters:
  - name: "vi1000_ph1000"
    vi_clen: 1000                      # min virus contig length (bp)
    ph_clen: 1000                      # min phage contig length (bp)
    qcov: 0.50                         # min query coverage (0-1)
    bitscore: 400                      # min bitscore
  - name: "vi2000_ph2000"
    vi_clen: 2000
    ph_clen: 2000
    qcov: 0.50
    bitscore: 400

# --- Phase 2: Clustering ---
clustering:
  min_seq_id: 0.95                     # MMseqs2 --min-seq-id
  coverage: 0.85                       # MMseqs2 -c
  cov_mode: 1                          # MMseqs2 --cov-mode
  threads: 32

# --- Phase 3: Quality Assessment ---
quality:
  enabled: true                        # set false to skip CheckV
  checkv_db: "$CHECKV_DB"             # supports $ENV_VARS
  passing_tiers:
    - "Complete"
    - "High-quality"
    - "Medium-quality"

# --- Phase 4: Abundance Matrix ---
rpkm:
  min_cluster_size: 8                  # min cluster members for inclusion
  min_read_count: 10                   # min reads per vOTU-sample pair

# --- Phase 5: Statistical Association ---
stats:
  contrasts:
    - column: "group"                  # which cohort_column to partition by
      group_a: "LC"
      group_b: "CTRL"
    - column: "group"
      group_a: "LC"
      group_b: "PRE"
  n_bootstrap: 100
  sparse_threshold: 0.10
  fdr_alpha: 0.01
  presence_threshold: 0.0

# --- Phase 6: Classification ---
classification:
  feature_sets:
    - label: "cs8"
      type: "cluster_size"
      min_size: 8
    - label: "cs20"
      type: "cluster_size"
      min_size: 20
  targets:
    - label: "LC_vs_CTRL"
      column: "group"
      groups: ["LC", "CTRL"]
  cv_folds: 5
  cv_repeats: 3
  bin_threshold: 0.5
  epsilon: 1.0e-4

# --- Phase 7: Packaging ---
pack:
  formats: ["tar.gz"]
  include_figures: true
  include_logs: false
  votu_label_style: "full_id"          # "full_id" | "suffix_species" (numeric suffix + species name)
  heatmap_cohort_strips: []            # cohort columns to show as colour strips on heatmap, e.g. ["group"]

# --- Runtime ---
runtime:
  num_threads: 4
  log_level: "INFO"
  tmp_dir: null                        # defaults to $LOCAL_SCRATCH or ./tmp
"""
