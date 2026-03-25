"""Metadata CSV parser, validator, and summary reporter."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from votu_pipeline.core.exceptions import MetadataError

logger = logging.getLogger(__name__)


@dataclass
class SampleValidation:
    """Validation result for one sample."""
    sample_id: str
    path: Path
    valid: bool
    missing_files: List[str] = field(default_factory=list)


@dataclass
class ValidationReport:
    """Validation results for all samples."""
    results: List[SampleValidation] = field(default_factory=list)

    @property
    def n_total(self) -> int:
        return len(self.results)

    @property
    def n_passed(self) -> int:
        return sum(1 for r in self.results if r.valid)

    @property
    def n_failed(self) -> int:
        return self.n_total - self.n_passed

    @property
    def all_passed(self) -> bool:
        return self.n_failed == 0

    @property
    def failed(self) -> List[SampleValidation]:
        return [r for r in self.results if not r.valid]


def load_metadata(
    csv_path: str | Path,
    path_column: str,
    cohort_columns: List[str],
) -> pd.DataFrame:
    """Load metadata CSV, expand env vars in path column.

    Parameters
    ----------
    csv_path : path to CSV file
    path_column : column name containing LazypipeX result paths
    cohort_columns : columns used as cohort labels

    Returns
    -------
    DataFrame with expanded paths and validated columns.
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise MetadataError(f"Metadata CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)

    # Validate required columns
    missing_cols = []
    for col in [path_column] + cohort_columns:
        if col not in df.columns:
            missing_cols.append(col)
    if missing_cols:
        raise MetadataError(
            f"Missing columns in {csv_path.name}: {missing_cols}. "
            f"Available: {list(df.columns)}"
        )

    # Expand environment variables in paths
    df[path_column] = df[path_column].astype(str).apply(os.path.expandvars)

    # Derive sample_id from directory name if not present
    if "sample_id" not in df.columns:
        df["sample_id"] = df[path_column].apply(lambda p: Path(p).name)

    return df


def validate_samples(
    df: pd.DataFrame,
    path_column: str,
    required_files: List[str],
) -> ValidationReport:
    """Check each sample path has all required LazypipeX files.

    Returns a ValidationReport with per-sample results.
    """
    report = ValidationReport()

    for _, row in df.iterrows():
        sample_path = Path(row[path_column])
        sample_id = row.get("sample_id", sample_path.name)

        if not sample_path.is_dir():
            report.results.append(SampleValidation(
                sample_id=str(sample_id),
                path=sample_path,
                valid=False,
                missing_files=["<directory not found>"],
            ))
            continue

        missing = [f for f in required_files if not (sample_path / f).exists()]
        report.results.append(SampleValidation(
            sample_id=str(sample_id),
            path=sample_path,
            valid=(len(missing) == 0),
            missing_files=missing,
        ))

    return report


def print_summary(
    df: pd.DataFrame,
    cohort_columns: List[str],
    validation: ValidationReport,
) -> None:
    """Print summary of metadata and validation results."""
    print("=== Input Summary ===")
    print(f"  Total samples: {len(df)}")

    for col in cohort_columns:
        if col in df.columns:
            counts = df[col].value_counts()
            print(f"\n  Cohort column '{col}':")
            for val, n in counts.items():
                print(f"    {val}: {n}")

    print(f"\n=== Validation ===")
    print(f"  Passed: {validation.n_passed} / {validation.n_total}")
    if validation.n_failed > 0:
        print(f"  Failed: {validation.n_failed}")
        for sv in validation.failed:
            print(f"    {sv.sample_id}: missing {', '.join(sv.missing_files)}")

    status = "READY" if validation.all_passed else "NOT READY (fix failed samples)"
    print(f"\n  Pipeline input status: {status}")
