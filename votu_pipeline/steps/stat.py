"""Phase 5 — Statistical Association Analysis.

For each contrast:
  1. Wilcoxon rank-sum with bootstrap
  2. Fisher's exact for sparse vOTUs
  3. Cohen's d effect size
  4. Benjamini-Hochberg FDR correction
"""

from __future__ import annotations

from typing import Any, List

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from votu_pipeline.core.config import ContrastDef
from votu_pipeline.core.project import VoutProject
from votu_pipeline.steps import register_step, StepName
from votu_pipeline.steps.base import PipelineStep


@register_step(StepName.STAT)
class StatisticalAssociationStep(PipelineStep):
    """Phase 5: Statistical Association."""

    step_name = "stat"
    step_description = "Statistical Association Analysis"

    def validate_inputs(self, project: VoutProject, **kwargs: Any) -> bool:
        for filt in self.config.filters:
            files = project.files_for(filt.name)
            if not project.has_file(files.rpkm_matrix):
                self.logger.error("RPKM matrix not found: %s", files.rpkm_matrix)
                return False
            if not project.has_file(files.sample_groups):
                self.logger.error("Sample groups not found: %s", files.sample_groups)
                return False
        return True

    def run(self, project: VoutProject, **kwargs: Any) -> VoutProject:
        cfg = self.config.stats

        for filt in self.config.filters:
            files = project.files_for(filt.name)
            self._run_stats(project, files, cfg.contrasts)

        return project

    def _run_stats(self, project, files, contrasts: List[ContrastDef]) -> None:
        """Run all contrasts for one prefix."""
        cfg = self.config.stats
        prefix = files.prefix

        self.logger.info("Statistical analysis for %s ...", prefix)

        # Load inputs
        matrix = pd.read_csv(files.rpkm_matrix, index_col="votu_id")

        sample_groups_df = pd.read_csv(files.sample_groups, sep="\t")
        # Build column-specific group maps: {column_name: {sample_id: group_value}}
        # sample_groups.tsv has sample_id + group columns
        # For per-contrast column routing, we need the original metadata
        # For now, use the 'group' column from sample_groups.tsv
        group_map = dict(zip(sample_groups_df["sample_id"], sample_groups_df["group"]))

        # Restrict matrix to annotated samples
        matrix = matrix[[c for c in matrix.columns if c in group_map]]
        self.logger.info("  Matrix: %d vOTUs x %d samples", *matrix.shape)

        files.stat_dir.mkdir(parents=True, exist_ok=True)
        summary_rows = []

        for contrast in contrasts:
            g1, g2 = contrast.group_a, contrast.group_b
            g1_samples = [s for s in matrix.columns if group_map.get(s) == g1]
            g2_samples = [s for s in matrix.columns if group_map.get(s) == g2]

            if not g1_samples or not g2_samples:
                self.logger.warning(
                    "  Skipping %s: empty groups (%d vs %d)",
                    contrast.label, len(g1_samples), len(g2_samples),
                )
                continue

            self.logger.info(
                "  %s (%d vs %d samples) ...",
                contrast.label, len(g1_samples), len(g2_samples),
            )

            df = analyze_contrast(
                matrix, g1_samples, g2_samples, g1, g2,
                cfg.n_bootstrap, cfg.sparse_threshold,
                cfg.fdr_alpha, cfg.presence_threshold,
            )

            out_path = files.stat_contrast_path(contrast.label)
            df.to_csv(out_path, sep="\t")

            n_sig_w = int(df["sig_wilcox"].sum())
            n_sig_f = int(df["sig_fisher"].sum())
            n_fisher_run = int(df["fisher_applied"].sum())

            self.logger.info(
                "    sig Wilcoxon: %d | Fisher applied: %d, sig: %d",
                n_sig_w, n_fisher_run, n_sig_f,
            )

            summary_rows.append({
                "contrast": contrast.label,
                f"n_{g1}": len(g1_samples),
                f"n_{g2}": len(g2_samples),
                "n_votus_tested": len(df),
                "sig_wilcox": n_sig_w,
                "fisher_applied": n_fisher_run,
                "sig_fisher": n_sig_f,
            })

        # Summary
        if summary_rows:
            summary = pd.DataFrame(summary_rows)
            summary.to_csv(files.stat_summary, sep="\t", index=False)
            self.logger.info("  Summary: %s", files.stat_summary)


# =============================================================================
# Statistical functions
# =============================================================================

def wilcoxon_bootstrap(
    a: np.ndarray, b: np.ndarray,
    n_bootstrap: int, rng: np.random.Generator,
) -> tuple:
    """Return (U_statistic, observed_pval, bootstrap_median_pval)."""
    try:
        u_stat, p_obs = stats.mannwhitneyu(a, b, alternative="two-sided")
    except ValueError:
        u_stat, p_obs = np.nan, 1.0

    boot_pvals = []
    for _ in range(n_bootstrap):
        a_b = rng.choice(a, size=len(a), replace=True)
        b_b = rng.choice(b, size=len(b), replace=True)
        try:
            _, p = stats.mannwhitneyu(a_b, b_b, alternative="two-sided")
        except ValueError:
            p = 1.0
        boot_pvals.append(p)

    return u_stat, p_obs, float(np.median(boot_pvals))


def fisher_presence_absence(
    a: np.ndarray, b: np.ndarray, threshold: float = 0.0,
) -> float:
    """Fisher's exact test on presence (RPKM > threshold) vs absence."""
    a_pos = int(np.sum(a > threshold))
    a_neg = int(np.sum(a <= threshold))
    b_pos = int(np.sum(b > threshold))
    b_neg = int(np.sum(b <= threshold))
    _, p = stats.fisher_exact(
        [[a_pos, a_neg], [b_pos, b_neg]], alternative="two-sided",
    )
    return float(p)


def cohen_d(a: np.ndarray, b: np.ndarray) -> float:
    """Cohen's d with pooled standard deviation."""
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return np.nan
    pooled_var = (
        ((na - 1) * np.var(a, ddof=1) + (nb - 1) * np.var(b, ddof=1))
        / (na + nb - 2)
    )
    if pooled_var == 0:
        return np.nan
    return float((np.mean(a) - np.mean(b)) / np.sqrt(pooled_var))


def analyze_contrast(
    matrix: pd.DataFrame,
    g1_samples: list, g2_samples: list,
    g1_name: str, g2_name: str,
    n_bootstrap: int,
    sparse_threshold: float,
    fdr_alpha: float,
    presence_threshold: float = 0.0,
) -> pd.DataFrame:
    """Run all tests for one contrast."""
    rng = np.random.default_rng(seed=42)

    g1_mat = matrix[g1_samples].values
    g2_mat = matrix[g2_samples].values

    rows = []
    for i, votu_id in enumerate(matrix.index):
        a = g1_mat[i]
        b = g2_mat[i]

        u_stat, p_wilcox_obs, p_wilcox_boot = wilcoxon_bootstrap(
            a, b, n_bootstrap, rng,
        )

        prev_a = np.mean(a > presence_threshold)
        prev_b = np.mean(b > presence_threshold)
        run_fisher = (prev_a < sparse_threshold) or (prev_b < sparse_threshold)
        p_fisher = (
            fisher_presence_absence(a, b, presence_threshold)
            if run_fisher else np.nan
        )

        d = cohen_d(a, b)

        rows.append({
            "votu_id": votu_id,
            f"mean_{g1_name}": float(np.mean(a)),
            f"mean_{g2_name}": float(np.mean(b)),
            f"median_{g1_name}": float(np.median(a)),
            f"median_{g2_name}": float(np.median(b)),
            f"prevalence_{g1_name}": round(prev_a, 4),
            f"prevalence_{g2_name}": round(prev_b, 4),
            f"n_{g1_name}": len(a),
            f"n_{g2_name}": len(b),
            "wilcox_stat": u_stat,
            "wilcox_pval_obs": p_wilcox_obs,
            "wilcox_pval_bootstrap": p_wilcox_boot,
            "fisher_applied": run_fisher,
            "fisher_pval": p_fisher,
            "cohens_d": d,
        })

    df = pd.DataFrame(rows).set_index("votu_id")

    # BH correction — Wilcoxon
    _, padj_wilcox, _, _ = multipletests(
        df["wilcox_pval_bootstrap"].fillna(1.0).values, method="fdr_bh",
    )
    df["wilcox_pval_adj"] = padj_wilcox

    # BH correction — Fisher's
    df["fisher_pval_adj"] = np.nan
    fisher_mask = df["fisher_applied"]
    if fisher_mask.any():
        _, padj_fisher, _, _ = multipletests(
            df.loc[fisher_mask, "fisher_pval"].values, method="fdr_bh",
        )
        df.loc[fisher_mask, "fisher_pval_adj"] = padj_fisher

    # Significance flags
    df["sig_wilcox"] = df["wilcox_pval_adj"] < fdr_alpha
    df["sig_fisher"] = df["fisher_pval_adj"] < fdr_alpha

    return df
