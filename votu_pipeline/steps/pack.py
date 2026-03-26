"""Phase 7 — Results Packaging.

Generates summary tables, publication-ready figures, and archives results.
"""

from __future__ import annotations

import tarfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from votu_pipeline.core.project import VoutProject
from votu_pipeline.steps import register_step, StepName
from votu_pipeline.steps.base import PipelineStep

# CheckV quality -> simplified tier
CHECKV_TIERS = {
    "Complete": "HQ",
    "High-quality": "HQ",
    "Medium-quality": "MQ",
    "Low-quality": "LQ",
    "Not-determined": "ND",
}

# Taxonomy columns
TAX_COLS = ["order", "family", "genus", "species"]

# Column rename map for compact output
RENAME = {
    "wilcox_pval_bootstrap": "P_boot",
    "wilcox_pval_obs": "P_obs",
    "wilcox_pval_adj": "Padj_w",
    "fisher_pval": "P_fish",
    "fisher_pval_adj": "Padj_f",
    "cohens_d": "Cohen_d",
    "sig_wilcox": "sig_W",
    "sig_fisher": "sig_F",
    "fisher_applied": "Fisher_used",
    "checkv_quality": "checkv_q",
    "contig_length": "len_bp",
}


@register_step(StepName.PACK)
class PackagingStep(PipelineStep):
    """Phase 7: Results Packaging."""

    step_name = "pack"
    step_description = "Results Packaging & Figures"

    def validate_inputs(self, project: VoutProject, **kwargs: Any) -> bool:
        # Pack can run on whatever is available
        return True

    def run(self, project: VoutProject, **kwargs: Any) -> VoutProject:
        for filt in self.config.filters:
            files = project.files_for(filt.name)
            self._summarize_prefix(project, files)

        return project

    def _summarize_prefix(self, project, files) -> None:
        """Generate summary tables and figures for one prefix."""
        prefix = files.prefix
        self.logger.info("Packaging results for %s ...", prefix)

        files.pack_dir.mkdir(parents=True, exist_ok=True)

        # Load available data
        ann_df = self._load_annotations(files)
        rpkm_df = self._load_rpkm(files)
        groups = self._load_groups(files)
        tax_df = self._load_taxonomy(files)
        sample_meta = self._load_sample_meta(files)

        if ann_df is None or rpkm_df is None:
            self.logger.warning("  Insufficient data for %s — skipping", prefix)
            return

        # Derive quality tier
        if "checkv_quality" in ann_df.columns:
            ann_df["quality_tier"] = ann_df["checkv_quality"].map(CHECKV_TIERS)

        # Process each contrast
        contrasts = self.config.stats.contrasts
        contrast_sigs: Dict[str, pd.DataFrame] = {}
        all_sig_ids: set = set()

        for contrast in contrasts:
            contrast_path = files.stat_contrast_path(contrast.label)
            if not contrast_path.exists():
                self.logger.info("  Skipping %s: no results", contrast.label)
                contrast_sigs[contrast.label] = pd.DataFrame()
                continue

            full_df = pd.read_csv(contrast_path, sep="\t", index_col="votu_id")
            sig_df = _make_sig_table(
                full_df, ann_df, tax_df,
                contrast.group_a, contrast.group_b,
            )

            contrast_sigs[contrast.label] = sig_df
            all_sig_ids.update(sig_df.index)

            n_sig = len(sig_df)
            self.logger.info("  %s: %d significant vOTUs", contrast.label, n_sig)

            if not sig_df.empty:
                tsv_path = files.sig_votus_path(contrast.label)
                sig_df.to_csv(tsv_path, sep="\t")

        self.logger.info("  Total unique significant vOTUs: %d", len(all_sig_ids))

        # Generate figures
        if all_sig_ids and self.config.pack.include_figures:
            self._generate_figures(
                contrast_sigs, ann_df, rpkm_df, groups,
                tax_df, sample_meta, prefix, files,
            )

        # Eukaryotic virus summary
        self._euk_summary(ann_df, rpkm_df, groups, contrast_sigs, tax_df, files)

        # Archive
        if "tar.gz" in self.config.pack.formats:
            self._create_archive(project, files)

    def _load_annotations(self, files) -> Optional[pd.DataFrame]:
        if not files.votu_annotations.exists():
            return None
        return pd.read_csv(files.votu_annotations, sep="\t", index_col="votu_id")

    def _load_rpkm(self, files) -> Optional[pd.DataFrame]:
        if not files.rpkm_matrix.exists():
            return None
        return pd.read_csv(files.rpkm_matrix, index_col="votu_id")

    def _load_groups(self, files) -> Dict[str, str]:
        if not files.sample_groups.exists():
            return {}
        df = pd.read_csv(files.sample_groups, sep="\t")
        return dict(zip(df["sample_id"], df["group"]))

    def _load_sample_meta(self, files) -> Optional[pd.DataFrame]:
        """Load full sample_groups.tsv indexed by sample_id."""
        if not files.sample_groups.exists():
            return None
        df = pd.read_csv(files.sample_groups, sep="\t")
        if "sample_id" not in df.columns:
            return None
        return df.set_index("sample_id")

    def _load_taxonomy(self, files) -> Optional[pd.DataFrame]:
        """Load taxonomy from Phase 1 read counts."""
        if not files.read_counts.exists():
            return None
        try:
            all_cols = pd.read_csv(files.read_counts, nrows=0).columns.tolist()
        except Exception:
            return None
        use_cols = ["contig_id"] + [c for c in TAX_COLS if c in all_cols]
        if len(use_cols) == 1:
            return None
        df = (
            pd.read_csv(files.read_counts, usecols=use_cols)
            .drop_duplicates(subset="contig_id")
            .set_index("contig_id")
        )
        return df[[c for c in TAX_COLS if c in df.columns]]

    def _generate_figures(
        self, contrast_sigs, ann_df, rpkm_df, groups, tax_df, sample_meta, prefix, files,
    ) -> None:
        """Generate publication-ready figures."""
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            import seaborn as sns
        except ImportError:
            self.logger.warning("matplotlib/seaborn not available — skipping figures")
            return

        self.logger.info("  Generating figures ...")

        label_style = self.config.pack.votu_label_style
        cohort_strips = self.config.pack.heatmap_cohort_strips

        _plot_effectsize(contrast_sigs, ann_df, tax_df, prefix,
                         files.pack_dir / "fig_effectsize.pdf",
                         label_style=label_style)
        _plot_heatmap(contrast_sigs, rpkm_df, groups, ann_df, tax_df, prefix,
                      files.pack_dir / "fig_heatmap.pdf",
                      label_style=label_style,
                      sample_meta=sample_meta,
                      cohort_strips=cohort_strips)

    def _euk_summary(self, ann_df, rpkm_df, groups, contrast_sigs, tax_df, files):
        """Write eukaryotic virus summary."""
        if ann_df is None or rpkm_df is None:
            return
        if "division" not in ann_df.columns:
            return

        euk = ann_df[ann_df["division"] == "Viruses"]
        if euk.empty:
            self.logger.info("  No eukaryotic viruses found")
            return

        rows = []
        for votu_id in euk.index:
            if votu_id not in rpkm_df.index:
                continue
            rpkm_row = rpkm_df.loc[votu_id]
            row: dict = {"votu_id": votu_id}

            # Annotations
            for col in ("checkv_quality", "contig_length", "quality_tier"):
                row[col] = euk.loc[votu_id, col] if col in euk.columns else np.nan

            # Taxonomy
            if tax_df is not None and votu_id in tax_df.index:
                for col in TAX_COLS:
                    if col in tax_df.columns:
                        row[col] = tax_df.loc[votu_id, col]

            # Per-group presence
            unique_groups = sorted(set(groups.values()))
            group_totals = {g: sum(1 for v in groups.values() if v == g) for g in unique_groups}
            for g in unique_groups:
                g_samples = [s for s, gv in groups.items() if gv == g]
                n_present = sum(1 for s in g_samples if rpkm_row.get(s, 0) > 0)
                row[f"n_present_{g}"] = n_present
                row[f"n_total_{g}"] = group_totals[g]

            rows.append(row)

        if rows:
            euk_df = pd.DataFrame(rows).set_index("votu_id")
            euk_path = files.pack_dir / "eukvirus_summary.tsv"
            euk_df.to_csv(euk_path, sep="\t")
            self.logger.info(
                "  Eukaryotic virus summary: %s (%d vOTUs)", euk_path, len(euk_df),
            )

    def _create_archive(self, project, files) -> None:
        """Create tar.gz archive of results."""
        archive_path = files.pack_dir / f"{files.prefix}_results.tar.gz"
        pack_dir = files.pack_dir

        if not any(pack_dir.iterdir()):
            return

        with tarfile.open(archive_path, "w:gz") as tar:
            for f in sorted(pack_dir.iterdir()):
                if f.name.endswith(".tar.gz"):
                    continue
                tar.add(f, arcname=f.name)

        self.logger.info("  Archive: %s", archive_path)


# =============================================================================
# Summary table helper
# =============================================================================

def _make_sig_table(
    contrast_df: pd.DataFrame,
    ann_df: pd.DataFrame,
    tax_df: Optional[pd.DataFrame],
    g1: str, g2: str,
) -> pd.DataFrame:
    """Return compact table of significant vOTUs for one contrast."""
    mask = contrast_df["sig_wilcox"] | contrast_df["sig_fisher"].fillna(False)
    sig = contrast_df[mask].copy()
    if sig.empty:
        return sig

    sig = sig.rename(columns={
        f"prevalence_{g1}": f"prev_{g1}",
        f"prevalence_{g2}": f"prev_{g2}",
    })
    sig = sig.rename(columns=RENAME)

    want = [
        f"mean_{g1}", f"mean_{g2}",
        f"prev_{g1}", f"prev_{g2}",
        "P_boot", "Padj_w",
        "P_fish", "Padj_f",
        "Cohen_d",
        "sig_W", "sig_F",
    ]
    sig = sig[[c for c in want if c in sig.columns]]

    # Join annotations
    ann_r = ann_df.rename(columns=RENAME)
    ann_cols = [c for c in ("checkv_q", "quality_tier", "len_bp", "division")
                if c in ann_r.columns]
    if ann_cols:
        sig = sig.join(ann_r[ann_cols], how="left")

    # Join taxonomy
    if tax_df is not None:
        tax_cols = [c for c in TAX_COLS if c in tax_df.columns]
        if tax_cols:
            sig = sig.join(tax_df[tax_cols], how="left")

    return sig


# =============================================================================
# Figure generation helpers
# =============================================================================

def _make_votu_labels(votu_ids, tax_df, style: str) -> dict:
    """Return {votu_id: display_label} according to the requested style.

    "full_id"        — label equals the vOTU ID as-is.
    "suffix_species" — numeric suffix of the ID (e.g. "42" from "vOTU_42")
                       followed by the species name from taxonomy if available.
    """
    labels = {}
    for vid in votu_ids:
        if style == "suffix_species":
            suffix = vid.rsplit("_", 1)[-1]
            species = ""
            if tax_df is not None and vid in tax_df.index and "species" in tax_df.columns:
                sp = tax_df.loc[vid, "species"]
                if pd.notna(sp) and str(sp).strip():
                    species = str(sp).strip()
            labels[vid] = f"{suffix} {species}".strip() if species else suffix
        else:
            labels[vid] = vid
    return labels


# =============================================================================
# Figure generation
# =============================================================================

def _plot_effectsize(
    contrast_sigs, ann_df, tax_df, prefix, out_path, *, label_style: str = "full_id",
):
    """Horizontal lollipop chart of Cohen's d.

    Markers:
      ● circle  — significant by Wilcoxon only
      ◆ diamond — significant by Fisher only
      ★ star    — significant by both tests
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    frames = []
    for contrast_name, sig_df in contrast_sigs.items():
        if sig_df.empty:
            continue
        for votu_id, row in sig_df.iterrows():
            frames.append({
                "votu_id": votu_id,
                "contrast": contrast_name,
                "Cohen_d": row.get("Cohen_d", np.nan),
                "sig_W": bool(row.get("sig_W", False)),
                "sig_F": bool(row.get("sig_F", False)),
            })
    if not frames:
        return

    plot_df = pd.DataFrame(frames)
    plot_df["abs_d"] = plot_df["Cohen_d"].abs()

    all_vids = plot_df["votu_id"].unique()
    label_map = _make_votu_labels(all_vids, tax_df, label_style)

    active = sorted(plot_df["contrast"].unique())
    n_ax = len(active)
    if n_ax == 0:
        return

    fig, axes = plt.subplots(
        1, n_ax,
        figsize=(4.5 * n_ax, max(3, len(all_vids) * 0.38)),
        sharey=False,
    )
    if n_ax == 1:
        axes = [axes]

    for ax, contrast_name in zip(axes, active):
        grp = (
            plot_df[plot_df["contrast"] == contrast_name]
            .sort_values("abs_d", ascending=True)
            .reset_index(drop=True)
        )

        for i, r in grp.iterrows():
            d = r["Cohen_d"]
            ax.plot([0, d], [i, i], color="#bbbbbb", lw=1, zorder=1)
            if r["sig_W"] and r["sig_F"]:
                mk, sz = "*", 120
            elif r["sig_W"]:
                mk, sz = "o", 70
            else:
                mk, sz = "D", 70
            ax.scatter(d, i, marker=mk, s=sz, zorder=2,
                       edgecolors="white", linewidths=0.5)

        ax.axvline(0, color="black", lw=0.8, ls="--", alpha=0.4)
        ax.set_yticks(range(len(grp)))
        ax.set_yticklabels([label_map.get(v, v) for v in grp["votu_id"]], fontsize=7)
        ax.set_xlabel("Cohen's d", fontsize=9)
        ax.set_title(contrast_name.replace("_", " "), fontsize=10, fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)

    # Shared legend on the rightmost axis
    legend_elements = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#1f77b4",
               markersize=8, label="Wilcoxon only"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor="#ff7f0e",
               markersize=7, label="Fisher only"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor="#2ca02c",
               markersize=11, label="Wilcoxon + Fisher"),
    ]
    axes[-1].legend(
        handles=legend_elements, loc="lower right", fontsize=7,
        framealpha=0.8, title="Significance", title_fontsize=7,
    )

    fig.suptitle(f"Effect sizes — {prefix}", fontsize=11, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_heatmap(
    contrast_sigs, rpkm_df, groups, ann_df, tax_df, prefix, out_path,
    *, label_style: str = "full_id",
    sample_meta=None,
    cohort_strips: Optional[List[str]] = None,
):
    """Log10-RPKM heatmap for significant vOTUs, with optional cohort colour strips."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    import seaborn as sns

    EPSILON = 1e-4

    all_sig_ids = set()
    for sig_df in contrast_sigs.values():
        if not sig_df.empty:
            all_sig_ids.update(sig_df.index)

    vids = [v for v in all_sig_ids if v in rpkm_df.index]
    if not vids:
        return

    sub = rpkm_df.loc[vids]
    samples = [s for s in sub.columns if s in groups]
    sub = sub[samples]

    label_map = _make_votu_labels(vids, tax_df, label_style)
    row_labels = [label_map.get(v, v) for v in vids]

    log_sub = np.log10(sub.values + EPSILON)
    plot_data = pd.DataFrame(log_sub, index=row_labels, columns=samples)

    # --- Build cohort colour strips ---
    col_colors = None
    strip_legends: List[mpatches.Patch] = []
    if cohort_strips and sample_meta is not None:
        palette_cycle = ["tab10", "Set2", "Set3"]
        strip_frames = {}
        for strip_idx, col in enumerate(cohort_strips):
            if col not in sample_meta.columns:
                continue
            vals = sample_meta.loc[sample_meta.index.isin(samples), col]
            unique_vals = sorted(vals.dropna().unique())
            pal_name = palette_cycle[strip_idx % len(palette_cycle)]
            colors = sns.color_palette(pal_name, len(unique_vals))
            val_to_color = dict(zip(unique_vals, colors))
            strip_frames[col] = vals.reindex(samples).map(
                lambda v, vtc=val_to_color: vtc.get(v, "#cccccc")
            )
            for val, color in val_to_color.items():
                strip_legends.append(
                    mpatches.Patch(color=color, label=f"{col}: {val}")
                )
        if strip_frames:
            col_colors = pd.DataFrame(strip_frames, index=samples)

    fw = min(22, max(10, len(samples) * 0.075))
    fh = max(4, len(vids) * 0.42)

    try:
        cg = sns.clustermap(
            plot_data,
            col_cluster=False,
            row_cluster=(len(vids) > 1),
            cmap="RdYlBu_r",
            figsize=(fw, fh),
            xticklabels=False,
            yticklabels=True,
            linewidths=0,
            col_colors=col_colors,
        )
        if strip_legends:
            cg.ax_heatmap.legend(
                handles=strip_legends,
                loc="upper left",
                bbox_to_anchor=(1.02, 1),
                borderaxespad=0,
                fontsize=7,
                title="Cohort",
                title_fontsize=7,
                framealpha=0.8,
            )
        cg.figure.suptitle(
            f"Significant vOTUs — {prefix}", y=1.01, fontsize=11, fontweight="bold",
        )
        cg.figure.savefig(out_path, dpi=200, bbox_inches="tight")
        plt.close(cg.figure)
    except Exception as exc:
        import logging
        logging.getLogger(__name__).warning("Heatmap failed: %s", exc)
