"""Phase 6 — Predictive Modelling (Naive Bayes Classification).

Trains GaussianNB (log-abundance) and BernoulliNB (presence/absence)
classifiers with stratified repeated k-fold cross-validation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.naive_bayes import GaussianNB, BernoulliNB
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import (
    balanced_accuracy_score, f1_score,
    roc_auc_score, confusion_matrix,
)

from votu_pipeline.core.config import FeatureSetDef
from votu_pipeline.core.project import VoutProject
from votu_pipeline.steps import register_step, StepName
from votu_pipeline.steps.base import PipelineStep


@register_step(StepName.CLAS)
class ClassificationStep(PipelineStep):
    """Phase 6: Predictive Modelling."""

    step_name = "clas"
    step_description = "Predictive Modelling (Naive Bayes)"

    def validate_inputs(self, project: VoutProject, **kwargs: Any) -> bool:
        for filt in self.config.filters:
            files = project.files_for(filt.name)
            if not project.has_file(files.rpkm_matrix):
                self.logger.error("RPKM matrix not found: %s", files.rpkm_matrix)
                return False
        return True

    def run(self, project: VoutProject, **kwargs: Any) -> VoutProject:
        cfg = self.config.classification

        for filt in self.config.filters:
            files = project.files_for(filt.name)
            self._run_classification(project, files)

        return project

    def _run_classification(self, project, files) -> None:
        """Run all classifier configurations for one prefix."""
        cfg = self.config.classification
        prefix = files.prefix

        self.logger.info("Classification for %s ...", prefix)

        # Load data
        matrix = pd.read_csv(files.rpkm_matrix, index_col="votu_id")
        sample_groups = pd.read_csv(files.sample_groups, sep="\t")
        group_map = dict(zip(sample_groups["sample_id"], sample_groups["group"]))

        # Load cluster sizes for cluster_size feature sets
        cluster_sizes: Optional[pd.Series] = None
        if files.cluster_tsv.exists():
            cdf = pd.read_csv(
                files.cluster_tsv, sep="\t", header=None,
                names=["votu_id", "contig_id"],
            )
            cluster_sizes = cdf.groupby("votu_id")["contig_id"].count()

        files.clas_dir.mkdir(parents=True, exist_ok=True)

        # Build feature sets
        all_feature_sets: List[Tuple[str, List[str]]] = []
        for fs_def in cfg.feature_sets:
            names = self._resolve_feature_set(
                fs_def, matrix, cluster_sizes, project, files,
            )
            if names:
                all_feature_sets.append((fs_def.label, names))
                self.logger.info("  Feature set %s: %d vOTUs", fs_def.label, len(names))
            else:
                self.logger.warning("  Feature set %s: empty — skipped", fs_def.label)

        if not all_feature_sets:
            self.logger.warning("  No feature sets available — skipping classification")
            return

        # Model definitions
        model_defs = [
            ("gaussian", lambda: GaussianNB()),
            ("bernoulli", lambda: BernoulliNB(alpha=1.0)),
        ]

        all_fold_rows = []

        for fs_label, feature_names in all_feature_sets:
            mat_sub = matrix.loc[matrix.index.intersection(feature_names)]
            n_feats = len(mat_sub)

            X_log = np.log(mat_sub.values.T + cfg.epsilon)
            X_bin = (mat_sub.values.T >= cfg.bin_threshold).astype(np.float64)

            for model_name, model_fn in model_defs:
                X = X_log if model_name == "gaussian" else X_bin

                for target_def in cfg.targets:
                    target_groups = target_def.groups

                    # Filter samples for this target
                    samples = [
                        s for s in matrix.columns
                        if group_map.get(s) in target_groups
                    ]
                    if len(samples) < 5:
                        continue

                    y_all = np.array([group_map[s] for s in samples])
                    sample_idx = [list(matrix.columns).index(s) for s in samples]
                    X_t = X[sample_idx]

                    self.logger.info(
                        "  %s | %s (%d feats) | %s | n=%d",
                        model_name, fs_label, n_feats,
                        target_def.label, len(samples),
                    )

                    fold_rows, conf_accum, classes = run_cv(
                        X_t, y_all, target_groups, model_fn,
                        n_splits=cfg.cv_folds, n_repeats=cfg.cv_repeats,
                    )

                    for row in fold_rows:
                        all_fold_rows.append({
                            "model": model_name,
                            "feature_set": fs_label,
                            "n_features": n_feats,
                            "target": target_def.label,
                            **row,
                        })

                    # Confusion matrix
                    pd.DataFrame(
                        conf_accum,
                        index=pd.Index(classes, name="true"),
                        columns=pd.Index(classes, name="predicted"),
                    ).to_csv(
                        files.clas_dir
                        / f"phase6_confusion_{model_name}_{target_def.label}_{fs_label}.tsv",
                        sep="\t",
                    )

                    # Feature importance
                    clf_final = model_fn()
                    clf_final.fit(X_t, y_all)
                    fi_fn = (
                        feature_importance_gaussian
                        if model_name == "gaussian"
                        else feature_importance_bernoulli
                    )
                    fi_fn(clf_final, list(mat_sub.index)).to_csv(
                        files.clas_dir
                        / f"phase6_feature_importance_{model_name}_{target_def.label}_{fs_label}.tsv",
                        sep="\t", index=False,
                    )

        # Save CV results
        if all_fold_rows:
            cv_df = pd.DataFrame(all_fold_rows)
            cv_path = files.clas_dir / "phase6_cv_results.tsv"
            cv_df.to_csv(cv_path, sep="\t", index=False)
            self.logger.info("  CV results: %s", cv_path)

            # Summary
            grp_cols = ["model", "feature_set", "n_features", "target"]
            met_cols = ["balanced_acc", "macro_f1", "roc_auc"]
            summary_rows = []
            for key, grp in cv_df.groupby(grp_cols, sort=False):
                row = dict(zip(grp_cols, key))
                for m in met_cols:
                    row[f"{m}_mean"] = round(grp[m].mean(), 4)
                    row[f"{m}_std"] = round(grp[m].std(), 4)
                summary_rows.append(row)

            summary = pd.DataFrame(summary_rows)
            sum_path = files.clas_dir / "phase6_cv_summary.tsv"
            summary.to_csv(sum_path, sep="\t", index=False)
            self.logger.info("  CV summary: %s", sum_path)

    def _resolve_feature_set(
        self,
        fs_def: FeatureSetDef,
        matrix: pd.DataFrame,
        cluster_sizes: Optional[pd.Series],
        project: VoutProject,
        files,
    ) -> List[str]:
        """Resolve a feature set definition to a list of vOTU IDs."""
        if fs_def.type == "cluster_size":
            if cluster_sizes is None or fs_def.min_size is None:
                return []
            keep = cluster_sizes[cluster_sizes >= fs_def.min_size].index
            return list(matrix.index.intersection(keep))

        elif fs_def.type == "significant":
            # Load significant vOTU IDs from Phase 7 output
            src_prefix = fs_def.source_prefix or files.prefix
            src_files = project.files_for(src_prefix)
            ids: set = set()
            for path in sorted(src_files.pack_dir.glob("sig_vOTUs_*.tsv")):
                try:
                    sig_df = pd.read_csv(path, sep="\t", index_col="votu_id")
                    ids.update(sig_df.index.tolist())
                except Exception:
                    pass
            return sorted(v for v in ids if v in matrix.index)

        return []


# =============================================================================
# Cross-validation
# =============================================================================

def run_cv(
    X: np.ndarray, y: np.ndarray, target_groups: list,
    model_fn, n_splits: int = 5, n_repeats: int = 3,
    seed: int = 42,
) -> tuple:
    """Stratified repeated k-fold CV."""
    classes = [g for g in target_groups if g in set(y)]
    n_classes = len(classes)
    rkf = RepeatedStratifiedKFold(
        n_splits=n_splits, n_repeats=n_repeats, random_state=seed,
    )
    conf_accum = np.zeros((n_classes, n_classes), dtype=int)
    fold_rows = []

    for fold_i, (tr, te) in enumerate(rkf.split(X, y)):
        clf = model_fn()
        clf.fit(X[tr], y[tr])
        y_pred = clf.predict(X[te])
        y_proba = clf.predict_proba(X[te])

        bal_acc = balanced_accuracy_score(y[te], y_pred)
        macro_f1 = f1_score(y[te], y_pred, average="macro", zero_division=0)

        if n_classes == 2:
            pos_idx = list(clf.classes_).index(classes[1])
            auc = roc_auc_score(y[te], y_proba[:, pos_idx])
        else:
            auc = roc_auc_score(
                y[te], y_proba, multi_class="ovr", average="macro",
            )

        conf_accum += confusion_matrix(y[te], y_pred, labels=classes)
        fold_rows.append({
            "fold": fold_i,
            "balanced_acc": round(bal_acc, 4),
            "macro_f1": round(macro_f1, 4),
            "roc_auc": round(auc, 4),
        })

    return fold_rows, conf_accum, classes


# =============================================================================
# Feature importance
# =============================================================================

def feature_importance_bernoulli(
    model: BernoulliNB, feature_names: list,
) -> pd.DataFrame:
    """Max |log P(feat=1|A) - log P(feat=1|B)| across class pairs."""
    flp = model.feature_log_prob_
    n_cls = flp.shape[0]
    scores = np.zeros(flp.shape[1])
    for i in range(n_cls):
        for j in range(i + 1, n_cls):
            scores = np.maximum(scores, np.abs(flp[i] - flp[j]))
    top_class = [str(model.classes_[k]) for k in np.argmax(flp, axis=0)]
    return (
        pd.DataFrame({
            "votu_id": feature_names,
            "importance": scores,
            "top_class": top_class,
        })
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def feature_importance_gaussian(
    model: GaussianNB, feature_names: list,
) -> pd.DataFrame:
    """Max Cohen's-d-like score across class pairs."""
    theta = model.theta_
    var = model.var_
    n_cls = theta.shape[0]
    scores = np.zeros(theta.shape[1])
    for i in range(n_cls):
        for j in range(i + 1, n_cls):
            pooled_sd = np.sqrt((var[i] + var[j]) / 2 + 1e-10)
            scores = np.maximum(
                scores, np.abs(theta[i] - theta[j]) / pooled_sd,
            )
    top_class = [str(model.classes_[k]) for k in np.argmax(theta, axis=0)]
    return (
        pd.DataFrame({
            "votu_id": feature_names,
            "importance": scores,
            "top_class": top_class,
        })
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
