"""Canonical evaluation metric definitions for WiMANS grouped CV experiments."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
)

ALL_OCCUPANCY_CLASSES = (0, 1, 2, 3, 4, 5)


def fixed6_macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute macro-F1 over the fixed 6-class label set {0..5}.

    Classes absent from y_true in a subgroup receive F1=0.0 and count toward the 1/6 denominator.
    """
    return float(
        f1_score(
            y_true,
            y_pred,
            labels=list(ALL_OCCUPANCY_CLASSES),
            average="macro",
            zero_division=0,
        )
    )


def present_class_macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute macro-F1 averaged exclusively over classes present in y_true."""
    present = sorted(np.unique(y_true).tolist())
    return float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0))


def evaluate_subgroup_breakdown(
    oof_df: pd.DataFrame,
    group_col: str,
    method_col: str = "variant",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute per-fold and aggregated subgroup metrics with explicit F1 definitions.

    Returns:
      - per_fold_df: metrics per (method, cv_fold, group_value)
      - agg_df: fold-averaged metrics plus pooled_oof_fixed6_macro_f1 across all 4 folds
    """
    per_fold_rows = []
    for (method, fold_k, gval), sub in oof_df.groupby([method_col, "cv_fold", group_col], sort=True):
        yt = sub["true_count"].to_numpy(dtype=np.int64)
        yp = sub["pred_count"].to_numpy(dtype=np.int64)
        present = sorted(np.unique(yt).tolist())
        c0_mask = yt == 0
        c0_rec = float((yp[c0_mask] == 0).mean()) if c0_mask.any() else float("nan")
        per_fold_rows.append(
            {
                method_col: method,
                "cv_fold": int(fold_k),
                group_col: gval,
                "n_samples": int(len(sub)),
                "n_present_classes": int(len(present)),
                "present_classes": ",".join(map(str, present)),
                "has_class0": bool(c0_mask.any()),
                "macro_f1_all6": fixed6_macro_f1(yt, yp),
                "macro_f1_present": present_class_macro_f1(yt, yp),
                "mae": float(mean_absolute_error(yt, yp)),
                "accuracy": float(accuracy_score(yt, yp)),
                "balanced_accuracy": float(balanced_accuracy_score(yt, yp)),
                "class0_recall": c0_rec,
            }
        )
    per_fold_df = pd.DataFrame(per_fold_rows)

    pooled_rows = {}
    for (method, gval), sub in oof_df.groupby([method_col, group_col], sort=True):
        yt = sub["true_count"].to_numpy(dtype=np.int64)
        yp = sub["pred_count"].to_numpy(dtype=np.int64)
        c0_mask = yt == 0
        pooled_rows[(method, gval)] = {
            "pooled_oof_fixed6_macro_f1": fixed6_macro_f1(yt, yp),
            "pooled_oof_mae": float(mean_absolute_error(yt, yp)),
            "pooled_oof_accuracy": float(accuracy_score(yt, yp)),
            "pooled_oof_class0_recall": float((yp[c0_mask] == 0).mean()) if c0_mask.any() else float("nan"),
        }

    agg_df = (
        per_fold_df.groupby([method_col, group_col], as_index=False)
        .agg(
            n_folds=("cv_fold", "size"),
            n_folds_with_class0=("has_class0", "sum"),
            macro_f1_all6_mean=("macro_f1_all6", "mean"),
            macro_f1_all6_sd=("macro_f1_all6", "std"),
            macro_f1_present_mean=("macro_f1_present", "mean"),
            macro_f1_present_sd=("macro_f1_present", "std"),
            mae_mean=("mae", "mean"),
            mae_sd=("mae", "std"),
            accuracy_mean=("accuracy", "mean"),
            balanced_accuracy_mean=("balanced_accuracy", "mean"),
            class0_recall_mean_present_folds=("class0_recall", "mean"),
        )
    )
    for col in ("pooled_oof_fixed6_macro_f1", "pooled_oof_mae", "pooled_oof_accuracy", "pooled_oof_class0_recall"):
        agg_df[col] = [pooled_rows[(r[method_col], r[group_col])][col] for _, r in agg_df.iterrows()]

    return per_fold_df, agg_df
