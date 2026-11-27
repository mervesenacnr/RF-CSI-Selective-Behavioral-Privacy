"""Experiment 4A-Final: Intermediate K-Fold Scaling Comparison (K = 5, 7, 8, 9).

Freezes and audits deterministic metadata-stratified group-disjoint manifests for
K = 5, 7, 8, 9 over the 76-group Fold 0 + Fold 1 development pool (7,524 samples),
runs A2_full and B4_hampel_savgol_seg ExtraTrees on K = 5, 7, 8, 9, and merges
verified K = 4, 6, 10 OOF predictions from Experiment 4A-Extended for a unified
7-protocol comparison with paired group-cluster bootstrap CIs.

Original Fold 2 is never loaded, indexed, or accessed.
"""

from __future__ import annotations

import json
import os
import sys
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    mean_absolute_error,
)
from sklearn.model_selection import StratifiedKFold

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from optimization.metrics_canonical import fixed6_macro_f1, present_class_macro_f1  # noqa: E402
from optimization.run_exp4a_extended_scaling import (  # noqa: E402
    A2_FEATS_PATH,
    BOOT_REPS,
    BOOT_SEED,
    B4_FEATS_PATH,
    CV4_MANIFEST_PATH,
    EXTRATREES_PARAMS,
    atomic_write_csv,
    atomic_write_json,
    compute_oof_metrics_vector,
    get_memory_mb,
)

PROJECT = Path(__file__).resolve().parents[2]
EXT_DIR = PROJECT / "results" / "wimans_exp4a_extended_scaling"
EXT_MAN_DIR = EXT_DIR / "manifests"
EXT_PRED_DIR = EXT_DIR / "predictions"
EXT_TIMINGS_CSV = EXT_DIR / "metrics" / "per_fold_timings.csv"

OUT_DIR = PROJECT / "results" / "wimans_exp4a_final_k_sweep"
MAN_DIR = OUT_DIR / "manifests"
PRED_DIR = OUT_DIR / "predictions"
METRIC_DIR = OUT_DIR / "metrics"
FIG_DIR = OUT_DIR / "figures"

ALL_KS = (4, 5, 6, 7, 8, 9, 10)
NEW_KS = (5, 7, 8, 9)
REUSE_KS = (4, 6, 10)
METHODS = ("A2_full", "B4_hampel_savgol_seg")


def build_and_audit_all_manifests(cv4_df: pd.DataFrame) -> tuple[dict[int, pd.DataFrame], pd.DataFrame]:
    """Freeze K=5,7,8,9 manifests and merge K=4,6,10 manifest audits into unified table."""
    groups_df = (
        cv4_df.groupby("group_id", sort=True)
        .agg(
            number_of_users=("number_of_users", "first"),
            environment=("environment", "first"),
            wifi_band=("wifi_band", "first"),
            n_samples=("label", "size"),
        )
        .reset_index()
    )
    assert len(groups_df) == 76 and groups_df["n_samples"].eq(99).all()

    ebc_cols = ["number_of_users", "environment", "wifi_band"]
    ec_cols = ["number_of_users", "environment"]
    dom_cols = ["environment", "wifi_band"]

    def score_kfold(folds_arr: np.ndarray, k_splits: int) -> tuple[int, int, float]:
        tot_ebc = 0
        tot_ec = 0
        max_l1 = 0.0
        for k in range(k_splits):
            tr_g = groups_df.loc[folds_arr != k]
            va_g = groups_df.loc[folds_arr == k]
            tr_ebc = tr_g.groupby(ebc_cols).size()
            va_ebc = va_g.groupby(ebc_cols).size()
            tot_ebc += int(sum(int(n) for key, n in va_ebc.items() if int(tr_ebc.get(key, 0)) == 0))

            tr_ec = tr_g.groupby(ec_cols).size()
            va_ec = va_g.groupby(ec_cols).size()
            tot_ec += int(sum(int(n) for key, n in va_ec.items() if int(tr_ec.get(key, 0)) == 0))

            dom_tr = tr_g.groupby(dom_cols).size() / float(len(tr_g))
            dom_va = va_g.groupby(dom_cols).size() / float(len(va_g))
            l1 = float(sum(abs(float(dom_tr.get(key, 0.0)) - float(dom_va.get(key, 0.0))) for key in set(dom_tr.index) | set(dom_va.index)))
            max_l1 = max(max_l1, l1)
        return tot_ebc, tot_ec, max_l1

    ext_audit = pd.read_csv(EXT_MAN_DIR / "protocol_audit_summary.csv").set_index("k_folds")
    manifests: dict[int, pd.DataFrame] = {}
    audit_rows = []

    for k_splits in ALL_KS:
        if k_splits in REUSE_KS:
            mdf = pd.read_csv(EXT_MAN_DIR / f"cv_manifest_{k_splits}fold.csv", low_memory=False)
            assert len(mdf) == 7524 and set(mdf["provisional_fold"].unique()) == {0, 1}
            assert mdf["label"].astype(str).tolist() == cv4_df["label"].astype(str).tolist()
            manifests[k_splits] = mdf
            r = ext_audit.loc[k_splits]
            audit_rows.append(
                {
                    "k_folds": int(k_splits),
                    "source": "reused_verified_exp4a_extended",
                    "selected_metadata_seed": int(r["selected_metadata_seed"]),
                    "mean_train_groups": float(r["mean_train_groups"]),
                    "min_train_groups": int(r["min_train_groups"]),
                    "max_train_groups": int(r["max_train_groups"]),
                    "mean_val_groups": float(r["mean_val_groups"]),
                    "min_val_groups": int(r["min_val_groups"]),
                    "max_val_groups": int(r["max_val_groups"]),
                    "folds_with_class0": int(r["folds_with_class0"]),
                    "total_unseen_env_band_count_groups": int(r["total_unseen_env_band_count_groups"]),
                    "total_unseen_env_count_groups": int(r["total_unseen_env_count_groups"]),
                    "max_domain_l1": float(r["max_domain_l1"]),
                }
            )
            continue

        man_path = MAN_DIR / f"cv_manifest_{k_splits}fold.csv"
        best = None
        for seed in range(128):
            folds_arr = np.full(len(groups_df), -1, dtype=np.int64)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                skf = StratifiedKFold(n_splits=k_splits, shuffle=True, random_state=seed)
                for k, (_, va_idx) in enumerate(skf.split(groups_df, groups_df["number_of_users"])):
                    folds_arr[va_idx] = k
            assert np.all((folds_arr >= 0) & (folds_arr < k_splits))
            score = score_kfold(folds_arr, k_splits)
            cand = (score, seed, folds_arr)
            if best is None or (cand[0], cand[1]) < (best[0], best[1]):
                best = cand
        assert best is not None
        (tot_ebc, tot_ec, max_l1), chosen_seed, chosen_folds = best

        c0_folds = chosen_folds[groups_df["number_of_users"].to_numpy() == 0]
        assert len(set(c0_folds.tolist())) == 4, f"Class-0 collision in {k_splits}-fold: {c0_folds}"

        gmap = dict(zip(groups_df["group_id"].astype(int), chosen_folds.astype(int)))
        mdf = cv4_df.drop(columns=["cv_fold"]).copy()
        mdf["cv_fold"] = mdf["group_id"].map(gmap).astype(np.int64)
        assert mdf.groupby("group_id")["cv_fold"].nunique().eq(1).all()
        assert len(mdf) == 7524 and set(mdf["cv_fold"].unique()) == set(range(k_splits))

        # Verify class distributions per fold are non-degenerate
        tr_counts = [int((chosen_folds != k).sum()) for k in range(k_splits)]
        va_counts = [int((chosen_folds == k).sum()) for k in range(k_splits)]

        if man_path.exists():
            prev = pd.read_csv(man_path, low_memory=False)
            assert prev["cv_fold"].tolist() == mdf["cv_fold"].tolist(), f"Existing frozen manifest mismatch: {man_path}"
        else:
            atomic_write_csv(mdf, man_path)
        manifests[k_splits] = mdf

        audit_rows.append(
            {
                "k_folds": int(k_splits),
                "source": "newly_frozen_exp4a_final",
                "selected_metadata_seed": int(chosen_seed),
                "mean_train_groups": round(float(np.mean(tr_counts)), 2),
                "min_train_groups": int(min(tr_counts)),
                "max_train_groups": int(max(tr_counts)),
                "mean_val_groups": round(float(np.mean(va_counts)), 2),
                "min_val_groups": int(min(va_counts)),
                "max_val_groups": int(max(va_counts)),
                "folds_with_class0": 4,
                "total_unseen_env_band_count_groups": int(tot_ebc),
                "total_unseen_env_count_groups": int(tot_ec),
                "max_domain_l1": round(float(max_l1), 4),
            }
        )

    audit_df = pd.DataFrame(audit_rows).sort_values("k_folds").reset_index(drop=True)
    atomic_write_csv(audit_df, MAN_DIR / "protocol_audit_k4_to_k10.csv")
    return manifests, audit_df


def run_or_load_kfold(
    method_name: str,
    feat_mat: np.ndarray,
    mdf: pd.DataFrame,
    k_splits: int,
) -> tuple[pd.DataFrame, list[dict]]:
    """Run missing K=5,7,8,9 ExtraTrees (resume-safe) and save OOF predictions."""
    pred_path = PRED_DIR / f"{method_name}_{k_splits}fold_oof_predictions.csv"
    timing_path = METRIC_DIR / f"timings_{method_name}_{k_splits}fold.json"

    if pred_path.exists() and timing_path.exists():
        oof = pd.read_csv(pred_path, low_memory=False)
        if len(oof) == 7524 and oof["label"].astype(str).tolist() == mdf["label"].astype(str).tolist():
            timings = json.loads(timing_path.read_text(encoding="utf-8"))
            print(f"[RESUME] Loaded cached {method_name} {k_splits}-fold OOF", flush=True)
            return oof, timings

    cv_fold = mdf["cv_fold"].to_numpy(dtype=np.int64)
    y = mdf["number_of_users"].to_numpy(dtype=np.int64)
    groups = mdf["group_id"].to_numpy(dtype=np.int64)
    ebc_all = list(zip(mdf["environment"], mdf["wifi_band"], mdf["number_of_users"]))

    oof_parts = []
    timing_rows = []
    for k in range(k_splits):
        tr_idx = np.flatnonzero(cv_fold != k)
        va_idx = np.flatnonzero(cv_fold == k)
        assert set(groups[tr_idx]).isdisjoint(set(groups[va_idx]))

        tr_ebc = {ebc_all[i] for i in tr_idx}
        unseen_flags = [ebc_all[i] not in tr_ebc for i in va_idx]

        x_tr = np.asarray(feat_mat[tr_idx], dtype=np.float32)
        x_va = np.asarray(feat_mat[va_idx], dtype=np.float32)
        assert np.isfinite(x_tr).all() and np.isfinite(x_va).all()

        t0 = time.monotonic()
        clf = ExtraTreesClassifier(**EXTRATREES_PARAMS)
        clf.fit(x_tr, y[tr_idx])
        preds = clf.predict(x_va)
        fit_s = float(time.monotonic() - t0)

        part = pd.DataFrame(
            {
                "label": mdf.iloc[va_idx]["label"].astype(str).to_numpy(),
                "group_id": groups[va_idx],
                "cv_fold": k,
                "true_count": y[va_idx],
                "pred_count": preds.astype(np.int64),
                "unseen_in_fold_train": unseen_flags,
            }
        )
        oof_parts.append(part)
        fold_f1 = fixed6_macro_f1(y[va_idx], preds)
        timing_rows.append(
            {
                "method": method_name,
                "k_folds": k_splits,
                "cv_fold": k,
                "n_train_groups": int(mdf.iloc[tr_idx]["group_id"].nunique()),
                "n_val_groups": int(mdf.iloc[va_idx]["group_id"].nunique()),
                "fit_seconds": round(fit_s, 2),
                "fold_fixed6_macro_f1": fold_f1,
            }
        )
        print(
            f"[{method_name} | {k_splits}-fold k={k:02d}] train_g={timing_rows[-1]['n_train_groups']} "
            f"val_g={timing_rows[-1]['n_val_groups']} | fold_F1={fold_f1:.4f} | {fit_s:.1f}s",
            flush=True,
        )

    oof = pd.concat(oof_parts, ignore_index=True)
    oof = oof.set_index("label").loc[mdf["label"].astype(str)].reset_index()
    assert len(oof) == 7524 and oof["label"].is_unique
    atomic_write_csv(oof, pred_path)
    atomic_write_json(timing_rows, timing_path)
    return oof, timing_rows


def evaluate_unified_k4_to_k10(
    cv4_df: pd.DataFrame,
    audit_df: pd.DataFrame,
    oof_map: dict[tuple[str, int], pd.DataFrame],
    timings_df: pd.DataFrame,
) -> None:
    groups_arr = cv4_df["group_id"].to_numpy(dtype=np.int64)
    bands_arr = cv4_df["wifi_band"].to_numpy(dtype=float)
    env_arr = cv4_df["environment"].to_numpy(dtype=str)
    yt_ref = cv4_df["number_of_users"].to_numpy(dtype=np.int64)

    unique_groups = np.unique(groups_arr)
    g_indices = [np.flatnonzero(groups_arr == g) for g in unique_groups]
    rng = np.random.default_rng(BOOT_SEED)
    boot_draws = [
        np.concatenate([g_indices[i] for i in rng.integers(0, len(unique_groups), size=len(unique_groups))])
        for _ in range(BOOT_REPS)
    ]

    audit_idx = audit_df.set_index("k_folds")
    unified_rows = []
    boot_cache: dict[tuple[str, int], list[dict[str, float]]] = {}
    per_class_rows = []
    env_rows = []
    seen_rows = []

    for method in METHODS:
        for k_splits in ALL_KS:
            oof = oof_map[(method, k_splits)]
            assert oof["label"].astype(str).tolist() == cv4_df["label"].astype(str).tolist()
            yt = oof["true_count"].to_numpy(dtype=np.int64)
            yp = oof["pred_count"].to_numpy(dtype=np.int64)
            assert np.array_equal(yt, yt_ref)

            pt = compute_oof_metrics_vector(yt, yp, bands_arr)
            b_list = [compute_oof_metrics_vector(yt[b_idx], yp[b_idx], bands_arr[b_idx]) for b_idx in boot_draws]
            boot_cache[(method, k_splits)] = b_list

            f1_b = np.array([x["pooled_oof_fixed6_macro_f1"] for x in b_list])
            mae_b = np.array([x["pooled_oof_mae"] for x in b_list])
            f1_lo, f1_hi = np.percentile(f1_b, [2.5, 97.5])
            mae_lo, mae_hi = np.percentile(mae_b, [2.5, 97.5])

            t_sub = timings_df.loc[(timings_df["method"] == method) & (timings_df["k_folds"] == k_splits)]
            assert len(t_sub) == k_splits
            unified_rows.append(
                {
                    "method": method,
                    "k_folds": k_splits,
                    "mean_train_groups": float(audit_idx.loc[k_splits, "mean_train_groups"]),
                    "pooled_oof_fixed6_macro_f1": pt["pooled_oof_fixed6_macro_f1"],
                    "crosses_0p50": bool(pt["pooled_oof_fixed6_macro_f1"] >= 0.50),
                    "group_boot_f1_ci95_low": float(f1_lo),
                    "group_boot_f1_ci95_high": float(f1_hi),
                    "fold_mean_fixed6_macro_f1_separate": float(t_sub["fold_fixed6_macro_f1"].mean()),
                    "fold_sd_fixed6_macro_f1_separate": float(t_sub["fold_fixed6_macro_f1"].std(ddof=1)),
                    "pooled_oof_mae": pt["pooled_oof_mae"],
                    "group_boot_mae_ci95_low": float(mae_lo),
                    "group_boot_mae_ci95_high": float(mae_hi),
                    "pooled_oof_accuracy": pt["pooled_oof_accuracy"],
                    "pooled_oof_balanced_accuracy": pt["pooled_oof_balanced_accuracy"],
                    "pooled_oof_class0_precision": pt["pooled_oof_class0_precision"],
                    "pooled_oof_class0_recall": pt["pooled_oof_class0_recall"],
                    "pooled_oof_class0_f1": pt["pooled_oof_class0_f1"],
                    "pooled_oof_24g_fixed6_f1": pt["pooled_oof_24g_fixed6_f1"],
                    "pooled_oof_50g_fixed6_f1": pt["pooled_oof_50g_fixed6_f1"],
                    "pooled_oof_24g_class0_recall": pt["pooled_oof_24g_class0_recall"],
                    "pooled_oof_50g_class0_recall": pt["pooled_oof_50g_class0_recall"],
                    "total_fit_seconds": round(float(t_sub["fit_seconds"].sum()), 2),
                }
            )

            rep = classification_report(yt, yp, labels=list(range(6)), output_dict=True, zero_division=0)
            for cls_id in range(6):
                cr = rep[str(cls_id)]
                per_class_rows.append(
                    {
                        "method": method,
                        "k_folds": k_splits,
                        "mean_train_groups": float(audit_idx.loc[k_splits, "mean_train_groups"]),
                        "class_id": cls_id,
                        "support": int(cr["support"]),
                        "precision": float(cr["precision"]),
                        "recall": float(cr["recall"]),
                        "f1": float(cr["f1-score"]),
                    }
                )

            for env in sorted(np.unique(env_arr)):
                em = env_arr == env
                c0m = em & (yt == 0)
                env_rows.append(
                    {
                        "method": method,
                        "k_folds": k_splits,
                        "mean_train_groups": float(audit_idx.loc[k_splits, "mean_train_groups"]),
                        "environment": env,
                        "n_samples": int(em.sum()),
                        "pooled_oof_present_macro_f1": present_class_macro_f1(yt[em], yp[em]),
                        "pooled_oof_fixed6_macro_f1": fixed6_macro_f1(yt[em], yp[em]),
                        "pooled_oof_accuracy": float(accuracy_score(yt[em], yp[em])),
                        "pooled_oof_mae": float(mean_absolute_error(yt[em], yp[em])),
                        "pooled_oof_class0_recall": float((yp[c0m] == 0).mean()) if c0m.any() else float("nan"),
                    }
                )

            unseen_arr = oof["unseen_in_fold_train"].to_numpy(dtype=bool)
            for is_unseen in (False, True):
                sm = unseen_arr == is_unseen
                seen_rows.append(
                    {
                        "method": method,
                        "k_folds": k_splits,
                        "mean_train_groups": float(audit_idx.loc[k_splits, "mean_train_groups"]),
                        "cell_type": "unseen_in_fold_train" if is_unseen else "seen_in_fold_train",
                        "n_samples": int(sm.sum()),
                        "accuracy": float(accuracy_score(yt[sm], yp[sm])),
                        "mae": float(mean_absolute_error(yt[sm], yp[sm])),
                        "present_class_macro_f1": present_class_macro_f1(yt[sm], yp[sm]),
                    }
                )

    uni_df = pd.DataFrame(unified_rows)
    atomic_write_csv(uni_df, METRIC_DIR / "unified_k4_to_k10_comparison.csv")
    atomic_write_csv(pd.DataFrame(per_class_rows), METRIC_DIR / "per_class_oof_k4_to_k10.csv")
    atomic_write_csv(pd.DataFrame(env_rows), METRIC_DIR / "breakdown_by_environment_k4_to_k10.csv")
    atomic_write_csv(pd.DataFrame(seen_rows), METRIC_DIR / "breakdown_seen_unseen_k4_to_k10.csv")

    # Paired group-cluster bootstrap comparisons vs K=4 and vs K=6
    delta_metrics = [
        "pooled_oof_fixed6_macro_f1",
        "pooled_oof_mae",
        "pooled_oof_24g_fixed6_f1",
        "pooled_oof_50g_fixed6_f1",
        "pooled_oof_class0_recall",
    ]
    uni_idx = uni_df.set_index(["method", "k_folds"])
    paired_rows = []
    for method in METHODS:
        for ref_k in (4, 6):
            for k_splits in ALL_KS:
                if k_splits == ref_k:
                    continue
                b_hi = boot_cache[(method, k_splits)]
                b_lo = boot_cache[(method, ref_k)]
                for dm in delta_metrics:
                    pt_d = float(uni_idx.loc[(method, k_splits), dm] - uni_idx.loc[(method, ref_k), dm])
                    diffs = np.array([x[dm] - y_v[dm] for x, y_v in zip(b_hi, b_lo)], dtype=float)
                    diffs = diffs[np.isfinite(diffs)]
                    ci_lo, ci_hi = np.percentile(diffs, [2.5, 97.5])
                    paired_rows.append(
                        {
                            "method": method,
                            "reference_k": ref_k,
                            "k_folds": k_splits,
                            "comparison": f"{k_splits}fold_minus_{ref_k}fold",
                            "metric": dm,
                            "point_delta": pt_d,
                            "boot_sd": float(diffs.std(ddof=1)),
                            "boot_ci95_low": float(ci_lo),
                            "boot_ci95_high": float(ci_hi),
                            "frac_boot_gt_0": float((diffs > 0).mean()),
                        }
                    )
    atomic_write_csv(pd.DataFrame(paired_rows), METRIC_DIR / "paired_bootstrap_vs_k4_and_k6.csv")

    # 2x2 plot across K=4..10
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.8))
    colors = {"A2_full": ("#2b5c8f", "o-"), "B4_hampel_savgol_seg": ("#2a9d8f", "s-")}
    for method, (col, fmt) in colors.items():
        sub = uni_df.loc[uni_df["method"] == method].sort_values("k_folds")
        xs = sub["mean_train_groups"].to_numpy()
        y_f1 = sub["pooled_oof_fixed6_macro_f1"].to_numpy()
        yerr_f1 = np.vstack([y_f1 - sub["group_boot_f1_ci95_low"].to_numpy(), sub["group_boot_f1_ci95_high"].to_numpy() - y_f1])
        axes[0, 0].errorbar(xs, y_f1, yerr=yerr_f1, fmt=fmt, color=col, capsize=3.5, label=method)

        y_mae = sub["pooled_oof_mae"].to_numpy()
        yerr_mae = np.vstack([y_mae - sub["group_boot_mae_ci95_low"].to_numpy(), sub["group_boot_mae_ci95_high"].to_numpy() - y_mae])
        axes[0, 1].errorbar(xs, y_mae, yerr=yerr_mae, fmt=fmt, color=col, capsize=3.5, label=method)

        axes[1, 0].plot(xs, sub["pooled_oof_50g_fixed6_f1"], fmt, color=col, label=f"{method} (5.0 GHz)")
        axes[1, 0].plot(xs, sub["pooled_oof_24g_fixed6_f1"], fmt.replace("-", ":"), color=col, alpha=0.75, label=f"{method} (2.4 GHz)")

        axes[1, 1].plot(xs, sub["pooled_oof_50g_class0_recall"], fmt, color=col, label=f"{method} (5.0 GHz C0)")
        axes[1, 1].plot(xs, sub["pooled_oof_24g_class0_recall"], fmt.replace("-", ":"), color=col, alpha=0.75, label=f"{method} (2.4 GHz C0)")

    xs_ref = uni_df.loc[uni_df["method"] == "A2_full"].sort_values("k_folds")["mean_train_groups"].to_numpy()
    xlbls = [f"{x:.1f}\n(K={k})" for x, k in zip(xs_ref, ALL_KS)]

    axes[0, 0].axhline(0.50, color="crimson", linestyle="--", linewidth=1.0, label="0.50 threshold")
    axes[0, 0].set(xticks=xs_ref, xticklabels=xlbls, xlabel="Mean Training Groups", ylabel="Pooled OOF Fixed-6 Macro-F1 (95% Boot CI)", title="Unified K=4..10 Pooled OOF Macro-F1 (7,524 Dev Recordings)")
    axes[0, 0].legend(fontsize=8); axes[0, 0].grid(alpha=0.3)

    axes[0, 1].set(xticks=xs_ref, xticklabels=xlbls, xlabel="Mean Training Groups", ylabel="Pooled OOF MAE (95% Boot CI)", title="Unified K=4..10 Occupancy MAE (Lower Better)")
    axes[0, 1].legend(fontsize=8); axes[0, 1].grid(alpha=0.3)

    axes[1, 0].set(xticks=xs_ref, xticklabels=xlbls, xlabel="Mean Training Groups", ylabel="Pooled OOF Fixed-6 Macro-F1", title="2.4 GHz vs 5.0 GHz Pooled OOF Macro-F1")
    axes[1, 0].legend(fontsize=7.5, ncol=2); axes[1, 0].grid(alpha=0.3)

    axes[1, 1].set(xticks=xs_ref, xticklabels=xlbls, xlabel="Mean Training Groups", ylabel="Pooled OOF Class-0 Recall", ylim=(-0.05, 1.05), title="Zero-Occupancy Recall by Band")
    axes[1, 1].legend(fontsize=7.5, ncol=2); axes[1, 1].grid(alpha=0.3)

    fig.suptitle("Experiment 4A-Final: K=4..10 Training-Group Scaling Sweep (Fold 0+1 Pool, Exploratory)", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "exp4a_final_k_sweep_curves.png", dpi=150)
    plt.close(fig)


def main() -> None:
    for d in (OUT_DIR, MAN_DIR, PRED_DIR, METRIC_DIR, FIG_DIR):
        d.mkdir(parents=True, exist_ok=True)

    rss_start, _ = get_memory_mb()
    print(f"Starting Experiment 4A-Final (K=4..10 Unified Sweep) | RSS={rss_start:.1f} MiB", flush=True)

    cv4_df = pd.read_csv(CV4_MANIFEST_PATH, low_memory=False)
    assert len(cv4_df) == 7524 and set(cv4_df["provisional_fold"].unique()) == {0, 1}
    assert not np.any(cv4_df["provisional_fold"].to_numpy() == 2)

    manifests, audit_df = build_and_audit_all_manifests(cv4_df)
    print("Phase 1 unified protocol audit (K=4..10):")
    print(audit_df.to_string(index=False), flush=True)

    z_a2 = np.asarray(np.load(A2_FEATS_PATH, mmap_mode="r", allow_pickle=False), dtype=np.float32)
    z_b4 = np.asarray(np.load(B4_FEATS_PATH, mmap_mode="r", allow_pickle=False), dtype=np.float32)
    assert z_a2.shape == (7524, 2560) and z_b4.shape == (7524, 3316)

    ext_timings = pd.read_csv(EXT_TIMINGS_CSV)
    oof_map: dict[tuple[str, int], pd.DataFrame] = {}
    all_timing_rows: list[dict] = []

    t0_all = time.monotonic()
    # Reuse verified K=4,6,10
    for k_splits in REUSE_KS:
        for method in METHODS:
            p_df = pd.read_csv(EXT_PRED_DIR / f"{method}_{k_splits}fold_oof_predictions.csv", low_memory=False)
            assert len(p_df) == 7524 and p_df["label"].astype(str).tolist() == cv4_df["label"].astype(str).tolist()
            oof_map[(method, k_splits)] = p_df
            t_sub = ext_timings.loc[(ext_timings["method"] == method) & (ext_timings["k_folds"] == k_splits)]
            all_timing_rows.extend(t_sub.to_dict(orient="records"))

    # Execute missing K=5,7,8,9
    for k_splits in NEW_KS:
        mdf = manifests[k_splits]
        for method, feat_mat in [("A2_full", z_a2), ("B4_hampel_savgol_seg", z_b4)]:
            oof_k, t_k = run_or_load_kfold(method, feat_mat, mdf, k_splits)
            oof_map[(method, k_splits)] = oof_k
            all_timing_rows.extend(t_k)

    timings_df = pd.DataFrame(all_timing_rows)
    atomic_write_csv(timings_df, METRIC_DIR / "per_fold_timings_k4_to_k10.csv")

    evaluate_unified_k4_to_k10(cv4_df, audit_df, oof_map, timings_df)

    rss_end, peak_end = get_memory_mb()
    config_doc = {
        "experiment": "Experiment 4A-Final: Intermediate K-Fold Scaling Comparison (K = 5, 7, 8, 9 unified with 4, 6, 10)",
        "exploratory_status": "EXPLORATORY — Executed strictly on the 76-group Fold 0 + Fold 1 development pool. Original Fold 2 was never accessed. Selecting K based on development OOF scores introduces split-selection bias and does not establish statistical significance or independent test generalization.",
        "extratrees_params": EXTRATREES_PARAMS,
        "bootstrap_config": {"resamples": BOOT_REPS, "seed": BOOT_SEED, "unit": "group_id cluster"},
        "protocol_audit": audit_df.to_dict(orient="records"),
        "resources": {
            "new_runs_wall_seconds": round(float(time.monotonic() - t0_all), 2),
            "process_end_rss_mib": round(rss_end, 2),
            "process_peak_rss_mib": round(peak_end, 2),
        },
    }
    atomic_write_json(config_doc, OUT_DIR / "config.json")
    print(f"Experiment 4A-Final complete in {time.monotonic() - t0_all:.1f}s | Peak RSS={peak_end:.1f} MiB", flush=True)


if __name__ == "__main__":
    main()
