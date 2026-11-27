"""Experiment 4A-Extended: Maximum Training-Group Scaling Under Group-Disjoint CV.

Audits 4-, 6-, 10-, and 19-fold deterministic group-disjoint CV protocols over the
76-group Fold 0 + Fold 1 development pool (7,524 samples), and executes identical
A2_full and B4_hampel_savgol_seg ExtraTrees evaluations across 4-, 6-, and 10-fold CV
with canonical pooled out-of-fold (OOF) metrics and paired group-cluster bootstrap CIs.

Original Fold 2 (38 groups) is strictly excluded from all data loading and modeling.
"""

from __future__ import annotations

import ctypes
import json
import os
import sys
import time
import warnings
from ctypes import wintypes
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    mean_absolute_error,
)
from sklearn.model_selection import StratifiedKFold

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from optimization.metrics_canonical import fixed6_macro_f1, present_class_macro_f1  # noqa: E402

PROJECT = Path(__file__).resolve().parents[2]
CV4_MANIFEST_PATH = PROJECT / "results" / "wimans_grouped_cv_27nov" / "cv_manifest_fold01_4fold.csv"
A2_FEATS_PATH = PROJECT / "results" / "wimans_aa_ablation_27nov" / "features" / "a2_aa256_enhanced.npy"
B4_FEATS_PATH = PROJECT / "results" / "wimans_exp3b_indicon_ablation_27nov" / "features" / "b4_hampel_savgol_seg.npy"

EXP3B_PRED_DIR = PROJECT / "results" / "wimans_exp3b_indicon_ablation_27nov" / "predictions"
EXP3B_PF_CSV = PROJECT / "results" / "wimans_exp3b_indicon_ablation_27nov" / "metrics" / "per_fold_results.csv"

OUT_DIR = PROJECT / "results" / "wimans_exp4a_extended_scaling"
MAN_DIR = OUT_DIR / "manifests"
PRED_DIR = OUT_DIR / "predictions"
METRIC_DIR = OUT_DIR / "metrics"
FIG_DIR = OUT_DIR / "figures"

EXTRATREES_PARAMS = {
    "n_estimators": 180,
    "max_features": 0.25,
    "min_samples_leaf": 2,
    "random_state": 42,
    "n_jobs": 4,
    "class_weight": "balanced_subsample",
}

BOOT_REPS = 1000
BOOT_SEED = 20261127


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def get_memory_mb() -> tuple[float, float]:
    try:
        kernel32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        counters = _PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        handle = kernel32.GetCurrentProcess()
        ok = psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb)
        if not ok:
            return float("nan"), float("nan")
        return counters.WorkingSetSize / (1024.0 ** 2), counters.PeakWorkingSetSize / (1024.0 ** 2)
    except Exception:
        return float("nan"), float("nan")


def atomic_write_json(obj: object, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_csv(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def build_and_audit_manifests(cv4_df: pd.DataFrame) -> tuple[dict[int, pd.DataFrame], pd.DataFrame]:
    """Construct deterministic metadata-stratified K-fold manifests (K=4,6,10,19) and audit coverage."""
    groups_df = (
        cv4_df.groupby("group_id", sort=True)
        .agg(
            number_of_users=("number_of_users", "first"),
            environment=("environment", "first"),
            wifi_band=("wifi_band", "first"),
            cv4_fold=("cv_fold", "first"),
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

    manifests: dict[int, pd.DataFrame] = {4: cv4_df.copy()}
    atomic_write_csv(cv4_df, MAN_DIR / "cv_manifest_4fold.csv")

    audit_rows = []
    # Record 4-fold first, then build 6, 10, 19
    for k_splits in (4, 6, 10, 19):
        if k_splits == 4:
            chosen_folds = groups_df["cv4_fold"].to_numpy(dtype=np.int64)
            chosen_seed = 179
            tot_ebc, tot_ec, max_l1 = score_kfold(chosen_folds, 4)
        else:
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

            gmap = dict(zip(groups_df["group_id"].astype(int), chosen_folds.astype(int)))
            mdf = cv4_df.drop(columns=["cv_fold"]).copy()
            mdf["cv_fold"] = mdf["group_id"].map(gmap).astype(np.int64)
            assert mdf.groupby("group_id")["cv_fold"].nunique().eq(1).all()
            assert len(mdf) == 7524 and set(mdf["cv_fold"].unique()) == set(range(k_splits))
            manifests[k_splits] = mdf
            atomic_write_csv(mdf, MAN_DIR / f"cv_manifest_{k_splits}fold.csv")

        # Audit coverage
        c0_folds = chosen_folds[groups_df["number_of_users"].to_numpy() == 0]
        assert len(set(c0_folds.tolist())) == 4, f"Class-0 groups collided in {k_splits}-fold: {c0_folds}"
        tr_counts = [int((chosen_folds != k).sum()) for k in range(k_splits)]
        va_counts = [int((chosen_folds == k).sum()) for k in range(k_splits)]

        # Estimated fit seconds based on ~38s (A2) + ~48s (B4) at 57 groups scaled linearly with train size
        scale = float(np.mean(tr_counts)) / 57.0
        est_minutes = (k_splits * (38.3 + 48.1) * scale) / 60.0 if k_splits > 4 else 0.0

        audit_rows.append(
            {
                "k_folds": k_splits,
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
                "estimated_runtime_minutes_a2_plus_b4": round(est_minutes, 1),
                "executed_in_phase2": k_splits in (4, 6, 10),
            }
        )

    audit_df = pd.DataFrame(audit_rows)
    atomic_write_csv(audit_df, MAN_DIR / "protocol_audit_summary.csv")
    return manifests, audit_df


def run_kfold_extratrees(
    method_name: str,
    feat_mat: np.ndarray,
    mdf: pd.DataFrame,
    k_splits: int,
) -> tuple[pd.DataFrame, list[dict]]:
    """Run K-fold group-disjoint ExtraTrees and return exact 7,524-row OOF DataFrame."""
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
        timing_rows.append(
            {
                "method": method_name,
                "k_folds": k_splits,
                "cv_fold": k,
                "n_train_groups": int(mdf.iloc[tr_idx]["group_id"].nunique()),
                "n_val_groups": int(mdf.iloc[va_idx]["group_id"].nunique()),
                "fit_seconds": round(fit_s, 2),
                "fold_fixed6_macro_f1": fixed6_macro_f1(y[va_idx], preds),
            }
        )
        print(
            f"[{method_name} | {k_splits}-fold k={k:02d}] train_g={timing_rows[-1]['n_train_groups']} "
            f"val_g={timing_rows[-1]['n_val_groups']} | fold_F1={timing_rows[-1]['fold_fixed6_macro_f1']:.4f} | {fit_s:.1f}s",
            flush=True,
        )

    oof = pd.concat(oof_parts, ignore_index=True)
    # Align back to original cv4_df label order and assert 1-to-1 coverage
    oof = oof.set_index("label").loc[mdf["label"].astype(str)].reset_index()
    assert len(oof) == 7524 and oof["label"].is_unique
    atomic_write_csv(oof, PRED_DIR / f"{method_name}_{k_splits}fold_oof_predictions.csv")
    return oof, timing_rows


def load_4fold_oof(
    method_name: str,
    src_prefix: str,
    cv4_df: pd.DataFrame,
    exp3b_pf: pd.DataFrame,
    exp3b_variant: str,
) -> tuple[pd.DataFrame, list[dict]]:
    cv_fold = cv4_df["cv_fold"].to_numpy(dtype=np.int64)
    ebc_all = list(zip(cv4_df["environment"], cv4_df["wifi_band"], cv4_df["number_of_users"]))
    parts = []
    timing_rows = []
    pf_sub = exp3b_pf.loc[exp3b_pf["variant"] == exp3b_variant].set_index("cv_fold")

    for k in range(4):
        tr_idx = np.flatnonzero(cv_fold != k)
        va_idx = np.flatnonzero(cv_fold == k)
        tr_ebc = {ebc_all[i] for i in tr_idx}
        unseen_flags = [ebc_all[i] not in tr_ebc for i in va_idx]

        p_df = pd.read_csv(EXP3B_PRED_DIR / f"{src_prefix}_fold{k}_val_predictions.csv")
        assert p_df["label"].astype(str).tolist() == cv4_df.iloc[va_idx]["label"].astype(str).tolist()
        p_df["cv_fold"] = k
        p_df["unseen_in_fold_train"] = unseen_flags
        parts.append(p_df[["label", "group_id", "cv_fold", "true_count", "pred_count", "unseen_in_fold_train"]])

        timing_rows.append(
            {
                "method": method_name,
                "k_folds": 4,
                "cv_fold": k,
                "n_train_groups": 57,
                "n_val_groups": 19,
                "fit_seconds": round(float(pf_sub.loc[k, "fit_seconds"]), 2),
                "fold_fixed6_macro_f1": float(pf_sub.loc[k, "val_macro_f1"]),
            }
        )

    oof = pd.concat(parts, ignore_index=True)
    oof = oof.set_index("label").loc[cv4_df["label"].astype(str)].reset_index()
    assert len(oof) == 7524
    atomic_write_csv(oof, PRED_DIR / f"{method_name}_4fold_oof_predictions.csv")
    return oof, timing_rows


def compute_oof_metrics_vector(
    yt: np.ndarray,
    yp: np.ndarray,
    bands: np.ndarray,
) -> dict[str, float]:
    b24 = bands == 2.4
    b50 = bands == 5.0
    c0 = yt == 0
    c0_24 = c0 & b24
    c0_50 = c0 & b50
    c0_prec = float((yt[yp == 0] == 0).mean()) if (yp == 0).any() else 0.0
    c0_rec = float((yp[c0] == 0).mean()) if c0.any() else float("nan")
    c0_f1 = (2 * c0_prec * c0_rec / (c0_prec + c0_rec)) if (c0_prec + c0_rec) > 0 else 0.0
    return {
        "pooled_oof_fixed6_macro_f1": fixed6_macro_f1(yt, yp),
        "pooled_oof_mae": float(mean_absolute_error(yt, yp)),
        "pooled_oof_accuracy": float(accuracy_score(yt, yp)),
        "pooled_oof_balanced_accuracy": float(balanced_accuracy_score(yt, yp)),
        "pooled_oof_class0_precision": c0_prec,
        "pooled_oof_class0_recall": c0_rec,
        "pooled_oof_class0_f1": c0_f1,
        "pooled_oof_24g_fixed6_f1": fixed6_macro_f1(yt[b24], yp[b24]),
        "pooled_oof_50g_fixed6_f1": fixed6_macro_f1(yt[b50], yp[b50]),
        "pooled_oof_24g_class0_recall": float((yp[c0_24] == 0).mean()) if c0_24.any() else float("nan"),
        "pooled_oof_50g_class0_recall": float((yp[c0_50] == 0).mean()) if c0_50.any() else float("nan"),
    }


def evaluate_all_protocols(
    cv4_df: pd.DataFrame,
    audit_df: pd.DataFrame,
    oof_map: dict[tuple[str, int], pd.DataFrame],
    timing_rows: list[dict],
) -> None:
    timings_df = pd.DataFrame(timing_rows)
    atomic_write_csv(timings_df, METRIC_DIR / "per_fold_timings.csv")

    groups_arr = cv4_df["group_id"].to_numpy(dtype=np.int64)
    bands_arr = cv4_df["wifi_band"].to_numpy(dtype=float)
    env_arr = cv4_df["environment"].to_numpy(dtype=str)
    yt_ref = cv4_df["number_of_users"].to_numpy(dtype=np.int64)

    unique_groups = np.unique(groups_arr)
    g_indices = [np.flatnonzero(groups_arr == g) for g in unique_groups]
    rng = np.random.default_rng(BOOT_SEED)
    boot_draws = [np.concatenate([g_indices[i] for i in rng.integers(0, len(unique_groups), size=len(unique_groups))]) for _ in range(BOOT_REPS)]

    audit_idx = audit_df.set_index("k_folds")

    proto_rows = []
    boot_cache: dict[tuple[str, int], list[dict[str, float]]] = {}
    per_class_rows = []
    env_rows = []
    seen_rows = []

    for method in ("A2_full", "B4_hampel_savgol_seg"):
        for k_splits in (4, 6, 10):
            oof = oof_map[(method, k_splits)]
            assert oof["label"].astype(str).tolist() == cv4_df["label"].astype(str).tolist()
            yt = oof["true_count"].to_numpy(dtype=np.int64)
            yp = oof["pred_count"].to_numpy(dtype=np.int64)
            assert np.array_equal(yt, yt_ref)

            pt = compute_oof_metrics_vector(yt, yp, bands_arr)
            # Group-cluster bootstrap
            b_list = []
            for b_idx in boot_draws:
                yt_b = yt[b_idx]
                yp_b = yp[b_idx]
                bd_b = bands_arr[b_idx]
                b_list.append(compute_oof_metrics_vector(yt_b, yp_b, bd_b))
            boot_cache[(method, k_splits)] = b_list

            f1_b = np.array([x["pooled_oof_fixed6_macro_f1"] for x in b_list])
            mae_b = np.array([x["pooled_oof_mae"] for x in b_list])
            f1_lo, f1_hi = np.percentile(f1_b, [2.5, 97.5])
            mae_lo, mae_hi = np.percentile(mae_b, [2.5, 97.5])

            t_sub = timings_df.loc[(timings_df["method"] == method) & (timings_df["k_folds"] == k_splits)]
            proto_rows.append(
                {
                    "method": method,
                    "k_folds": k_splits,
                    "mean_train_groups": float(audit_idx.loc[k_splits, "mean_train_groups"]),
                    **pt,
                    "group_boot_f1_ci95_low": float(f1_lo),
                    "group_boot_f1_ci95_high": float(f1_hi),
                    "group_boot_mae_ci95_low": float(mae_lo),
                    "group_boot_mae_ci95_high": float(mae_hi),
                    "fold_mean_fixed6_macro_f1_separate": float(t_sub["fold_fixed6_macro_f1"].mean()),
                    "fold_sd_fixed6_macro_f1_separate": float(t_sub["fold_fixed6_macro_f1"].std(ddof=1)),
                    "total_fit_seconds": round(float(t_sub["fit_seconds"].sum()), 2),
                }
            )

            # Per-class OOF summary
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

            # Environment breakdown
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

            # Seen vs Unseen cells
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

    proto_df = pd.DataFrame(proto_rows)
    atomic_write_csv(proto_df, METRIC_DIR / "oof_protocol_comparison.csv")
    atomic_write_csv(pd.DataFrame(per_class_rows), METRIC_DIR / "per_class_oof_summary.csv")
    atomic_write_csv(pd.DataFrame(env_rows), METRIC_DIR / "breakdown_by_environment_oof.csv")
    atomic_write_csv(pd.DataFrame(seen_rows), METRIC_DIR / "breakdown_seen_unseen_oof.csv")

    # Paired group-cluster bootstrap deltas across protocols
    delta_metrics = [
        "pooled_oof_fixed6_macro_f1",
        "pooled_oof_mae",
        "pooled_oof_24g_fixed6_f1",
        "pooled_oof_50g_fixed6_f1",
        "pooled_oof_class0_recall",
    ]
    proto_idx = proto_df.set_index(["method", "k_folds"])
    paired_rows = []
    for method in ("A2_full", "B4_hampel_savgol_seg"):
        for k_hi, k_lo, label in [(6, 4, "6fold_minus_4fold"), (10, 4, "10fold_minus_4fold"), (10, 6, "10fold_minus_6fold")]:
            b_hi = boot_cache[(method, k_hi)]
            b_lo = boot_cache[(method, k_lo)]
            for dm in delta_metrics:
                pt_d = float(proto_idx.loc[(method, k_hi), dm] - proto_idx.loc[(method, k_lo), dm])
                diffs = np.array([x[dm] - y_v[dm] for x, y_v in zip(b_hi, b_lo)], dtype=float)
                diffs = diffs[np.isfinite(diffs)]
                ci_lo, ci_hi = np.percentile(diffs, [2.5, 97.5])
                paired_rows.append(
                    {
                        "method": method,
                        "comparison": label,
                        "metric": dm,
                        "point_delta": pt_d,
                        "boot_sd": float(diffs.std(ddof=1)),
                        "boot_ci95_low": float(ci_lo),
                        "boot_ci95_high": float(ci_hi),
                        "frac_boot_gt_0": float((diffs > 0).mean()),
                    }
                )
    atomic_write_csv(pd.DataFrame(paired_rows), METRIC_DIR / "paired_group_bootstrap_deltas.csv")

    # Per-group summary across protocols
    grp_base = (
        cv4_df.groupby("group_id", as_index=False)
        .agg(environment=("environment", "first"), wifi_band=("wifi_band", "first"), number_of_users=("number_of_users", "first"))
    )
    for method in ("A2_full", "B4_hampel_savgol_seg"):
        for k_splits in (4, 6, 10):
            oof = oof_map[(method, k_splits)]
            g_stat = (
                oof.assign(correct=(oof["true_count"] == oof["pred_count"]).astype(float), abs_err=np.abs(oof["true_count"] - oof["pred_count"]))
                .groupby("group_id", as_index=False)
                .agg(**{f"{method}_{k_splits}f_acc": ("correct", "mean"), f"{method}_{k_splits}f_mae": ("abs_err", "mean")})
            )
            grp_base = grp_base.merge(g_stat, on="group_id")
    atomic_write_csv(grp_base, METRIC_DIR / "per_group_oof_summary.csv")

    # 2x2 Scaling Plot
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.8))
    xs = [57.0, 63.33, 68.4]
    colors = {"A2_full": ("#2b5c8f", "o-"), "B4_hampel_savgol_seg": ("#2a9d8f", "s-")}
    for method, (col, fmt) in colors.items():
        sub = proto_df.loc[proto_df["method"] == method].sort_values("k_folds")
        y_f1 = sub["pooled_oof_fixed6_macro_f1"].to_numpy()
        yerr_f1 = np.vstack([y_f1 - sub["group_boot_f1_ci95_low"].to_numpy(), sub["group_boot_f1_ci95_high"].to_numpy() - y_f1])
        axes[0, 0].errorbar(xs, y_f1, yerr=yerr_f1, fmt=fmt, color=col, capsize=4, label=method)

        y_mae = sub["pooled_oof_mae"].to_numpy()
        yerr_mae = np.vstack([y_mae - sub["group_boot_mae_ci95_low"].to_numpy(), sub["group_boot_mae_ci95_high"].to_numpy() - y_mae])
        axes[0, 1].errorbar(xs, y_mae, yerr=yerr_mae, fmt=fmt, color=col, capsize=4, label=method)

        axes[1, 0].plot(xs, sub["pooled_oof_50g_fixed6_f1"], fmt, color=col, label=f"{method} (5.0 GHz)")
        axes[1, 0].plot(xs, sub["pooled_oof_24g_fixed6_f1"], fmt.replace("-", ":"), color=col, alpha=0.75, label=f"{method} (2.4 GHz)")

        axes[1, 1].plot(xs, sub["pooled_oof_50g_class0_recall"], fmt, color=col, label=f"{method} (5.0 GHz C0)")
        axes[1, 1].plot(xs, sub["pooled_oof_24g_class0_recall"], fmt.replace("-", ":"), color=col, alpha=0.75, label=f"{method} (2.4 GHz C0)")

    axes[0, 0].set(xticks=xs, xticklabels=["57.0\n(4-fold)", "63.3\n(6-fold)", "68.4\n(10-fold)"], xlabel="Mean Training Groups", ylabel="Pooled OOF Fixed-6 Macro-F1 (95% Group-Boot CI)", title="Pooled OOF Fixed-6 Macro-F1 (7,524 Dev Recordings)")
    axes[0, 0].legend(fontsize=8); axes[0, 0].grid(alpha=0.3)

    axes[0, 1].set(xticks=xs, xticklabels=["57.0\n(4-fold)", "63.3\n(6-fold)", "68.4\n(10-fold)"], xlabel="Mean Training Groups", ylabel="Pooled OOF MAE (95% Group-Boot CI)", title="Pooled OOF Occupancy MAE (Lower Better)")
    axes[0, 1].legend(fontsize=8); axes[0, 1].grid(alpha=0.3)

    axes[1, 0].set(xticks=xs, xticklabels=["57.0\n(4-fold)", "63.3\n(6-fold)", "68.4\n(10-fold)"], xlabel="Mean Training Groups", ylabel="Pooled OOF Fixed-6 Macro-F1", title="2.4 GHz vs 5.0 GHz Scaling")
    axes[1, 0].legend(fontsize=7.5, ncol=2); axes[1, 0].grid(alpha=0.3)

    axes[1, 1].set(xticks=xs, xticklabels=["57.0\n(4-fold)", "63.3\n(6-fold)", "68.4\n(10-fold)"], xlabel="Mean Training Groups", ylabel="Pooled OOF Class-0 Recall", ylim=(-0.05, 1.05), title="Zero-Occupancy Recall by Band")
    axes[1, 1].legend(fontsize=7.5, ncol=2); axes[1, 1].grid(alpha=0.3)

    fig.suptitle("Experiment 4A-Extended: Training-Group Scaling Beyond 57 Groups (Pooled OOF, Fold 0+1 Pool)", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "exp4a_scaling_oof_curves.png", dpi=150)
    plt.close(fig)


def main() -> None:
    for d in (OUT_DIR, MAN_DIR, PRED_DIR, METRIC_DIR, FIG_DIR):
        d.mkdir(parents=True, exist_ok=True)

    rss_start, _ = get_memory_mb()
    print(f"Starting Experiment 4A-Extended | RSS={rss_start:.1f} MiB", flush=True)

    cv4_df = pd.read_csv(CV4_MANIFEST_PATH, low_memory=False)
    assert len(cv4_df) == 7524
    assert set(cv4_df["provisional_fold"].unique()) == {0, 1}
    assert not np.any(cv4_df["provisional_fold"].to_numpy() == 2)

    manifests, audit_df = build_and_audit_manifests(cv4_df)
    print("Phase 1 manifest audit (4, 6, 10, 19-fold):")
    print(audit_df.to_string(index=False), flush=True)

    z_a2 = np.asarray(np.load(A2_FEATS_PATH, mmap_mode="r", allow_pickle=False), dtype=np.float32)
    z_b4 = np.asarray(np.load(B4_FEATS_PATH, mmap_mode="r", allow_pickle=False), dtype=np.float32)
    assert z_a2.shape == (7524, 2560) and z_b4.shape == (7524, 3316)

    exp3b_pf = pd.read_csv(EXP3B_PF_CSV)
    oof_map: dict[tuple[str, int], pd.DataFrame] = {}
    timing_rows: list[dict] = []

    t0_all = time.monotonic()
    # 4-fold canonical recalculation from locked Exp 3B OOF predictions
    for method, src_prefix, exp3b_var in [
        ("A2_full", "B0_a2_full", "B0_a2_full"),
        ("B4_hampel_savgol_seg", "B4_hampel_savgol_seg", "B4_hampel_savgol_seg"),
    ]:
        oof4, t4 = load_4fold_oof(method, src_prefix, cv4_df, exp3b_pf, exp3b_var)
        oof_map[(method, 4)] = oof4
        timing_rows.extend(t4)

    # 6-fold and 10-fold identical ExtraTrees runs
    for k_splits in (6, 10):
        mdf = manifests[k_splits]
        for method, feat_mat in [("A2_full", z_a2), ("B4_hampel_savgol_seg", z_b4)]:
            oof_k, tk = run_kfold_extratrees(method, feat_mat, mdf, k_splits)
            oof_map[(method, k_splits)] = oof_k
            timing_rows.extend(tk)

    evaluate_all_protocols(cv4_df, audit_df, oof_map, timing_rows)

    rss_end, peak_end = get_memory_mb()
    config_doc = {
        "experiment": "Experiment 4A-Extended: Maximum Training-Group Scaling Under Group-Disjoint CV",
        "exploratory_status": "EXPLORATORY — Executed strictly on the 76-group Fold 0 + Fold 1 development pool. Original Fold 2 was never accessed. Group-disjoint CV does not establish session/participant/day independence or statistical significance.",
        "extratrees_params": EXTRATREES_PARAMS,
        "bootstrap_config": {"resamples": BOOT_REPS, "seed": BOOT_SEED, "unit": "group_id cluster"},
        "protocol_audit": audit_df.to_dict(orient="records"),
        "nineteen_fold_resource_decision": "19-fold manifest audited and saved, but training deferred (38 fits estimated at ~35-40 min additional CPU) pending 4-, 6-, and 10-fold scaling trend evaluation.",
        "resources": {
            "total_wall_seconds": round(float(time.monotonic() - t0_all), 2),
            "process_end_rss_mib": round(rss_end, 2),
            "process_peak_rss_mib": round(peak_end, 2),
        },
    }
    atomic_write_json(config_doc, OUT_DIR / "config.json")
    print(f"Experiment 4A-Extended complete in {time.monotonic() - t0_all:.1f}s | Peak RSS={peak_end:.1f} MiB", flush=True)


if __name__ == "__main__":
    main()
