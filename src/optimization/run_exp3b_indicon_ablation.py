"""Experiment 3B: INDICON-Inspired Robust CSI Denoising & Temporal Segmentation Ablation.

Runs strictly on the locked 4-fold group-disjoint development manifest (original
Folds 0 + 1, 76 groups, 7,524 samples). Original Fold 2 is never loaded or inspected.
"""

from __future__ import annotations

import ctypes
import json
import os
import sys
import time
from ctypes import wintypes
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.lib.format import open_memmap
from scipy.stats import t as t_dist
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    mean_absolute_error,
)

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from optimization.aa_features import A2_FEATURE_DIM, extract_a2_features  # noqa: E402
from optimization.indicon_denoising import (  # noqa: E402
    B4_SEG_SUMMARY_DIM,
    HAMPEL_HALF_WINDOW,
    HAMPEL_N_SIGMA,
    N_SEGMENTS,
    SAVGOL_POLYORDER,
    SAVGOL_WINDOW,
    apply_hampel,
    apply_savgol,
    extract_b4_segment_summary,
)
from optimization.metrics_canonical import (  # noqa: E402
    evaluate_subgroup_breakdown,
    fixed6_macro_f1,
)

PROJECT = Path(__file__).resolve().parents[2]
CV_MANIFEST_PATH = PROJECT / "results" / "wimans_grouped_cv_27nov" / "cv_manifest_fold01_4fold.csv"
AA_CACHE_PATH = PROJECT / "results" / "wimans_aa_ablation_27nov" / "cache" / "wimans_amp_t256_aa_float16.npy"
A2_FEATS_PATH = PROJECT / "results" / "wimans_aa_ablation_27nov" / "features" / "a2_aa256_enhanced.npy"

EXP2_BAND_AGG = PROJECT / "results" / "wimans_grouped_cv_27nov" / "metrics" / "breakdown_by_band_aggregated.csv"
EXP3A_BAND_AGG = PROJECT / "results" / "wimans_exp3a_ablation_27nov" / "metrics" / "breakdown_by_band_aggregated.csv"
EXP3A_PRED_DIR = PROJECT / "results" / "wimans_exp3a_ablation_27nov" / "predictions"

OUT_DIR = PROJECT / "results" / "wimans_exp3b_indicon_ablation_27nov"
FEAT_DIR = OUT_DIR / "features"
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

VARIANTS = [
    {
        "name": "B0_a2_full",
        "n_features": A2_FEATURE_DIM,
        "description": "Original A2_full on anti-aliased t256_aa (unchanged reference).",
    },
    {
        "name": "B1_savgol_a2",
        "n_features": A2_FEATURE_DIM,
        "description": f"Savitzky-Golay (window={SAVGOL_WINDOW}, poly={SAVGOL_POLYORDER}) -> unchanged A2.",
    },
    {
        "name": "B2_hampel_a2",
        "n_features": A2_FEATURE_DIM,
        "description": f"Hampel (half_win={HAMPEL_HALF_WINDOW}, n_sigma={HAMPEL_N_SIGMA}) -> unchanged A2.",
    },
    {
        "name": "B3_hampel_savgol_a2",
        "n_features": A2_FEATURE_DIM,
        "description": "Hampel -> Savitzky-Golay -> unchanged A2.",
    },
    {
        "name": "B4_hampel_savgol_seg",
        "n_features": A2_FEATURE_DIM + B4_SEG_SUMMARY_DIM,
        "description": f"Hampel -> Savitzky-Golay -> A2 + {N_SEGMENTS}-segment recording-level summary ({B4_SEG_SUMMARY_DIM} dims).",
    },
]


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


def run_phase0_metric_audit(cv_df: pd.DataFrame) -> None:
    """Reconcile Exp 2 vs Exp 3A band macro-F1 discrepancy and verify canonical metrics."""
    b2 = pd.read_csv(EXP2_BAND_AGG)
    b3 = pd.read_csv(EXP3A_BAND_AGG)
    r2 = b2.loc[b2["method"] == "A2_aa256_enhanced"].set_index("wifi_band")
    r3 = b3.loc[b3["variant"] == "A2_full"].set_index("wifi_band")

    for band in (2.4, 5.0):
        assert abs(float(r2.loc[band, "macro_f1_all6_mean"]) - float(r3.loc[band, "macro_f1_all6_mean"])) < 1e-12
        assert abs(float(r2.loc[band, "macro_f1_present_mean"]) - float(r3.loc[band, "macro_f1_present_mean"])) < 1e-12

    oof_list = []
    for k in range(4):
        p = pd.read_csv(EXP3A_PRED_DIR / f"A2_full_fold{k}_val_predictions.csv")
        p["variant"] = "A2_full"
        oof_list.append(p)
    oof = pd.concat(oof_list, ignore_index=True).merge(
        cv_df[["label", "cv_fold", "wifi_band", "environment"]], on="label", how="left"
    )
    pf_band, agg_band = evaluate_subgroup_breakdown(oof, "wifi_band", method_col="variant")
    atomic_write_csv(pf_band, OUT_DIR / "phase0_metric_audit_by_fold_band.csv")

    row24 = agg_band.loc[agg_band["wifi_band"] == 2.4].iloc[0]
    row50 = agg_band.loc[agg_band["wifi_band"] == 5.0].iloc[0]
    audit_doc = {
        "reconciliation_status": "VERIFIED — zero implementation error; difference is purely fixed-6-class vs present-class-only macro-F1 averaging across folds.",
        "canonical_metric_definitions": {
            "fixed6_macro_f1": "Unweighted mean of F1 across all 6 labels {0..5} (absent classes in a subgroup receive F1=0.0).",
            "present_class_macro_f1": "Unweighted mean of F1 across only occupancy classes present in y_true for that fold-band slice.",
            "pooled_oof_fixed6_macro_f1": "Fixed-6-class macro-F1 computed on concatenated 4-fold out-of-fold predictions per subgroup (all 6 classes present in both bands).",
        },
        "a2_full_band_metrics": {
            "2.4GHz": {
                "exp2_reported_macro_f1_all6_mean": float(r2.loc[2.4, "macro_f1_all6_mean"]),
                "exp3a_reported_macro_f1_present_mean": float(r3.loc[2.4, "macro_f1_present_mean"]),
                "canonical_macro_f1_all6_mean": float(row24["macro_f1_all6_mean"]),
                "canonical_macro_f1_present_mean": float(row24["macro_f1_present_mean"]),
                "canonical_pooled_oof_fixed6_macro_f1": float(row24["pooled_oof_fixed6_macro_f1"]),
            },
            "5.0GHz": {
                "exp2_reported_macro_f1_all6_mean": float(r2.loc[5.0, "macro_f1_all6_mean"]),
                "exp3a_reported_macro_f1_present_mean": float(r3.loc[5.0, "macro_f1_present_mean"]),
                "canonical_macro_f1_all6_mean": float(row50["macro_f1_all6_mean"]),
                "canonical_macro_f1_present_mean": float(row50["macro_f1_present_mean"]),
                "canonical_pooled_oof_fixed6_macro_f1": float(row50["pooled_oof_fixed6_macro_f1"]),
            },
        },
    }
    atomic_write_json(audit_doc, OUT_DIR / "phase0_metric_audit.json")


def _ac_band_retention(orig_xc: np.ndarray, filt_xc: np.ndarray) -> tuple[float, float]:
    p_orig = np.abs(np.fft.rfft(orig_xc.astype(np.float64), axis=0)) ** 2
    p_filt = np.abs(np.fft.rfft(filt_xc.astype(np.float64), axis=0)) ** 2
    low_ret = float(p_filt[1:17].sum() / max(p_orig[1:17].sum(), 1e-8))
    high_ret = float(p_filt[65:129].sum() / max(p_orig[65:129].sum(), 1e-8))
    return low_ret, high_ret


def run_phase2_smoke_test(cv_df: pd.DataFrame, x_aa: np.ndarray) -> dict:
    """Training-only (cv_fold != 0 -> use cv_fold == 0? No, use original Fold 0!) smoke test on 20 samples."""
    # Use original provisional_fold == 0 only so no validation split bias is introduced
    f0_mask = cv_df["provisional_fold"].to_numpy() == 0
    sample_indices = []
    for band in (2.4, 5.0):
        for cnt in (0, 5):
            idx = np.flatnonzero(
                f0_mask & (cv_df["wifi_band"].to_numpy() == band) & (cv_df["number_of_users"].to_numpy() == cnt)
            )[:5]
            sample_indices.extend(idx.tolist())
    assert len(sample_indices) == 20

    latencies = {"savgol": [], "hampel": [], "hampel_savgol": [], "b4_seg": []}
    hampel_rates = {2.4: [], 5.0: []}
    low_ret = {"B1": [], "B2": [], "B3": []}
    high_ret = {"B1": [], "B2": [], "B3": []}
    corr_orig = {"B1": [], "B2": [], "B3": []}

    plot_samples = []
    for pos, idx in enumerate(sample_indices):
        x = np.asarray(x_aa[idx], dtype=np.float32)
        xc_orig = x - x.mean(axis=0, keepdims=True)
        band = float(cv_df["wifi_band"].iloc[idx])

        t0 = time.perf_counter()
        x_sg = apply_savgol(x)
        latencies["savgol"].append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        x_hp, rate = apply_hampel(x)
        latencies["hampel"].append((time.perf_counter() - t0) * 1000.0)
        hampel_rates[band].append(rate)

        t0 = time.perf_counter()
        x_hs = apply_savgol(apply_hampel(x)[0])
        latencies["hampel_savgol"].append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        seg_vec = extract_b4_segment_summary(x_hs)
        latencies["b4_seg"].append((time.perf_counter() - t0) * 1000.0)

        for arr in (x_sg, x_hp, x_hs, seg_vec):
            assert np.isfinite(arr).all()

        for key, x_f in [("B1", x_sg), ("B2", x_hp), ("B3", x_hs)]:
            xc_f = x_f - x_f.mean(axis=0, keepdims=True)
            lr, hr = _ac_band_retention(xc_orig, xc_f)
            low_ret[key].append(lr)
            high_ret[key].append(hr)
            corr_orig[key].append(float(np.corrcoef(xc_orig.ravel(), xc_f.ravel())[0, 1]))

        if pos in (0, 5, 10, 15):  # 1 sample per (2.4/5.0 GHz x count 0/5)
            plot_samples.append((cv_df.iloc[idx], x, x_sg, x_hp, x_hs))

    # Plot signal preservation examples (channel 0 centered amplitude)
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 7.5))
    for ax, (row_meta, x0, x_sg, x_hp, x_hs) in zip(axes.ravel(), plot_samples):
        ch = 15  # middle subcarrier of first antenna pair
        t_axis = np.arange(256)
        ax.plot(t_axis, x0[:, ch] - x0[:, ch].mean(), color="0.7", linewidth=1.0, label="Original (AA-256)")
        ax.plot(t_axis, x_hp[:, ch] - x_hp[:, ch].mean(), color="#2a9d8f", linewidth=1.0, alpha=0.85, label="B2 Hampel")
        ax.plot(t_axis, x_sg[:, ch] - x_sg[:, ch].mean(), color="#e76f51", linewidth=1.1, alpha=0.85, label="B1 SavGol")
        ax.plot(t_axis, x_hs[:, ch] - x_hs[:, ch].mean(), color="#1d3557", linewidth=1.2, label="B3 Hampel+SavGol")
        ax.set_title(
            f"{row_meta['wifi_band']} GHz | count={row_meta['number_of_users']} | {row_meta['environment']} ({row_meta['label']})",
            fontsize=9.5,
        )
        ax.set_xlabel("Anti-Aliased Sample Index (0..255)")
        ax.set_ylabel("Centered Amplitude (Ch 15)")
        ax.grid(alpha=0.25)
    axes[0, 0].legend(fontsize=8, loc="upper right")
    fig.suptitle("Experiment 3B Phase 2: Denoising Signal Preservation Examples (Fold 0 Training Samples)", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "exp3b_signal_examples.png", dpi=150)
    plt.close(fig)

    report = {
        "n_fold0_samples_tested": 20,
        "all_shapes_and_finiteness_passed": True,
        "mean_latency_ms": {k: round(float(np.mean(v)), 3) for k, v in latencies.items()},
        "hampel_outlier_fraction_mean": {
            "2.4GHz": round(float(np.mean(hampel_rates[2.4])), 5),
            "5.0GHz": round(float(np.mean(hampel_rates[5.0])), 5),
        },
        "low_freq_ac_energy_retention_bins_1_16": {k: round(float(np.mean(v)), 4) for k, v in low_ret.items()},
        "high_freq_ac_energy_retention_bins_65_128": {k: round(float(np.mean(v)), 4) for k, v in high_ret.items()},
        "pearson_corr_with_centered_orig": {k: round(float(np.mean(v)), 4) for k, v in corr_orig.items()},
    }
    atomic_write_json(report, OUT_DIR / "phase2_smoke_test.json")
    return report


def extract_and_cache_features(x_aa: np.ndarray, cv_df: pd.DataFrame) -> dict:
    """Extract and cache B1, B2, B3, B4 feature matrices once for all 7,524 Fold 0+1 samples."""
    n = len(cv_df)
    assert n == 7524 and x_aa.shape == (n, 256, 270)

    b1_path = FEAT_DIR / "b1_savgol_a2.npy"
    b2_path = FEAT_DIR / "b2_hampel_a2.npy"
    b3_path = FEAT_DIR / "b3_hampel_savgol_a2.npy"
    b4_path = FEAT_DIR / "b4_hampel_savgol_seg.npy"
    ckpt_path = FEAT_DIR / "extraction_checkpoint.json"

    if all(p.exists() for p in (b1_path, b2_path, b3_path, b4_path)) and ckpt_path.exists():
        st = json.loads(ckpt_path.read_text(encoding="utf-8"))
        if int(st.get("completed", 0)) == n:
            return st

    mm_b1 = open_memmap(b1_path, mode="w+", dtype=np.float32, shape=(n, A2_FEATURE_DIM))
    mm_b2 = open_memmap(b2_path, mode="w+", dtype=np.float32, shape=(n, A2_FEATURE_DIM))
    mm_b3 = open_memmap(b3_path, mode="w+", dtype=np.float32, shape=(n, A2_FEATURE_DIM))
    mm_b4 = open_memmap(b4_path, mode="w+", dtype=np.float32, shape=(n, A2_FEATURE_DIM + B4_SEG_SUMMARY_DIM))

    t_start = time.monotonic()
    outlier_rates = np.empty(n, dtype=np.float32)
    t_b1 = t_b2 = t_b3 = t_b4 = 0.0

    for i in range(n):
        x = np.asarray(x_aa[i], dtype=np.float32)

        t0 = time.perf_counter()
        x_sg = apply_savgol(x)
        f_b1 = extract_a2_features(x_sg)
        t_b1 += time.perf_counter() - t0
        mm_b1[i] = f_b1

        t0 = time.perf_counter()
        x_hp, rate = apply_hampel(x)
        outlier_rates[i] = rate
        f_b2 = extract_a2_features(x_hp)
        t_b2 += time.perf_counter() - t0
        mm_b2[i] = f_b2

        t0 = time.perf_counter()
        x_hs = apply_savgol(x_hp)
        f_b3 = extract_a2_features(x_hs)
        t_b3 += time.perf_counter() - t0
        mm_b3[i] = f_b3

        t0 = time.perf_counter()
        seg_sum = extract_b4_segment_summary(x_hs)
        mm_b4[i] = np.concatenate([f_b3, seg_sum])
        t_b4 += time.perf_counter() - t0

        if (i + 1) % 1000 == 0:
            for mm in (mm_b1, mm_b2, mm_b3, mm_b4):
                mm.flush()
            print(f"[Exp3B Extract] {i + 1}/{n} ({time.monotonic() - t_start:.1f}s)", flush=True)

    for mm in (mm_b1, mm_b2, mm_b3, mm_b4):
        mm.flush()
        del mm

    bands = cv_df["wifi_band"].to_numpy(dtype=float)
    info = {
        "completed": n,
        "total_extract_seconds": round(float(time.monotonic() - t_start), 2),
        "per_pipeline_extract_seconds": {
            "B1_savgol_a2": round(t_b1, 2),
            "B2_hampel_a2": round(t_b2, 2),
            "B3_hampel_savgol_a2": round(t_b3, 2),
            "B4_seg_summary_only": round(t_b4, 2),
        },
        "mean_hampel_outlier_pct": {
            "overall": round(float(outlier_rates.mean() * 100.0), 4),
            "2.4GHz": round(float(outlier_rates[bands == 2.4].mean() * 100.0), 4),
            "5.0GHz": round(float(outlier_rates[bands == 5.0].mean() * 100.0), 4),
        },
    }
    atomic_write_json(info, ckpt_path)
    return info


def run_extratrees_4fold(
    variant_name: str,
    feat_path: Path,
    cv_df: pd.DataFrame,
) -> tuple[dict[int, pd.DataFrame], dict[int, float]]:
    z = np.asarray(np.load(feat_path, mmap_mode="r", allow_pickle=False), dtype=np.float32)
    cv_fold = cv_df["cv_fold"].to_numpy(dtype=np.int64)
    y = cv_df["number_of_users"].to_numpy(dtype=np.int64)
    preds_by_fold: dict[int, pd.DataFrame] = {}
    times_by_fold: dict[int, float] = {}

    for k in range(4):
        tr_idx = np.flatnonzero(cv_fold != k)
        va_idx = np.flatnonzero(cv_fold == k)
        assert len(tr_idx) == 5643 and len(va_idx) == 1881
        assert set(cv_df.iloc[tr_idx]["group_id"]).isdisjoint(set(cv_df.iloc[va_idx]["group_id"]))

        x_tr = np.asarray(z[tr_idx], dtype=np.float32)
        x_va = np.asarray(z[va_idx], dtype=np.float32)
        assert np.isfinite(x_tr).all() and np.isfinite(x_va).all()

        t0 = time.monotonic()
        clf = ExtraTreesClassifier(**EXTRATREES_PARAMS)
        clf.fit(x_tr, y[tr_idx])
        preds = clf.predict(x_va)
        fit_s = float(time.monotonic() - t0)

        pred_df = pd.DataFrame(
            {
                "label": cv_df.iloc[va_idx]["label"].astype(str).to_numpy(),
                "true_count": y[va_idx],
                "pred_count": preds.astype(np.int64),
                "group_id": cv_df.iloc[va_idx]["group_id"].to_numpy(dtype=np.int64),
            }
        )
        atomic_write_csv(pred_df, PRED_DIR / f"{variant_name}_fold{k}_val_predictions.csv")
        preds_by_fold[k] = pred_df
        times_by_fold[k] = fit_s
        f1_v = fixed6_macro_f1(y[va_idx], preds)
        c0_v = float((preds[y[va_idx] == 0] == 0).mean())
        print(f"[{variant_name} | Fold {k}] F1={f1_v:.4f} | C0_rec={c0_v:.3f} | {fit_s:.1f}s", flush=True)

    return preds_by_fold, times_by_fold


def evaluate_all(
    cv_df: pd.DataFrame,
    all_preds: dict[str, dict[int, pd.DataFrame]],
    all_times: dict[str, dict[int, float]],
) -> None:
    variant_names = [v["name"] for v in VARIANTS]
    dim_map = {v["name"]: v["n_features"] for v in VARIANTS}

    # Include read-only Exp 3A references for Phase 4 comparisons
    ref_names = ["Exp3A_A2_drop_dynamic", "Exp3A_A2_drop_coherence"]
    eval_order = variant_names + ref_names
    dim_map["Exp3A_A2_drop_dynamic"] = 940
    dim_map["Exp3A_A2_drop_coherence"] = 2500

    per_fold_rows = []
    per_class_rows = []
    oof_records = []

    for k in range(4):
        va_meta = cv_df.loc[cv_df["cv_fold"] == k, ["label", "group_id", "wifi_band", "environment"]].reset_index(drop=True)
        for vn in eval_order:
            pred_df = all_preds[vn][k].copy()
            assert pred_df["label"].astype(str).tolist() == va_meta["label"].astype(str).tolist()
            yt = pred_df["true_count"].to_numpy(dtype=np.int64)
            yp = pred_df["pred_count"].to_numpy(dtype=np.int64)

            pred_df["variant"] = vn
            pred_df["cv_fold"] = k
            pred_df["wifi_band"] = va_meta["wifi_band"].to_numpy()
            pred_df["environment"] = va_meta["environment"].to_numpy()
            oof_records.append(pred_df)

            rep = classification_report(yt, yp, labels=list(range(6)), output_dict=True, zero_division=0)
            c0 = rep["0"]
            per_fold_rows.append(
                {
                    "variant": vn,
                    "n_features": dim_map[vn],
                    "cv_fold": k,
                    "fit_seconds": round(all_times[vn][k], 2),
                    "val_macro_f1": fixed6_macro_f1(yt, yp),
                    "val_mae": float(mean_absolute_error(yt, yp)),
                    "val_accuracy": float(accuracy_score(yt, yp)),
                    "val_balanced_accuracy": float(balanced_accuracy_score(yt, yp)),
                    "class0_precision": float(c0["precision"]),
                    "class0_recall": float(c0["recall"]),
                    "class0_f1": float(c0["f1-score"]),
                }
            )
            for cls_id in range(6):
                cr = rep[str(cls_id)]
                per_class_rows.append(
                    {
                        "variant": vn,
                        "cv_fold": k,
                        "class_id": cls_id,
                        "support": int(cr["support"]),
                        "precision": float(cr["precision"]),
                        "recall": float(cr["recall"]),
                        "f1": float(cr["f1-score"]),
                    }
                )

    per_fold_df = pd.DataFrame(per_fold_rows)
    per_class_df = pd.DataFrame(per_class_rows)
    oof_df = pd.concat(oof_records, ignore_index=True)

    atomic_write_csv(per_fold_df, METRIC_DIR / "per_fold_results.csv")
    atomic_write_csv(per_class_df, METRIC_DIR / "per_class_per_fold.csv")

    t_crit = float(t_dist.ppf(0.975, df=3))
    agg_rows = []
    for vn in eval_order:
        sub = per_fold_df.loc[per_fold_df["variant"] == vn]
        row = {"variant": vn, "n_features": dim_map[vn], "n_folds": len(sub)}
        for m in ["val_macro_f1", "val_mae", "val_accuracy", "val_balanced_accuracy", "class0_recall", "class0_f1", "fit_seconds"]:
            vals = sub[m].to_numpy(dtype=float)
            mean = float(vals.mean())
            sd = float(vals.std(ddof=1))
            half = t_crit * sd / np.sqrt(len(vals))
            row[f"{m}_mean"] = mean
            row[f"{m}_sd"] = sd
            if m != "fit_seconds":
                row[f"{m}_expl_ci95_low"] = mean - half
                row[f"{m}_expl_ci95_high"] = mean + half
        agg_rows.append(row)
    agg_df = pd.DataFrame(agg_rows)
    atomic_write_csv(agg_df, METRIC_DIR / "aggregated_comparison.csv")

    pf_band, agg_band = evaluate_subgroup_breakdown(oof_df, "wifi_band", method_col="variant")
    pf_env, agg_env = evaluate_subgroup_breakdown(oof_df, "environment", method_col="variant")
    atomic_write_csv(pf_band, METRIC_DIR / "breakdown_by_band_per_fold.csv")
    atomic_write_csv(agg_band, METRIC_DIR / "breakdown_by_band_aggregated.csv")
    atomic_write_csv(pf_env, METRIC_DIR / "breakdown_by_environment_per_fold.csv")
    atomic_write_csv(agg_env, METRIC_DIR / "breakdown_by_environment_aggregated.csv")

    # Paired fold-level differences vs B0_a2_full
    piv_all = per_fold_df.pivot(index="cv_fold", columns="variant")
    piv_band = pf_band.pivot(index=["cv_fold", "wifi_band"], columns="variant")
    paired_rows = []
    for vn in eval_order:
        if vn == "B0_a2_full":
            continue
        f1_d = [float(piv_all.loc[k, ("val_macro_f1", vn)] - piv_all.loc[k, ("val_macro_f1", "B0_a2_full")]) for k in range(4)]
        mae_d = [float(piv_all.loc[k, ("val_mae", vn)] - piv_all.loc[k, ("val_mae", "B0_a2_full")]) for k in range(4)]
        bacc_d = [float(piv_all.loc[k, ("val_balanced_accuracy", vn)] - piv_all.loc[k, ("val_balanced_accuracy", "B0_a2_full")]) for k in range(4)]
        c0_d = [float(piv_all.loc[k, ("class0_recall", vn)] - piv_all.loc[k, ("class0_recall", "B0_a2_full")]) for k in range(4)]
        b24_all6_d = [float(piv_band.loc[(k, 2.4), ("macro_f1_all6", vn)] - piv_band.loc[(k, 2.4), ("macro_f1_all6", "B0_a2_full")]) for k in range(4)]
        b50_all6_d = [float(piv_band.loc[(k, 5.0), ("macro_f1_all6", vn)] - piv_band.loc[(k, 5.0), ("macro_f1_all6", "B0_a2_full")]) for k in range(4)]
        paired_rows.append(
            {
                "comparison": f"{vn}_minus_B0",
                "delta_macro_f1_mean": float(np.mean(f1_d)),
                "delta_macro_f1_sd": float(np.std(f1_d, ddof=1)),
                "delta_macro_f1_min": float(np.min(f1_d)),
                "delta_macro_f1_max": float(np.max(f1_d)),
                "delta_mae_mean": float(np.mean(mae_d)),
                "delta_bal_acc_mean": float(np.mean(bacc_d)),
                "delta_class0_recall_mean": float(np.mean(c0_d)),
                "delta_24g_fixed6_f1_mean": float(np.mean(b24_all6_d)),
                "delta_50g_fixed6_f1_mean": float(np.mean(b50_all6_d)),
            }
        )
    atomic_write_csv(pd.DataFrame(paired_rows), METRIC_DIR / "paired_differences_vs_b0.csv")

    pc_agg = (
        per_class_df.groupby(["variant", "class_id"], as_index=False)
        .agg(
            support_total=("support", "sum"),
            precision_mean=("precision", "mean"),
            recall_mean=("recall", "mean"),
            f1_mean=("f1", "mean"),
            f1_sd=("f1", "std"),
        )
    )
    atomic_write_csv(pc_agg, METRIC_DIR / "per_class_aggregated.csv")

    # Summary bar plot (B0..B4 + Exp3A references)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0))
    y_pos = np.arange(len(eval_order))
    agg_idx = agg_df.set_index("variant").loc[eval_order]
    b24 = agg_band.loc[agg_band["wifi_band"] == 2.4].set_index("variant").loc[eval_order]
    b50 = agg_band.loc[agg_band["wifi_band"] == 5.0].set_index("variant").loc[eval_order]

    axes[0].barh(y_pos[::-1], agg_idx["val_macro_f1_mean"], xerr=agg_idx["val_macro_f1_sd"], capsize=3, color="#2b5c8f")
    axes[0].axvline(float(agg_idx.loc["B0_a2_full", "val_macro_f1_mean"]), color="black", linestyle="--", linewidth=1)
    axes[0].set_yticks(y_pos[::-1])
    axes[0].set_yticklabels(eval_order, fontsize=9)
    axes[0].set_xlabel("4-Fold Mean Fixed-6 Macro-F1")
    axes[0].set_title("Overall 4-Fold Macro-F1 (Exploratory)")
    axes[0].grid(axis="x", alpha=0.3)

    h = 0.36
    axes[1].barh(y_pos[::-1] + h / 2, b50["pooled_oof_fixed6_macro_f1"], height=h, label="5.0 GHz (Pooled OOF Fixed-6)", color="#2a9d8f")
    axes[1].barh(y_pos[::-1] - h / 2, b24["pooled_oof_fixed6_macro_f1"], height=h, label="2.4 GHz (Pooled OOF Fixed-6)", color="#e76f51")
    axes[1].set_yticks(y_pos[::-1])
    axes[1].set_yticklabels([""] * len(eval_order))
    axes[1].set_xlabel("Pooled OOF Fixed-6 Macro-F1")
    axes[1].set_title("Wi-Fi Band Breakdown")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="x", alpha=0.3)

    axes[2].barh(y_pos[::-1], agg_idx["class0_recall_mean"], color="#6d597a")
    axes[2].set_yticks(y_pos[::-1])
    axes[2].set_yticklabels([""] * len(eval_order))
    axes[2].set_xlim(0.0, 1.0)
    axes[2].set_xlabel("4-Fold Mean Class-0 Recall")
    axes[2].set_title("Zero-Occupancy Recall")
    axes[2].grid(axis="x", alpha=0.3)

    fig.suptitle("Experiment 3B: INDICON-Inspired Denoising & Segmentation Ablations (Exploratory 4-Fold CV)", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "exp3b_ablation_summary.png", dpi=150)
    plt.close(fig)

    # Confusion matrices for B0..B4
    fig, axes = plt.subplots(1, 5, figsize=(21.0, 4.4))
    for ax, vn in zip(axes, variant_names):
        sub_oof = oof_df.loc[oof_df["variant"] == vn]
        cm = confusion_matrix(sub_oof["true_count"], sub_oof["pred_count"], labels=list(range(6)))
        im = ax.imshow(cm, cmap="Blues")
        thresh = cm.max() / 2.0
        for r in range(6):
            for c in range(6):
                ax.text(c, r, str(cm[r, c]), ha="center", va="center", color="white" if cm[r, c] > thresh else "black", fontsize=7.5)
        ax.set_xticks(range(6))
        ax.set_yticks(range(6))
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        mf1 = float(agg_idx.loc[vn, "val_macro_f1_mean"])
        ax.set_title(f"{vn}\nF1={mf1:.4f}", fontsize=9.5)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Experiment 3B: Aggregated 4-Fold Out-of-Fold Confusion Matrices (B0-B4)", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "exp3b_confusion_matrices.png", dpi=150)
    plt.close(fig)


def main() -> None:
    for d in (OUT_DIR, FEAT_DIR, PRED_DIR, METRIC_DIR, FIG_DIR):
        d.mkdir(parents=True, exist_ok=True)

    rss_start, _ = get_memory_mb()
    print(f"Starting Experiment 3B | RSS={rss_start:.1f} MiB", flush=True)

    cv_df = pd.read_csv(CV_MANIFEST_PATH, low_memory=False)
    assert len(cv_df) == 7524
    assert set(cv_df["provisional_fold"].unique()) == {0, 1}
    assert not np.any(cv_df["provisional_fold"].to_numpy() == 2)
    assert set(cv_df["cv_fold"].unique()) == {0, 1, 2, 3}

    run_phase0_metric_audit(cv_df)
    print("Phase 0 metric consistency audit verified and saved.", flush=True)

    x_aa = np.asarray(np.load(AA_CACHE_PATH, mmap_mode="r", allow_pickle=False), dtype=np.float16)
    smoke_report = run_phase2_smoke_test(cv_df, x_aa)
    print("Phase 2 training-only smoke test passed:", json.dumps(smoke_report), flush=True)

    extract_info = extract_and_cache_features(x_aa, cv_df)
    del x_aa
    print("Feature extraction complete:", json.dumps(extract_info), flush=True)

    all_preds: dict[str, dict[int, pd.DataFrame]] = {}
    all_times: dict[str, dict[int, float]] = {}

    # B0 reference (A2_full from Exp 2/3A) + Exp 3A benchmark references
    exp3a_pf = pd.read_csv(PROJECT / "results" / "wimans_exp3a_ablation_27nov" / "metrics" / "per_fold_results.csv")
    for dst_name, src_name in [
        ("B0_a2_full", "A2_full"),
        ("Exp3A_A2_drop_dynamic", "A2_drop_dynamic"),
        ("Exp3A_A2_drop_coherence", "A2_drop_coherence"),
    ]:
        all_preds[dst_name] = {}
        all_times[dst_name] = {}
        sub_pf = exp3a_pf.loc[exp3a_pf["variant"] == src_name].set_index("cv_fold")
        for k in range(4):
            p_df = pd.read_csv(EXP3A_PRED_DIR / f"{src_name}_fold{k}_val_predictions.csv")
            if dst_name == "B0_a2_full":
                atomic_write_csv(p_df, PRED_DIR / f"{dst_name}_fold{k}_val_predictions.csv")
            all_preds[dst_name][k] = p_df
            all_times[dst_name][k] = float(sub_pf.loc[k, "fit_seconds"])

    # Run B1..B4 on identical 4 folds and ExtraTrees config
    for vn, fpath in [
        ("B1_savgol_a2", FEAT_DIR / "b1_savgol_a2.npy"),
        ("B2_hampel_a2", FEAT_DIR / "b2_hampel_a2.npy"),
        ("B3_hampel_savgol_a2", FEAT_DIR / "b3_hampel_savgol_a2.npy"),
        ("B4_hampel_savgol_seg", FEAT_DIR / "b4_hampel_savgol_seg.npy"),
    ]:
        preds_k, times_k = run_extratrees_4fold(vn, fpath, cv_df)
        all_preds[vn] = preds_k
        all_times[vn] = times_k

    evaluate_all(cv_df, all_preds, all_times)

    rss_end, peak_end = get_memory_mb()
    config_doc = {
        "experiment": "Experiment 3B: INDICON-Inspired Robust CSI Denoising and Temporal Segmentation Ablation",
        "exploratory_status": "EXPLORATORY — Evaluated on the 76-group development pool (original Folds 0 + 1); Fold 2 was never accessed. Parameters are fixed experimental design choices inspired by INDICON 2025, not claimed exact INDICON reproductions, and do not establish statistical significance.",
        "filtering_parameters": {
            "coordinate_frame": "256 anti-aliased sample-index steps (no uniform physical Hz sampling assumption)",
            "savgol_window_length": SAVGOL_WINDOW,
            "savgol_polyorder": SAVGOL_POLYORDER,
            "hampel_half_window": HAMPEL_HALF_WINDOW,
            "hampel_n_sigma": HAMPEL_N_SIGMA,
            "temporal_segments_b4": N_SEGMENTS,
            "b4_recording_level_aggregation": "mean, std, min, max, iqr, and mean_abs_transition over 8 contiguous 32-step segments",
        },
        "extratrees_params": EXTRATREES_PARAMS,
        "variants": VARIANTS,
        "phase2_smoke_test": smoke_report,
        "feature_extraction": extract_info,
        "resources": {
            "process_end_rss_mib": round(rss_end, 2),
            "process_peak_rss_mib": round(peak_end, 2),
        },
    }
    atomic_write_json(config_doc, OUT_DIR / "config.json")
    print(f"Experiment 3B complete | Peak RSS={peak_end:.1f} MiB | Output={OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
