"""Experiment 1: Anti-Aliased CSI Preprocessing and Feature Engineering Ablation (A0 vs A1 vs A2).

Runs strictly on the original group-disjoint Fold 0 (train) -> Fold 1 (validation) split.
Fold 2 (test) is never read, indexed, or accessed at any point.
"""

from __future__ import annotations

import ctypes
import json
import os
import sys
import time
from ctypes import wintypes
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.lib.format import open_memmap
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
)

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from optimization.aa_features import (  # noqa: E402
    A0_FEATURE_DIM,
    A2_FEATURE_DIM,
    N_CHANNELS,
    TARGET_STEPS,
    extract_a0_stats,
    extract_a2_features,
    get_a2_feature_schema,
    resample_anti_aliased,
)

PROJECT = Path(__file__).resolve().parents[2]
ANNOT_PATH = PROJECT / "data" / "wimans" / "annotation.csv"
MANIFEST_PATH = PROJECT / "results" / "wimans_raw_csi_23nov" / "preflight" / "labels_and_folds.csv"
RAW_AMP_DIR = (
    Path.home()
    / ".cache"
    / "kagglehub"
    / "datasets"
    / "shuokanghuang"
    / "wimans"
    / "versions"
    / "1"
    / "wifi_csi"
    / "amp"
)

A0_RESULTS_CSV = PROJECT / "results" / "wimans_stat_baseline_26nov" / "validation_extratrees_results.csv"
A0_VAL_PRED_CSV = PROJECT / "results" / "wimans_stat_baseline_26nov" / "cached256_stats_all_val_predictions.csv"
A0_CACHED_256 = PROJECT / "results" / "wimans_models_26nov" / "wimans_amp_t256_float16.npy"
A0_CACHED_FEATS = PROJECT / "results" / "wimans_stat_baseline_26nov" / "features" / "cached_256_features.npy"

OUT_DIR = PROJECT / "results" / "wimans_aa_ablation_27nov"
CACHE_DIR = OUT_DIR / "cache"
FEAT_DIR = OUT_DIR / "features"
MODEL_DIR = OUT_DIR / "models"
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
BOOTSTRAP_REPS = 400
BOOTSTRAP_SEED = 20261126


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
    """Return current and peak process RSS in MiB on Windows."""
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
        return (
            counters.WorkingSetSize / (1024.0 ** 2),
            counters.PeakWorkingSetSize / (1024.0 ** 2),
        )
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


def load_fold01_manifest() -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Load annotation & split manifest and isolate Fold 0 (train) and Fold 1 (val) ONLY."""
    raw = pd.read_csv(ANNOT_PATH, low_memory=False)
    manifest = pd.read_csv(MANIFEST_PATH, low_memory=False)
    assert len(raw) == len(manifest) == 11286
    assert raw["label"].is_unique and manifest["label"].is_unique
    manifest = manifest.set_index("label").loc[raw["label"].astype(str)].reset_index()
    assert manifest["label"].astype(str).tolist() == raw["label"].astype(str).tolist()
    assert set(manifest["provisional_fold"].unique()) == {0, 1, 2}
    assert manifest.groupby("group_id")["provisional_fold"].nunique().eq(1).all()

    fold = manifest["provisional_fold"].to_numpy(dtype=np.int64)
    tr_global = np.flatnonzero(fold == 0)
    va_global = np.flatnonzero(fold == 1)
    assert len(tr_global) == 3762 and len(va_global) == 3762
    assert np.all(fold[tr_global] == 0) and np.all(fold[va_global] == 1)

    groups = manifest["group_id"].to_numpy(dtype=np.int64)
    assert set(groups[tr_global]).isdisjoint(set(groups[va_global]))

    fold01_global = np.concatenate([tr_global, va_global])
    assert np.all(fold[fold01_global] != 2)

    df01 = manifest.iloc[fold01_global].reset_index(drop=True)
    return df01, fold01_global, tr_global, va_global


def verify_a0_reference(df01: pd.DataFrame, tr_global: np.ndarray) -> tuple[pd.DataFrame, dict]:
    """Verify recorded A0 reference metrics, predictions, and feature extraction parity."""
    a0_res_df = pd.read_csv(A0_RESULTS_CSV)
    row = a0_res_df.loc[a0_res_df["name"] == "cached256_stats_all"].iloc[0]

    a0_pred = pd.read_csv(A0_VAL_PRED_CSV)
    val_manifest = df01.loc[df01["provisional_fold"] == 1].reset_index(drop=True)
    assert len(a0_pred) == len(val_manifest) == 3762
    assert a0_pred["label"].astype(str).tolist() == val_manifest["label"].astype(str).tolist()
    assert np.array_equal(a0_pred["group_id"].to_numpy(dtype=np.int64), val_manifest["group_id"].to_numpy(dtype=np.int64))
    assert np.array_equal(a0_pred["true_count"].to_numpy(dtype=np.int64), val_manifest["number_of_users"].to_numpy(dtype=np.int64))

    yt = a0_pred["true_count"].to_numpy(dtype=np.int64)
    yp = a0_pred["pred_count"].to_numpy(dtype=np.int64)
    recomputed = {
        "val_macro_f1": float(f1_score(yt, yp, labels=list(range(6)), average="macro", zero_division=0)),
        "val_mae": float(mean_absolute_error(yt, yp)),
        "val_accuracy": float(accuracy_score(yt, yp)),
        "val_balanced_accuracy": float(balanced_accuracy_score(yt, yp)),
    }
    for key, val in recomputed.items():
        assert abs(val - float(row[key])) < 1e-9, (key, val, row[key])

    # Parity check on 5 Fold-0 samples only (never touching Fold 2)
    x256 = np.load(A0_CACHED_256, mmap_mode="r", allow_pickle=False)
    z256 = np.load(A0_CACHED_FEATS, mmap_mode="r", allow_pickle=False)
    max_diff = 0.0
    for idx in tr_global[:5]:
        vec = extract_a0_stats(np.asarray(x256[idx], dtype=np.float32))
        diff = float(np.max(np.abs(vec - np.asarray(z256[idx], dtype=np.float32))))
        max_diff = max(max_diff, diff)
    assert max_diff < 1e-4, f"A0 parity check failed: max_diff={max_diff}"

    meta = {
        "source_results_csv": str(A0_RESULTS_CSV),
        "source_predictions_csv": str(A0_VAL_PRED_CSV),
        "recorded_fit_seconds": float(row["fit_seconds"]),
        "parity_max_abs_diff_5_fold0": max_diff,
        "recomputed_metrics": recomputed,
    }
    return a0_pred, meta


def prepare_aa_cache(df01: pd.DataFrame) -> tuple[Path, float, int]:
    """Stream raw CSI files for Fold 0 + Fold 1 ONLY and save anti-aliased float16 memmap."""
    aa_path = CACHE_DIR / "wimans_amp_t256_aa_float16.npy"
    ckpt_path = CACHE_DIR / "aa_checkpoint.json"
    n_samples = len(df01)
    assert n_samples == 7524 and set(df01["provisional_fold"].unique()) == {0, 1}

    if aa_path.exists() and ckpt_path.exists():
        state = json.loads(ckpt_path.read_text(encoding="utf-8"))
        completed = int(state["completed"])
        if completed == n_samples:
            arr = np.load(aa_path, mmap_mode="r", allow_pickle=False)
            assert arr.shape == (n_samples, TARGET_STEPS, N_CHANNELS)
            return aa_path, float(state.get("runtime_seconds", 0.0)), int(aa_path.stat().st_size)
        mm = open_memmap(aa_path, mode="r+")
        assert mm.shape == (n_samples, TARGET_STEPS, N_CHANNELS)
        elapsed_prev = float(state.get("runtime_seconds", 0.0))
    else:
        mm = open_memmap(aa_path, mode="w+", dtype=np.float16, shape=(n_samples, TARGET_STEPS, N_CHANNELS))
        completed = 0
        elapsed_prev = 0.0
        atomic_write_json({"completed": 0, "runtime_seconds": 0.0}, ckpt_path)

    labels = df01["label"].astype(str).tolist()
    t0 = time.monotonic()
    for i in range(completed, n_samples):
        raw_file = RAW_AMP_DIR / f"{labels[i]}.npy"
        if not raw_file.is_file():
            raise FileNotFoundError(f"Missing raw CSI file for Fold 0/1 sample {labels[i]}: {raw_file}")
        x_raw = np.load(raw_file, mmap_mode="r", allow_pickle=False)
        aa = resample_anti_aliased(x_raw, TARGET_STEPS)
        mm[i] = aa.astype(np.float16)
        if (i + 1) % 250 == 0:
            mm.flush()
            atomic_write_json(
                {"completed": i + 1, "runtime_seconds": elapsed_prev + (time.monotonic() - t0)},
                ckpt_path,
            )
            print(f"[AA Resample] {i + 1}/{n_samples} ({time.monotonic() - t0:.1f}s)", flush=True)

    mm.flush()
    total_runtime = elapsed_prev + (time.monotonic() - t0)
    atomic_write_json({"completed": n_samples, "runtime_seconds": total_runtime}, ckpt_path)
    del mm
    return aa_path, total_runtime, int(aa_path.stat().st_size)


def extract_feature_matrix(
    aa_path: Path,
    out_path: Path,
    ckpt_path: Path,
    feat_dim: int,
    extractor_fn,
    tag: str,
) -> tuple[Path, float, int]:
    """Extract fixed-width float32 feature matrix from anti-aliased Fold 0+1 tensor."""
    x_aa = np.load(aa_path, mmap_mode="r", allow_pickle=False)
    n_samples = x_aa.shape[0]
    assert n_samples == 7524

    if out_path.exists() and ckpt_path.exists():
        state = json.loads(ckpt_path.read_text(encoding="utf-8"))
        if int(state["completed"]) == n_samples:
            z = np.load(out_path, mmap_mode="r", allow_pickle=False)
            assert z.shape == (n_samples, feat_dim)
            return out_path, float(state.get("runtime_seconds", 0.0)), int(out_path.stat().st_size)
        mm = open_memmap(out_path, mode="r+")
        assert mm.shape == (n_samples, feat_dim)
        start = int(state["completed"])
        elapsed_prev = float(state.get("runtime_seconds", 0.0))
    else:
        mm = open_memmap(out_path, mode="w+", dtype=np.float32, shape=(n_samples, feat_dim))
        start = 0
        elapsed_prev = 0.0
        atomic_write_json({"completed": 0, "runtime_seconds": 0.0}, ckpt_path)

    t0 = time.monotonic()
    for i in range(start, n_samples):
        arr = np.asarray(x_aa[i], dtype=np.float32)
        mm[i] = extractor_fn(arr)
        if (i + 1) % 500 == 0:
            mm.flush()
            atomic_write_json(
                {"completed": i + 1, "runtime_seconds": elapsed_prev + (time.monotonic() - t0)},
                ckpt_path,
            )
            print(f"[{tag}] {i + 1}/{n_samples} ({time.monotonic() - t0:.1f}s)", flush=True)

    mm.flush()
    total_runtime = elapsed_prev + (time.monotonic() - t0)
    atomic_write_json({"completed": n_samples, "runtime_seconds": total_runtime}, ckpt_path)
    del mm
    return out_path, total_runtime, int(out_path.stat().st_size)


def train_and_predict_extratrees(
    feat_path: Path,
    df01: pd.DataFrame,
    model_path: Path,
    pred_path: Path,
) -> tuple[pd.DataFrame, float]:
    """Train ExtraTrees strictly on Fold 0 (rows 0:3762) and predict Fold 1 (rows 3762:7524)."""
    z = np.load(feat_path, mmap_mode="r", allow_pickle=False)
    tr_local = np.flatnonzero(df01["provisional_fold"].to_numpy() == 0)
    va_local = np.flatnonzero(df01["provisional_fold"].to_numpy() == 1)
    assert len(tr_local) == 3762 and len(va_local) == 3762
    assert set(df01.iloc[tr_local]["group_id"]).isdisjoint(set(df01.iloc[va_local]["group_id"]))

    y = df01["number_of_users"].to_numpy(dtype=np.int64)
    x_tr = np.asarray(z[tr_local], dtype=np.float32)
    x_va = np.asarray(z[va_local], dtype=np.float32)
    assert np.isfinite(x_tr).all() and np.isfinite(x_va).all()

    t0 = time.monotonic()
    clf = ExtraTreesClassifier(**EXTRATREES_PARAMS)
    clf.fit(x_tr, y[tr_local])
    preds = clf.predict(x_va)
    fit_seconds = float(time.monotonic() - t0)

    joblib.dump(clf, model_path, compress=3)
    pred_df = pd.DataFrame(
        {
            "label": df01.iloc[va_local]["label"].astype(str).to_numpy(),
            "true_count": y[va_local],
            "pred_count": preds.astype(np.int64),
            "group_id": df01.iloc[va_local]["group_id"].to_numpy(dtype=np.int64),
        }
    )
    atomic_write_csv(pred_df, pred_path)
    return pred_df, fit_seconds


def compute_group_bootstrap_ci(y_true: np.ndarray, y_pred: np.ndarray, groups: np.ndarray) -> tuple[float, float]:
    unique_g = np.unique(groups)
    g_indices = {g: np.flatnonzero(groups == g) for g in unique_g}
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    scores = []
    for _ in range(BOOTSTRAP_REPS):
        chosen = rng.choice(unique_g, size=len(unique_g), replace=True)
        idx = np.concatenate([g_indices[g] for g in chosen])
        scores.append(f1_score(y_true[idx], y_pred[idx], labels=list(range(6)), average="macro", zero_division=0))
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return float(lo), float(hi)


def build_evaluations(
    df01: pd.DataFrame,
    preds_by_cfg: dict[str, pd.DataFrame],
    meta_by_cfg: dict[str, dict],
) -> None:
    """Compute all required overall, per-class, band, and seen/unseen metrics and plots."""
    val_meta = df01.loc[df01["provisional_fold"] == 1, ["label", "group_id", "environment", "wifi_band", "number_of_users"]].reset_index(drop=True)
    tr_meta = df01.loc[df01["provisional_fold"] == 0, ["environment", "wifi_band", "number_of_users"]]
    seen_cells = set(zip(tr_meta["environment"], tr_meta["wifi_band"], tr_meta["number_of_users"]))
    unseen_flag = np.array(
        [(r.environment, r.wifi_band, r.number_of_users) not in seen_cells for r in val_meta.itertuples()],
        dtype=bool,
    )

    summary_rows = []
    per_class_rows = []
    per_class_reports = {}
    band_rows = []
    seen_rows = []

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0))

    for ax, (cfg, pred_df) in zip(axes, preds_by_cfg.items()):
        assert pred_df["label"].astype(str).tolist() == val_meta["label"].astype(str).tolist()
        yt = pred_df["true_count"].to_numpy(dtype=np.int64)
        yp = pred_df["pred_count"].to_numpy(dtype=np.int64)
        vg = pred_df["group_id"].to_numpy(dtype=np.int64)

        macro_f1 = float(f1_score(yt, yp, labels=list(range(6)), average="macro", zero_division=0))
        mae = float(mean_absolute_error(yt, yp))
        acc = float(accuracy_score(yt, yp))
        bacc = float(balanced_accuracy_score(yt, yp))
        ci_lo, ci_hi = compute_group_bootstrap_ci(yt, yp, vg)

        cls_report = classification_report(yt, yp, labels=list(range(6)), output_dict=True, zero_division=0)
        per_class_reports[cfg] = cls_report
        c0 = cls_report["0"]

        summary_rows.append(
            {
                "config": cfg,
                **meta_by_cfg[cfg],
                "val_macro_f1": macro_f1,
                "val_macro_f1_ci95_low": ci_lo,
                "val_macro_f1_ci95_high": ci_hi,
                "val_mae": mae,
                "val_accuracy": acc,
                "val_balanced_accuracy": bacc,
                "class0_precision": float(c0["precision"]),
                "class0_recall": float(c0["recall"]),
                "class0_f1": float(c0["f1-score"]),
            }
        )

        for cls_id in range(6):
            r = cls_report[str(cls_id)]
            per_class_rows.append(
                {
                    "config": cfg,
                    "class_id": cls_id,
                    "support": int(r["support"]),
                    "precision": float(r["precision"]),
                    "recall": float(r["recall"]),
                    "f1": float(r["f1-score"]),
                }
            )

        # Wi-Fi band breakdown
        for band in sorted(val_meta["wifi_band"].unique()):
            mask = val_meta["wifi_band"].to_numpy() == band
            yt_b, yp_b = yt[mask], yp[mask]
            c0_mask = yt_b == 0
            c0_rec_b = float((yp_b[c0_mask] == 0).mean()) if c0_mask.any() else float("nan")
            band_rows.append(
                {
                    "config": cfg,
                    "wifi_band": float(band),
                    "n_samples": int(mask.sum()),
                    "macro_f1": float(f1_score(yt_b, yp_b, labels=list(range(6)), average="macro", zero_division=0)),
                    "mae": float(mean_absolute_error(yt_b, yp_b)),
                    "accuracy": float(accuracy_score(yt_b, yp_b)),
                    "balanced_accuracy": float(balanced_accuracy_score(yt_b, yp_b)),
                    "class0_recall": c0_rec_b,
                }
            )

        # Seen vs unseen environment x band x count cells
        for is_unseen in (False, True):
            mask = unseen_flag == is_unseen
            yt_s, yp_s = yt[mask], yp[mask]
            present_labels = sorted(np.unique(yt_s).tolist())
            seen_rows.append(
                {
                    "config": cfg,
                    "cell_type": "unseen_in_train" if is_unseen else "seen_in_train",
                    "n_samples": int(mask.sum()),
                    "present_classes": ",".join(map(str, present_labels)),
                    "accuracy": float(accuracy_score(yt_s, yp_s)),
                    "mae": float(mean_absolute_error(yt_s, yp_s)),
                    "macro_f1_present_classes": float(f1_score(yt_s, yp_s, labels=present_labels, average="macro", zero_division=0)),
                }
            )

        # Confusion matrix plot
        cm = confusion_matrix(yt, yp, labels=list(range(6)))
        im = ax.imshow(cm, cmap="Blues")
        thresh = cm.max() / 2.0
        for r in range(6):
            for c in range(6):
                ax.text(c, r, str(cm[r, c]), ha="center", va="center", color="white" if cm[r, c] > thresh else "black", fontsize=8)
        ax.set_xticks(range(6))
        ax.set_yticks(range(6))
        ax.set_xlabel("Predicted Count")
        ax.set_ylabel("True Count")
        ax.set_title(f"{cfg}: F1={macro_f1:.4f}, C0 Rec={c0['recall']:.3f}")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("WiMANS Validation Confusion Matrices (Fold 0 -> Fold 1)", fontsize=13)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "confusion_matrices_a0_a1_a2.png", dpi=150)
    plt.close(fig)

    atomic_write_csv(pd.DataFrame(summary_rows), METRIC_DIR / "comparison_summary.csv")
    atomic_write_csv(pd.DataFrame(per_class_rows), METRIC_DIR / "per_class_summary.csv")
    atomic_write_json(per_class_reports, METRIC_DIR / "per_class_reports.json")
    atomic_write_csv(pd.DataFrame(band_rows), METRIC_DIR / "breakdown_by_band.csv")
    atomic_write_csv(pd.DataFrame(seen_rows), METRIC_DIR / "breakdown_seen_unseen.csv")


def main() -> None:
    for d in (OUT_DIR, CACHE_DIR, FEAT_DIR, MODEL_DIR, PRED_DIR, METRIC_DIR, FIG_DIR):
        d.mkdir(parents=True, exist_ok=True)

    start_rss, start_peak = get_memory_mb()
    print(f"Starting Experiment 1 | RSS={start_rss:.1f} MiB, Peak={start_peak:.1f} MiB", flush=True)

    df01, fold01_global, tr_global, va_global = load_fold01_manifest()
    np.save(CACHE_DIR / "fold01_global_indices.npy", fold01_global)

    a0_pred, a0_meta = verify_a0_reference(df01, tr_global)
    atomic_write_csv(a0_pred, PRED_DIR / "a0_val_predictions.csv")
    print("Verified A0 reference:", json.dumps(a0_meta["recomputed_metrics"]), flush=True)

    aa_path, aa_runtime_s, aa_bytes = prepare_aa_cache(df01)
    print(f"AA cache ready: {aa_path} | {aa_bytes / (1024**2):.1f} MiB | {aa_runtime_s:.2f}s", flush=True)

    a1_feat_path, a1_feat_s, a1_feat_bytes = extract_feature_matrix(
        aa_path,
        FEAT_DIR / "a1_aa256_stats_all.npy",
        FEAT_DIR / "a1_checkpoint.json",
        A0_FEATURE_DIM,
        extract_a0_stats,
        "A1 Features",
    )
    print(f"A1 features ready: {a1_feat_bytes / (1024**2):.1f} MiB | {a1_feat_s:.2f}s", flush=True)

    a2_feat_path, a2_feat_s, a2_feat_bytes = extract_feature_matrix(
        aa_path,
        FEAT_DIR / "a2_aa256_enhanced.npy",
        FEAT_DIR / "a2_checkpoint.json",
        A2_FEATURE_DIM,
        extract_a2_features,
        "A2 Features",
    )
    print(f"A2 features ready: {a2_feat_bytes / (1024**2):.1f} MiB | {a2_feat_s:.2f}s", flush=True)

    a1_pred, a1_fit_s = train_and_predict_extratrees(
        a1_feat_path, df01, MODEL_DIR / "a1_extratrees.joblib", PRED_DIR / "a1_val_predictions.csv"
    )
    print(f"A1 ExtraTrees fit complete in {a1_fit_s:.2f}s", flush=True)

    a2_pred, a2_fit_s = train_and_predict_extratrees(
        a2_feat_path, df01, MODEL_DIR / "a2_extratrees.joblib", PRED_DIR / "a2_val_predictions.csv"
    )
    print(f"A2 ExtraTrees fit complete in {a2_fit_s:.2f}s", flush=True)

    end_rss, end_peak = get_memory_mb()

    meta_by_cfg = {
        "A0_cached256_stats_all": {
            "n_features": A0_FEATURE_DIM,
            "aa_resample_seconds": 0.0,
            "feature_extract_seconds": 0.0,
            "fit_seconds": a0_meta["recorded_fit_seconds"],
            "feature_file_mib": round(A0_CACHED_FEATS.stat().st_size / (1024**2), 2),
            "model_file_mib": round(
                (PROJECT / "results" / "wimans_stat_baseline_26nov" / "models" / "cached256_stats_all.joblib").stat().st_size
                / (1024**2),
                2,
            ),
        },
        "A1_aa256_stats_all": {
            "n_features": A0_FEATURE_DIM,
            "aa_resample_seconds": round(aa_runtime_s, 2),
            "feature_extract_seconds": round(a1_feat_s, 2),
            "fit_seconds": round(a1_fit_s, 2),
            "feature_file_mib": round(a1_feat_bytes / (1024**2), 2),
            "model_file_mib": round((MODEL_DIR / "a1_extratrees.joblib").stat().st_size / (1024**2), 2),
        },
        "A2_aa256_enhanced": {
            "n_features": A2_FEATURE_DIM,
            "aa_resample_seconds": round(aa_runtime_s, 2),
            "feature_extract_seconds": round(a2_feat_s, 2),
            "fit_seconds": round(a2_fit_s, 2),
            "feature_file_mib": round(a2_feat_bytes / (1024**2), 2),
            "model_file_mib": round((MODEL_DIR / "a2_extratrees.joblib").stat().st_size / (1024**2), 2),
        },
    }

    build_evaluations(
        df01,
        {
            "A0_cached256_stats_all": a0_pred,
            "A1_aa256_stats_all": a1_pred,
            "A2_aa256_enhanced": a2_pred,
        },
        meta_by_cfg,
    )

    config_doc = {
        "experiment": "Experiment 1: Anti-Aliased CSI Preprocessing and Feature Engineering Ablation",
        "protocol": "Original group-disjoint Fold 0 (train, n=3762, 38 groups) -> Fold 1 (validation, n=3762, 38 groups); Fold 2 untouched",
        "sampling_rate_note": "No physical sampling rate (Hz) metadata is provided in WiMANS; A2 spectral features use normalized frequencies (cycles per 256-step resampled window) and scale-relative statistics.",
        "extratrees_params": EXTRATREES_PARAMS,
        "a2_schema": get_a2_feature_schema(),
        "a0_reference": a0_meta,
        "storage_and_memory": {
            "aa_cache_mib": round(aa_bytes / (1024**2), 2),
            "a1_features_mib": round(a1_feat_bytes / (1024**2), 2),
            "a2_features_mib": round(a2_feat_bytes / (1024**2), 2),
            "process_end_rss_mib": round(end_rss, 2),
            "process_peak_rss_mib": round(end_peak, 2),
        },
    }
    atomic_write_json(config_doc, OUT_DIR / "config.json")
    print(f"Done. Peak RSS={end_peak:.1f} MiB. Results saved to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
