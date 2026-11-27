"""Experiment 3A: Physics-Aware CSI Diagnostics and Feature-Family Ablation.

Runs strictly on the locked 4-fold group-disjoint development manifest
(original Folds 0 + 1, 76 groups, 7,524 samples). Original Fold 2 is never accessed.
All CV results are exploratory because A2 development was informed by Fold 0 -> Fold 1.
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
    f1_score,
    mean_absolute_error,
)

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from optimization.aa_features import (  # noqa: E402
    A2_FEATURE_DIM,
    ENVELOPE_WINDOWS,
    N_ANTENNA_PAIRS,
    N_CHANNELS,
    N_SUBCARRIERS,
    NORM_FREQ_BANDS,
    TARGET_STEPS,
    _agg_spatial,
    _corr_spectrum_stats,
    _lag_autocorr,
    _moving_average_valid,
    get_a2_feature_schema,
)

PROJECT = Path(__file__).resolve().parents[2]
CV_MANIFEST_PATH = PROJECT / "results" / "wimans_grouped_cv_27nov" / "cv_manifest_fold01_4fold.csv"
HDR_AUDIT_PATH = PROJECT / "results" / "wimans_download_26nov" / "csi_header_audit.csv"
AA_CACHE_PATH = PROJECT / "results" / "wimans_aa_ablation_27nov" / "cache" / "wimans_amp_t256_aa_float16.npy"
A1_FEATS_PATH = PROJECT / "results" / "wimans_aa_ablation_27nov" / "features" / "a1_aa256_stats_all.npy"
A2_FEATS_PATH = PROJECT / "results" / "wimans_aa_ablation_27nov" / "features" / "a2_aa256_enhanced.npy"
EXP2_PRED_DIR = PROJECT / "results" / "wimans_grouped_cv_27nov" / "predictions"

OUT_DIR = PROJECT / "results" / "wimans_exp3a_ablation_27nov"
AUDIT_DIR = OUT_DIR / "phase1_audit"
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
        "name": "A2_full",
        "n_features": 2560,
        "hypothesis": "Reference full A2 representation (AGC + temporal centering + all 6 feature blocks).",
    },
    {
        "name": "A2_no_agc",
        "n_features": 2560,
        "hypothesis": "Tests whether per-frame AGC division helps or hurts under 2.4 GHz frame-level gain jitter.",
    },
    {
        "name": "A2_with_static_dc",
        "n_features": 2830,
        "hypothesis": "Adds A1 270-D static channel mean to test if DC removal drives cross-room Class-0 generalization.",
    },
    {
        "name": "A2_drop_dynamic",
        "n_features": 940,
        "hypothesis": "Drops 1,620-D per-channel amplitude stats to test if they dominate splits over compact spectral/coherence cues.",
    },
    {
        "name": "A2_drop_spectral",
        "n_features": 2062,
        "hypothesis": "Drops 498-D normalized-frequency spectral block to isolate value of spectral power under irregular packet arrival.",
    },
    {
        "name": "A2_drop_multiscale",
        "n_features": 2334,
        "hypothesis": "Drops 226-D Hjorth + multiscale moving-average envelope block to isolate multi-window smoothing value.",
    },
    {
        "name": "A2_drop_coherence",
        "n_features": 2500,
        "hypothesis": "Drops 60-D subcarrier/antenna correlation eigenvalues and effective rank to isolate spatial-frequency coherence value.",
    },
    {
        "name": "A2_drop_quarters",
        "n_features": 2404,
        "hypothesis": "Drops 156-D quarter-segment std block to isolate temporal non-stationarity value.",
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


def extract_a2_no_agc(x: np.ndarray) -> np.ndarray:
    """Identical to extract_a2_features except omitting per-frame AGC division."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != N_CHANNELS or x.shape[0] != TARGET_STEPS:
        raise ValueError(f"Expected ({TARGET_STEPS}, {N_CHANNELS}) array, got {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError("CSI contains NaN/Inf")

    raw_mu = x.mean(axis=0, dtype=np.float64)
    raw_sd = x.std(axis=0, dtype=np.float64)
    cv = (raw_sd / np.maximum(raw_mu, 1e-3)).astype(np.float32)

    # Temporal centering ONLY (no per-frame division by frame_mean)
    xc = (x.astype(np.float64) - raw_mu[None, :]).astype(np.float32)

    agc_var = xc.var(axis=0, dtype=np.float64)
    agc_std = np.sqrt(np.maximum(agc_var, 0.0)).astype(np.float32)
    q25, q75 = np.percentile(xc, [25, 75], axis=0)
    agc_iqr = (q75 - q25).astype(np.float32)

    dx = np.diff(xc, axis=0)
    agc_mad = np.abs(dx).mean(axis=0, dtype=np.float64).astype(np.float32)
    agc_ac1 = _lag_autocorr(xc, agc_var, 1)
    agc_ac4 = _lag_autocorr(xc, agc_var, 4)

    feats = [cv, agc_std, agc_iqr, agc_mad, agc_ac1, agc_ac4]

    dx_std = dx.std(axis=0, dtype=np.float64)
    ddx_std = np.diff(dx, axis=0).std(axis=0, dtype=np.float64)
    mobility = (dx_std / np.maximum(agc_std.astype(np.float64), 1e-6)).astype(np.float32)
    dx_mobility = ddx_std / np.maximum(dx_std, 1e-6)
    complexity = (dx_mobility / np.maximum(mobility.astype(np.float64), 1e-6)).astype(np.float32)

    for arr in (mobility, complexity):
        p_mean, s_mean = _agg_spatial(arr)
        feats.extend([p_mean, s_mean])

    for arr in (cv, agc_std, agc_ac1, agc_ac4, mobility):
        feats.append(np.percentile(arr, [10, 25, 50, 75, 90]).astype(np.float32))

    for w in ENVELOPE_WINDOWS:
        sm = _moving_average_valid(xc, w)
        sm_std = sm.std(axis=0, dtype=np.float64).astype(np.float32)
        p_mean, s_mean = _agg_spatial(sm_std)
        feats.extend(
            [
                p_mean,
                s_mean,
                np.array([float(sm_std.mean()), float(sm_std.std())], dtype=np.float32),
            ]
        )

    fft_power = np.abs(np.fft.rfft(xc.astype(np.float64), axis=0)) ** 2
    ac_power = fft_power[1:, :]
    total_ac = np.maximum(ac_power.sum(axis=0), 1e-8)

    for _, lo, hi in NORM_FREQ_BANDS:
        band_p = fft_power[lo:hi, :].sum(axis=0)
        ratio = (band_p / total_ac).astype(np.float32)
        logp = np.log1p(band_p).astype(np.float32)
        for arr in (ratio, logp):
            p_mean, s_mean = _agg_spatial(arr)
            q_vals = np.percentile(arr, [25, 50, 75]).astype(np.float32)
            feats.extend([p_mean, s_mean, q_vals])

    spec_probs = ac_power / total_ac[None, :]
    spec_probs_safe = np.maximum(spec_probs, 1e-12)
    spec_entropy = (-np.sum(spec_probs * np.log(spec_probs_safe), axis=0) / np.log(ac_power.shape[0])).astype(np.float32)
    freqs_norm = np.linspace(1.0 / ac_power.shape[0], 1.0, ac_power.shape[0], dtype=np.float64)[:, None]
    spec_centroid = np.sum(spec_probs * freqs_norm, axis=0).astype(np.float32)
    for arr in (spec_entropy, spec_centroid):
        p_mean, s_mean = _agg_spatial(arr)
        feats.extend([p_mean, s_mean])

    xc_grid = xc.reshape(TARGET_STEPS, N_ANTENNA_PAIRS, N_SUBCARRIERS)
    pair_off_means = []
    pair_off_stds = []
    pair_top3 = []
    pair_top6_list = []
    pair_ranks = []
    for p in range(N_ANTENNA_PAIRS):
        om, osd, eigs, erank = _corr_spectrum_stats(xc_grid[:, p, :])
        pair_off_means.append(om)
        pair_off_stds.append(osd)
        pair_top3.append(eigs[:3])
        pair_top6_list.append(eigs[:6])
        pair_ranks.append(erank)

    feats.append(np.array(pair_off_means, dtype=np.float32))
    feats.append(np.array(pair_off_stds, dtype=np.float32))
    feats.append(np.concatenate(pair_top3).astype(np.float32))
    feats.append(np.mean(np.stack(pair_top6_list, axis=0), axis=0).astype(np.float32))
    feats.append(np.array([float(np.mean(pair_ranks))], dtype=np.float32))

    pair_series = xc_grid.mean(axis=2, dtype=np.float64)
    ant_om, ant_osd, ant_eigs, ant_erank = _corr_spectrum_stats(pair_series)
    feats.append(np.array([ant_om, ant_osd], dtype=np.float32))
    feats.append(ant_eigs[:5].astype(np.float32))
    feats.append(np.array([ant_erank], dtype=np.float32))

    for seg in np.array_split(xc, 4, axis=0):
        seg_sd = seg.std(axis=0, dtype=np.float64).astype(np.float32)
        p_mean, s_mean = _agg_spatial(seg_sd)
        feats.extend([p_mean, s_mean])

    vec = np.concatenate(feats).astype(np.float32)
    if vec.shape != (A2_FEATURE_DIM,) or not np.isfinite(vec).all():
        raise ValueError(f"Invalid A2_no_agc vector shape={vec.shape}")
    return vec


def build_a2_no_agc_matrix() -> tuple[np.ndarray, float]:
    """Compute or load cached (7524, 2560) A2_no_agc feature matrix on Fold 0+1 ONLY."""
    out_path = FEAT_DIR / "a2_no_agc.npy"
    ckpt_path = FEAT_DIR / "a2_no_agc_checkpoint.json"
    x_aa = np.load(AA_CACHE_PATH, mmap_mode="r", allow_pickle=False)
    n_samples = x_aa.shape[0]
    assert n_samples == 7524

    if out_path.exists() and ckpt_path.exists():
        state = json.loads(ckpt_path.read_text(encoding="utf-8"))
        if int(state["completed"]) == n_samples:
            arr = np.asarray(np.load(out_path, mmap_mode="r", allow_pickle=False), dtype=np.float32)
            assert arr.shape == (n_samples, A2_FEATURE_DIM)
            return arr, float(state.get("runtime_seconds", 0.0))

    mm = open_memmap(out_path, mode="w+", dtype=np.float32, shape=(n_samples, A2_FEATURE_DIM))
    t0 = time.monotonic()
    for i in range(n_samples):
        mm[i] = extract_a2_no_agc(np.asarray(x_aa[i], dtype=np.float32))
        if (i + 1) % 1000 == 0:
            mm.flush()
            print(f"[A2_no_agc extraction] {i + 1}/{n_samples} ({time.monotonic() - t0:.1f}s)", flush=True)
    mm.flush()
    runtime_s = float(time.monotonic() - t0)
    atomic_write_json({"completed": n_samples, "runtime_seconds": runtime_s}, ckpt_path)
    arr = np.asarray(mm, dtype=np.float32)
    del mm
    return arr, runtime_s


def run_phase1_audit(cv_df: pd.DataFrame, z_a2: np.ndarray, z_a1: np.ndarray) -> pd.DataFrame:
    """Compute and export Phase 1 packet-count and signal-quality audit tables (Fold 0+1 ONLY)."""
    hdr = pd.read_csv(HDR_AUDIT_PATH, low_memory=False)
    merged = cv_df[["label", "group_id", "environment", "wifi_band", "number_of_users", "cv_fold"]].merge(
        hdr[["label", "shape", "dtype"]], on="label", how="left"
    )
    merged["T"] = merged["shape"].astype(str).str.extract(r"\((\d+),").astype(float)
    assert int(merged["T"].isna().sum()) == 0, "Missing header T in Fold 0+1"
    merged["implied_loss_pct"] = (1.0 - merged["T"] / 3000.0) * 100.0

    # Signal-quality descriptors from A1 static mean & A2 dynamic/coherence features
    merged["aa_amp_mean"] = z_a1[:, 0:270].mean(axis=1)
    merged["aa_cv"] = z_a2[:, 0:270].mean(axis=1)
    merged["aa_agc_std"] = z_a2[:, 270:540].mean(axis=1)
    merged["aa_agc_mad"] = z_a2[:, 810:1080].mean(axis=1)
    merged["aa_ac1"] = z_a2[:, 1080:1350].mean(axis=1)
    merged["aa_ac4"] = z_a2[:, 1350:1620].mean(axis=1)
    merged["aa_subcorr"] = z_a2[:, 2344:2353].mean(axis=1)
    merged["aa_eff_rank"] = z_a2[:, 2395]

    band_env = (
        merged.groupby(["wifi_band", "environment"], as_index=False)
        .agg(
            n_samples=("label", "size"),
            T_mean=("T", "mean"),
            T_sd=("T", "std"),
            T_min=("T", "min"),
            T_max=("T", "max"),
            implied_loss_pct_mean=("implied_loss_pct", "mean"),
            implied_loss_pct_max=("implied_loss_pct", "max"),
        )
    )
    atomic_write_csv(band_env, AUDIT_DIR / "packet_count_by_band_env.csv")

    band_cnt = (
        merged.groupby(["wifi_band", "number_of_users"], as_index=False)
        .agg(
            n_samples=("label", "size"),
            T_mean=("T", "mean"),
            T_sd=("T", "std"),
            T_min=("T", "min"),
            T_max=("T", "max"),
            implied_loss_pct_mean=("implied_loss_pct", "mean"),
        )
    )
    atomic_write_csv(band_cnt, AUDIT_DIR / "packet_count_by_band_count.csv")

    sq_band_cnt = (
        merged.groupby(["wifi_band", "number_of_users"], as_index=False)
        .agg(
            aa_amp_mean=("aa_amp_mean", "mean"),
            aa_cv=("aa_cv", "mean"),
            aa_agc_std=("aa_agc_std", "mean"),
            aa_agc_mad=("aa_agc_mad", "mean"),
            aa_ac1=("aa_ac1", "mean"),
            aa_ac4=("aa_ac4", "mean"),
            aa_subcorr=("aa_subcorr", "mean"),
            aa_eff_rank=("aa_eff_rank", "mean"),
        )
    )
    atomic_write_csv(sq_band_cnt, AUDIT_DIR / "signal_quality_by_band_count.csv")

    sq_group = (
        merged.groupby("group_id", as_index=False)
        .agg(
            cv_fold=("cv_fold", "first"),
            environment=("environment", "first"),
            wifi_band=("wifi_band", "first"),
            number_of_users=("number_of_users", "first"),
            T_mean=("T", "mean"),
            T_min=("T", "min"),
            implied_loss_pct_mean=("implied_loss_pct", "mean"),
            aa_amp_mean=("aa_amp_mean", "mean"),
            aa_cv=("aa_cv", "mean"),
            aa_agc_std=("aa_agc_std", "mean"),
            aa_ac1=("aa_ac1", "mean"),
            aa_subcorr=("aa_subcorr", "mean"),
            aa_eff_rank=("aa_eff_rank", "mean"),
        )
    )
    atomic_write_csv(sq_group, AUDIT_DIR / "signal_quality_by_group.csv")
    return merged


def get_a2_block_slices() -> dict[str, slice]:
    schema = get_a2_feature_schema()["blocks"]
    slices: dict[str, slice] = {}
    pos = 0
    for name, size in schema.items():
        slices[name] = slice(pos, pos + size)
        pos += size
    assert pos == A2_FEATURE_DIM
    return slices


def build_variant_columns(slices: dict[str, slice]) -> dict[str, np.ndarray]:
    """Return exact column masks into A2 (0..2559) for each slice-based ablation."""
    all_idx = np.arange(A2_FEATURE_DIM, dtype=np.int64)

    def drop(*block_names: str) -> np.ndarray:
        mask = np.ones(A2_FEATURE_DIM, dtype=bool)
        for b in block_names:
            mask[slices[b]] = False
        return all_idx[mask]

    return {
        "A2_drop_dynamic": drop("dynamic_per_channel"),
        "A2_drop_spectral": drop("normalized_freq_spectral"),
        "A2_drop_multiscale": drop("hjorth_spatial_and_quantiles", "multiscale_envelope_std"),
        "A2_drop_coherence": drop("spatial_freq_coherence"),
        "A2_drop_quarters": drop("dynamic_quarter_segments"),
    }


def run_extratrees_4fold(
    variant_name: str,
    feat_mat: np.ndarray,
    cv_df: pd.DataFrame,
) -> tuple[dict[int, pd.DataFrame], dict[int, float]]:
    cv_fold = cv_df["cv_fold"].to_numpy(dtype=np.int64)
    y = cv_df["number_of_users"].to_numpy(dtype=np.int64)
    preds_by_fold: dict[int, pd.DataFrame] = {}
    times_by_fold: dict[int, float] = {}

    for k in range(4):
        tr_idx = np.flatnonzero(cv_fold != k)
        va_idx = np.flatnonzero(cv_fold == k)
        assert len(tr_idx) == 5643 and len(va_idx) == 1881
        assert set(cv_df.iloc[tr_idx]["group_id"]).isdisjoint(set(cv_df.iloc[va_idx]["group_id"]))

        x_tr = np.asarray(feat_mat[tr_idx], dtype=np.float32)
        x_va = np.asarray(feat_mat[va_idx], dtype=np.float32)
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
        f1_v = float(f1_score(y[va_idx], preds, labels=list(range(6)), average="macro", zero_division=0))
        c0_v = float((preds[y[va_idx] == 0] == 0).mean())
        print(f"[{variant_name} | Fold {k}] F1={f1_v:.4f} | C0_rec={c0_v:.3f} | {fit_s:.1f}s", flush=True)

    return preds_by_fold, times_by_fold


def evaluate_all(
    cv_df: pd.DataFrame,
    audit_merged: pd.DataFrame,
    all_preds: dict[str, dict[int, pd.DataFrame]],
    all_times: dict[str, dict[int, float]],
) -> None:
    variant_names = [v["name"] for v in VARIANTS]
    dim_map = {v["name"]: v["n_features"] for v in VARIANTS}

    per_fold_rows = []
    per_class_rows = []
    band_fold_rows = []
    all_oof_preds: dict[str, pd.DataFrame] = {vn: [] for vn in variant_names}  # type: ignore[assignment]

    for k in range(4):
        va_meta = cv_df.loc[cv_df["cv_fold"] == k, ["label", "group_id", "wifi_band", "environment", "number_of_users"]].reset_index(drop=True)
        for vn in variant_names:
            pred_df = all_preds[vn][k]
            assert pred_df["label"].astype(str).tolist() == va_meta["label"].astype(str).tolist()
            yt = pred_df["true_count"].to_numpy(dtype=np.int64)
            yp = pred_df["pred_count"].to_numpy(dtype=np.int64)
            all_oof_preds[vn].append(pred_df)

            rep = classification_report(yt, yp, labels=list(range(6)), output_dict=True, zero_division=0)
            c0 = rep["0"]
            per_fold_rows.append(
                {
                    "variant": vn,
                    "n_features": dim_map[vn],
                    "cv_fold": k,
                    "fit_seconds": round(all_times[vn][k], 2),
                    "val_macro_f1": float(f1_score(yt, yp, labels=list(range(6)), average="macro", zero_division=0)),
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
            for band in (2.4, 5.0):
                bmask = va_meta["wifi_band"].to_numpy(dtype=float) == band
                yt_b, yp_b = yt[bmask], yp[bmask]
                present_b = sorted(np.unique(yt_b).tolist())
                c0_mask = yt_b == 0
                c0_rec_b = float((yp_b[c0_mask] == 0).mean()) if c0_mask.any() else float("nan")
                band_fold_rows.append(
                    {
                        "variant": vn,
                        "cv_fold": k,
                        "wifi_band": band,
                        "n_samples": int(bmask.sum()),
                        "has_class0": bool(c0_mask.any()),
                        "macro_f1_all6": float(f1_score(yt_b, yp_b, labels=list(range(6)), average="macro", zero_division=0)),
                        "macro_f1_present": float(f1_score(yt_b, yp_b, labels=present_b, average="macro", zero_division=0)),
                        "mae": float(mean_absolute_error(yt_b, yp_b)),
                        "accuracy": float(accuracy_score(yt_b, yp_b)),
                        "balanced_accuracy": float(balanced_accuracy_score(yt_b, yp_b)),
                        "class0_recall": c0_rec_b,
                    }
                )

    per_fold_df = pd.DataFrame(per_fold_rows)
    per_class_df = pd.DataFrame(per_class_rows)
    band_fold_df = pd.DataFrame(band_fold_rows)

    atomic_write_csv(per_fold_df, METRIC_DIR / "per_fold_results.csv")
    atomic_write_csv(per_class_df, METRIC_DIR / "per_class_per_fold.csv")
    atomic_write_csv(band_fold_df, METRIC_DIR / "breakdown_by_band_per_fold.csv")

    t_crit = float(t_dist.ppf(0.975, df=3))
    agg_rows = []
    for vn in variant_names:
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

    # Paired differences vs A2_full (including 2.4 GHz and 5.0 GHz macro-F1 deltas)
    piv_all = per_fold_df.pivot(index="cv_fold", columns="variant")
    piv_band = band_fold_df.pivot(index=["cv_fold", "wifi_band"], columns="variant")
    paired_rows = []
    for vn in variant_names:
        if vn == "A2_full":
            continue
        f1_d = [float(piv_all.loc[k, ("val_macro_f1", vn)] - piv_all.loc[k, ("val_macro_f1", "A2_full")]) for k in range(4)]
        mae_d = [float(piv_all.loc[k, ("val_mae", vn)] - piv_all.loc[k, ("val_mae", "A2_full")]) for k in range(4)]
        bacc_d = [float(piv_all.loc[k, ("val_balanced_accuracy", vn)] - piv_all.loc[k, ("val_balanced_accuracy", "A2_full")]) for k in range(4)]
        c0_d = [float(piv_all.loc[k, ("class0_recall", vn)] - piv_all.loc[k, ("class0_recall", "A2_full")]) for k in range(4)]
        b24_d = [float(piv_band.loc[(k, 2.4), ("macro_f1_present", vn)] - piv_band.loc[(k, 2.4), ("macro_f1_present", "A2_full")]) for k in range(4)]
        b50_d = [float(piv_band.loc[(k, 5.0), ("macro_f1_present", vn)] - piv_band.loc[(k, 5.0), ("macro_f1_present", "A2_full")]) for k in range(4)]
        paired_rows.append(
            {
                "comparison": f"{vn}_minus_A2_full",
                "n_features": dim_map[vn],
                "delta_macro_f1_mean": float(np.mean(f1_d)),
                "delta_macro_f1_sd": float(np.std(f1_d, ddof=1)),
                "delta_macro_f1_min": float(np.min(f1_d)),
                "delta_macro_f1_max": float(np.max(f1_d)),
                "delta_mae_mean": float(np.mean(mae_d)),
                "delta_bal_acc_mean": float(np.mean(bacc_d)),
                "delta_class0_recall_mean": float(np.mean(c0_d)),
                "delta_24g_macro_f1_present_mean": float(np.mean(b24_d)),
                "delta_50g_macro_f1_present_mean": float(np.mean(b50_d)),
            }
        )
    atomic_write_csv(pd.DataFrame(paired_rows), METRIC_DIR / "paired_differences_vs_a2_full.csv")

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

    band_agg = (
        band_fold_df.groupby(["variant", "wifi_band"], as_index=False)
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
    atomic_write_csv(band_agg, METRIC_DIR / "breakdown_by_band_aggregated.csv")

    # Group-level error analysis across all 76 groups for A2_full and best variant
    best_vn = str(agg_df.sort_values("val_macro_f1_mean", ascending=False).iloc[0]["variant"])
    best_24_vn = str(
        band_agg.loc[band_agg["wifi_band"] == 2.4]
        .sort_values("macro_f1_present_mean", ascending=False)
        .iloc[0]["variant"]
    )

    oof_a2 = pd.concat(all_oof_preds["A2_full"], ignore_index=True)
    oof_best = pd.concat(all_oof_preds[best_vn], ignore_index=True)
    grp_a2 = (
        oof_a2.assign(correct=(oof_a2["true_count"] == oof_a2["pred_count"]).astype(float), abs_err=np.abs(oof_a2["true_count"] - oof_a2["pred_count"]))
        .groupby("group_id", as_index=False)
        .agg(a2_full_acc=("correct", "mean"), a2_full_mae=("abs_err", "mean"))
    )
    grp_best = (
        oof_best.assign(correct=(oof_best["true_count"] == oof_best["pred_count"]).astype(float), abs_err=np.abs(oof_best["true_count"] - oof_best["pred_count"]))
        .groupby("group_id", as_index=False)
        .agg(**{f"{best_vn}_acc": ("correct", "mean"), f"{best_vn}_mae": ("abs_err", "mean")})
    )
    sq_group = pd.read_csv(AUDIT_DIR / "signal_quality_by_group.csv")
    grp_err = sq_group.merge(grp_a2, on="group_id").merge(grp_best, on="group_id")
    atomic_write_csv(grp_err.sort_values("a2_full_mae", ascending=False), METRIC_DIR / "group_level_errors.csv")

    # Plot 1: Ablation bar summary
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))
    y_pos = np.arange(len(variant_names))
    b24 = band_agg.loc[band_agg["wifi_band"] == 2.4].set_index("variant").loc[variant_names]
    b50 = band_agg.loc[band_agg["wifi_band"] == 5.0].set_index("variant").loc[variant_names]
    agg_idx = agg_df.set_index("variant").loc[variant_names]

    axes[0].barh(y_pos[::-1], agg_idx["val_macro_f1_mean"], xerr=agg_idx["val_macro_f1_sd"], capsize=3, color="#2b5c8f")
    axes[0].axvline(float(agg_idx.loc["A2_full", "val_macro_f1_mean"]), color="black", linestyle="--", linewidth=1)
    axes[0].set_yticks(y_pos[::-1])
    axes[0].set_yticklabels(variant_names, fontsize=9)
    axes[0].set_xlabel("4-Fold Mean Macro-F1 (All 6 Classes)")
    axes[0].set_title("Overall Exploratory 4-Fold Macro-F1")
    axes[0].grid(axis="x", alpha=0.3)

    h = 0.36
    axes[1].barh(y_pos[::-1] + h / 2, b50["macro_f1_present_mean"], height=h, label="5.0 GHz", color="#2a9d8f")
    axes[1].barh(y_pos[::-1] - h / 2, b24["macro_f1_present_mean"], height=h, label="2.4 GHz", color="#e76f51")
    axes[1].set_yticks(y_pos[::-1])
    axes[1].set_yticklabels([""] * len(variant_names))
    axes[1].set_xlabel("4-Fold Mean Macro-F1 (Present Classes)")
    axes[1].set_title("Band Breakdown (5.0 vs 2.4 GHz)")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="x", alpha=0.3)

    axes[2].barh(y_pos[::-1], agg_idx["class0_recall_mean"], color="#6d597a")
    axes[2].set_yticks(y_pos[::-1])
    axes[2].set_yticklabels([""] * len(variant_names))
    axes[2].set_xlim(0.0, 1.0)
    axes[2].set_xlabel("4-Fold Mean Class-0 Recall")
    axes[2].set_title("Zero-Occupancy Recall")
    axes[2].grid(axis="x", alpha=0.3)

    fig.suptitle("Experiment 3A: A2 Feature-Family & Normalization Ablations (Exploratory 4-Fold CV)", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "exp3a_ablation_comparison.png", dpi=150)
    plt.close(fig)

    # Plot 2: Aggregated 4-fold OOF confusion matrices for A2_full, best overall, best 2.4 GHz
    top_show = list(dict.fromkeys(["A2_full", best_vn, best_24_vn]))
    fig, axes = plt.subplots(1, len(top_show), figsize=(5.5 * len(top_show), 4.8))
    if len(top_show) == 1:
        axes = [axes]
    for ax, vn in zip(axes, top_show):
        oof = pd.concat(all_oof_preds[vn], ignore_index=True)
        cm = confusion_matrix(oof["true_count"], oof["pred_count"], labels=list(range(6)))
        im = ax.imshow(cm, cmap="Blues")
        thresh = cm.max() / 2.0
        for r in range(6):
            for c in range(6):
                ax.text(c, r, str(cm[r, c]), ha="center", va="center", color="white" if cm[r, c] > thresh else "black", fontsize=8)
        ax.set_xticks(range(6))
        ax.set_yticks(range(6))
        ax.set_xlabel("Predicted Count")
        ax.set_ylabel("True Count")
        mf1 = float(agg_idx.loc[vn, "val_macro_f1_mean"])
        ax.set_title(f"{vn} (4-Fold F1={mf1:.4f})")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("Aggregated 4-Fold Out-of-Fold Confusion Matrices (Exploratory)", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "exp3a_confusion_matrices_top_variants.png", dpi=150)
    plt.close(fig)


def main() -> None:
    for d in (OUT_DIR, AUDIT_DIR, FEAT_DIR, PRED_DIR, METRIC_DIR, FIG_DIR):
        d.mkdir(parents=True, exist_ok=True)

    rss_start, _ = get_memory_mb()
    print(f"Starting Experiment 3A | RSS={rss_start:.1f} MiB", flush=True)

    cv_df = pd.read_csv(CV_MANIFEST_PATH, low_memory=False)
    assert len(cv_df) == 7524
    assert set(cv_df["provisional_fold"].unique()) == {0, 1}
    assert not np.any(cv_df["provisional_fold"].to_numpy() == 2)
    assert set(cv_df["cv_fold"].unique()) == {0, 1, 2, 3}

    z_a1 = np.asarray(np.load(A1_FEATS_PATH, mmap_mode="r", allow_pickle=False), dtype=np.float32)
    z_a2 = np.asarray(np.load(A2_FEATS_PATH, mmap_mode="r", allow_pickle=False), dtype=np.float32)
    assert z_a1.shape == (7524, 2046) and z_a2.shape == (7524, 2560)

    audit_merged = run_phase1_audit(cv_df, z_a2, z_a1)
    print("Phase 1 signal-quality & packet-count audit saved.", flush=True)

    z_no_agc, no_agc_extract_s = build_a2_no_agc_matrix()
    print(f"A2_no_agc features ready ({no_agc_extract_s:.1f}s)", flush=True)

    slices = get_a2_block_slices()
    col_map = build_variant_columns(slices)

    all_preds: dict[str, dict[int, pd.DataFrame]] = {}
    all_times: dict[str, dict[int, float]] = {}

    # Load verified A2_full predictions from Experiment 2 (same locked manifest & params)
    exp2_cfg = json.loads((PROJECT / "results" / "wimans_grouped_cv_27nov" / "config.json").read_text(encoding="utf-8"))
    assert exp2_cfg["extratrees_params"] == EXTRATREES_PARAMS
    exp2_per_fold = pd.read_csv(PROJECT / "results" / "wimans_grouped_cv_27nov" / "metrics" / "per_fold_results.csv")
    a2_ref_rows = exp2_per_fold.loc[exp2_per_fold["method"] == "A2_aa256_enhanced"].set_index("cv_fold")

    all_preds["A2_full"] = {}
    all_times["A2_full"] = {}
    for k in range(4):
        p_df = pd.read_csv(EXP2_PRED_DIR / f"A2_aa256_enhanced_fold{k}_val_predictions.csv")
        atomic_write_csv(p_df, PRED_DIR / f"A2_full_fold{k}_val_predictions.csv")
        all_preds["A2_full"][k] = p_df
        all_times["A2_full"][k] = float(a2_ref_rows.loc[k, "fit_seconds"])

    # Run the 7 new ablation variants
    variant_matrices = {
        "A2_no_agc": z_no_agc,
        "A2_with_static_dc": np.concatenate([z_a2, z_a1[:, :270]], axis=1),
        "A2_drop_dynamic": z_a2[:, col_map["A2_drop_dynamic"]],
        "A2_drop_spectral": z_a2[:, col_map["A2_drop_spectral"]],
        "A2_drop_multiscale": z_a2[:, col_map["A2_drop_multiscale"]],
        "A2_drop_coherence": z_a2[:, col_map["A2_drop_coherence"]],
        "A2_drop_quarters": z_a2[:, col_map["A2_drop_quarters"]],
    }
    expected_dims = {v["name"]: v["n_features"] for v in VARIANTS}
    for vn, mat in variant_matrices.items():
        assert mat.shape == (7524, expected_dims[vn]), (vn, mat.shape, expected_dims[vn])
        preds_k, times_k = run_extratrees_4fold(vn, mat, cv_df)
        all_preds[vn] = preds_k
        all_times[vn] = times_k

    evaluate_all(cv_df, audit_merged, all_preds, all_times)

    rss_end, peak_end = get_memory_mb()
    config_doc = {
        "experiment": "Experiment 3A: Physics-Aware CSI Diagnostics and Feature-Family Ablation",
        "exploratory_status": "EXPLORATORY — A2 feature design was informed by original Fold 0 -> Fold 1, which overlaps this 76-group development pool. Four correlated CV folds do not establish statistical significance. Fold 2 was never accessed.",
        "resampling_note": "Local WiMANS archive contains amplitude tensors only (no timestamps or packet sequence IDs), with variable received packet counts T (2.4 GHz mean 2861.1 / min 2305; 5.0 GHz mean 2921.3 / min 2551). Because regular packet spacing cannot be verified, uniform-rate FFT/sinc resampling is not assumed; contiguous boxcar bin-averaging to 256 steps is retained.",
        "extratrees_params": EXTRATREES_PARAMS,
        "a2_block_slices": {k: [s.start, s.stop] for k, s in slices.items()},
        "variants": VARIANTS,
        "resources": {
            "a2_no_agc_extract_seconds": round(no_agc_extract_s, 2),
            "process_end_rss_mib": round(rss_end, 2),
            "process_peak_rss_mib": round(peak_end, 2),
        },
    }
    atomic_write_json(config_doc, OUT_DIR / "config.json")
    print(f"Experiment 3A complete | Peak RSS={peak_end:.1f} MiB | Output={OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
