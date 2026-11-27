"""Experiment 4B data pipeline, Phase 1 audit/cache builder, augmentations, and canonical metrics.

Strict integrity rules:
- Original Fold 2 is never loaded, indexed, or accessed.
- Primary evaluation protocol: frozen 6-fold manifest (76 groups, 7,524 recordings).
- Secondary historical comparator: frozen 4-fold manifest (76 groups, 7,524 recordings).
- All normalization scalers (channel RMS, feature StandardScaler) are fitted strictly on
  each fold's training groups.
- Zero metadata leakage: Wi-Fi band, group ID, environment, filename, recording length,
  and sample index are never used as prediction features.
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import sys
import time
from ctypes import wintypes
from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    mean_absolute_error,
)
from torch.utils.data import Dataset

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from optimization.aa_features import (  # noqa: E402
    N_ANTENNA_PAIRS,
    N_CHANNELS,
    N_SUBCARRIERS,
    TARGET_STEPS,
    _lag_autocorr,
)
from optimization.indicon_denoising import apply_hampel, apply_savgol  # noqa: E402
from optimization.metrics_canonical import (  # noqa: E402
    ALL_OCCUPANCY_CLASSES,
    fixed6_macro_f1,
    present_class_macro_f1,
)

PROJECT = Path(__file__).resolve().parents[2]
ANNOT_PATH = PROJECT / "data" / "wimans" / "annotation.csv"
FOLD01_IDX_PATH = PROJECT / "results" / "wimans_aa_ablation_27nov" / "cache" / "fold01_global_indices.npy"
X_AA_PATH = PROJECT / "results" / "wimans_aa_ablation_27nov" / "cache" / "wimans_amp_t256_aa_float16.npy"
A2_FEATS_PATH = PROJECT / "results" / "wimans_aa_ablation_27nov" / "features" / "a2_aa256_enhanced.npy"
B4_FEATS_PATH = PROJECT / "results" / "wimans_exp3b_indicon_ablation_27nov" / "features" / "b4_hampel_savgol_seg.npy"

CV6_MANIFEST_PATH = PROJECT / "results" / "wimans_exp4a_extended_scaling" / "manifests" / "cv_manifest_6fold.csv"
CV4_MANIFEST_PATH = PROJECT / "results" / "wimans_exp4a_extended_scaling" / "manifests" / "cv_manifest_4fold.csv"
V1_CKPT_PATH = PROJECT / "results" / "wimans_grouped_cv_27nov" / "models" / "v1_cnn_fold0_best.pt"
V2_CKPT_PATH = PROJECT / "results" / "wimans_count_optimization_26nov" / "v2_unweighted_lr3e4_seed42_best.pt"

OUT_DIR = PROJECT / "results" / "wimans_exp4b_multibranch"
CACHE_DIR = OUT_DIR / "cache"
XC_RAW_CACHE = CACHE_DIR / "xc_raw_fp16.npy"
XC_DEN_CACHE = CACHE_DIR / "xc_den_fp16.npy"
SPEC_FEATS_CACHE = CACHE_DIR / "spec_feats_fp32.npy"
QUAL_FEATS_CACHE = CACHE_DIR / "qual_feats_fp32.npy"
AUDIT_JSON_PATH = OUT_DIR / "phase1_audit.json"

ACTIVITY_COLS = [
    "act_nothing",
    "act_walk",
    "act_rotation",
    "act_jump",
    "act_wave",
    "act_lie_down",
    "act_pick_up",
    "act_sit_down",
    "act_stand_up",
]

QUAL_FEATURE_NAMES = [
    "hampel_outlier_frac",
    "residual_noise_ratio",
    "mean_cv",
    "std_cv",
    "mean_ac1",
    "q10_ac1",
    "q90_ac1",
    "spec_entropy_mean",
    "spec_centroid_mean",
    "subcarrier_corr_mean",
    "antenna_corr_mean",
    "effective_rank_mean",
]

BOOT_REPS = 1000
BOOT_SEED = 20261127
SPEC_FEAT_DIM = 661
QUAL_FEAT_DIM = len(QUAL_FEATURE_NAMES)  # 12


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


def get_memory_mb() -> Tuple[float, float]:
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
        if not psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return float("nan"), float("nan")
        return counters.WorkingSetSize / (1024.0 ** 2), counters.PeakWorkingSetSize / (1024.0 ** 2)
    except Exception:
        return float("nan"), float("nan")


def atomic_write_json(obj: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def load_locked_manifest(protocol: str = "6fold") -> pd.DataFrame:
    """Load frozen 6-fold or 4-fold development manifest with strict Fold 2 exclusion checks."""
    if protocol == "6fold":
        path = CV6_MANIFEST_PATH
        expected_k = 6
    elif protocol == "4fold":
        path = CV4_MANIFEST_PATH
        expected_k = 4
    else:
        raise ValueError(f"Unsupported protocol={protocol!r}; only '6fold' and '4fold' allowed")

    mdf = pd.read_csv(path, low_memory=False)
    assert len(mdf) == 7524, f"Expected 7524 dev recordings, got {len(mdf)}"
    assert mdf["group_id"].nunique() == 76, "Expected 76 development groups"
    assert set(mdf["provisional_fold"].unique()) == {0, 1}, "Fold 2 contamination detected!"
    assert not (mdf["provisional_fold"] == 2).any(), "Fold 2 must never be accessed!"
    assert sorted(mdf["cv_fold"].unique().tolist()) == list(range(expected_k))
    assert mdf.groupby("group_id")["cv_fold"].nunique().eq(1).all(), "Groups must be disjoint across folds"

    # Verify strict 1:1 row alignment with fold01_global_indices and annotation.csv
    ann = pd.read_csv(ANNOT_PATH, usecols=["label", "environment", "wifi_band", "number_of_users"], low_memory=False)
    idx01 = np.load(FOLD01_IDX_PATH)
    assert idx01.shape == (7524,)
    ann01 = ann.iloc[idx01].reset_index(drop=True)
    assert (mdf["label"].astype(str).to_numpy() == ann01["label"].astype(str).to_numpy()).all()
    assert (mdf["number_of_users"].to_numpy() == ann01["number_of_users"].to_numpy()).all()
    return mdf


def _agc_and_center(x: np.ndarray) -> np.ndarray:
    """Apply per-frame AGC normalization and per-channel temporal zero-DC centering."""
    frame_mean = np.maximum(x.mean(axis=1, keepdims=True, dtype=np.float64), 1e-3)
    x_agc = x.astype(np.float64) / frame_mean
    xc = x_agc - x_agc.mean(axis=0, keepdims=True, dtype=np.float64)
    return xc.astype(np.float32)


def run_phase1_audit_and_build_cache(force: bool = False) -> dict:
    """Verify GPU/checkpoints/preprocessing/manifests and build signal-only float16 CSI caches."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    m6 = load_locked_manifest("6fold")
    m4 = load_locked_manifest("4fold")

    x_aa = np.load(X_AA_PATH, mmap_mode="r")
    a2 = np.load(A2_FEATS_PATH, mmap_mode="r")
    b4 = np.load(B4_FEATS_PATH, mmap_mode="r")
    assert x_aa.shape == (7524, TARGET_STEPS, N_CHANNELS)
    assert a2.shape == (7524, 2560)
    assert b4.shape == (7524, 3316)

    # Checkpoint parameter counts for V1 and V2
    ck1 = torch.load(V1_CKPT_PATH, map_location="cpu", weights_only=False)
    sd1 = ck1["state_dict"]
    v1_total_params = int(sum(v.numel() for v in sd1.values() if hasattr(v, "numel")))
    v1_enc_params = int(sum(v.numel() for k, v in sd1.items() if k.startswith("encoder.") and hasattr(v, "numel")))

    ck2 = torch.load(V2_CKPT_PATH, map_location="cpu", weights_only=False)
    sd2 = ck2["state_dict"] if isinstance(ck2, dict) and "state_dict" in ck2 else ck2
    v2_total_params = int(sum(v.numel() for v in sd2.values() if hasattr(v, "numel")))

    cache_exists = (
        XC_RAW_CACHE.exists()
        and XC_DEN_CACHE.exists()
        and SPEC_FEATS_CACHE.exists()
        and QUAL_FEATS_CACHE.exists()
    )

    if force or not cache_exists:
        t0 = time.monotonic()
        print("[Exp4B Cache] Building signal-only AGC+zero-DC raw/denoised fp16 tensors and quality vectors...", flush=True)
        n = len(m6)
        xc_raw_out = np.empty((n, TARGET_STEPS, N_CHANNELS), dtype=np.float16)
        xc_den_out = np.empty((n, TARGET_STEPS, N_CHANNELS), dtype=np.float16)
        qual_out = np.empty((n, QUAL_FEAT_DIM), dtype=np.float32)

        # Slice verified signal-only A2 blocks (103 + 498 + 60 = 661 dims):
        # - hjorth_spatial_and_quantiles [1620:1723]
        # - normalized_freq_spectral [1846:2344]
        # - spatial_freq_coherence [2344:2404]
        spec_out = np.concatenate(
            [
                np.asarray(a2[:, 1620:1723], dtype=np.float32),
                np.asarray(a2[:, 1846:2344], dtype=np.float32),
                np.asarray(a2[:, 2344:2404], dtype=np.float32),
            ],
            axis=1,
        ).astype(np.float32)
        assert spec_out.shape == (n, SPEC_FEAT_DIM)
        assert np.isfinite(spec_out).all(), "Non-finite values in spec_out"

        for i in range(n):
            xi = np.asarray(x_aa[i], dtype=np.float32)
            xc_r = _agc_and_center(xi)
            x_hampel, outlier_frac = apply_hampel(xi)
            x_den = apply_savgol(x_hampel)
            xc_d = _agc_and_center(x_den)

            # Signal-only quality vector (strictly no metadata)
            raw_rms = float(np.sqrt(np.mean(np.square(xc_r, dtype=np.float64))))
            res_rms = float(np.sqrt(np.mean(np.square(xc_r - xc_d, dtype=np.float64))))
            res_noise_ratio = res_rms / max(raw_rms, 1e-6)

            raw_mu = xi.mean(axis=0, dtype=np.float64)
            raw_sd = xi.std(axis=0, dtype=np.float64)
            cv = raw_sd / np.maximum(raw_mu, 1e-3)

            xc_r_var = xc_r.var(axis=0, dtype=np.float64)
            ac1 = _lag_autocorr(xc_r, xc_r_var, 1)

            # Corresponding indices in spec_out:
            # spec_entropy p_mean (9): 103 + 420 = 523 .. 532
            # spec_centroid p_mean (9): 523 + 39 = 562 .. 571
            # pair_off_means (9): 103 + 498 = 601 .. 610
            # pair_ranks_mean (1): 601 + 9 + 9 + 27 + 6 = 652
            # ant_off_mean (1): 653
            spec_ent_mean = float(spec_out[i, 523:532].mean())
            spec_cent_mean = float(spec_out[i, 562:571].mean())
            sub_corr_mean = float(spec_out[i, 601:610].mean())
            eff_rank_mean = float(spec_out[i, 652])
            ant_corr_mean = float(spec_out[i, 653])

            xc_raw_out[i] = np.clip(xc_r, -65000.0, 65000.0).astype(np.float16)
            xc_den_out[i] = np.clip(xc_d, -65000.0, 65000.0).astype(np.float16)
            qual_out[i] = np.array(
                [
                    outlier_frac,
                    res_noise_ratio,
                    float(cv.mean()),
                    float(cv.std()),
                    float(ac1.mean()),
                    float(np.percentile(ac1, 10)),
                    float(np.percentile(ac1, 90)),
                    spec_ent_mean,
                    spec_cent_mean,
                    sub_corr_mean,
                    ant_corr_mean,
                    eff_rank_mean,
                ],
                dtype=np.float32,
            )
            if (i + 1) % 1500 == 0:
                print(f"  processed {i + 1}/{n} recordings ({time.monotonic() - t0:.1f}s)...", flush=True)

        assert np.isfinite(xc_raw_out).all() and np.isfinite(xc_den_out).all() and np.isfinite(qual_out).all()
        np.save(XC_RAW_CACHE.with_suffix(".tmp.npy"), xc_raw_out)
        os.replace(XC_RAW_CACHE.with_suffix(".tmp.npy"), XC_RAW_CACHE)
        np.save(XC_DEN_CACHE.with_suffix(".tmp.npy"), xc_den_out)
        os.replace(XC_DEN_CACHE.with_suffix(".tmp.npy"), XC_DEN_CACHE)
        np.save(SPEC_FEATS_CACHE.with_suffix(".tmp.npy"), spec_out)
        os.replace(SPEC_FEATS_CACHE.with_suffix(".tmp.npy"), SPEC_FEATS_CACHE)
        np.save(QUAL_FEATS_CACHE.with_suffix(".tmp.npy"), qual_out)
        os.replace(QUAL_FEATS_CACHE.with_suffix(".tmp.npy"), QUAL_FEATS_CACHE)
        print(f"[Exp4B Cache] Completed in {time.monotonic() - t0:.1f}s", flush=True)

    # Audit activity multilabel properties
    occ_pos = m6["number_of_users"].to_numpy() > 0
    act_mat = m6[ACTIVITY_COLS].to_numpy(dtype=np.int64)
    act_sum_occ_pos = pd.Series(act_mat[occ_pos].sum(axis=1)).value_counts().sort_index().to_dict()
    act_sum_occ_zero = pd.Series(act_mat[~occ_pos].sum(axis=1)).value_counts().sort_index().to_dict()

    audit = {
        "hardware": {
            "torch_version": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
            "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
            if torch.cuda.is_available()
            else 0.0,
            "amp_mode": "float16",
        },
        "protocol_disclosure": (
            "Primary CV protocol fixed as frozen 6-fold metadata-stratified group-disjoint CV "
            "(76 development groups, 7,524 recordings, 63.33 mean train groups / 12.67 val groups) "
            "after inspecting prior ExtraTrees K=4..10 development results; 7-fold was excluded as a "
            "model-selection protocol to avoid K-selection bias. Frozen 4-fold CV preserved as secondary "
            "historical baseline. Original Fold 2 strictly excluded."
        ),
        "existing_architectures": {
            "v1_cnn_total_params": v1_total_params,
            "v1_cnn_encoder_params": v1_enc_params,
            "v2_cnn_total_params": v2_total_params,
            "a2_feature_dim": int(a2.shape[1]),
            "b4_feature_dim": int(b4.shape[1]),
        },
        "csi_representation": {
            "aa_shape": list(x_aa.shape),
            "axes": "(N=7524, T_aa=256, 9_antenna_pairs x 30_subcarriers = 270)",
            "preprocessing": "anti-aliased 256-step boxcar resampling -> per-frame AGC -> per-channel temporal zero-DC centering; parallel Hampel + Savitzky-Golay denoised channel",
            "spec_feat_dim": SPEC_FEAT_DIM,
            "qual_feat_dim": QUAL_FEAT_DIM,
            "qual_feature_names": QUAL_FEATURE_NAMES,
        },
        "manifests": {
            "6fold_samples": int(len(m6)),
            "6fold_groups": int(m6["group_id"].nunique()),
            "6fold_fold_sizes": {int(k): int(v) for k, v in m6["cv_fold"].value_counts().sort_index().items()},
            "6fold_class0_groups": int(m6.loc[m6["number_of_users"] == 0, "group_id"].nunique()),
            "4fold_samples": int(len(m4)),
            "4fold_groups": int(m4["group_id"].nunique()),
            "fold2_present": bool((m6["provisional_fold"] == 2).any() or (m4["provisional_fold"] == 2).any()),
        },
        "activity_multilabel_audit": {
            "n_occupied_samples": int(occ_pos.sum()),
            "n_zero_occ_samples": int((~occ_pos).sum()),
            "occ_pos_active_label_count_dist": {int(k): int(v) for k, v in act_sum_occ_pos.items()},
            "occ_zero_active_label_count_dist": {int(k): int(v) for k, v in act_sum_occ_zero.items()},
            "occ_pos_prevalence": {col: round(float(m6.loc[occ_pos, col].mean()), 6) for col in ACTIVITY_COLS},
        },
    }
    atomic_write_json(audit, AUDIT_JSON_PATH)
    return audit


def load_cached_arrays() -> dict:
    """Load cached signal-only tensors into memory (float16 sequences keep RAM ~2.1 GiB)."""
    if not (XC_RAW_CACHE.exists() and XC_DEN_CACHE.exists() and SPEC_FEATS_CACHE.exists() and QUAL_FEATS_CACHE.exists()):
        run_phase1_audit_and_build_cache(force=False)
    xc_raw = np.load(XC_RAW_CACHE)
    xc_den = np.load(XC_DEN_CACHE)
    spec = np.load(SPEC_FEATS_CACHE)
    qual = np.load(QUAL_FEATS_CACHE)
    return {
        "xc_raw": xc_raw,
        "xc_den": xc_den,
        "spec": spec,
        "qual": qual,
        "xc_raw_t": torch.from_numpy(xc_raw),
        "xc_den_t": torch.from_numpy(xc_den),
        "spec_t": torch.from_numpy(spec),
        "qual_t": torch.from_numpy(qual),
    }


def fit_fold_scalers(arrays: dict, tr_idx: np.ndarray) -> dict:
    """Compute strictly train-fold normalization statistics (zero-DC preserved for CSI sequences)."""
    n_tot = 0
    s2_raw = np.zeros(N_CHANNELS, dtype=np.float64)
    s2_den = np.zeros(N_CHANNELS, dtype=np.float64)
    for chunk in np.array_split(tr_idx, max(1, math.ceil(len(tr_idx) / 256))):
        r = arrays["xc_raw"][chunk].astype(np.float64)
        d = arrays["xc_den"][chunk].astype(np.float64)
        s2_raw += np.square(r).sum(axis=(0, 1))
        s2_den += np.square(d).sum(axis=(0, 1))
        n_tot += len(chunk) * TARGET_STEPS

    raw_rms = np.sqrt(np.maximum(s2_raw / max(1, n_tot), 1e-8)).astype(np.float32)
    den_rms = np.sqrt(np.maximum(s2_den / max(1, n_tot), 1e-8)).astype(np.float32)
    raw_rms = np.maximum(raw_rms, 1e-4)
    den_rms = np.maximum(den_rms, 1e-4)

    spec_tr = arrays["spec"][tr_idx].astype(np.float64)
    spec_mu = spec_tr.mean(axis=0).astype(np.float32)
    spec_sd = np.maximum(spec_tr.std(axis=0), 1e-4).astype(np.float32)

    qual_tr = arrays["qual"][tr_idx].astype(np.float64)
    qual_mu = qual_tr.mean(axis=0).astype(np.float32)
    qual_sd = np.maximum(qual_tr.std(axis=0), 1e-4).astype(np.float32)

    return {
        "raw_rms": raw_rms,
        "den_rms": den_rms,
        "spec_mu": spec_mu,
        "spec_sd": spec_sd,
        "qual_mu": qual_mu,
        "qual_sd": qual_sd,
    }


def scalers_to_gpu(scalers: dict, device: torch.device) -> dict:
    """Move fold-fitted scalers to GPU tensors once per fold."""
    return {k: torch.from_numpy(v).to(device) for k, v in scalers.items()}


@torch.no_grad()
def gpu_normalize_and_augment(
    raw_fp16: torch.Tensor,
    den_fp16: torch.Tensor,
    spec_fp32: torch.Tensor,
    qual_fp32: torch.Tensor,
    sc_gpu: dict,
    aug_mode: str = "none",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cast, normalize, and apply vectorized group-safe batch augmentations on GPU."""
    raw_x = torch.clamp(raw_fp16.float() / sc_gpu["raw_rms"], -10.0, 10.0)
    den_x = torch.clamp(den_fp16.float() / sc_gpu["den_rms"], -10.0, 10.0)
    spec_v = torch.clamp((spec_fp32 - sc_gpu["spec_mu"]) / sc_gpu["spec_sd"], -10.0, 10.0)
    qual_v = torch.clamp((qual_fp32 - sc_gpu["qual_mu"]) / sc_gpu["qual_sd"], -10.0, 10.0)

    if aug_mode == "none":
        return raw_x, den_x, spec_v, qual_v

    bsz = raw_x.shape[0]
    dev = raw_x.device
    is_noisy24 = aug_mode == "noisy24g"

    # 1. Coherent temporal circular shift per sample (vectorized index gather along T=256)
    shifts = torch.randint(-16, 17, (bsz, 1), device=dev)
    base_t = torch.arange(TARGET_STEPS, device=dev).unsqueeze(0)
    t_idx = (base_t - shifts) % TARGET_STEPS  # (B, 256)
    t_idx_exp = t_idx.unsqueeze(-1).expand(bsz, TARGET_STEPS, N_CHANNELS)
    raw_x = torch.gather(raw_x, 1, t_idx_exp)
    den_x = torch.gather(den_x, 1, t_idx_exp)

    # 2. Multiplicative gain jitter (p=0.7)
    gain_mask = (torch.rand(bsz, 1, 1, device=dev) < 0.7).float()
    gain_sd = 0.08 if is_noisy24 else 0.05
    gains = torch.clamp(1.0 + torch.randn(bsz, 1, 1, device=dev) * gain_sd, 0.75, 1.25)
    gain_eff = gain_mask * gains + (1.0 - gain_mask)
    raw_x = raw_x * gain_eff
    den_x = den_x * gain_eff

    # 3. Additive Gaussian sensor noise (p=0.7)
    n_mask = (torch.rand(bsz, 1, 1, device=dev) < 0.7).float()
    sig_hi = 0.09 if is_noisy24 else 0.05
    sigmas = (0.01 + (sig_hi - 0.01) * torch.rand(bsz, 1, 1, device=dev)) * n_mask
    raw_x = raw_x + torch.randn_like(raw_x) * sigmas
    den_x = den_x + torch.randn_like(den_x) * (0.6 * sigmas)

    # 4. Random subcarrier block dropout across all 9 antenna pairs
    p_sub = 0.50 if is_noisy24 else 0.30
    max_w = 6 if is_noisy24 else 3
    apply_sub = torch.rand(bsz, device=dev) < p_sub
    if bool(apply_sub.any()):
        widths = torch.randint(1, max_w + 1, (bsz,), device=dev)
        starts = torch.randint(0, N_SUBCARRIERS, (bsz,), device=dev)
        starts = torch.minimum(starts, N_SUBCARRIERS - widths)
        sub_grid = torch.arange(N_SUBCARRIERS, device=dev).unsqueeze(0)  # (1, 30)
        drop_sub = apply_sub.unsqueeze(1) & (sub_grid >= starts.unsqueeze(1)) & (sub_grid < (starts + widths).unsqueeze(1))
        keep_sub = (~drop_sub).float().view(bsz, 1, 1, N_SUBCARRIERS)
        raw_x = (raw_x.view(bsz, TARGET_STEPS, N_ANTENNA_PAIRS, N_SUBCARRIERS) * keep_sub).view(bsz, TARGET_STEPS, N_CHANNELS)
        den_x = (den_x.view(bsz, TARGET_STEPS, N_ANTENNA_PAIRS, N_SUBCARRIERS) * keep_sub).view(bsz, TARGET_STEPS, N_CHANNELS)

    # 5. Random temporal span masking
    p_time = 0.45 if is_noisy24 else 0.30
    t_w = 24 if is_noisy24 else 16
    apply_t = torch.rand(bsz, device=dev) < p_time
    if bool(apply_t.any()):
        t0 = torch.randint(0, TARGET_STEPS - t_w + 1, (bsz,), device=dev)
        t_grid = torch.arange(TARGET_STEPS, device=dev).unsqueeze(0)
        drop_t = apply_t.unsqueeze(1) & (t_grid >= t0.unsqueeze(1)) & (t_grid < (t0 + t_w).unsqueeze(1))
        keep_t = (~drop_t).float().unsqueeze(-1)
        raw_x = raw_x * keep_t
        den_x = den_x * keep_t

    # 6. Phase 4 2.4 GHz-targeted impulse noise & mild feature jitter
    if is_noisy24:
        apply_imp = (torch.rand(bsz, 1, 1, device=dev) < 0.40).float()
        frac = 0.02 + 0.03 * torch.rand(bsz, 1, 1, device=dev)
        imp_mask = (torch.rand_like(raw_x) < frac).float() * apply_imp
        imp = torch.randn_like(raw_x) * 0.35 * imp_mask
        raw_x = raw_x + imp
        den_x = den_x + 0.25 * imp
        if torch.rand(1, device=dev).item() < 0.50:
            spec_v = spec_v + torch.randn_like(spec_v) * 0.03
            qual_v = qual_v + torch.randn_like(qual_v) * 0.03

    return torch.clamp(raw_x, -10.0, 10.0), torch.clamp(den_x, -10.0, 10.0), spec_v, qual_v


class CSIMultiBranchDataset(Dataset):
    """Dataset delivering fold-normalized signal-only tensors and optional group-safe augmentations."""

    def __init__(
        self,
        arrays: dict,
        scalers: dict,
        indices: np.ndarray,
        y_count: np.ndarray,
        y_act: np.ndarray,
        group_ids: np.ndarray,
        aug_mode: str = "none",
        seed: int = 42,
    ) -> None:
        self.xc_raw = arrays["xc_raw"]
        self.xc_den = arrays["xc_den"]
        self.spec = arrays["spec"]
        self.qual = arrays["qual"]
        self.scalers = scalers
        self.indices = np.asarray(indices, dtype=np.int64)
        self.y_count = np.asarray(y_count, dtype=np.int64)
        self.y_act = np.asarray(y_act, dtype=np.float32)
        self.group_ids = np.asarray(group_ids, dtype=np.int64)
        self.aug_mode = aug_mode
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.indices)

    def _apply_augmentation(
        self, raw_x: np.ndarray, den_x: np.ndarray, spec_v: np.ndarray, qual_v: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        rng = self.rng
        is_noisy24 = self.aug_mode == "noisy24g"

        # 1. Coherent circular temporal shift (group-safe, preserves duration & periodicity)
        shift = int(rng.integers(-16, 17))
        if shift != 0:
            raw_x = np.roll(raw_x, shift=shift, axis=0)
            den_x = np.roll(den_x, shift=shift, axis=0)

        # 2. Smooth multiplicative gain jitter
        if rng.random() < 0.7:
            gain_sd = 0.08 if is_noisy24 else 0.05
            g = float(np.clip(rng.normal(1.0, gain_sd), 0.75, 1.25))
            raw_x = raw_x * g
            den_x = den_x * g

        # 3. Additive Gaussian sensor noise
        if rng.random() < 0.7:
            sigma = float(rng.uniform(0.01, 0.09 if is_noisy24 else 0.05))
            raw_x = raw_x + rng.normal(0.0, sigma, size=raw_x.shape).astype(np.float32)
            den_x = den_x + rng.normal(0.0, sigma * 0.6, size=den_x.shape).astype(np.float32)

        # 4. Random subcarrier block dropout across all 9 antenna pairs
        p_sub = 0.50 if is_noisy24 else 0.30
        if rng.random() < p_sub:
            max_w = 6 if is_noisy24 else 3
            width = int(rng.integers(1, max_w + 1))
            s0 = int(rng.integers(0, N_SUBCARRIERS - width + 1))
            raw_grid = raw_x.reshape(TARGET_STEPS, N_ANTENNA_PAIRS, N_SUBCARRIERS).copy()
            den_grid = den_x.reshape(TARGET_STEPS, N_ANTENNA_PAIRS, N_SUBCARRIERS).copy()
            raw_grid[:, :, s0 : s0 + width] = 0.0
            den_grid[:, :, s0 : s0 + width] = 0.0
            raw_x = raw_grid.reshape(TARGET_STEPS, N_CHANNELS)
            den_x = den_grid.reshape(TARGET_STEPS, N_CHANNELS)

        # 5. Random temporal span masking
        p_time = 0.45 if is_noisy24 else 0.30
        if rng.random() < p_time:
            t_w = 24 if is_noisy24 else 16
            t0 = int(rng.integers(0, TARGET_STEPS - t_w + 1))
            raw_x[t0 : t0 + t_w, :] = 0.0
            den_x[t0 : t0 + t_w, :] = 0.0

        # 6. 2.4 GHz targeted sparse impulse/packet-drop simulation + subtle feature jitter
        if is_noisy24:
            if rng.random() < 0.40:
                frac = float(rng.uniform(0.02, 0.05))
                mask = rng.random(raw_x.shape) < frac
                if mask.any():
                    imp = rng.normal(0.0, 0.35, size=int(mask.sum())).astype(np.float32)
                    raw_x[mask] += imp
                    den_x[mask] += 0.25 * imp
            if rng.random() < 0.50:
                spec_v = spec_v + rng.normal(0.0, 0.03, size=spec_v.shape).astype(np.float32)
                qual_v = qual_v + rng.normal(0.0, 0.03, size=qual_v.shape).astype(np.float32)

        return raw_x, den_x, spec_v, qual_v

    def __getitem__(self, pos: int):
        idx = int(self.indices[pos])
        raw_x = np.clip(self.xc_raw[idx].astype(np.float32) / self.scalers["raw_rms"], -10.0, 10.0)
        den_x = np.clip(self.xc_den[idx].astype(np.float32) / self.scalers["den_rms"], -10.0, 10.0)
        spec_v = np.clip((self.spec[idx] - self.scalers["spec_mu"]) / self.scalers["spec_sd"], -10.0, 10.0).astype(
            np.float32
        )
        qual_v = np.clip((self.qual[idx] - self.scalers["qual_mu"]) / self.scalers["qual_sd"], -10.0, 10.0).astype(
            np.float32
        )

        if self.aug_mode != "none":
            raw_x, den_x, spec_v, qual_v = self._apply_augmentation(raw_x, den_x, spec_v, qual_v)
            raw_x = np.clip(raw_x, -10.0, 10.0)
            den_x = np.clip(den_x, -10.0, 10.0)

        return (
            torch.from_numpy(np.ascontiguousarray(raw_x)),
            torch.from_numpy(np.ascontiguousarray(den_x)),
            torch.from_numpy(np.ascontiguousarray(spec_v)),
            torch.from_numpy(np.ascontiguousarray(qual_v)),
            torch.tensor(int(self.y_count[idx]), dtype=torch.long),
            torch.from_numpy(self.y_act[idx]),
            torch.tensor(int(self.group_ids[idx]), dtype=torch.long),
        )


def compute_oof_summary_metrics(oof_df: pd.DataFrame, manifest_df: pd.DataFrame) -> dict:
    """Compute canonical pooled OOF metrics, fold-mean separately, group bootstrap CIs, and subgroups."""
    aligned = oof_df.set_index("label").loc[manifest_df["label"].astype(str)].reset_index()
    yt = aligned["true_count"].to_numpy(dtype=np.int64)
    yp = aligned["pred_count"].to_numpy(dtype=np.int64)
    bands = manifest_df["wifi_band"].to_numpy(dtype=np.float64)
    groups = manifest_df["group_id"].to_numpy(dtype=np.int64)
    envs = manifest_df["environment"].astype(str).to_numpy()
    folds = aligned["cv_fold"].to_numpy(dtype=np.int64)

    b24 = bands == 2.4
    b50 = bands == 5.0
    c0 = yt == 0
    c0_24 = c0 & b24
    c0_50 = c0 & b50

    pooled_f1 = fixed6_macro_f1(yt, yp)
    pooled_mae = float(mean_absolute_error(yt, yp))
    pooled_acc = float(accuracy_score(yt, yp))
    pooled_bacc = float(balanced_accuracy_score(yt, yp))
    c0_prec = float((yt[yp == 0] == 0).mean()) if (yp == 0).any() else 0.0
    c0_rec = float((yp[c0] == 0).mean()) if c0.any() else float("nan")
    c0_f1 = (2.0 * c0_prec * c0_rec / (c0_prec + c0_rec)) if (c0_prec + c0_rec) > 0 else 0.0

    # Fold means separately
    fold_f1s = [fixed6_macro_f1(yt[folds == k], yp[folds == k]) for k in sorted(np.unique(folds))]
    fold_present_f1s = [present_class_macro_f1(yt[folds == k], yp[folds == k]) for k in sorted(np.unique(folds))]

    # 1,000-resample group-cluster bootstrap 95% CI
    uniq_g = np.unique(groups)
    g_to_idx = [np.flatnonzero(groups == g) for g in uniq_g]
    rng = np.random.default_rng(BOOT_SEED)
    boot_f1 = np.empty(BOOT_REPS, dtype=np.float64)
    boot_mae = np.empty(BOOT_REPS, dtype=np.float64)
    for b in range(BOOT_REPS):
        picked = rng.integers(0, len(uniq_g), size=len(uniq_g))
        b_idx = np.concatenate([g_to_idx[g_pos] for g_pos in picked])
        boot_f1[b] = fixed6_macro_f1(yt[b_idx], yp[b_idx])
        boot_mae[b] = float(mean_absolute_error(yt[b_idx], yp[b_idx]))

    # Per-class P/R/F1
    rep = classification_report(yt, yp, labels=list(ALL_OCCUPANCY_CLASSES), output_dict=True, zero_division=0)
    per_class = {
        str(c): {
            "precision": float(rep[str(c)]["precision"]),
            "recall": float(rep[str(c)]["recall"]),
            "f1": float(rep[str(c)]["f1-score"]),
            "support": int(rep[str(c)]["support"]),
        }
        for c in ALL_OCCUPANCY_CLASSES
    }
    cm = confusion_matrix(yt, yp, labels=list(ALL_OCCUPANCY_CLASSES)).tolist()

    # Environment breakdown
    env_rows = {}
    for env_name in sorted(np.unique(envs)):
        mask = envs == env_name
        env_rows[env_name] = {
            "n_samples": int(mask.sum()),
            "fixed6_macro_f1": fixed6_macro_f1(yt[mask], yp[mask]),
            "present_macro_f1": present_class_macro_f1(yt[mask], yp[mask]),
            "mae": float(mean_absolute_error(yt[mask], yp[mask])),
            "accuracy": float(accuracy_score(yt[mask], yp[mask])),
        }

    # Seen vs unseen env x band x count
    unseen_mask = aligned["unseen_in_fold_train"].to_numpy(dtype=bool)
    seen_mask = ~unseen_mask
    seen_unseen = {
        "seen": {
            "n_samples": int(seen_mask.sum()),
            "fixed6_macro_f1": fixed6_macro_f1(yt[seen_mask], yp[seen_mask]),
            "present_macro_f1": present_class_macro_f1(yt[seen_mask], yp[seen_mask]),
            "mae": float(mean_absolute_error(yt[seen_mask], yp[seen_mask])),
            "accuracy": float(accuracy_score(yt[seen_mask], yp[seen_mask])),
        },
        "unseen": {
            "n_samples": int(unseen_mask.sum()),
            "present_macro_f1": present_class_macro_f1(yt[unseen_mask], yp[unseen_mask]),
            "mae": float(mean_absolute_error(yt[unseen_mask], yp[unseen_mask])),
            "accuracy": float(accuracy_score(yt[unseen_mask], yp[unseen_mask])),
        },
    }

    return {
        "summary": {
            "n_samples": int(len(aligned)),
            "pooled_oof_fixed6_macro_f1": pooled_f1,
            "group_boot_f1_ci95_low": float(np.percentile(boot_f1, 2.5)),
            "group_boot_f1_ci95_high": float(np.percentile(boot_f1, 97.5)),
            "fold_mean_fixed6_macro_f1_separate": float(np.mean(fold_f1s)),
            "fold_sd_fixed6_macro_f1_separate": float(np.std(fold_f1s, ddof=1)),
            "fold_mean_present_macro_f1": float(np.mean(fold_present_f1s)),
            "pooled_oof_mae": pooled_mae,
            "group_boot_mae_ci95_low": float(np.percentile(boot_mae, 2.5)),
            "group_boot_mae_ci95_high": float(np.percentile(boot_mae, 97.5)),
            "pooled_oof_accuracy": pooled_acc,
            "pooled_oof_balanced_accuracy": pooled_bacc,
            "pooled_oof_class0_precision": c0_prec,
            "pooled_oof_class0_recall": c0_rec,
            "pooled_oof_class0_f1": c0_f1,
            "pooled_oof_24g_fixed6_f1": fixed6_macro_f1(yt[b24], yp[b24]),
            "pooled_oof_24g_mae": float(mean_absolute_error(yt[b24], yp[b24])),
            "pooled_oof_24g_accuracy": float(accuracy_score(yt[b24], yp[b24])),
            "pooled_oof_50g_fixed6_f1": fixed6_macro_f1(yt[b50], yp[b50]),
            "pooled_oof_50g_mae": float(mean_absolute_error(yt[b50], yp[b50])),
            "pooled_oof_50g_accuracy": float(accuracy_score(yt[b50], yp[b50])),
            "pooled_oof_24g_class0_recall": float((yp[c0_24] == 0).mean()) if c0_24.any() else float("nan"),
            "pooled_oof_50g_class0_recall": float((yp[c0_50] == 0).mean()) if c0_50.any() else float("nan"),
        },
        "per_class": per_class,
        "confusion_matrix": cm,
        "by_environment": env_rows,
        "seen_unseen": seen_unseen,
    }


def paired_group_bootstrap_diff(
    oof_a: pd.DataFrame, oof_b: pd.DataFrame, manifest_df: pd.DataFrame
) -> dict:
    """Compute paired group-cluster bootstrap 95% CI for (model A - model B) on pooled F1 and MAE."""
    idx_labels = manifest_df["label"].astype(str)
    a = oof_a.set_index("label").loc[idx_labels]
    b = oof_b.set_index("label").loc[idx_labels]
    yt = manifest_df["number_of_users"].to_numpy(dtype=np.int64)
    yp_a = a["pred_count"].to_numpy(dtype=np.int64)
    yp_b = b["pred_count"].to_numpy(dtype=np.int64)
    groups = manifest_df["group_id"].to_numpy(dtype=np.int64)

    uniq_g = np.unique(groups)
    g_to_idx = [np.flatnonzero(groups == g) for g in uniq_g]
    rng = np.random.default_rng(BOOT_SEED)
    df1 = np.empty(BOOT_REPS, dtype=np.float64)
    dmae = np.empty(BOOT_REPS, dtype=np.float64)
    for r in range(BOOT_REPS):
        picked = rng.integers(0, len(uniq_g), size=len(uniq_g))
        idx = np.concatenate([g_to_idx[p] for p in picked])
        df1[r] = fixed6_macro_f1(yt[idx], yp_a[idx]) - fixed6_macro_f1(yt[idx], yp_b[idx])
        dmae[r] = float(mean_absolute_error(yt[idx], yp_a[idx]) - mean_absolute_error(yt[idx], yp_b[idx]))

    return {
        "delta_pooled_f1": fixed6_macro_f1(yt, yp_a) - fixed6_macro_f1(yt, yp_b),
        "f1_ci95_low": float(np.percentile(df1, 2.5)),
        "f1_ci95_high": float(np.percentile(df1, 97.5)),
        "f1_frac_gt_0": float((df1 > 0).mean()),
        "delta_pooled_mae": float(mean_absolute_error(yt, yp_a) - mean_absolute_error(yt, yp_b)),
        "mae_ci95_low": float(np.percentile(dmae, 2.5)),
        "mae_ci95_high": float(np.percentile(dmae, 97.5)),
    }
