"""INDICON-inspired robust CSI denoising and temporal segmentation summary features.

Note: Parameters below are pre-declared experimental design choices in sample-index
coordinates (256 anti-aliased steps), not claimed exact INDICON reproduction parameters
and not assuming uniform physical packet sampling in Hz.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import savgol_filter

from optimization.aa_features import (
    N_ANTENNA_PAIRS,
    N_CHANNELS,
    N_SUBCARRIERS,
    TARGET_STEPS,
    _agg_spatial,
    _corr_spectrum_stats,
    _lag_autocorr,
)

SAVGOL_WINDOW = 9
SAVGOL_POLYORDER = 2
HAMPEL_HALF_WINDOW = 3
HAMPEL_N_SIGMA = 3.0
MAD_SCALE = 1.4826
N_SEGMENTS = 8
B4_SEG_SUMMARY_DIM = 6 * (3 * (N_ANTENNA_PAIRS + N_SUBCARRIERS) + N_ANTENNA_PAIRS)  # 6 * 126 = 756


def apply_savgol(
    x: np.ndarray,
    window_length: int = SAVGOL_WINDOW,
    polyorder: int = SAVGOL_POLYORDER,
) -> np.ndarray:
    """Apply Savitzky-Golay smoothing along sample-index axis 0 of (T, 270) CSI."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != N_CHANNELS:
        raise ValueError(f"Expected (T, {N_CHANNELS}) array, got {x.shape}")
    out = savgol_filter(
        x.astype(np.float64),
        window_length=window_length,
        polyorder=polyorder,
        axis=0,
        mode="interp",
    ).astype(np.float32)
    if not np.isfinite(out).all():
        raise ValueError("Non-finite values produced by Savitzky-Golay filter")
    return out


def apply_hampel(
    x: np.ndarray,
    half_window: int = HAMPEL_HALF_WINDOW,
    n_sigma: float = HAMPEL_N_SIGMA,
) -> tuple[np.ndarray, float]:
    """Apply vectorized Hampel outlier suppression along sample-index axis 0.

    Points exceeding n_sigma * 1.4826 * local_MAD from the local median are
    replaced with the local median. Returns (filtered_float32, outlier_fraction).
    """
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != N_CHANNELS:
        raise ValueError(f"Expected (T, {N_CHANNELS}) array, got {x.shape}")
    win = 2 * half_window + 1
    xf = x.astype(np.float64)
    med = median_filter(xf, size=(win, 1), mode="nearest")
    abs_dev = np.abs(xf - med)
    mad = median_filter(abs_dev, size=(win, 1), mode="nearest")
    sigma_est = MAD_SCALE * mad
    outlier_mask = (mad > 1e-6) & (abs_dev > n_sigma * sigma_est)
    out = np.where(outlier_mask, med, xf).astype(np.float32)
    if not np.isfinite(out).all():
        raise ValueError("Non-finite values produced by Hampel filter")
    return out, float(outlier_mask.mean())


def extract_b4_segment_summary(
    x_denoised: np.ndarray,
    n_segments: int = N_SEGMENTS,
) -> np.ndarray:
    """Extract recording-level temporal segmentation summary features (756 dims).

    Splits AGC-normalized, temporally centered CSI into n_segments contiguous
    non-overlapping windows and aggregates within-segment dynamics and transitions
    back to a single recording-level vector (preserving recording/group independence).
    """
    x = np.asarray(x_denoised, dtype=np.float32)
    if x.ndim != 2 or x.shape != (TARGET_STEPS, N_CHANNELS):
        raise ValueError(f"Expected ({TARGET_STEPS}, {N_CHANNELS}) array, got {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError("Non-finite input to segment summary extractor")

    frame_mean = np.maximum(x.mean(axis=1, keepdims=True, dtype=np.float64), 1e-3)
    x_agc = (x.astype(np.float64) / frame_mean).astype(np.float32)
    xc = (x_agc - x_agc.mean(axis=0, keepdims=True, dtype=np.float64)).astype(np.float32)

    seg_vectors = []
    for seg in np.array_split(xc, n_segments, axis=0):
        seg_var = seg.var(axis=0, dtype=np.float64)
        seg_std = np.sqrt(np.maximum(seg_var, 0.0)).astype(np.float32)
        seg_ac1 = _lag_autocorr(seg, seg_var, 1)
        seg_mad = np.abs(np.diff(seg, axis=0)).mean(axis=0, dtype=np.float64).astype(np.float32)

        parts = []
        for arr in (seg_std, seg_ac1, seg_mad):
            p_mean, s_mean = _agg_spatial(arr)
            parts.extend([p_mean, s_mean])

        seg_grid = seg.reshape(seg.shape[0], N_ANTENNA_PAIRS, N_SUBCARRIERS)
        pair_corrs = [
            _corr_spectrum_stats(seg_grid[:, p, :])[0] for p in range(N_ANTENNA_PAIRS)
        ]
        parts.append(np.array(pair_corrs, dtype=np.float32))
        seg_vectors.append(np.concatenate(parts).astype(np.float32))

    mat = np.stack(seg_vectors, axis=0)  # (n_segments, 126)
    q25, q75 = np.percentile(mat, [25, 75], axis=0)
    summary = np.concatenate(
        [
            mat.mean(axis=0).astype(np.float32),
            mat.std(axis=0).astype(np.float32),
            mat.min(axis=0).astype(np.float32),
            mat.max(axis=0).astype(np.float32),
            (q75 - q25).astype(np.float32),
            np.abs(np.diff(mat, axis=0)).mean(axis=0).astype(np.float32),
        ]
    ).astype(np.float32)

    if summary.shape != (B4_SEG_SUMMARY_DIM,) or not np.isfinite(summary).all():
        raise ValueError(f"Invalid B4 segment summary shape={summary.shape}")
    return summary
