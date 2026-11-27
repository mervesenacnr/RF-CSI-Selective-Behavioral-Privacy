"""Anti-aliased CSI resampling and domain-invariant feature extraction for WiMANS."""

from __future__ import annotations

import numpy as np

N_ANTENNA_PAIRS = 9
N_SUBCARRIERS = 30
N_CHANNELS = N_ANTENNA_PAIRS * N_SUBCARRIERS  # 270
TARGET_STEPS = 256

A0_BASE_NAMES = [
    "mean",
    "std",
    "iqr",
    "mean_abs_diff",
    "std_diff",
    "lag1_corr",
    "trend",
]
A0_FEATURE_DIM = len(A0_BASE_NAMES) * N_CHANNELS + 4 * (N_ANTENNA_PAIRS + N_SUBCARRIERS)

# Normalized-frequency bands over rfft AC bins 1..128 (cycles per 256-step window)
NORM_FREQ_BANDS = [
    ("b1_very_low", 1, 5),
    ("b2_low", 5, 17),
    ("b3_mid_low", 17, 33),
    ("b4_mid_high", 33, 65),
    ("b5_high", 65, 129),
]
ENVELOPE_WINDOWS = (4, 16, 64)


def resample_anti_aliased(x_raw: np.ndarray, target_steps: int = TARGET_STEPS) -> np.ndarray:
    """Downsample raw CSI amplitude (T, 3, 3, 30) to (target_steps, 270) via bin averaging.

    Applies a contiguous boxcar anti-aliasing filter over temporal bins before
    downsampling so high-frequency packet jitter is attenuated rather than aliased.
    """
    if x_raw.ndim != 4 or x_raw.shape[1:] != (3, 3, N_SUBCARRIERS):
        raise ValueError(f"Expected raw CSI shape (T, 3, 3, 30), got {x_raw.shape}")
    t_len = int(x_raw.shape[0])
    if t_len < target_steps:
        raise ValueError(f"Recording length {t_len} is shorter than target_steps={target_steps}")

    x = np.asarray(x_raw, dtype=np.float32).reshape(t_len, N_CHANNELS)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite values encountered in raw CSI tensor")

    # Vectorized contiguous bin boundaries matching np.array_split semantics
    n_large = t_len % target_steps
    base_size = t_len // target_steps
    out = np.empty((target_steps, N_CHANNELS), dtype=np.float32)
    pos = 0
    for b in range(target_steps):
        step = base_size + (1 if b < n_large else 0)
        out[b] = x[pos : pos + step].mean(axis=0, dtype=np.float64).astype(np.float32)
        pos += step

    if not np.isfinite(out).all():
        raise ValueError("Non-finite values encountered after anti-aliased resampling")
    return out


def extract_a0_stats(x: np.ndarray) -> np.ndarray:
    """Extract the 2,046-D A0 statistical baseline feature vector from (T, 270) CSI."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != N_CHANNELS or x.shape[0] < 4:
        raise ValueError(f"Unexpected CSI shape {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError("CSI contains NaN/Inf")

    t_len = x.shape[0]
    mu = x.mean(axis=0, dtype=np.float64).astype(np.float32)
    sd = x.std(axis=0, dtype=np.float64).astype(np.float32)

    q_idx = np.linspace(0, t_len - 1, num=min(256, t_len), dtype=np.int64)
    q25, q75 = np.percentile(x[q_idx], [25, 75], axis=0)
    iqr = (q75 - q25).astype(np.float32)

    dx = np.diff(x, axis=0)
    mad = np.abs(dx).mean(axis=0, dtype=np.float64).astype(np.float32)
    dstd = dx.std(axis=0, dtype=np.float64).astype(np.float32)

    ac = (
        np.mean((x[:-1] - mu) * (x[1:] - mu), axis=0, dtype=np.float64)
        / np.maximum(sd.astype(np.float64) ** 2, 1e-6)
    ).astype(np.float32)
    ac = np.clip(ac, -1.0, 1.0)
    trend = (x[-1] - x[0]).astype(np.float32)

    features = [mu, sd, iqr, mad, dstd, ac, trend]
    for segment in np.array_split(x, 4, axis=0):
        z = segment.mean(axis=0, dtype=np.float64).reshape(N_ANTENNA_PAIRS, N_SUBCARRIERS)
        features.append(z.mean(axis=1, dtype=np.float64).astype(np.float32))
        features.append(z.mean(axis=0, dtype=np.float64).astype(np.float32))

    vec = np.concatenate(features).astype(np.float32)
    if vec.shape != (A0_FEATURE_DIM,) or not np.isfinite(vec).all():
        raise ValueError(f"Invalid A0 feature vector shape={vec.shape}")
    return vec


def _lag_autocorr(xc: np.ndarray, var: np.ndarray, lag: int) -> np.ndarray:
    """Compute clipped lag-k autocorrelation across (T, C) centered signal."""
    ac = np.mean(xc[:-lag] * xc[lag:], axis=0, dtype=np.float64) / np.maximum(var, 1e-6)
    return np.clip(ac, -1.0, 1.0).astype(np.float32)


def _moving_average_valid(xc: np.ndarray, window: int) -> np.ndarray:
    """Fast boxcar moving average along axis 0 via cumulative sum."""
    cs = np.cumsum(xc, axis=0, dtype=np.float64)
    padded = np.vstack([np.zeros((1, xc.shape[1]), dtype=np.float64), cs])
    return ((padded[window:] - padded[:-window]) / float(window)).astype(np.float32)


def _corr_spectrum_stats(mat: np.ndarray) -> tuple[float, float, np.ndarray, float]:
    """Compute off-diagonal corr mean/std, normalized eigenvalues, and effective rank."""
    d = mat.shape[1]
    centered = mat - mat.mean(axis=0, keepdims=True)
    sd = np.maximum(centered.std(axis=0, dtype=np.float64), 1e-6)
    normed = centered / sd
    corr = (normed.T @ normed) / float(mat.shape[0])
    corr = 0.5 * (corr + corr.T)
    np.fill_diagonal(corr, 1.0)
    corr += 1e-6 * np.eye(d, dtype=np.float64)

    off_mask = ~np.eye(d, dtype=bool)
    off_vals = corr[off_mask]
    off_mean = float(off_vals.mean())
    off_std = float(off_vals.std())

    eigvals = np.linalg.eigvalsh(corr)
    eigvals = np.maximum(eigvals[::-1], 0.0)
    eig_sum = max(float(eigvals.sum()), 1e-8)
    probs = eigvals / eig_sum
    nz = probs[probs > 1e-12]
    eff_rank = float(np.exp(-np.sum(nz * np.log(nz))))
    return off_mean, off_std, probs.astype(np.float32), eff_rank


def _agg_spatial(vec_270: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate (270,) feature into (9,) antenna-pair means and (30,) subcarrier means."""
    grid = vec_270.reshape(N_ANTENNA_PAIRS, N_SUBCARRIERS)
    return (
        grid.mean(axis=1, dtype=np.float64).astype(np.float32),
        grid.mean(axis=0, dtype=np.float64).astype(np.float32),
    )


def get_a2_feature_schema() -> dict:
    """Return deterministic feature-group layout for A2 enhanced CSI features."""
    blocks = [
        ("dynamic_per_channel", 6 * N_CHANNELS),
        ("hjorth_spatial_and_quantiles", 2 * (N_ANTENNA_PAIRS + N_SUBCARRIERS) + 25),
        ("multiscale_envelope_std", len(ENVELOPE_WINDOWS) * (N_ANTENNA_PAIRS + N_SUBCARRIERS + 2)),
        (
            "normalized_freq_spectral",
            len(NORM_FREQ_BANDS) * 2 * (N_ANTENNA_PAIRS + N_SUBCARRIERS + 3)
            + 2 * (N_ANTENNA_PAIRS + N_SUBCARRIERS),
        ),
        ("spatial_freq_coherence", N_ANTENNA_PAIRS * 2 + N_ANTENNA_PAIRS * 3 + 7 + 8),
        ("dynamic_quarter_segments", 4 * (N_ANTENNA_PAIRS + N_SUBCARRIERS)),
    ]
    total = sum(size for _, size in blocks)
    return {"total_dim": total, "blocks": dict(blocks)}


A2_FEATURE_DIM = get_a2_feature_schema()["total_dim"]


def extract_a2_features(x: np.ndarray) -> np.ndarray:
    """Extract zero-DC, AGC-normalized dynamic, temporal, spectral, and spatial-coherence features.

    Designed for (256, 270) anti-aliased CSI amplitude tensors. Avoids static DC room
    offsets, recording duration T, and Hz sampling-rate assumptions (uses normalized
    frequencies cycles/step instead).
    """
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != N_CHANNELS or x.shape[0] != TARGET_STEPS:
        raise ValueError(f"Expected ({TARGET_STEPS}, {N_CHANNELS}) array, got {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError("CSI contains NaN/Inf")

    # 1. Per-frame AGC normalization and per-channel temporal centering
    raw_mu = x.mean(axis=0, dtype=np.float64)
    raw_sd = x.std(axis=0, dtype=np.float64)
    cv = (raw_sd / np.maximum(raw_mu, 1e-3)).astype(np.float32)

    frame_mean = np.maximum(x.mean(axis=1, keepdims=True, dtype=np.float64), 1e-3)
    x_agc = (x.astype(np.float64) / frame_mean).astype(np.float32)
    xc = (x_agc - x_agc.mean(axis=0, keepdims=True, dtype=np.float64)).astype(np.float32)

    # 2. Dynamic per-channel stats (6 * 270 = 1,620)
    agc_var = xc.var(axis=0, dtype=np.float64)
    agc_std = np.sqrt(np.maximum(agc_var, 0.0)).astype(np.float32)
    q25, q75 = np.percentile(xc, [25, 75], axis=0)
    agc_iqr = (q75 - q25).astype(np.float32)

    dx = np.diff(xc, axis=0)
    agc_mad = np.abs(dx).mean(axis=0, dtype=np.float64).astype(np.float32)
    agc_ac1 = _lag_autocorr(xc, agc_var, 1)
    agc_ac4 = _lag_autocorr(xc, agc_var, 4)

    feats = [cv, agc_std, agc_iqr, agc_mad, agc_ac1, agc_ac4]

    # 3. Hjorth parameters & global distribution quantiles (78 + 25 = 103)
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

    # 4. Multi-scale moving-average envelope std (3 * 41 = 123)
    for w in ENVELOPE_WINDOWS:
        sm = _moving_average_valid(xc, w)
        sm_std = sm.std(axis=0, dtype=np.float64).astype(np.float32)
        p_mean, s_mean = _agg_spatial(sm_std)
        feats.extend([
            p_mean,
            s_mean,
            np.array([float(sm_std.mean()), float(sm_std.std())], dtype=np.float32),
        ])

    # 5. Normalized-frequency spectral features (420 + 78 = 498)
    fft_power = np.abs(np.fft.rfft(xc.astype(np.float64), axis=0)) ** 2
    ac_power = fft_power[1:, :]  # bins 1..128 correspond to normalized freqs 1/256..128/256
    total_ac = np.maximum(ac_power.sum(axis=0), 1e-8)

    for _, lo, hi in NORM_FREQ_BANDS:
        # Indices in fft_power directly use [lo:hi]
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

    # 6. Spatial-frequency coherence & covariance-rank features (60)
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

    # Cross-antenna-pair coherence over pair-mean signals (256, 9)
    pair_series = xc_grid.mean(axis=2, dtype=np.float64)
    ant_om, ant_osd, ant_eigs, ant_erank = _corr_spectrum_stats(pair_series)
    feats.append(np.array([ant_om, ant_osd], dtype=np.float32))
    feats.append(ant_eigs[:5].astype(np.float32))
    feats.append(np.array([ant_erank], dtype=np.float32))

    # 7. Dynamic quarter-segment variability (4 * 39 = 156)
    for seg in np.array_split(xc, 4, axis=0):
        seg_sd = seg.std(axis=0, dtype=np.float64).astype(np.float32)
        p_mean, s_mean = _agg_spatial(seg_sd)
        feats.extend([p_mean, s_mean])

    vec = np.concatenate(feats).astype(np.float32)
    if vec.shape != (A2_FEATURE_DIM,) or not np.isfinite(vec).all():
        raise ValueError(f"Invalid A2 feature vector shape={vec.shape} (expected {A2_FEATURE_DIM})")
    return vec
