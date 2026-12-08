"""Shared Phase 6 evaluation utilities: exact 1,000-resample group-cluster bootstrap
and stronger independent multilabel activity attackers (Linear, Legacy MLP, Residual Count-Skip MLP).

All original Phase 1-5 files remain untouched. Original Fold 2 is never accessed.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, f1_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from optimization.exp4b_data import ACTIVITY_COLS, BOOT_SEED, PROJECT  # noqa: E402
from optimization.run_exp4b_phase1_to_3 import set_all_seeds  # noqa: E402

EXP6_DIR = PROJECT / "results" / "wimans_exp6_phase6"
EXP6_MODEL_DIR = EXP6_DIR / "models"
EXP6_HIST_DIR = EXP6_DIR / "histories"
EXP6_PRED_DIR = EXP6_DIR / "predictions"
EXP6_METRIC_DIR = EXP6_DIR / "metrics"
EXP6_FIG_DIR = EXP6_DIR / "figures"
EXP6_EMB_DIR = EXP6_DIR / "embeddings"

EXP6_BOOT_REPS = 1000
ATK_SEEDS = (20261127, 20261199)


def exact_binary_ap_fast(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact sklearn-equivalent average precision (tie-safe distinct-threshold curve)."""
    total_pos = int(y_true.sum())
    if total_pos == 0:
        return 0.0
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    s_sorted = y_score[order]
    distinct = np.flatnonzero(np.diff(s_sorted))
    threshold_idxs = np.r_[distinct, y_sorted.size - 1]
    tps = np.cumsum(y_sorted, dtype=np.float64)[threshold_idxs]
    fps = (1.0 + threshold_idxs) - tps
    prec = tps / np.maximum(tps + fps, 1e-12)
    rec = tps / float(total_pos)
    rec_prev = np.r_[0.0, rec[:-1]]
    return float(np.sum((rec - rec_prev) * prec))


def fast_macro_f1_binary(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tp = np.sum((y_true == 1) & (y_pred == 1), axis=0, dtype=np.float64)
    fp = np.sum((y_true == 0) & (y_pred == 1), axis=0, dtype=np.float64)
    fn = np.sum((y_true == 1) & (y_pred == 0), axis=0, dtype=np.float64)
    denom = 2.0 * tp + fp + fn
    f1s = np.where(denom > 0, (2.0 * tp) / np.maximum(denom, 1.0), 0.0)
    return float(np.mean(f1s))


def _gpu_ap_batch(y_b: torch.Tensor, s_b: torch.Tensor) -> torch.Tensor:
    """Fast GPU batch average precision for continuous scores (B, N)."""
    order = torch.argsort(-s_b, dim=1, stable=True)
    ys = torch.gather(y_b, 1, order).float()
    tp = torch.cumsum(ys, dim=1)
    idx = torch.arange(1, ys.shape[1] + 1, device=ys.device, dtype=torch.float32).unsqueeze(0)
    prec = tp / idx
    tot = torch.clamp(ys.sum(dim=1), min=1.0)
    return (prec * ys).sum(dim=1) / tot


def _precompute_boot_draws(groups: np.ndarray, boot_reps: int = EXP6_BOOT_REPS) -> dict:
    uniq_g = np.unique(groups)
    g_to_idx = [np.flatnonzero(groups == g) for g in uniq_g]
    all_eq = all(len(x) == len(g_to_idx[0]) for x in g_to_idx)
    rng = np.random.default_rng(BOOT_SEED)
    picked = rng.integers(0, len(uniq_g), size=(boot_reps, len(uniq_g)))
    return {"g_to_idx": g_to_idx, "all_eq": all_eq, "picked": picked}


def _boot_group_weights(g_to_idx: List[np.ndarray], picked: np.ndarray) -> np.ndarray:
    n_groups = len(g_to_idx)
    return np.vstack([np.bincount(picked[b], minlength=n_groups) for b in range(picked.shape[0])]).astype(np.float64)


def _exact_discrete_boot_col_ap(
    y_col: np.ndarray,
    s_col: np.ndarray,
    g_to_idx: List[np.ndarray],
    W: np.ndarray,
) -> np.ndarray:
    """Exact tie-safe bootstrap AP for discrete/low-cardinality scores via group histograms."""
    n_groups = len(g_to_idx)
    uniq_inc, inv_inc = np.unique(s_col, return_inverse=True)
    u_cnt = len(uniq_inc)
    inv = (u_cnt - 1) - inv_inc  # descending score bins 0..u_cnt-1
    pos_g = np.zeros((n_groups, u_cnt), dtype=np.float64)
    tot_g = np.zeros((n_groups, u_cnt), dtype=np.float64)
    for g_i, idx_g in enumerate(g_to_idx):
        bins_g = inv[idx_g]
        tot_g[g_i] = np.bincount(bins_g, minlength=u_cnt)
        pos_g[g_i] = np.bincount(bins_g, weights=y_col[idx_g], minlength=u_cnt)
    pos_b = W @ pos_g
    tot_b = W @ tot_g
    tps_b = np.cumsum(pos_b, axis=1)
    cum_tot_b = np.cumsum(tot_b, axis=1)
    tot_pos_b = tps_b[:, -1:]
    prec = tps_b / np.maximum(cum_tot_b, 1e-12)
    d_rec = pos_b / np.maximum(tot_pos_b, 1.0)
    ap = np.sum(d_rec * prec, axis=1)
    return np.where(tot_pos_b[:, 0] > 0, ap, 0.0)


def _exact_boot_macro_f1(
    y_true: np.ndarray,
    preds: np.ndarray,
    g_to_idx: List[np.ndarray],
    W: np.ndarray,
) -> np.ndarray:
    """Exact vectorized group-cluster bootstrap calibrated macro-F1."""
    n_groups = len(g_to_idx)
    tp_g = np.zeros((n_groups, 9), dtype=np.float64)
    fp_g = np.zeros((n_groups, 9), dtype=np.float64)
    fn_g = np.zeros((n_groups, 9), dtype=np.float64)
    for g_i, idx_g in enumerate(g_to_idx):
        yt = y_true[idx_g]
        pr = preds[idx_g]
        tp_g[g_i] = np.sum((yt == 1) & (pr == 1), axis=0, dtype=np.float64)
        fp_g[g_i] = np.sum((yt == 0) & (pr == 1), axis=0, dtype=np.float64)
        fn_g[g_i] = np.sum((yt == 1) & (pr == 0), axis=0, dtype=np.float64)
    tp_b = W @ tp_g
    fp_b = W @ fp_g
    fn_b = W @ fn_g
    denom = 2.0 * tp_b + fp_b + fn_b
    f1s = np.where(denom > 0.0, (2.0 * tp_b) / np.maximum(denom, 1.0), 0.0)
    return np.mean(f1s, axis=1)


def _exact_discrete_boot_micro_ap(
    y_true: np.ndarray,
    probs: np.ndarray,
    g_to_idx: List[np.ndarray],
    W: np.ndarray,
) -> np.ndarray:
    """Exact tie-safe bootstrap micro-AP across all 9 classes for discrete/low-cardinality scores."""
    n_groups = len(g_to_idx)
    s_flat = probs.ravel()
    y_flat = y_true.ravel()
    uniq_inc, inv_inc = np.unique(s_flat, return_inverse=True)
    u_cnt = len(uniq_inc)
    inv_mat = ((u_cnt - 1) - inv_inc).reshape(probs.shape)
    pos_g = np.zeros((n_groups, u_cnt), dtype=np.float64)
    tot_g = np.zeros((n_groups, u_cnt), dtype=np.float64)
    for g_i, idx_g in enumerate(g_to_idx):
        bins_g = inv_mat[idx_g].ravel()
        tot_g[g_i] = np.bincount(bins_g, minlength=u_cnt)
        pos_g[g_i] = np.bincount(bins_g, weights=y_true[idx_g].ravel(), minlength=u_cnt)
    pos_b = W @ pos_g
    tot_b = W @ tot_g
    tps_b = np.cumsum(pos_b, axis=1)
    cum_tot_b = np.cumsum(tot_b, axis=1)
    tot_pos_b = tps_b[:, -1:]
    prec = tps_b / np.maximum(cum_tot_b, 1e-12)
    d_rec = pos_b / np.maximum(tot_pos_b, 1.0)
    ap = np.sum(d_rec * prec, axis=1)
    return np.where(tot_pos_b[:, 0] > 0, ap, 0.0)


def precompute_ref_boot_arrays(
    ref_res: Tuple[np.ndarray, np.ndarray],
    y_true: np.ndarray,
    groups: np.ndarray,
    boot_reps: int = EXP6_BOOT_REPS,
) -> Tuple[np.ndarray, np.ndarray]:
    """Precompute exact 1,000-resample bootstrap arrays for a reference baseline once."""
    bdata = _precompute_boot_draws(groups, boot_reps)
    picked = bdata["picked"]
    g_to_idx = bdata["g_to_idx"]
    rp, rpr = ref_res
    W = _boot_group_weights(g_to_idx, picked)
    r_f1 = _exact_boot_macro_f1(y_true, rpr, g_to_idx, W)

    has_heavy_ties = len(np.unique(rp[:, 0])) < 64
    if has_heavy_ties:
        cols = [_exact_discrete_boot_col_ap(y_true[:, j], rp[:, j], g_to_idx, W) for j in range(9)]
        r_map = np.mean(np.stack(cols, axis=0), axis=0)
        return r_map, r_f1

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda" and bdata["all_eq"]:
        g_mat = torch.from_numpy(np.stack(g_to_idx, axis=0)).to(dev)
        yt_t = torch.from_numpy(y_true.astype(np.int64)).to(dev)
        pt_t = torch.from_numpy(rp.astype(np.float32)).to(dev)
        n_samp = y_true.shape[0]
        r_map = np.empty(boot_reps, dtype=np.float64)
        chunk = 50
        for s in range(0, boot_reps, chunk):
            e = min(boot_reps, s + chunk)
            pk_t = torch.from_numpy(picked[s:e]).to(dev)
            idx_b = g_mat[pk_t].reshape(e - s, -1)
            yb = yt_t[idx_b]
            pb = pt_t[idx_b]
            map_b = _gpu_ap_batch(yb.permute(0, 2, 1).reshape(-1, n_samp), pb.permute(0, 2, 1).reshape(-1, n_samp)).view(e - s, 9).mean(dim=1)
            r_map[s:e] = map_b.cpu().numpy()
        return r_map, r_f1

    r_map = np.empty(boot_reps, dtype=np.float64)
    for b in range(boot_reps):
        idx = np.concatenate([g_to_idx[p] for p in picked[b]])
        yb = y_true[idx]
        r_map[b] = float(np.mean([exact_binary_ap_fast(yb[:, j], rp[idx, j]) for j in range(9)]))
    return r_map, r_f1


def compute_multilabel_metrics_and_boot1000(
    y_true: np.ndarray,
    probs: np.ndarray,
    preds: np.ndarray,
    groups: np.ndarray,
    ref_true_res: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ref_pred_res: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    boot_reps: int = EXP6_BOOT_REPS,
    precomp_ref_true_boot: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    precomp_ref_pred_boot: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> dict:
    """Compute exact multilabel AUPRC/F1 metrics + fast GPU 1,000-resample group-cluster bootstrap 95% CIs."""
    aps = [float(average_precision_score(y_true[:, j], probs[:, j])) for j in range(9)]
    macro_ap = float(np.mean(aps))
    micro_ap = float(average_precision_score(y_true.ravel(), probs.ravel()))
    cal_f1s = [float(f1_score(y_true[:, j], preds[:, j], zero_division=0)) for j in range(9)]
    macro_f1 = float(np.mean(cal_f1s))

    bdata = _precompute_boot_draws(groups, boot_reps)
    picked = bdata["picked"]
    g_to_idx = bdata["g_to_idx"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    boot_macro_ap = np.empty(boot_reps, dtype=np.float64)
    boot_micro_ap = np.empty(boot_reps, dtype=np.float64)
    boot_macro_f1 = np.empty(boot_reps, dtype=np.float64)
    d_true_ap = np.empty(boot_reps, dtype=np.float64)
    d_pred_ap = np.empty(boot_reps, dtype=np.float64)
    d_true_f1 = np.empty(boot_reps, dtype=np.float64)
    d_pred_f1 = np.empty(boot_reps, dtype=np.float64)

    # Check if score matrix has heavy discrete ties (e.g., count-only surfaces)
    has_heavy_ties = len(np.unique(probs[:, 0])) < 64
    if has_heavy_ties:
        W = _boot_group_weights(g_to_idx, picked)
        cols = [_exact_discrete_boot_col_ap(y_true[:, j], probs[:, j], g_to_idx, W) for j in range(9)]
        boot_macro_ap = np.mean(np.stack(cols, axis=0), axis=0)
        if len(np.unique(probs.ravel())) <= 512:
            boot_micro_ap = _exact_discrete_boot_micro_ap(y_true, probs, g_to_idx, W)
        else:
            for b in range(boot_reps):
                idx = np.concatenate([g_to_idx[p] for p in picked[b]])
                boot_micro_ap[b] = exact_binary_ap_fast(y_true[idx].ravel(), probs[idx].ravel())
        boot_macro_f1 = _exact_boot_macro_f1(y_true, preds, g_to_idx, W)
    elif dev.type == "cuda" and bdata["all_eq"]:
        W = _boot_group_weights(g_to_idx, picked)
        boot_macro_f1 = _exact_boot_macro_f1(y_true, preds, g_to_idx, W)
        g_mat = torch.from_numpy(np.stack(g_to_idx, axis=0)).to(dev)
        yt_t = torch.from_numpy(y_true.astype(np.int64)).to(dev)
        pt_t = torch.from_numpy(probs.astype(np.float32)).to(dev)
        n_samp = y_true.shape[0]
        chunk = 50
        for s in range(0, boot_reps, chunk):
            e = min(boot_reps, s + chunk)
            pk_t = torch.from_numpy(picked[s:e]).to(dev)
            idx_b = g_mat[pk_t].reshape(e - s, -1)
            yb = yt_t[idx_b]
            pb = pt_t[idx_b]
            map_b = _gpu_ap_batch(yb.permute(0, 2, 1).reshape(-1, n_samp), pb.permute(0, 2, 1).reshape(-1, n_samp)).view(e - s, 9).mean(dim=1)
            miap_b = _gpu_ap_batch(yb.reshape(e - s, -1), pb.reshape(e - s, -1))
            boot_macro_ap[s:e] = map_b.cpu().numpy()
            boot_micro_ap[s:e] = miap_b.cpu().numpy()
    else:
        for b in range(boot_reps):
            idx = np.concatenate([g_to_idx[p] for p in picked[b]])
            yb = y_true[idx]
            pb = probs[idx]
            prb = preds[idx]
            boot_macro_ap[b] = float(np.mean([exact_binary_ap_fast(yb[:, j], pb[:, j]) for j in range(9)]))
            boot_micro_ap[b] = exact_binary_ap_fast(yb.ravel(), pb.ravel())
            boot_macro_f1[b] = fast_macro_f1_binary(yb, prb)

    if ref_true_res is not None:
        if precomp_ref_true_boot is not None:
            rt_map_arr, rt_f1_arr = precomp_ref_true_boot
        else:
            rt_p, rt_pr = ref_true_res
            rt_map_arr = np.empty(boot_reps, dtype=np.float64)
            rt_f1_arr = np.empty(boot_reps, dtype=np.float64)
            for b in range(boot_reps):
                idx = np.concatenate([g_to_idx[p] for p in picked[b]])
                yb = y_true[idx]
                rt_map_arr[b] = float(np.mean([exact_binary_ap_fast(yb[:, j], rt_p[idx, j]) for j in range(9)]))
                rt_f1_arr[b] = fast_macro_f1_binary(yb, rt_pr[idx])
        d_true_ap = boot_macro_ap - rt_map_arr
        d_true_f1 = boot_macro_f1 - rt_f1_arr

    if ref_pred_res is not None:
        if precomp_ref_pred_boot is not None:
            rp_map_arr, rp_f1_arr = precomp_ref_pred_boot
        else:
            rp_p, rp_pr = ref_pred_res
            rp_map_arr = np.empty(boot_reps, dtype=np.float64)
            rp_f1_arr = np.empty(boot_reps, dtype=np.float64)
            for b in range(boot_reps):
                idx = np.concatenate([g_to_idx[p] for p in picked[b]])
                yb = y_true[idx]
                rp_map_arr[b] = float(np.mean([exact_binary_ap_fast(yb[:, j], rp_p[idx, j]) for j in range(9)]))
                rp_f1_arr[b] = fast_macro_f1_binary(yb, rp_pr[idx])
        d_pred_ap = boot_macro_ap - rp_map_arr
        d_pred_f1 = boot_macro_f1 - rp_f1_arr

    out = {
        "boot_reps": int(boot_reps),
        "aps": aps,
        "cal_f1s": cal_f1s,
        "macro_auprc": macro_ap,
        "macro_auprc_ci95_low": float(np.percentile(boot_macro_ap, 2.5)),
        "macro_auprc_ci95_high": float(np.percentile(boot_macro_ap, 97.5)),
        "micro_auprc": micro_ap,
        "micro_auprc_ci95_low": float(np.percentile(boot_micro_ap, 2.5)),
        "micro_auprc_ci95_high": float(np.percentile(boot_micro_ap, 97.5)),
        "calibrated_macro_f1": macro_f1,
        "calibrated_f1_ci95_low": float(np.percentile(boot_macro_f1, 2.5)),
        "calibrated_f1_ci95_high": float(np.percentile(boot_macro_f1, 97.5)),
    }
    if ref_true_res is not None:
        rt_p, rt_pr = ref_true_res
        rt_map0 = float(np.mean([average_precision_score(y_true[:, j], rt_p[:, j]) for j in range(9)]))
        rt_miap0 = float(average_precision_score(y_true.ravel(), rt_p.ravel()))
        rt_mf10 = fast_macro_f1_binary(y_true, rt_pr)
        out.update(
            {
                "delta_macro_auprc_vs_true_count": macro_ap - rt_map0,
                "delta_true_ap_ci95_low": float(np.percentile(d_true_ap, 2.5)),
                "delta_true_ap_ci95_high": float(np.percentile(d_true_ap, 97.5)),
                "delta_true_ap_frac_gt_0": float((d_true_ap > 0).mean()),
                "delta_micro_auprc_vs_true_count": micro_ap - rt_miap0,
                "delta_f1_vs_true_count": macro_f1 - rt_mf10,
            }
        )
    if ref_pred_res is not None:
        rp_p, rp_pr = ref_pred_res
        rp_map0 = float(np.mean([average_precision_score(y_true[:, j], rp_p[:, j]) for j in range(9)]))
        rp_miap0 = float(average_precision_score(y_true.ravel(), rp_p.ravel()))
        rp_mf10 = fast_macro_f1_binary(y_true, rp_pr)
        out.update(
            {
                "delta_macro_auprc_vs_pred_count": macro_ap - rp_map0,
                "delta_pred_ap_ci95_low": float(np.percentile(d_pred_ap, 2.5)),
                "delta_pred_ap_ci95_high": float(np.percentile(d_pred_ap, 97.5)),
                "delta_pred_ap_frac_gt_0": float((d_pred_ap > 0).mean()),
                "delta_micro_auprc_vs_pred_count": micro_ap - rp_miap0,
                "delta_f1_vs_pred_count": macro_f1 - rp_mf10,
            }
        )
    return out


class LinearAttacker(nn.Module):
    def __init__(self, in_dim: int, n_out: int = 9) -> None:
        super().__init__()
        self.net = nn.Linear(in_dim, n_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LegacyMLPAttacker(nn.Module):
    def __init__(self, in_dim: int, n_out: int = 9) -> None:
        super().__init__()
        h = 128 if in_dim <= 256 else 192
        self.net = nn.Sequential(
            nn.Linear(in_dim, h),
            nn.LayerNorm(h),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(h, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(64, n_out),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ResMLPCountSkipAttacker(nn.Module):
    """Strong residual attacker with a dedicated linear skip connection from count inputs.

    Prevents noisy/high-dimensional latent channels from diluting the disclosed count-only
    baseline path, so adding uninformative representations does not drop below count-only.
    """

    def __init__(self, count_dim: int, repr_dim: int, n_out: int = 9) -> None:
        super().__init__()
        self.count_dim = int(count_dim)
        self.repr_dim = int(repr_dim)
        in_tot = self.count_dim + self.repr_dim
        self.count_skip = nn.Linear(self.count_dim, n_out) if self.count_dim > 0 else None
        h = 192 if in_tot <= 256 else 256
        self.res_net = nn.Sequential(
            nn.Linear(in_tot, h),
            nn.LayerNorm(h),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(h, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(128, n_out),
        )
        # Initialize residual final layer small so count_skip anchors optimization cleanly
        nn.init.zeros_(self.res_net[-1].weight)
        nn.init.zeros_(self.res_net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res_out = self.res_net(x)
        if self.count_skip is not None:
            return self.count_skip(x[:, : self.count_dim]) + res_out
        return res_out


def train_and_predict_strong_attacker_fold(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    g_tr: np.ndarray,
    x_va: np.ndarray,
    attacker_type: str,
    count_dim: int,
    device: torch.device,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Train attacker strictly on training fold with group-disjoint inner validation."""
    set_all_seeds(seed)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
    in_tr_pos, in_va_pos = next(gss.split(x_tr, y_tr, groups=g_tr))

    scaler = StandardScaler()
    x_itr = scaler.fit_transform(x_tr[in_tr_pos]).astype(np.float32)
    x_iva = scaler.transform(x_tr[in_va_pos]).astype(np.float32)
    x_ova = scaler.transform(x_va).astype(np.float32)

    y_itr = y_tr[in_tr_pos].astype(np.float32)
    y_iva = y_tr[in_va_pos].astype(np.float32)
    repr_dim = x_itr.shape[1] - count_dim

    if attacker_type == "linear":
        model: nn.Module = LinearAttacker(x_itr.shape[1]).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=1e-2)
        max_ep, patience = 65, 12
    elif attacker_type == "mlp_legacy":
        model = LegacyMLPAttacker(x_itr.shape[1]).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=2e-2)
        max_ep, patience = 65, 12
    elif attacker_type == "res_mlp_strong":
        model = ResMLPCountSkipAttacker(count_dim=count_dim, repr_dim=repr_dim).to(device)
        # Lighter weight decay on count_skip so disclosed count baseline is strictly preserved
        if model.count_skip is not None:
            opt = torch.optim.AdamW(
                [
                    {"params": model.count_skip.parameters(), "lr": 5e-3, "weight_decay": 1e-4},
                    {"params": model.res_net.parameters(), "lr": 2e-3, "weight_decay": 3e-2},
                ]
            )
        else:
            opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=2e-2)
        max_ep, patience = 70, 14
    else:
        raise ValueError(f"Unknown attacker_type={attacker_type!r}")

    x_itr_t = torch.from_numpy(x_itr).to(device)
    y_itr_t = torch.from_numpy(y_itr).to(device)
    x_iva_t = torch.from_numpy(x_iva).to(device)
    y_iva_t = torch.from_numpy(y_iva).to(device)
    x_ova_t = torch.from_numpy(x_ova).to(device)

    best_loss = float("inf")
    best_state = None
    best_iva_probs = None
    bad = 0
    bsz = 256

    for _ in range(max_ep):
        model.train()
        perm = torch.randperm(x_itr_t.shape[0], device=device)
        for s in range(0, x_itr_t.shape[0], bsz):
            idx = perm[s : s + bsz]
            logits = model(x_itr_t[idx])
            loss = F.binary_cross_entropy_with_logits(logits, y_itr_t[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

        model.eval()
        with torch.inference_mode():
            iva_logits = model(x_iva_t)
            vloss = float(F.binary_cross_entropy_with_logits(iva_logits, y_iva_t).item())
            iva_probs = torch.sigmoid(iva_logits).cpu().numpy()

        if vloss < best_loss - 1e-5:
            best_loss = vloss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_iva_probs = iva_probs
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    assert best_state is not None and best_iva_probs is not None
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    with torch.inference_mode():
        ova_probs = torch.sigmoid(model(x_ova_t)).cpu().numpy()

    thresholds = np.full(9, 0.5, dtype=np.float32)
    cand_grid = np.linspace(0.15, 0.75, 13, dtype=np.float32)
    yt_pos = y_iva[:, :, None] == 1  # (N, 9, 1)
    pr_hit = best_iva_probs[:, :, None] >= cand_grid[None, None, :]  # (N, 9, 13)
    tp = np.sum(yt_pos & pr_hit, axis=0, dtype=np.float64)
    fp = np.sum((~yt_pos) & pr_hit, axis=0, dtype=np.float64)
    fn = np.sum(yt_pos & (~pr_hit), axis=0, dtype=np.float64)
    denom = 2.0 * tp + fp + fn
    f1_mat = np.where(denom > 0.0, (2.0 * tp) / np.maximum(denom, 1.0), 0.0)
    pos_counts = np.sum(y_iva > 0.5, axis=0)
    best_th_idx = np.argmax(f1_mat, axis=1)
    for j in range(9):
        if pos_counts[j] > 0:
            thresholds[j] = float(cand_grid[best_th_idx[j]])

    return ova_probs, thresholds


def run_same_encoder_heldout_inner_cv(
    m6: pd.DataFrame,
    get_fold_xy,  # callable(fold_k: int) -> Tuple[np.ndarray, int] returning (X_all [7524, D], count_dim)
    attacker_types: Tuple[str, ...],
    atk_seeds: Tuple[int, ...],
    device: torch.device,
    inner_splits: int = 4,
) -> Dict[Tuple[str, int], Tuple[np.ndarray, np.ndarray]]:
    """Zero-encoder-overlap, coordinate-aligned sensitivity check.

    For each outer fold k, restricts strictly to held-out occupied samples (cv_fold == k, occ > 0)
    encoded by frozen encoder_k, and evaluates GroupKFold(inner_splits) inside those held-out groups.
    """
    y_count = m6["number_of_users"].to_numpy(dtype=np.int64)
    y_act = m6[ACTIVITY_COLS].to_numpy(dtype=np.int64)
    cv_fold = m6["cv_fold"].to_numpy(dtype=np.int64)
    groups = m6["group_id"].to_numpy(dtype=np.int64)
    occ_mask = y_count > 0
    occ_idx = np.flatnonzero(occ_mask)
    assert len(occ_idx) == 7128

    results: Dict[Tuple[str, int], Tuple[np.ndarray, np.ndarray]] = {}
    for atype in attacker_types:
        for seed in atk_seeds:
            oof_probs = np.zeros((len(occ_idx), 9), dtype=np.float32)
            oof_preds = np.zeros((len(occ_idx), 9), dtype=np.int64)
            for k in range(6):
                X_full, count_dim = get_fold_xy(k)
                outer_va_abs = np.flatnonzero((cv_fold == k) & occ_mask)
                outer_va_pos_in_occ = np.flatnonzero(cv_fold[occ_idx] == k)
                gkf = GroupKFold(n_splits=min(inner_splits, len(np.unique(groups[outer_va_abs]))))
                X_va = X_full[outer_va_abs]
                Y_va = y_act[outer_va_abs]
                G_va = groups[outer_va_abs]
                for in_i, (itr_rel, iva_rel) in enumerate(gkf.split(X_va, Y_va, groups=G_va)):
                    ipr, ith = train_and_predict_strong_attacker_fold(
                        x_tr=X_va[itr_rel],
                        y_tr=Y_va[itr_rel],
                        g_tr=G_va[itr_rel],
                        x_va=X_va[iva_rel],
                        attacker_type=atype,
                        count_dim=count_dim,
                        device=device,
                        seed=seed + k * 97 + in_i * 13,
                    )
                    dst_pos = outer_va_pos_in_occ[iva_rel]
                    oof_probs[dst_pos] = ipr
                    oof_preds[dst_pos] = (ipr >= ith[None, :]).astype(np.int64)
            results[(atype, seed)] = (oof_probs, oof_preds)
    return results


def run_6fold_attacker_eval(
    m6: pd.DataFrame,
    get_fold_xy,  # callable(fold_k: int) -> Tuple[np.ndarray, int] returning (X_all [7524, D], count_dim)
    attacker_types: Tuple[str, ...],
    atk_seeds: Tuple[int, ...],
    device: torch.device,
) -> Dict[Tuple[str, int], Tuple[np.ndarray, np.ndarray]]:
    """Evaluate 6-fold group-disjoint attackers over occ>0 (n=7,128) for given types and seeds."""
    y_count = m6["number_of_users"].to_numpy(dtype=np.int64)
    y_act = m6[ACTIVITY_COLS].to_numpy(dtype=np.int64)
    cv_fold = m6["cv_fold"].to_numpy(dtype=np.int64)
    groups = m6["group_id"].to_numpy(dtype=np.int64)
    occ_mask = y_count > 0
    occ_idx = np.flatnonzero(occ_mask)
    assert len(occ_idx) == 7128

    results: Dict[Tuple[str, int], Tuple[np.ndarray, np.ndarray]] = {}
    for atype in attacker_types:
        for seed in atk_seeds:
            oof_probs = np.zeros((len(occ_idx), 9), dtype=np.float32)
            oof_preds = np.zeros((len(occ_idx), 9), dtype=np.int64)
            for k in range(6):
                X_full, count_dim = get_fold_xy(k)
                tr_mask = (cv_fold != k) & occ_mask
                va_mask = (cv_fold == k) & occ_mask
                va_pos_in_occ = np.flatnonzero(cv_fold[occ_idx] == k)
                va_probs, th = train_and_predict_strong_attacker_fold(
                    x_tr=X_full[tr_mask],
                    y_tr=y_act[tr_mask],
                    g_tr=groups[tr_mask],
                    x_va=X_full[va_mask],
                    attacker_type=atype,
                    count_dim=count_dim,
                    device=device,
                    seed=seed + k * 17,
                )
                oof_probs[va_pos_in_occ] = va_probs
                oof_preds[va_pos_in_occ] = (va_probs >= th[None, :]).astype(np.int64)
            results[(atype, seed)] = (oof_probs, oof_preds)
    return results
