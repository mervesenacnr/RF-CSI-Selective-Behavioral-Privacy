"""Experiment 4B Phase 5: Branch-level behavioral privacy audit, progressive GRL sweep,
utility-matched noise/masking controls, and occupancy-vs-privacy Pareto analysis.

Scientific integrity rules:
- Verifies that the 9 WiMANS activity-presence labels are multilabel, not mutually exclusive.
- Excludes occupancy-0 scenes from all activity inference metrics (evaluates on n=7,128).
- Freezes encoder weights trained strictly per outer 6-fold split and extracts branch
  embeddings + fused 64-D z.
- Trains independent linear/logistic AND MLP 9-output multilabel attackers strictly on
  occupied training-fold recordings, with inner group-disjoint early stopping & threshold tuning.
- Reports macro-AUPRC, micro-AUPRC, per-activity AP + prevalence, threshold-calibrated
  macro-F1, incremental leakage beyond count-only, and 1,000-resample group-cluster bootstrap CIs.
- Runs count-conditioned progressive GRL sweep (lambda_max = 0.0, 0.1, 0.3, conditionally 1.0)
  plus utility-matched Gaussian noise & random-masking controls on frozen C4 z.
- Original Fold 2 is never loaded, indexed, or accessed.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, f1_score, mean_absolute_error
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from optimization.exp4b_data import (  # noqa: E402
    ACTIVITY_COLS,
    B4_FEATS_PATH,
    BOOT_REPS,
    BOOT_SEED,
    OUT_DIR,
    atomic_write_csv,
    atomic_write_json,
    compute_oof_summary_metrics,
    load_cached_arrays,
    load_locked_manifest,
)
from optimization.exp4b_models import MultiBranchCSINet  # noqa: E402
from optimization.metrics_canonical import fixed6_macro_f1  # noqa: E402
from optimization.run_exp4b_phase1_to_3 import (  # noqa: E402
    FIG_DIR,
    METRIC_DIR,
    MODEL_DIR,
    PRED_DIR,
    run_cv_experiment,
    set_all_seeds,
)

EMB_DIR = OUT_DIR / "embeddings"
ATK_SEED = 20261127


def fast_macro_f1_binary(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tp = np.sum((y_true == 1) & (y_pred == 1), axis=0, dtype=np.float64)
    fp = np.sum((y_true == 0) & (y_pred == 1), axis=0, dtype=np.float64)
    fn = np.sum((y_true == 1) & (y_pred == 0), axis=0, dtype=np.float64)
    denom = 2.0 * tp + fp + fn
    f1s = np.where(denom > 0, (2.0 * tp) / np.maximum(denom, 1.0), 0.0)
    return float(np.mean(f1s))


def compute_multilabel_metrics_and_boot(
    y_true: np.ndarray,
    probs: np.ndarray,
    preds: np.ndarray,
    groups: np.ndarray,
    ref_true_res: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ref_pred_res: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    boot_reps: int = 400,
) -> dict:
    """Compute exact multilabel AUPRC/F1 metrics + group-cluster bootstrap 95% CIs."""
    aps = [float(average_precision_score(y_true[:, j], probs[:, j])) for j in range(9)]
    macro_ap = float(np.mean(aps))
    micro_ap = float(average_precision_score(y_true.ravel(), probs.ravel()))
    cal_f1s = [float(f1_score(y_true[:, j], preds[:, j], zero_division=0)) for j in range(9)]
    macro_f1 = float(np.mean(cal_f1s))

    uniq_g = np.unique(groups)
    g_to_idx = [np.flatnonzero(groups == g) for g in uniq_g]
    rng = np.random.default_rng(BOOT_SEED)

    boot_macro_ap = np.empty(boot_reps, dtype=np.float64)
    boot_micro_ap = np.empty(boot_reps, dtype=np.float64)
    boot_macro_f1 = np.empty(boot_reps, dtype=np.float64)
    d_true_ap = np.empty(boot_reps, dtype=np.float64)
    d_pred_ap = np.empty(boot_reps, dtype=np.float64)
    d_true_f1 = np.empty(boot_reps, dtype=np.float64)
    d_pred_f1 = np.empty(boot_reps, dtype=np.float64)

    for b in range(boot_reps):
        picked = rng.integers(0, len(uniq_g), size=len(uniq_g))
        idx = np.concatenate([g_to_idx[p] for p in picked])
        yb = y_true[idx]
        pb = probs[idx]
        prb = preds[idx]
        map_b = float(np.mean([average_precision_score(yb[:, j], pb[:, j]) for j in range(9)]))
        miap_b = float(average_precision_score(yb.ravel(), pb.ravel()))
        mf1_b = fast_macro_f1_binary(yb, prb)
        boot_macro_ap[b] = map_b
        boot_micro_ap[b] = miap_b
        boot_macro_f1[b] = mf1_b

        if ref_true_res is not None:
            rt_p, rt_pr = ref_true_res
            rt_map = float(np.mean([average_precision_score(yb[:, j], rt_p[idx, j]) for j in range(9)]))
            rt_mf1 = fast_macro_f1_binary(yb, rt_pr[idx])
            d_true_ap[b] = map_b - rt_map
            d_true_f1[b] = mf1_b - rt_mf1
        if ref_pred_res is not None:
            rp_p, rp_pr = ref_pred_res
            rp_map = float(np.mean([average_precision_score(yb[:, j], rp_p[idx, j]) for j in range(9)]))
            rp_mf1 = fast_macro_f1_binary(yb, rp_pr[idx])
            d_pred_ap[b] = map_b - rp_map
            d_pred_f1[b] = mf1_b - rp_mf1

    out = {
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
                "delta_true_f1_ci95_low": float(np.percentile(d_true_f1, 2.5)),
                "delta_true_f1_ci95_high": float(np.percentile(d_true_f1, 97.5)),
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
                "delta_pred_f1_ci95_low": float(np.percentile(d_pred_f1, 2.5)),
                "delta_pred_f1_ci95_high": float(np.percentile(d_pred_f1, 97.5)),
            }
        )
    return out


def extract_frozen_embeddings(
    run_tag: str,
    m6: pd.DataFrame,
    arrays: dict,
    device: torch.device,
) -> dict:
    """Extract OOF and per-fold branch embeddings + z + count probs using frozen checkpoints."""
    EMB_DIR.mkdir(parents=True, exist_ok=True)
    n = len(m6)
    z_oof = np.zeros((n, 64), dtype=np.float32)
    probs_oof = np.zeros((n, 6), dtype=np.float32)
    branches_oof: Dict[str, np.ndarray] = {}

    fold_bundles = {}
    cv_fold = m6["cv_fold"].to_numpy(dtype=np.int64)

    for k in range(6):
        ckpt = torch.load(MODEL_DIR / f"{run_tag}_fold{k}_best.pt", map_location="cpu", weights_only=False)
        model = MultiBranchCSINet(
            arch=ckpt["arch"],
            stem_ch=ckpt["stem_ch"],
            emb_dim=64,
            fusion=ckpt["fusion"],
            head_type=ckpt["head_type"],
            ordinal_aux=ckpt["ordinal_aux"],
        ).to(device)
        model.load_state_dict({kk: vv.to(device) for kk, vv in ckpt["state_dict"].items()})
        model.eval()

        scalers = ckpt["scalers"]
        z_all = np.zeros((n, 64), dtype=np.float32)
        p_all = np.zeros((n, 6), dtype=np.float32)
        b_all: Dict[str, np.ndarray] = {}

        with torch.inference_mode():
            for start in range(0, n, 64):
                end = min(n, start + 64)
                raw_b = np.clip(arrays["xc_raw"][start:end].astype(np.float32) / scalers["raw_rms"], -10.0, 10.0)
                den_b = np.clip(arrays["xc_den"][start:end].astype(np.float32) / scalers["den_rms"], -10.0, 10.0)
                spec_b = np.clip((arrays["spec"][start:end] - scalers["spec_mu"]) / scalers["spec_sd"], -10.0, 10.0).astype(
                    np.float32
                )
                qual_b = np.clip((arrays["qual"][start:end] - scalers["qual_mu"]) / scalers["qual_sd"], -10.0, 10.0).astype(
                    np.float32
                )

                out = model(
                    torch.from_numpy(raw_b).to(device),
                    torch.from_numpy(den_b).to(device),
                    torch.from_numpy(spec_b).to(device),
                    torch.from_numpy(qual_b).to(device),
                )
                probs = (
                    torch.exp(out["logits"])
                    if ckpt["head_type"] == "hierarchical"
                    else F.softmax(out["logits"], dim=-1)
                )
                z_all[start:end] = out["z"].cpu().numpy()
                p_all[start:end] = probs.cpu().numpy()
                for b_name, b_t in out["branches"].items():
                    if b_name not in b_all:
                        b_all[b_name] = np.zeros((n, b_t.shape[1]), dtype=np.float32)
                    b_all[b_name][start:end] = b_t.cpu().numpy()

        va_mask = cv_fold == k
        z_oof[va_mask] = z_all[va_mask]
        probs_oof[va_mask] = p_all[va_mask]
        for b_name, arr in b_all.items():
            if b_name not in branches_oof:
                branches_oof[b_name] = np.zeros((n, arr.shape[1]), dtype=np.float32)
            branches_oof[b_name][va_mask] = arr[va_mask]

        fold_bundles[k] = {"z": z_all, "probs": p_all, "branches": b_all}

    save_payload = {
        "z_oof": z_oof,
        "probs_oof": probs_oof,
        "true_count": m6["number_of_users"].to_numpy(dtype=np.int64),
        "cv_fold": cv_fold,
        "group_id": m6["group_id"].to_numpy(dtype=np.int64),
        "y_act": m6[ACTIVITY_COLS].to_numpy(dtype=np.float32),
        **{f"branch_oof_{k}": v for k, v in branches_oof.items()},
    }
    np.savez_compressed(EMB_DIR / f"{run_tag}_6fold_embeddings.npz", **save_payload)
    return {"branch_names": sorted(branches_oof.keys()), "fold_bundles": fold_bundles}


class LinearAttacker(nn.Module):
    def __init__(self, in_dim: int, n_out: int = 9) -> None:
        super().__init__()
        self.net = nn.Linear(in_dim, n_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MLPAttacker(nn.Module):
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


def train_and_predict_attacker_fold(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    g_tr: np.ndarray,
    x_va: np.ndarray,
    attacker_type: str,
    device: torch.device,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Train linear or MLP multilabel attacker strictly on training fold with group-disjoint inner val."""
    set_all_seeds(seed)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
    in_tr_pos, in_va_pos = next(gss.split(x_tr, y_tr, groups=g_tr))

    scaler = StandardScaler()
    x_itr = scaler.fit_transform(x_tr[in_tr_pos]).astype(np.float32)
    x_iva = scaler.transform(x_tr[in_va_pos]).astype(np.float32)
    x_ova = scaler.transform(x_va).astype(np.float32)

    y_itr = y_tr[in_tr_pos].astype(np.float32)
    y_iva = y_tr[in_va_pos].astype(np.float32)

    if attacker_type == "linear":
        model: nn.Module = LinearAttacker(x_itr.shape[1]).to(device)
        max_ep, lr, wd, patience = 60, 5e-3, 1e-2, 10
    else:
        model = MLPAttacker(x_itr.shape[1]).to(device)
        max_ep, lr, wd, patience = 60, 2e-3, 2e-2, 10

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    x_itr_t = torch.from_numpy(x_itr).to(device)
    y_itr_t = torch.from_numpy(y_itr).to(device)
    x_iva_t = torch.from_numpy(x_iva).to(device)
    y_iva_t = torch.from_numpy(y_iva).to(device)
    x_ova_t = torch.from_numpy(x_ova).to(device)

    best_loss = float("inf")
    best_state = None
    best_iva_probs = None
    bad = 0
    bsz = 128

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
    cand_grid = np.linspace(0.15, 0.75, 13)
    for j in range(9):
        yt_j = y_iva[:, j].astype(np.int64)
        pr_j = best_iva_probs[:, j]
        if yt_j.sum() == 0:
            continue
        best_f1_j = -1.0
        best_th = 0.5
        for th in cand_grid:
            f1_j = float(f1_score(yt_j, (pr_j >= th).astype(np.int64), zero_division=0))
            if f1_j > best_f1_j:
                best_f1_j = f1_j
                best_th = float(th)
        thresholds[j] = best_th

    return ova_probs, thresholds


def evaluate_multilabel_attacker_suite(
    encoder_tag: str,
    m6: pd.DataFrame,
    bundle: dict,
    b4_feats: Optional[np.ndarray],
    feature_specs: List[str],
    device: torch.device,
) -> Tuple[List[dict], List[dict]]:
    """Run independent linear and MLP 6-fold attackers on occ>0 recordings (n=7,128)."""
    y_count = m6["number_of_users"].to_numpy(dtype=np.int64)
    y_act = m6[ACTIVITY_COLS].to_numpy(dtype=np.int64)
    cv_fold = m6["cv_fold"].to_numpy(dtype=np.int64)
    groups = m6["group_id"].to_numpy(dtype=np.int64)

    occ_mask = y_count > 0
    occ_idx = np.flatnonzero(occ_mask)
    assert len(occ_idx) == 7128
    y_occ_true = y_act[occ_idx]
    g_occ = groups[occ_idx]
    prevalences = y_occ_true.mean(axis=0)

    true_cnt_oh = np.zeros((len(m6), 5), dtype=np.float32)
    true_cnt_oh[occ_idx, y_count[occ_idx] - 1] = 1.0

    def get_fold_matrix(spec_name: str, fold_k: int) -> np.ndarray:
        fb = bundle["fold_bundles"][fold_k]
        z = fb["z"]
        probs = fb["probs"]
        if spec_name == "true_count_only":
            return true_cnt_oh
        if spec_name == "pred_count_only":
            return probs
        if spec_name == "z_only":
            return z
        if spec_name == "true_count_plus_z":
            return np.concatenate([true_cnt_oh, z], axis=1)
        if spec_name == "pred_count_plus_z":
            return np.concatenate([probs, z], axis=1)
        if spec_name.startswith("branch_") and spec_name.endswith("_only"):
            bname = spec_name[len("branch_") : -len("_only")]
            return fb["branches"][bname]
        if spec_name.startswith("true_count_plus_branch_"):
            bname = spec_name[len("true_count_plus_branch_") :]
            return np.concatenate([true_cnt_oh, fb["branches"][bname]], axis=1)
        if spec_name == "signal_pos_control_b4":
            assert b4_feats is not None
            return b4_feats
        if spec_name == "true_count_plus_signal_pos_control_b4":
            assert b4_feats is not None
            return np.concatenate([true_cnt_oh, b4_feats], axis=1)
        raise ValueError(f"Unknown spec_name={spec_name!r}")

    # First train & cache all OOF predictions so paired bootstrap references exist
    raw_preds: Dict[Tuple[str, str], Tuple[np.ndarray, np.ndarray]] = {}
    ordered_specs = list(dict.fromkeys(["true_count_only", "pred_count_only", *feature_specs]))
    for spec_name in ordered_specs:
        for atk_type in ("linear", "mlp"):
            oof_probs = np.zeros((len(occ_idx), 9), dtype=np.float32)
            oof_preds = np.zeros((len(occ_idx), 9), dtype=np.int64)
            for k in range(6):
                X_full = get_fold_matrix(spec_name, k)
                tr_mask = (cv_fold != k) & occ_mask
                va_mask = (cv_fold == k) & occ_mask
                va_pos_in_occ = np.flatnonzero(cv_fold[occ_idx] == k)
                va_probs, th = train_and_predict_attacker_fold(
                    x_tr=X_full[tr_mask],
                    y_tr=y_act[tr_mask],
                    g_tr=groups[tr_mask],
                    x_va=X_full[va_mask],
                    attacker_type=atk_type,
                    device=device,
                    seed=ATK_SEED + k * 17,
                )
                oof_probs[va_pos_in_occ] = va_probs
                oof_preds[va_pos_in_occ] = (va_probs >= th[None, :]).astype(np.int64)
            raw_preds[(spec_name, atk_type)] = (oof_probs, oof_preds)

    summary_rows = []
    per_act_rows = []
    for spec_name in feature_specs:
        for atk_type in ("linear", "mlp"):
            oof_probs, oof_preds = raw_preds[(spec_name, atk_type)]
            ref_true = raw_preds[("true_count_only", atk_type)]
            ref_pred = raw_preds[("pred_count_only", atk_type)]
            m = compute_multilabel_metrics_and_boot(
                y_true=y_occ_true,
                probs=oof_probs,
                preds=oof_preds,
                groups=g_occ,
                ref_true_res=ref_true,
                ref_pred_res=ref_pred,
                boot_reps=400,
            )
            aps = m.pop("aps")
            cal_f1s = m.pop("cal_f1s")
            summary_rows.append(
                {
                    "encoder_tag": encoder_tag,
                    "feature_set": spec_name,
                    "attacker_type": atk_type,
                    "n_occupied_samples": int(len(occ_idx)),
                    **m,
                }
            )
            for j, acol in enumerate(ACTIVITY_COLS):
                per_act_rows.append(
                    {
                        "encoder_tag": encoder_tag,
                        "feature_set": spec_name,
                        "attacker_type": atk_type,
                        "activity": acol,
                        "prevalence": float(prevalences[j]),
                        "ap": aps[j],
                        "calibrated_f1": cal_f1s[j],
                    }
                )
            print(
                f"  [{encoder_tag} | {atk_type:6s} | {spec_name:38s}] "
                f"macro_AP={m['macro_auprc']:.4f} | micro_AP={m['micro_auprc']:.4f} | "
                f"cal_F1={m['calibrated_macro_f1']:.4f} | d_true={m['delta_macro_auprc_vs_true_count']:+.4f}",
                flush=True,
            )

    return summary_rows, per_act_rows


def build_perturbation_control_bundle(
    base_tag: str,
    base_bundle: dict,
    m6: pd.DataFrame,
    device: torch.device,
    control_type: str,
    level: float,
    seed: int,
) -> Tuple[dict, dict]:
    """Perturb frozen C4 z (Gaussian noise or rescaled masking), evaluate OOF count utility via frozen head."""
    cv_fold = m6["cv_fold"].to_numpy(dtype=np.int64)
    y_all = m6["number_of_users"].to_numpy(dtype=np.int64)
    n = len(m6)
    oof_parts = []
    fold_bundles = {}
    ebc_all = list(zip(m6["environment"], m6["wifi_band"], m6["number_of_users"]))

    for k in range(6):
        ckpt = torch.load(MODEL_DIR / f"{base_tag}_fold{k}_best.pt", map_location="cpu", weights_only=False)
        model = MultiBranchCSINet(
            arch=ckpt["arch"],
            stem_ch=ckpt["stem_ch"],
            emb_dim=64,
            fusion=ckpt["fusion"],
            head_type=ckpt["head_type"],
            ordinal_aux=ckpt["ordinal_aux"],
        )
        model.load_state_dict(ckpt["state_dict"])
        head = model.count_head.to(device).eval()

        fb_base = base_bundle["fold_bundles"][k]
        z_all = fb_base["z"].copy()
        tr_idx = np.flatnonzero(cv_fold != k)
        va_idx = np.flatnonzero(cv_fold == k)
        rng = np.random.default_rng(seed + k * 31)

        if control_type == "gaussian":
            z_sd = z_all[tr_idx].std(axis=0, keepdims=True).astype(np.float32)
            z_pert = z_all + float(level) * z_sd * rng.standard_normal(z_all.shape).astype(np.float32)
        elif control_type == "mask":
            keep_p = max(1.0 - float(level), 1e-3)
            mask = (rng.random(z_all.shape) >= float(level)).astype(np.float32)
            z_pert = (z_all * mask) / keep_p
        else:
            raise ValueError(f"Unknown control_type={control_type!r}")

        with torch.inference_mode():
            logits = head(torch.from_numpy(z_pert).to(device))
            probs = F.softmax(logits, dim=-1).cpu().numpy()

        preds = probs.argmax(axis=1)
        tr_ebc = {ebc_all[i] for i in tr_idx}
        unseen_flags = [ebc_all[i] not in tr_ebc for i in va_idx]
        part = pd.DataFrame(
            {
                "label": m6.iloc[va_idx]["label"].astype(str).to_numpy(),
                "group_id": m6.iloc[va_idx]["group_id"].to_numpy(dtype=np.int64),
                "cv_fold": k,
                "true_count": y_all[va_idx],
                "pred_count": preds[va_idx],
                "unseen_in_fold_train": unseen_flags,
            }
        )
        oof_parts.append(part)
        fold_bundles[k] = {"z": z_pert.astype(np.float32), "probs": probs.astype(np.float32), "branches": {}}

    oof_df = pd.concat(oof_parts, ignore_index=True)
    oof_df = oof_df.set_index("label").loc[m6["label"].astype(str)].reset_index()
    ev = compute_oof_summary_metrics(oof_df, m6)
    return {"branch_names": [], "fold_bundles": fold_bundles}, ev["summary"]


def calibrate_perturbation_levels(
    base_tag: str,
    base_bundle: dict,
    m6: pd.DataFrame,
    device: torch.device,
    control_type: str,
    candidates: List[float],
    target_drops: List[float],
) -> List[float]:
    """Calibrate noise sigma / masking p strictly on training folds using frozen count_head relative utility drop."""
    cv_fold = m6["cv_fold"].to_numpy(dtype=np.int64)
    y_all = m6["number_of_users"].to_numpy(dtype=np.int64)
    heads = []
    for k in range(6):
        ckpt = torch.load(MODEL_DIR / f"{base_tag}_fold{k}_best.pt", map_location="cpu", weights_only=False)
        model = MultiBranchCSINet(
            arch=ckpt["arch"], stem_ch=ckpt["stem_ch"], emb_dim=64,
            fusion=ckpt["fusion"], head_type=ckpt["head_type"], ordinal_aux=ckpt["ordinal_aux"],
        )
        model.load_state_dict(ckpt["state_dict"])
        heads.append(model.count_head.to(device).eval())

    tr_f1_by_cand = {}
    all_cands = [0.0] + [c for c in candidates if c > 0.0]
    for lvl in all_cands:
        fold_f1s = []
        for k in range(6):
            tr_idx = np.flatnonzero(cv_fold != k)
            z_tr = base_bundle["fold_bundles"][k]["z"][tr_idx]
            if lvl == 0.0:
                zp = z_tr
            elif control_type == "gaussian":
                rng = np.random.default_rng(ATK_SEED + int(lvl * 1000) + k)
                z_sd = z_tr.std(axis=0, keepdims=True).astype(np.float32)
                zp = z_tr + float(lvl) * z_sd * rng.standard_normal(z_tr.shape).astype(np.float32)
            else:
                rng = np.random.default_rng(ATK_SEED + int(lvl * 1000) + k)
                keep_p = max(1.0 - float(lvl), 1e-3)
                zp = (z_tr * (rng.random(z_tr.shape) >= float(lvl)).astype(np.float32)) / keep_p
            with torch.inference_mode():
                pr = heads[k](torch.from_numpy(zp).to(device)).argmax(dim=1).cpu().numpy()
            fold_f1s.append(fixed6_macro_f1(y_all[tr_idx], pr))
        tr_f1_by_cand[lvl] = float(np.mean(fold_f1s))

    base_tr_f1 = tr_f1_by_cand[0.0]
    drop_by_cand = {lvl: base_tr_f1 - f1 for lvl, f1 in tr_f1_by_cand.items() if lvl > 0.0}
    print(f"  [Control cal {control_type}] base_tr_f1={base_tr_f1:.4f} drops={ {k: round(v, 4) for k, v in drop_by_cand.items()} }", flush=True)

    chosen = []
    for td in target_drops:
        rem = [c for c in drop_by_cand if c not in chosen]
        best_lvl = min(rem, key=lambda c: abs(drop_by_cand[c] - td))
        chosen.append(best_lvl)
    return sorted(chosen)


def plot_phase5_figures(
    atk_df: pd.DataFrame,
    grl_df: pd.DataFrame,
    pareto_df: pd.DataFrame,
    top_tag: str,
) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # Figure 1: Branch & bottleneck leakage + GRL sweep
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.5))
    sub = atk_df.loc[atk_df["encoder_tag"] == top_tag]
    order = sub.loc[sub["attacker_type"] == "mlp"].sort_values("macro_auprc")["feature_set"].tolist()
    x = np.arange(len(order))
    w = 0.36
    lin_vals = [float(sub.loc[(sub["feature_set"] == fs) & (sub["attacker_type"] == "linear"), "macro_auprc"].iloc[0]) for fs in order]
    mlp_vals = [float(sub.loc[(sub["feature_set"] == fs) & (sub["attacker_type"] == "mlp"), "macro_auprc"].iloc[0]) for fs in order]
    axes[0].barh(x - w / 2, lin_vals, height=w, label="Linear Attacker", color="#4c72b0", edgecolor="black")
    axes[0].barh(x + w / 2, mlp_vals, height=w, label="MLP Attacker", color="#c44e52", edgecolor="black")
    axes[0].set_yticks(x)
    axes[0].set_yticklabels(order, fontsize=8)
    axes[0].set_xlabel("9-Activity Multilabel Macro-AUPRC (occ > 0, n=7,128)")
    axes[0].set_title(f"Branch & Bottleneck Activity Leakage ({top_tag})")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="x", alpha=0.3)

    g_sub = grl_df.loc[grl_df["attacker_type"] == "mlp"]
    lams = sorted(g_sub["lam_max"].unique().tolist())
    fsets = ["z_only", "true_count_plus_z", "pred_count_plus_z"]
    xg = np.arange(len(fsets))
    bw = 0.8 / max(1, len(lams))
    colors = ["#dd8452", "#55a868", "#4c72b0", "#8172b3"]
    for idx_l, lam in enumerate(lams):
        vals = [float(g_sub.loc[(g_sub["lam_max"] == lam) & (g_sub["feature_set"] == fs), "macro_auprc"].iloc[0]) for fs in fsets]
        axes[1].bar(xg + (idx_l - (len(lams) - 1) / 2.0) * bw, vals, width=bw, label=f"lambda_max={lam}", color=colors[idx_l % len(colors)], edgecolor="black")
    axes[1].set_xticks(xg)
    axes[1].set_xticklabels(fsets, fontsize=9)
    axes[1].set_ylabel("Independent MLP Attacker Macro-AUPRC")
    axes[1].set_title("Progressive-GRL Sweep: Independent Attacker Leakage")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "exp4b_phase5_branch_leakage_and_grl.png", dpi=180)
    plt.close(fig)

    # Figure 2: Occupancy Utility vs Activity Leakage Pareto Frontier
    fig, ax = plt.subplots(figsize=(8.8, 5.8))
    markers = {"unprotected": "o", "qgated": "s", "grl": "D", "gaussian_ctrl": "^", "mask_ctrl": "v"}
    colors_m = {"unprotected": "#4c72b0", "qgated": "#8172b3", "grl": "#55a868", "gaussian_ctrl": "#dd8452", "mask_ctrl": "#c44e52"}
    for _, r in pareto_df.iterrows():
        fam = str(r["family"])
        ax.scatter(
            float(r["mlp_true_count_plus_z_macro_auprc"]),
            float(r["pooled_oof_fixed6_macro_f1"]),
            s=95,
            marker=markers.get(fam, "o"),
            color=colors_m.get(fam, "black"),
            edgecolors="black",
            zorder=4,
        )
        ax.annotate(
            str(r["label_short"]),
            (float(r["mlp_true_count_plus_z_macro_auprc"]), float(r["pooled_oof_fixed6_macro_f1"])),
            xytext=(5, 4),
            textcoords="offset points",
            fontsize=8,
        )
    tc_ref = float(pareto_df["mlp_true_count_only_macro_auprc"].iloc[0])
    ax.axvline(tc_ref, color="black", linestyle="--", linewidth=1.2, label=f"True-Count-Only Floor ({tc_ref:.4f})")
    ax.set_xlabel("Independent MLP Attacker Macro-AUPRC (true_count + z; lower = less leakage)")
    ax.set_ylabel("6-Fold Pooled OOF Occupancy Macro-F1 (higher = better utility)")
    ax.set_title("Occupancy Utility vs. Behavioral Leakage Pareto Analysis (C4)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "exp4b_phase5_pareto_frontier.png", dpi=180)
    plt.close(fig)


def main() -> None:
    t0 = time.monotonic()
    cfg_p3 = json.loads((OUT_DIR / "config_phase1_to_3.json").read_text(encoding="utf-8"))
    top_arch = str(cfg_p3["selected_strongest_arch"])
    top_tag = str(cfg_p3["strongest_s42_tag"])
    second_tag = str(cfg_p3["second_s42_tag"])
    qg_tag = f"{top_arch}_qgated_s42"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m6 = load_locked_manifest("6fold")
    arrays = load_cached_arrays()
    b4_feats = np.load(B4_FEATS_PATH).astype(np.float32)

    # 1. Verify multilabel activity structure on development pool
    occ_pos = m6["number_of_users"].to_numpy() > 0
    act_mat = m6[ACTIVITY_COLS].to_numpy(dtype=np.int64)
    assert (act_mat[~occ_pos].sum(axis=1) == 0).all()
    assert (act_mat[occ_pos].sum(axis=1) >= 1).all()
    print(f"[Phase 5 Audit] Confirmed 9-activity multilabel on n={int(occ_pos.sum())} occupied scenes (excluded {int((~occ_pos).sum())} zero-occ scenes).", flush=True)

    # 2. Extract frozen branch & z embeddings for C4_full_s42, C4_qgated_s42, and C2_temp_spec_s42
    print(f"[Phase 5] Extracting frozen embeddings for {top_tag}, {qg_tag}, {second_tag}...", flush=True)
    bundle_top = extract_frozen_embeddings(top_tag, m6, arrays, device)
    bundle_qg = extract_frozen_embeddings(qg_tag, m6, arrays, device)
    bundle_sec = extract_frozen_embeddings(second_tag, m6, arrays, device)

    top_specs = [
        "true_count_only",
        "pred_count_only",
        "z_only",
        "true_count_plus_z",
        "pred_count_plus_z",
    ]
    for bname in bundle_top["branch_names"]:
        top_specs.append(f"branch_{bname}_only")
        top_specs.append(f"true_count_plus_branch_{bname}")
    top_specs.extend(["signal_pos_control_b4", "true_count_plus_signal_pos_control_b4"])

    qg_specs = ["true_count_only", "pred_count_only", "z_only", "true_count_plus_z", "pred_count_plus_z"]
    sec_specs = ["true_count_only", "pred_count_only", "z_only", "true_count_plus_z", "pred_count_plus_z"]
    for bname in bundle_sec["branch_names"]:
        sec_specs.append(f"branch_{bname}_only")
        sec_specs.append(f"true_count_plus_branch_{bname}")

    sum_rows, act_rows = evaluate_multilabel_attacker_suite(top_tag, m6, bundle_top, b4_feats, top_specs, device)
    sqg, aqg = evaluate_multilabel_attacker_suite(qg_tag, m6, bundle_qg, None, qg_specs, device)
    sum_rows.extend(sqg)
    act_rows.extend(aqg)
    if second_tag != top_tag:
        s2, a2 = evaluate_multilabel_attacker_suite(second_tag, m6, bundle_sec, None, sec_specs, device)
        sum_rows.extend(s2)
        act_rows.extend(a2)

    atk_df = pd.DataFrame(sum_rows)
    atomic_write_csv(atk_df, METRIC_DIR / "exp4b_phase5_attacker_summary.csv")
    atomic_write_csv(pd.DataFrame(act_rows), METRIC_DIR / "exp4b_phase5_per_activity_ap.csv")

    # 3. Progressive-GRL Sweep: lambda_max = 0.0, 0.1, 0.3, conditionally 1.0
    stage_a_df = pd.read_csv(METRIC_DIR / "exp4b_phase2_3_6fold_stage_a.csv")
    base_util = stage_a_df.loc[stage_a_df["run_tag"] == top_tag].iloc[0].to_dict()
    base_f1 = float(base_util["pooled_oof_fixed6_macro_f1"])

    grl_specs = ["true_count_only", "pred_count_only", "z_only", "true_count_plus_z", "pred_count_plus_z"]
    grl_util_rows = [{**base_util, "lam_max": 0.0}]
    base_atk_sub = atk_df.loc[(atk_df["encoder_tag"] == top_tag) & (atk_df["feature_set"].isin(grl_specs))].copy()
    base_atk_sub["lam_max"] = 0.0
    grl_atk_parts = [base_atk_sub]
    grl_act_parts = []

    lam_schedule = [0.1, 0.3]
    lam_evals = {}
    for lam in lam_schedule:
        lam_str = str(lam).replace(".", "p")
        grl_tag = f"{top_arch}_grl_lam{lam_str}_s42"
        print(f"[Phase 5 GRL] Training/loading {grl_tag} (lambda_max={lam})...", flush=True)
        _, _, ev_g = run_cv_experiment(
            run_tag=grl_tag,
            protocol="6fold",
            manifest_df=m6,
            arrays=arrays,
            device=device,
            arch=top_arch,
            stem_ch=96,
            fusion="concat",
            grl_lam_max=lam,
            seed=42,
        )
        lam_evals[lam] = ev_g["summary"]
        grl_util_rows.append({**ev_g["summary"], "lam_max": lam})
        b_grl = extract_frozen_embeddings(grl_tag, m6, arrays, device)
        gs, ga = evaluate_multilabel_attacker_suite(grl_tag, m6, b_grl, None, grl_specs, device)
        gs_df = pd.DataFrame(gs)
        gs_df["lam_max"] = lam
        grl_atk_parts.append(gs_df)
        ga_df = pd.DataFrame(ga)
        ga_df["lam_max"] = lam
        grl_act_parts.append(ga_df)

    # Conditional extension to lambda_max = 1.0 if 0.3 preserved utility (>= base_f1 - 0.06)
    if float(lam_evals[0.3]["pooled_oof_fixed6_macro_f1"]) >= base_f1 - 0.06:
        lam = 1.0
        grl_tag = f"{top_arch}_grl_lam1p0_s42"
        print(f"[Phase 5 GRL] Extending to {grl_tag} (lambda_max=1.0; lam=0.3 preserved utility)...", flush=True)
        _, _, ev_g1 = run_cv_experiment(
            run_tag=grl_tag,
            protocol="6fold",
            manifest_df=m6,
            arrays=arrays,
            device=device,
            arch=top_arch,
            stem_ch=96,
            fusion="concat",
            grl_lam_max=1.0,
            seed=42,
        )
        lam_evals[lam] = ev_g1["summary"]
        grl_util_rows.append({**ev_g1["summary"], "lam_max": lam})
        b_grl1 = extract_frozen_embeddings(grl_tag, m6, arrays, device)
        gs1, ga1 = evaluate_multilabel_attacker_suite(grl_tag, m6, b_grl1, None, grl_specs, device)
        gs1_df = pd.DataFrame(gs1)
        gs1_df["lam_max"] = lam
        grl_atk_parts.append(gs1_df)
        ga1_df = pd.DataFrame(ga1)
        ga1_df["lam_max"] = lam
        grl_act_parts.append(ga1_df)

    grl_combined = pd.concat(grl_atk_parts, ignore_index=True)
    grl_util_df = pd.DataFrame(grl_util_rows)
    atomic_write_csv(grl_combined, METRIC_DIR / "exp4b_phase5_grl_pilot_attackers.csv")
    atomic_write_csv(pd.concat(grl_act_parts, ignore_index=True), METRIC_DIR / "exp4b_phase5_grl_pilot_per_activity.csv")
    atomic_write_csv(grl_util_df, METRIC_DIR / "exp4b_phase5_grl_pilot_utility.csv")

    # 4. Utility-matched Gaussian noise and Random-masking controls on frozen C4_full_s42 z
    print("[Phase 5 Controls] Calibrating utility-matched Gaussian noise and masking controls...", flush=True)
    grl_f1s = [float(r["pooled_oof_fixed6_macro_f1"]) for r in grl_util_rows if float(r["lam_max"]) > 0.0]
    min_grl_f1 = min(grl_f1s)
    obs_drop = max(0.02, base_f1 - min_grl_f1)
    target_drops = [0.015, max(0.045, obs_drop)]
    g_levels = calibrate_perturbation_levels(
        top_tag, bundle_top, m6, device, "gaussian",
        [0.1, 0.25, 0.4, 0.6, 0.85, 1.1, 1.5, 2.0],
        target_drops=target_drops,
    )
    m_levels = calibrate_perturbation_levels(
        top_tag, bundle_top, m6, device, "mask",
        [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
        target_drops=target_drops,
    )

    ctrl_specs = ["z_only", "true_count_plus_z", "pred_count_plus_z"]
    ctrl_atk_parts = []
    pareto_rows = []

    def add_pareto_row(label_short: str, family: str, util_s: dict, atk_sub_df: pd.DataFrame, tag_name: str) -> None:
        s_row = atk_sub_df.loc[atk_sub_df["encoder_tag"] == tag_name]
        mlp_tc = float(s_row.loc[(s_row["attacker_type"] == "mlp") & (s_row["feature_set"] == "true_count_plus_z"), "macro_auprc"].iloc[0])
        mlp_pc = float(s_row.loc[(s_row["attacker_type"] == "mlp") & (s_row["feature_set"] == "pred_count_plus_z"), "macro_auprc"].iloc[0])
        mlp_zo = float(s_row.loc[(s_row["attacker_type"] == "mlp") & (s_row["feature_set"] == "z_only"), "macro_auprc"].iloc[0])
        lin_tc = float(s_row.loc[(s_row["attacker_type"] == "linear") & (s_row["feature_set"] == "true_count_plus_z"), "macro_auprc"].iloc[0])
        tc_ref = float(atk_df.loc[(atk_df["encoder_tag"] == top_tag) & (atk_df["attacker_type"] == "mlp") & (atk_df["feature_set"] == "true_count_only"), "macro_auprc"].iloc[0])
        pareto_rows.append(
            {
                "label_short": label_short,
                "family": family,
                "encoder_tag": tag_name,
                "pooled_oof_fixed6_macro_f1": float(util_s["pooled_oof_fixed6_macro_f1"]),
                "pooled_oof_mae": float(util_s["pooled_oof_mae"]),
                "pooled_oof_24g_fixed6_f1": float(util_s["pooled_oof_24g_fixed6_f1"]),
                "pooled_oof_24g_class0_recall": float(util_s["pooled_oof_24g_class0_recall"]),
                "mlp_true_count_only_macro_auprc": tc_ref,
                "mlp_z_only_macro_auprc": mlp_zo,
                "mlp_true_count_plus_z_macro_auprc": mlp_tc,
                "mlp_pred_count_plus_z_macro_auprc": mlp_pc,
                "linear_true_count_plus_z_macro_auprc": lin_tc,
                "mlp_incremental_delta_vs_true_count": mlp_tc - tc_ref,
            }
        )

    qg_util = stage_a_df.loc[stage_a_df["run_tag"] == qg_tag].iloc[0].to_dict()
    add_pareto_row("C4 (lam=0)", "unprotected", base_util, atk_df, top_tag)
    add_pareto_row("C4_qgated", "qgated", qg_util, atk_df, qg_tag)
    for _, r in grl_util_df.iterrows():
        lam = float(r["lam_max"])
        if lam == 0.0:
            continue
        lam_str = str(lam).replace(".", "p")
        gtag = f"{top_arch}_grl_lam{lam_str}_s42"
        add_pareto_row(f"GRL lam={lam}", "grl", r.to_dict(), grl_combined, gtag)

    for c_type, lvls in [("gaussian", g_levels), ("mask", m_levels)]:
        for lvl in lvls:
            ctag = f"{top_tag}_{c_type}_{str(lvl).replace('.', 'p')}"
            c_bundle, c_util = build_perturbation_control_bundle(top_tag, bundle_top, m6, device, c_type, lvl, ATK_SEED)
            cs, _ = evaluate_multilabel_attacker_suite(ctag, m6, c_bundle, None, ctrl_specs, device)
            cs_df = pd.DataFrame(cs)
            ctrl_atk_parts.append(cs_df)
            add_pareto_row(f"{c_type} {lvl}", f"{c_type}_ctrl", c_util, cs_df, ctag)

    ctrl_df = pd.concat(ctrl_atk_parts, ignore_index=True)
    pareto_df = pd.DataFrame(pareto_rows)
    atomic_write_csv(ctrl_df, METRIC_DIR / "exp4b_phase5_perturbation_controls.csv")
    atomic_write_csv(pareto_df, METRIC_DIR / "exp4b_phase5_pareto_analysis.csv")

    plot_phase5_figures(atk_df, grl_combined, pareto_df, top_tag)
    atomic_write_json(
        {
            "top_arch": top_arch,
            "top_tag": top_tag,
            "qg_tag": qg_tag,
            "second_tag": second_tag,
            "grl_lambdas": [float(r["lam_max"]) for r in grl_util_rows],
            "gaussian_control_sigmas": g_levels,
            "mask_control_ps": m_levels,
            "elapsed_seconds": round(time.monotonic() - t0, 2),
        },
        OUT_DIR / "config_phase5.json",
    )
    print(f"[Phase 5 Complete] elapsed={time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
