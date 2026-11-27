"""Experiment 4B Phase 5: Branch-level behavioral privacy audit and progressive-GRL pilot.

Scientific integrity rules:
- Verifies that the 9 WiMANS activity-presence labels are multilabel, not mutually exclusive.
- Excludes occupancy-0 scenes from all activity inference metrics (evaluates on n=7,128).
- Freezes encoder weights trained strictly per outer 6-fold split and extracts branch
  embeddings + fused 64-D z.
- Trains independent linear/logistic AND MLP 9-output multilabel attackers on occupied
  training-fold recordings, with inner group-disjoint early stopping & threshold tuning.
- Evaluates true-count-conditioned and predicted-count-conditioned leakage, plus
  unprotected B4 signal-feature positive control.
- Runs a controlled progressive-GRL pilot (lambda=0 vs lambda_max=0.1) on the strongest
  architecture and evaluates with newly trained independent attackers.
- Original Fold 2 is never loaded, indexed, or accessed.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from optimization.exp4b_data import (  # noqa: E402
    ACTIVITY_COLS,
    B4_FEATS_PATH,
    OUT_DIR,
    atomic_write_csv,
    atomic_write_json,
    load_cached_arrays,
    load_locked_manifest,
)
from optimization.exp4b_models import MultiBranchCSINet  # noqa: E402
from optimization.run_exp4b_phase1_to_3 import (  # noqa: E402
    FIG_DIR,
    METRIC_DIR,
    MODEL_DIR,
    run_cv_experiment,
    set_all_seeds,
)

EMB_DIR = OUT_DIR / "embeddings"
ATK_SEED = 20261127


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

    # Also store per-fold extracted tensors? No: for fold k attacker, z_i from checkpoint_k
    # for BOTH train and val indices of fold k guarantees consistent frozen encoder per split!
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
    """Train linear or MLP multilabel attacker strictly on training fold with group-disjoint inner val.

    Returns (va_probs [N_va, 9], calibrated_thresholds [9]).
    """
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

    for ep in range(max_ep):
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

    # Calibrate per-activity decision thresholds strictly on inner validation predictions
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
    b4_feats: np.ndarray,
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
            return b4_feats
        if spec_name == "true_count_plus_signal_pos_control_b4":
            return np.concatenate([true_cnt_oh, b4_feats], axis=1)
        raise ValueError(f"Unknown spec_name={spec_name!r}")

    summary_rows = []
    per_act_rows = []

    for spec_name in feature_specs:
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

            y_occ_true = y_act[occ_idx]
            aps = [float(average_precision_score(y_occ_true[:, j], oof_probs[:, j])) for j in range(9)]
            f1s = [float(f1_score(y_occ_true[:, j], oof_preds[:, j], zero_division=0)) for j in range(9)]

            macro_auprc = float(np.mean(aps))
            macro_f1 = float(np.mean(f1s))

            summary_rows.append(
                {
                    "encoder_tag": encoder_tag,
                    "feature_set": spec_name,
                    "attacker_type": atk_type,
                    "n_occupied_samples": int(len(occ_idx)),
                    "macro_auprc": macro_auprc,
                    "calibrated_macro_f1": macro_f1,
                }
            )
            for j, acol in enumerate(ACTIVITY_COLS):
                per_act_rows.append(
                    {
                        "encoder_tag": encoder_tag,
                        "feature_set": spec_name,
                        "attacker_type": atk_type,
                        "activity": acol,
                        "ap": aps[j],
                        "calibrated_f1": f1s[j],
                    }
                )
            print(
                f"  [{encoder_tag} | {atk_type:6s} | {spec_name:38s}] "
                f"macro_AUPRC={macro_auprc:.4f} | cal_macro_F1={macro_f1:.4f}",
                flush=True,
            )

    return summary_rows, per_act_rows


def plot_phase5_privacy(df_all: pd.DataFrame, grl_df: pd.DataFrame, top_tag: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))

    # Left: MLP vs Linear Macro-AUPRC across feature sets on strongest encoder
    sub = df_all.loc[df_all["encoder_tag"] == top_tag]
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

    # Right: Progressive-GRL pilot comparison (lambda=0 vs lambda_max=0.1)
    g_sub = grl_df.loc[grl_df["attacker_type"] == "mlp"]
    fsets = ["z_only", "true_count_plus_z", "pred_count_plus_z"]
    xg = np.arange(len(fsets))
    l0 = [float(g_sub.loc[(g_sub["lam_max"] == 0.0) & (g_sub["feature_set"] == fs), "macro_auprc"].iloc[0]) for fs in fsets]
    l1 = [float(g_sub.loc[(g_sub["lam_max"] == 0.1) & (g_sub["feature_set"] == fs), "macro_auprc"].iloc[0]) for fs in fsets]
    axes[1].bar(xg - w / 2, l0, width=w, label="Unprotected (lambda=0.0)", color="#dd8452", edgecolor="black")
    axes[1].bar(xg + w / 2, l1, width=w, label="Progressive GRL (lambda_max=0.1)", color="#55a868", edgecolor="black")
    axes[1].set_xticks(xg)
    axes[1].set_xticklabels(fsets, fontsize=9)
    axes[1].set_ylabel("Independent MLP Attacker Macro-AUPRC")
    axes[1].set_title("Progressive-GRL Pilot: Independent Attacker Leakage")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "exp4b_phase5_branch_leakage_and_grl.png", dpi=180)
    plt.close(fig)


def main() -> None:
    t0 = time.monotonic()
    cfg_p3 = json.loads((OUT_DIR / "config_phase1_to_3.json").read_text(encoding="utf-8"))
    top_arch = str(cfg_p3["selected_strongest_arch"])
    top_tag = str(cfg_p3["strongest_s42_tag"])
    second_tag = str(cfg_p3["second_s42_tag"])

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

    # 2. Extract frozen branch & z embeddings for strongest 2 unprotected encoders
    print(f"[Phase 5] Extracting frozen embeddings for #1={top_tag}, #2={second_tag}...", flush=True)
    bundle_top = extract_frozen_embeddings(top_tag, m6, arrays, device)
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

    sec_specs = ["true_count_only", "pred_count_only", "z_only", "true_count_plus_z", "pred_count_plus_z"]

    sum_rows, act_rows = evaluate_multilabel_attacker_suite(top_tag, m6, bundle_top, b4_feats, top_specs, device)
    if second_tag != top_tag:
        s2, a2 = evaluate_multilabel_attacker_suite(second_tag, m6, bundle_sec, b4_feats, sec_specs, device)
        sum_rows.extend(s2)
        act_rows.extend(a2)

    atk_df = pd.DataFrame(sum_rows)
    # Compute incremental predictability beyond disclosed true count and predicted count
    delta_true_ap = []
    delta_pred_ap = []
    delta_true_f1 = []
    delta_pred_f1 = []
    for _, r in atk_df.iterrows():
        enc, atype = r["encoder_tag"], r["attacker_type"]
        tc = atk_df.loc[(atk_df["encoder_tag"] == enc) & (atk_df["attacker_type"] == atype) & (atk_df["feature_set"] == "true_count_only")].iloc[0]
        pc = atk_df.loc[(atk_df["encoder_tag"] == enc) & (atk_df["attacker_type"] == atype) & (atk_df["feature_set"] == "pred_count_only")].iloc[0]
        delta_true_ap.append(float(r["macro_auprc"] - tc["macro_auprc"]))
        delta_pred_ap.append(float(r["macro_auprc"] - pc["macro_auprc"]))
        delta_true_f1.append(float(r["calibrated_macro_f1"] - tc["calibrated_macro_f1"]))
        delta_pred_f1.append(float(r["calibrated_macro_f1"] - pc["calibrated_macro_f1"]))

    atk_df["delta_auprc_vs_true_count"] = delta_true_ap
    atk_df["delta_auprc_vs_pred_count"] = delta_pred_ap
    atk_df["delta_f1_vs_true_count"] = delta_true_f1
    atk_df["delta_f1_vs_pred_count"] = delta_pred_f1
    atomic_write_csv(atk_df, METRIC_DIR / "exp4b_phase5_attacker_summary.csv")
    atomic_write_csv(pd.DataFrame(act_rows), METRIC_DIR / "exp4b_phase5_per_activity_ap.csv")

    # 3. Controlled Progressive-GRL Pilot (lambda=0.0 vs lambda_max=0.1) on top_arch
    grl_tag = f"{top_arch}_grl_lam0p1_s42"
    print(f"[Phase 5 GRL Pilot] Training {grl_tag} (progressive lambda_max=0.1)...", flush=True)
    _, _, ev_grl = run_cv_experiment(
        run_tag=grl_tag,
        protocol="6fold",
        manifest_df=m6,
        arrays=arrays,
        device=device,
        arch=top_arch,
        stem_ch=96,
        fusion="concat",
        grl_lam_max=0.1,
        seed=42,
    )
    bundle_grl = extract_frozen_embeddings(grl_tag, m6, arrays, device)
    grl_specs = ["true_count_only", "pred_count_only", "z_only", "true_count_plus_z", "pred_count_plus_z"]
    grl_sum, grl_act = evaluate_multilabel_attacker_suite(grl_tag, m6, bundle_grl, b4_feats, grl_specs, device)
    grl_atk_df = pd.DataFrame(grl_sum)
    grl_atk_df["lam_max"] = 0.1

    base_sub = atk_df.loc[(atk_df["encoder_tag"] == top_tag) & (atk_df["feature_set"].isin(grl_specs))].copy()
    base_sub["lam_max"] = 0.0
    grl_combined = pd.concat([base_sub[grl_atk_df.columns], grl_atk_df], ignore_index=True)
    atomic_write_csv(grl_combined, METRIC_DIR / "exp4b_phase5_grl_pilot_attackers.csv")
    atomic_write_csv(pd.DataFrame(grl_act), METRIC_DIR / "exp4b_phase5_grl_pilot_per_activity.csv")

    # Utility comparison for GRL pilot
    stage_a_df = pd.read_csv(METRIC_DIR / "exp4b_phase2_3_6fold_stage_a.csv")
    base_util = stage_a_df.loc[stage_a_df["run_tag"] == top_tag].iloc[0].to_dict()
    util_df = pd.DataFrame([
        {**base_util, "lam_max": 0.0},
        {**ev_grl["summary"], "lam_max": 0.1},
    ])
    atomic_write_csv(util_df, METRIC_DIR / "exp4b_phase5_grl_pilot_utility.csv")

    plot_phase5_privacy(atk_df, grl_combined, top_tag)
    atomic_write_json(
        {
            "top_arch": top_arch,
            "top_tag": top_tag,
            "second_tag": second_tag,
            "grl_tag": grl_tag,
            "elapsed_seconds": round(time.monotonic() - t0, 2),
        },
        OUT_DIR / "config_phase5.json",
    )
    print(f"[Phase 5 Complete] elapsed={time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
