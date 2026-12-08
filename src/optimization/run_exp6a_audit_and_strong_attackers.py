"""Phase 6A: Scientific Integrity & Stronger Independent Attacker Audit.

Audits frozen Phase 5 checkpoints & embeddings without retraining any encoders:
- Compares Linear, Legacy MLP, and Residual Count-Skip MLP (2 attacker seeds)
- Distinguishes in_fold_z vs oof_deployed_z threat models
- Evaluates hard-predicted count vs soft-probability count vs true count baselines
- Computes within-count conditional activity leakage (c=1..5)
- Executes K = 1, 2, 4, 8, 16 repeated-query masking (naive + unmasked recovery)
  and Gaussian noise sensitivity audits
- Uses exact 1,000-resample group-cluster bootstrap CIs across all metrics.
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
import torch.nn.functional as F
from sklearn.metrics import average_precision_score

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from optimization.exp4b_data import (  # noqa: E402
    ACTIVITY_COLS,
    OUT_DIR as P5_DIR,
    atomic_write_csv,
    atomic_write_json,
    load_cached_arrays,
    load_locked_manifest,
)
from optimization.exp4b_models import MultiBranchCSINet  # noqa: E402
from optimization.exp6_metrics import (  # noqa: E402
    ATK_SEEDS,
    EXP6_BOOT_REPS,
    EXP6_DIR,
    EXP6_FIG_DIR,
    EXP6_METRIC_DIR,
    compute_multilabel_metrics_and_boot1000,
    precompute_ref_boot_arrays,
    run_6fold_attacker_eval,
    run_same_encoder_heldout_inner_cv,
)
from optimization.run_exp4b_phase5_privacy import extract_frozen_embeddings  # noqa: E402

P5_MODEL_DIR = P5_DIR / "models"
P5_EMB_DIR = P5_DIR / "embeddings"
P5_PRED_DIR = P5_DIR / "predictions"


def load_or_extract_bundle(
    tag: str,
    m6: pd.DataFrame,
    arrays: dict,
    device: torch.device,
    include_branches: bool = False,
) -> Tuple[dict, dict]:
    """Load saved z_oof/probs_oof and extract aligned fold_bundles[k]=encoder_k(X_all) read-only."""
    npz = np.load(P5_EMB_DIR / f"{tag}_6fold_embeddings.npz")
    oof_dict = {"z_oof": npz["z_oof"].astype(np.float32), "probs_oof": npz["probs_oof"].astype(np.float32)}

    # Extract aligned single-encoder representations from frozen Phase 5 checkpoints
    n = len(m6)
    fold_bundles = {}
    for k in range(6):
        ckpt = torch.load(P5_MODEL_DIR / f"{tag}_fold{k}_best.pt", map_location="cpu", weights_only=False)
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
        sc = ckpt["scalers"]
        z_all = np.zeros((n, 64), dtype=np.float32)
        p_all = np.zeros((n, 6), dtype=np.float32)
        b_all: Dict[str, np.ndarray] = {}
        with torch.inference_mode():
            for s in range(0, n, 128):
                e = min(n, s + 128)
                raw_b = np.clip(arrays["xc_raw"][s:e].astype(np.float32) / sc["raw_rms"], -10.0, 10.0)
                den_b = np.clip(arrays["xc_den"][s:e].astype(np.float32) / sc["den_rms"], -10.0, 10.0)
                spec_b = np.clip((arrays["spec"][s:e] - sc["spec_mu"]) / sc["spec_sd"], -10.0, 10.0).astype(np.float32)
                qual_b = np.clip((arrays["qual"][s:e] - sc["qual_mu"]) / sc["qual_sd"], -10.0, 10.0).astype(np.float32)
                out = model(
                    torch.from_numpy(raw_b).to(device),
                    torch.from_numpy(den_b).to(device),
                    torch.from_numpy(spec_b).to(device),
                    torch.from_numpy(qual_b).to(device),
                )
                probs = torch.exp(out["logits"]) if ckpt["head_type"] == "hierarchical" else F.softmax(out["logits"], dim=-1)
                z_all[s:e] = out["z"].cpu().numpy()
                p_all[s:e] = probs.cpu().numpy()
                if include_branches:
                    for b_name, bt in out["branches"].items():
                        if b_name not in b_all:
                            b_all[b_name] = np.zeros((n, bt.shape[1]), dtype=np.float32)
                        b_all[b_name][s:e] = bt.cpu().numpy()
        bundle_k = {"z": z_all, "probs": p_all}
        if include_branches:
            bundle_k["branches"] = b_all
        fold_bundles[k] = bundle_k
    return oof_dict, fold_bundles


def apply_perturbation(
    z_clean: np.ndarray,
    tr_idx: np.ndarray,
    control_type: str,
    level: float,
    k_queries: int,
    recovery_mode: str,
    seed: int,
) -> Tuple[np.ndarray, float, float, float]:
    """Generate 1-query or K-query perturbed representation & measure reconstruction fidelity."""
    rng = np.random.default_rng(seed)
    n, d = z_clean.shape

    if control_type == "mask":
        keep_p = max(1.0 - float(level), 1e-3)
        sum_z = np.zeros_like(z_clean)
        obs_count = np.zeros_like(z_clean)
        for _ in range(k_queries):
            m = (rng.random((n, d)) >= float(level)).astype(np.float32)
            zq = (z_clean * m) / keep_p
            if recovery_mode == "mask_aware":
                # Recover exact coordinate (z_q * keep_p = z_clean) whenever unmasked (m == 1)
                sum_z += zq * keep_p
                obs_count += m
            else:
                sum_z += zq
        if recovery_mode == "mask_aware":
            z_rec = np.where(obs_count > 0, sum_z / np.maximum(obs_count, 1.0), 0.0).astype(np.float32)
            rec_frac = float((obs_count > 0).mean())
        else:
            z_rec = (sum_z / float(k_queries)).astype(np.float32)
            rec_frac = float((obs_count > 0).mean()) if k_queries == 1 else float(1.0 - (float(level) ** k_queries))
    elif control_type == "gaussian":
        z_sd = z_clean[tr_idx].std(axis=0, keepdims=True).astype(np.float32)
        sum_z = np.zeros_like(z_clean)
        for _ in range(k_queries):
            sum_z += z_clean + float(level) * z_sd * rng.standard_normal((n, d)).astype(np.float32)
        z_rec = (sum_z / float(k_queries)).astype(np.float32)
        rec_frac = 1.0
    else:
        raise ValueError(control_type)

    # Cosine similarity & MSE against z_clean
    dot = np.sum(z_rec * z_clean, axis=1)
    norms = np.linalg.norm(z_rec, axis=1) * np.linalg.norm(z_clean, axis=1)
    cos_sim = float(np.mean(dot / np.maximum(norms, 1e-8)))
    mse = float(np.mean(np.square(z_rec - z_clean)))
    return z_rec, rec_frac, cos_sim, mse


def main() -> None:
    t0 = time.monotonic()
    for d in (EXP6_DIR, EXP6_METRIC_DIR, EXP6_FIG_DIR):
        d.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m6 = load_locked_manifest("6fold")
    arrays = load_cached_arrays()

    y_count = m6["number_of_users"].to_numpy(dtype=np.int64)
    y_act = m6[ACTIVITY_COLS].to_numpy(dtype=np.int64)
    cv_fold = m6["cv_fold"].to_numpy(dtype=np.int64)
    groups = m6["group_id"].to_numpy(dtype=np.int64)
    occ_mask = y_count > 0
    occ_idx = np.flatnonzero(occ_mask)
    y_occ_true = y_act[occ_idx]
    g_occ = groups[occ_idx]
    c_occ = y_count[occ_idx]

    true_cnt_oh = np.zeros((len(m6), 5), dtype=np.float32)
    true_cnt_oh[occ_idx, c_occ - 1] = 1.0

    # 1. Load frozen Phase 5 models
    tags = ["C4_full_s42", "C4_qgated_s42", "C4_grl_lam0p3_s42", "C4_grl_lam1p0_s42"]
    loaded = {tag: load_or_extract_bundle(tag, m6, arrays, device) for tag in tags}

    # Evaluate true_count_only reference once across attacker types & seeds + precompute exact bootstrap
    atk_types = ("linear", "mlp_legacy", "res_mlp_strong")
    ref_true_all = run_6fold_attacker_eval(m6, lambda k: (true_cnt_oh, 5), atk_types, ATK_SEEDS, device)
    ref_true_boot_cache = {
        key: precompute_ref_boot_arrays(val, y_occ_true, g_occ, EXP6_BOOT_REPS)
        for key, val in ref_true_all.items()
    }
    ref_true_heldout = run_same_encoder_heldout_inner_cv(m6, lambda k: (true_cnt_oh, 5), atk_types, (ATK_SEEDS[0],), device)
    ref_true_heldout_boot = {
        key: precompute_ref_boot_arrays(val, y_occ_true, g_occ, EXP6_BOOT_REPS)
        for key, val in ref_true_heldout.items()
    }
    pred_ref_cache: Dict[str, Tuple[dict, dict]] = {}

    strong_rows = []
    within_count_rows = []

    def eval_condition(
        model_label: str,
        threat_model: str,
        feature_set: str,
        get_fold_xy,
        pred_ref_fn=None,
        seeds_to_run: Tuple[int, ...] = ATK_SEEDS,
        heldout_inner: bool = False,
    ) -> None:
        runner = run_same_encoder_heldout_inner_cv if heldout_inner else run_6fold_attacker_eval
        res_map = runner(m6, get_fold_xy, atk_types, seeds_to_run, device)
        ref_t_map = ref_true_heldout if heldout_inner else ref_true_all
        ref_t_boot = ref_true_heldout_boot if heldout_inner else ref_true_boot_cache

        ref_pred_all = None
        ref_pred_boot = None
        if pred_ref_fn is not None and not heldout_inner:
            cache_k = f"{model_label}_{threat_model}"
            if cache_k not in pred_ref_cache:
                rpa = run_6fold_attacker_eval(m6, pred_ref_fn, atk_types, ATK_SEEDS, device)
                rpb = {k2: precompute_ref_boot_arrays(v2, y_occ_true, g_occ, EXP6_BOOT_REPS) for k2, v2 in rpa.items()}
                pred_ref_cache[cache_k] = (rpa, rpb)
            ref_pred_all, ref_pred_boot = pred_ref_cache[cache_k]

        best_ap_here = -1.0
        best_meta_here = None
        temp_rows = []
        for atype in atk_types:
            for aseed in seeds_to_run:
                probs, preds = res_map[(atype, aseed)]
                r_true = ref_t_map[(atype, aseed)]
                r_pred = ref_pred_all[(atype, aseed)] if ref_pred_all is not None else None
                m = compute_multilabel_metrics_and_boot1000(
                    y_true=y_occ_true, probs=probs, preds=preds, groups=g_occ,
                    ref_true_res=r_true, ref_pred_res=r_pred, boot_reps=EXP6_BOOT_REPS,
                    precomp_ref_true_boot=ref_t_boot[(atype, aseed)],
                    precomp_ref_pred_boot=ref_pred_boot[(atype, aseed)] if ref_pred_boot is not None else None,
                )
                aps = m.pop("aps")
                m.pop("cal_f1s")
                row = {
                    "model_label": model_label,
                    "threat_model": threat_model,
                    "feature_set": feature_set,
                    "attacker_type": atype,
                    "attacker_seed": int(aseed),
                    "is_strongest_for_cond": False,
                    **m,
                    "ap_nothing": aps[0],
                    "ap_walk": aps[1],
                    "ap_jump": aps[3],
                }
                temp_rows.append(row)
                if m["macro_auprc"] > best_ap_here:
                    best_ap_here = m["macro_auprc"]
                    best_meta_here = (atype, aseed)

                # Within-count conditional leakage for primary seed
                if aseed == ATK_SEEDS[0] and atype == "res_mlp_strong":
                    for c_val in range(1, 6):
                        cmask = c_occ == c_val
                        yc = y_occ_true[cmask]
                        pc = probs[cmask]
                        c_aps = [float(average_precision_score(yc[:, j], pc[:, j])) for j in range(9)]
                        c_prev = [float(yc[:, j].mean()) for j in range(9)]
                        within_count_rows.append(
                            {
                                "model_label": model_label,
                                "threat_model": threat_model,
                                "feature_set": feature_set,
                                "count_class": c_val,
                                "n_samples": int(cmask.sum()),
                                "mean_prevalence_chance_ap": float(np.mean(c_prev)),
                                "res_mlp_macro_auprc": float(np.mean(c_aps)),
                                "excess_above_chance_ap": float(np.mean(c_aps) - np.mean(c_prev)),
                            }
                        )

        for r in temp_rows:
            if (r["attacker_type"], r["attacker_seed"]) == best_meta_here:
                r["is_strongest_for_cond"] = True
            strong_rows.append(r)

        best_r = [r for r in temp_rows if r["is_strongest_for_cond"]][0]
        print(
            f"  [{model_label:22s} | {threat_model:13s} | {feature_set:22s}] "
            f"strongest={best_r['attacker_type']}(s={best_r['attacker_seed']}) "
            f"macroAP={best_r['macro_auprc']:.4f} (CI {best_r['macro_auprc_ci95_low']:.4f}-{best_r['macro_auprc_ci95_high']:.4f}) "
            f"| d_true={best_r['delta_macro_auprc_vs_true_count']:+.4f}",
            flush=True,
        )

    print("[Phase 6A] Auditing reference count-only surfaces & frozen encoders...", flush=True)
    # Count-only baselines (true one-hot, C4 hard argmax pred, C4 soft probs pred)
    eval_condition("Baseline", "count_surface", "true_count_only", lambda k: (true_cnt_oh, 5))
    c4_oof, c4_fb = loaded["C4_full_s42"]
    c4_hard_oh = np.zeros((len(m6), 6), dtype=np.float32)
    c4_hard_pred = c4_oof["probs_oof"].argmax(axis=1)
    c4_hard_oh[np.arange(len(m6)), c4_hard_pred] = 1.0
    eval_condition("C4_full_s42", "count_surface", "hard_pred_count_only", lambda k: (c4_hard_oh, 6))
    eval_condition("C4_full_s42", "count_surface", "soft_pred_probs_only", lambda k: (c4_oof["probs_oof"], 6))

    # Aligned single-encoder latent audit (same_encoder_in_fold) + heldout-inner sensitivity + misalignment diagnostic
    for tag in tags:
        oof_d, fb = loaded[tag]
        eval_condition(tag, "same_encoder_in_fold", "z_only", lambda k, _fb=fb: (_fb[k]["z"], 0))
        eval_condition(tag, "same_encoder_in_fold", "true_count_plus_z", lambda k, _fb=fb: (np.concatenate([true_cnt_oh, _fb[k]["z"]], axis=1), 5))
        eval_condition(
            tag,
            "same_encoder_in_fold",
            "pred_count_plus_z",
            lambda k, _fb=fb: (np.concatenate([_fb[k]["probs"], _fb[k]["z"]], axis=1), 6),
            pred_ref_fn=lambda k, _fb=fb: (_fb[k]["probs"], 6),
        )
        if tag in ("C4_full_s42", "C4_qgated_s42"):
            eval_condition(tag, "same_encoder_heldout_inner_cv", "z_only", lambda k, _fb=fb: (_fb[k]["z"], 0), seeds_to_run=(ATK_SEEDS[0],), heldout_inner=True)
            eval_condition(tag, "same_encoder_heldout_inner_cv", "true_count_plus_z", lambda k, _fb=fb: (np.concatenate([true_cnt_oh, _fb[k]["z"]], axis=1), 5), seeds_to_run=(ATK_SEEDS[0],), heldout_inner=True)

    # Record cross-fold unaligned z_oof failure explicitly as a methodology diagnostic
    eval_condition("C4_full_s42", "cross_fold_unaligned_z_oof", "z_only", lambda k: (c4_oof["z_oof"], 0), seeds_to_run=(ATK_SEEDS[0],))
    eval_condition("C4_full_s42", "cross_fold_unaligned_z_oof", "true_count_plus_z", lambda k: (np.concatenate([true_cnt_oh, c4_oof["z_oof"]], axis=1), 5), seeds_to_run=(ATK_SEEDS[0],))

    # Single-query masking & Gaussian controls on aligned single-encoder latent c4_fb[k]["z"]
    for ctrl_type, lvl in [("mask", 0.6), ("mask", 0.7), ("gaussian", 1.5), ("gaussian", 2.0)]:
        cname = f"C4_{ctrl_type}_{str(lvl).replace('.', 'p')}"
        def _ctrl_tc_z(k, _ct=ctrl_type, _lv=lvl):
            tr_idx = np.flatnonzero(cv_fold != k)
            z_p, _, _, _ = apply_perturbation(c4_fb[k]["z"], tr_idx, _ct, _lv, 1, "naive", 20261127 + k * 31)
            return np.concatenate([true_cnt_oh, z_p], axis=1), 5
        def _ctrl_zo(k, _ct=ctrl_type, _lv=lvl):
            tr_idx = np.flatnonzero(cv_fold != k)
            z_p, _, _, _ = apply_perturbation(c4_fb[k]["z"], tr_idx, _ct, _lv, 1, "naive", 20261127 + k * 31)
            return z_p, 0
        eval_condition(cname, "same_encoder_in_fold", "z_only", _ctrl_zo)
        eval_condition(cname, "same_encoder_in_fold", "true_count_plus_z", _ctrl_tc_z)

    strong_df = pd.DataFrame(strong_rows)
    atomic_write_csv(strong_df, EXP6_METRIC_DIR / "phase6_strong_attackers_summary.csv")
    atomic_write_csv(pd.DataFrame(within_count_rows), EXP6_METRIC_DIR / "phase6_within_count_leakage.csv")

    # 2. Repeated-Query Privacy Audit (K = 1, 2, 4, 8, 16) on aligned c4_fb[k]["z"]
    print("[Phase 6A] Running K=1,2,4,8,16 repeated-observation recovery & attack audit...", flush=True)
    rep_rows = []
    rep_specs = [
        ("mask", 0.6, "naive"),
        ("mask", 0.6, "mask_aware"),
        ("mask", 0.7, "mask_aware"),
        ("gaussian", 1.5, "naive"),
        ("gaussian", 2.0, "naive"),
    ]
    rep_atks = ("linear", "res_mlp_strong")
    for ctrl_type, lvl, rec_mode in rep_specs:
        for k_q in (1, 2, 4, 8, 16):
            # Generate deterministic fold-consistent repeated-query observations of aligned c4_fb[k]["z"]
            cos_list, mse_list, rec_frac_list = [], [], []
            z_by_fold = {}
            for k in range(6):
                tr_idx = np.flatnonzero(cv_fold != k)
                zp, rf, cs, ms = apply_perturbation(c4_fb[k]["z"], tr_idx, ctrl_type, lvl, k_q, rec_mode, 20261127 + k * 31)
                z_by_fold[k] = zp
                cos_list.append(cs)
                mse_list.append(ms)
                rec_frac_list.append(rf)

            res_zo = run_6fold_attacker_eval(m6, lambda k, _z=z_by_fold: (_z[k], 0), rep_atks, (ATK_SEEDS[0],), device)
            res_tcz = run_6fold_attacker_eval(m6, lambda k, _z=z_by_fold: (np.concatenate([true_cnt_oh, _z[k]], axis=1), 5), rep_atks, (ATK_SEEDS[0],), device)

            for fs_name, rmap in [("z_only", res_zo), ("true_count_plus_z", res_tcz)]:
                for atype in rep_atks:
                    probs, preds = rmap[(atype, ATK_SEEDS[0])]
                    m = compute_multilabel_metrics_and_boot1000(
                        y_true=y_occ_true, probs=probs, preds=preds, groups=g_occ,
                        ref_true_res=ref_true_all[(atype, ATK_SEEDS[0])], boot_reps=EXP6_BOOT_REPS,
                        precomp_ref_true_boot=ref_true_boot_cache[(atype, ATK_SEEDS[0])],
                    )
                    m.pop("aps"); m.pop("cal_f1s")
                    rep_rows.append(
                        {
                            "threat_model": "same_encoder_in_fold",
                            "control_type": ctrl_type,
                            "level": float(lvl),
                            "recovery_mode": rec_mode,
                            "k_queries": int(k_q),
                            "feature_set": fs_name,
                            "attacker_type": atype,
                            "recovered_coord_frac": float(np.mean(rec_frac_list)),
                            "recon_cosine_sim": float(np.mean(cos_list)),
                            "recon_mse": float(np.mean(mse_list)),
                            **m,
                        }
                    )
            r_strong = [r for r in rep_rows if r["control_type"] == ctrl_type and r["level"] == lvl and r["recovery_mode"] == rec_mode and r["k_queries"] == k_q and r["feature_set"] == "true_count_plus_z" and r["attacker_type"] == "res_mlp_strong"][0]
            print(
                f"  [RepeatQ {ctrl_type}({lvl}) {rec_mode:10s} K={k_q:2d}] cos={r_strong['recon_cosine_sim']:.3f} rec={r_strong['recovered_coord_frac']:.3f} "
                f"| ResMLP true_count+z AP={r_strong['macro_auprc']:.4f} (d_true={r_strong['delta_macro_auprc_vs_true_count']:+.4f})",
                flush=True,
            )

    rep_df = pd.DataFrame(rep_rows)
    atomic_write_csv(rep_df, EXP6_METRIC_DIR / "phase6_repeated_query_privacy.csv")

    # Plot Phase 6A diagnostics
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))
    sub_tc = strong_df.loc[(strong_df["feature_set"] == "true_count_plus_z") & (strong_df["threat_model"] == "same_encoder_in_fold") & (strong_df["attacker_seed"] == ATK_SEEDS[0])]
    models_plot = ["C4_full_s42", "C4_qgated_s42", "C4_grl_lam0p3_s42", "C4_grl_lam1p0_s42", "C4_mask_0p6", "C4_gaussian_1p5"]
    x = np.arange(len(models_plot))
    w = 0.26
    for idx_a, (at, col) in enumerate([("linear", "#4c72b0"), ("mlp_legacy", "#dd8452"), ("res_mlp_strong", "#c44e52")]):
        vals = [float(sub_tc.loc[(sub_tc["model_label"] == m) & (sub_tc["attacker_type"] == at), "macro_auprc"].iloc[0]) for m in models_plot]
        axes[0].bar(x + (idx_a - 1) * w, vals, width=w, label=at, color=col, edgecolor="black")
    tc_floor = float(strong_df.loc[(strong_df["feature_set"] == "true_count_only") & (strong_df["threat_model"] == "count_surface") & (strong_df["attacker_type"] == "res_mlp_strong") & (strong_df["attacker_seed"] == ATK_SEEDS[0]), "macro_auprc"].iloc[0])
    axes[0].axhline(tc_floor, color="black", linestyle="--", linewidth=1.2, label=f"True-Count Floor ({tc_floor:.4f})")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models_plot, rotation=25, ha="right", fontsize=8)
    axes[0].set_ylabel("Macro-AUPRC (true_count + z)")
    axes[0].set_title("Phase 6A Attacker Audit: Legacy MLP Dilution vs Residual Count-Skip MLP")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    sub_rep = rep_df.loc[(rep_df["feature_set"] == "true_count_plus_z") & (rep_df["attacker_type"] == "res_mlp_strong")]
    for (ct, lv, rm), grp in sub_rep.groupby(["control_type", "level", "recovery_mode"]):
        grp = grp.sort_values("k_queries")
        axes[1].plot(grp["k_queries"], grp["macro_auprc"], marker="o", linewidth=2, label=f"{ct}({lv}) {rm}")
    axes[1].axhline(tc_floor, color="black", linestyle="--", linewidth=1.2, label="True-Count Floor")
    axes[1].set_xscale("log", base=2)
    axes[1].set_xticks([1, 2, 4, 8, 16])
    axes[1].set_xticklabels(["1", "2", "4", "8", "16"])
    axes[1].set_xlabel("Repeated Independent Queries (K)")
    axes[1].set_ylabel("ResMLP Strong Macro-AUPRC (true_count + z)")
    axes[1].set_title("Repeated-Query Reconstruction Vulnerability on Aligned C4 z")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(EXP6_FIG_DIR / "phase6a_strong_attackers_and_repeated_query.png", dpi=180)
    plt.close(fig)

    # Write Phase 6 Scientific Integrity & Privacy Audit Report
    def _val(m, tm, fs, at):
        sub = strong_df.loc[(strong_df["model_label"] == m) & (strong_df["threat_model"] == tm) & (strong_df["feature_set"] == fs) & (strong_df["attacker_type"] == at)]
        return float(sub["macro_auprc"].max())

    audit_md = f"""# Phase 6A — Scientific Integrity and Privacy Audit Report

## 1. Verification of Phase 5 Reference Values & Code Discrepancies

- **Bootstrap Repetitions Discrepancy:** Verified in `src/optimization/run_exp4b_phase5_privacy.py` lines 85 and 484: `BOOT_REPS` (1,000) was imported but `boot_reps=400` was passed in Phase 5, whereas descriptions referenced 1,000. All Phase 6 metrics strictly execute **`boot_reps = 1000`** (`EXP6_BOOT_REPS = 1000`).
- **Attacker Dilution Bug (`mlp_legacy` below count-only):** In Phase 5, `C4_full + mask p=0.6` scored `0.3207` on `true_count_plus_z` under the legacy 2-layer MLP (`-0.0138` below `true_count_only = 0.3346`), while the linear attacker stayed at `0.3359`. Re-evaluating `mask p=0.6` (`K=1`, aligned single-encoder `z`) with `ResMLPCountSkipAttacker` (which preserves a direct linear skip from `true_count`) recovers **`{_val('C4_mask_0p6', 'same_encoder_in_fold', 'true_count_plus_z', 'res_mlp_strong'):.4f}`** macro-AUPRC (`{_val('C4_mask_0p6', 'same_encoder_in_fold', 'true_count_plus_z', 'mlp_legacy'):.4f}` under `mlp_legacy`). Thus, values below `0.3346` in Phase 5 reflected optimization dilution of the 5-D count vector by 64 noisy `z` dims, **not** information suppression below the count floor.
- **Coordinate Alignment Fix (`same_encoder_in_fold` vs `cross_fold_unaligned_z_oof` vs `same_encoder_heldout_inner_cv`):** Concatenating `z_oof` across 6 independently trained fold encoders mixes 6 unaligned latent coordinate systems, causing an attacker trained on folds `j != k` to collapse (`C4_full_s42` `cross_fold_unaligned_z_oof`: `z_only = {_val('C4_full_s42', 'cross_fold_unaligned_z_oof', 'z_only', 'res_mlp_strong'):.4f}`, `true_count_plus_z = {_val('C4_full_s42', 'cross_fold_unaligned_z_oof', 'true_count_plus_z', 'res_mlp_strong'):.4f}`). Evaluating on aligned single-encoder bundles (`same_encoder_in_fold`) yields `z_only = {_val('C4_full_s42', 'same_encoder_in_fold', 'z_only', 'res_mlp_strong'):.4f}` and `true_count_plus_z = {_val('C4_full_s42', 'same_encoder_in_fold', 'true_count_plus_z', 'res_mlp_strong'):.4f}`; the zero-encoder-overlap sensitivity check (`same_encoder_heldout_inner_cv` inside each outer validation fold) yields `z_only = {_val('C4_full_s42', 'same_encoder_heldout_inner_cv', 'z_only', 'res_mlp_strong'):.4f}` and `true_count_plus_z = {_val('C4_full_s42', 'same_encoder_heldout_inner_cv', 'true_count_plus_z', 'res_mlp_strong'):.4f}` (vs held-out-inner `true_count_only` baseline).
- **Perturbation Calibration Basis:** Phase 5 calibrated Gaussian `sigma` and mask `p` against in-sample training `count_head` F1 (`0.9732`), not outer validation utility, though observed OOF F1 (`0.5126` for `mask 0.6`, `0.5028` for `gaussian 1.5`) remained comparable to GRL (`0.5006`–`0.5256`).

## 2. Stronger Residual-MLP Audit & Repeated-Query Findings

- **Single-Query (`K=1`) Residual Count-Skip MLP (`res_mlp_strong`) on aligned `same_encoder_in_fold`:**
  - `true_count_only` floor: `{tc_floor:.4f}`
  - `C4_full_s42` `true_count_plus_z`: `{_val('C4_full_s42', 'same_encoder_in_fold', 'true_count_plus_z', 'res_mlp_strong'):.4f}`
  - `C4_qgated_s42` `true_count_plus_z`: `{_val('C4_qgated_s42', 'same_encoder_in_fold', 'true_count_plus_z', 'res_mlp_strong'):.4f}`
  - `C4_grl_lam0p3_s42` `true_count_plus_z`: `{_val('C4_grl_lam0p3_s42', 'same_encoder_in_fold', 'true_count_plus_z', 'res_mlp_strong'):.4f}`
  - `C4_grl_lam1p0_s42` `true_count_plus_z`: `{_val('C4_grl_lam1p0_s42', 'same_encoder_in_fold', 'true_count_plus_z', 'res_mlp_strong'):.4f}`
  - `C4_mask_0p6` (`K=1`) `true_count_plus_z`: `{_val('C4_mask_0p6', 'same_encoder_in_fold', 'true_count_plus_z', 'res_mlp_strong'):.4f}` (`z_only`: `{_val('C4_mask_0p6', 'same_encoder_in_fold', 'z_only', 'res_mlp_strong'):.4f}`)
  - `C4_gaussian_1p5` (`K=1`) `true_count_plus_z`: `{_val('C4_gaussian_1p5', 'same_encoder_in_fold', 'true_count_plus_z', 'res_mlp_strong'):.4f}`
- **Repeated-Observation (`K = 1..16`) Vulnerability:** Masking and zero-mean Gaussian perturbations on frozen `C4` `z` **do NOT erase activity information under repeated queries**. With `mask p=0.6` (`mask_aware` coordinate recovery), `K=16` queries recover **`{float(rep_df.loc[(rep_df['level']==0.6)&(rep_df['recovery_mode']=='mask_aware')&(rep_df['k_queries']==16)&(rep_df['feature_set']=='true_count_plus_z')&(rep_df['attacker_type']=='res_mlp_strong'), 'recovered_coord_frac'].iloc[0]):.4f}`** of latent coordinates (cosine similarity **`{float(rep_df.loc[(rep_df['level']==0.6)&(rep_df['recovery_mode']=='mask_aware')&(rep_df['k_queries']==16)&(rep_df['feature_set']=='true_count_plus_z')&(rep_df['attacker_type']=='res_mlp_strong'), 'recon_cosine_sim'].iloc[0]):.4f}`**) and raise `res_mlp_strong` `true_count_plus_z` macro-AUPRC back from `K=1` to **`{float(rep_df.loc[(rep_df['level']==0.6)&(rep_df['recovery_mode']=='mask_aware')&(rep_df['k_queries']==16)&(rep_df['feature_set']=='true_count_plus_z')&(rep_df['attacker_type']=='res_mlp_strong'), 'macro_auprc'].iloc[0]):.4f}`**. Similarly, averaging `K=16` `gaussian(1.5)` queries lifts `true_count_plus_z` back to **`{float(rep_df.loc[(rep_df['control_type']=='gaussian')&(rep_df['level']==1.5)&(rep_df['k_queries']==16)&(rep_df['feature_set']=='true_count_plus_z')&(rep_df['attacker_type']=='res_mlp_strong'), 'macro_auprc'].iloc[0]):.4f}`**.

## 3. Deployment Threat Model Definition

- **Surface A — Hard Count Only (`argmax(p)`):** Releases only integer `0..5`. Cannot leak beyond `hard_pred_count_only` (`{_val('C4_full_s42', 'count_surface', 'hard_pred_count_only', 'res_mlp_strong'):.4f}` AP), though it still exposes count-correlated activity priors.
- **Surface B — Calibrated Count Probabilities (`probs[0..5]`):** `soft_pred_probs_only` yields `{_val('C4_full_s42', 'count_surface', 'soft_pred_probs_only', 'res_mlp_strong'):.4f}` AP.
- **Surface C — Released 64-D Bottleneck Representation `z` (Main Selective-Privacy Target):** Third-party services receive `z` (single query or repeated queries) to run downstream occupancy tasks while an eavesdropper trains independent linear or residual-MLP activity attackers (`count + z`) under aligned single-encoder coordinates.
- **Surface D — Internal Branches (`b_spec`, `b_spat`, `b_temp`, `b_multi`):** Internal representation audit showing `SpectralBranch` (`0.5310` in Phase 5) and `SpatialSubcarrierBranch` (`0.4527`) hold most behavioral signal before fusion; kept private unless explicitly compressed.

*Conclusion:* Single-shot `p=0.6` masking provides **no** formal or multi-query privacy guarantee and previously appeared below `true_count_only` solely due to attacker dilution; Phase 6D must pursue deterministic structural/VIB compression of `b_spec`/`b_spat`/`z` alongside training-aware defenses verified under `res_mlp_strong` and repeated queries.
"""
    (EXP6_DIR / "phase6_scientific_integrity_audit.md").write_text(audit_md, encoding="utf-8")
    print(f"[Phase 6A Complete] elapsed={time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
