"""Phase 6D: Privacy-Aware Representation Optimization & Pareto Frontier Evaluation.

Evaluates controlled privacy interventions beyond simple lambda-GRL:
A. Training-aware masking (train_mask_p=0.5) with clean, p=0.5, p=0.6, and K=16 audit
B. Branch-selective variational compression of high-leakage spectral/spatial branches
C. Global supervised VIB on fused 64-D z (vib_beta = 0.005, 0.02; auditing z_mu & stochastic K=1/16)
D. Conditional multi-restart adversarial ensemble (M=3 heads restarted every 5 epochs, lam_max=0.5)

All evaluations use res_mlp_strong (2 seeds), mlp_legacy, and linear attackers with
1,000-resample group-cluster bootstrap CIs on locked 6-fold CV (n=7,128 occupied scenes).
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
import torch.nn.functional as F

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from optimization.exp4b_data import (  # noqa: E402
    ACTIVITY_COLS,
    OUT_DIR as P5_DIR,
    atomic_write_csv,
    atomic_write_json,
    compute_oof_summary_metrics,
    load_cached_arrays,
    load_locked_manifest,
)
from optimization.exp6_metrics import (  # noqa: E402
    ATK_SEEDS,
    EXP6_BOOT_REPS,
    EXP6_DIR,
    EXP6_FIG_DIR,
    EXP6_METRIC_DIR,
    EXP6_MODEL_DIR,
    compute_multilabel_metrics_and_boot1000,
    exact_binary_ap_fast,
    precompute_ref_boot_arrays,
    run_6fold_attacker_eval,
)
from optimization.exp6_models import MultiBranchExp6Net  # noqa: E402
from optimization.run_exp6a_audit_and_strong_attackers import (  # noqa: E402
    apply_perturbation,
    load_or_extract_bundle,
)
from optimization.run_exp6c_architectures import (  # noqa: E402
    extract_exp6_fold_bundles,
    run_exp6_cv,
)


def eval_privacy_suite_for_z(
    label: str,
    family: str,
    util_summary: dict,
    fold_bundles: Dict[int, dict],
    m6: pd.DataFrame,
    ref_true_all: dict,
    ref_true_boot: dict,
    device: torch.device,
    z_key: str = "z",
    clean_fold_bundles: Optional[Dict[int, dict]] = None,
    rep_k16_mask_p: float = 0.0,
) -> List[dict]:
    """Evaluate linear, mlp_legacy, and res_mlp_strong (2 seeds) on aligned fold_bundles[k]."""
    y_count = m6["number_of_users"].to_numpy(dtype=np.int64)
    cv_fold = m6["cv_fold"].to_numpy(dtype=np.int64)
    occ_idx = np.flatnonzero(y_count > 0)
    y_occ_true = m6[ACTIVITY_COLS].to_numpy(dtype=np.int64)[occ_idx]
    g_occ = m6["group_id"].to_numpy(dtype=np.int64)[occ_idx]
    true_cnt_oh = np.zeros((len(m6), 5), dtype=np.float32)
    true_cnt_oh[occ_idx, y_count[occ_idx] - 1] = 1.0

    atk_types = ("linear", "mlp_legacy", "res_mlp_strong")
    res_zo = run_6fold_attacker_eval(m6, lambda k: (fold_bundles[k][z_key], 0), atk_types, ATK_SEEDS, device)
    res_tcz = run_6fold_attacker_eval(m6, lambda k: (np.concatenate([true_cnt_oh, fold_bundles[k][z_key]], axis=1), 5), atk_types, ATK_SEEDS, device)
    res_pcz = run_6fold_attacker_eval(m6, lambda k: (np.concatenate([fold_bundles[k]["probs"], fold_bundles[k][z_key]], axis=1), 6), atk_types, ATK_SEEDS, device)
    ref_pred = run_6fold_attacker_eval(m6, lambda k: (fold_bundles[k]["probs"], 6), atk_types, ATK_SEEDS, device)

    # K=16 repeated-query mask-aware recovery on aligned clean fold_bundles[k]["z"]
    k16_ap = float("nan")
    if rep_k16_mask_p > 0.0:
        src_fb = clean_fold_bundles if clean_fold_bundles is not None else fold_bundles
        z_by_f = {}
        for k in range(6):
            tr_idx = np.flatnonzero(cv_fold != k)
            zp, _, _, _ = apply_perturbation(src_fb[k][z_key], tr_idx, "mask", rep_k16_mask_p, 16, "mask_aware", 20261127 + k * 31)
            z_by_f[k] = zp
        rk16 = run_6fold_attacker_eval(m6, lambda k, _z=z_by_f: (np.concatenate([true_cnt_oh, _z[k]], axis=1), 5), ("res_mlp_strong",), (ATK_SEEDS[0],), device)
        mk16 = compute_multilabel_metrics_and_boot1000(
            y_occ_true, *rk16[("res_mlp_strong", ATK_SEEDS[0])], g_occ,
            ref_true_res=ref_true_all[("res_mlp_strong", ATK_SEEDS[0])],
            boot_reps=EXP6_BOOT_REPS,
            precomp_ref_true_boot=ref_true_boot[("res_mlp_strong", ATK_SEEDS[0])],
        )
        k16_ap = mk16["macro_auprc"]

    ref_pred_boot = {k: precompute_ref_boot_arrays(v, y_occ_true, g_occ, EXP6_BOOT_REPS) for k, v in ref_pred.items()}
    rows = []
    for fs_name, rmap in [("z_only", res_zo), ("true_count_plus_z", res_tcz), ("pred_count_plus_z", res_pcz)]:
        best_ap = -1.0
        best_pair = None
        per_type_best = {}
        for atype in atk_types:
            best_sd = max(
                ATK_SEEDS,
                key=lambda sd: float(
                    compute_multilabel_metrics_and_boot1000(
                        y_occ_true, *rmap[(atype, sd)], g_occ, boot_reps=10
                    )["macro_auprc"]
                ),
            )
            m = compute_multilabel_metrics_and_boot1000(
                y_occ_true,
                *rmap[(atype, best_sd)],
                g_occ,
                ref_true_res=ref_true_all[(atype, best_sd)],
                ref_pred_res=ref_pred[(atype, best_sd)],
                boot_reps=EXP6_BOOT_REPS,
                precomp_ref_true_boot=ref_true_boot[(atype, best_sd)],
                precomp_ref_pred_boot=ref_pred_boot[(atype, best_sd)],
            )
            aps = m.pop("aps"); m.pop("cal_f1s")
            per_type_best[atype] = (best_sd, m, aps)
            if m["macro_auprc"] > best_ap:
                best_ap = m["macro_auprc"]
                best_pair = (atype, best_sd)

        for atype, (sd, m, aps) in per_type_best.items():
            rows.append(
                {
                    "candidate": label,
                    "family": family,
                    "threat_model": "same_encoder_in_fold",
                    "feature_set": fs_name,
                    "attacker_type": atype,
                    "strongest_seed": int(sd),
                    "is_strongest_overall": (atype, sd) == best_pair,
                    "pooled_oof_fixed6_macro_f1": float(util_summary["pooled_oof_fixed6_macro_f1"]),
                    "pooled_oof_mae": float(util_summary["pooled_oof_mae"]),
                    "pooled_oof_24g_fixed6_f1": float(util_summary["pooled_oof_24g_fixed6_f1"]),
                    "pooled_oof_24g_class0_recall": float(util_summary["pooled_oof_24g_class0_recall"]),
                    "pooled_oof_class0_recall": float(util_summary["pooled_oof_class0_recall"]),
                    "k16_repeat_res_mlp_ap": k16_ap if fs_name == "true_count_plus_z" else float("nan"),
                    **m,
                    "ap_nothing": aps[0],
                    "ap_walk": aps[1],
                    "ap_jump": aps[3],
                }
            )
    s_tcz = [r for r in rows if r["feature_set"] == "true_count_plus_z" and r["is_strongest_overall"]][0]
    print(
        f"  [Pareto | {label:26s}] OccF1={s_tcz['pooled_oof_fixed6_macro_f1']:.4f} MAE={s_tcz['pooled_oof_mae']:.4f} "
        f"2.4G={s_tcz['pooled_oof_24g_fixed6_f1']:.4f} | Strongest={s_tcz['attacker_type']} AP={s_tcz['macro_auprc']:.4f} "
        f"(d_true={s_tcz['delta_macro_auprc_vs_true_count']:+.4f}) k16={s_tcz['k16_repeat_res_mlp_ap']:.4f}",
        flush=True,
    )
    return rows


def eval_masked_inference_utility(
    run_tag: str,
    m6: pd.DataFrame,
    arrays: dict,
    device: torch.device,
    eval_mask_p: float,
    seed: int = 42,
) -> Tuple[dict, Dict[int, dict]]:
    """Evaluate masked OOF occupancy utility + aligned masked fold_bundles[k] under eval_mask_p."""
    cv_fold = m6["cv_fold"].to_numpy(dtype=np.int64)
    n = len(m6)
    preds_oof = np.zeros(n, dtype=np.int64)
    fold_bundles: Dict[int, dict] = {}

    for k in range(6):
        torch.manual_seed(seed + k * 31)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed + k * 31)
        ckpt = torch.load(EXP6_MODEL_DIR / f"{run_tag}_fold{k}_best.pt", map_location="cpu", weights_only=False)
        model = MultiBranchExp6Net(
            arch=ckpt["arch"], stem_ch=ckpt["stem_ch"], spec_hidden=ckpt["spec_hidden"],
            emb_dim=64, fusion=ckpt["fusion"], train_mask_p=ckpt["train_mask_p"],
            branch_sel_vib=ckpt["branch_sel_vib"], vib_beta=ckpt["vib_beta"],
        ).to(device)
        model.load_state_dict({kk: vv.to(device) for kk, vv in ckpt["state_dict"].items()})
        model.eval()
        sc = ckpt["scalers"]
        z_all = np.zeros((n, 64), dtype=np.float32)
        p_all = np.zeros((n, 6), dtype=np.float32)
        with torch.inference_mode():
            for s in range(0, n, 128):
                e = min(n, s + 128)
                raw_b = np.clip(arrays["xc_raw"][s:e].astype(np.float32) / sc["raw_rms"], -10.0, 10.0)
                den_b = np.clip(arrays["xc_den"][s:e].astype(np.float32) / sc["den_rms"], -10.0, 10.0)
                spec_b = np.clip((arrays["spec"][s:e] - sc["spec_mu"]) / sc["spec_sd"], -10.0, 10.0).astype(np.float32)
                qual_b = np.clip((arrays["qual"][s:e] - sc["qual_mu"]) / sc["qual_sd"], -10.0, 10.0).astype(np.float32)
                out = model(
                    torch.from_numpy(raw_b).to(device), torch.from_numpy(den_b).to(device),
                    torch.from_numpy(spec_b).to(device), torch.from_numpy(qual_b).to(device),
                    deterministic_vib=True, eval_mask_p=eval_mask_p,
                )
                z_all[s:e] = out["z"].cpu().numpy()
                p_all[s:e] = F.softmax(out["logits"], dim=-1).cpu().numpy()
        va_idx = np.flatnonzero(cv_fold == k)
        preds_oof[va_idx] = p_all[va_idx].argmax(axis=1)
        fold_bundles[k] = {"z": z_all, "probs": p_all}

    oof_df = pd.read_csv(EXP6_DIR / "predictions" / f"{run_tag}_6fold_oof_predictions.csv").set_index("label").loc[m6["label"].astype(str)].reset_index()
    oof_df["pred_count"] = preds_oof
    ev = compute_oof_summary_metrics(oof_df, m6)
    return ev["summary"], fold_bundles


def main() -> None:
    t0 = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m6 = load_locked_manifest("6fold")
    arrays = load_cached_arrays()

    arch_df = pd.read_csv(EXP6_METRIC_DIR / "phase6_architecture_comparison.csv")
    cands = arch_df.loc[arch_df["run_tag"].isin(["C4_full_s42", "C4_wide_s42", "C5_lagged_s42", "C6_full6b_s42"])]
    best_row = cands.sort_values("pooled_oof_fixed6_macro_f1", ascending=False).iloc[0]
    base_arch = str(best_row["arch"]) if str(best_row["arch"]) in {"C4", "C5", "C6"} else "C4"
    print(f"[Phase 6D] Selected base_arch={base_arch} (from {best_row['run_tag']} F1={best_row['pooled_oof_fixed6_macro_f1']:.4f})", flush=True)

    y_count = m6["number_of_users"].to_numpy(dtype=np.int64)
    occ_idx = np.flatnonzero(y_count > 0)
    true_cnt_oh = np.zeros((len(m6), 5), dtype=np.float32)
    true_cnt_oh[occ_idx, y_count[occ_idx] - 1] = 1.0
    atk_types = ("linear", "mlp_legacy", "res_mlp_strong")
    ref_true_all = run_6fold_attacker_eval(m6, lambda k: (true_cnt_oh, 5), atk_types, ATK_SEEDS, device)
    y_occ_true = m6[ACTIVITY_COLS].to_numpy(dtype=np.int64)[occ_idx]
    g_occ = m6["group_id"].to_numpy(dtype=np.int64)[occ_idx]
    ref_true_boot = {k: precompute_ref_boot_arrays(v, y_occ_true, g_occ, EXP6_BOOT_REPS) for k, v in ref_true_all.items()}
    tc_floor_val = float(np.mean([exact_binary_ap_fast(y_occ_true[:, j], ref_true_all[("res_mlp_strong", ATK_SEEDS[0])][0][:, j]) for j in range(9)]))

    all_rows = []

    # 1. Include C4_full_s42, C4_no_spec_s42, and base_arch unprotected references (aligned same_encoder_in_fold)
    p5_stage = pd.read_csv(P5_DIR / "metrics" / "exp4b_phase2_3_6fold_stage_a.csv")
    c4_util = p5_stage.loc[p5_stage["run_tag"] == "C4_full_s42"].iloc[0].to_dict()
    _, c4_fb = load_or_extract_bundle("C4_full_s42", m6, arrays, device)
    all_rows.extend(eval_privacy_suite_for_z("C4_full_s42", "unprotected", c4_util, c4_fb, m6, ref_true_all, ref_true_boot, device))
    del c4_fb

    nospec_util = arch_df.loc[arch_df["run_tag"] == "C4_no_spec_s42"].iloc[0].to_dict()
    nospec_fb = extract_exp6_fold_bundles("C4_no_spec_s42", m6, arrays, device)["fold_bundles"]
    all_rows.extend(eval_privacy_suite_for_z("C4_no_spec_s42", "branch_prune", nospec_util, nospec_fb, m6, ref_true_all, ref_true_boot, device))
    del nospec_fb

    if base_arch != "C4":
        base_tag_6c = str(best_row["run_tag"])
        b_fb = extract_exp6_fold_bundles(base_tag_6c, m6, arrays, device)["fold_bundles"]
        all_rows.extend(eval_privacy_suite_for_z(base_tag_6c, "unprotected", best_row.to_dict(), b_fb, m6, ref_true_all, ref_true_boot, device))
        del b_fb

    # 2. Method A: Training-Aware Masking (train_mask_p=0.5) on base_arch
    tmask_tag = f"P6D_{base_arch}_tmask0p5_s42"
    _, _, ev_tm = run_exp6_cv(tmask_tag, m6, arrays, device, arch=base_arch, stem_ch=96, spec_hidden=128, fusion="concat", train_mask_p=0.5, eval_mask_p_val=0.5, seed=42)
    tm_clean_fb = extract_exp6_fold_bundles(tmask_tag, m6, arrays, device, deterministic_vib=True, eval_mask_p=0.0, save_suffix="_clean")["fold_bundles"]
    all_rows.extend(eval_privacy_suite_for_z(f"{tmask_tag}_eval_p0", "train_mask", ev_tm["summary"], tm_clean_fb, m6, ref_true_all, ref_true_boot, device))
    for mp in (0.5, 0.6):
        um, fb_m = eval_masked_inference_utility(tmask_tag, m6, arrays, device, eval_mask_p=mp)
        all_rows.extend(eval_privacy_suite_for_z(f"{tmask_tag}_eval_p{str(mp).replace('.','p')}", "train_mask", um, fb_m, m6, ref_true_all, ref_true_boot, device, clean_fold_bundles=tm_clean_fb, rep_k16_mask_p=mp))
        del fb_m
    del tm_clean_fb

    # 3. Method B: Branch-Selective Variational Compression (b_spec & b_spat -> 8-D VIB)
    bsel_tag = f"P6D_{base_arch}_bsel_vib_s42"
    _, _, ev_bs = run_exp6_cv(bsel_tag, m6, arrays, device, arch=base_arch, stem_ch=96, spec_hidden=128, fusion="concat", branch_sel_vib=True, seed=42)
    bs_fb = extract_exp6_fold_bundles(bsel_tag, m6, arrays, device, deterministic_vib=True, save_suffix="_det")["fold_bundles"]
    all_rows.extend(eval_privacy_suite_for_z(bsel_tag, "branch_sel_vib", ev_bs["summary"], bs_fb, m6, ref_true_all, ref_true_boot, device))
    del bs_fb

    # 4. Method C: Global Supervised VIB on fused z (vib_beta = 0.005, 0.02; audit both z_mu and single-draw stochastic z)
    det_aps_bc = []
    for beta in (0.005, 0.02):
        bstr = str(beta).replace(".", "p")
        vtag = f"P6D_{base_arch}_vib{bstr}_s42"
        _, _, ev_v = run_exp6_cv(vtag, m6, arrays, device, arch=base_arch, stem_ch=96, spec_hidden=128, fusion="concat", vib_beta=beta, seed=42)
        fb_det = extract_exp6_fold_bundles(vtag, m6, arrays, device, deterministic_vib=True, save_suffix="_zmu")["fold_bundles"]
        r_v = eval_privacy_suite_for_z(f"{vtag}_zmu", "global_vib", ev_v["summary"], fb_det, m6, ref_true_all, ref_true_boot, device, z_key="z_mu")
        all_rows.extend(r_v)
        det_aps_bc.append(max(r["macro_auprc"] for r in r_v if r["feature_set"] == "true_count_plus_z"))
        del fb_det
        fb_stoch = extract_exp6_fold_bundles(vtag, m6, arrays, device, deterministic_vib=False, save_suffix="_zstoch")["fold_bundles"]
        all_rows.extend(eval_privacy_suite_for_z(f"{vtag}_zstoch", "global_vib", ev_v["summary"], fb_stoch, m6, ref_true_all, ref_true_boot, device, z_key="z"))
        del fb_stoch

    # 5. Method D: Conditional Multi-Restart Adversarial Defense (M=3 heads restarted every 5 epochs)
    if min(det_aps_bc) > tc_floor_val + 0.015:
        madv_tag = f"P6D_{base_arch}_madv0p5_s42"
        _, _, ev_ma = run_exp6_cv(madv_tag, m6, arrays, device, arch=base_arch, stem_ch=96, spec_hidden=128, fusion="concat", multi_adv_lam_max=0.5, adv_restart_every=5, seed=42)
        fb_ma = extract_exp6_fold_bundles(madv_tag, m6, arrays, device, deterministic_vib=True)["fold_bundles"]
        all_rows.extend(eval_privacy_suite_for_z(madv_tag, "multi_restart_adv", ev_ma["summary"], fb_ma, m6, ref_true_all, ref_true_boot, device))
        del fb_ma

    pareto_df = pd.DataFrame(all_rows)
    atomic_write_csv(pareto_df, EXP6_METRIC_DIR / "phase6_privacy_utility_pareto.csv")

    # Figure 6D: Pareto Plot (Strongest Attacker on true_count + z vs Occupancy F1)
    sub = pareto_df.loc[(pareto_df["feature_set"] == "true_count_plus_z") & (pareto_df["is_strongest_overall"])]
    fig, ax = plt.subplots(figsize=(9.5, 6.0))
    colors = {"unprotected": "#4c72b0", "branch_prune": "#55a868", "train_mask": "#dd8452", "branch_sel_vib": "#8172b3", "global_vib": "#c44e52", "multi_restart_adv": "#937860"}
    for _, r in sub.iterrows():
        fam = str(r["family"])
        ax.scatter(float(r["macro_auprc"]), float(r["pooled_oof_fixed6_macro_f1"]), s=100, color=colors.get(fam, "black"), edgecolors="black", zorder=4)
        ax.annotate(str(r["candidate"]), (float(r["macro_auprc"]), float(r["pooled_oof_fixed6_macro_f1"])), xytext=(5, 4), textcoords="offset points", fontsize=8)
    ax.axvline(tc_floor_val, color="black", linestyle="--", linewidth=1.2, label=f"True-Count-Only Floor ({tc_floor_val:.4f})")
    ax.set_xlabel("Strongest Independent Attacker Macro-AUPRC (true_count + z; lower = better privacy)")
    ax.set_ylabel("6-Fold Pooled OOF Occupancy Macro-F1 (higher = better utility)")
    ax.set_title("Phase 6D Privacy-Utility Pareto Trade-Off (Strongest Observed Attacker)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(EXP6_FIG_DIR / "phase6d_privacy_utility_pareto.png", dpi=180)
    plt.close(fig)

    atomic_write_json({"base_arch": base_arch, "elapsed_seconds": round(time.monotonic() - t0, 2)}, EXP6_DIR / "config_phase6d.json")
    print(f"[Phase 6D Complete] elapsed={time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
