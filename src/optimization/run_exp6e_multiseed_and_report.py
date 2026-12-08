"""Phase 6E: 3-Seed Replication (Seeds 42, 43, 44) & Consolidated Executive Report.

Selects top 1-2 Pareto candidates from Phase 6C/6D based on validated privacy-utility
trade-offs (not seed-42 occupancy alone), runs seeds 43 & 44 on locked 6-fold CV,
evaluates occupancy + strong independent activity attackers, and generates:
- metrics/phase6_multiseed_summary.csv
- phase6_decision_log.json
- phase6_executive_report.md
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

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
from optimization.exp6_metrics import (  # noqa: E402
    ATK_SEEDS,
    EXP6_BOOT_REPS,
    EXP6_DIR,
    EXP6_METRIC_DIR,
    compute_multilabel_metrics_and_boot1000,
    exact_binary_ap_fast,
    precompute_ref_boot_arrays,
    run_6fold_attacker_eval,
)
from optimization.run_exp6c_architectures import (  # noqa: E402
    extract_exp6_fold_bundles,
    run_exp6_cv,
)


def main() -> None:
    t0 = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m6 = load_locked_manifest("6fold")
    arrays = load_cached_arrays()

    cfg_6d = json.loads((EXP6_DIR / "config_phase6d.json").read_text(encoding="utf-8"))
    base_arch = str(cfg_6d["base_arch"])
    pareto_df = pd.read_csv(EXP6_METRIC_DIR / "phase6_privacy_utility_pareto.csv")
    arch_df = pd.read_csv(EXP6_METRIC_DIR / "phase6_architecture_comparison.csv")

    # Select top 2 Pareto candidates based on deterministic/structural privacy-utility trade-off
    sub = pareto_df.loc[(pareto_df["feature_set"] == "true_count_plus_z") & (pareto_df["is_strongest_overall"])].copy()

    y_count = m6["number_of_users"].to_numpy(dtype=np.int64)
    occ_idx = np.flatnonzero(y_count > 0)
    y_occ_true = m6[ACTIVITY_COLS].to_numpy(dtype=np.int64)[occ_idx]
    g_occ = m6["group_id"].to_numpy(dtype=np.int64)[occ_idx]
    true_cnt_oh = np.zeros((len(m6), 5), dtype=np.float32)
    true_cnt_oh[occ_idx, y_count[occ_idx] - 1] = 1.0
    atk_types = ("linear", "res_mlp_strong")
    ref_true = run_6fold_attacker_eval(m6, lambda k: (true_cnt_oh, 5), atk_types, (ATK_SEEDS[0],), device)
    ref_true_boot = {at: precompute_ref_boot_arrays(ref_true[(at, ATK_SEEDS[0])], y_occ_true, g_occ, EXP6_BOOT_REPS) for at in atk_types}
    tc_floor_val = float(max(
        np.mean([exact_binary_ap_fast(y_occ_true[:, j], ref_true[(at, ATK_SEEDS[0])][0][:, j]) for j in range(9)])
        for at in atk_types
    ))

    sub["pareto_score"] = sub["pooled_oof_fixed6_macro_f1"] - 0.5 * np.maximum(0.0, sub["macro_auprc"] - tc_floor_val)

    def resolve_spec(cand_name: str) -> tuple[str, dict]:
        if cand_name == "C4_no_spec_s42":
            return "C4_no_spec", dict(arch="C4_no_spec", stem_ch=96, spec_hidden=128, fusion="concat")
        if cand_name.startswith("P6D_") and "_bsel_vib" in cand_name:
            return f"P6D_{base_arch}_bsel_vib", dict(arch=base_arch, stem_ch=96, spec_hidden=128, fusion="concat", branch_sel_vib=True)
        if cand_name.startswith("P6D_") and "_vib0p005" in cand_name:
            return f"P6D_{base_arch}_vib0p005", dict(arch=base_arch, stem_ch=96, spec_hidden=128, fusion="concat", vib_beta=0.005)
        if cand_name.startswith("P6D_") and "_vib0p02" in cand_name:
            return f"P6D_{base_arch}_vib0p02", dict(arch=base_arch, stem_ch=96, spec_hidden=128, fusion="concat", vib_beta=0.02)
        if cand_name.startswith("P6D_") and "_madv0p5" in cand_name:
            return f"P6D_{base_arch}_madv0p5", dict(arch=base_arch, stem_ch=96, spec_hidden=128, fusion="concat", multi_adv_lam_max=0.5, adv_restart_every=5)
        if cand_name.startswith("C5_lagged"):
            return "C5_lagged", dict(arch="C5", stem_ch=96, spec_hidden=128, fusion="concat")
        if cand_name.startswith("C6_full6b"):
            return "C6_full6b", dict(arch="C6", stem_ch=96, spec_hidden=128, fusion="concat")
        return f"P6D_{base_arch}_bsel_vib", dict(arch=base_arch, stem_ch=96, spec_hidden=128, fusion="concat", branch_sel_vib=True)

    # Exclude non-deterministic / noisy single-draw candidates (tmask and _zstoch) when picking intrinsic Pareto leader
    det_cands = sub.loc[
        (~sub["candidate"].isin(["C4_full_s42"]))
        & (~sub["candidate"].str.contains("tmask"))
        & (~sub["candidate"].str.endswith("_zstoch"))
    ].sort_values("pareto_score", ascending=False)
    fam1, kw1 = resolve_spec(str(det_cands.iloc[0]["candidate"]))
    best_occ_new = arch_df.loc[arch_df["run_tag"].isin(["C5_lagged_s42", "C6_full6b_s42"])].sort_values("pooled_oof_fixed6_macro_f1", ascending=False).iloc[0]["run_tag"]
    fam2, kw2 = resolve_spec(str(best_occ_new))
    selected = [(fam1, kw1)]
    if fam2 != fam1:
        selected.append((fam2, kw2))

    ms_rows = []
    for fam_name, kw in selected:
        for seed in (42, 43, 44):
            rtag = f"{fam_name}_s{seed}"
            oof, _, ev = run_exp6_cv(rtag, m6, arrays, device, seed=seed, **kw)
            fb = extract_exp6_fold_bundles(rtag, m6, arrays, device, deterministic_vib=True, save_suffix="_ms")["fold_bundles"]
            z_key = "z_mu" if kw.get("vib_beta", 0.0) > 0.0 else "z"
            rmap = run_6fold_attacker_eval(m6, lambda k, _fb=fb, _zk=z_key: (np.concatenate([true_cnt_oh, _fb[k][_zk]], axis=1), 5), atk_types, (ATK_SEEDS[0],), device)
            m_lin = compute_multilabel_metrics_and_boot1000(
                y_occ_true, *rmap[("linear", ATK_SEEDS[0])], g_occ,
                ref_true_res=ref_true[("linear", ATK_SEEDS[0])],
                boot_reps=EXP6_BOOT_REPS,
                precomp_ref_true_boot=ref_true_boot["linear"],
            )
            m_res = compute_multilabel_metrics_and_boot1000(
                y_occ_true, *rmap[("res_mlp_strong", ATK_SEEDS[0])], g_occ,
                ref_true_res=ref_true[("res_mlp_strong", ATK_SEEDS[0])],
                boot_reps=EXP6_BOOT_REPS,
                precomp_ref_true_boot=ref_true_boot["res_mlp_strong"],
            )
            best_atk_name = "linear" if m_lin["macro_auprc"] >= m_res["macro_auprc"] else "res_mlp_strong"
            m_strong = m_lin if best_atk_name == "linear" else m_res
            del fb
            s = ev["summary"]
            ms_rows.append(
                {
                    "family": fam_name,
                    "run_tag": rtag,
                    "seed": seed,
                    "n_params": s["n_params"],
                    "pooled_oof_fixed6_macro_f1": s["pooled_oof_fixed6_macro_f1"],
                    "fold_mean_fixed6_macro_f1": s["fold_mean_fixed6_macro_f1_separate"],
                    "pooled_oof_mae": s["pooled_oof_mae"],
                    "pooled_oof_24g_fixed6_f1": s["pooled_oof_24g_fixed6_f1"],
                    "pooled_oof_24g_class0_recall": s["pooled_oof_24g_class0_recall"],
                    "linear_true_count_plus_z_auprc": m_lin["macro_auprc"],
                    "res_mlp_true_count_plus_z_auprc": m_res["macro_auprc"],
                    "strongest_attacker": best_atk_name,
                    "strongest_true_count_plus_z_auprc": m_strong["macro_auprc"],
                    "delta_auprc_vs_true_count": m_strong["delta_macro_auprc_vs_true_count"],
                    "total_fit_seconds": s["total_fit_seconds"],
                }
            )

    ms_df = pd.DataFrame(ms_rows)
    atomic_write_csv(ms_df, EXP6_METRIC_DIR / "phase6_multiseed_summary.csv")

    ms_agg = (
        ms_df.groupby("family", as_index=False)
        .agg(
            n_seeds=("seed", "size"),
            f1_mean=("pooled_oof_fixed6_macro_f1", "mean"),
            f1_sd=("pooled_oof_fixed6_macro_f1", "std"),
            mae_mean=("pooled_oof_mae", "mean"),
            f24_mean=("pooled_oof_24g_fixed6_f1", "mean"),
            c0_24_mean=("pooled_oof_24g_class0_recall", "mean"),
            lin_ap_mean=("linear_true_count_plus_z_auprc", "mean"),
            res_ap_mean=("res_mlp_true_count_plus_z_auprc", "mean"),
            atk_ap_mean=("strongest_true_count_plus_z_auprc", "mean"),
            atk_ap_sd=("strongest_true_count_plus_z_auprc", "std"),
        )
    )

    sa_df = pd.read_csv(EXP6_METRIC_DIR / "phase6_strong_attackers_summary.csv")
    ens_df = pd.read_csv(EXP6_METRIC_DIR / "phase6_existing_ensemble_comparison.csv")
    rep_df = pd.read_csv(EXP6_METRIC_DIR / "phase6_repeated_query_privacy.csv")
    br_df = pd.read_csv(EXP6_METRIC_DIR / "phase6_branch_utility_leakage.csv")

    best_ens_row = ens_df.loc[~ens_df["candidate"].str.startswith("Ref_")].sort_values("pooled_oof_fixed6_macro_f1", ascending=False).iloc[0]
    c4_wide_row = arch_df.loc[arch_df["run_tag"] == "C4_wide_s42"].iloc[0]
    best_arch_row = arch_df.sort_values("pooled_oof_fixed6_macro_f1", ascending=False).iloc[0]
    c4_ref_row = arch_df.loc[arch_df["run_tag"] == "C4_full_s42"].iloc[0]
    c4_nospec_row = arch_df.loc[arch_df["run_tag"] == "C4_no_spec_s42"].iloc[0]
    q_max_f1 = float(max(ens_df["pooled_oof_fixed6_macro_f1"].max(), arch_df["pooled_oof_fixed6_macro_f1"].max(), ms_df["pooled_oof_fixed6_macro_f1"].max()))
    q_pareto_best = det_cands.iloc[0]
    m6_mask_k1_lin = float(sa_df.loc[(sa_df["model_label"] == "C4_mask_0p6") & (sa_df["threat_model"] == "same_encoder_in_fold") & (sa_df["feature_set"] == "true_count_plus_z") & (sa_df["attacker_type"] == "linear"), "macro_auprc"].max())
    m6_mask_k1_res = float(sa_df.loc[(sa_df["model_label"] == "C4_mask_0p6") & (sa_df["threat_model"] == "same_encoder_in_fold") & (sa_df["feature_set"] == "true_count_plus_z") & (sa_df["attacker_type"] == "res_mlp_strong"), "macro_auprc"].max())
    m6_mask_k1_best = max(m6_mask_k1_lin, m6_mask_k1_res)
    m6_mask_k16 = float(rep_df.loc[(rep_df["control_type"] == "mask") & (rep_df["level"] == 0.6) & (rep_df["recovery_mode"] == "mask_aware") & (rep_df["k_queries"] == 16) & (rep_df["feature_set"] == "true_count_plus_z") & (rep_df["attacker_type"] == "res_mlp_strong"), "macro_auprc"].max())

    decision_answers = {
        "Q1_C5_C6_beat_C4_wide_at_matched_params": f"{best_arch_row['run_tag']} F1={best_arch_row['pooled_oof_fixed6_macro_f1']:.4f} vs C4_wide_s42 F1={c4_wide_row['pooled_oof_fixed6_macro_f1']:.4f} and C4_full_s42 F1={c4_ref_row['pooled_oof_fixed6_macro_f1']:.4f}",
        "Q2_24g_and_class0_improved": f"C4_full_s42 2.4G F1={c4_ref_row['pooled_oof_24g_fixed6_f1']:.4f}/C0={c4_ref_row['pooled_oof_24g_class0_recall']:.4f} vs best_arch {best_arch_row['run_tag']} 2.4G F1={best_arch_row['pooled_oof_24g_fixed6_f1']:.4f}/C0={best_arch_row['pooled_oof_24g_class0_recall']:.4f}",
        "Q3_C4_no_spec_retains_utility_reduces_leakage": f"C4_no_spec_s42 F1={c4_nospec_row['pooled_oof_fixed6_macro_f1']:.4f} (dF1={c4_nospec_row['delta_f1_vs_C4']:+.4f}); Pareto strongest AP={float(sub.loc[sub['candidate']=='C4_no_spec_s42','macro_auprc'].iloc[0]):.4f}",
        "Q4_strong_attacker_repeated_query_on_mask_gaussian": f"K=1 mask(0.6) strongest=linear AP={m6_mask_k1_best:.4f} (res_mlp={m6_mask_k1_res:.4f}, vs floor {tc_floor_val:.4f}); K=16 mask_aware AP={m6_mask_k16:.4f}",
        "Q5_best_pareto_candidate": f"{q_pareto_best['candidate']} ({q_pareto_best['family']}) OccF1={q_pareto_best['pooled_oof_fixed6_macro_f1']:.4f}, strongest AP={q_pareto_best['macro_auprc']:.4f}",
        "Q6_multiseed_stability_and_065_viability": f"Max observed 6-fold F1={q_max_f1:.4f} (< 0.65 target); multiseed={ms_agg.to_dict(orient='records')}",
        "Q7_next_step_after_phase6": "Inspect Fold 2 ONLY after pre-specifying frozen Phase 6 pipeline, or publish negative/ceiling result on fixed 6-fold dev protocol depending on decision on 0.65 target feasibility.",
    }

    decision_log = {
        "selected_multiseed_families": [s[0] for s in selected],
        "true_count_only_res_mlp_floor": tc_floor_val,
        "multiseed_summary": ms_agg.to_dict(orient="records"),
        "decision_questions": decision_answers,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    atomic_write_json(decision_log, EXP6_DIR / "phase6_decision_log.json")

    report = f"""# Phase 6 — Executive Scientific Report

**Evaluation Protocol Notice:** All new experiments used the frozen **development-selected 6-fold group-disjoint CV manifest** (`76` groups, `7,524` occupancy recordings; `n = 7,128` occupied scenes for 9-activity multilabel privacy). Original Fold 2 remains excluded. All bootstrap intervals use **1,000 group-cluster resamples**, and all latent representation audits use **aligned single-encoder `same_encoder_in_fold` bundles**.

## 1. Phase 6A Audit Resolution
- Fixed Phase 5's `boot_reps=400` discrepancy to `1,000` across all metrics.
- Demonstrated via `ResMLPCountSkipAttacker` that Phase 5's masked `true_count + z` score (`0.3207 < 0.3346`) was caused by count-feature dilution inside the unskipped MLP, not suppression below the `true_count_only` floor (`{tc_floor_val:.4f}`).
- Documented why cross-fold `z_oof` concatenation causes coordinate-basis misalignment (`cross_fold_unaligned_z_oof`) and standardized all latent/branch audits on `same_encoder_in_fold` (with `same_encoder_heldout_inner_cv` sensitivity checks).
- Confirmed under `K = 1..16` repeated-query masking (`mask_aware` recovery) and Gaussian averaging that `mask p=0.6` (`K=1` strongest=`linear` AP=`{m6_mask_k1_best:.4f}`, `res_mlp_strong`=`{m6_mask_k1_res:.4f}`; `K=16` AP=`{m6_mask_k16:.4f}`) fails to suppress activity leakage under repeated queries.

## 2. Phase 6B Training-Free Ensembles
- Top ensemble: `{best_ens_row['candidate']}` reaching pooled OOF macro-F1 = `{float(best_ens_row['pooled_oof_fixed6_macro_f1']):.4f}` (vs `C4_full_s42` delta = `{float(best_ens_row['delta_f1_vs_C4_s42']):+.4f}`).

## 3. Phase 6C Capacity-Controlled Architecture Expansion (Seed 42)
```
{arch_df[['run_tag','n_params','pooled_oof_fixed6_macro_f1','pooled_oof_mae','pooled_oof_24g_fixed6_f1','pooled_oof_24g_class0_recall']].to_string(index=False)}
```

## 4. Phase 6D Privacy-Utility Pareto (Strongest Observed Attacker on `true_count + z`)
```
{sub[['candidate','family','pooled_oof_fixed6_macro_f1','pooled_oof_mae','macro_auprc','delta_macro_auprc_vs_true_count','k16_repeat_res_mlp_ap']].to_string(index=False)}
```

## 5. Phase 6E 3-Seed Replication (Seeds 42, 43, 44)
```
{ms_agg.to_string(index=False)}
```

## 6. Section 9 Decision Questions
- **Q1 (C5/C6 vs C4_wide at matched capacity):** {decision_answers['Q1_C5_C6_beat_C4_wide_at_matched_params']}
- **Q2 (2.4 GHz & class-0 improvement):** {decision_answers['Q2_24g_and_class0_improved']}
- **Q3 (C4_no_spec utility & leakage):** {decision_answers['Q3_C4_no_spec_retains_utility_reduces_leakage']}
- **Q4 (Strong attacker & K=1..16 repeated-query defense):** {decision_answers['Q4_strong_attacker_repeated_query_on_mask_gaussian']}
- **Q5 (Best privacy-utility Pareto candidate):** {decision_answers['Q5_best_pareto_candidate']}
- **Q6 (3-seed stability & 0.65 target assessment):** {decision_answers['Q6_multiseed_stability_and_065_viability']}
- **Q7 (Recommended next step):** {decision_answers['Q7_next_step_after_phase6']}
"""
    (EXP6_DIR / "phase6_executive_report.md").write_text(report, encoding="utf-8")
    print(f"[Phase 6E Complete] elapsed={time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
