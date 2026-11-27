"""Experiment 4B Phase 4: Controlled one-factor-at-a-time 2.4 GHz and Class-0 ablations.

Evaluates targeted interventions on the strongest validated Phase 3 architecture
using the locked 6-fold group-disjoint development CV (seed 42):
1. P4_base (reused from Phase 3)
2. P4_hier_head (+ hierarchical zero-vs-occupied + 1..5 occupancy head)
3. P4_ordinal_aux (+ CORAL cumulative ordinal + expected-count L1 auxiliary loss)
4. P4_quality_gating (+ signal-quality-aware gating; reused if already run in Stage A)
5. P4_noisy24g_aug (+ 2.4 GHz-targeted noisy-CSI group-safe augmentation)
6. P4_domain_coral (+ training-time-only group CORAL alignment regularization)

Original Fold 2 is never loaded, indexed, or accessed.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from optimization.exp4b_data import (  # noqa: E402
    OUT_DIR,
    atomic_write_csv,
    atomic_write_json,
    load_cached_arrays,
    load_locked_manifest,
    paired_group_bootstrap_diff,
)
from optimization.run_exp4b_phase1_to_3 import (  # noqa: E402
    FIG_DIR,
    METRIC_DIR,
    PRED_DIR,
    run_cv_experiment,
)


def audit_class0_domain_coverage(m6: pd.DataFrame) -> pd.DataFrame:
    """Explicitly document the 4 available Class-0 development groups across band/env/fold."""
    c0 = m6.loc[m6["number_of_users"] == 0]
    rows = []
    for gid, sub in c0.groupby("group_id", sort=True):
        rows.append(
            {
                "group_id": int(gid),
                "n_samples": int(len(sub)),
                "environment": str(sub["environment"].iloc[0]),
                "wifi_band": float(sub["wifi_band"].iloc[0]),
                "provisional_fold": int(sub["provisional_fold"].iloc[0]),
                "cv_fold_6fold": int(sub["cv_fold"].iloc[0]),
            }
        )
    df = pd.DataFrame(rows)
    atomic_write_csv(df, METRIC_DIR / "exp4b_phase4_class0_domain_audit.csv")
    return df


def plot_phase4_ablations(summary_df: pd.DataFrame) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    labels = summary_df["ablation_name"].tolist()
    x = np.arange(len(labels))

    axes[0].bar(x, summary_df["pooled_oof_fixed6_macro_f1"], color="#4c72b0", edgecolor="black", alpha=0.9)
    axes[0].axhline(summary_df.iloc[0]["pooled_oof_fixed6_macro_f1"], color="black", linestyle="--", linewidth=1)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=28, ha="right", fontsize=8.5)
    axes[0].set_ylabel("Pooled Fixed-6 Macro-F1")
    axes[0].set_title("Overall 6-Fold Macro-F1")
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(x, summary_df["pooled_oof_24g_fixed6_f1"], color="#dd8452", edgecolor="black", alpha=0.9)
    axes[1].axhline(summary_df.iloc[0]["pooled_oof_24g_fixed6_f1"], color="black", linestyle="--", linewidth=1)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=28, ha="right", fontsize=8.5)
    axes[1].set_ylabel("2.4 GHz Fixed-6 Macro-F1")
    axes[1].set_title("2.4 GHz Occupancy Macro-F1")
    axes[1].grid(axis="y", alpha=0.3)

    w = 0.36
    axes[2].bar(x - w / 2, summary_df["pooled_oof_24g_class0_recall"], width=w, label="2.4 GHz C0 Recall", color="#c44e52", edgecolor="black")
    axes[2].bar(x + w / 2, summary_df["pooled_oof_50g_class0_recall"], width=w, label="5.0 GHz C0 Recall", color="#55a868", edgecolor="black")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, rotation=28, ha="right", fontsize=8.5)
    axes[2].set_ylabel("Class-0 Recall")
    axes[2].set_title("Zero-Occupancy Recall by Band")
    axes[2].legend(fontsize=8)
    axes[2].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "exp4b_phase4_24g_ablations.png", dpi=180)
    plt.close(fig)


def main() -> None:
    t0 = time.monotonic()
    cfg_p3 = json.loads((OUT_DIR / "config_phase1_to_3.json").read_text(encoding="utf-8"))
    top_arch = str(cfg_p3["selected_strongest_arch"])
    base_tag = str(cfg_p3["strongest_s42_tag"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m6 = load_locked_manifest("6fold")
    arrays = load_cached_arrays()
    c0_audit = audit_class0_domain_coverage(m6)
    print(f"[Phase 4] Strongest arch={top_arch} (base={base_tag}) | Class-0 groups={len(c0_audit)} (note small-sample domain ceiling)", flush=True)

    ablation_specs = [
        ("P4_base", base_tag, dict(arch=top_arch, stem_ch=96, fusion="concat", head_type="flat", ordinal_aux=False, aug_mode="standard", domain_coral_weight=0.0)),
        ("P4_hier_head", f"P4_{top_arch}_hier_s42", dict(arch=top_arch, stem_ch=96, fusion="concat", head_type="hierarchical", ordinal_aux=False, aug_mode="standard", domain_coral_weight=0.0)),
        ("P4_ordinal_aux", f"P4_{top_arch}_ord_s42", dict(arch=top_arch, stem_ch=96, fusion="concat", head_type="flat", ordinal_aux=True, aug_mode="standard", domain_coral_weight=0.0)),
        ("P4_quality_gating", f"{top_arch}_qgated_s42", dict(arch=top_arch, stem_ch=96, fusion="quality_gated", head_type="flat", ordinal_aux=False, aug_mode="standard", domain_coral_weight=0.0)),
        ("P4_noisy24g_aug", f"P4_{top_arch}_noisy24g_s42", dict(arch=top_arch, stem_ch=96, fusion="concat", head_type="flat", ordinal_aux=False, aug_mode="noisy24g", domain_coral_weight=0.0)),
        ("P4_domain_coral", f"P4_{top_arch}_coral0p05_s42", dict(arch=top_arch, stem_ch=96, fusion="concat", head_type="flat", ordinal_aux=False, aug_mode="standard", domain_coral_weight=0.05)),
    ]

    oofs: Dict[str, pd.DataFrame] = {}
    evals: Dict[str, dict] = {}
    rows: List[dict] = []
    env_rows: List[dict] = []

    for abl_name, run_tag, kw in ablation_specs:
        oof, _, ev = run_cv_experiment(
            run_tag=run_tag,
            protocol="6fold",
            manifest_df=m6,
            arrays=arrays,
            device=device,
            seed=42,
            **kw,
        )
        oofs[abl_name] = oof
        evals[abl_name] = ev
        row = dict(ev["summary"])
        row["ablation_name"] = abl_name
        rows.append(row)
        for env_name, d in ev["by_environment"].items():
            env_rows.append({"ablation_name": abl_name, "run_tag": run_tag, "environment": env_name, **d})

    # Check if 2+ single interventions beat P4_base on 2.4G F1 or 2.4G C0 recall without hurting MAE/F1
    base_s = evals["P4_base"]["summary"]
    helpful = []
    for abl_name, _, kw in ablation_specs[1:]:
        s = evals[abl_name]["summary"]
        gain_24g = s["pooled_oof_24g_fixed6_f1"] - base_s["pooled_oof_24g_fixed6_f1"]
        gain_c0_24 = s["pooled_oof_24g_class0_recall"] - base_s["pooled_oof_24g_class0_recall"]
        no_collapse = (s["pooled_oof_fixed6_macro_f1"] >= base_s["pooled_oof_fixed6_macro_f1"] - 0.01) and (
            s["pooled_oof_mae"] <= base_s["pooled_oof_mae"] + 0.03
        )
        if no_collapse and (gain_24g > 0.005 or gain_c0_24 > 0.01):
            helpful.append((abl_name, kw))

    if len(helpful) >= 2:
        comb_kw = dict(arch=top_arch, stem_ch=96, fusion="concat", head_type="flat", ordinal_aux=False, aug_mode="standard", domain_coral_weight=0.0)
        for _, hkw in helpful:
            for k, v in hkw.items():
                if v != ablation_specs[0][2][k]:
                    comb_kw[k] = v
        oof_c, _, ev_c = run_cv_experiment(
            run_tag=f"P4_{top_arch}_combined_s42",
            protocol="6fold",
            manifest_df=m6,
            arrays=arrays,
            device=device,
            seed=42,
            **comb_kw,
        )
        oofs["P4_combined"] = oof_c
        evals["P4_combined"] = ev_c
        row_c = dict(ev_c["summary"])
        row_c["ablation_name"] = "P4_combined"
        rows.append(row_c)
        for env_name, d in ev_c["by_environment"].items():
            env_rows.append({"ablation_name": "P4_combined", "run_tag": f"P4_{top_arch}_combined_s42", "environment": env_name, **d})

    summary_df = pd.DataFrame(rows)
    atomic_write_csv(summary_df, METRIC_DIR / "exp4b_phase4_24g_summary.csv")
    atomic_write_csv(pd.DataFrame(env_rows), METRIC_DIR / "exp4b_phase4_24g_by_environment.csv")

    # Paired bootstrap vs P4_base (overall + 2.4G band)
    m6_24 = m6.loc[m6["wifi_band"] == 2.4].copy()
    boot_rows = []
    for abl_name in summary_df["ablation_name"]:
        if abl_name == "P4_base":
            continue
        diff_all = paired_group_bootstrap_diff(oofs[abl_name], oofs["P4_base"], m6)
        oof_a_24 = oofs[abl_name].loc[oofs[abl_name]["label"].isin(m6_24["label"])]
        oof_b_24 = oofs["P4_base"].loc[oofs["P4_base"]["label"].isin(m6_24["label"])]
        diff_24 = paired_group_bootstrap_diff(oof_a_24, oof_b_24, m6_24)
        boot_rows.append(
            {
                "ablation_name": abl_name,
                "delta_overall_f1": diff_all["delta_pooled_f1"],
                "overall_f1_ci95_low": diff_all["f1_ci95_low"],
                "overall_f1_ci95_high": diff_all["f1_ci95_high"],
                "delta_overall_mae": diff_all["delta_pooled_mae"],
                "delta_24g_f1": diff_24["delta_pooled_f1"],
                "f1_24g_ci95_low": diff_24["f1_ci95_low"],
                "f1_24g_ci95_high": diff_24["f1_ci95_high"],
                "delta_24g_c0_recall": evals[abl_name]["summary"]["pooled_oof_24g_class0_recall"]
                - base_s["pooled_oof_24g_class0_recall"],
            }
        )
    atomic_write_csv(pd.DataFrame(boot_rows), METRIC_DIR / "exp4b_phase4_24g_paired_bootstrap.csv")

    plot_phase4_ablations(summary_df)
    atomic_write_json(
        {
            "top_arch": top_arch,
            "class0_groups_audit": c0_audit.to_dict(orient="records"),
            "helpful_single_interventions": [h[0] for h in helpful],
            "elapsed_seconds": round(time.monotonic() - t0, 2),
        },
        OUT_DIR / "config_phase4.json",
    )
    print(f"[Phase 4 Complete] elapsed={time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
