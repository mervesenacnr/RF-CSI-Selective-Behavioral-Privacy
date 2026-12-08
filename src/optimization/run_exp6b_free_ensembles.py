"""Phase 6B: Training-Free Ensemble, Nested Recalibration, and Output-Surface Privacy Analysis.

Combines only previously saved / deterministic fold-aligned OOF predictions on locked 6-fold CV:
A. Uniform average of C4_full seeds 42, 43, 44
B. Uniform average of C4_full_s42 + C4_qgated_s42, and C4_3seed + C4_qgated_s42
C. Deterministic 6-fold B4 ExtraTrees probabilities + C4 variants (50/50 & nested inner-OOF fit)
D. Nested inner-OOF temperature scaling + prior recalibration (fit strictly on cv_fold != k)
E. Hard-count-only vs soft-probability-output privacy surfaces under stronger attackers.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from optimization.exp4b_data import (  # noqa: E402
    ACTIVITY_COLS,
    B4_FEATS_PATH,
    BOOT_REPS,
    BOOT_SEED,
    OUT_DIR as P5_DIR,
    PROJECT,
    atomic_write_csv,
    compute_oof_summary_metrics,
    load_locked_manifest,
    paired_group_bootstrap_diff,
)
from optimization.exp6_metrics import (  # noqa: E402
    ATK_SEEDS,
    EXP6_BOOT_REPS,
    EXP6_METRIC_DIR,
    compute_multilabel_metrics_and_boot1000,
    precompute_ref_boot_arrays,
    run_6fold_attacker_eval,
)
from optimization.metrics_canonical import fixed6_macro_f1  # noqa: E402

P5_PRED_DIR = P5_DIR / "predictions"
B4_EXT_OOF_PATH = PROJECT / "results" / "wimans_exp4a_extended_scaling" / "predictions" / "B4_hampel_savgol_seg_6fold_oof_predictions.csv"


def get_deterministic_b4_6fold_probs(m6: pd.DataFrame) -> np.ndarray:
    """Recompute deterministic B4 ExtraTrees probabilities and verify 100% pred_count parity."""
    b4_feats = np.load(B4_FEATS_PATH).astype(np.float32)
    b4_saved = pd.read_csv(B4_EXT_OOF_PATH).set_index("label").loc[m6["label"].astype(str)].reset_index()
    y = m6["number_of_users"].to_numpy(dtype=np.int64)
    cv_fold = m6["cv_fold"].to_numpy(dtype=np.int64)
    probs_oof = np.zeros((len(m6), 6), dtype=np.float32)
    preds_oof = np.zeros(len(m6), dtype=np.int64)

    et_params = {
        "n_estimators": 180,
        "max_features": 0.25,
        "min_samples_leaf": 2,
        "random_state": 42,
        "n_jobs": 4,
        "class_weight": "balanced_subsample",
    }
    for k in range(6):
        tr_idx = np.flatnonzero(cv_fold != k)
        va_idx = np.flatnonzero(cv_fold == k)
        clf = ExtraTreesClassifier(**et_params)
        clf.fit(b4_feats[tr_idx], y[tr_idx])
        pr = clf.predict_proba(b4_feats[va_idx]).astype(np.float32)
        probs_oof[va_idx] = pr
        preds_oof[va_idx] = clf.predict(b4_feats[va_idx]).astype(np.int64)

    exact_match = bool((preds_oof == b4_saved["pred_count"].to_numpy(dtype=np.int64)).all())
    argmax_match = float((probs_oof.argmax(axis=1) == b4_saved["pred_count"].to_numpy(dtype=np.int64)).mean())
    print(f"[Phase 6B] B4 6-fold ExtraTrees determinism check: exact_match={exact_match}, argmax_match={argmax_match:.6f}, F1={fixed6_macro_f1(y, preds_oof):.4f}", flush=True)
    return probs_oof


def nested_dirichlet_weighted_blend(probs_list: List[np.ndarray], y: np.ndarray, cv_fold: np.ndarray) -> np.ndarray:
    """Learn convex blend weights strictly on cv_fold != k OOF probs, evaluate on cv_fold == k."""
    n_models = len(probs_list)
    out_probs = np.zeros_like(probs_list[0])
    for k in range(6):
        tr_mask = cv_fold != k
        va_mask = cv_fold == k
        yt_tr = y[tr_mask]

        def nll_obj(raw_w: np.ndarray) -> float:
            ew = np.exp(raw_w - np.max(raw_w))
            w = ew / np.sum(ew)
            blend = sum(w[i] * probs_list[i][tr_mask] for i in range(n_models))
            blend = np.clip(blend, 1e-7, 1.0)
            return float(-np.mean(np.log(blend[np.arange(len(yt_tr)), yt_tr])))

        res = minimize(nll_obj, np.zeros(n_models), method="Nelder-Mead", options={"maxiter": 250})
        ew = np.exp(res.x - np.max(res.x))
        w_best = ew / np.sum(ew)
        out_probs[va_mask] = sum(w_best[i] * probs_list[i][va_mask] for i in range(n_models))
    return out_probs


def nested_temperature_and_prior_cal(probs_in: np.ndarray, y: np.ndarray, cv_fold: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Apply nested OOF temperature scaling and multinomial logistic recalibration."""
    log_p = np.log(np.clip(probs_in, 1e-6, 1.0))
    temp_out = np.zeros_like(probs_in)
    lr_out = np.zeros_like(probs_in)

    for k in range(6):
        tr_mask = cv_fold != k
        va_mask = cv_fold == k
        yt_tr = y[tr_mask]

        def temp_nll(t_arr: np.ndarray) -> float:
            t_val = float(np.exp(t_arr[0]))
            scaled = log_p[tr_mask] / t_val
            scaled = scaled - np.max(scaled, axis=1, keepdims=True)
            p = np.exp(scaled)
            p = p / p.sum(axis=1, keepdims=True)
            return float(-np.mean(np.log(np.clip(p[np.arange(len(yt_tr)), yt_tr], 1e-7, 1.0))))

        res = minimize(temp_nll, np.array([0.0]), method="Nelder-Mead")
        t_opt = float(np.exp(res.x[0]))
        sc_va = log_p[va_mask] / t_opt
        sc_va = sc_va - np.max(sc_va, axis=1, keepdims=True)
        p_va = np.exp(sc_va)
        temp_out[va_mask] = p_va / p_va.sum(axis=1, keepdims=True)

        # Multinomial logistic recalibrator on log-probabilities with class balance
        lr = LogisticRegression(C=0.5, max_iter=500, class_weight="balanced")
        lr.fit(log_p[tr_mask], yt_tr)
        lr_out[va_mask] = lr.predict_proba(log_p[va_mask]).astype(np.float32)

    return temp_out, lr_out


def main() -> None:
    t0 = time.monotonic()
    EXP6_METRIC_DIR.mkdir(parents=True, exist_ok=True)
    m6 = load_locked_manifest("6fold")
    y = m6["number_of_users"].to_numpy(dtype=np.int64)
    cv_fold = m6["cv_fold"].to_numpy(dtype=np.int64)

    def load_p5_oof(tag: str) -> Tuple[pd.DataFrame, np.ndarray]:
        df = pd.read_csv(P5_PRED_DIR / f"{tag}_6fold_oof_predictions.csv").set_index("label").loc[m6["label"].astype(str)].reset_index()
        probs = df[[f"prob_{c}" for c in range(6)]].to_numpy(dtype=np.float32)
        return df, probs

    df_c4_42, p_c4_42 = load_p5_oof("C4_full_s42")
    _, p_c4_43 = load_p5_oof("C4_ms_s43")
    _, p_c4_44 = load_p5_oof("C4_ms_s44")
    _, p_qg_42 = load_p5_oof("C4_qgated_s42")
    _, p_c2_42 = load_p5_oof("C2_temp_spec_s42")
    p_b4 = get_deterministic_b4_6fold_probs(m6)
    b4_oof_orig = pd.read_csv(B4_EXT_OOF_PATH).set_index("label").loc[m6["label"].astype(str)].reset_index()

    p_c4_3seed = (p_c4_42 + p_c4_43 + p_c4_44) / 3.0
    p_c4_qg = 0.5 * (p_c4_42 + p_qg_42)
    p_c4_3s_qg = 0.75 * p_c4_3seed + 0.25 * p_qg_42
    p_c4_b4_unif = 0.5 * (p_c4_42 + p_b4)
    p_c4_3s_b4_unif = 0.5 * (p_c4_3seed + p_b4)
    p_qg_b4_unif = 0.5 * (p_qg_42 + p_b4)
    p_all_nested = nested_dirichlet_weighted_blend([p_c4_42, p_c4_43, p_c4_44, p_qg_42, p_b4], y, cv_fold)
    p_c4_b4_nested = nested_dirichlet_weighted_blend([p_c4_3seed, p_qg_42, p_b4], y, cv_fold)
    p_c4_temp, p_c4_prior_bal = nested_temperature_and_prior_cal(p_c4_3s_b4_unif, y, cv_fold)
    p_qg_prior_bal = nested_temperature_and_prior_cal(p_qg_42, y, cv_fold)[1]

    candidates = [
        ("Ref_B4_ExtraTrees_6fold", None, b4_oof_orig),
        ("Ref_C4_full_s42", p_c4_42, None),
        ("Ref_C4_qgated_s42", p_qg_42, None),
        ("EnsA_C4_3seed_mean", p_c4_3seed, None),
        ("EnsB_C4_plus_C4qgated_50_50", p_c4_qg, None),
        ("EnsB_C4_3seed_plus_C4qgated", p_c4_3s_qg, None),
        ("EnsC_C4s42_plus_B4_50_50", p_c4_b4_unif, None),
        ("EnsC_C4_3seed_plus_B4_50_50", p_c4_3s_b4_unif, None),
        ("EnsC_C4qgated_plus_B4_50_50", p_qg_b4_unif, None),
        ("EnsC_NestedBlend_C4_3s_QG_B4", p_c4_b4_nested, None),
        ("EnsC_NestedBlend_5Models", p_all_nested, None),
        ("CalD_TempScaled_C4_3s_B4", p_c4_temp, None),
        ("CalD_PriorBal_C4_3s_B4", p_c4_prior_bal, None),
        ("CalD_PriorBal_C4qgated", p_qg_prior_bal, None),
    ]

    rows = []
    oof_map: Dict[str, pd.DataFrame] = {}
    prob_map: Dict[str, np.ndarray] = {}
    ev_map: Dict[str, dict] = {}
    for name, probs, explicit_oof in candidates:
        if explicit_oof is not None:
            oof = explicit_oof.copy()
        else:
            oof = df_c4_42[["label", "group_id", "cv_fold", "true_count", "unseen_in_fold_train"]].copy()
            oof["pred_count"] = probs.argmax(axis=1).astype(np.int64)
            prob_map[name] = probs

        oof_map[name] = oof
        ev_map[name] = compute_oof_summary_metrics(oof, m6)

    for name, _, _ in candidates:
        oof = oof_map[name]
        s = ev_map[name]["summary"]
        d_c4 = paired_group_bootstrap_diff(oof, oof_map["Ref_C4_full_s42"], m6) if name != "Ref_C4_full_s42" else {"delta_pooled_f1": 0.0, "f1_ci95_low": 0.0, "f1_ci95_high": 0.0, "delta_pooled_mae": 0.0}
        d_b4 = paired_group_bootstrap_diff(oof, oof_map["Ref_B4_ExtraTrees_6fold"], m6) if name != "Ref_B4_ExtraTrees_6fold" else {"delta_pooled_f1": 0.0, "f1_ci95_low": 0.0, "f1_ci95_high": 0.0, "delta_pooled_mae": 0.0}
        rows.append(
            {
                "candidate": name,
                **s,
                "delta_f1_vs_C4_s42": d_c4["delta_pooled_f1"],
                "ci95_vs_C4_low": d_c4["f1_ci95_low"],
                "ci95_vs_C4_high": d_c4["f1_ci95_high"],
                "delta_f1_vs_B4": d_b4["delta_pooled_f1"],
                "ci95_vs_B4_low": d_b4["f1_ci95_low"],
                "ci95_vs_B4_high": d_b4["f1_ci95_high"],
            }
        )
        print(
            f"[Phase 6B | {name:30s}] F1={s['pooled_oof_fixed6_macro_f1']:.4f} MAE={s['pooled_oof_mae']:.4f} "
            f"2.4G={s['pooled_oof_24g_fixed6_f1']:.4f} C0={s['pooled_oof_class0_recall']:.4f} (2.4G_C0={s['pooled_oof_24g_class0_recall']:.4f})",
            flush=True,
        )

    res_df = pd.DataFrame(rows)
    atomic_write_csv(res_df, EXP6_METRIC_DIR / "phase6_existing_ensemble_comparison.csv")

    # E. Deployment surface privacy audit (hard count vs soft probabilities on top ensemble + C4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    best_ens = res_df.loc[~res_df["candidate"].str.startswith("Ref_")].sort_values("pooled_oof_fixed6_macro_f1", ascending=False).iloc[0]["candidate"]
    best_p = prob_map[best_ens]
    best_hard = np.zeros_like(best_p)
    best_hard[np.arange(len(m6)), best_p.argmax(axis=1)] = 1.0

    occ_idx = np.flatnonzero(y > 0)
    y_occ_true = m6[ACTIVITY_COLS].to_numpy(dtype=np.int64)[occ_idx]
    g_occ = m6["group_id"].to_numpy(dtype=np.int64)[occ_idx]
    true_cnt_oh = np.zeros((len(m6), 5), dtype=np.float32)
    true_cnt_oh[occ_idx, y[occ_idx] - 1] = 1.0

    atk_types = ("linear", "res_mlp_strong")
    ref_true = run_6fold_attacker_eval(m6, lambda k: (true_cnt_oh, 5), atk_types, (ATK_SEEDS[0],), device)
    ref_true_boot = {k: precompute_ref_boot_arrays(v, y_occ_true, g_occ, EXP6_BOOT_REPS) for k, v in ref_true.items()}
    surf_rows = []
    for sname, mat in [("true_count_only", true_cnt_oh), (f"{best_ens}_hard_label", best_hard), (f"{best_ens}_soft_probs", best_p)]:
        rmap = run_6fold_attacker_eval(m6, lambda k, _m=mat: (_m, _m.shape[1]), atk_types, (ATK_SEEDS[0],), device)
        for atype in atk_types:
            pr, pd_ = rmap[(atype, ATK_SEEDS[0])]
            m = compute_multilabel_metrics_and_boot1000(
                y_occ_true, pr, pd_, g_occ,
                ref_true_res=ref_true[(atype, ATK_SEEDS[0])],
                boot_reps=EXP6_BOOT_REPS,
                precomp_ref_true_boot=ref_true_boot[(atype, ATK_SEEDS[0])],
            )
            m.pop("aps"); m.pop("cal_f1s")
            surf_rows.append({"surface": sname, "attacker_type": atype, **m})
    atomic_write_csv(pd.DataFrame(surf_rows), EXP6_METRIC_DIR / "phase6b_output_surface_privacy.csv")
    print(f"[Phase 6B Complete] best_ens={best_ens} | elapsed={time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
