"""Training Data Scaling and Split Design Audit (Phases 1-3).

Strictly uses original Fold 0 + Fold 1 (76 groups, 7,524 samples) for all
learning-curve training and validation. Original Fold 2 is never loaded for
signal, feature, or model evaluation. Phase 3 evaluates a hypothetical 80/10/10
allocation using metadata only (zero signal loading or training).
"""

from __future__ import annotations

import ctypes
import json
import os
import sys
import time
from ctypes import wintypes
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import t as t_dist
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    mean_absolute_error,
)
from sklearn.model_selection import StratifiedKFold

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from optimization.metrics_canonical import fixed6_macro_f1, present_class_macro_f1  # noqa: E402
from optimization.run_exp2_grouped_cv import (  # noqa: E402
    ACTIVITY_COLS,
    EXTRATREES_PARAMS,
    V1_CNN_PARAMS,
    FoldCSIDataset,
    V1Net,
    compute_fold_train_norm,
    set_all_seeds,
)

PROJECT = Path(__file__).resolve().parents[2]
ANNOT_PATH = PROJECT / "data" / "wimans" / "annotation.csv"
ORIG_MANIFEST_PATH = PROJECT / "results" / "wimans_raw_csi_23nov" / "preflight" / "labels_and_folds.csv"
CV_MANIFEST_PATH = PROJECT / "results" / "wimans_grouped_cv_27nov" / "cv_manifest_fold01_4fold.csv"
FOLD01_IDX_PATH = PROJECT / "results" / "wimans_aa_ablation_27nov" / "cache" / "fold01_global_indices.npy"

A2_FEATS_PATH = PROJECT / "results" / "wimans_aa_ablation_27nov" / "features" / "a2_aa256_enhanced.npy"
B4_FEATS_PATH = PROJECT / "results" / "wimans_exp3b_indicon_ablation_27nov" / "features" / "b4_hampel_savgol_seg.npy"
CACHED_256_AMP_PATH = PROJECT / "results" / "wimans_models_26nov" / "wimans_amp_t256_float16.npy"

EXP2_PRED_DIR = PROJECT / "results" / "wimans_grouped_cv_27nov" / "predictions"
EXP3B_PRED_DIR = PROJECT / "results" / "wimans_exp3b_indicon_ablation_27nov" / "predictions"
EXP2_PF_CSV = PROJECT / "results" / "wimans_grouped_cv_27nov" / "metrics" / "per_fold_results.csv"
EXP3B_PF_CSV = PROJECT / "results" / "wimans_exp3b_indicon_ablation_27nov" / "metrics" / "per_fold_results.csv"

OUT_DIR = PROJECT / "results" / "wimans_train_size_audit"
P1_DIR = OUT_DIR / "phase1_audit"
P2_DIR = OUT_DIR / "phase2_learning_curves"
P3_DIR = OUT_DIR / "phase3_hypothetical_80_10_10"
FIG_DIR = OUT_DIR / "figures"


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def get_memory_mb() -> tuple[float, float]:
    try:
        kernel32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        counters = _PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        handle = kernel32.GetCurrentProcess()
        ok = psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb)
        if not ok:
            return float("nan"), float("nan")
        return counters.WorkingSetSize / (1024.0 ** 2), counters.PeakWorkingSetSize / (1024.0 ** 2)
    except Exception:
        return float("nan"), float("nan")


def atomic_write_json(obj: object, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_csv(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def run_phase1_audit(full_meta: pd.DataFrame, cv_df: pd.DataFrame) -> None:
    """Audit historical split proportions and Class-0 domain coverage using metadata only."""
    split_rows = [
        {
            "protocol": "Original 3-Fold Split (V1/V2/ExtraTrees Exp 1)",
            "partition": "Train (Fold 0)",
            "n_groups": int(full_meta.loc[full_meta["provisional_fold"] == 0, "group_id"].nunique()),
            "n_samples": int((full_meta["provisional_fold"] == 0).sum()),
            "pct_of_dev_pool_76g": 50.0,
            "pct_of_full_dataset_114g": round(100.0 * 38 / 114, 2),
        },
        {
            "protocol": "Original 3-Fold Split (V1/V2/ExtraTrees Exp 1)",
            "partition": "Validation (Fold 1)",
            "n_groups": int(full_meta.loc[full_meta["provisional_fold"] == 1, "group_id"].nunique()),
            "n_samples": int((full_meta["provisional_fold"] == 1).sum()),
            "pct_of_dev_pool_76g": 50.0,
            "pct_of_full_dataset_114g": round(100.0 * 38 / 114, 2),
        },
        {
            "protocol": "Original 3-Fold Split (V1/V2/ExtraTrees Exp 1)",
            "partition": "Held-Out Test (Fold 2)",
            "n_groups": int(full_meta.loc[full_meta["provisional_fold"] == 2, "group_id"].nunique()),
            "n_samples": int((full_meta["provisional_fold"] == 2).sum()),
            "pct_of_dev_pool_76g": 0.0,
            "pct_of_full_dataset_114g": round(100.0 * 38 / 114, 2),
        },
        {
            "protocol": "4-Fold Dev-Pool CV (Exp 2, 3A, 3B)",
            "partition": "Train per fold (3/4 of Fold 0+1)",
            "n_groups": 57,
            "n_samples": 5643,
            "pct_of_dev_pool_76g": 75.0,
            "pct_of_full_dataset_114g": round(100.0 * 57 / 114, 2),
        },
        {
            "protocol": "4-Fold Dev-Pool CV (Exp 2, 3A, 3B)",
            "partition": "Validation per fold (1/4 of Fold 0+1)",
            "n_groups": 19,
            "n_samples": 1881,
            "pct_of_dev_pool_76g": 25.0,
            "pct_of_full_dataset_114g": round(100.0 * 19 / 114, 2),
        },
        {
            "protocol": "4-Fold Dev-Pool CV (Exp 2, 3A, 3B)",
            "partition": "Untouched Fold 2 (Excluded)",
            "n_groups": 38,
            "n_samples": 3762,
            "pct_of_dev_pool_76g": 0.0,
            "pct_of_full_dataset_114g": round(100.0 * 38 / 114, 2),
        },
    ]
    atomic_write_csv(pd.DataFrame(split_rows), P1_DIR / "historical_split_summary.csv")

    c0_full = full_meta.loc[full_meta["number_of_users"] == 0]
    c0_rows = []
    for (env, band), sub in c0_full.groupby(["environment", "wifi_band"], sort=True):
        gids = sorted(sub["group_id"].unique().tolist())
        pfolds = sorted(sub["provisional_fold"].unique().tolist())
        cv_sub = cv_df.loc[(cv_df["environment"] == env) & (cv_df["wifi_band"] == band) & (cv_df["number_of_users"] == 0)]
        cv_folds = sorted(cv_sub["cv_fold"].unique().tolist()) if len(cv_sub) else []
        c0_rows.append(
            {
                "environment": env,
                "wifi_band": float(band),
                "total_groups_full": int(len(gids)),
                "total_samples_full": int(len(sub)),
                "group_ids": ",".join(map(str, gids)),
                "provisional_folds": ",".join(map(str, pfolds)),
                "in_dev_pool_fold01": bool(len(cv_sub) > 0),
                "dev_pool_cv_folds": ",".join(map(str, cv_folds)) if cv_folds else "excluded_in_fold2",
            }
        )
    atomic_write_csv(pd.DataFrame(c0_rows), P1_DIR / "class0_domain_coverage.csv")


def build_nested_subsets_manifest(cv_df: pd.DataFrame) -> dict:
    """Build 3 deterministic, metadata-balanced, strictly nested 19 < 38 < 57 group partitions per CV fold."""
    manifest: dict[str, dict] = {}
    dom_cols = ["environment", "wifi_band"]
    ebc_cols = ["number_of_users", "environment", "wifi_band"]

    for fold_k in range(4):
        va_groups = sorted(cv_df.loc[cv_df["cv_fold"] == fold_k, "group_id"].unique().tolist())
        tr_pool_df = (
            cv_df.loc[cv_df["cv_fold"] != fold_k]
            .groupby("group_id", sort=True)
            .agg(
                number_of_users=("number_of_users", "first"),
                environment=("environment", "first"),
                wifi_band=("wifi_band", "first"),
            )
            .reset_index()
        )
        assert len(tr_pool_df) == 57
        assert set(tr_pool_df["group_id"]).isdisjoint(set(va_groups))

        pool_dom = tr_pool_df.groupby(dom_cols).size() / float(len(tr_pool_df))
        pool_ebc = tr_pool_df.groupby(ebc_cols).size()

        best_split = None
        for seed in range(128):
            skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=1000 * fold_k + seed)
            thirds_idx = [te_i for _, te_i in skf.split(tr_pool_df, tr_pool_df["number_of_users"])]
            assert [len(t) for t in thirds_idx] == [19, 19, 19]

            max_l1 = 0.0
            tot_unseen = 0
            for t_idx in thirds_idx:
                sub = tr_pool_df.iloc[t_idx]
                sub_dom = sub.groupby(dom_cols).size() / float(len(sub))
                l1 = float(sum(abs(float(pool_dom.get(k, 0.0)) - float(sub_dom.get(k, 0.0))) for k in set(pool_dom.index) | set(sub_dom.index)))
                max_l1 = max(max_l1, l1)
                sub_ebc = sub.groupby(ebc_cols).size()
                tot_unseen += int(sum(1 for key in pool_ebc.index if int(sub_ebc.get(key, 0)) == 0))
            score = (tot_unseen, round(max_l1, 8), seed)
            if best_split is None or score < best_split[0]:
                best_split = (score, thirds_idx)

        assert best_split is not None
        thirds = [sorted(tr_pool_df.iloc[t_idx]["group_id"].astype(int).tolist()) for t_idx in best_split[1]]
        all_57 = sorted(tr_pool_df["group_id"].astype(int).tolist())
        assert set(thirds[0]) | set(thirds[1]) | set(thirds[2]) == set(all_57)

        reps = {}
        for rep in range(3):
            g19 = sorted(thirds[rep])
            g38 = sorted(thirds[rep] + thirds[(rep + 1) % 3])
            g57 = all_57
            assert set(g19) < set(g38) < set(g57)
            assert set(g57).isdisjoint(set(va_groups))
            reps[f"rep_{rep}"] = {"19": g19, "38": g38, "57": g57}

        manifest[f"fold_{fold_k}"] = {
            "val_groups": [int(x) for x in va_groups],
            "metadata_balance_score": {
                "unseen_ebc_across_thirds": int(best_split[0][0]),
                "max_dom_l1": float(best_split[0][1]),
                "seed": int(best_split[0][2]),
            },
            "reps": reps,
        }

    atomic_write_json(manifest, P2_DIR / "nested_subsets_manifest.json")
    return manifest


def run_extratrees_subset(
    method_name: str,
    feat_mat: np.ndarray,
    cv_df: pd.DataFrame,
    tr_groups: list[int],
    fold_k: int,
) -> tuple[pd.DataFrame, float]:
    g_arr = cv_df["group_id"].to_numpy(dtype=np.int64)
    cv_fold = cv_df["cv_fold"].to_numpy(dtype=np.int64)
    y = cv_df["number_of_users"].to_numpy(dtype=np.int64)

    tr_idx = np.flatnonzero(np.isin(g_arr, tr_groups))
    va_idx = np.flatnonzero(cv_fold == fold_k)
    assert len(tr_idx) == len(tr_groups) * 99 and len(va_idx) == 1881
    assert set(g_arr[tr_idx]).isdisjoint(set(g_arr[va_idx]))

    x_tr = np.asarray(feat_mat[tr_idx], dtype=np.float32)
    x_va = np.asarray(feat_mat[va_idx], dtype=np.float32)
    assert np.isfinite(x_tr).all() and np.isfinite(x_va).all()

    t0 = time.monotonic()
    clf = ExtraTreesClassifier(**EXTRATREES_PARAMS)
    clf.fit(x_tr, y[tr_idx])
    preds = clf.predict(x_va)
    fit_s = float(time.monotonic() - t0)

    pred_df = pd.DataFrame(
        {
            "label": cv_df.iloc[va_idx]["label"].astype(str).to_numpy(),
            "true_count": y[va_idx],
            "pred_count": preds.astype(np.int64),
            "group_id": g_arr[va_idx],
        }
    )
    return pred_df, fit_s


def run_v1_cnn_subset(
    x01: np.ndarray,
    cv_df: pd.DataFrame,
    tr_groups: list[int],
    fold_k: int,
    device: torch.device,
) -> tuple[pd.DataFrame, float]:
    seed = V1_CNN_PARAMS["seed"]
    lam = V1_CNN_PARAMS["lambda"]
    set_all_seeds(seed)

    g_arr = cv_df["group_id"].to_numpy(dtype=np.int64)
    cv_fold = cv_df["cv_fold"].to_numpy(dtype=np.int64)
    y = cv_df["number_of_users"].to_numpy(dtype=np.int64)
    a_mat = cv_df[ACTIVITY_COLS].to_numpy(dtype=np.float32)

    tr_idx = np.flatnonzero(np.isin(g_arr, tr_groups))
    va_idx = np.flatnonzero(cv_fold == fold_k)
    assert len(tr_idx) == len(tr_groups) * 99 and len(va_idx) == 1881
    assert set(g_arr[tr_idx]).isdisjoint(set(g_arr[va_idx]))

    mu, sd = compute_fold_train_norm(x01, tr_idx)
    gen = torch.Generator().manual_seed(seed)
    train_loader = torch.utils.data.DataLoader(
        FoldCSIDataset(x01, y, a_mat, tr_idx, mu, sd),
        batch_size=V1_CNN_PARAMS["batch_size"],
        shuffle=True,
        num_workers=0,
        generator=gen,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = torch.utils.data.DataLoader(
        FoldCSIDataset(x01, y, a_mat, va_idx, mu, sd),
        batch_size=V1_CNN_PARAMS["batch_size"],
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    net = V1Net().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=V1_CNN_PARAMS["lr"])
    best_f1 = -1.0
    best_preds = None
    bad = 0

    t0 = time.monotonic()
    for _epoch in range(1, V1_CNN_PARAMS["max_epochs"] + 1):
        net.train()
        for xx, yy, aa in train_loader:
            xx = xx.to(device, non_blocking=True)
            yy = yy.to(device, non_blocking=True)
            aa = aa.to(device, non_blocking=True)
            count_logit, act_logit, _ = net(xx, yy, lam)
            occ_loss = torch.nn.functional.cross_entropy(count_logit, yy)
            active = yy > 0
            if bool(active.any()):
                act_loss = torch.nn.functional.binary_cross_entropy_with_logits(act_logit[active], aa[active])
            else:
                act_loss = occ_loss.new_zeros(())
            loss = occ_loss + act_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

        net.eval()
        preds_list, truths_list = [], []
        with torch.inference_mode():
            for xx, yy, _ in val_loader:
                xx = xx.to(device, non_blocking=True)
                yy_dev = yy.to(device, non_blocking=True)
                logits, _, _ = net(xx, yy_dev, lam)
                preds_list.append(logits.argmax(dim=1).cpu().numpy())
                truths_list.append(yy.numpy())
        yt = np.concatenate(truths_list)
        yp = np.concatenate(preds_list)
        val_f1 = fixed6_macro_f1(yt, yp)

        if val_f1 > best_f1 + 1e-5:
            best_f1 = val_f1
            best_preds = yp.copy()
            bad = 0
        else:
            bad += 1
            if bad >= V1_CNN_PARAMS["patience"]:
                break

    fit_s = float(time.monotonic() - t0)
    assert best_preds is not None
    del net, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()

    pred_df = pd.DataFrame(
        {
            "label": cv_df.iloc[va_idx]["label"].astype(str).to_numpy(),
            "true_count": y[va_idx],
            "pred_count": best_preds.astype(np.int64),
            "group_id": g_arr[va_idx],
        }
    )
    return pred_df, fit_s


def evaluate_phase2(cv_df: pd.DataFrame, records: list[dict], oof_frames: list[pd.DataFrame]) -> None:
    per_run_df = pd.DataFrame(records)
    atomic_write_csv(per_run_df, P2_DIR / "per_run_results.csv")

    oof_all = pd.concat(oof_frames, ignore_index=True)

    # First average across reps within each (method, n_train_groups, cv_fold), then summarize across 4 folds
    fold_avg = (
        per_run_df.groupby(["method", "n_train_groups", "cv_fold"], as_index=False)
        .agg(
            n_reps=("rep", "size"),
            val_macro_f1=("val_macro_f1", "mean"),
            val_mae=("val_mae", "mean"),
            val_accuracy=("val_accuracy", "mean"),
            val_balanced_accuracy=("val_balanced_accuracy", "mean"),
            class0_recall=("class0_recall", "mean"),
            class0_f1=("class0_f1", "mean"),
            band24_fixed6_f1=("band24_fixed6_f1", "mean"),
            band24_present_f1=("band24_present_f1", "mean"),
            band24_mae=("band24_mae", "mean"),
            band50_fixed6_f1=("band50_fixed6_f1", "mean"),
            band50_present_f1=("band50_present_f1", "mean"),
            band50_mae=("band50_mae", "mean"),
            fit_seconds=("fit_seconds", "mean"),
        )
    )

    t_crit = float(t_dist.ppf(0.975, df=3))
    summary_rows = []
    for (method, n_g), sub in fold_avg.groupby(["method", "n_train_groups"], sort=True):
        # Pooled OOF per rep then averaged across reps
        sub_oof = oof_all.loc[(oof_all["method"] == method) & (oof_all["n_train_groups"] == n_g)]
        rep_b24_f1, rep_b50_f1, rep_b24_c0, rep_b50_c0 = [], [], [], []
        for _rep, ro in sub_oof.groupby("rep"):
            for band, f1_l, c0_l in [(2.4, rep_b24_f1, rep_b24_c0), (5.0, rep_b50_f1, rep_b50_c0)]:
                bsub = ro.loc[ro["wifi_band"] == band]
                yt_b = bsub["true_count"].to_numpy(dtype=np.int64)
                yp_b = bsub["pred_count"].to_numpy(dtype=np.int64)
                f1_l.append(fixed6_macro_f1(yt_b, yp_b))
                c0m = yt_b == 0
                c0_l.append(float((yp_b[c0m] == 0).mean()) if c0m.any() else float("nan"))

        row = {
            "method": method,
            "n_train_groups": int(n_g),
            "n_train_samples": int(n_g * 99),
            "pct_of_full_dataset": round(100.0 * n_g / 114.0, 2),
            "n_folds": len(sub),
            "n_reps_per_fold": int(sub["n_reps"].iloc[0]),
            "pooled_oof_24g_fixed6_f1": float(np.mean(rep_b24_f1)),
            "pooled_oof_50g_fixed6_f1": float(np.mean(rep_b50_f1)),
            "pooled_oof_24g_class0_recall": float(np.mean(rep_b24_c0)),
            "pooled_oof_50g_class0_recall": float(np.mean(rep_b50_c0)),
        }
        for col in [
            "val_macro_f1",
            "val_mae",
            "val_accuracy",
            "val_balanced_accuracy",
            "class0_recall",
            "class0_f1",
            "band24_fixed6_f1",
            "band24_present_f1",
            "band24_mae",
            "band50_fixed6_f1",
            "band50_present_f1",
            "band50_mae",
            "fit_seconds",
        ]:
            vals = sub[col].to_numpy(dtype=float)
            mean = float(vals.mean())
            sd = float(vals.std(ddof=1))
            half = t_crit * sd / np.sqrt(len(vals))
            row[f"{col}_mean"] = mean
            row[f"{col}_sd"] = sd
            if col in ("val_macro_f1", "val_mae", "val_balanced_accuracy", "class0_recall"):
                row[f"{col}_expl_ci95_low"] = mean - half
                row[f"{col}_expl_ci95_high"] = mean + half
        summary_rows.append(row)

    sum_df = pd.DataFrame(summary_rows)
    atomic_write_csv(sum_df, P2_DIR / "learning_curve_summary.csv")

    # Scaling deltas (57 - 19, 38 - 19, 57 - 38)
    piv = fold_avg.pivot(index=["method", "cv_fold"], columns="n_train_groups")
    delta_rows = []
    for method in ["A2_full", "B4_hampel_savgol_seg", "V1_cnn_cached256"]:
        for a, b, lbl in [(38, 19, "38_minus_19"), (57, 38, "57_minus_38"), (57, 19, "57_minus_19")]:
            d_f1 = [float(piv.loc[(method, k), ("val_macro_f1", a)] - piv.loc[(method, k), ("val_macro_f1", b)]) for k in range(4)]
            d_mae = [float(piv.loc[(method, k), ("val_mae", a)] - piv.loc[(method, k), ("val_mae", b)]) for k in range(4)]
            d_c0 = [float(piv.loc[(method, k), ("class0_recall", a)] - piv.loc[(method, k), ("class0_recall", b)]) for k in range(4)]
            d_24 = [float(piv.loc[(method, k), ("band24_fixed6_f1", a)] - piv.loc[(method, k), ("band24_fixed6_f1", b)]) for k in range(4)]
            d_50 = [float(piv.loc[(method, k), ("band50_fixed6_f1", a)] - piv.loc[(method, k), ("band50_fixed6_f1", b)]) for k in range(4)]
            delta_rows.append(
                {
                    "method": method,
                    "step": lbl,
                    "delta_macro_f1_mean": float(np.mean(d_f1)),
                    "delta_macro_f1_sd": float(np.std(d_f1, ddof=1)),
                    "delta_macro_f1_min": float(np.min(d_f1)),
                    "delta_macro_f1_max": float(np.max(d_f1)),
                    "delta_mae_mean": float(np.mean(d_mae)),
                    "delta_class0_recall_mean": float(np.mean(d_c0)),
                    "delta_24g_fixed6_f1_mean": float(np.mean(d_24)),
                    "delta_50g_fixed6_f1_mean": float(np.mean(d_50)),
                }
            )
    atomic_write_csv(pd.DataFrame(delta_rows), P2_DIR / "scaling_deltas_57_minus_19.csv")

    # Per-class F1 & recall by method x n_train_groups (averaged across reps and folds)
    pc_rows = []
    for (method, n_g, rep, k), sub in oof_all.groupby(["method", "n_train_groups", "rep", "cv_fold"]):
        rep_dict = classification_report(
            sub["true_count"].to_numpy(dtype=np.int64),
            sub["pred_count"].to_numpy(dtype=np.int64),
            labels=list(range(6)),
            output_dict=True,
            zero_division=0,
        )
        for cls_id in range(6):
            cr = rep_dict[str(cls_id)]
            pc_rows.append(
                {
                    "method": method,
                    "n_train_groups": int(n_g),
                    "rep": int(rep),
                    "cv_fold": int(k),
                    "class_id": cls_id,
                    "recall": float(cr["recall"]),
                    "f1": float(cr["f1-score"]),
                }
            )
    pc_df = pd.DataFrame(pc_rows)
    pc_agg = (
        pc_df.groupby(["method", "n_train_groups", "cv_fold", "class_id"], as_index=False)[["recall", "f1"]]
        .mean()
        .groupby(["method", "n_train_groups", "class_id"], as_index=False)
        .agg(recall_mean=("recall", "mean"), recall_sd=("recall", "std"), f1_mean=("f1", "mean"), f1_sd=("f1", "std"))
    )
    atomic_write_csv(pc_agg, P2_DIR / "per_class_by_train_size.csv")

    # Learning curve figure (2x2)
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0))
    xs = [19, 38, 57]
    styles = {
        "A2_full": ("#2b5c8f", "o", "-", "A2 ExtraTrees"),
        "B4_hampel_savgol_seg": ("#2a9d8f", "s", "-", "B4 Hampel+SavGol+Seg ET"),
        "V1_cnn_cached256": ("#e76f51", "^", "--", "V1 CNN (λ=0, rep0)"),
    }
    for method, (col, marker, ls, lbl) in styles.items():
        sub = sum_df.loc[sum_df["method"] == method].sort_values("n_train_groups")
        axes[0, 0].errorbar(xs, sub["val_macro_f1_mean"], yerr=sub["val_macro_f1_sd"], marker=marker, linestyle=ls, color=col, capsize=4, label=lbl)
        axes[0, 1].errorbar(xs, sub["val_mae_mean"], yerr=sub["val_mae_sd"], marker=marker, linestyle=ls, color=col, capsize=4, label=lbl)
        axes[1, 0].plot(xs, sub["pooled_oof_50g_fixed6_f1"], marker=marker, linestyle=ls, color=col, label=f"{lbl} (5.0 GHz)")
        axes[1, 0].plot(xs, sub["pooled_oof_24g_fixed6_f1"], marker=marker, linestyle=":", color=col, alpha=0.65, label=f"{lbl} (2.4 GHz)")
        axes[1, 1].errorbar(xs, sub["class0_recall_mean"], yerr=sub["class0_recall_sd"], marker=marker, linestyle=ls, color=col, capsize=4, label=lbl)

    axes[0, 0].set(xticks=xs, xlabel="Training Groups (out of 114 total)", ylabel="Fixed-6 Macro-F1 (Mean ± Fold SD)", title="Overall 4-Fold Macro-F1 vs Training Groups")
    axes[0, 0].legend(fontsize=8)
    axes[0, 0].grid(alpha=0.3)

    axes[0, 1].set(xticks=xs, xlabel="Training Groups", ylabel="Occupancy MAE (Mean ± Fold SD)", title="Occupancy MAE vs Training Groups (Lower Better)")
    axes[0, 1].legend(fontsize=8)
    axes[0, 1].grid(alpha=0.3)

    axes[1, 0].set(xticks=xs, xlabel="Training Groups", ylabel="Pooled OOF Fixed-6 Macro-F1", title="2.4 GHz vs 5.0 GHz Scaling")
    axes[1, 0].legend(fontsize=7, ncol=2)
    axes[1, 0].grid(alpha=0.3)

    axes[1, 1].set(xticks=xs, xlabel="Training Groups", ylabel="Class-0 Recall (Mean ± Fold SD)", ylim=(-0.05, 1.05), title="Zero-Occupancy Recall vs Training Groups")
    axes[1, 1].legend(fontsize=8)
    axes[1, 1].grid(alpha=0.3)

    fig.suptitle("Training Data Scaling Curves on Folds 0+1 Development Pool (Exploratory 4-Fold CV)", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "learning_curves_scaling.png", dpi=150)
    plt.close(fig)


def run_phase3_hypothetical_80_10_10(full_meta: pd.DataFrame) -> dict:
    """Metadata-only audit of a hypothetical 91/11/12 group allocation over all 114 groups."""
    groups_df = (
        full_meta.groupby("group_id", sort=True)
        .agg(
            number_of_users=("number_of_users", "first"),
            environment=("environment", "first"),
            wifi_band=("wifi_band", "first"),
            provisional_fold=("provisional_fold", "first"),
            n_samples=("label", "size"),
        )
        .reset_index()
    )
    assert len(groups_df) == 114 and groups_df["n_samples"].eq(99).all()

    # Exact target counts per class for 91 train / 11 val / 12 test
    target_counts = {
        0: (4, 1, 1),   # 6
        1: (30, 3, 3),  # 36
        2: (14, 2, 2),  # 18
        3: (14, 2, 2),  # 18
        4: (14, 2, 2),  # 18
        5: (15, 1, 2),  # 18
    }
    ebc_cols = ["number_of_users", "environment", "wifi_band"]
    ec_cols = ["number_of_users", "environment"]
    dom_cols = ["environment", "wifi_band"]

    best_alloc = None
    for seed in range(512):
        rng = np.random.default_rng(seed)
        part = np.empty(len(groups_df), dtype=object)
        for cls_id, (n_tr, n_va, n_te) in target_counts.items():
            idx = np.flatnonzero(groups_df["number_of_users"].to_numpy() == cls_id).copy()
            assert len(idx) == n_tr + n_va + n_te
            rng.shuffle(idx)
            part[idx[:n_tr]] = "train"
            part[idx[n_tr : n_tr + n_va]] = "val"
            part[idx[n_tr + n_va :]] = "test"

        tr_g = groups_df.loc[part == "train"]
        va_g = groups_df.loc[part == "val"]
        te_g = groups_df.loc[part == "test"]

        tr_ebc = tr_g.groupby(ebc_cols).size()
        va_ebc = va_g.groupby(ebc_cols).size()
        te_ebc = te_g.groupby(ebc_cols).size()
        unseen_ebc = sum(int(n) for k, n in va_ebc.items() if int(tr_ebc.get(k, 0)) == 0) + sum(
            int(n) for k, n in te_ebc.items() if int(tr_ebc.get(k, 0)) == 0
        )

        tr_ec = tr_g.groupby(ec_cols).size()
        va_ec = va_g.groupby(ec_cols).size()
        te_ec = te_g.groupby(ec_cols).size()
        unseen_ec = sum(int(n) for k, n in va_ec.items() if int(tr_ec.get(k, 0)) == 0) + sum(
            int(n) for k, n in te_ec.items() if int(tr_ec.get(k, 0)) == 0
        )

        dom_tr = tr_g.groupby(dom_cols).size() / float(len(tr_g))
        dom_va = va_g.groupby(dom_cols).size() / float(len(va_g))
        dom_te = te_g.groupby(dom_cols).size() / float(len(te_g))
        l1_va = sum(abs(float(dom_tr.get(k, 0.0)) - float(dom_va.get(k, 0.0))) for k in set(dom_tr.index) | set(dom_va.index))
        l1_te = sum(abs(float(dom_tr.get(k, 0.0)) - float(dom_te.get(k, 0.0))) for k in set(dom_tr.index) | set(dom_te.index))

        score = (unseen_ebc, unseen_ec, round(max(l1_va, l1_te), 8), seed)
        if best_alloc is None or score < best_alloc[0]:
            best_alloc = (score, part.copy())

    assert best_alloc is not None
    score, chosen_part = best_alloc
    groups_df["hypothetical_partition"] = chosen_part

    # Map to full manifest (metadata only, marked NOT_FOR_TRAINING)
    gmap = dict(zip(groups_df["group_id"].astype(int), groups_df["hypothetical_partition"]))
    hyp_df = full_meta[["label", "group_id", "number_of_users", "environment", "wifi_band", "provisional_fold"]].copy()
    hyp_df["hypothetical_partition"] = hyp_df["group_id"].map(gmap)
    atomic_write_csv(hyp_df, P3_DIR / "hypothetical_91_11_12_manifest_NOT_FOR_TRAINING.csv")

    cov_rows = []
    tr_g = groups_df.loc[groups_df["hypothetical_partition"] == "train"]
    tr_ebc_set = set(zip(tr_g["environment"], tr_g["wifi_band"], tr_g["number_of_users"]))
    for part_name in ("train", "val", "test"):
        sub = groups_df.loc[groups_df["hypothetical_partition"] == part_name]
        unseen = sum(1 for r in sub.itertuples() if (r.environment, r.wifi_band, r.number_of_users) not in tr_ebc_set) if part_name != "train" else 0
        c0_sub = sub.loc[sub["number_of_users"] == 0]
        cov_rows.append(
            {
                "partition": part_name,
                "n_groups": int(len(sub)),
                "n_samples": int(len(sub) * 99),
                "pct_of_dataset": round(100.0 * len(sub) / 114.0, 2),
                "class0_groups": int((sub["number_of_users"] == 0).sum()),
                "class0_details": "; ".join(f"g{r.group_id}:{r.environment}@{r.wifi_band}" for r in c0_sub.itertuples()),
                "n_groups_from_old_fold0": int((sub["provisional_fold"] == 0).sum()),
                "n_groups_from_old_fold1": int((sub["provisional_fold"] == 1).sum()),
                "n_groups_from_old_fold2_previously_inspected": int((sub["provisional_fold"] == 2).sum()),
                "unseen_env_band_count_groups_vs_train": int(unseen),
            }
        )
    atomic_write_csv(pd.DataFrame(cov_rows), P3_DIR / "coverage_audit.csv")

    audit_doc = {
        "purpose": "Hypothetical 80/10/10 (91/11/12 groups) metadata-only audit. NOT implemented for training or model selection.",
        "selected_metadata_seed": int(score[3]),
        "unseen_env_band_count_groups_val_plus_test": int(score[0]),
        "unseen_env_count_groups_val_plus_test": int(score[1]),
        "max_domain_l1": float(score[2]),
        "singleton_class0_limitation": "All 6 (environment x wifi_band x count=0) cells contain exactly 1 group each (6 groups total). Therefore, ANY val/test split containing Class 0 guarantees zero exact-cell training coverage for those held-out Class-0 domain cells; moving from 57 to 91 training groups gives 4 Class-0 training groups (instead of 3) but still leaves val and test Class-0 exact cells unseen.",
        "old_fold2_contamination_warning": "Original Fold 2 (38 groups) was previously evaluated and inspected in earlier pilot experiments (V1 CNN/GRL and privacy probes). Mixing those 38 groups into a redesigned 91/11/12 train/val/test split means the resulting 12-group test partition is NOT an untouched independent holdout.",
        "coverage_table": cov_rows,
    }
    atomic_write_json(audit_doc, P3_DIR / "fold2_contamination_audit.json")
    return audit_doc


def main() -> None:
    for d in (OUT_DIR, P1_DIR, P2_DIR, P3_DIR, FIG_DIR):
        d.mkdir(parents=True, exist_ok=True)

    rss_start, _ = get_memory_mb()
    print(f"Starting Training Data Scaling & Split Design Audit | RSS={rss_start:.1f} MiB", flush=True)

    # Metadata load (full_meta used ONLY for Phase 1 & Phase 3 metadata-only audits)
    raw = pd.read_csv(ANNOT_PATH, low_memory=False)
    orig = pd.read_csv(ORIG_MANIFEST_PATH, low_memory=False)
    full_meta = orig.set_index("label").loc[raw["label"].astype(str)].reset_index()
    assert len(full_meta) == 11286

    # Locked Fold 0+1 dev pool ONLY
    cv_df = pd.read_csv(CV_MANIFEST_PATH, low_memory=False)
    fold01_global = np.load(FOLD01_IDX_PATH)
    assert len(cv_df) == 7524 and fold01_global.shape == (7524,)
    assert set(cv_df["provisional_fold"].unique()) == {0, 1}
    assert not np.any(cv_df["provisional_fold"].to_numpy() == 2)

    run_phase1_audit(full_meta, cv_df)
    print("Phase 1 historical split & Class-0 audit complete.", flush=True)

    phase3_doc = run_phase3_hypothetical_80_10_10(full_meta)
    print("Phase 3 hypothetical 80/10/10 metadata audit complete.", flush=True)

    nested_manifest = build_nested_subsets_manifest(cv_df)
    print("Phase 2 nested subset manifest (19 < 38 < 57) locked.", flush=True)

    # Load ONLY Fold 0+1 features/tensors
    z_a2 = np.asarray(np.load(A2_FEATS_PATH, mmap_mode="r", allow_pickle=False), dtype=np.float32)
    z_b4 = np.asarray(np.load(B4_FEATS_PATH, mmap_mode="r", allow_pickle=False), dtype=np.float32)
    x256_mm = np.load(CACHED_256_AMP_PATH, mmap_mode="r", allow_pickle=False)
    x256_01 = np.asarray(x256_mm[fold01_global], dtype=np.float16)
    del x256_mm
    assert z_a2.shape == (7524, 2560) and z_b4.shape == (7524, 3316) and x256_01.shape == (7524, 256, 270)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda"

    exp2_pf = pd.read_csv(EXP2_PF_CSV)
    exp3b_pf = pd.read_csv(EXP3B_PF_CSV)

    records: list[dict] = []
    oof_frames: list[pd.DataFrame] = []

    def record_eval(method: str, n_g: int, rep: int, fold_k: int, pred_df: pd.DataFrame, fit_s: float) -> None:
        va_meta = cv_df.loc[cv_df["cv_fold"] == fold_k, ["label", "wifi_band", "environment"]].reset_index(drop=True)
        assert pred_df["label"].astype(str).tolist() == va_meta["label"].astype(str).tolist()
        yt = pred_df["true_count"].to_numpy(dtype=np.int64)
        yp = pred_df["pred_count"].to_numpy(dtype=np.int64)
        bands = va_meta["wifi_band"].to_numpy(dtype=float)

        c0_m = yt == 0
        c0_rec = float((yp[c0_m] == 0).mean())
        c0_prec = float((yt[yp == 0] == 0).mean()) if (yp == 0).any() else 0.0
        c0_f1 = (2 * c0_prec * c0_rec / (c0_prec + c0_rec)) if (c0_prec + c0_rec) > 0 else 0.0

        b24 = bands == 2.4
        b50 = bands == 5.0
        records.append(
            {
                "method": method,
                "n_train_groups": n_g,
                "rep": rep,
                "cv_fold": fold_k,
                "fit_seconds": round(fit_s, 2),
                "val_macro_f1": fixed6_macro_f1(yt, yp),
                "val_mae": float(mean_absolute_error(yt, yp)),
                "val_accuracy": float(accuracy_score(yt, yp)),
                "val_balanced_accuracy": float(balanced_accuracy_score(yt, yp)),
                "class0_recall": c0_rec,
                "class0_f1": c0_f1,
                "band24_fixed6_f1": fixed6_macro_f1(yt[b24], yp[b24]),
                "band24_present_f1": present_class_macro_f1(yt[b24], yp[b24]),
                "band24_mae": float(mean_absolute_error(yt[b24], yp[b24])),
                "band50_fixed6_f1": fixed6_macro_f1(yt[b50], yp[b50]),
                "band50_present_f1": present_class_macro_f1(yt[b50], yp[b50]),
                "band50_mae": float(mean_absolute_error(yt[b50], yp[b50])),
            }
        )
        oof_copy = pred_df.copy()
        oof_copy["method"] = method
        oof_copy["n_train_groups"] = n_g
        oof_copy["rep"] = rep
        oof_copy["cv_fold"] = fold_k
        oof_copy["wifi_band"] = bands
        oof_frames.append(oof_copy)

    t0_all = time.monotonic()
    for fold_k in range(4):
        f_info = nested_manifest[f"fold_{fold_k}"]

        # A2 & B4: run 3 reps for 19 and 38 groups; reuse verified 57-group results from Exp 2 / Exp 3B
        for method, feat_mat, pred_dir, ref_pf, ref_key in [
            ("A2_full", z_a2, EXP2_PRED_DIR, exp2_pf, "A2_aa256_enhanced"),
            ("B4_hampel_savgol_seg", z_b4, EXP3B_PRED_DIR, exp3b_pf, "B4_hampel_savgol_seg"),
        ]:
            for rep in range(3):
                for n_g in (19, 38):
                    tr_g = f_info["reps"][f"rep_{rep}"][str(n_g)]
                    p_df, fit_s = run_extratrees_subset(method, feat_mat, cv_df, tr_g, fold_k)
                    record_eval(method, n_g, rep, fold_k, p_df, fit_s)
                    print(f"[{method} | Fold {fold_k} | n_g={n_g} | rep={rep}] F1={records[-1]['val_macro_f1']:.4f} | C0={records[-1]['class0_recall']:.3f}", flush=True)

            # 57 groups (identical across reps, use rep=0)
            fname = f"{ref_key}_fold{fold_k}_val_predictions.csv"
            p57 = pd.read_csv(pred_dir / fname)
            mname_col = "method" if "method" in ref_pf.columns else "variant"
            fit57 = float(ref_pf.loc[(ref_pf[mname_col] == ref_key) & (ref_pf["cv_fold"] == fold_k), "fit_seconds"].iloc[0])
            record_eval(method, 57, 0, fold_k, p57, fit57)

        # V1 CNN: run rep=0 for 19 and 38 groups; reuse verified 57-group results from Exp 2
        for n_g in (19, 38):
            tr_g = f_info["reps"]["rep_0"][str(n_g)]
            p_df, fit_s = run_v1_cnn_subset(x256_01, cv_df, tr_g, fold_k, device)
            record_eval("V1_cnn_cached256", n_g, 0, fold_k, p_df, fit_s)
            print(f"[V1_cnn_cached256 | Fold {fold_k} | n_g={n_g} | rep=0] F1={records[-1]['val_macro_f1']:.4f} | C0={records[-1]['class0_recall']:.3f} | {fit_s:.1f}s", flush=True)

        p57_cnn = pd.read_csv(EXP2_PRED_DIR / f"V1_cnn_cached256_fold{fold_k}_val_predictions.csv")
        fit57_cnn = float(exp2_pf.loc[(exp2_pf["method"] == "V1_cnn_cached256") & (exp2_pf["cv_fold"] == fold_k), "fit_seconds"].iloc[0])
        record_eval("V1_cnn_cached256", 57, 0, fold_k, p57_cnn, fit57_cnn)

    evaluate_phase2(cv_df, records, oof_frames)

    rss_end, peak_end = get_memory_mb()
    config_doc = {
        "experiment": "Training Data Scaling and Split Design Audit (Phases 1-3)",
        "exploratory_status": "EXPLORATORY — Learning curves evaluated strictly within the 76-group Fold 0+1 development pool. Original Fold 2 was never accessed for signal/feature/model evaluation. Phase 3 is a metadata-only audit.",
        "extratrees_params": EXTRATREES_PARAMS,
        "v1_cnn_params": V1_CNN_PARAMS,
        "phase3_summary": phase3_doc,
        "resources": {
            "total_wall_seconds": round(float(time.monotonic() - t0_all), 2),
            "process_end_rss_mib": round(rss_end, 2),
            "process_peak_rss_mib": round(peak_end, 2),
        },
    }
    atomic_write_json(config_doc, OUT_DIR / "config.json")
    print(f"Audit complete in {time.monotonic() - t0_all:.1f}s | Peak RSS={peak_end:.1f} MiB", flush=True)


if __name__ == "__main__":
    main()
