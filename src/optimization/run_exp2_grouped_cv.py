"""Experiment 2: Domain-Aware 4-Fold Grouped Cross-Validation (Inner Pool: Folds 0 + 1).

Partitions the 76 development groups (7,524 samples) from original Folds 0 and 1
into 4 group-disjoint validation folds (19 groups / 1,881 samples per fold).
Original Fold 2 (test) is strictly excluded from all data loading, tuning, and evaluation.
"""

from __future__ import annotations

import copy
import ctypes
import json
import math
import os
import random
import sys
import time
from ctypes import wintypes
from pathlib import Path

import joblib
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
    f1_score,
    mean_absolute_error,
)
from sklearn.model_selection import StratifiedKFold
from torch import nn
from torch.utils.data import DataLoader, Dataset

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

PROJECT = Path(__file__).resolve().parents[2]
ANNOT_PATH = PROJECT / "data" / "wimans" / "annotation.csv"
MANIFEST_PATH = PROJECT / "results" / "wimans_raw_csi_23nov" / "preflight" / "labels_and_folds.csv"
FOLD01_IDX_PATH = PROJECT / "results" / "wimans_aa_ablation_27nov" / "cache" / "fold01_global_indices.npy"

A0_FEATS_PATH = PROJECT / "results" / "wimans_stat_baseline_26nov" / "features" / "cached_256_features.npy"
A1_FEATS_PATH = PROJECT / "results" / "wimans_aa_ablation_27nov" / "features" / "a1_aa256_stats_all.npy"
A2_FEATS_PATH = PROJECT / "results" / "wimans_aa_ablation_27nov" / "features" / "a2_aa256_enhanced.npy"
CACHED_256_AMP_PATH = PROJECT / "results" / "wimans_models_26nov" / "wimans_amp_t256_float16.npy"

OUT_DIR = PROJECT / "results" / "wimans_grouped_cv_27nov"
MODEL_DIR = OUT_DIR / "models"
PRED_DIR = OUT_DIR / "predictions"
METRIC_DIR = OUT_DIR / "metrics"
FIG_DIR = OUT_DIR / "figures"

EXTRATREES_PARAMS = {
    "n_estimators": 180,
    "max_features": 0.25,
    "min_samples_leaf": 2,
    "random_state": 42,
    "n_jobs": 4,
    "class_weight": "balanced_subsample",
}

V1_CNN_PARAMS = {
    "seed": 42,
    "lambda": 0.0,
    "batch_size": 16,
    "max_epochs": 30,
    "patience": 7,
    "lr": 3e-4,
    "time_steps": 256,
    "n_channels": 270,
}

ACTIVITY_COLS = [
    "act_nothing",
    "act_walk",
    "act_rotation",
    "act_jump",
    "act_wave",
    "act_lie_down",
    "act_pick_up",
    "act_sit_down",
    "act_stand_up",
]

METHOD_ORDER = [
    "A0_cached256_stats_all",
    "A1_aa256_stats_all",
    "A2_aa256_enhanced",
    "V1_cnn_cached256",
]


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
    """Return current and peak process RSS in MiB on Windows."""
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
        return (
            counters.WorkingSetSize / (1024.0 ** 2),
            counters.PeakWorkingSetSize / (1024.0 ** 2),
        )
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


def load_fold01_dataframe() -> tuple[pd.DataFrame, np.ndarray]:
    """Load annotation + manifest and strictly isolate Fold 0 + Fold 1 (zero Fold 2 access)."""
    raw = pd.read_csv(ANNOT_PATH, low_memory=False)
    manifest = pd.read_csv(MANIFEST_PATH, low_memory=False)
    assert len(raw) == len(manifest) == 11286
    assert raw["label"].is_unique and manifest["label"].is_unique
    manifest = manifest.set_index("label").loc[raw["label"].astype(str)].reset_index()
    assert manifest["label"].astype(str).tolist() == raw["label"].astype(str).tolist()
    assert manifest.groupby("group_id")["provisional_fold"].nunique().eq(1).all()

    fold01_global = np.load(FOLD01_IDX_PATH)
    assert fold01_global.shape == (7524,)
    folds_selected = manifest["provisional_fold"].to_numpy(dtype=np.int64)[fold01_global]
    assert np.isin(folds_selected, [0, 1]).all()
    assert not np.any(folds_selected == 2)

    df01 = manifest.iloc[fold01_global].reset_index(drop=True)
    assert len(df01) == 7524
    assert df01["group_id"].nunique() == 76
    return df01, fold01_global


def build_locked_4fold_manifest(df01: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Deterministically partition the 76 development groups into 4 domain-aware folds."""
    groups_df = (
        df01.groupby("group_id", sort=True)
        .agg(
            number_of_users=("number_of_users", "first"),
            environment=("environment", "first"),
            wifi_band=("wifi_band", "first"),
            n_samples=("label", "size"),
            original_fold=("provisional_fold", "first"),
        )
        .reset_index()
    )
    assert len(groups_df) == 76 and groups_df["n_samples"].eq(99).all()

    strata_cols = ["number_of_users", "environment", "wifi_band"]
    env_count_cols = ["number_of_users", "environment"]
    dom_cols = ["environment", "wifi_band"]

    def score_4fold(folds_arr: np.ndarray) -> tuple[int, int, float]:
        total_unseen_ebc = 0
        total_unseen_ec = 0
        max_dom_l1 = 0.0
        for k in range(4):
            tr_g = groups_df.loc[folds_arr != k]
            va_g = groups_df.loc[folds_arr == k]
            tr_ebc = tr_g.groupby(strata_cols).size()
            va_ebc = va_g.groupby(strata_cols).size()
            total_unseen_ebc += int(sum(int(cnt) for key, cnt in va_ebc.items() if int(tr_ebc.get(key, 0)) == 0))

            tr_ec = tr_g.groupby(env_count_cols).size()
            va_ec = va_g.groupby(env_count_cols).size()
            total_unseen_ec += int(sum(int(cnt) for key, cnt in va_ec.items() if int(tr_ec.get(key, 0)) == 0))

            dom_tr = tr_g.groupby(dom_cols).size() / float(len(tr_g))
            dom_va = va_g.groupby(dom_cols).size() / float(len(va_g))
            l1 = float(
                sum(abs(float(dom_tr.get(key, 0.0)) - float(dom_va.get(key, 0.0))) for key in set(dom_tr.index) | set(dom_va.index))
            )
            max_dom_l1 = max(max_dom_l1, l1)
        return total_unseen_ebc, total_unseen_ec, max_dom_l1

    best_choice = None
    for seed in range(256):
        skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed)
        folds_arr = np.full(len(groups_df), -1, dtype=np.int64)
        for k, (_, va_idx) in enumerate(skf.split(groups_df, groups_df["number_of_users"])):
            folds_arr[va_idx] = k
        assert np.all((folds_arr >= 0) & (folds_arr < 4))
        score = score_4fold(folds_arr)
        cand = (score, seed, folds_arr)
        if best_choice is None or (cand[0], cand[1]) < (best_choice[0], best_choice[1]):
            best_choice = cand

    assert best_choice is not None
    (tot_ebc, tot_ec, max_dom_l1), chosen_seed, chosen_folds = best_choice
    groups_df["cv_fold"] = chosen_folds
    group_to_fold = dict(zip(groups_df["group_id"].astype(int), groups_df["cv_fold"].astype(int)))

    manifest_df = df01.copy()
    manifest_df["cv_fold"] = manifest_df["group_id"].map(group_to_fold).astype(np.int64)
    assert manifest_df.groupby("group_id")["cv_fold"].nunique().eq(1).all()
    assert manifest_df["cv_fold"].value_counts().sort_index().to_dict() == {0: 1881, 1: 1881, 2: 1881, 3: 1881}

    # Audit each fold's domain coverage & Class-0 coverage
    audit_rows = []
    for k in range(4):
        tr_sub = manifest_df.loc[manifest_df["cv_fold"] != k]
        va_sub = manifest_df.loc[manifest_df["cv_fold"] == k]
        assert set(tr_sub["group_id"]).isdisjoint(set(va_sub["group_id"]))
        assert len(tr_sub) == 5643 and len(va_sub) == 1881

        tr_ebc_set = set(zip(tr_sub["environment"], tr_sub["wifi_band"], tr_sub["number_of_users"]))
        va_unseen_mask = [
            (r.environment, r.wifi_band, r.number_of_users) not in tr_ebc_set for r in va_sub.itertuples()
        ]
        c0_va = va_sub.loc[va_sub["number_of_users"] == 0]
        c0_tr = tr_sub.loc[tr_sub["number_of_users"] == 0]
        assert c0_va["group_id"].nunique() == 1 and c0_tr["group_id"].nunique() == 3

        c0_env = str(c0_va["environment"].iloc[0])
        c0_band = float(c0_va["wifi_band"].iloc[0])
        c0_env_seen = bool((c0_tr["environment"] == c0_env).any())
        c0_band_seen = bool((c0_tr["wifi_band"] == c0_band).any())
        c0_cell_seen = (c0_env, c0_band, 0) in tr_ebc_set

        audit_rows.append(
            {
                "cv_fold": k,
                "n_train": int(len(tr_sub)),
                "n_val": int(len(va_sub)),
                "n_train_groups": int(tr_sub["group_id"].nunique()),
                "n_val_groups": int(va_sub["group_id"].nunique()),
                "unseen_val_samples": int(np.sum(va_unseen_mask)),
                "unseen_val_groups": int(np.sum(va_unseen_mask) // 99),
                "val_24g_samples": int((va_sub["wifi_band"] == 2.4).sum()),
                "val_50g_samples": int((va_sub["wifi_band"] == 5.0).sum()),
                "val_class0_group_id": int(c0_va["group_id"].iloc[0]),
                "val_class0_environment": c0_env,
                "val_class0_wifi_band": c0_band,
                "val_class0_env_seen_in_train": c0_env_seen,
                "val_class0_band_seen_in_train": c0_band_seen,
                "val_class0_exact_cell_seen_in_train": c0_cell_seen,
            }
        )

    audit_df = pd.DataFrame(audit_rows)
    manifest_path = OUT_DIR / "cv_manifest_fold01_4fold.csv"
    audit_path = OUT_DIR / "cv_domain_coverage_audit.csv"
    atomic_write_csv(manifest_df, manifest_path)
    atomic_write_csv(audit_df, audit_path)

    meta = {
        "selection_criterion": "metadata-only lexicographic minimization of (unseen env*band*count, unseen env*count, max domain L1, seed) over StratifiedKFold(n_splits=4, random_state=0..255) on 76 groups",
        "selected_stratified_seed": int(chosen_seed),
        "total_unseen_env_band_count_groups_across_4folds": int(tot_ebc),
        "total_unseen_env_count_groups_across_4folds": int(tot_ec),
        "max_domain_l1_across_4folds": round(float(max_dom_l1), 6),
        "class0_coverage_note": "Each (environment x wifi_band) cell has only 1 Class-0 group in Folds 0+1 (4 groups total). Therefore every fold's single Class-0 validation group is unavoidably unseen in that fold's exact (environment x band x count=0) training cell.",
    }
    return manifest_df, audit_df, meta


class GradientReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, lam: float) -> torch.Tensor:
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        return -ctx.lam * grad, None


class V1Net(nn.Module):
    """Exact replica of V1 CNN + GRL architecture from WiMANS_Monster_Windows_CUDA_Egitim.ipynb."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(270, 64, 9, stride=2, padding=4),
            nn.ReLU(),
            nn.Conv1d(64, 96, 5, stride=2, padding=2),
            nn.ReLU(),
            nn.Conv1d(96, 96, 5, stride=2, padding=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(96, 64),
            nn.ReLU(),
        )
        self.count = nn.Linear(64, 6)
        self.activity = nn.Sequential(nn.Linear(64 + 6, 64), nn.ReLU(), nn.Linear(64, 9))

    def forward(self, x: torch.Tensor, c: torch.Tensor, lam: float):
        z = self.encoder(x)
        count_logits = self.count(z)
        cond = nn.functional.one_hot(c, num_classes=6).to(z.dtype)
        activity_logits = self.activity(torch.cat([GradientReverse.apply(z, lam), cond], dim=1))
        return count_logits, activity_logits, z


class FoldCSIDataset(Dataset):
    def __init__(
        self,
        x_arr: np.ndarray,
        y_arr: np.ndarray,
        a_arr: np.ndarray,
        indices: np.ndarray,
        mu: np.ndarray,
        sd: np.ndarray,
    ) -> None:
        self.x_arr = x_arr
        self.y_arr = y_arr
        self.a_arr = a_arr
        self.indices = np.asarray(indices, dtype=np.int64)
        self.mu = mu
        self.sd = sd

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, pos: int):
        i = int(self.indices[pos])
        xx = np.asarray(self.x_arr[i], dtype=np.float32).copy()
        xx = np.clip((xx - self.mu) / self.sd, -8.0, 8.0).T.copy()
        return (
            torch.from_numpy(xx),
            torch.tensor(int(self.y_arr[i]), dtype=torch.long),
            torch.from_numpy(self.a_arr[i]),
        )


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def compute_fold_train_norm(x01: np.ndarray, tr_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-channel mean/std strictly on fold training indices."""
    n = 0
    ss = np.zeros(V1_CNN_PARAMS["n_channels"], dtype=np.float64)
    s2 = np.zeros(V1_CNN_PARAMS["n_channels"], dtype=np.float64)
    for chunk in np.array_split(tr_idx, max(1, math.ceil(len(tr_idx) / 64))):
        xx = np.asarray(x01[chunk], dtype=np.float32).reshape(-1, V1_CNN_PARAMS["n_channels"])
        ss += xx.sum(axis=0, dtype=np.float64)
        s2 += np.square(xx.astype(np.float64)).sum(axis=0)
        n += len(xx)
    mu = (ss / n).astype(np.float32)
    sd = np.sqrt(np.maximum(s2 / n - (ss / n) ** 2, 1e-6)).astype(np.float32)
    return mu, sd


def run_v1_cnn_fold(
    fold_k: int,
    manifest_df: pd.DataFrame,
    x01: np.ndarray,
    device: torch.device,
) -> tuple[pd.DataFrame, float, dict]:
    """Train and validate V1 CNN (lambda=0.0, seed=42) on CV fold k."""
    seed = V1_CNN_PARAMS["seed"]
    lam = V1_CNN_PARAMS["lambda"]
    set_all_seeds(seed)

    cv_fold = manifest_df["cv_fold"].to_numpy(dtype=np.int64)
    tr_idx = np.flatnonzero(cv_fold != fold_k)
    va_idx = np.flatnonzero(cv_fold == fold_k)
    assert len(tr_idx) == 5643 and len(va_idx) == 1881
    assert set(manifest_df.iloc[tr_idx]["group_id"]).isdisjoint(set(manifest_df.iloc[va_idx]["group_id"]))

    y = manifest_df["number_of_users"].to_numpy(dtype=np.int64)
    a_mat = manifest_df[ACTIVITY_COLS].to_numpy(dtype=np.float32)
    mu, sd = compute_fold_train_norm(x01, tr_idx)

    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        FoldCSIDataset(x01, y, a_mat, tr_idx, mu, sd),
        batch_size=V1_CNN_PARAMS["batch_size"],
        shuffle=True,
        num_workers=0,
        generator=gen,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        FoldCSIDataset(x01, y, a_mat, va_idx, mu, sd),
        batch_size=V1_CNN_PARAMS["batch_size"],
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    net = V1Net().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=V1_CNN_PARAMS["lr"])
    best_f1 = -1.0
    best_epoch = 0
    best_state = None
    best_preds = None
    bad = 0

    t0 = time.monotonic()
    for epoch in range(1, V1_CNN_PARAMS["max_epochs"] + 1):
        net.train()
        for xx, yy, aa in train_loader:
            xx = xx.to(device, non_blocking=True)
            yy = yy.to(device, non_blocking=True)
            aa = aa.to(device, non_blocking=True)
            count_logit, act_logit, _ = net(xx, yy, lam)
            occ_loss = nn.functional.cross_entropy(count_logit, yy)
            active = yy > 0
            if bool(active.any()):
                act_loss = nn.functional.binary_cross_entropy_with_logits(act_logit[active], aa[active])
            else:
                act_loss = occ_loss.new_zeros(())
            loss = occ_loss + act_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

        net.eval()
        preds_list = []
        truths_list = []
        with torch.inference_mode():
            for xx, yy, _ in val_loader:
                xx = xx.to(device, non_blocking=True)
                yy_dev = yy.to(device, non_blocking=True)
                logits, _, _ = net(xx, yy_dev, lam)
                preds_list.append(logits.argmax(dim=1).cpu().numpy())
                truths_list.append(yy.numpy())
        yt = np.concatenate(truths_list)
        yp = np.concatenate(preds_list)
        val_f1 = float(f1_score(yt, yp, labels=list(range(6)), average="macro", zero_division=0))

        if val_f1 > best_f1 + 1e-5:
            best_f1 = val_f1
            best_epoch = epoch
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in net.state_dict().items()})
            best_preds = yp.copy()
            bad = 0
        else:
            bad += 1
            if bad >= V1_CNN_PARAMS["patience"]:
                break

    fit_seconds = float(time.monotonic() - t0)
    peak_vram_mib = (
        float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))
        if device.type == "cuda"
        else 0.0
    )
    assert best_state is not None and best_preds is not None

    ckpt_path = MODEL_DIR / f"v1_cnn_fold{fold_k}_best.pt"
    torch.save(
        {
            "state_dict": best_state,
            "best_epoch": best_epoch,
            "best_val_macro_f1": best_f1,
            "fold": fold_k,
            "seed": seed,
            "lambda": lam,
        },
        ckpt_path,
    )

    pred_df = pd.DataFrame(
        {
            "label": manifest_df.iloc[va_idx]["label"].astype(str).to_numpy(),
            "true_count": y[va_idx],
            "pred_count": best_preds.astype(np.int64),
            "group_id": manifest_df.iloc[va_idx]["group_id"].to_numpy(dtype=np.int64),
        }
    )
    atomic_write_csv(pred_df, PRED_DIR / f"V1_cnn_cached256_fold{fold_k}_val_predictions.csv")

    del net, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()

    info = {
        "best_epoch": best_epoch,
        "trained_epochs": epoch,
        "peak_vram_mib": round(peak_vram_mib, 2),
    }
    print(
        f"[V1_cnn_cached256 | Fold {fold_k}] best_ep={best_epoch}/{epoch} "
        f"val_macro_f1={best_f1:.4f} | {fit_seconds:.1f}s | peak_vram={peak_vram_mib:.1f} MiB",
        flush=True,
    )
    return pred_df, fit_seconds, info


def run_extratrees_fold(
    method: str,
    x_feat01: np.ndarray,
    fold_k: int,
    manifest_df: pd.DataFrame,
) -> tuple[pd.DataFrame, float]:
    """Train and validate ExtraTrees on CV fold k."""
    cv_fold = manifest_df["cv_fold"].to_numpy(dtype=np.int64)
    tr_idx = np.flatnonzero(cv_fold != fold_k)
    va_idx = np.flatnonzero(cv_fold == fold_k)
    assert len(tr_idx) == 5643 and len(va_idx) == 1881
    assert set(manifest_df.iloc[tr_idx]["group_id"]).isdisjoint(set(manifest_df.iloc[va_idx]["group_id"]))

    y = manifest_df["number_of_users"].to_numpy(dtype=np.int64)
    x_tr = np.asarray(x_feat01[tr_idx], dtype=np.float32)
    x_va = np.asarray(x_feat01[va_idx], dtype=np.float32)
    assert np.isfinite(x_tr).all() and np.isfinite(x_va).all()

    t0 = time.monotonic()
    clf = ExtraTreesClassifier(**EXTRATREES_PARAMS)
    clf.fit(x_tr, y[tr_idx])
    preds = clf.predict(x_va)
    fit_seconds = float(time.monotonic() - t0)

    joblib.dump(clf, MODEL_DIR / f"{method}_fold{fold_k}.joblib", compress=3)
    pred_df = pd.DataFrame(
        {
            "label": manifest_df.iloc[va_idx]["label"].astype(str).to_numpy(),
            "true_count": y[va_idx],
            "pred_count": preds.astype(np.int64),
            "group_id": manifest_df.iloc[va_idx]["group_id"].to_numpy(dtype=np.int64),
        }
    )
    atomic_write_csv(pred_df, PRED_DIR / f"{method}_fold{fold_k}_val_predictions.csv")
    f1_val = float(f1_score(y[va_idx], preds, labels=list(range(6)), average="macro", zero_division=0))
    c0_rec = float((preds[y[va_idx] == 0] == 0).mean())
    print(
        f"[{method} | Fold {fold_k}] val_macro_f1={f1_val:.4f} | c0_rec={c0_rec:.3f} | {fit_seconds:.1f}s",
        flush=True,
    )
    return pred_df, fit_seconds


def evaluate_all_folds(
    manifest_df: pd.DataFrame,
    preds_map: dict[tuple[str, int], pd.DataFrame],
    fit_time_map: dict[tuple[str, int], float],
) -> None:
    """Compute per-fold, aggregated, paired-difference, per-class, band, and seen/unseen metrics."""
    per_fold_rows = []
    per_class_fold_rows = []
    band_fold_rows = []
    seen_fold_rows = []

    for fold_k in range(4):
        tr_meta = manifest_df.loc[manifest_df["cv_fold"] != fold_k, ["environment", "wifi_band", "number_of_users"]]
        va_meta = manifest_df.loc[
            manifest_df["cv_fold"] == fold_k,
            ["label", "group_id", "environment", "wifi_band", "number_of_users"],
        ].reset_index(drop=True)
        seen_cells = set(zip(tr_meta["environment"], tr_meta["wifi_band"], tr_meta["number_of_users"]))
        unseen_flag = np.array(
            [(r.environment, r.wifi_band, r.number_of_users) not in seen_cells for r in va_meta.itertuples()],
            dtype=bool,
        )

        for method in METHOD_ORDER:
            pred_df = preds_map[(method, fold_k)]
            assert pred_df["label"].astype(str).tolist() == va_meta["label"].astype(str).tolist()
            yt = pred_df["true_count"].to_numpy(dtype=np.int64)
            yp = pred_df["pred_count"].to_numpy(dtype=np.int64)

            macro_f1 = float(f1_score(yt, yp, labels=list(range(6)), average="macro", zero_division=0))
            mae = float(mean_absolute_error(yt, yp))
            acc = float(accuracy_score(yt, yp))
            bacc = float(balanced_accuracy_score(yt, yp))
            rep = classification_report(yt, yp, labels=list(range(6)), output_dict=True, zero_division=0)
            c0 = rep["0"]

            per_fold_rows.append(
                {
                    "method": method,
                    "cv_fold": fold_k,
                    "n_val": int(len(yt)),
                    "fit_seconds": round(fit_time_map[(method, fold_k)], 2),
                    "val_macro_f1": macro_f1,
                    "val_mae": mae,
                    "val_accuracy": acc,
                    "val_balanced_accuracy": bacc,
                    "class0_precision": float(c0["precision"]),
                    "class0_recall": float(c0["recall"]),
                    "class0_f1": float(c0["f1-score"]),
                }
            )

            for cls_id in range(6):
                cr = rep[str(cls_id)]
                per_class_fold_rows.append(
                    {
                        "method": method,
                        "cv_fold": fold_k,
                        "class_id": cls_id,
                        "support": int(cr["support"]),
                        "precision": float(cr["precision"]),
                        "recall": float(cr["recall"]),
                        "f1": float(cr["f1-score"]),
                    }
                )

            for band in (2.4, 5.0):
                bmask = va_meta["wifi_band"].to_numpy(dtype=float) == band
                yt_b, yp_b = yt[bmask], yp[bmask]
                present_b = sorted(np.unique(yt_b).tolist())
                c0_mask = yt_b == 0
                c0_rec_b = float((yp_b[c0_mask] == 0).mean()) if c0_mask.any() else float("nan")
                band_fold_rows.append(
                    {
                        "method": method,
                        "cv_fold": fold_k,
                        "wifi_band": band,
                        "n_samples": int(bmask.sum()),
                        "has_class0": bool(c0_mask.any()),
                        "macro_f1_all6": float(f1_score(yt_b, yp_b, labels=list(range(6)), average="macro", zero_division=0)),
                        "macro_f1_present": float(f1_score(yt_b, yp_b, labels=present_b, average="macro", zero_division=0)),
                        "mae": float(mean_absolute_error(yt_b, yp_b)),
                        "accuracy": float(accuracy_score(yt_b, yp_b)),
                        "balanced_accuracy": float(balanced_accuracy_score(yt_b, yp_b)),
                        "class0_recall": c0_rec_b,
                    }
                )

            for is_unseen in (False, True):
                smask = unseen_flag == is_unseen
                yt_s, yp_s = yt[smask], yp[smask]
                present_s = sorted(np.unique(yt_s).tolist())
                seen_fold_rows.append(
                    {
                        "method": method,
                        "cv_fold": fold_k,
                        "cell_type": "unseen_in_train" if is_unseen else "seen_in_train",
                        "n_samples": int(smask.sum()),
                        "present_classes": ",".join(map(str, present_s)),
                        "accuracy": float(accuracy_score(yt_s, yp_s)),
                        "mae": float(mean_absolute_error(yt_s, yp_s)),
                        "macro_f1_present_classes": float(f1_score(yt_s, yp_s, labels=present_s, average="macro", zero_division=0)),
                    }
                )

    per_fold_df = pd.DataFrame(per_fold_rows)
    per_class_fold_df = pd.DataFrame(per_class_fold_rows)
    band_fold_df = pd.DataFrame(band_fold_rows)
    seen_fold_df = pd.DataFrame(seen_fold_rows)

    atomic_write_csv(per_fold_df, METRIC_DIR / "per_fold_results.csv")
    atomic_write_csv(per_class_fold_df, METRIC_DIR / "per_class_per_fold.csv")
    atomic_write_csv(band_fold_df, METRIC_DIR / "breakdown_by_band_per_fold.csv")
    atomic_write_csv(seen_fold_df, METRIC_DIR / "breakdown_seen_unseen_per_fold.csv")

    # Aggregated 4-fold summary with exploratory Student-t (df=3) 95% CI
    t_crit = float(t_dist.ppf(0.975, df=3))
    agg_metrics = [
        "val_macro_f1",
        "val_mae",
        "val_accuracy",
        "val_balanced_accuracy",
        "class0_precision",
        "class0_recall",
        "class0_f1",
        "fit_seconds",
    ]
    agg_rows = []
    for method in METHOD_ORDER:
        sub = per_fold_df.loc[per_fold_df["method"] == method]
        row = {"method": method, "n_folds": len(sub)}
        for m in agg_metrics:
            vals = sub[m].to_numpy(dtype=float)
            mean = float(vals.mean())
            sd = float(vals.std(ddof=1))
            half = t_crit * sd / np.sqrt(len(vals))
            row[f"{m}_mean"] = mean
            row[f"{m}_sd"] = sd
            row[f"{m}_min"] = float(vals.min())
            row[f"{m}_max"] = float(vals.max())
            if m != "fit_seconds":
                row[f"{m}_exploratory_ci95_low"] = mean - half
                row[f"{m}_exploratory_ci95_high"] = mean + half
        agg_rows.append(row)
    agg_df = pd.DataFrame(agg_rows)
    atomic_write_csv(agg_df, METRIC_DIR / "aggregated_comparison.csv")

    # Paired fold-level differences
    piv = per_fold_df.pivot(index="cv_fold", columns="method")
    pairs = [
        ("A2_aa256_enhanced", "A0_cached256_stats_all", "A2_minus_A0"),
        ("A2_aa256_enhanced", "A1_aa256_stats_all", "A2_minus_A1"),
        ("A1_aa256_stats_all", "A0_cached256_stats_all", "A1_minus_A0"),
        ("A2_aa256_enhanced", "V1_cnn_cached256", "A2_minus_V1cnn"),
    ]
    diff_metrics = ["val_macro_f1", "val_mae", "val_balanced_accuracy", "class0_recall", "class0_f1"]
    paired_rows = []
    for m_a, m_b, label in pairs:
        for fold_k in range(4):
            r = {"comparison": label, "cv_fold": fold_k}
            for dm in diff_metrics:
                r[dm] = float(piv.loc[fold_k, (dm, m_a)] - piv.loc[fold_k, (dm, m_b)])
            paired_rows.append(r)
        # Summary row across 4 folds
        sub_d = [x for x in paired_rows if x["comparison"] == label]
        for stat_name, fn in [("mean", np.mean), ("sd", lambda v: np.std(v, ddof=1)), ("min", np.min), ("max", np.max)]:
            sr = {"comparison": label, "cv_fold": stat_name}
            for dm in diff_metrics:
                sr[dm] = float(fn([x[dm] for x in sub_d]))
            paired_rows.append(sr)
    atomic_write_csv(pd.DataFrame(paired_rows), METRIC_DIR / "paired_fold_differences.csv")

    # Aggregated per-class
    pc_agg = (
        per_class_fold_df.groupby(["method", "class_id"], as_index=False)
        .agg(
            support_total=("support", "sum"),
            precision_mean=("precision", "mean"),
            precision_sd=("precision", "std"),
            recall_mean=("recall", "mean"),
            recall_sd=("recall", "std"),
            f1_mean=("f1", "mean"),
            f1_sd=("f1", "std"),
        )
    )
    atomic_write_csv(pc_agg, METRIC_DIR / "per_class_aggregated.csv")

    # Aggregated band breakdown (handles Class-0 NaN in folds where Class 0 is in the other band)
    band_agg = (
        band_fold_df.groupby(["method", "wifi_band"], as_index=False)
        .agg(
            n_folds=("cv_fold", "size"),
            n_folds_with_class0=("has_class0", "sum"),
            macro_f1_all6_mean=("macro_f1_all6", "mean"),
            macro_f1_all6_sd=("macro_f1_all6", "std"),
            macro_f1_present_mean=("macro_f1_present", "mean"),
            macro_f1_present_sd=("macro_f1_present", "std"),
            mae_mean=("mae", "mean"),
            mae_sd=("mae", "std"),
            accuracy_mean=("accuracy", "mean"),
            accuracy_sd=("accuracy", "std"),
            balanced_accuracy_mean=("balanced_accuracy", "mean"),
            class0_recall_mean_present_folds=("class0_recall", "mean"),
        )
    )
    atomic_write_csv(band_agg, METRIC_DIR / "breakdown_by_band_aggregated.csv")

    # Aggregated seen vs unseen breakdown
    seen_agg = (
        seen_fold_df.groupby(["method", "cell_type"], as_index=False)
        .agg(
            n_folds=("cv_fold", "size"),
            n_samples_total=("n_samples", "sum"),
            accuracy_mean=("accuracy", "mean"),
            accuracy_sd=("accuracy", "std"),
            mae_mean=("mae", "mean"),
            mae_sd=("mae", "std"),
            macro_f1_present_mean=("macro_f1_present_classes", "mean"),
            macro_f1_present_sd=("macro_f1_present_classes", "std"),
        )
    )
    atomic_write_csv(seen_agg, METRIC_DIR / "breakdown_seen_unseen_aggregated.csv")

    # Comparison figure across 4 folds
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8))
    folds = np.arange(4)
    width = 0.19
    short_names = {
        "A0_cached256_stats_all": "A0 (cached stats)",
        "A1_aa256_stats_all": "A1 (AA stats)",
        "A2_aa256_enhanced": "A2 (AA enhanced)",
        "V1_cnn_cached256": "V1 CNN",
    }
    for idx, method in enumerate(METHOD_ORDER):
        sub = per_fold_df.loc[per_fold_df["method"] == method].sort_values("cv_fold")
        offset = (idx - 1.5) * width
        ax1.bar(folds + offset, sub["val_macro_f1"], width=width, label=short_names[method])
        ax2.bar(folds + offset, sub["class0_recall"], width=width, label=short_names[method])

    ax1.set_xticks(folds)
    ax1.set_xticklabels([f"Fold {k}" for k in folds])
    ax1.set_ylabel("Validation Macro-F1")
    ax1.set_title("4-Fold Group-Disjoint Macro-F1 (Folds 0+1 Pool)")
    ax1.legend(fontsize=8)
    ax1.grid(axis="y", alpha=0.3)

    ax2.set_xticks(folds)
    ax2.set_xticklabels([f"Fold {k}" for k in folds])
    ax2.set_ylabel("Class-0 Recall (Zero Occupancy)")
    ax2.set_ylim(0.0, 1.05)
    ax2.set_title("4-Fold Class-0 Recall (Unseen Room x Band Cell)")
    ax2.legend(fontsize=8)
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "cv4_macro_f1_and_class0_comparison.png", dpi=150)
    plt.close(fig)


def main() -> None:
    for d in (OUT_DIR, MODEL_DIR, PRED_DIR, METRIC_DIR, FIG_DIR):
        d.mkdir(parents=True, exist_ok=True)

    rss_start, peak_start = get_memory_mb()
    print(f"Starting Experiment 2 (4-Fold Grouped CV) | RSS={rss_start:.1f} MiB", flush=True)

    df01, fold01_global = load_fold01_dataframe()
    manifest_df, audit_df, cv_meta = build_locked_4fold_manifest(df01)
    print("Locked 4-fold CV manifest:", json.dumps(cv_meta), flush=True)

    # Load ONLY Fold 0+1 rows from all feature / tensor sources (Fold 2 never accessed)
    z_a0_mm = np.load(A0_FEATS_PATH, mmap_mode="r", allow_pickle=False)
    z_a0 = np.asarray(z_a0_mm[fold01_global], dtype=np.float32)
    del z_a0_mm

    z_a1 = np.asarray(np.load(A1_FEATS_PATH, mmap_mode="r", allow_pickle=False), dtype=np.float32)
    z_a2 = np.asarray(np.load(A2_FEATS_PATH, mmap_mode="r", allow_pickle=False), dtype=np.float32)
    assert z_a0.shape == (7524, 2046) and z_a1.shape == (7524, 2046) and z_a2.shape == (7524, 2560)

    x256_mm = np.load(CACHED_256_AMP_PATH, mmap_mode="r", allow_pickle=False)
    x256_01 = np.asarray(x256_mm[fold01_global], dtype=np.float16)
    del x256_mm
    assert x256_01.shape == (7524, 256, 270)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "CUDA GPU required for V1 CNN reference reproduction"
    gpu_name = torch.cuda.get_device_name(0)
    print(f"Using CUDA device: {gpu_name}", flush=True)

    preds_map: dict[tuple[str, int], pd.DataFrame] = {}
    fit_time_map: dict[tuple[str, int], float] = {}
    cnn_fold_info = {}

    t_total_start = time.monotonic()
    for fold_k in range(4):
        for method, feat_mat in [
            ("A0_cached256_stats_all", z_a0),
            ("A1_aa256_stats_all", z_a1),
            ("A2_aa256_enhanced", z_a2),
        ]:
            pred_df, fit_s = run_extratrees_fold(method, feat_mat, fold_k, manifest_df)
            preds_map[(method, fold_k)] = pred_df
            fit_time_map[(method, fold_k)] = fit_s

        cnn_pred, cnn_fit_s, info = run_v1_cnn_fold(fold_k, manifest_df, x256_01, device)
        preds_map[("V1_cnn_cached256", fold_k)] = cnn_pred
        fit_time_map[("V1_cnn_cached256", fold_k)] = cnn_fit_s
        cnn_fold_info[f"fold_{fold_k}"] = info

    total_wall_s = float(time.monotonic() - t_total_start)
    evaluate_all_folds(manifest_df, preds_map, fit_time_map)

    rss_end, peak_end = get_memory_mb()
    config_doc = {
        "experiment": "Experiment 2: Domain-Aware 4-Fold Grouped Cross-Validation (Inner Pool: Original Folds 0 + 1)",
        "phase1_audit_status": "PASS — verified zero Fold-2 access, exact sample-to-feature alignment (max_abs_diff < 1e-6), zero metadata leakage, hyperparameter parity across A0/A1/A2, and FFT/boxcar mathematical consistency.",
        "protocol_constraints": {
            "fold2_excluded": True,
            "n_dev_samples": 7524,
            "n_dev_groups": 76,
            "samples_per_fold_train": 5643,
            "samples_per_fold_val": 1881,
            "group_disjoint": True,
            "scientific_disclaimer": "Group-disjoint 4-fold CV evaluates generalization across supplied WiMANS group_ids within the 76-group development pool; it does NOT establish participant-, recording-session-, or day-independent generalization, and 4 correlated fold estimates do not establish statistical significance.",
        },
        "cv_manifest_selection": cv_meta,
        "extratrees_params": EXTRATREES_PARAMS,
        "v1_cnn_params": V1_CNN_PARAMS,
        "v1_cnn_training_telemetry": cnn_fold_info,
        "resources": {
            "gpu_device": gpu_name,
            "total_cv_wall_seconds": round(total_wall_s, 2),
            "process_end_rss_mib": round(rss_end, 2),
            "process_peak_rss_mib": round(peak_end, 2),
        },
    }
    atomic_write_json(config_doc, OUT_DIR / "config.json")
    print(f"Experiment 2 complete in {total_wall_s:.1f}s | Peak RSS={peak_end:.1f} MiB", flush=True)


if __name__ == "__main__":
    main()
