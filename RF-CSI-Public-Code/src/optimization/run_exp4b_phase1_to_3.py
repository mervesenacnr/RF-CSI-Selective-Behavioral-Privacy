"""Experiment 4B Phases 1-3: Progressive C1-C4 multi-branch CNN evaluation on locked 6-fold
and historical 4-fold WiMANS group-disjoint CV protocols.

Disclosed protocol policy:
- Primary: frozen 6-fold manifest (76 development groups, 7,524 recordings), fixed after
  examining prior ExtraTrees K=4..10 scaling results (7-fold excluded as selection protocol).
- Secondary: frozen 4-fold manifest preserved for historical continuity vs A2, B4, V1 CNN.
- Original Fold 2 strictly excluded from all operations.
"""

from __future__ import annotations

import json
import os
import random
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
from sklearn.metrics import mean_absolute_error
from torch.utils.data import DataLoader

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from optimization.exp4b_data import (  # noqa: E402
    ACTIVITY_COLS,
    OUT_DIR,
    PROJECT,
    atomic_write_csv,
    atomic_write_json,
    compute_oof_summary_metrics,
    fit_fold_scalers,
    get_memory_mb,
    gpu_normalize_and_augment,
    load_cached_arrays,
    load_locked_manifest,
    paired_group_bootstrap_diff,
    run_phase1_audit_and_build_cache,
    scalers_to_gpu,
)
from optimization.exp4b_models import (  # noqa: E402
    GRLActivityWrapper,
    MultiBranchCSINet,
    coral_group_loss,
    count_parameters,
    progressive_grl_lambda,
    resolve_c1_matched_stem_ch,
)
from optimization.metrics_canonical import (  # noqa: E402
    ALL_OCCUPANCY_CLASSES,
    fixed6_macro_f1,
    present_class_macro_f1,
)

MODEL_DIR = OUT_DIR / "models"
HIST_DIR = OUT_DIR / "histories"
PRED_DIR = OUT_DIR / "predictions"
METRIC_DIR = OUT_DIR / "metrics"
FIG_DIR = OUT_DIR / "figures"

TRAIN_CFG = {
    "batch_size": 64,
    "max_epochs": 35,
    "patience": 10,
    "lr": 1e-3,
    "min_lr": 1e-5,
    "weight_decay": 2e-2,
    "grad_clip": 1.0,
    "label_smoothing": 0.05,
    "precision": "fp32",
}


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def compute_class_weights(y_tr: np.ndarray, device: torch.device) -> torch.Tensor:
    counts = np.bincount(y_tr, minlength=6).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    w = np.sqrt(len(y_tr) / (6.0 * counts))
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32, device=device)


def compute_occupancy_loss(
    out: Dict[str, torch.Tensor],
    yy: torch.Tensor,
    group_ids: torch.Tensor,
    class_weights: torch.Tensor,
    head_type: str = "flat",
    ordinal_aux: bool = False,
    domain_coral_weight: float = 0.0,
) -> torch.Tensor:
    if head_type == "flat":
        loss = F.cross_entropy(
            out["logits"],
            yy,
            weight=class_weights,
            label_smoothing=TRAIN_CFG["label_smoothing"],
        )
    else:
        # Hierarchical: zero-vs-occupied BCE (balanced pos/neg weight) + 1..5 CE
        occ_target = (yy > 0).float()
        n_pos = max(float(occ_target.sum().item()), 1.0)
        n_neg = max(float((1.0 - occ_target).sum().item()), 1.0)
        pos_w = occ_target.new_tensor(min(max(n_neg / n_pos, 1.0), 12.0))
        bin_loss = F.binary_cross_entropy_with_logits(
            out["occ_binary_logit"],
            occ_target,
            pos_weight=pos_w,
        )
        occ_mask = yy > 0
        if bool(occ_mask.any()):
            w15 = class_weights[1:] / class_weights[1:].mean()
            ce15 = F.cross_entropy(
                out["occ15_logits"][occ_mask],
                yy[occ_mask] - 1,
                weight=w15,
                label_smoothing=TRAIN_CFG["label_smoothing"],
            )
        else:
            ce15 = bin_loss.new_zeros(())
        # Also mild full-6 NLL consistency
        nll6 = F.nll_loss(out["logits"], yy, weight=class_weights)
        loss = 0.5 * bin_loss + 0.7 * ce15 + 0.3 * nll6

    if ordinal_aux and "ordinal_logits" in out:
        # CORAL cumulative binary targets P(y >= k) for k=1..5
        ks = torch.arange(1, 6, device=yy.device).unsqueeze(0)
        ord_targets = (yy.unsqueeze(1) >= ks).float()
        ord_bce = F.binary_cross_entropy_with_logits(out["ordinal_logits"], ord_targets)
        probs = F.softmax(out["logits"], dim=-1) if head_type == "flat" else torch.exp(out["logits"])
        exp_count = torch.sum(probs * torch.arange(6, device=yy.device, dtype=probs.dtype), dim=-1)
        exp_l1 = F.l1_loss(exp_count, yy.float())
        loss = loss + 0.30 * ord_bce + 0.10 * exp_l1

    if domain_coral_weight > 0.0:
        loss = loss + domain_coral_weight * coral_group_loss(out["z"], group_ids)

    return loss


def train_and_eval_fold(
    run_tag: str,
    fold_k: int,
    manifest_df: pd.DataFrame,
    arrays: dict,
    device: torch.device,
    arch: str,
    stem_ch: int = 96,
    fusion: str = "concat",
    head_type: str = "flat",
    ordinal_aux: bool = False,
    aug_mode: str = "standard",
    domain_coral_weight: float = 0.0,
    grl_lam_max: float = 0.0,
    seed: int = 42,
    force_retrain: bool = False,
) -> Tuple[pd.DataFrame, dict]:
    """Train one fold checkpoint with resume support and full GPU/CPU profiling."""
    ckpt_path = MODEL_DIR / f"{run_tag}_fold{fold_k}_best.pt"
    val_pred_path = PRED_DIR / f"{run_tag}_fold{fold_k}_val.csv"
    hist_path = HIST_DIR / f"{run_tag}_fold{fold_k}_history.csv"
    meta_path = HIST_DIR / f"{run_tag}_fold{fold_k}_meta.json"

    if (
        not force_retrain
        and ckpt_path.exists()
        and val_pred_path.exists()
        and hist_path.exists()
        and meta_path.exists()
    ):
        val_df = pd.read_csv(val_pred_path)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return val_df, meta

    set_all_seeds(seed + fold_k * 100)
    cv_fold = manifest_df["cv_fold"].to_numpy(dtype=np.int64)
    tr_idx = np.flatnonzero(cv_fold != fold_k)
    va_idx = np.flatnonzero(cv_fold == fold_k)
    assert set(manifest_df.iloc[tr_idx]["group_id"]).isdisjoint(set(manifest_df.iloc[va_idx]["group_id"]))

    y_all = manifest_df["number_of_users"].to_numpy(dtype=np.int64)
    a_all = manifest_df[ACTIVITY_COLS].to_numpy(dtype=np.float32)
    g_all = manifest_df["group_id"].to_numpy(dtype=np.int64)

    scalers = fit_fold_scalers(arrays, tr_idx)
    sc_gpu = scalers_to_gpu(scalers, device)

    bsz_cfg = TRAIN_CFG["batch_size"]
    tr_idx_t = torch.from_numpy(tr_idx)
    va_idx_t = torch.from_numpy(va_idx)
    y_all_t = torch.from_numpy(y_all)
    a_all_t = torch.from_numpy(a_all)
    g_all_t = torch.from_numpy(g_all)
    raw_cpu = arrays["xc_raw_t"]
    den_cpu = arrays["xc_den_t"]
    spec_cpu = arrays["spec_t"]
    qual_cpu = arrays["qual_t"]

    # Precompute normalized validation batches once on CPU/GPU transfer
    va_batches = []
    for s in range(0, len(va_idx_t), bsz_cfg):
        b_idx = va_idx_t[s : s + bsz_cfg]
        va_batches.append(
            (
                raw_cpu[b_idx],
                den_cpu[b_idx],
                spec_cpu[b_idx],
                qual_cpu[b_idx],
                y_all_t[b_idx],
                g_all_t[b_idx],
            )
        )

    gen = torch.Generator().manual_seed(seed + fold_k * 100)
    n_tr_batches = max(1, (len(tr_idx_t) + bsz_cfg - 1) // bsz_cfg)

    base_model = MultiBranchCSINet(
        arch=arch,
        stem_ch=stem_ch,
        emb_dim=64,
        fusion=fusion,
        head_type=head_type,
        ordinal_aux=ordinal_aux,
    )
    use_grl = grl_lam_max > 0.0
    model: nn.Module = GRLActivityWrapper(base_model) if use_grl else base_model
    model = model.to(device)
    n_params = count_parameters(base_model)

    class_weights = compute_class_weights(y_all[tr_idx], device)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=TRAIN_CFG["lr"],
        weight_decay=TRAIN_CFG["weight_decay"],
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=TRAIN_CFG["max_epochs"], eta_min=TRAIN_CFG["min_lr"]
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    best_score = (-1.0, 999.0)  # (present_macro_f1, -mae)
    best_epoch = 0
    best_state = None
    best_probs = None
    best_preds = None
    bad_epochs = 0
    hist_rows = []
    epoch_times = []

    t_fit_start = time.monotonic()
    total_steps = TRAIN_CFG["max_epochs"] * n_tr_batches
    global_step = 0

    for epoch in range(1, TRAIN_CFG["max_epochs"] + 1):
        t_ep = time.monotonic()
        model.train()
        tr_loss_sum = 0.0
        tr_occ_loss_sum = 0.0
        tr_n = 0

        perm = torch.randperm(len(tr_idx_t), generator=gen)
        for s in range(0, len(tr_idx_t), bsz_cfg):
            b_idx = tr_idx_t[perm[s : s + bsz_cfg]]
            raw_x, den_x, spec_v, qual_v = gpu_normalize_and_augment(
                raw_cpu[b_idx].to(device, non_blocking=True),
                den_cpu[b_idx].to(device, non_blocking=True),
                spec_cpu[b_idx].to(device, non_blocking=True),
                qual_cpu[b_idx].to(device, non_blocking=True),
                sc_gpu=sc_gpu,
                aug_mode=aug_mode,
            )
            yy = y_all_t[b_idx].to(device, non_blocking=True)
            ya = a_all_t[b_idx].to(device, non_blocking=True)
            gid = g_all_t[b_idx].to(device, non_blocking=True)

            if use_grl:
                lam = progressive_grl_lambda(global_step / max(1, total_steps), lam_max=grl_lam_max)
                out = model(raw_x, den_x, spec_v, qual_v, yy, lam)
            else:
                out = model(raw_x, den_x, spec_v, qual_v)

            occ_loss = compute_occupancy_loss(
                out,
                yy,
                gid,
                class_weights=class_weights,
                head_type=head_type,
                ordinal_aux=ordinal_aux,
                domain_coral_weight=domain_coral_weight,
            )

            if use_grl:
                active = yy > 0
                if bool(active.any()):
                    act_loss = F.binary_cross_entropy_with_logits(out["act_logits"][active], ya[active])
                else:
                    act_loss = occ_loss.new_zeros(())
                loss = occ_loss + act_loss
            else:
                loss = occ_loss

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), TRAIN_CFG["grad_clip"])
            opt.step()

            bsz = int(yy.shape[0])
            tr_loss_sum += float(loss.item()) * bsz
            tr_occ_loss_sum += float(occ_loss.item()) * bsz
            tr_n += bsz
            global_step += 1

        sched.step()

        # Validation evaluation
        model.eval()
        va_loss_sum = 0.0
        va_n = 0
        prob_parts = []
        pred_parts = []
        truth_parts = []
        with torch.inference_mode():
            for r_b, d_b, sp_b, q_b, y_b, g_b in va_batches:
                raw_x, den_x, spec_v, qual_v = gpu_normalize_and_augment(
                    r_b.to(device, non_blocking=True),
                    d_b.to(device, non_blocking=True),
                    sp_b.to(device, non_blocking=True),
                    q_b.to(device, non_blocking=True),
                    sc_gpu=sc_gpu,
                    aug_mode="none",
                )
                yy = y_b.to(device, non_blocking=True)
                gid = g_b.to(device, non_blocking=True)

                if use_grl:
                    out = model(raw_x, den_x, spec_v, qual_v, yy, 0.0)
                else:
                    out = model(raw_x, den_x, spec_v, qual_v)

                vloss = compute_occupancy_loss(
                    out,
                    yy,
                    gid,
                    class_weights=class_weights,
                    head_type=head_type,
                    ordinal_aux=ordinal_aux,
                    domain_coral_weight=0.0,
                )
                probs = torch.exp(out["logits"]) if head_type == "hierarchical" else F.softmax(out["logits"], dim=-1)
                preds = probs.argmax(dim=-1)
                bsz = int(yy.shape[0])
                va_loss_sum += float(vloss.item()) * bsz
                va_n += bsz
                prob_parts.append(probs.cpu().numpy())
                pred_parts.append(preds.cpu().numpy())
                truth_parts.append(yy.cpu().numpy())

        ep_dt = time.monotonic() - t_ep
        epoch_times.append(ep_dt)

        va_probs = np.concatenate(prob_parts, axis=0)
        va_preds = np.concatenate(pred_parts, axis=0)
        va_truth = np.concatenate(truth_parts, axis=0)

        va_pres_f1 = present_class_macro_f1(va_truth, va_preds)
        va_fix6_f1 = fixed6_macro_f1(va_truth, va_preds)
        va_mae = float(mean_absolute_error(va_truth, va_preds))

        hist_rows.append(
            {
                "epoch": epoch,
                "lr": float(opt.param_groups[0]["lr"]),
                "train_loss": tr_loss_sum / max(1, tr_n),
                "train_occ_loss": tr_occ_loss_sum / max(1, tr_n),
                "val_loss": va_loss_sum / max(1, va_n),
                "val_present_macro_f1": va_pres_f1,
                "val_fixed6_macro_f1": va_fix6_f1,
                "val_mae": va_mae,
                "epoch_seconds": round(ep_dt, 3),
            }
        )

        score_key = (round(va_pres_f1, 6), -va_mae)
        if score_key > best_score:
            best_score = score_key
            best_epoch = epoch
            best_probs = va_probs
            best_preds = va_preds
            bad_epochs = 0
            best_state = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}
        else:
            bad_epochs += 1

        if bad_epochs >= TRAIN_CFG["patience"]:
            break

    fit_seconds = float(time.monotonic() - t_fit_start)
    peak_vram_mib = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0

    # Measure inference latency on validation batches using best checkpoint
    assert best_state is not None and best_probs is not None and best_preds is not None
    base_model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    base_model.eval()
    infer_times = []
    infer_samples = 0
    with torch.inference_mode():
        for b_idx, (r_b, d_b, sp_b, q_b, _, _) in enumerate(va_batches):
            raw_x, den_x, spec_v, qual_v = gpu_normalize_and_augment(
                r_b.to(device, non_blocking=True),
                d_b.to(device, non_blocking=True),
                sp_b.to(device, non_blocking=True),
                q_b.to(device, non_blocking=True),
                sc_gpu=sc_gpu,
                aug_mode="none",
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_i0 = time.perf_counter()
            _ = base_model(raw_x, den_x, spec_v, qual_v)
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt_i = time.perf_counter() - t_i0
            if b_idx > 0:
                infer_times.append(dt_i)
                infer_samples += int(raw_x.shape[0])

    infer_batch_ms = 1000.0 * float(np.mean(infer_times)) if infer_times else 0.0
    infer_per_sample_ms = 1000.0 * float(np.sum(infer_times)) / max(1, infer_samples)

    # Save best checkpoint (with scalers for reproducible frozen extraction in Phase 5)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "run_tag": run_tag,
            "fold_k": fold_k,
            "arch": arch,
            "stem_ch": stem_ch,
            "fusion": fusion,
            "head_type": head_type,
            "ordinal_aux": ordinal_aux,
            "seed": seed,
            "best_epoch": best_epoch,
            "best_val_present_macro_f1": float(best_score[0]),
            "n_params": n_params,
            "state_dict": best_state,
            "scalers": scalers,
        },
        ckpt_path,
    )

    ebc_all = list(zip(manifest_df["environment"], manifest_df["wifi_band"], manifest_df["number_of_users"]))
    tr_ebc = {ebc_all[i] for i in tr_idx}
    unseen_flags = [ebc_all[i] not in tr_ebc for i in va_idx]

    val_df = pd.DataFrame(
        {
            "label": manifest_df.iloc[va_idx]["label"].astype(str).to_numpy(),
            "group_id": g_all[va_idx],
            "cv_fold": int(fold_k),
            "true_count": y_all[va_idx],
            "pred_count": best_preds.astype(np.int64),
            "unseen_in_fold_train": unseen_flags,
        }
    )
    for c in ALL_OCCUPANCY_CLASSES:
        val_df[f"prob_{c}"] = best_probs[:, c].astype(np.float32)

    rss_cur, rss_peak = get_memory_mb()
    meta = {
        "run_tag": run_tag,
        "fold_k": int(fold_k),
        "arch": arch,
        "stem_ch": int(stem_ch),
        "fusion": fusion,
        "head_type": head_type,
        "ordinal_aux": bool(ordinal_aux),
        "aug_mode": aug_mode,
        "domain_coral_weight": float(domain_coral_weight),
        "grl_lam_max": float(grl_lam_max),
        "seed": int(seed),
        "n_params": int(n_params),
        "n_train_groups": int(manifest_df.iloc[tr_idx]["group_id"].nunique()),
        "n_val_groups": int(manifest_df.iloc[va_idx]["group_id"].nunique()),
        "best_epoch": int(best_epoch),
        "epochs_ran": int(len(hist_rows)),
        "epoch_time_s_mean": round(float(np.mean(epoch_times)), 3),
        "fit_seconds": round(fit_seconds, 2),
        "peak_vram_mib": round(peak_vram_mib, 2),
        "infer_batch_ms": round(infer_batch_ms, 3),
        "infer_per_sample_ms": round(infer_per_sample_ms, 4),
        "cpu_rss_mib": round(rss_cur, 1),
        "cpu_peak_rss_mib": round(rss_peak, 1),
        "best_val_present_macro_f1": float(best_score[0]),
        "best_val_fixed6_macro_f1": fixed6_macro_f1(y_all[va_idx], best_preds),
        "best_val_mae": float(mean_absolute_error(y_all[va_idx], best_preds)),
    }

    atomic_write_csv(pd.DataFrame(hist_rows), hist_path)
    atomic_write_csv(val_df, val_pred_path)
    atomic_write_json(meta, meta_path)

    print(
        f"[{run_tag} f={fold_k}] ep={best_epoch:02d}/{len(hist_rows):02d} | "
        f"pres_F1={meta['best_val_present_macro_f1']:.4f} | fix6_F1={meta['best_val_fixed6_macro_f1']:.4f} | "
        f"MAE={meta['best_val_mae']:.4f} | {fit_seconds:.1f}s | VRAM={peak_vram_mib:.0f}MiB",
        flush=True,
    )
    return val_df, meta


def run_cv_experiment(
    run_tag: str,
    protocol: str,
    manifest_df: pd.DataFrame,
    arrays: dict,
    device: torch.device,
    arch: str,
    stem_ch: int = 96,
    fusion: str = "concat",
    head_type: str = "flat",
    ordinal_aux: bool = False,
    aug_mode: str = "standard",
    domain_coral_weight: float = 0.0,
    grl_lam_max: float = 0.0,
    seed: int = 42,
) -> Tuple[pd.DataFrame, List[dict], dict]:
    """Run all K folds and return aligned OOF predictions, fold metadata, and summary eval."""
    k_splits = int(manifest_df["cv_fold"].nunique())
    val_parts = []
    meta_list = []
    for k in range(k_splits):
        val_df, meta = train_and_eval_fold(
            run_tag=run_tag,
            fold_k=k,
            manifest_df=manifest_df,
            arrays=arrays,
            device=device,
            arch=arch,
            stem_ch=stem_ch,
            fusion=fusion,
            head_type=head_type,
            ordinal_aux=ordinal_aux,
            aug_mode=aug_mode,
            domain_coral_weight=domain_coral_weight,
            grl_lam_max=grl_lam_max,
            seed=seed,
        )
        val_parts.append(val_df)
        meta_list.append(meta)

    oof = pd.concat(val_parts, ignore_index=True)
    oof = oof.set_index("label").loc[manifest_df["label"].astype(str)].reset_index()
    assert len(oof) == 7524 and oof["label"].is_unique
    atomic_write_csv(oof, PRED_DIR / f"{run_tag}_{protocol}_oof_predictions.csv")

    eval_dict = compute_oof_summary_metrics(oof, manifest_df)
    summary = eval_dict["summary"]
    summary.update(
        {
            "run_tag": run_tag,
            "protocol": protocol,
            "arch": arch,
            "stem_ch": int(stem_ch),
            "fusion": fusion,
            "seed": int(seed),
            "n_params": int(meta_list[0]["n_params"]),
            "total_fit_seconds": round(float(sum(m["fit_seconds"] for m in meta_list)), 2),
            "mean_epoch_seconds": round(float(np.mean([m["epoch_time_s_mean"] for m in meta_list])), 3),
            "max_peak_vram_mib": round(float(max(m["peak_vram_mib"] for m in meta_list)), 2),
            "mean_infer_per_sample_ms": round(float(np.mean([m["infer_per_sample_ms"] for m in meta_list])), 4),
        }
    )
    print(
        f"==> [{run_tag} | {protocol}] pooled_F1={summary['pooled_oof_fixed6_macro_f1']:.4f} "
        f"(CI {summary['group_boot_f1_ci95_low']:.4f}-{summary['group_boot_f1_ci95_high']:.4f}) | "
        f"fold_F1={summary['fold_mean_fixed6_macro_f1_separate']:.4f} | MAE={summary['pooled_oof_mae']:.4f} | "
        f"2.4G_F1={summary['pooled_oof_24g_fixed6_f1']:.4f} (C0={summary['pooled_oof_24g_class0_recall']:.4f}) | "
        f"5G_F1={summary['pooled_oof_50g_fixed6_f1']:.4f} (C0={summary['pooled_oof_50g_class0_recall']:.4f}) | "
        f"total={summary['total_fit_seconds']:.1f}s",
        flush=True,
    )
    return oof, meta_list, eval_dict


def load_v1_cnn_4fold_oof(m4: pd.DataFrame) -> pd.DataFrame:
    v1_dir = PROJECT / "results" / "wimans_grouped_cv_27nov" / "predictions"
    ebc_all = list(zip(m4["environment"], m4["wifi_band"], m4["number_of_users"]))
    cv_fold = m4["cv_fold"].to_numpy(dtype=np.int64)
    parts = []
    for k in range(4):
        tr_idx = np.flatnonzero(cv_fold != k)
        va_idx = np.flatnonzero(cv_fold == k)
        tr_ebc = {ebc_all[i] for i in tr_idx}
        unseen_flags = [ebc_all[i] not in tr_ebc for i in va_idx]
        df_k = pd.read_csv(v1_dir / f"V1_cnn_cached256_fold{k}_val_predictions.csv")
        assert df_k["label"].astype(str).tolist() == m4.iloc[va_idx]["label"].astype(str).tolist()
        df_k["cv_fold"] = k
        df_k["unseen_in_fold_train"] = unseen_flags
        parts.append(df_k[["label", "group_id", "cv_fold", "true_count", "pred_count", "unseen_in_fold_train"]])
    oof = pd.concat(parts, ignore_index=True)
    return oof.set_index("label").loc[m4["label"].astype(str)].reset_index()


def plot_phase2_3_figures(
    stage_a_summary: pd.DataFrame,
    b4_6fold_eval: dict,
    stage_a_tags: List[str],
) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Progressive comparison chart (Pooled F1 with 95% CI, MAE, and 2.4G vs 5.0G)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    labels = stage_a_summary["run_tag"].tolist() + ["B4_ExtraTrees_6fold"]
    f1s = stage_a_summary["pooled_oof_fixed6_macro_f1"].tolist() + [b4_6fold_eval["summary"]["pooled_oof_fixed6_macro_f1"]]
    lo = stage_a_summary["group_boot_f1_ci95_low"].tolist() + [b4_6fold_eval["summary"]["group_boot_f1_ci95_low"]]
    hi = stage_a_summary["group_boot_f1_ci95_high"].tolist() + [b4_6fold_eval["summary"]["group_boot_f1_ci95_high"]]
    yerr = [np.array(f1s) - np.array(lo), np.array(hi) - np.array(f1s)]
    x = np.arange(len(labels))
    colors = ["#4c72b0", "#55a868", "#c44e52", "#8172b3", "#ccb974", "#64b5cd", "#7f7f7f"][: len(labels)]

    axes[0].bar(x, f1s, yerr=yerr, capsize=4, color=colors, edgecolor="black", alpha=0.9)
    axes[0].axhline(b4_6fold_eval["summary"]["pooled_oof_fixed6_macro_f1"], color="black", linestyle="--", linewidth=1, label="B4 6-fold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=30, ha="right", fontsize=8.5)
    axes[0].set_ylabel("Pooled OOF Fixed-6 Macro-F1")
    axes[0].set_title("6-Fold Pooled Macro-F1 (95% Group Boot CI)")
    axes[0].grid(axis="y", alpha=0.3)

    maes = stage_a_summary["pooled_oof_mae"].tolist() + [b4_6fold_eval["summary"]["pooled_oof_mae"]]
    axes[1].bar(x, maes, color=colors, edgecolor="black", alpha=0.9)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=30, ha="right", fontsize=8.5)
    axes[1].set_ylabel("Pooled OOF MAE (lower is better)")
    axes[1].set_title("6-Fold Occupancy MAE")
    axes[1].grid(axis="y", alpha=0.3)

    f24 = stage_a_summary["pooled_oof_24g_fixed6_f1"].tolist() + [b4_6fold_eval["summary"]["pooled_oof_24g_fixed6_f1"]]
    f50 = stage_a_summary["pooled_oof_50g_fixed6_f1"].tolist() + [b4_6fold_eval["summary"]["pooled_oof_50g_fixed6_f1"]]
    w = 0.36
    axes[2].bar(x - w / 2, f24, width=w, label="2.4 GHz", color="#dd8452", edgecolor="black")
    axes[2].bar(x + w / 2, f50, width=w, label="5.0 GHz", color="#4c72b0", edgecolor="black")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, rotation=30, ha="right", fontsize=8.5)
    axes[2].set_ylabel("Band Pooled Fixed-6 Macro-F1")
    axes[2].set_title("2.4 GHz vs 5.0 GHz Generalization")
    axes[2].legend()
    axes[2].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "exp4b_progressive_c1_c4_comparison.png", dpi=180)
    plt.close(fig)

    # 2. Training vs Validation Learning Curves across C1-C4
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for tag in stage_a_tags:
        h_dfs = [pd.read_csv(HIST_DIR / f"{tag}_fold{k}_history.csv") for k in range(6)]
        agg = pd.concat(h_dfs).groupby("epoch", as_index=False).mean()
        axes[0].plot(agg["epoch"], agg["train_loss"], linestyle="--", alpha=0.7, label=f"{tag} train")
        axes[0].plot(agg["epoch"], agg["val_loss"], linewidth=2.0, label=f"{tag} val")
        axes[1].plot(agg["epoch"], agg["val_present_macro_f1"], linewidth=2.0, label=tag)

    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Mean Fold Train vs Val Loss (6-Fold)")
    axes[0].legend(fontsize=7.5, ncol=2)
    axes[0].grid(alpha=0.3)

    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Mean Fold Present-Class Macro-F1")
    axes[1].set_title("Validation Macro-F1 Trajectory (6-Fold)")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "exp4b_learning_curves.png", dpi=180)
    plt.close(fig)


def main() -> None:
    t_all = time.monotonic()
    for d in (MODEL_DIR, HIST_DIR, PRED_DIR, METRIC_DIR, FIG_DIR):
        d.mkdir(parents=True, exist_ok=True)

    assert torch.cuda.is_available(), "CUDA GPU is required for Experiment 4B"
    device = torch.device("cuda")

    audit = run_phase1_audit_and_build_cache(force=False)
    arrays = load_cached_arrays()
    m6 = load_locked_manifest("6fold")
    m4 = load_locked_manifest("4fold")

    matched_ch = resolve_c1_matched_stem_ch("C4")
    print(f"[Phase 1 Audit] GPU={audit['hardware']['gpu_name']}, V1={audit['existing_architectures']['v1_cnn_total_params']}, V2={audit['existing_architectures']['v2_cnn_total_params']}, C1_param_matched stem_ch={matched_ch}", flush=True)

    # Load ExtraTrees 6-fold reference
    ext_pred_dir = PROJECT / "results" / "wimans_exp4a_extended_scaling" / "predictions"
    b4_6fold_oof = pd.read_csv(ext_pred_dir / "B4_hampel_savgol_seg_6fold_oof_predictions.csv")
    a2_6fold_oof = pd.read_csv(ext_pred_dir / "A2_full_6fold_oof_predictions.csv")
    b4_6fold_eval = compute_oof_summary_metrics(b4_6fold_oof, m6)
    a2_6fold_eval = compute_oof_summary_metrics(a2_6fold_oof, m6)

    # Phase 2 & 3 Stage A: C1-C4 + C1_param_matched (6-fold, seed 42)
    stage_a_specs = [
        ("C1_temporal_s42", "C1", 96, "concat"),
        ("C2_temp_spec_s42", "C2", 96, "concat"),
        ("C3_temp_spec_spat_s42", "C3", 96, "concat"),
        ("C4_full_s42", "C4", 96, "concat"),
        ("C1_param_matched_s42", "C1_param_matched", matched_ch, "concat"),
    ]

    oofs: Dict[str, pd.DataFrame] = {}
    evals: Dict[str, dict] = {}
    fold_metas: List[dict] = []
    stage_a_rows: List[dict] = []

    for run_tag, arch, stem_ch, fusion in stage_a_specs:
        oof, metas, ev = run_cv_experiment(
            run_tag=run_tag,
            protocol="6fold",
            manifest_df=m6,
            arrays=arrays,
            device=device,
            arch=arch,
            stem_ch=stem_ch,
            fusion=fusion,
            seed=42,
        )
        oofs[run_tag] = oof
        evals[run_tag] = ev
        fold_metas.extend(metas)
        stage_a_rows.append(ev["summary"])

    # Identify strongest of C1..C4 (checking MAE and Class-0 recall didn't collapse)
    c_tags = ["C1_temporal_s42", "C2_temp_spec_s42", "C3_temp_spec_spat_s42", "C4_full_s42"]
    ranked_c = sorted(
        c_tags,
        key=lambda t: (
            evals[t]["summary"]["pooled_oof_fixed6_macro_f1"]
            if evals[t]["summary"]["pooled_oof_class0_recall"] > 0.10
            else -1.0
        ),
        reverse=True,
    )
    best_c_tag = ranked_c[0]
    second_c_tag = ranked_c[1]
    best_arch = evals[best_c_tag]["summary"]["arch"]
    second_arch = evals[second_c_tag]["summary"]["arch"]
    print(f"[Stage A Ranking] #1={best_c_tag} ({best_arch}), #2={second_c_tag} ({second_arch})", flush=True)

    # Compare concatenation vs quality-aware gating on strongest C1..C4 architecture
    qg_tag = f"{best_arch}_qgated_s42"
    oof_qg, metas_qg, ev_qg = run_cv_experiment(
        run_tag=qg_tag,
        protocol="6fold",
        manifest_df=m6,
        arrays=arrays,
        device=device,
        arch=best_arch,
        stem_ch=96,
        fusion="quality_gated",
        seed=42,
    )
    oofs[qg_tag] = oof_qg
    evals[qg_tag] = ev_qg
    fold_metas.extend(metas_qg)
    stage_a_rows.append(ev_qg["summary"])

    stage_a_df = pd.DataFrame(stage_a_rows)
    atomic_write_csv(stage_a_df, METRIC_DIR / "exp4b_phase2_3_6fold_stage_a.csv")

    # Paired bootstrap comparisons for Stage A
    boot_pairs = [
        ("C2_minus_C1", "C2_temp_spec_s42", "C1_temporal_s42"),
        ("C3_minus_C2", "C3_temp_spec_spat_s42", "C2_temp_spec_s42"),
        ("C4_minus_C3", "C4_full_s42", "C3_temp_spec_spat_s42"),
        ("C4_minus_C1_matched", "C4_full_s42", "C1_param_matched_s42"),
        ("Best_minus_C1", best_c_tag, "C1_temporal_s42"),
        ("Best_minus_C1_matched", best_c_tag, "C1_param_matched_s42"),
        ("Best_qgated_minus_concat", qg_tag, best_c_tag),
    ]
    boot_rows = []
    for cmp_name, ta, tb in boot_pairs:
        diff = paired_group_bootstrap_diff(oofs[ta], oofs[tb], m6)
        diff.update({"comparison": cmp_name, "model_a": ta, "model_b": tb})
        boot_rows.append(diff)
    for ta in [best_c_tag, second_c_tag, qg_tag]:
        diff_b4 = paired_group_bootstrap_diff(oofs[ta], b4_6fold_oof, m6)
        diff_b4.update({"comparison": f"{ta}_minus_B4_6fold", "model_a": ta, "model_b": "B4_hampel_savgol_seg_6fold"})
        boot_rows.append(diff_b4)
    atomic_write_csv(pd.DataFrame(boot_rows), METRIC_DIR / "exp4b_phase2_3_paired_bootstrap.csv")

    # Phase 3 Stage B: Multi-seed (seeds 42, 43, 44) for top 2 architectures
    multiseed_rows = []
    for base_tag, arch_name in [(best_c_tag, best_arch), (second_c_tag, second_arch)]:
        multiseed_rows.append(evals[base_tag]["summary"])
        for seed in (43, 44):
            ms_tag = f"{arch_name}_ms_s{seed}"
            oof_ms, metas_ms, ev_ms = run_cv_experiment(
                run_tag=ms_tag,
                protocol="6fold",
                manifest_df=m6,
                arrays=arrays,
                device=device,
                arch=arch_name,
                stem_ch=96,
                fusion="concat",
                seed=seed,
            )
            oofs[ms_tag] = oof_ms
            evals[ms_tag] = ev_ms
            fold_metas.extend(metas_ms)
            multiseed_rows.append(ev_ms["summary"])

    ms_df = pd.DataFrame(multiseed_rows)
    atomic_write_csv(ms_df, METRIC_DIR / "exp4b_multiseed_6fold_per_seed.csv")
    ms_agg = (
        ms_df.groupby("arch", as_index=False)
        .agg(
            n_seeds=("seed", "size"),
            pooled_f1_mean=("pooled_oof_fixed6_macro_f1", "mean"),
            pooled_f1_sd=("pooled_oof_fixed6_macro_f1", "std"),
            fold_mean_f1_mean=("fold_mean_fixed6_macro_f1_separate", "mean"),
            mae_mean=("pooled_oof_mae", "mean"),
            mae_sd=("pooled_oof_mae", "std"),
            acc_mean=("pooled_oof_accuracy", "mean"),
            f1_24g_mean=("pooled_oof_24g_fixed6_f1", "mean"),
            f1_50g_mean=("pooled_oof_50g_fixed6_f1", "mean"),
            c0_rec_24g_mean=("pooled_oof_24g_class0_recall", "mean"),
            c0_rec_50g_mean=("pooled_oof_50g_class0_recall", "mean"),
        )
    )
    atomic_write_csv(ms_agg, METRIC_DIR / "exp4b_multiseed_6fold_summary.csv")

    # Select strongest overall architecture (by 3-seed mean pooled OOF macro-F1)
    top_arch = str(ms_agg.sort_values("pooled_f1_mean", ascending=False).iloc[0]["arch"])

    # Phase 3 Stage C: Historical 4-fold comparison against A2, B4, V1 CNN
    tag_4fold = f"{top_arch}_4fold_s42"
    oof_4f, metas_4f, ev_4f = run_cv_experiment(
        run_tag=tag_4fold,
        protocol="4fold",
        manifest_df=m4,
        arrays=arrays,
        device=device,
        arch=top_arch,
        stem_ch=96,
        fusion="concat",
        seed=42,
    )
    fold_metas.extend(metas_4f)

    a2_4f_oof = pd.read_csv(ext_pred_dir / "A2_full_4fold_oof_predictions.csv")
    b4_4f_oof = pd.read_csv(ext_pred_dir / "B4_hampel_savgol_seg_4fold_oof_predictions.csv")
    v1_4f_oof = load_v1_cnn_4fold_oof(m4)

    hist_rows = []
    for m_name, m_oof in [
        ("V1_cnn_cached256_4fold", v1_4f_oof),
        ("A2_full_4fold", a2_4f_oof),
        ("B4_hampel_savgol_seg_4fold", b4_4f_oof),
        (tag_4fold, oof_4f),
    ]:
        ev_h = compute_oof_summary_metrics(m_oof, m4)
        s = ev_h["summary"]
        s["model_name"] = m_name
        hist_rows.append(s)
    atomic_write_csv(pd.DataFrame(hist_rows), METRIC_DIR / "exp4b_4fold_historical_comparison.csv")

    # Detailed breakdowns (per-class, env, seen/unseen, confusion matrix)
    per_class_rows = []
    env_rows = []
    seen_rows = []
    conf_mats = {}
    all_eval_map = {**evals, "A2_full_6fold": a2_6fold_eval, "B4_hampel_savgol_seg_6fold": b4_6fold_eval, tag_4fold: ev_4f}
    for m_tag, ev in all_eval_map.items():
        conf_mats[m_tag] = ev["confusion_matrix"]
        for c_str, d in ev["per_class"].items():
            per_class_rows.append({"model_tag": m_tag, "class_id": int(c_str), **d})
        for env_name, d in ev["by_environment"].items():
            env_rows.append({"model_tag": m_tag, "environment": env_name, **d})
        for status_name, d in ev["seen_unseen"].items():
            seen_rows.append({"model_tag": m_tag, "split_status": status_name, **d})

    atomic_write_csv(pd.DataFrame(per_class_rows), METRIC_DIR / "exp4b_per_class_metrics.csv")
    atomic_write_csv(pd.DataFrame(env_rows), METRIC_DIR / "exp4b_by_environment.csv")
    atomic_write_csv(pd.DataFrame(seen_rows), METRIC_DIR / "exp4b_seen_unseen.csv")
    atomic_write_csv(pd.DataFrame(fold_metas), METRIC_DIR / "exp4b_per_fold_resources.csv")
    atomic_write_json(conf_mats, METRIC_DIR / "exp4b_confusion_matrices.json")

    plot_phase2_3_figures(stage_a_df, b4_6fold_eval, c_tags)

    cfg_out = {
        "train_cfg": TRAIN_CFG,
        "matched_stem_ch": int(matched_ch),
        "stage_a_ranked_c": ranked_c,
        "top2_multiseed_archs": [best_arch, second_arch],
        "selected_strongest_arch": top_arch,
        "strongest_s42_tag": f"{top_arch}_s42" if top_arch != "C4" else "C4_full_s42",
        "elapsed_seconds": round(time.monotonic() - t_all, 2),
    }
    # Record exact s42 tag for Phase 4 & 5 lookup
    arch_to_s42 = {evals[t]["summary"]["arch"]: t for t in c_tags}
    cfg_out["strongest_s42_tag"] = arch_to_s42[top_arch]
    cfg_out["second_s42_tag"] = arch_to_s42[second_arch]
    atomic_write_json(cfg_out, OUT_DIR / "config_phase1_to_3.json")
    print(f"[Phase 1-3 Complete] Selected strongest arch={top_arch} | elapsed={cfg_out['elapsed_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
