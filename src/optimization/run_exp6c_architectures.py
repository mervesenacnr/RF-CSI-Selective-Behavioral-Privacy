"""Phase 6C: Capacity-Controlled C4-Wide, C5 (Lagged Coherence), C6 (Subcarrier Distribution),
and C4-No-Spectral Leave-One-Branch-Out Evaluation on Locked 6-Fold CV.

Strictly additive: preserves all Phase 1-5 artifacts untouched. Original Fold 2 excluded.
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
from sklearn.metrics import mean_absolute_error

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from optimization.exp4b_data import (  # noqa: E402
    ACTIVITY_COLS,
    OUT_DIR as P5_DIR,
    atomic_write_csv,
    atomic_write_json,
    compute_oof_summary_metrics,
    fit_fold_scalers,
    get_memory_mb,
    gpu_normalize_and_augment,
    load_cached_arrays,
    load_locked_manifest,
    paired_group_bootstrap_diff,
    scalers_to_gpu,
)
from optimization.exp4b_models import count_parameters, progressive_grl_lambda  # noqa: E402
from optimization.exp6_metrics import (  # noqa: E402
    ATK_SEEDS,
    EXP6_BOOT_REPS,
    EXP6_DIR,
    EXP6_EMB_DIR,
    EXP6_FIG_DIR,
    EXP6_HIST_DIR,
    EXP6_METRIC_DIR,
    EXP6_MODEL_DIR,
    EXP6_PRED_DIR,
    compute_multilabel_metrics_and_boot1000,
    exact_binary_ap_fast,
    precompute_ref_boot_arrays,
    run_6fold_attacker_eval,
)
from optimization.run_exp6a_audit_and_strong_attackers import load_or_extract_bundle  # noqa: E402
from optimization.exp6_models import (  # noqa: E402
    MultiBranchExp6Net,
    MultiRestartAdvWrapper,
    resolve_c4_wide_config,
)
from optimization.metrics_canonical import ALL_OCCUPANCY_CLASSES, fixed6_macro_f1, present_class_macro_f1  # noqa: E402
from optimization.run_exp4b_phase1_to_3 import TRAIN_CFG, compute_class_weights, set_all_seeds  # noqa: E402


def train_and_eval_exp6_fold(
    run_tag: str,
    fold_k: int,
    m6: pd.DataFrame,
    arrays: dict,
    device: torch.device,
    arch: str,
    stem_ch: int = 96,
    spec_hidden: int = 128,
    fusion: str = "concat",
    train_mask_p: float = 0.0,
    branch_sel_vib: bool = False,
    vib_beta: float = 0.0,
    multi_adv_lam_max: float = 0.0,
    adv_restart_every: int = 5,
    seed: int = 42,
    eval_mask_p_val: float = 0.0,
    force_retrain: bool = False,
) -> Tuple[pd.DataFrame, dict]:
    """Train and checkpoint one fold of a Phase 6 model cleanly with resume support."""
    ckpt_path = EXP6_MODEL_DIR / f"{run_tag}_fold{fold_k}_best.pt"
    val_pred_path = EXP6_PRED_DIR / f"{run_tag}_fold{fold_k}_val.csv"
    hist_path = EXP6_HIST_DIR / f"{run_tag}_fold{fold_k}_history.csv"
    meta_path = EXP6_HIST_DIR / f"{run_tag}_fold{fold_k}_meta.json"

    if (
        not force_retrain
        and ckpt_path.exists()
        and val_pred_path.exists()
        and hist_path.exists()
        and meta_path.exists()
    ):
        return pd.read_csv(val_pred_path), json.loads(meta_path.read_text(encoding="utf-8"))

    set_all_seeds(seed + fold_k * 100)
    cv_fold = m6["cv_fold"].to_numpy(dtype=np.int64)
    tr_idx = np.flatnonzero(cv_fold != fold_k)
    va_idx = np.flatnonzero(cv_fold == fold_k)
    assert set(m6.iloc[tr_idx]["group_id"]).isdisjoint(set(m6.iloc[va_idx]["group_id"]))

    y_all = m6["number_of_users"].to_numpy(dtype=np.int64).copy()
    a_all = m6[ACTIVITY_COLS].to_numpy(dtype=np.float32).copy()
    g_all = m6["group_id"].to_numpy(dtype=np.int64).copy()

    scalers = fit_fold_scalers(arrays, tr_idx)
    sc_gpu = scalers_to_gpu(scalers, device)

    bsz_cfg = TRAIN_CFG["batch_size"]
    tr_idx_t = torch.from_numpy(tr_idx)
    va_idx_t = torch.from_numpy(va_idx)
    y_all_t = torch.from_numpy(y_all)
    a_all_t = torch.from_numpy(a_all)
    raw_cpu = arrays["xc_raw_t"]
    den_cpu = arrays["xc_den_t"]
    spec_cpu = arrays["spec_t"]
    qual_cpu = arrays["qual_t"]

    va_batches = [
        (raw_cpu[va_idx_t[s : s + bsz_cfg]], den_cpu[va_idx_t[s : s + bsz_cfg]], spec_cpu[va_idx_t[s : s + bsz_cfg]], qual_cpu[va_idx_t[s : s + bsz_cfg]], y_all_t[va_idx_t[s : s + bsz_cfg]])
        for s in range(0, len(va_idx_t), bsz_cfg)
    ]

    gen = torch.Generator().manual_seed(seed + fold_k * 100)
    n_tr_batches = max(1, (len(tr_idx_t) + bsz_cfg - 1) // bsz_cfg)

    base_model = MultiBranchExp6Net(
        arch=arch,
        stem_ch=stem_ch,
        spec_hidden=spec_hidden,
        emb_dim=64,
        fusion=fusion,
        train_mask_p=train_mask_p,
        branch_sel_vib=branch_sel_vib,
        vib_beta=vib_beta,
    )
    use_madv = multi_adv_lam_max > 0.0
    model: nn.Module = MultiRestartAdvWrapper(base_model, n_adv_heads=3) if use_madv else base_model
    model = model.to(device)
    n_params = count_parameters(base_model)
    class_weights = compute_class_weights(y_all[tr_idx], device)

    if use_madv:
        opt_enc = torch.optim.AdamW(base_model.parameters(), lr=TRAIN_CFG["lr"], weight_decay=TRAIN_CFG["weight_decay"])
        opt_adv = torch.optim.AdamW(model.adv_heads.parameters(), lr=TRAIN_CFG["lr"], weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt_enc, T_max=TRAIN_CFG["max_epochs"], eta_min=TRAIN_CFG["min_lr"])
    else:
        opt_enc = torch.optim.AdamW(model.parameters(), lr=TRAIN_CFG["lr"], weight_decay=TRAIN_CFG["weight_decay"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt_enc, T_max=TRAIN_CFG["max_epochs"], eta_min=TRAIN_CFG["min_lr"])

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    best_score = (-1.0, 999.0)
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
        if use_madv and epoch > 1 and ((epoch - 1) % adv_restart_every == 0):
            # Periodic adversary restart on one cycling head every N epochs
            head_to_reset = ((epoch - 1) // adv_restart_every) % model.n_adv_heads
            model.reset_adversary(head_to_reset, device)
            opt_adv = torch.optim.AdamW(model.adv_heads.parameters(), lr=TRAIN_CFG["lr"], weight_decay=1e-2)

        model.train()
        tr_loss_sum = 0.0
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
                aug_mode="standard",
            )
            yy = y_all_t[b_idx].to(device, non_blocking=True)
            ya = a_all_t[b_idx].to(device, non_blocking=True)

            if use_madv:
                lam = progressive_grl_lambda(global_step / max(1, total_steps), lam_max=multi_adv_lam_max)
                out = model(raw_x, den_x, spec_v, qual_v, yy, lam)
            else:
                out = model(raw_x, den_x, spec_v, qual_v)

            occ_loss = F.cross_entropy(out["logits"], yy, weight=class_weights, label_smoothing=TRAIN_CFG["label_smoothing"])
            kl_w = vib_beta if vib_beta > 0.0 else (0.02 if branch_sel_vib else 0.0)
            loss = occ_loss + kl_w * out["kl_loss"]

            if use_madv:
                active = yy > 0
                if bool(active.any()):
                    adv_losses = [F.binary_cross_entropy_with_logits(lg[active], ya[active]) for lg in out["adv_logits_list"]]
                    adv_loss = sum(adv_losses) / float(len(adv_losses))
                else:
                    adv_loss = loss.new_zeros(())
                tot_loss = loss + adv_loss
                opt_enc.zero_grad(set_to_none=True)
                opt_adv.zero_grad(set_to_none=True)
                tot_loss.backward()
                torch.nn.utils.clip_grad_norm_(base_model.parameters(), TRAIN_CFG["grad_clip"])
                opt_enc.step()
                opt_adv.step()
                step_loss = float(tot_loss.item())
            else:
                opt_enc.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), TRAIN_CFG["grad_clip"])
                opt_enc.step()
                step_loss = float(loss.item())

            bsz = int(yy.shape[0])
            tr_loss_sum += step_loss * bsz
            tr_n += bsz
            global_step += 1

        sched.step()

        model.eval()
        va_loss_sum = 0.0
        va_n = 0
        prob_parts, pred_parts, truth_parts = [], [], []
        with torch.inference_mode():
            for r_b, d_b, sp_b, q_b, y_b in va_batches:
                raw_x, den_x, spec_v, qual_v = gpu_normalize_and_augment(
                    r_b.to(device, non_blocking=True), d_b.to(device, non_blocking=True),
                    sp_b.to(device, non_blocking=True), q_b.to(device, non_blocking=True),
                    sc_gpu=sc_gpu, aug_mode="none",
                )
                yy = y_b.to(device, non_blocking=True)
                out = base_model(raw_x, den_x, spec_v, qual_v, deterministic_vib=True, eval_mask_p=eval_mask_p_val)
                vloss = F.cross_entropy(out["logits"], yy, weight=class_weights, label_smoothing=TRAIN_CFG["label_smoothing"])
                probs = F.softmax(out["logits"], dim=-1)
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
                "train_loss": tr_loss_sum / max(1, tr_n),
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
    assert best_state is not None and best_probs is not None and best_preds is not None

    base_model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    base_model.eval()
    infer_times = []
    infer_samples = 0
    with torch.inference_mode():
        for b_idx, (r_b, d_b, sp_b, q_b, _) in enumerate(va_batches):
            raw_x, den_x, spec_v, qual_v = gpu_normalize_and_augment(
                r_b.to(device, non_blocking=True), d_b.to(device, non_blocking=True),
                sp_b.to(device, non_blocking=True), q_b.to(device, non_blocking=True),
                sc_gpu=sc_gpu, aug_mode="none",
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            ti0 = time.perf_counter()
            _ = base_model(raw_x, den_x, spec_v, qual_v, deterministic_vib=True, eval_mask_p=0.0)
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt_i = time.perf_counter() - ti0
            if b_idx > 0:
                infer_times.append(dt_i)
                infer_samples += int(raw_x.shape[0])

    infer_per_sample_ms = 1000.0 * float(np.sum(infer_times)) / max(1, infer_samples)

    EXP6_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "run_tag": run_tag,
            "fold_k": fold_k,
            "arch": arch,
            "stem_ch": stem_ch,
            "spec_hidden": spec_hidden,
            "fusion": fusion,
            "train_mask_p": train_mask_p,
            "branch_sel_vib": branch_sel_vib,
            "vib_beta": vib_beta,
            "multi_adv_lam_max": multi_adv_lam_max,
            "seed": seed,
            "best_epoch": best_epoch,
            "n_params": n_params,
            "state_dict": best_state,
            "scalers": scalers,
        },
        ckpt_path,
    )

    ebc_all = list(zip(m6["environment"], m6["wifi_band"], m6["number_of_users"]))
    tr_ebc = {ebc_all[i] for i in tr_idx}
    unseen_flags = [ebc_all[i] not in tr_ebc for i in va_idx]
    val_df = pd.DataFrame(
        {
            "label": m6.iloc[va_idx]["label"].astype(str).to_numpy(),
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
        "spec_hidden": int(spec_hidden),
        "fusion": fusion,
        "seed": int(seed),
        "n_params": int(n_params),
        "best_epoch": int(best_epoch),
        "epochs_ran": int(len(hist_rows)),
        "epoch_time_s_mean": round(float(np.mean(epoch_times)), 3),
        "fit_seconds": round(fit_seconds, 2),
        "peak_vram_mib": round(peak_vram_mib, 2),
        "infer_per_sample_ms": round(infer_per_sample_ms, 4),
        "cpu_rss_mib": round(rss_cur, 1),
        "cpu_peak_rss_mib": round(rss_peak, 1),
        "best_val_fixed6_macro_f1": fixed6_macro_f1(y_all[va_idx], best_preds),
        "best_val_mae": float(mean_absolute_error(y_all[va_idx], best_preds)),
    }
    atomic_write_csv(pd.DataFrame(hist_rows), hist_path)
    atomic_write_csv(val_df, val_pred_path)
    atomic_write_json(meta, meta_path)
    print(
        f"[{run_tag} f={fold_k}] ep={best_epoch:02d}/{len(hist_rows):02d} | "
        f"pres_F1={va_pres_f1:.4f} fix6_F1={meta['best_val_fixed6_macro_f1']:.4f} MAE={meta['best_val_mae']:.4f} "
        f"| {fit_seconds:.1f}s | VRAM={peak_vram_mib:.0f}MiB",
        flush=True,
    )
    return val_df, meta


def run_exp6_cv(
    run_tag: str,
    m6: pd.DataFrame,
    arrays: dict,
    device: torch.device,
    **kwargs,
) -> Tuple[pd.DataFrame, List[dict], dict]:
    val_parts, metas = [], []
    for k in range(6):
        vdf, meta = train_and_eval_exp6_fold(run_tag=run_tag, fold_k=k, m6=m6, arrays=arrays, device=device, **kwargs)
        val_parts.append(vdf)
        metas.append(meta)
    oof = pd.concat(val_parts, ignore_index=True).set_index("label").loc[m6["label"].astype(str)].reset_index()
    assert len(oof) == 7524 and oof["label"].is_unique
    atomic_write_csv(oof, EXP6_PRED_DIR / f"{run_tag}_6fold_oof_predictions.csv")
    ev = compute_oof_summary_metrics(oof, m6)
    s = ev["summary"]
    s.update(
        {
            "run_tag": run_tag,
            "arch": kwargs.get("arch"),
            "seed": kwargs.get("seed", 42),
            "n_params": int(metas[0]["n_params"]),
            "total_fit_seconds": round(float(sum(m["fit_seconds"] for m in metas)), 2),
            "max_peak_vram_mib": round(float(max(m["peak_vram_mib"] for m in metas)), 2),
            "mean_infer_per_sample_ms": round(float(np.mean([m["infer_per_sample_ms"] for m in metas])), 4),
        }
    )
    print(
        f"==> [{run_tag}] F1={s['pooled_oof_fixed6_macro_f1']:.4f} (CI {s['group_boot_f1_ci95_low']:.4f}-{s['group_boot_f1_ci95_high']:.4f}) "
        f"| fold={s['fold_mean_fixed6_macro_f1_separate']:.4f} | MAE={s['pooled_oof_mae']:.4f} "
        f"| 2.4G={s['pooled_oof_24g_fixed6_f1']:.4f} (C0={s['pooled_oof_24g_class0_recall']:.4f}) | {s['total_fit_seconds']:.1f}s",
        flush=True,
    )
    return oof, metas, ev


def extract_exp6_fold_bundles(
    run_tag: str,
    m6: pd.DataFrame,
    arrays: dict,
    device: torch.device,
    deterministic_vib: bool = True,
    eval_mask_p: float = 0.0,
    include_branches: bool = False,
    save_suffix: str = "",
) -> dict:
    """Extract aligned fold_bundles[k]=encoder_k(X_all) AND lightweight OOF npz from frozen Phase 6 checkpoints."""
    EXP6_EMB_DIR.mkdir(parents=True, exist_ok=True)
    n = len(m6)
    cv_fold = m6["cv_fold"].to_numpy(dtype=np.int64)
    z_oof = np.zeros((n, 64), dtype=np.float32)
    zmu_oof = np.zeros((n, 64), dtype=np.float32)
    probs_oof = np.zeros((n, 6), dtype=np.float32)
    branches_oof: Dict[str, np.ndarray] = {}
    fold_bundles: Dict[int, dict] = {}

    for k in range(6):
        ckpt = torch.load(EXP6_MODEL_DIR / f"{run_tag}_fold{k}_best.pt", map_location="cpu", weights_only=False)
        model = MultiBranchExp6Net(
            arch=ckpt["arch"],
            stem_ch=ckpt["stem_ch"],
            spec_hidden=ckpt["spec_hidden"],
            emb_dim=64,
            fusion=ckpt["fusion"],
            train_mask_p=ckpt["train_mask_p"],
            branch_sel_vib=ckpt["branch_sel_vib"],
            vib_beta=ckpt["vib_beta"],
        ).to(device)
        model.load_state_dict({kk: vv.to(device) for kk, vv in ckpt["state_dict"].items()})
        model.eval()
        sc = ckpt["scalers"]

        z_all = np.zeros((n, 64), dtype=np.float32)
        zmu_all = np.zeros((n, 64), dtype=np.float32)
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
                    deterministic_vib=deterministic_vib,
                    eval_mask_p=eval_mask_p,
                )
                z_all[s:e] = out["z"].cpu().numpy()
                zmu_all[s:e] = out["z_mu"].cpu().numpy()
                p_all[s:e] = F.softmax(out["logits"], dim=-1).cpu().numpy()
                if include_branches:
                    for b_name, bt in out["branches"].items():
                        if b_name not in b_all:
                            b_all[b_name] = np.zeros((n, bt.shape[1]), dtype=np.float32)
                        b_all[b_name][s:e] = bt.cpu().numpy()

        va_mask = cv_fold == k
        z_oof[va_mask] = z_all[va_mask]
        zmu_oof[va_mask] = zmu_all[va_mask]
        probs_oof[va_mask] = p_all[va_mask]
        if include_branches:
            for b_name, arr in b_all.items():
                if b_name not in branches_oof:
                    branches_oof[b_name] = np.zeros((n, arr.shape[1]), dtype=np.float32)
                branches_oof[b_name][va_mask] = arr[va_mask]

        bundle_k = {"z": z_all, "z_mu": zmu_all, "probs": p_all}
        if include_branches:
            bundle_k["branches"] = b_all
        fold_bundles[k] = bundle_k

    npz_path = EXP6_EMB_DIR / f"{run_tag}{save_suffix}_6fold_embeddings.npz"
    save_kw = {
        "z_oof": z_oof,
        "zmu_oof": zmu_oof,
        "probs_oof": probs_oof,
        "true_count": m6["number_of_users"].to_numpy(dtype=np.int64),
        "cv_fold": cv_fold,
        "group_id": m6["group_id"].to_numpy(dtype=np.int64),
    }
    if include_branches:
        save_kw.update({f"branch_oof_{k}": v for k, v in branches_oof.items()})
    np.savez_compressed(npz_path, **save_kw)
    return {
        "fold_bundles": fold_bundles,
        "z_oof": z_oof,
        "zmu_oof": zmu_oof,
        "probs_oof": probs_oof,
        "branches_oof": branches_oof,
    }


def extract_exp6_frozen_embeddings(
    run_tag: str,
    m6: pd.DataFrame,
    arrays: dict,
    device: torch.device,
    deterministic_vib: bool = True,
    eval_mask_p: float = 0.0,
    save_suffix: str = "",
) -> dict:
    """Compatibility wrapper returning lightweight OOF dict + fold_bundles."""
    return extract_exp6_fold_bundles(
        run_tag=run_tag,
        m6=m6,
        arrays=arrays,
        device=device,
        deterministic_vib=deterministic_vib,
        eval_mask_p=eval_mask_p,
        include_branches=True,
        save_suffix=save_suffix,
    )


def main() -> None:
    t0 = time.monotonic()
    for d in (EXP6_DIR, EXP6_MODEL_DIR, EXP6_HIST_DIR, EXP6_PRED_DIR, EXP6_METRIC_DIR, EXP6_FIG_DIR, EXP6_EMB_DIR):
        d.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m6 = load_locked_manifest("6fold")
    arrays = load_cached_arrays()
    sch_wide, sph_wide = resolve_c4_wide_config("C6")
    print(f"[Phase 6C] Resolved C4_wide: stem_ch={sch_wide}, spec_hidden={sph_wide}", flush=True)

    # Load Phase 5 C4_full_s42 and C4_qgated_s42 references
    p5_stage = pd.read_csv(P5_DIR / "metrics" / "exp4b_phase2_3_6fold_stage_a.csv")
    c4_oof = pd.read_csv(P5_DIR / "predictions" / "C4_full_s42_6fold_oof_predictions.csv").set_index("label").loc[m6["label"].astype(str)].reset_index()
    qg_oof = pd.read_csv(P5_DIR / "predictions" / "C4_qgated_s42_6fold_oof_predictions.csv").set_index("label").loc[m6["label"].astype(str)].reset_index()

    specs = [
        ("C4_wide_s42", dict(arch="C4_wide", stem_ch=sch_wide, spec_hidden=sph_wide, fusion="concat", seed=42)),
        ("C5_lagged_s42", dict(arch="C5", stem_ch=96, spec_hidden=128, fusion="concat", seed=42)),
        ("C6_full6b_s42", dict(arch="C6", stem_ch=96, spec_hidden=128, fusion="concat", seed=42)),
        ("C4_no_spec_s42", dict(arch="C4_no_spec", stem_ch=96, spec_hidden=128, fusion="concat", seed=42)),
    ]

    arch_rows = []
    for ref_tag in ("C4_full_s42", "C4_qgated_s42"):
        r = p5_stage.loc[p5_stage["run_tag"] == ref_tag].iloc[0].to_dict()
        r.update({"delta_f1_vs_C4": 0.0 if ref_tag == "C4_full_s42" else float(r["pooled_oof_fixed6_macro_f1"] - p5_stage.loc[p5_stage["run_tag"] == "C4_full_s42", "pooled_oof_fixed6_macro_f1"].iloc[0]), "ci95_vs_C4_low": 0.0, "ci95_vs_C4_high": 0.0, "delta_f1_vs_qgated": 0.0, "ci95_vs_qgated_low": 0.0, "ci95_vs_qgated_high": 0.0})
        arch_rows.append(r)

    oofs = {"C4_full_s42": c4_oof, "C4_qgated_s42": qg_oof}
    for run_tag, kw in specs:
        oof, _, ev = run_exp6_cv(run_tag, m6, arrays, device, **kw)
        oofs[run_tag] = oof
        s = ev["summary"]
        dc4 = paired_group_bootstrap_diff(oof, c4_oof, m6)
        dqg = paired_group_bootstrap_diff(oof, qg_oof, m6)
        s.update(
            {
                "delta_f1_vs_C4": dc4["delta_pooled_f1"],
                "ci95_vs_C4_low": dc4["f1_ci95_low"],
                "ci95_vs_C4_high": dc4["f1_ci95_high"],
                "delta_f1_vs_qgated": dqg["delta_pooled_f1"],
                "ci95_vs_qgated_low": dqg["f1_ci95_low"],
                "ci95_vs_qgated_high": dqg["f1_ci95_high"],
            }
        )
        arch_rows.append(s)

    arch_df = pd.DataFrame(arch_rows)
    atomic_write_csv(arch_df, EXP6_METRIC_DIR / "phase6_architecture_comparison.csv")

    # Audit independent activity leakage of fused z and every individual branch using aligned fold_bundles[k]
    print("[Phase 6C] Auditing activity leakage across C4_full, C4_wide, C5, C6, C4_no_spec & branches (same_encoder_in_fold)...", flush=True)
    y_count = m6["number_of_users"].to_numpy(dtype=np.int64)
    y_occ_true = m6[ACTIVITY_COLS].to_numpy(dtype=np.int64)[y_count > 0]
    g_occ = m6["group_id"].to_numpy(dtype=np.int64)[y_count > 0]
    true_cnt_oh = np.zeros((len(m6), 5), dtype=np.float32)
    occ_idx = np.flatnonzero(y_count > 0)
    true_cnt_oh[occ_idx, y_count[occ_idx] - 1] = 1.0

    atk_types = ("linear", "res_mlp_strong")
    ref_true = run_6fold_attacker_eval(m6, lambda k: (true_cnt_oh, 5), atk_types, ATK_SEEDS, device)
    ref_true_boot = {k: precompute_ref_boot_arrays(v, y_occ_true, g_occ, EXP6_BOOT_REPS) for k, v in ref_true.items()}
    tc_floor_val = float(np.mean([exact_binary_ap_fast(y_occ_true[:, j], ref_true[("res_mlp_strong", ATK_SEEDS[0])][0][:, j]) for j in range(9)]))
    branch_rows = []

    for model_tag in ["C4_full_s42", "C4_wide_s42", "C5_lagged_s42", "C6_full6b_s42", "C4_no_spec_s42"]:
        if model_tag == "C4_full_s42":
            _, fb = load_or_extract_bundle("C4_full_s42", m6, arrays, device, include_branches=True)
        else:
            fb = extract_exp6_fold_bundles(model_tag, m6, arrays, device, include_branches=True)["fold_bundles"]

        b_names = sorted(fb[0]["branches"].keys())
        rep_items = [("z", lambda k, _fb=fb: _fb[k]["z"])] + [
            (f"branch_{bn}", lambda k, _fb=fb, _bn=bn: _fb[k]["branches"][_bn]) for bn in b_names
        ]
        for rep_name, rep_fn in rep_items:
            for fs_name, get_xy in [
                (f"{rep_name}_only", lambda k, _fn=rep_fn: (_fn(k), 0)),
                (f"true_count_plus_{rep_name}", lambda k, _fn=rep_fn: (np.concatenate([true_cnt_oh, _fn(k)], axis=1), 5)),
            ]:
                rmap = run_6fold_attacker_eval(m6, get_xy, atk_types, ATK_SEEDS, device)
                for atype in atk_types:
                    best_seed = max(ATK_SEEDS, key=lambda sd: float(compute_multilabel_metrics_and_boot1000(y_occ_true, *rmap[(atype, sd)], g_occ, boot_reps=10)["macro_auprc"]))
                    probs, preds = rmap[(atype, best_seed)]
                    m = compute_multilabel_metrics_and_boot1000(
                        y_occ_true, probs, preds, g_occ,
                        ref_true_res=ref_true[(atype, best_seed)],
                        boot_reps=EXP6_BOOT_REPS,
                        precomp_ref_true_boot=ref_true_boot[(atype, best_seed)],
                    )
                    aps = m.pop("aps"); m.pop("cal_f1s")
                    branch_rows.append(
                        {
                            "model_tag": model_tag,
                            "threat_model": "same_encoder_in_fold",
                            "representation": rep_name,
                            "feature_set": fs_name,
                            "attacker_type": atype,
                            "strongest_seed": int(best_seed),
                            **m,
                            "ap_nothing": aps[0],
                            "ap_walk": aps[1],
                            "ap_jump": aps[3],
                        }
                    )
                strong_res = [r for r in branch_rows if r["model_tag"] == model_tag and r["feature_set"] == fs_name and r["attacker_type"] == "res_mlp_strong"][0]
                print(
                    f"  [{model_tag:15s} | {fs_name:24s}] ResMLP AP={strong_res['macro_auprc']:.4f} (d_true={strong_res['delta_macro_auprc_vs_true_count']:+.4f})",
                    flush=True,
                )
        del fb

    br_df = pd.DataFrame(branch_rows)
    atomic_write_csv(br_df, EXP6_METRIC_DIR / "phase6_branch_utility_leakage.csv")

    # Figure 6C
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))
    labels = arch_df["run_tag"].tolist()
    x = np.arange(len(labels))
    f1s = arch_df["pooled_oof_fixed6_macro_f1"].tolist()
    lo = arch_df["group_boot_f1_ci95_low"].tolist()
    hi = arch_df["group_boot_f1_ci95_high"].tolist()
    axes[0].bar(x, f1s, yerr=[np.array(f1s) - np.array(lo), np.array(hi) - np.array(f1s)], capsize=4, color="#4c72b0", edgecolor="black")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=25, ha="right", fontsize=8.5)
    axes[0].set_ylabel("Pooled 6-Fold Occupancy Macro-F1")
    axes[0].set_title("Phase 6C Capacity-Controlled Architecture Expansion")
    axes[0].grid(axis="y", alpha=0.3)

    sub_z = br_df.loc[(br_df["representation"] == "z") & (br_df["feature_set"] == "true_count_plus_z") & (br_df["attacker_type"] == "res_mlp_strong")]
    z_tags = sub_z["model_tag"].tolist()
    xz = np.arange(len(z_tags))
    axes[1].bar(xz, sub_z["macro_auprc"], color="#c44e52", edgecolor="black")
    axes[1].axhline(tc_floor_val, color="black", linestyle="--", label=f"True-Count Floor ({tc_floor_val:.4f})")
    axes[1].set_xticks(xz)
    axes[1].set_xticklabels(z_tags, rotation=25, ha="right", fontsize=8.5)
    axes[1].set_ylabel("ResMLP Strong Macro-AUPRC (true_count + z)")
    axes[1].set_title("Independent Activity Leakage Across Expanded Models")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(EXP6_FIG_DIR / "phase6c_architecture_and_branches.png", dpi=180)
    plt.close(fig)

    atomic_write_json({"elapsed_seconds": round(time.monotonic() - t0, 2), "c4_wide_params": [sch_wide, sph_wide]}, EXP6_DIR / "config_phase6c.json")
    print(f"[Phase 6C Complete] elapsed={time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
