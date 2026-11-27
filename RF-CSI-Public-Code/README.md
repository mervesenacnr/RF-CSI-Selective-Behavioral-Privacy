# RF-CSI Selective Behavioral Privacy

Group-disjoint Wi-Fi Channel State Information (CSI) occupancy counting (0–5 people) and exploratory behavioral-privacy diagnostics on the WiMANS dataset.

> **Research Status Notice:** This repository contains **in-progress exploratory research code**. **Experiment 4B is still in progress** (Phases 1–3 complete; Phase 4 partially completed; Phase 5 privacy audit script staged and not yet executed). **Adversarial behavioral privacy has NOT been achieved or validated**, no formal privacy guarantees are claimed, and all reported figures are strictly **development-pool out-of-fold (OOF) validation results**—original held-out Fold 2 remains untouched.

---

## 1. Research Objective

1. **Occupancy-Counting Utility:** Improve group-disjoint generalization for six-class human occupancy counting (`0` through `5` users) from Wi-Fi CSI amplitude recordings, with particular attention to the 2.4 GHz generalization gap and zero-occupancy (`class 0`) recognition.
2. **Selective Behavioral Privacy (Exploratory):** Investigate neural bottleneck representations (`64-D` shared embedding `z`) that preserve occupancy-counting utility while measuring and reducing recoverable incremental information about nine multilabel human activities (`act_nothing`, `act_walk`, `act_rotation`, `act_jump`, `act_wave`, `act_lie_down`, `act_pick_up`, `act_sit_down`, `act_stand_up`) beyond disclosed occupancy count.

---

## 2. Dataset & Split Hygiene

This codebase targets the public **WiMANS** dataset (`11,286` recordings across `114` recording groups, `3` environments: `classroom`, `empty_room`, `meeting_room`, and `2` Wi-Fi bands: `2.4 GHz` and `5.0 GHz`, `9` antenna pairs $\times$ `30` subcarriers $= 270$ channels).

- **Raw data and cached tensors are NOT included** in this repository. Users must acquire WiMANS separately from its official release and place `annotation.csv` and CSI recordings under `data/wimans/`.
- **No Glasgow / secondary datasets** or precomputed `.npy`/`.pt` checkpoints are shipped.
- **Strict Split Isolation:** All development optimization scripts restrict loading exclusively to original development Folds 0 and 1 (`76` groups, `7,524` recordings, `4` zero-occupancy groups). Original Fold 2 (`38` groups) is strictly excluded from training, validation, and model selection.
- **Signal-Only Inference Inputs:** Prediction models never consume Wi-Fi band, group ID, environment label, filename, recording length, or acquisition order as input features.

---

## 3. Repository Structure

```text
src/optimization/
├── __init__.py
├── aa_features.py                  # Anti-aliased temporal resampling & zero-DC AGC feature extraction (A0, A1, A2)
├── indicon_denoising.py            # Hampel outlier filter, Savitzky-Golay smoothing & 8-segment dynamic summaries (B4)
├── metrics_canonical.py            # Canonical fixed-6-class macro-F1 and present-class macro-F1 utilities
├── run_exp1_aa_ablation.py         # Experiment 1: Anti-aliased resampling & signal-only A2 ablation
├── run_exp2_grouped_cv.py          # Experiment 2: Locked 4-fold domain-aware grouped CV & V1 CNN baseline
├── exp3a_diagnostics_and_ablation.py  # Experiment 3A: Acquisition diagnostics & A2 feature-family ablations
├── run_exp3b_indicon_ablation.py   # Experiment 3B: Hampel, Savitzky-Golay & temporal segmentation ablation (B1-B4)
├── run_train_size_audit.py         # Training-group scaling audit (19 / 38 / 57 groups) & split design verification
├── run_exp4a_extended_scaling.py   # Experiment 4A-Extended: K = 4, 6, 10, 19 grouped CV design & evaluation
├── run_exp4a_final_k_sweep.py      # Experiment 4A-Final: Unified K = 4..10 grouped CV sweep with group bootstrap CIs
├── exp4b_data.py                   # Experiment 4B: Phase 1 audit, float16 cache builder, GPU batch augmentations & OOF metrics
├── exp4b_models.py                 # Experiment 4B: Progressive C1-C4 encoders, parameter-matched control, quality gating & GRL
├── run_exp4b_phase1_to_3.py        # Experiment 4B Phases 1-3: C1-C4 progressive study, multi-seed CV & 4-fold comparator
├── run_exp4b_phase4_24g.py         # Experiment 4B Phase 4: One-factor-at-a-time 2.4 GHz & Class-0 ablations (partial run)
└── run_exp4b_phase5_privacy.py     # Experiment 4B Phase 5: Branch/z multilabel activity attackers & GRL pilot (pending run)
```

---

## 4. Methodology & Current Development Findings

> All numbers below are **development-pool out-of-fold (OOF)** validation results on the `7,524`-recording (`76`-group) Fold 0+1 pool. Primary metric: **pooled OOF fixed-6-class macro-F1** (fold means are tracked separately).

### Completed Baseline & Feature-Engineering Experiments

- **Experiments 1–3B (`ExtraTrees` on `76` groups):**
  - Anti-aliased resampling (`A1`), zero-DC per-frame AGC dynamic/spectral/spatial-coherence features (`A2`), and Hampel + Savitzky-Golay + temporal segmentation (`B4`) substantially outperformed cached un-antialiased `256`-step baselines and the earlier `V1` CNN baseline (`0.3455` 4-fold pooled OOF macro-F1).
  - Locked **4-fold** OOF macro-F1: `A2 = 0.4729` (fold mean `0.4308`, MAE `0.8113`), `B4 = 0.4754` (fold mean `0.4363`, MAE `0.7978`).
- **Experiment 4A (`K = 4..10` Group-Disjoint CV Sweep):**
  - `B4` pooled OOF macro-F1 across `K = 4, 6, 7, 10`: `0.4754` (`K=4`), `0.4961` (`K=6`, MAE `0.7531`), `0.5091` (`K=7`, MAE `0.7729`), `0.4901` (`K=10`).
  - Paired group-cluster bootstrap `95%` CIs between `K=7` and `K=6` crossed zero, and `2.4 GHz` Class-0 recall remained near zero (`0.000`–`0.045`).
  - **Protocol Lock for Neural Study:** To prevent `K`-selection bias, **6-fold** grouped CV (`63.33` mean train / `12.67` val groups) was fixed *a priori* as the primary neural development protocol after reviewing the ExtraTrees sweep, with **4-fold** retained strictly as the historical comparator.

### Experiment 4B — Progressive Multi-Branch Neural CSI Encoder (**In Progress**)

Every configuration outputs a `64-D` shared embedding `z` and six occupancy logits from anti-aliased, zero-DC AGC CSI tensors (`raw`, `Hampel+SavGol denoised`, and temporal first differences) plus signal-only normalization and group-safe GPU augmentations (`fp32` training on GTX 1650 Ti 4 GB; `fp16` cuDNN dilated Conv1d exhibited NaNs in hardware smoke checks):

- **Phases 1–3 (Completed on 6-fold seed 42, `n=7,524`):**
  - `C1` (Temporal TCN with factorized spatial-freq stem, `314,711` params): pooled F1 = `0.5024`, MAE = `0.8647`, 2.4 GHz F1 = `0.3843` (`C0 recall = 0.0000`).
  - `C2` (`C1` + normalized-frequency/coherence spectral branch, `445,719` params): pooled F1 = `0.5173`, MAE = `0.8033`, 2.4 GHz F1 = `0.3968` (`C0 recall = 0.0000`).
  - `C3` (`C2` + explicit `9x30` spatial-subcarrier branch, `499,063` params): pooled F1 = `0.5101`, MAE = `0.8254`, 2.4 GHz F1 = `0.4263` (`C0 recall = 0.1465`).
  - `C4` (`C3` + short/medium/long-range multiscale temporal branch, `583,511` params): pooled F1 = `0.5197`, MAE = `0.8579`, 2.4 GHz F1 = `0.4862` (`C0 recall = 0.4040`).
  - `C1_param_matched` (widened `C1` at `585,911` params, `+0.41%` vs `C4`): pooled F1 = `0.4979`, MAE = `0.8934`, 2.4 GHz F1 = `0.3829` (`C0 recall = 0.0000`).
  - `C4` with quality-aware branch gating (`C4_qgated`, `601,883` params): pooled F1 = `0.5244`, MAE = `0.7831`, 2.4 GHz F1 = `0.4664` (`C0 recall = 0.3081`).
  - **3-Seed 6-Fold Averages (seeds `42, 43, 44`):** `C4` = `0.5187 ± 0.0139` vs `C2` = `0.5074 ± 0.0087`.
  - **4-Fold Historical Comparison (`C4_4fold_s42`):** pooled F1 = `0.5009` (MAE `0.8810`) vs `B4` (`0.4754`), `A2` (`0.4729`), and `V1` CNN (`0.3455`).
- **Phase 4 (`run_exp4b_phase4_24g.py`, Partially Completed):**
  - Only the first single-factor ablation (`P4_C4_hier_s42`, hierarchical zero-vs-occupied head) completed before interruption (`0.5001` pooled F1, `2.4 GHz C0 recall = 0.0000`); remaining Phase 4 ablations (`P4_ordinal_aux`, `P4_noisy24g_aug`, `P4_domain_coral`) are pending completion.
- **Phase 5 (`run_exp4b_phase5_privacy.py`, Not Yet Executed):**
  - Independent frozen-branch / fused-`z` multilabel activity attacker evaluations (macro-AUPRC, per-activity AP, calibrated macro-F1 conditioned on true and predicted count) and the `lambda=0` vs `lambda_max=0.1` progressive-GRL pilot are implemented but **have not yet been run**.

---

## 5. Limitations & Scientific Disclaimers

1. **Privacy Is Not Yet Demonstrated:** Do **not** interpret any model or GRL module in this codebase as providing achieved or certified behavioral privacy. Independent attacker evaluations in Experiment 4B Phase 5 remain to be executed, and prior baseline/GRL runs are diagnostic only without formal privacy guarantees.
2. **Severe Zero-Occupancy Sample Scarcity:** Only **4** zero-occupancy (`class 0`) recording groups exist across the entire 76-group development pool, causing high variance and wide group-cluster bootstrap confidence intervals for Class-0 recall (especially at 2.4 GHz).
3. **Exploratory Neural Hyperparameters & Split Selection:** The 6-fold protocol was fixed after reviewing prior ExtraTrees $K$-sweep results, and `C4` improvements (`~0.52` pooled OOF F1) remain exploratory development-pool metrics that have not been evaluated on held-out Fold 2.
4. **Statistical Uncertainty:** Single-seed differences between `C1..C4` and `B4` still exhibit overlapping group-cluster bootstrap confidence intervals.

---

## 6. Reproducibility Setup

1. Create a Python `>=3.11` virtual environment and install dependencies:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # or .venv\Scripts\activate on Windows
   pip install -r requirements.txt
   ```
2. Place the externally obtained WiMANS dataset under `data/wimans/` (including `annotation.csv` and raw CSI files) and ensure intermediate preflight/feature pipelines have been generated according to script path constants.
3. Run the optimization scripts in stage order from the repository root (`PYTHONPATH=src`):
   ```bash
   python src/optimization/run_exp1_aa_ablation.py
   python src/optimization/run_exp2_grouped_cv.py
   python src/optimization/exp3a_diagnostics_and_ablation.py
   python src/optimization/run_exp3b_indicon_ablation.py
   python src/optimization/run_train_size_audit.py
   python src/optimization/run_exp4a_extended_scaling.py
   python src/optimization/run_exp4a_final_k_sweep.py
   python src/optimization/run_exp4b_phase1_to_3.py
   python src/optimization/run_exp4b_phase4_24g.py
   python src/optimization/run_exp4b_phase5_privacy.py
   ```
