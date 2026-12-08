# RF-CSI Selective Behavioral Privacy

**Exploratory research code** for WiMANS Wi-Fi Channel State Information (CSI) occupancy estimation and selective behavioral-privacy analysis.

> **Research status (27 November 2026):** The study is in progress. Occupancy results below are development-set cross-validation results, **not external generalization claims**. Selective behavioral privacy has **not** yet been demonstrated. The initial 4B privacy attacker / GRL diagnostic script has not been run.

## Research questions

1. Can CSI representations preserve the occupancy count (six classes: 0–5 people) while making the nine annotated human activities less recoverable beyond the disclosed count?
2. How do filtering, feature extraction, grouped train/validation splits and neural architecture affect generalization to unseen groups?
3. Do purported privacy benefits survive *independently retrained* linear and nonlinear activity attackers at comparable count utility?

The nine activities are **multilabel presence** targets for occupied scenes, not nine mutually exclusive scene classes. A count-only attacker is an essential reference for conditional leakage.

## Data, groups and evaluation limitations

- **WiMANS:** 11,286 recordings, 114 provided group identifiers (99 recordings per group), three environments, two frequency bands (2.4 and 5 GHz), 0–5 occupants, 9 antenna pairs × 30 subcarriers.
- **New optimization experiments:** 76 groups / 7,524 recordings in original Folds 0 and 1. Original Fold 2 (38 groups / 3,762 recordings) was excluded from these new training and validation experiments.
- **Historical disclosure:** Original Fold 2 **was inspected during earlier exploratory pilot work**. It must **not** be described as an untouched, never-seen independent holdout. Independent rooms, sessions and/or hardware are needed for stronger publication-level generalization claims.
- Provided group IDs do **not** establish independence by participant, acquisition session or calendar day.
- Only four zero-occupancy groups occur in the 76-group development pool; cross-environment/band extrapolation for empty rooms is particularly uncertain.
- **No raw datasets, processed CSI arrays, model checkpoints, notebook outputs or secrets are included** in this repository.

Prediction models are designed to consume CSI-derived signal features, not group IDs, Wi-Fi band, room names or acquisition metadata as shortcut inputs.

## Experiments and selected development results

The principal occupancy metric is **pooled out-of-fold fixed-six-class macro-F1**. Fold-wise macro-F1 averages are different quantities and must not be compared as equivalent scores.

| Experiment | Method / result | Status |
|---|---|---|
| 1–3B | Anti-aliased CSI, static-DC removal, dynamic/statistical/spectral features, Hampel filtering, Savitzky–Golay smoothing and segment statistics | Completed |
| 2–3B, 4-fold | A2 pooled F1 **0.4729**, MAE **0.8113**; B4 pooled F1 **0.4754**, MAE **0.7978** | Completed |
| 4A, K=4..10 | B4 K=6: F1 **0.4961**, MAE **0.7531**; B4 K=7: highest observed F1 **0.5091**, MAE **0.7729** | Completed exploratory sweep |
| 4B, C1–C4, six-fold seed 42 | C1 **0.5024**, C2 **0.5173**, C3 **0.5101**, C4 **0.5197** pooled F1 | Completed |
| 4B, quality-gated C4 | Pooled F1 **0.5244**, MAE **0.7831** (seed 42, six-fold) | Completed |
| 4B, C4 three-seed study | Pooled F1 mean **0.5187 ± 0.0139** (seeds 42–44) | Completed |
| 4B, 2.4 GHz ablations | Hierarchical head pilot completed; additional ablations remain unfinished | Partial |
| 4B, activity attackers and GRL | Independently retrained nine-activity probes and GRL pilot | Script prepared, **not executed** |

### How the CV protocol was selected

The development group-stratified sweep evaluated K=4 through K=10. **Seven-fold produced the highest exploratory F1**, but the paired group-bootstrap interval for its gain over six-fold included zero, and its count MAE / unseen-domain-cell performance did not establish superiority. **Six-fold was then selected and frozen for the subsequent neural comparison**, favoring MAE, domain coverage and computational feasibility, with four-fold retained for historical comparison. It was **not** fixed before the ExtraTrees sweep, and its development results remain subject to model-selection bias.

### Behavioral privacy caveat

An earlier λ=0 versus GRL λ=0.1 pilot, Gaussian-noise and masking controls and independently trained probes **did not establish a behavioral privacy improvement**. The newer 4B branch-level attackers and progressive-GRL experiments are pending. A low training-time adversary score is **not evidence of privacy**; any claim must be evaluated against independently retrained count-conditioned attackers and utility-matched controls.

## Hardware and software

Development machine: Windows laptop, NVIDIA GTX 1650 Ti **4 GB VRAM**, **16 GB system RAM**, PyTorch with CUDA. The 4B encoder used FP32 during training after FP16 dilated Conv1d numerical instability was observed.

Consult `requirements.txt` for core Python dependencies. Use a version of PyTorch compatible with your actual CPU/CUDA/MPS environment.

## Code organization

Core research scripts are under `src/optimization/`:

- `aa_features.py`, `indicon_denoising.py`, `metrics_canonical.py`: signal processing and evaluation utilities
- `run_exp1_aa_ablation.py`, `run_exp2_grouped_cv.py`, `exp3a_diagnostics_and_ablation.py`, `run_exp3b_indicon_ablation.py`: baseline/ablation experiments
- `run_train_size_audit.py`, `run_exp4a_extended_scaling.py`, `run_exp4a_final_k_sweep.py`: grouped CV and training-size analyses
- `exp4b_data.py`, `exp4b_models.py`, `run_exp4b_phase1_to_3.py`, `run_exp4b_phase4_24g.py`, `run_exp4b_phase5_privacy.py`: neural representation learning and pending privacy analyses

## Reproduction boundary

This is a **source-code snapshot, not a turnkey reproduction package**. The scripts depend on externally downloaded WiMANS data and on intermediate preflight caches / grouped-split manifests from earlier pipeline stages; these intermediate artifacts are intentionally excluded. Several scripts use project-relative paths under `data/` and `results/`. Reconstruct and verify the prerequisite artifacts before attempting the downstream experiments. The public README is not a substitute for a fully documented dataset-access and preprocessing recipe.

Never load checkpoints supplied by untrusted parties with `torch.load(..., weights_only=False)`; several internal scripts assume locally generated, trusted checkpoints.

## License and usage

No open-source license has yet been selected or granted for this research code. Public visibility alone does not grant reuse permission. Dataset licenses and attribution must be checked separately.
