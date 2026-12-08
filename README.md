# RF-CSI Selective Behavioral Privacy

This project investigates whether Wi-Fi Channel State Information (CSI) can be used to estimate the number of people in a room without revealing unnecessary information about their activities.

The main objective is to preserve occupancy information while reducing the behavioral information that can be recovered from learned CSI representations. Gradient reversal learning (GRL), random masking and Gaussian noise are evaluated as possible approaches to this problem.

## Dataset and experimental setup

The experiments use WiMANS, which contains 11,286 recordings from six participants across three indoor environments and two Wi-Fi frequency bands (2.4 and 5 GHz). Occupancy ranges from 0 to 5 people, and activities are represented using nine multilabel targets.

The development subset contains 7,524 recordings grouped into 50 candidate scenes. Activity inference is evaluated on the 7,128 occupied recordings. An audit identified 22 potential cross-band scene overlaps in the original partition. The revised six-fold partition contains none of these identified overlaps.

The C4 encoder combines temporal, spectral, spatial and multiscale temporal features into a 64-dimensional representation. The encoder and occupancy head contain 583,511 trainable parameters.

Four GRL strengths (0, 0.1, 0.3 and 1.0) were tested using seeds 42, 43 and 44. Each condition was evaluated across six outer folds, with separate inner validation for model selection. This resulted in 72 encoder trainings and 12 independent activity-attacker evaluation conditions.

## Experimental results

The activity attacker is a residual MLP trained independently of the occupancy encoder. Its performance is compared with a count-only reference to measure how much additional activity information can be recovered from the latent representation.

| GRL strength | Occupancy macro-F1 (mean ± SD) | MAE | Activity macro-AUPRC (mean ± SD) | Additional AUPRC |
|---|---:|---:|---:|---:|
| 0 | 0.4437 ± 0.0255 | 0.9922 | 0.4313 ± 0.0062 | +0.0964 |
| 0.1 | 0.4474 ± 0.0185 | 1.0196 | 0.4324 ± 0.0056 | +0.0975 |
| 0.3 | 0.4491 ± 0.0140 | 1.0132 | 0.4312 ± 0.0032 | +0.0964 |
| 1.0 | 0.4470 ± 0.0172 | 0.9892 | 0.4399 ± 0.0052 | +0.1050 |

The count-only attacker achieves a macro-AUPRC of 0.3349. Adding the unprotected C4 representation increases this value to 0.4313, showing that the representation retains activity-related information beyond the disclosed occupancy count.

None of the tested GRL strengths consistently reduces activity recoverability across the three seeds. All nine paired 95% confidence intervals, calculated using 1,000 candidate-scene bootstrap resamples, include zero. Although attacker performance increases at a GRL strength of 1.0, the increase is not statistically conclusive.

The ExtraTrees occupancy baseline achieves a macro-F1 of 0.5090 and an MAE of 0.7644, outperforming C4 on the counting task. A separate ExtraTrees activity experiment achieves a macro-AUPRC of 0.6183 using B4 signal features, compared with 0.3287 using count alone.

![Independent activity attacker results](evidence/2026-12-04/figures/fig_nested_c4_strong_leakage.png)

![Privacy and utility results](evidence/2026-12-04/figures/fig_nested_grl_privacy_utility.png)

### Random masking and Gaussian noise

| Method | Queries | Activity macro-AUPRC | Additional AUPRC | Occupancy macro-F1 |
|---|---:|---:|---:|---:|
| Unprotected | - | 0.4242 | +0.0893 | 0.4706 |
| 60% masking | 1 | 0.3441 | +0.0092 | 0.4611 |
| 60% masking | 16 | 0.4260 | +0.0911 | 0.4706 |
| Gaussian noise (1.5 SD) | 1 | 0.3435 | +0.0086 | 0.4583 |
| Gaussian noise (1.5 SD) | 16 | 0.3783 | +0.0434 | 0.4700 |

Both methods reduce activity recoverability in the single-query setting. However, much of this reduction is lost when 16 independently perturbed releases of the same representation are combined.

These exploratory experiments use encoder seed 42 and one stochastic realization per condition. The confidence intervals in the experiment files compare each condition with the count-only reference rather than directly comparing one and sixteen queries.

## Repository structure

| Location | Contents |
|---|---|
| [src/optimization](src/optimization/) | CSI preprocessing, feature extraction, model architectures and training code |
| [experiments](experiments/) | Candidate-scene grouping, nested evaluation, independent attackers and statistical analysis |
| [evidence/2026-12-04](evidence/2026-12-04/) | Experimental results, confidence intervals, audit summaries and figures |
| [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) | Experimental environment, required inputs and execution steps |
| [Previous experiments](docs/README_2026-11-27.md) | Earlier development experiments |

## Limitations and future work

The same six participants appear in training and validation, and candidate-scene identifiers cannot be verified as independent recording-session identifiers. The development subset contains only two candidate empty-room scenes. The historical Fold 2 was inspected during earlier experiments and is not an independent external test set.

The results are specific to the evaluated architecture, dataset and attacker assumptions. Additional AUPRC measures predictive recoverability rather than information-theoretic leakage, and the experiments do not establish a formal privacy guarantee.

Future work will investigate alternative encoder architectures, additional random seeds, a wider hyperparameter range and other privacy-preserving methods. Collecting a dedicated dataset with verified participant and session information would also allow more rigorous evaluation.

## Data and reproducibility

The repository includes the research code, aggregate experimental results and environment information. WiMANS recordings must be obtained from the original dataset provider under its access and usage terms. Raw data, processed CSI arrays, sample-level predictions, partition manifests and trained model weights are not included.

Instructions for reconstructing the experimental workflow are available in the [reproducibility documentation](docs/REPRODUCIBILITY.md). An independent end-to-end replication has not yet been carried out.

No open-source license has been assigned to the research code.
