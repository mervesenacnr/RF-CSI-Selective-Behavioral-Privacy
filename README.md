# RF-CSI Selective Behavioral Privacy

**Research snapshot — completed 4 December 2026; repository updated 8 December 2026.**

A controlled study of behavioral information recoverability in Wi-Fi CSI occupancy sensing and the tested gradient reversal learning (GRL) configurations. The [27 November exploratory snapshot](docs/README_2026-11-27.md) is retained for historical transparency; its estimates must not be mixed with the corrected protocol.

## Research question

Can occupancy-oriented representations retain information needed for people counting while reducing additional activity recoverability beyond the disclosed occupancy count? We compare true-count-only with count-plus-latent inputs using independently trained residual-MLP activity attackers, under a specified oracle-count disclosure threat model.

## Final experimental protocol

- WiMANS: 11,286 recordings, six participants, three environments, 2.4/5 GHz, count labels 0–5 and nine multilabel activity-presence targets.
- Development subset: 7,524 recordings, 50 conservative candidate scenes, 7,128 occupied recordings for activity evaluation.
- Earlier partition: 22 candidate-scene overlaps; corrected six-fold partition: zero. Candidate scenes are proxies, not verified recording sessions.
- Fixed four-branch C4 encoder, 64-dimensional latent, 583,511 base-model parameters; separate scene-disjoint inner validation for model selection.
- Four maximum GRL strengths (0, 0.1, 0.3, 1.0), seeds 42–44, six outer folds: **72 completed encoder trainings** and **12 completed independent attacker conditions**, each using matched six-fold probes.
- Paired candidate-scene-clustered bootstrap intervals (1,000 draws); sample SD across three seeds is not a population-level CI.

## Results

| GRL maximum | Count macro-F1 (mean ± SD) | Count MAE | Activity macro-AP (mean ± SD) | Additional AP |
|---|---:|---:|---:|---:|
| 0 | 0.4437 ± 0.0255 | 0.9922 | 0.4313 ± 0.0062 | +0.0964 |
| 0.1 | 0.4474 ± 0.0185 | 1.0196 | 0.4324 ± 0.0056 | +0.0975 |
| 0.3 | 0.4491 ± 0.0140 | 1.0132 | 0.4312 ± 0.0032 | +0.0964 |
| 1.0 | 0.4470 ± 0.0172 | 0.9892 | 0.4399 ± 0.0052 | +0.1050 |

Count-only residual-MLP reference: **0.3349** macro-AP (termed macro-AUPRC in the study). No tested nonzero GRL setting consistently reduces recoverability. All nine paired GRL contrast intervals include zero; increased leakage at strength 1.0 is not statistically established. This is a controlled negative finding, not a claim of inherent GRL failure or formal privacy.

The B4 ExtraTrees occupancy reference achieves F1 0.5090 and MAE 0.7644. C4 is not an improved occupancy baseline. The separate ExtraTrees positive control yields activity AP 0.6183 from engineered B4 features versus 0.3287 from count only (increment +0.2896). Do not treat distinct attacker families as interchangeable.

### Repeated releases (exploratory, encoder seed 42)

| Release | Queries | Activity macro-AP | Additional AP | Count macro-F1 |
|---|---:|---:|---:|---:|
| Clean | — | 0.4242 | +0.0893 | 0.4706 |
| 60% mask | 1 | 0.3441 | +0.0092 | 0.4611 |
| 60% mask | 16 | 0.4260 | +0.0911 | 0.4706 |
| Gaussian, 1.5 training SD | 1 | 0.3435 | +0.0086 | 0.4583 |
| Gaussian, 1.5 training SD | 16 | 0.3783 | +0.0434 | 0.4700 |

One encoder seed and one stochastic realization per setting. Available intervals compare each condition against count-only, not K=1 against K=16. No differential privacy claim.

![Independent attacker performance](evidence/2026-12-04/figures/fig_nested_c4_strong_leakage.png)

![Privacy–utility analysis](evidence/2026-12-04/figures/fig_nested_grl_privacy_utility.png)

## Code and evidence

- `src/optimization/`: preprocessing, occupancy baselines, C4 architecture, independent attackers and exploratory experiments.
- `review_gate_*.py`: candidate-scene protocol, nested training, aggregation, independent attacks, perturbation, statistical and integrity audits. Some scripts concern historical exploratory analyses; the nested workflow is the final comparison.
- [Final aggregate evidence](evidence/2026-12-04/): summary CSVs, 12 attacker-condition reports, bootstrap results, aggregate audits and figures.
- [Reproduction notes](docs/REPRODUCIBILITY.md): prerequisites, environment and final execution sequence.

## Scope and availability

All six participants recur across training and validation; acquisition-session identities remain unverified, and only two candidate empty-room scenes exist in the development subset. Architecture/protocol selection followed exploratory work. Historical Fold 2 was previously inspected and is not an untouched test set. AP increments measure predictive recoverability, not conditional mutual information. No participant-, architecture- or dataset-independent generalization or formal privacy guarantee is established. The planned expanded five-seed, multi-architecture study has not been run as part of these results.

WiMANS must be obtained under its original access/use terms. This repository is a **source snapshot with aggregate evidence**, not an independently reproduced turnkey package. No raw recordings, processed arrays, row-level manifests, sample predictions, checkpoints, or personal/review documents are distributed here. An identifiable public repository is not a double-blind review package. No open-source license has been selected or granted; public visibility alone does not grant reuse permission.
