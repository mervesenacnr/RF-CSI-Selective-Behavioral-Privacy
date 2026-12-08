# Reproduction notes - 4 December 2026

The numerical files under `evidence/2026-12-04/` archive aggregate findings and are not training inputs. A clean-room end-to-end replication has not been performed.

## Environment and prerequisites

See [recorded environment](../evidence/2026-12-04/environment.json) and `requirements.txt`. Original training used Windows, CUDA, GTX 1650 Ti, FP32. The legacy pipeline requires externally obtained WiMANS recordings and annotation.csv under `data/wimans/` plus previously constructed artifacts:

- `results/wimans_aa_ablation_27nov/cache/fold01_global_indices.npy` and `wimans_amp_t256_aa_float16.npy`
- `results/wimans_aa_ablation_27nov/features/a2_aa256_enhanced.npy`
- `results/wimans_exp3b_indicon_ablation_27nov/features/b4_hampel_savgol_seg.npy`
- `results/wimans_exp4a_extended_scaling/manifests/cv_manifest_6fold.csv` and `cv_manifest_4fold.csv`
- Historical checkpoints for the cache-building audit; see `src/optimization/exp4b_data.py`.
- Signal-only raw/denoised, spectral and quality caches under `results/wimans_exp4b_multibranch/cache/`.

These are not included. Reconstruct prior artifacts under the dataset's access and use terms and verify exact ordering and alignment of all 7,524 development recordings. Never deserialize untrusted checkpoints using unsafe loading.

## Final workflow (after reconstructing prerequisites)

Run from the repository root with an appropriate Python environment. The original workflow is not a portable installation guarantee.

1. Generate candidate-scene grouping: `python experiments/review_gate_scene_protocol.py`; use `experiments/review_gate_tests.py` for integrity checks and the ExtraTrees/count-only scripts for baseline evidence.
2. Original manifest SHA-256: `e931c1bdd455b7b7ad34797af03f0b721eef05f7daedc7ee7d882db69f8b499f`. Verify ordering, group membership and fold assignment; serialization differences can affect the hash.
3. For each seed 42, 43, 44 and strength 0.0, 0.1, 0.3, 1.0 run `python experiments/review_gate_nested_train.py --seed 42 --lam 0.0 --outer-fold 0 1 2 3 4 5`, substituting seed and strength.
4. Use `experiments/review_gate_nested_integrity.py`, `python experiments/review_gate_nested_aggregate.py --seed 42 --lam 0.0` and `python experiments/review_gate_nested_attack.py --seed 42 --lam 0.0 --attacker res_mlp_strong --surface oracle` for completed conditions.
5. Run `python experiments/review_gate_nested_perturbations.py --control all --queries 1 16` for the seed-42 controls; `python experiments/review_gate_privacy_utility.py --strict --bootstrap 1000` for paired contrasts. `experiments/review_gate_three_seed_results.py` aggregates the seeds. The Windows runner (`experiments/review_gate_full_grid.ps1`) assumes an existing Windows virtual environment and prerequisites, and may rerun expensive trainings.
6. Gradient-sign and evidence audits: `experiments/review_gate_grl_gradient_test.py`, `experiments/review_gate_claim_tiers.py` and associated audit scripts. The 10/10 internal checks are not independent reproduction or journal acceptance.

## Evidence boundary

Archived results contain aggregate seed-level and fold-level statistics, not row-level participant data. The perturbation intervals compare incremental AP against count-only, not K=1 versus K=16. Original plots are re-encoded without image metadata. Row-level manifests, predictions, raw data, trained checkpoints and review documents are withheld. Historical experiments remain distinct from the final nested evaluation. Do not use this identifiable public repository as an anonymous reviewer link.
