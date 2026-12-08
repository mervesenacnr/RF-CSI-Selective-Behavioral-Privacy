"""Scientific evidence dossier generated ONLY from verified JSON artifacts.
Every incomplete experiment is explicitly marked incomplete; no invented results.
"""
from pathlib import Path
import json, datetime
P=Path(__file__).resolve().parents[1];O=P/'results'/'d3ai_scene_gate_04dec'
def load(n):
 p=O/n
 return json.loads(p.read_text(encoding='utf8')) if p.exists() else None
data=load('scene_gate_report.json')
tiers=load('REVIEWER_EVIDENCE_TIERS.json')
et=load('scene_cv_extratrees_baseline.json')
pos=load('scene_b4_positive_control_same_family.json')
nested={}
for lam in (0.0,0.1,0.3,1.0):
 t='NESTED_C4_lam'+str(lam).replace('.','p')+'_s42'
 nested[lam]={'utility':load(t+'_sixfold_nested_summary.json'),'attack':load(t+'_nested_strong_attack.json')}
pert=load('nested_perturbation_controls_summary.json')
lines=['# WiMANS Selective Behavioral Privacy — Scientific Evidence Dossier',
       '',f'Updated: {datetime.datetime.now().astimezone().isoformat()}','',
       '## Non-negotiable methodological boundaries',
       '- All samples are exploratory development data; historical Fold 2 was examined earlier and is not an untouched test.',
       '- Conservative candidate scenes are matched by environment + identical ordered annotation sequence; actual capture synchronization and independent sessions are not proven.',
       '- All six anonymized participants recur in training and validation for every fold; participant-independent generalization is not claimed.',
       '- The two candidate empty-scene groups make 0-person estimates highly unstable.',
       '- A positive attacker difference measures predictive activity recoverability, not information-theoretic leakage, GDPR compliance, or a privacy guarantee.',
       '','## Data split correction',
       f'- Old split crossed {data["crossfold_scene_candidate_conflicts_previous_manifest"]} candidate scenes; new split: {data["crossfold_scene_candidate_conflicts_new_manifest"]}.',
       f'- Total group candidates: {data["candidate_scene_groups"]}; development candidates: {data["development_scene_candidate_groups"]}; only {data["dev_count0_scenes"]} zero-person candidate scenes.',
       '','## Activity positive control',
       f'- Count-only ExtraTrees AUPRC: {pos["count_only_ap"]:.6f}',
       f'- B4 signal-only ExtraTrees AUPRC: {pos["b4_signal_ap"]:.6f}',
       f'- Difference: {pos["positive_control_delta_ap"]:+.6f}, conditional 95% CI {pos["scene_cluster_bootstrap_95ci"]}',
       '- Both attackers share the same tree family. This is CSI-derived handcrafted feature evidence, not a raw CSI or C4-GRL result.',
       '','## Occupancy reference',
       f'- Fixed ExtraTrees B4 count Macro-F1: {et["macro_f1"]:.6f}, MAE: {et["mae"]:.6f}',
       '',
       '## Nested C4 GRL — sixfold scenario-candidate development, seed 42',
       '| λmax | 6-class count Macro-F1 | Count MAE | Oracle count-only activity AP | Oracle count+z activity AP | Incremental AP |',
       '|---:|---:|---:|---:|---:|---:|']
for lam,r in nested.items():
 u=r['utility']
 a=(r['attack'] or {}).get('results')
 if u and a:
  a=a[0]
  lines.append(f'| {lam:.1f} | {u["fixed6_macro_f1"]:.4f} | {u["mae"]:.4f} | {a["count_only_ap"]:.4f} | {a["count_plus_z_ap"]:.4f} | {a["incremental_ap"]:+.4f} |')
 elif u:
  lines.append(f'| {lam:.1f} | {u["fixed6_macro_f1"]:.4f} | {u["mae"]:.4f} | *strong attack not yet verified* | — | — |')
 else:
  lines.append(f'| {lam:.1f} | *sixfold not complete* | — | — | — | — |')
lines+=['','### Uncertainty and scope',
        '- Seed 42 alone does not establish three-seed reproducibility.',
        '- Fold-specific encoders use aligned single-encoder features when training independent activity attackers.',
        '- Outer scenario folds are held out of inner epoch selection, but C4 hyperparameters and K=6 were developed using preceding exploratory results.',
        '','## Gaussian/masking repeated-query controls']
if not pert:
 lines.append('- NOT COMPLETED under the corrected nested evaluation in the current status.')
else:
 for c in pert['results']:
  lines.append(f'- {c["method"]}, level={c["strength"]}, queries={c["query_count"]}: activity AP={c["true_count_plus_perturbed_z_ap"]:.4f}, count Macro-F1={c["macro_f1_count_head_on_perturbed_z"]:.4f}')
lines+=['','## Gate status',f'- Seed42 nested matched grid complete: {all(r["utility"] and r["attack"] for r in nested.values())}',
       f'- Three-seed nested strong-attack replication complete: {bool(tiers and tiers["replicated_three_seed_protocol_complete"])}',
       '- D3AI acceptance is determined by independent reviewers/editors; no acceptance guarantee can be made.',
       '','## Evidence files','- The source-of-truth machine is the Monster computer, not the older MacBook EDA folder.',
       '- Look in results/d3ai_scene_gate_04dec/ for JSON, CSV, figures, model checkpoints and the versioned manifest.',
       '','## Scientific answer available so far',
       'The unprotected C4 learned representation contains recoverable activity information above disclosed true count. Whether GRL suppresses that conditional predictive information cannot be determined until all matched λ strong attacks complete.']
out=O/'WiMANS_SCIENTIFIC_EVIDENCE_DOSSIER.md'
out.write_text('\n'.join(lines)+'\n',encoding='utf8')
print('DOSSIER_SAVED',str(out),'BYTES',out.stat().st_size)
