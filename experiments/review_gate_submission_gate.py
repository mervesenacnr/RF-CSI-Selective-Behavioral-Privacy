"""Fail-closed journal pass-gate: reports real completed tests and missing evidence.
No publication readiness claim unless all required experimental gates pass.
"""
from pathlib import Path
import json,pandas as pd,datetime
P=Path(__file__).resolve().parents[1];O=P/'results'/'d3ai_scene_gate_04dec'
m=pd.read_csv(O/'cv_manifest_6fold_scene_candidate_grouped.csv')
s=json.loads((O/'scientific_gate_tests.json').read_text())
p=json.loads((O/'scene_b4_positive_control_same_family.json').read_text())
def exists(fn):return (O/fn).exists()
checks={
 'metadata_scenario_splits_zero_crossfold':bool(m.groupby('scene_candidate_id').cv_fold.nunique().eq(1).all()),
 'all_13_data_alignment_tests_pass':bool(s['passed']==13 and s['total']==13),
 'independent_signal_positive_control':bool(p['positive_control_delta_ap']>0 and p['scene_cluster_bootstrap_95ci'][0]>0),
 'independent_count_utility_reference':exists('scene_cv_extratrees_baseline.json'),
 'subject_overlap_declared':exists('participant_overlap_audit.json'),
 'nested_C4_unprotected_sixfold_complete':exists('NESTED_C4_lam0p0_s42_sixfold_nested_summary.json'),
 'nested_C4_unprotected_same_protocol_strong_attacker':exists('NESTED_C4_lam0p0_s42_nested_strong_attack.json'),
 'all_4_GRL_lambdas_three_seeds_nested_cv':all(exists('NESTED_C4_lam'+str(lam).replace('.','p')+'_s'+str(seed)+'_sixfold_nested_summary.json') for seed in (42,43,44) for lam in (0.0,0.1,0.3,1.0)),
 'all_4_GRL_lambdas_three_seeds_strong_attacks':all(exists('NESTED_C4_lam'+str(lam).replace('.','p')+'_s'+str(seed)+'_nested_strong_attack.json') for seed in (42,43,44) for lam in (0.0,0.1,0.3,1.0)),
 'new_scene_protocol_matched_gaussian_mask_and_k16_empirical':exists('nested_perturbation_controls_summary.json'),
 'nested_utility_privacy_curve_completed':exists('nested_privacy_utility_curve.csv'),
}
score=sum(checks.values())
status={'created_at':datetime.datetime.now().astimezone().isoformat(),'pass_gate_checklist':checks,
 'passed':score,'total':len(checks),'ready_to_claim_complete_experimental_revision':all(checks.values()),
 'cannot_fix_from_current_dataset':['No independent participants across folds, all six present in all six outer validation folds','Only two independent candidate class0 scene groups','No trusted original session timestamp / physical cross-band capture event IDs','No truly untouched external test since historical Fold2 was reviewed'],
 'prohibited_claims':['D3AI publication acceptance guaranteed','independent-participant generalization','model ensures privacy against arbitrary attackers','old original-split scores directly comparable as new scene-isolated results','one seed or one fold equals complete GRL grid']}
(O/'PUBLICATION_PASS_GATE_STATUS.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
print('PUBLICATION_READY',status['ready_to_claim_complete_experimental_revision'],'GATES',score,'/',len(checks))
for name,passed in checks.items():
 print(('PASS' if passed else 'NOT YET'),name)
