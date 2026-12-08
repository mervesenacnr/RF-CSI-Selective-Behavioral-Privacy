"""Evidence tiers with honest remaining limitations; no 'acceptance guaranteed' flag."""
from pathlib import Path
import json,datetime
P=Path(__file__).resolve().parents[1];O=P/'results'/'d3ai_scene_gate_04dec'
def has(n):return (O/n).exists()
def model(lam,seed=42):return 'NESTED_C4_lam'+str(lam).replace('.','p')+'_s'+str(seed)
def sixfold(lam,seed=42):return has(model(lam,seed)+'_sixfold_nested_summary.json')
def attacked(lam,seed=42):return has(model(lam,seed)+'_nested_strong_attack.json')
stage={'data_scene_candidate_split_integrity':has('scientific_gate_tests.json'),
 'gradient_sign_test':has('grl_gradient_verification.json'),
 'positive_control_same_attacker_family':has('scene_b4_positive_control_same_family.json'),
 'nested_C4_lambda0_reference':sixfold(0.0),
 'strong_C4_lambda0_oracle_leakage':attacked(0.0),
 'nested_GRL_four_lambda_seed42':all(sixfold(x) for x in (0.0,0.1,0.3,1.0)),
 'strong_GRL_four_lambda_seed42':all(attacked(x) for x in (0.0,0.1,0.3,1.0)),
 'nested_perturbation_K1_K16':has('nested_perturbation_controls_summary.json'),
 'matched_privacy_utility_table_seed42':has('nested_privacy_utility_partial.csv') or has('nested_privacy_utility_curve.csv'),
 'three_seed_four_lambda_replication':all(sixfold(x,s) and attacked(x,s) for s in (42,43,44) for x in (0.0,0.1,0.3,1.0)),
}
prelim=all(stage[k] for k in ('data_scene_candidate_split_integrity','gradient_sign_test','positive_control_same_attacker_family',
 'nested_C4_lambda0_reference','strong_C4_lambda0_oracle_leakage'))
complete_seed42=all(stage[k] for k in stage if k!='three_seed_four_lambda_replication')
multi_seed=all(stage.values())
out={'updated_at':datetime.datetime.now().astimezone().isoformat(),
 'available_exploratory_baseline':prelim,
 'matched_single_seed_exploratory_complete':complete_seed42,
 'replicated_three_seed_protocol_complete':multi_seed,
 'passed_checks':sum(stage.values()),'total_checks':len(stage),'checks':stage,
 'unfixable_on_WiMANS':['All six volunteers recur in both training and validation: participant-independent claim prohibited',
 'Only two candidate empty-room scenes in development split',
 'Physical co-acquisition timestamps across bands not publicly verified',
 'Historical holdout already inspected, no untouched independent test'],
 'interpretation':'Even 10/10 checks are an evidence package, not a guarantee of D3AI editorial acceptance. Claims must be bounded to this dataset and threat model.'}
(O/'REVIEWER_EVIDENCE_TIERS.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
print('BASELINE',prelim,'ONE_SEED_COMPLETE',complete_seed42,'THREE_SEED_COMPLETE',multi_seed,'CHECKS',sum(stage.values()),'/',len(stage))
