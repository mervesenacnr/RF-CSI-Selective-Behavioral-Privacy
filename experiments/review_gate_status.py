"""Audit what actually finished; never equate scripts-ready with validated scientific results."""
from pathlib import Path
import json,hashlib,datetime
import pandas as pd
P=Path(__file__).resolve().parents[1]
O=P/'results'/'d3ai_scene_gate_04dec'
manifest=O/'cv_manifest_6fold_scene_candidate_grouped.csv'
M=pd.read_csv(manifest)
checks=json.loads((O/'scientific_gate_tests.json').read_text())
baseline=json.loads((O/'count_only_baseline_report.json').read_text())
runs=[]
for seed in (42,43,44):
 for lam in (0.0,0.1,0.3,1.0):
  t='SCENE_C4_lam'+str(lam).replace('.','p')+'_s'+str(seed)
  done=[k for k in range(6) if (O/'model'/(t+'_fold'+str(k)+'_best.pt')).exists() and (O/'pred'/(t+'_fold'+str(k)+'_val.csv')).exists()]
  # model trainer stores outputs in named folders: models, hist, pred
  predictions=list((O/'pred').glob(t+'_fold*_val.csv')) if (O/'pred').exists() else []
  done=[k for k in range(6) if (O/'model'/(t+'_fold'+str(k)+'_best.pt')).exists() and (O/'pred'/(t+'_fold'+str(k)+'_val.csv')).exists()]
  full= (O/(t+'_complete_cv_summary.json')).exists()
  strong=(O/(t+'_attacker_summary.json')).exists()
  runs.append(dict(seed=seed,lambda_max=lam,completed_folds=done,is_full_sixfold=full,strong_attacker_evaluated=strong))
status={'created_at':datetime.datetime.now().astimezone().isoformat(),
'project':str(P),
'new_manifest':str(manifest),
'manifest_sha256':hashlib.sha256(manifest.read_bytes()).hexdigest(),
'integrity_checks':checks,
'data_pair_candidates':{'full':57,'dev':50,'old_split_crossfold':22,'new_split_crossfold':0,'class0_dev_candidate_scenes':2},
'new_count_only_activity_auprc':baseline['macro_auprc'],
'count_only_boot_ci':baseline['confidence_interval_95_scene_cluster_conditional'],
'training_matrix':runs,
'known_unresolved':['Original physical acquisition pairing timestamps not available in supplied metadata','Participant/session independent observations unavailable','Four-lambda three-seed scene-isolated C4 CV grid not complete until every run has six folds','Strong aligned attacker and perturbation controls require completed scene-isolated checkpoint sets','No untouched external test; historical Fold2 was reviewed'],
'claim_boundary':'All current statistics remain exploratory development estimates. No journal publication/approval or unconditional privacy guarantee is established.'}
(O/'SCIENTIFIC_STATUS.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
print('STATUS',status['created_at'])
print('COMPLETED_FOLDS',[x for x in runs if x['completed_folds']])
