"""Activity recoverability *within fixed occupancy strata*; strongest C4, seed42.
This is an exploratory decomposition, not causal conditional MI.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
P=Path(__file__).resolve().parents[1]; O=P/'results'/'d3ai_scene_gate_04dec'
A=['act_'+v for v in ['nothing','walk','rotation','jump','wave','lie_down','pick_up','sit_down','stand_up']]
t='NESTED_C4_lam0p0_s42_res_mlp_strong_oracle_nested_activity_oof.csv'
df=pd.read_csv(O/t)
result={}
for count in range(1,6):
 sub=df.loc[df.number_of_users.eq(count)]
 yy=sub[['y_'+a for a in A]].to_numpy(dtype=int)
 pp=sub[['z_'+a for a in A]].to_numpy(dtype=float)
 rr=sub[['ref_'+a for a in A]].to_numpy(dtype=float)
 by=[]
 for j,a in enumerate(A):
  positives=int(yy[:,j].sum()); negatives=len(sub)-positives
  if positives and negatives:
   val=float(average_precision_score(yy[:,j],pp[:,j]))
   baseline=float(positives/len(sub))
   by.append({'activity':a,'n_positive':positives,'n_negative':negatives,'strong_attacker_ap':val,
    'within_count_prevalence_baseline':baseline,'excess_ap_over_within_count_prevalence':val-baseline,
    'fold_specific_countonly_attacker_ap':float(average_precision_score(yy[:,j],rr[:,j]))})
 result[str(count)]={'n_observations':len(sub),'candidate_scene_groups':int(sub.scene_candidate_id.nunique()),
 'n_evaluable_activity_labels':len(by),'macro_ap_within_count':float(np.mean([v['strong_attacker_ap'] for v in by])) if by else None,
 'macro_excess_ap_over_prevalence':float(np.mean([v['excess_ap_over_within_count_prevalence'] for v in by])) if by else None,
 'by_activity':by}
out={'attack':'nested C4 GRL lambda0 seed42 independent residual-MLP oracle true-count+z','strata':result,
 'limitations':'Within-count prevalence baseline is not a trained count-only attack. This is an exploratory descriptive within-stratum discriminability check, not a significance test or conditional mutual information estimate. Counts with few candidate scene groups are unstable.'}
(O/'nested_C4_within_count_activity_audit.json').write_text(json.dumps(out,indent=2),encoding='utf8')
for c,v in result.items():print(c, 'n',v['n_observations'],'candidate_scenes',v['candidate_scene_groups'],'evaluable_labels',v['n_evaluable_activity_labels'],'macro_excess',v['macro_excess_ap_over_prevalence'])
