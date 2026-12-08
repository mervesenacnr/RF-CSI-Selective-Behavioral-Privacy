"""Strict three-seed scientific analysis. Refuse to claim complete results when any condition missing.
Use fold-aligned, strong independent attacker; report mean/sd and paired per-seed effects.
"""
from pathlib import Path
import json, numpy as np, pandas as pd
from sklearn.metrics import average_precision_score
P=Path(__file__).resolve().parents[1];O=P/'results'/'d3ai_scene_gate_04dec'
LAM=(0.,.1,.3,1.)
SEEDS=(42,43,44)
A=['act_'+a for a in ['nothing','walk','rotation','jump','wave','lie_down','pick_up','sit_down','stand_up']]
rows=[];missing=[]
for seed in SEEDS:
 for lam in LAM:
  tag=f'NESTED_C4_lam{str(lam).replace(".","p")}_s{seed}'
  a=O/(tag+'_sixfold_nested_summary.json')
  b=O/(tag+'_nested_strong_attack.json')
  c=O/(tag+'_res_mlp_strong_oracle_nested_activity_oof.csv')
  if not all(f.exists() for f in (a,b,c)):
   missing.append({'seed':seed,'lambda_max':lam,'missing':[str(f.relative_to(O)) for f in (a,b,c) if not f.exists()]})
   continue
  u=json.loads(a.read_text())
  attack=json.loads(b.read_text())['results']
  assert len(attack)==1 and attack[0]['attacker']=='res_mlp_strong' and attack[0]['surface']=='oracle'
  atk=attack[0]
  df=pd.read_csv(c)
  assert len(df)==7128 and df.label.nunique()==7128
  rows.append({'seed':seed,'lambda_max':lam,'macro_f1':u['fixed6_macro_f1'],'mae':u['mae'],
    'attack_ap':atk['count_plus_z_ap'],'count_only_ap':atk['count_only_ap'],
    'incremental_ap':atk['incremental_ap'],
    'attacker_delta_ci95_low':atk['scene_cluster_delta_ci95'][0],
    'attacker_delta_ci95_high':atk['scene_cluster_delta_ci95'][1]})
assert rows
df=pd.DataFrame(rows)
df.to_csv(O/'C4_GRL_validated_conditions.csv',index=False)
status={'conditions_complete':len(rows),'conditions_expected':len(SEEDS)*len(LAM),
        'complete':len(missing)==0,'missing':missing,
        'rule':'Incomplete conditions never imputed from historical pilot; all metrics from nested K6 scene-candidate-development protocol'}
if len(missing)==0:
 summary=[]
 for lam,group in df.groupby('lambda_max'):
  row={'lambda_max':lam,'n_seeds':len(group)}
  for key in ('macro_f1','mae','attack_ap','count_only_ap','incremental_ap'):
   row[key+'_mean']=float(group[key].mean())
   row[key+'_sd']=float(group[key].std(ddof=1))
  clean=df.loc[df.lambda_max==0.0].sort_values('seed')
  test=group.sort_values('seed')
  assert np.array_equal(test.seed.to_numpy(),clean.seed.to_numpy())
  row['f1_diff_mean_vs_unprotected']=float((test.macro_f1.to_numpy()-clean.macro_f1.to_numpy()).mean())
  row['attacker_ap_diff_mean_vs_unprotected']=float((test.attack_ap.to_numpy()-clean.attack_ap.to_numpy()).mean())
  row['attacker_ap_diff_per_seed']=(test.attack_ap.to_numpy()-clean.attack_ap.to_numpy()).tolist()
  summary.append(row)
 pd.DataFrame(summary).to_csv(O/'C4_GRL_3seed_summary.csv',index=False)
 status['summary_file']='C4_GRL_3seed_summary.csv'
(O/'C4_GRL_replication_status.json').write_text(json.dumps(status,indent=2),encoding='utf8')
print('CONDITIONS',len(rows),'/',len(SEEDS)*len(LAM),'COMPLETE',status['complete'])
if missing:print('MISSING',missing)
else:print(pd.DataFrame(summary).to_string(index=False))
