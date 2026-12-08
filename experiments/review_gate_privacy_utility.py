"""Require matched nested CV + independent strong attacker for a privacy-utility scatter.
Avoid mixing historical split, C6, nonnested pilot, or missing seed conditions.
"""
from pathlib import Path
import argparse,json,hashlib,csv
import numpy as np,pandas as pd
from sklearn.metrics import f1_score,average_precision_score
P=Path(__file__).resolve().parents[1];O=P/'results'/'d3ai_scene_gate_04dec'
ACT=['act_'+s for s in ['nothing','walk','rotation','jump','wave','lie_down','pick_up','sit_down','stand_up']]
def fname(seed,lam):return 'NESTED_C4_lam'+str(lam).replace('.','p')+'_s'+str(seed)
def get(seed,lam):
 p=fname(seed,lam)
 fs=O/(p+'_sixfold_nested_summary.json')
 aa=O/(p+'_nested_strong_attack.json')
 cp=O/(p+'_sixfold_nested_predictions.csv')
 ap=O/(p+'_res_mlp_strong_oracle_nested_activity_oof.csv')
 if not all(f.exists() for f in (fs,aa,cp,ap)):return None
 sm=json.loads(fs.read_text())
 atk=json.loads(aa.read_text())['results']
 assert len(atk)==1 and atk[0]['surface']=='oracle' and atk[0]['attacker']=='res_mlp_strong'
 pa=pd.read_csv(cp)
 ab=pd.read_csv(ap)
 assert pa.label.nunique()==len(pa)==7524 and ab.label.nunique()==len(ab)==7128
 return {'tag':p,'count':sm,'attack':atk[0],'pred':pa,'activity':ab}
def ap(y,p):
 return float(np.mean([average_precision_score(y[:,j],p[:,j]) for j in range(9)]))
def paired(seed,ref,other,reps):
 r=ref['activity'].sort_values('label').reset_index(drop=True)
 q=other['activity'].sort_values('label').reset_index(drop=True)
 assert (r.label.to_numpy()==q.label.to_numpy()).all()
 assert (r.scene_candidate_id.to_numpy()==q.scene_candidate_id.to_numpy()).all()
 y=r[['y_'+a for a in ACT]].to_numpy(dtype=int)
 assert np.array_equal(y,q[['y_'+a for a in ACT]].to_numpy(dtype=int))
 pr=r[['z_'+a for a in ACT]].to_numpy(dtype=float)
 pq=q[['z_'+a for a in ACT]].to_numpy(dtype=float)
 g=r.scene_candidate_id.to_numpy(dtype=int)
 u=np.unique(g);by={id:np.flatnonzero(g==id) for id in u}
 rng=np.random.default_rng(20261204+seed)
 diffs=[]
 for _ in range(reps):
  ix=np.concatenate([by[id] for id in rng.choice(u,len(u),replace=True)])
  if all(np.unique(y[ix,j]).size==2 for j in range(9)):
   diffs.append(ap(y[ix],pq[ix])-ap(y[ix],pr[ix]))
 return {'difference':ap(y,pq)-ap(y,pr),
 'scene_95ci':[float(np.quantile(diffs,t)) for t in (.025,.975)] if diffs else None}
def main():
 arg=argparse.ArgumentParser()
 arg.add_argument('--strict',action='store_true')
 arg.add_argument('--bootstrap',type=int,default=500)
 args=arg.parse_args()
 vals={};missing=[]
 for seed in (42,43,44):
  for lam in (0.0,0.1,0.3,1.0):
   v=get(seed,lam)
   if v is None:missing.append([seed,lam])
   else:vals[seed,lam]=v
 if args.strict and missing:raise RuntimeError('INCOMPLETE_MATRIX '+str(missing))
 rows=[]
 for (seed,lam),v in vals.items():
  row={'seed':seed,'lambda_max':lam,
   'macro_f1':v['count']['fixed6_macro_f1'],'mae':v['count']['mae'],
   'activity_macro_auprc':v['attack']['count_plus_z_ap'],
   'count_only_macro_auprc':v['attack']['count_only_ap'],
   'incremental_auprc':v['attack']['incremental_ap']}
  if (seed,0.0) in vals and lam>0:
   ref=vals[(seed,0.0)]
   dd=paired(seed,ref,v,args.bootstrap)
   row['difference_activity_ap_vs_unprotected']=dd['difference']
   row['difference_activity_ap_ci95_lower'],row['difference_activity_ap_ci95_upper']=dd['scene_95ci']
   row['difference_macro_f1_vs_unprotected']=row['macro_f1']-ref['count']['fixed6_macro_f1']
  rows.append(row)
 if not rows:raise RuntimeError('NO MATCHED RESULTS')
 fn=O/('nested_privacy_utility_curve.csv' if not missing else 'nested_privacy_utility_partial.csv')
 pd.DataFrame(rows).to_csv(fn,index=False)
 summ={'n_valid_model_seed_conditions':len(vals),'missing':missing,
  'strict_complete':not bool(missing),
  'file':str(fn),'limitation':'Development-selected scene-candidate CV, no participant-independent test. Differential privacy not claimed. Difference intervals conditional on grouped scenarios.'}
 (O/'nested_privacy_utility_status.json').write_text(json.dumps(summ,indent=2))
 print(json.dumps(summ,indent=2),flush=True)
 if not missing or all((42,lam) in vals for lam in (0.0,0.1,0.3,1.0)):
  import matplotlib
  matplotlib.use('Agg')
  import matplotlib.pyplot as plt
  df=pd.DataFrame(rows)
  fig,ax=plt.subplots(figsize=(7,5))
  for lam,g in df.groupby('lambda_max'):
   ax.scatter(g['macro_f1'],g['activity_macro_auprc'],label=f'lambda={lam}',s=60)
  ax.set_xlabel('Six-class count macro-F1 (larger = better)')
  ax.set_ylabel('Strong-attack activity macro-AUPRC (smaller = more privacy)')
  ax.set_title('Nested scenario-grouped C4 GRL privacy-utility')
  ax.legend();ax.grid(alpha=.2);fig.tight_layout()
  fd=O/'figures';fd.mkdir(exist_ok=True)
  outname='fig_nested_grl_privacy_utility.png' if not missing else 'fig_nested_seed42_privacy_utility_exploratory.png'
  fig.savefig(fd/outname,dpi=180)
if __name__=='__main__':main()
