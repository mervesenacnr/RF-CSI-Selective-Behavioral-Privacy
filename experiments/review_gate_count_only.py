from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
P=Path(__file__).resolve().parents[1]
OUT=P/'results'/'d3ai_scene_gate_04dec'
m=pd.read_csv(OUT/'cv_manifest_6fold_scene_candidate_grouped.csv')
ACT=[f'act_{a}' for a in ['nothing','walk','rotation','jump','wave','lie_down','pick_up','sit_down','stand_up']]
m=m.loc[m.number_of_users.gt(0)].copy().reset_index(drop=True)
x=np.eye(6,dtype=np.float32)[m.number_of_users.to_numpy(dtype=int)]
y=m[ACT].to_numpy(dtype=int)
pr=np.full_like(y,np.nan,dtype=np.float64)
fold_info=[]
for k in sorted(m.cv_fold.unique()):
 tr=m.cv_fold.ne(k).to_numpy()
 va=~tr
 for j in range(y.shape[1]):
  target=y[tr,j]
  if np.unique(target).size==1:
   pr[va,j]=target[0]
  else:
   model=LogisticRegression(C=1.0,max_iter=500,random_state=20261204)
   model.fit(x[tr],target)
   pr[va,j]=model.predict_proba(x[va])[:,1]
 fold_info.append({'cv_fold':int(k),'n_occupied':int(va.sum()),'n_train_occupied':int(tr.sum())})
assert np.isfinite(pr).all()
ap={ACT[j]:float(average_precision_score(y[:,j],pr[:,j])) for j in range(y.shape[1])}
macro=float(np.mean(list(ap.values())))
o=m[['label','scene_candidate_id','cv_fold','number_of_users']].copy()
for j,name in enumerate(ACT):
 o[name]=y[:,j]
 o['p_'+name]=pr[:,j]
o.to_csv(OUT/'scene_disjoint_count_only_oof.csv',index=False)
# Bootstrap samples are scenario clusters, NOT independent people or sessions.
rng=np.random.default_rng(20261204)
cluster_ids=o.scene_candidate_id.unique()
rows_by_group={g:np.flatnonzero(o.scene_candidate_id.to_numpy()==g) for g in cluster_ids}
boots=[]
for b in range(1000):
 gs=rng.choice(cluster_ids,len(cluster_ids),replace=True)
 idx=np.concatenate([rows_by_group[g] for g in gs])
 scores=[]
 for j in range(y.shape[1]):
  if np.unique(y[idx,j]).size<2: continue
  scores.append(float(average_precision_score(y[idx,j],pr[idx,j])))
 if len(scores)==9: boots.append(float(np.mean(scores)))
stats={'n_occupied':int(len(m)),'n_candidate_scenes':int(len(cluster_ids)),'macro_auprc':macro,'per_activity_ap':ap,'confidence_interval_95_scene_cluster_conditional':[float(np.quantile(boots,0.025)),float(np.quantile(boots,0.975))] if boots else None,'n_boot_valid':len(boots),'protocol':'scenario-pair disjoint 6-fold development; count-only LogisticRegression; training-fold fit only','limitations':'Only labels and disclosed true count. This establishes no RF/CSI representation leakage. Scene-candidate grouping does not independently establish acquisition or participant independence.'}
(OUT/'count_only_baseline_report.json').write_text(json.dumps(stats,indent=2),encoding='utf-8')
print(json.dumps(stats,indent=2))
