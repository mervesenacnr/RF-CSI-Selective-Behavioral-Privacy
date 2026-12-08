from pathlib import Path
import numpy as np,pandas as pd,json
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import average_precision_score
P=Path(__file__).resolve().parents[1]
O=P/'results'/'d3ai_scene_gate_04dec'
m=pd.read_csv(O/'cv_manifest_6fold_scene_candidate_grouped.csv')
ac=['act_'+a for a in ['nothing','walk','rotation','jump','wave','lie_down','pick_up','sit_down','stand_up']]
occupied=m.number_of_users.to_numpy()>0
idx=np.flatnonzero(occupied)
x=np.eye(6,dtype=np.float32)[m.number_of_users.to_numpy(dtype=int)]
y=m.loc[occupied,ac].to_numpy(dtype=int)
pr=np.zeros((len(idx),9),dtype=np.float64)
for k in range(6):
 tr=(m.cv_fold.to_numpy()!=k)&occupied;va=(m.cv_fold.to_numpy()==k)&occupied
 model=ExtraTreesClassifier(n_estimators=80,max_features='sqrt',min_samples_leaf=2,random_state=20261204,n_jobs=2)
 model.fit(x[tr],m.loc[tr,ac].to_numpy(dtype=int))
 ps=model.predict_proba(x[va])
 ix=np.flatnonzero(m.loc[occupied,'cv_fold'].to_numpy()==k)
 for j in range(9):
  cls=model.classes_[j];pr[ix,j]=ps[j][:,np.flatnonzero(cls==1)[0]] if 1 in cls else float(cls[0])
out={'type':'true_count_only','model':'ExtraTrees, 80 trees, same family as B4 signal positive control','macro_auprc':float(np.mean([average_precision_score(y[:,j],pr[:,j]) for j in range(9)])),'per_activity':{ac[j]:float(average_precision_score(y[:,j],pr[:,j])) for j in range(9)}}
(O/'scene_count_only_extratrees.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
df=m.loc[occupied,['label','scene_candidate_id','number_of_users','cv_fold']].copy()
for j,k in enumerate(ac):df['p_'+k]=pr[:,j]
df.to_csv(O/'scene_count_only_extratrees_oof.csv',index=False)
print(json.dumps(out,indent=2))
