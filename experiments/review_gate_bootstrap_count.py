from pathlib import Path
import numpy as np,pandas as pd,json
from sklearn.metrics import f1_score,mean_absolute_error
P=Path(__file__).resolve().parents[1]
O=P/'results'/'d3ai_scene_gate_04dec'
df=pd.read_csv(O/'scene_cv_extratrees_predictions.csv')
y=df.number_of_users.to_numpy(dtype=int);pred=df.pred_count.to_numpy(dtype=int)
groups=df.scene_candidate_id.to_numpy(dtype=int)
uniq=np.unique(groups);by={g:np.flatnonzero(groups==g) for g in uniq}
rng=np.random.default_rng(20261204);scores=[]
for b in range(1000):
 ix=np.concatenate([by[g] for g in rng.choice(uniq,len(uniq),replace=True)])
 yy=y[ix];pp=pred[ix]
 scores.append((f1_score(yy,pp,labels=list(range(6)),average='macro',zero_division=0),mean_absolute_error(yy,pp)))
arr=np.asarray(scores)
out={'n_scene_candidates':len(uniq),'n_replicates':len(arr),'fixed6_macro_f1_95ci':[float(np.quantile(arr[:,0],x)) for x in (.025,.975)],'mae_95ci':[float(np.quantile(arr[:,1],x)) for x in (.025,.975)],'limitation':'Resampling groups by conservative scene-candidate ID; NOT independent participant or session bootstrap. Under only two independent empty-scene candidates, class0 uncertainty is necessarily large.'}
(O/'scene_cv_extratrees_bootstrap.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2))
