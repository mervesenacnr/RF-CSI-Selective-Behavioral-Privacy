from pathlib import Path
import numpy as np,pandas as pd,json
from sklearn.metrics import f1_score,mean_absolute_error
P=Path(__file__).resolve().parents[1];O=P/'results'/'d3ai_scene_gate_04dec'
t='SCENE_C4_lam0p0_s42'
df=pd.read_csv(O/(t+'_complete_cv_predictions.csv'))
y=df.true_count.to_numpy(dtype=int);p=df.pred_count.to_numpy(dtype=int);g=df.scene_candidate_id.to_numpy(dtype=int)
u=np.unique(g);by={id:np.flatnonzero(g==id) for id in u}
rng=np.random.default_rng(20261204);out=[]
for _ in range(1000):
 idx=np.concatenate([by[id] for id in rng.choice(u,len(u),replace=True)])
 out.append([f1_score(y[idx],p[idx],labels=list(range(6)),average='macro',zero_division=0),mean_absolute_error(y[idx],p[idx])])
v=np.asarray(out)
stats={'n_scene_candidates':len(u),'n_bootstrap':1000,'f1':float(f1_score(y,p,labels=list(range(6)),average='macro',zero_division=0)),'f1_ci95':[float(np.quantile(v[:,0],q)) for q in (.025,.975)],'mae':float(mean_absolute_error(y,p)),'mae_ci95':[float(np.quantile(v[:,1],q)) for q in (.025,.975)],'limitation':'Only 2 scene candidates contain zero occupancy; no participant independence; conditional exploratory interval.'}
(O/(t+'_bootstrap_count_metrics.json')).write_text(json.dumps(stats,indent=2),encoding='utf-8')
print(json.dumps(stats,indent=2))
