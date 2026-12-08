"""Paired scene-clustered count utility comparison after all six corrected folds."""
from pathlib import Path
import numpy as np,pandas as pd,json
from sklearn.metrics import f1_score,mean_absolute_error,confusion_matrix
P=Path(__file__).resolve().parents[1]
O=P/'results'/'d3ai_scene_gate_04dec'
t='SCENE_C4_lam0p0_s42'
c=O/(t+'_complete_cv_predictions.csv')
if not c.exists():raise RuntimeError('WAIT_FOR_COMPLETED_SIXFOLD_SCENE_C4; no paired C4 comparison yet')
b=pd.read_csv(O/'scene_cv_extratrees_predictions.csv')
a=pd.read_csv(c)
df=b.merge(a[['label','pred_count']].rename(columns={'pred_count':'pred_c4'}),on='label',validate='one_to_one')
assert len(df)==7524
y=df.number_of_users.to_numpy(dtype=int)
p1=df.pred_count.to_numpy(dtype=int);p2=df.pred_c4.to_numpy(dtype=int)
grp=df.scene_candidate_id.to_numpy(dtype=int)
def fm(y,p):
 return f1_score(y,p,labels=list(range(6)),average='macro',zero_division=0)
rng=np.random.default_rng(20261204)
uniq=np.unique(grp);by={g:np.flatnonzero(grp==g) for g in uniq}
diffs=[]
for _ in range(1000):
 ix=np.concatenate([by[g] for g in rng.choice(uniq,len(uniq),replace=True)])
 diffs.append([fm(y[ix],p2[ix])-fm(y[ix],p1[ix]),mean_absolute_error(y[ix],p2[ix])-mean_absolute_error(y[ix],p1[ix])])
di=np.asarray(diffs)
out={'n':len(y),'scene_candidate_count':len(uniq),'reference_extratrees_macro_f1':fm(y,p1),'c4_macro_f1':fm(y,p2),'diff_c4_minus_extra_f1':float(fm(y,p2)-fm(y,p1)),'diff_f1_95ci':[float(np.quantile(di[:,0],q)) for q in (.025,.975)],'diff_mae_95ci':[float(np.quantile(di[:,1],q)) for q in (.025,.975)],'c4_band_metrics':{},'limitations':'Paired resampling by annotated candidate scene, NOT participant independent; some validation folds have no class0 observations.'}
for band in (2.4,5.0):
 ix=df.wifi_band.astype(float).eq(band).to_numpy()
 out['c4_band_metrics'][str(band)]={'fixed6_macro_f1':float(fm(y[ix],p2[ix])),'mae':float(mean_absolute_error(y[ix],p2[ix])),'class0_recall':float((p2[ix & (y==0)]==0).mean())}
(O/'scene_cv_c4_vs_extratrees_paired.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
print(json.dumps(out,indent=2))
