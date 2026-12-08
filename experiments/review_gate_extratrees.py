"""Pre-registered simple count baseline, corrected scene-candidate 6fold CV.
Signal-derived B4 features only, no environment/band/group/label predictors.
No tuning on validation outcomes; uses one fixed ExtraTrees configuration.
"""
from pathlib import Path
import json,numpy as np,pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import mean_absolute_error, confusion_matrix, classification_report
P=Path(__file__).resolve().parents[1]
O=P/'results'/'d3ai_scene_gate_04dec'
m=pd.read_csv(O/'cv_manifest_6fold_scene_candidate_grouped.csv')
X=np.load(P/'results/wimans_exp3b_indicon_ablation_27nov/features/b4_hampel_savgol_seg.npy',mmap_mode='r')
assert X.shape==(7524,3316)
y=m.number_of_users.to_numpy(dtype=int)
pred=np.full(len(m),-1,dtype=int)
for k in range(6):
 tr=m.cv_fold.to_numpy()!=k
 te=~tr
 assert set(m.loc[tr,'scene_candidate_id']).isdisjoint(set(m.loc[te,'scene_candidate_id']))
 mod=ExtraTreesClassifier(n_estimators=100,max_features='sqrt',min_samples_leaf=2,
                          class_weight='balanced',random_state=20261204,n_jobs=2)
 mod.fit(np.asarray(X[tr],dtype=np.float32),y[tr])
 pred[te]=mod.predict(np.asarray(X[te],dtype=np.float32))
 print('FOLD',k,'n',int(te.sum()),'n_c0',int(sum(y[te]==0)),flush=True)
assert (pred>=0).all()
from sklearn.metrics import f1_score
band=m.wifi_band.to_numpy(dtype=float)
stats={'model':'ExtraTrees/B4 fixed 100 trees, balanced, leaf=2, no per-fold hyperparameter tuning',
       'n':len(m),'macro_f1':float(f1_score(y,pred,labels=list(range(6)),average='macro',zero_division=0)),
       'mae':float(mean_absolute_error(y,pred)),
       'macro_f1_24g':float(f1_score(y[band==2.4],pred[band==2.4],labels=list(range(6)),average='macro',zero_division=0)),
       'macro_f1_5g':float(f1_score(y[band==5.0],pred[band==5.0],labels=list(range(6)),average='macro',zero_division=0)),
       'c0_recall_24g':float(np.mean(pred[(band==2.4)&(y==0)]==0)),
       'c0_recall_5g':float(np.mean(pred[(band==5.0)&(y==0)]==0)),
       'confusion':confusion_matrix(y,pred,labels=list(range(6))).tolist(),
       'per_class':classification_report(y,pred,labels=list(range(6)),output_dict=True,zero_division=0),
       'limitations':'Development estimates only. Two candidate empty-scene groups. Feature provenance requires original deterministic B4 pipeline audit.'}
(O/'scene_cv_extratrees_baseline.json').write_text(json.dumps(stats,indent=2),encoding='utf-8')
o=m[['label','cv_fold','scene_candidate_id','wifi_band','number_of_users']].copy()
o['pred_count']=pred
o.to_csv(O/'scene_cv_extratrees_predictions.csv',index=False)
print(json.dumps({k:v for k,v in stats.items() if k not in ('confusion','per_class')},indent=2),flush=True)
