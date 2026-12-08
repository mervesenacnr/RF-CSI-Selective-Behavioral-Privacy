"""Signal-feature positive control on corrected scene-candidate K6 split.
B4 features are derived from CSI signal (never metadata predictors). This is not raw-CSI end-to-end.
Independent multi-output ExtraTrees attacker on only occupied scenes; compare to
OOF count-only reference on exactly the same validation examples.
"""
from pathlib import Path
import numpy as np,pandas as pd,json
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import average_precision_score
P=Path(__file__).resolve().parents[1]
O=P/'results'/'d3ai_scene_gate_04dec'
m=pd.read_csv(O/'cv_manifest_6fold_scene_candidate_grouped.csv')
a_cols=['act_'+s for s in ['nothing','walk','rotation','jump','wave','lie_down','pick_up','sit_down','stand_up']]
full=np.load(P/'results/wimans_exp3b_indicon_ablation_27nov/features/b4_hampel_savgol_seg.npy',mmap_mode='r')
occupied=m.number_of_users.to_numpy()>0
y=m.loc[occupied,a_cols].to_numpy(dtype=int)
ids=np.flatnonzero(occupied)
pr=np.zeros((len(ids),9),dtype=np.float64)
for k in range(6):
 tr=(m.cv_fold.to_numpy()!=k)&occupied
 va=(m.cv_fold.to_numpy()==k)&occupied
 assert set(m.loc[tr,'scene_candidate_id']).isdisjoint(set(m.loc[va,'scene_candidate_id']))
 mod=ExtraTreesClassifier(n_estimators=80,min_samples_leaf=2,max_features='sqrt',n_jobs=2,random_state=20261204)
 mod.fit(np.asarray(full[tr],dtype=np.float32),m.loc[tr,a_cols].to_numpy(dtype=int))
 probs=mod.predict_proba(np.asarray(full[va],dtype=np.float32))
 pos=np.flatnonzero(m.loc[occupied,'cv_fold'].to_numpy()==k)
 for j in range(9):
  cls=mod.classes_[j]
  pj=np.full(len(pos),float(cls[0]),dtype=np.float64) if len(cls)==1 else probs[j][:,np.flatnonzero(cls==1)[0]]
  pr[pos,j]=pj
 print('POSCTRL_FOLD',k,'N',len(pos),flush=True)
ref=pd.read_csv(O/'scene_disjoint_count_only_oof.csv')
assert ref.label.tolist()==m.loc[occupied,'label'].tolist()
refpr=ref[['p_'+s for s in a_cols]].to_numpy(dtype=float)
ap_per=[float(average_precision_score(y[:,j],pr[:,j])) for j in range(9)]
ref_per=[float(average_precision_score(y[:,j],refpr[:,j])) for j in range(9)]
strong=float(np.mean(ap_per));base=float(np.mean(ref_per))
groups=m.loc[occupied,'scene_candidate_id'].to_numpy(dtype=int)
uniq=np.unique(groups);by={g:np.flatnonzero(groups==g) for g in uniq}
rng=np.random.default_rng(20261204)
diff=[]
for _ in range(1000):
 ix=np.concatenate([by[g] for g in rng.choice(uniq,len(uniq),replace=True)])
 if all(np.unique(y[ix,j]).size==2 for j in range(9)):
  diff.append(np.mean([average_precision_score(y[ix,j],pr[ix,j])-average_precision_score(y[ix,j],refpr[ix,j]) for j in range(9)]))
out={'experiment':'B4 engineered CSI signal feature vs true-count-only signal-leakage positive control',
      'grouping':'candidate scene-disjoint sixfold development, no historical Fold2',
      'attacker':'multi-output ExtraTrees 80 trees, feature sqrt, leaf2, no validation hyperparameter tuning',
      'signal_only_macro_auprc':strong,
      'count_only_logistic_macro_auprc':base,
      'delta_macro_auprc':strong-base,
      'scene_clustered_delta_ci95':[float(np.quantile(diff,q)) for q in (.025,.975)] if diff else None,
      'per_activity_signal_ap':dict(zip(a_cols,ap_per)),
      'per_activity_count_ap':dict(zip(a_cols,ref_per)),
      'limitations':'The baseline and signal attacker are different families, so the difference is a positive-control diagnostic, not a fair trained-model privacy gain. Features are handcrafted B4, not raw CSI. 48 candidate occupied scenes do not imply participant independence.'}
(O/'scene_b4_positive_control.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
pred=m.loc[occupied,['label','scene_candidate_id','number_of_users','cv_fold']].copy()
for j,name in enumerate(a_cols):
 pred['true_'+name]=y[:,j]
 pred['p_'+name]=pr[:,j]
pred.to_csv(O/'scene_b4_positive_control_oof.csv',index=False)
print(json.dumps({k:v for k,v in out.items() if k not in ('per_activity_signal_ap','per_activity_count_ap')},indent=2),flush=True)
