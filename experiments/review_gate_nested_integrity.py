"""Integrity audit for strict nested-CV outer holdout and model-selection splits."""
from pathlib import Path
import json,hashlib,pandas as pd,numpy as np
from sklearn.model_selection import GroupShuffleSplit
P=Path(__file__).resolve().parents[1];O=P/'results'/'d3ai_scene_gate_04dec'
m=pd.read_csv(O/'cv_manifest_6fold_scene_candidate_grouped.csv')
results=[]
for seed in (42,43,44):
 for lam in (0.0,0.1,0.3,1.0):
  for k in range(6):
   t='NESTED_C4_lam'+str(lam).replace('.','p')+'_s'+str(seed)+'_outer'+str(k)
   path=O/(t+'_outer_summary.json')
   if not path.exists():continue
   ix_tr=np.flatnonzero(m.cv_fold.to_numpy()!=k)
   ix_te=np.flatnonzero(m.cv_fold.to_numpy()==k)
   inner=m.iloc[ix_tr].reset_index(drop=True)
   ss=GroupShuffleSplit(n_splits=1,test_size=.20,random_state=20261204+seed+k*17)
   ii,iv=next(ss.split(inner,groups=inner.scene_candidate_id))
   sc_train=set(inner.iloc[ii].scene_candidate_id)
   sc_val=set(inner.iloc[iv].scene_candidate_id)
   sc_test=set(m.iloc[ix_te].scene_candidate_id)
   assert not sc_train.intersection(sc_val)
   assert not sc_train.intersection(sc_test)
   assert not sc_val.intersection(sc_test)
   rp=pd.read_csv(O/(t+'_outer_predictions.csv'))
   assert set(rp.label)==set(m.iloc[ix_te].label)
   assert len(rp)==len(ix_te) and len(rp)==rp.label.nunique()
   meta=json.loads(path.read_text())
   assert meta['n_inner_train']==len(ii) and meta['n_inner_val']==len(iv)
   out=dict(t,**{}) if False else {'tag':t,'n_train_scene':len(sc_train),'n_inner_val_scene':len(sc_val),'n_outer_scene':len(sc_test),
    'train_val_scene_overlap':0,'train_test_scene_overlap':0,'inner_val_test_scene_overlap':0,'prediction_set_matches_outer':True,
    'inner_train_scene_ids':sorted(sc_train),'inner_validation_scene_ids':sorted(sc_val),'outer_evaluation_scene_ids':sorted(sc_test)}
   results.append(out)
(O/'nested_split_integrity.json').write_text(json.dumps({'completed_runs':results,'all_passed':True,'note':'Rows derived from original full manifest and deterministic GroupShuffleSplit seeds; verified recorded outer predictions.'},indent=2))
print('NESTED_AUDITED',len(results))
