"""Band and occupancy-class error audit on strict nested scenario CV.
Uses recorded out-of-fold predictions; no model fitting or hyperparameter tuning.
"""
from pathlib import Path
import json,numpy as np,pandas as pd
from sklearn.metrics import f1_score,mean_absolute_error,confusion_matrix,classification_report
P=Path(__file__).resolve().parents[1]; O=P/'results'/'d3ai_scene_gate_04dec'
result={}
for lam in (0.,.1,.3,1.):
 tag=f'NESTED_C4_lam{str(lam).replace(".","p")}_s42'
 path=O/(tag+'_sixfold_nested_predictions.csv')
 if not path.exists():continue
 df=pd.read_csv(path)
 assert len(df)==7524 and df.label.nunique()==len(df)
 tabs={}
 for name,sub in [('all',df),('2.4GHz',df.loc[df.wifi_band.astype(float).eq(2.4)]),
                  ('5GHz',df.loc[df.wifi_band.astype(float).eq(5.0)])]:
  y=sub.true_count.to_numpy(dtype=int);p=sub.pred_count.to_numpy(dtype=int)
  rec={str(i):{'n':int(np.sum(y==i)),
      'scene_candidates':int(sub.loc[y==i,'scene_candidate_id'].nunique()),
      'recall':float(np.mean(p[y==i]==i)) if (y==i).any() else None} for i in range(6)}
  tabs[name]={'n':len(sub),'fixed6_macro_f1':float(f1_score(y,p,labels=list(range(6)),average='macro',zero_division=0)),
    'mae':float(mean_absolute_error(y,p)),'class_recall':rec,
    'confusion':confusion_matrix(y,p,labels=list(range(6))).tolist()}
 result[str(lam)]=tabs
out={'scope':'seed42 nested scenario K6; independent outer-fold estimates','results':result,
 'caveats':'Only two candidate empty-scene groups, all six volunteers appear in training and outer validation; do not claim participant independent empty-room detection.'}
(O/'nested_bandwise_classwise_audit.json').write_text(json.dumps(out,indent=2),encoding='utf8')
for lam,g in result.items():
 print('lambda',lam,'bandwise F1',[(b,round(v['fixed6_macro_f1'],4),'c0 recall',round(v['class_recall']['0']['recall'],4)) for b,v in g.items()])
