from pathlib import Path
import pandas as pd,json,numpy as np
P=Path(__file__).resolve().parents[1];O=P/'results'/'d3ai_scene_gate_04dec'
m=pd.read_csv(O/'cv_manifest_6fold_scene_candidate_grouped.csv')
e=pd.read_csv(O/'scene_cv_extratrees_predictions.csv')
t='SCENE_C4_lam0p0_s42'
c=pd.read_csv(O/(t+'_complete_cv_predictions.csv'))
scenes=sorted(m.loc[m.number_of_users.eq(0),'scene_candidate_id'].unique())
out=[]
for scene in scenes:
 rows=m.loc[m.scene_candidate_id.eq(scene)&m.number_of_users.eq(0)]
 tab=rows[['label','wifi_band','cv_fold']].merge(e[['label','pred_count']],on='label',validate='one_to_one').merge(c[['label','pred_count']].rename(columns={'pred_count':'pred_c4'}),on='label',validate='one_to_one')
 for band,g in tab.groupby('wifi_band'):
  out.append({'scene_candidate_id':int(scene),'band':float(band),'n':len(g),'fold':int(g.cv_fold.iloc[0]),
  'extratrees_empty_recall':float((g.pred_count==0).mean()),
  'c4_empty_recall':float((g.pred_c4==0).mean())})
(O/'class0_scene_level_error_audit.json').write_text(json.dumps({'scene_count':len(scenes),'groups':out,'limitation':'Only two distinct scene-candidate groups; per-scene recall cannot imply unseen-empty-scene generalization.'},indent=2))
print(json.dumps(out,indent=2))
