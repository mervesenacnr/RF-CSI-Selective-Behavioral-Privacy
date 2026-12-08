from pathlib import Path
import pandas as pd, numpy as np, hashlib, json
from sklearn.model_selection import StratifiedGroupKFold
P=Path(__file__).resolve().parents[1]
OUT=P/'results'/'d3ai_scene_gate_04dec'
OUT.mkdir(parents=True,exist_ok=True)
ann=pd.read_csv(P/'data/wimans/annotation.csv',low_memory=False)
m=pd.read_csv(P/'results/wimans_exp4a_extended_scaling/manifests/cv_manifest_6fold.csv',low_memory=False)
ann['group_id']=ann['label'].astype(str).str.split('_').str[1].astype(int)
ann['sample_idx']=ann['label'].astype(str).str.split('_').str[2].astype(int)
seqcols=['number_of_users']+[c for c in ann if c.startswith('user_')]
catalog=[]
for gid,g in ann.groupby('group_id'):
 g=g.sort_values('sample_idx')
 s=g[seqcols].fillna('<missing>').astype(str).to_csv(index=False,header=False)
 fp=hashlib.sha256(s.encode()).hexdigest()[:16]
 catalog.append({'group_id':int(gid),'environment':str(g.environment.iloc[0]),'wifi_band':str(g.wifi_band.iloc[0]),'number_of_users':int(g.number_of_users.iloc[0]),'annotation_signature':fp,'n_rows':len(g)})
cat=pd.DataFrame(catalog).sort_values('group_id')
cat['scene_candidate_key']=cat['environment']+'::'+cat['annotation_signature']
cat['scene_candidate_id']=cat['scene_candidate_key'].astype('category').cat.codes
cat.to_csv(OUT/'candidate_scene_catalog.csv',index=False)
m=m.merge(cat[['group_id','scene_candidate_id','annotation_signature','scene_candidate_key']],on='group_id',how='left',validate='many_to_one')
assert m.scene_candidate_id.notna().all()
pairs=m[['group_id','cv_fold','scene_candidate_id']].drop_duplicates()
conflicts=pairs.groupby('scene_candidate_id').agg(n_dev_groups=('group_id','size'),num_folds=('cv_fold','nunique'),folds=('cv_fold',lambda x:','.join(map(str,sorted(x.unique())))),gids=('group_id',lambda x:','.join(map(str,sorted(x))))).reset_index()
conflicts['crossfold']=conflicts.num_folds>1
conflicts.to_csv(OUT/'old_manifest_scene_conflicts.csv',index=False)
print('FULL_ANNOTATION_GROUPS',len(cat),'SCENE_CANDIDATES',cat.scene_candidate_id.nunique(),'GROUPS_PER_SCENE',cat.groupby('scene_candidate_id').size().value_counts().to_dict())
print('DEVELOPMENT_GROUPS',pairs.group_id.nunique(),'SCENE_CANDIDATES',pairs.scene_candidate_id.nunique(),'CROSS_FOLD_SCENE_CANDIDATES',int(conflicts.crossfold.sum()))
print('CANDIDATE_PAIR_SIZE_IN_DEVELOPMENT',conflicts.n_dev_groups.value_counts().sort_index().to_dict())
print('C0_SCENE_CANDIDATES',pairs.merge(cat[['group_id','number_of_users']],on='group_id').query('number_of_users==0').scene_candidate_id.nunique())
# Exactly one canonical mapping per metadata-identified scene within the same environment.
# Reassign development folds using one fixed, prespecified seed, without inspecting model outcomes.
sgkf=StratifiedGroupKFold(n_splits=6,shuffle=True,random_state=20261204)
m['new_cv_fold']=-1
for k,(_,v) in enumerate(sgkf.split(m,np.asarray(m['number_of_users']),groups=m['scene_candidate_id'])):
 m.loc[m.index[v],'new_cv_fold']=k
assert (m.new_cv_fold>=0).all()
assert m.groupby('scene_candidate_id').new_cv_fold.nunique().eq(1).all()
assert m.groupby('group_id').new_cv_fold.nunique().eq(1).all()
assert set(m.provisional_fold.unique())=={0,1}
fold_stats=pd.crosstab(m.new_cv_fold,m.number_of_users).reindex(columns=list(range(6)),fill_value=0)
fold_stats.to_csv(OUT/'new_fold_occupancy_support.csv')
band_stats=pd.crosstab(m.new_cv_fold,m.wifi_band)
band_stats.to_csv(OUT/'new_fold_band_support.csv')
outm=m.drop(columns=['cv_fold']).rename(columns={'new_cv_fold':'cv_fold'})
outm.to_csv(OUT/'cv_manifest_6fold_scene_candidate_grouped.csv',index=False)
report={'original_annotation_groups':int(len(cat)),'candidate_scene_groups':int(cat.scene_candidate_id.nunique()),'development_groups':int(pairs.group_id.nunique()),'development_scene_candidate_groups':int(pairs.scene_candidate_id.nunique()),'crossfold_scene_candidate_conflicts_previous_manifest':int(conflicts.crossfold.sum()),'crossfold_scene_candidate_conflicts_new_manifest':int((outm.groupby('scene_candidate_id').cv_fold.nunique()>1).sum()),'dev_count0_scenes':int(pairs.merge(cat[['group_id','number_of_users']],on='group_id').query('number_of_users==0').scene_candidate_id.nunique()),'fold_class_support':fold_stats.astype(int).to_dict(orient='index'),'note':'Matching annotated scenario signatures within each environment identifies candidate cross-band scene groups; does not certify acquisition-time identity. Participant identifiers absent; Fold2 historical holdout excluded.'}
(OUT/'scene_gate_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2))
