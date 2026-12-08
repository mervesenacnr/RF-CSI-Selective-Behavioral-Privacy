"""Hard reviewer pass-gates for scene grouping and stale-model exclusion."""
from pathlib import Path
import json,numpy as np,pandas as pd
P=Path(__file__).resolve().parents[1]
O=P/'results'/'d3ai_scene_gate_04dec'
ann=pd.read_csv(P/'data/wimans/annotation.csv')
old=pd.read_csv(P/'results/wimans_exp4a_extended_scaling/manifests/cv_manifest_6fold.csv')
new=pd.read_csv(O/'cv_manifest_6fold_scene_candidate_grouped.csv')
cat=pd.read_csv(O/'candidate_scene_catalog.csv')
idx=np.load(P/'results/wimans_aa_ablation_27nov/cache/fold01_global_indices.npy')
checks={}
def check(n,ok):
 checks[n]=bool(ok)
 if not ok: raise AssertionError(n)
check('all114_source_groups',len(cat)==114)
check('57_conservative_pair_candidates',cat.scene_candidate_id.nunique()==57)
check('each_full_candidate_two_bands',cat.groupby('scene_candidate_id').wifi_band.nunique().eq(2).all())
check('development_sample_alignment_original_annotation',new.label.astype(str).equals(ann.iloc[idx].label.astype(str).reset_index(drop=True)))
check('same_samples_as_old',new.label.tolist()==old.label.tolist())
check('old_manifest_crossfold_conflict_reproduced',
    int(new[['group_id','scene_candidate_id']].drop_duplicates().merge(old[['group_id','cv_fold']].drop_duplicates(),on='group_id').groupby('scene_candidate_id').cv_fold.nunique().gt(1).sum())==22)
check('scene_grouping_zero_cv_crossfold',new.groupby('scene_candidate_id').cv_fold.nunique().eq(1).all())
check('original_grouping_zero_cv_crossfold',new.groupby('group_id').cv_fold.nunique().eq(1).all())
check('sixfold_exists',sorted(new.cv_fold.unique())==list(range(6)))
check('historical_fold2_not_reintroduced',set(new.provisional_fold.unique())=={0,1})
check('only_two_independent_zero_scenes',new.loc[new.number_of_users.eq(0),'scene_candidate_id'].nunique()==2)
check('activity_labels_are_binary',set(np.unique(new[[c for c in new if c.startswith('act_')]].to_numpy())).issubset({0,1}))
bc=json.loads((O/'count_only_baseline_report.json').read_text())
check('new_count_only_baseline_valid',0.0<=bc['macro_auprc']<=1.0 and bc['n_occupied']==7128)
(O/'scientific_gate_tests.json').write_text(json.dumps({'checks':checks,'passed':len(checks),'total':len(checks)},indent=2),encoding='utf-8')
print(json.dumps({'checks':checks,'passed':len(checks),'total':len(checks)},indent=2))
