"""Audit participant appearance overlap using official WiMANS annotation slots user_1..user_6.
These numbered user columns identify the six anonymized volunteers, per official dataset documentation.
"""
from pathlib import Path
import pandas as pd,numpy as np,json
P=Path(__file__).resolve().parents[1];O=P/'results'/'d3ai_scene_gate_04dec'
a=pd.read_csv(P/'data/wimans/annotation.csv',low_memory=False)
m=pd.read_csv(O/'cv_manifest_6fold_scene_candidate_grouped.csv',low_memory=False)
cols=[f'user_{i}_activity' for i in range(1,7)]
id_ann=a[['label']+cols].copy()
assert id_ann.label.is_unique
df=m[['label','cv_fold','scene_candidate_id']].merge(id_ann,on='label',validate='one_to_one')
coverage={}
for fold in range(6):
 va=df[df.cv_fold==fold];tr=df[df.cv_fold!=fold]
 seen_va=[i for i,col in enumerate(cols,1) if va[col].notna().any()]
 seen_tr=[i for i,col in enumerate(cols,1) if tr[col].notna().any()]
 coverage[str(fold)]={'validation_volunteers':seen_va,'training_volunteers':seen_tr,
 'participant_overlap':sorted(set(seen_va)&set(seen_tr)),
 'per_person_val_records':{str(i):int(va[cols[i-1]].notna().sum()) for i in range(1,7)},
 'n_validation_candidate_scenes':int(va.scene_candidate_id.nunique())}
out={'analysis':'Anonymized volunteer IDs recorded in WiMANS user_1..user_6 slots','folds':coverage,
 'all_folds_have_participant_overlap':all(len(v['participant_overlap'])>0 for v in coverage.values()),
 'fully_subject_disjoint':all(len(v['participant_overlap'])==0 for v in coverage.values()),
 'source':'WiMANS authors 2024 official supplemental A.2-A.3, https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/05826-supp.pdf',
 'limitations':'This reports participant appearances, not session independence. Different people can co-occur in the same recording.'}
(O/'participant_overlap_audit.json').write_text(json.dumps(out,indent=2))
print('VOLUNTEERS_BY_FOLD',json.dumps({k:v['participant_overlap'] for k,v in coverage.items()}))
print('SUBJECT_INDEPENDENCE',out['fully_subject_disjoint'])
