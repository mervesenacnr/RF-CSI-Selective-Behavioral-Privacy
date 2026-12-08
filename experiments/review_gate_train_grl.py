"""Scene-candidate-disjoint C4 GRL validation: no original outputs overwritten.
Run: python experiments/review_gate_train_grl.py --lam 0.0 --seed 42 --fold 0
Run full: python experiments/review_gate_train_grl.py --lam 0.0 0.1 0.3 1.0 --seed 42 43 44 --fold 0 1 2 3 4 5
Only a completed six-fold run may be summarized as CV. All outputs are DEVELOPMENT estimates.
"""
from pathlib import Path
import argparse, json, hashlib, sys, time
import numpy as np, pandas as pd, torch
from sklearn.metrics import mean_absolute_error, confusion_matrix
P=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(P/'src'))
from optimization import run_exp4b_phase1_to_3 as train
from optimization import exp4b_data as data
from optimization.metrics_canonical import fixed6_macro_f1
OUT=P/'results'/'d3ai_scene_gate_04dec'
MAN=OUT/'cv_manifest_6fold_scene_candidate_grouped.csv'
def verify(df):
 assert len(df)==7524 and df.group_id.nunique()==76
 assert df.provisional_fold.isin([0,1]).all()
 assert sorted(df.cv_fold.unique().tolist())==list(range(6))
 assert df.groupby('group_id').cv_fold.nunique().eq(1).all()
 assert df.groupby('scene_candidate_id').cv_fold.nunique().eq(1).all()
def key(lam,seed):
 return 'SCENE_C4_lam'+str(lam).replace('.','p')+'_s'+str(seed)
def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--lam',type=float,nargs='+',default=[0.0])
 ap.add_argument('--seed',type=int,nargs='+',default=[42])
 ap.add_argument('--fold',type=int,nargs='+',default=[0])
 args=ap.parse_args()
 m=pd.read_csv(MAN)
 verify(m)
 digest=hashlib.sha256(MAN.read_bytes()).hexdigest()
 data.CV6_MANIFEST_PATH=MAN
 for n in ('MODEL_DIR','HIST_DIR','PRED_DIR','METRIC_DIR','FIG_DIR'):
  path=OUT/n.lower().replace('_dir','')
  path.mkdir(exist_ok=True,parents=True)
  setattr(train,n,path)
 print('SCENE_PROTOCOL_SHA256',digest,flush=True)
 print('CUDA',torch.cuda.is_available(),torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU',flush=True)
 arrays=data.load_cached_arrays()
 dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
 for seed in args.seed:
  for lam in args.lam:
   tag=key(lam,seed)
   for fold in args.fold:
    assert fold in range(6)
    print('START',tag,'FOLD',fold,flush=True)
    train.train_and_eval_fold(run_tag=tag,fold_k=fold,manifest_df=m,arrays=arrays,
     device=dev,arch='C4',stem_ch=96,fusion='concat',head_type='flat',
     ordinal_aux=False,aug_mode='standard',domain_coral_weight=0.0,grl_lam_max=lam,seed=seed)
   allpred=[]
   for fold in range(6):
    f=train.PRED_DIR/(tag+'_fold'+str(fold)+'_val.csv')
    if not f.exists(): break
    allpred.append(pd.read_csv(f))
   if len(allpred)==6:
    pred=pd.concat(allpred,ignore_index=True)
    assert len(pred)==len(m)
    assert pred.label.nunique()==len(m)
    assert set(pred.label)==set(m.label)
    merged=pred.merge(m[['label','scene_candidate_id','wifi_band']],on='label',validate='one_to_one')
    yt=merged.true_count.to_numpy(dtype=int);yp=merged.pred_count.to_numpy(dtype=int)
    b24=merged.wifi_band.astype(float).eq(2.4).to_numpy()
    c0=b24&(yt==0)
    summary={'tag':tag,'protocol_sha256':digest,'n':len(merged),
     'fixed6_macro_f1':float(fixed6_macro_f1(yt,yp)),
     'mae':float(mean_absolute_error(yt,yp)),
     'f1_24g':float(fixed6_macro_f1(yt[b24],yp[b24])),
     'f1_5g':float(fixed6_macro_f1(yt[~b24],yp[~b24])),
     'c0_recall_24g':float((yp[c0]==0).mean()) if c0.any() else None,
     'count_confusion_matrix':confusion_matrix(yt,yp,labels=list(range(6))).tolist(),
     'note':'Development CV, metadata scene-candidate groups, zero occupancy has only two scene candidates, not participant independent.'}
    (OUT/(tag+'_complete_cv_summary.json')).write_text(json.dumps(summary,indent=2),encoding='utf-8')
    merged.to_csv(OUT/(tag+'_complete_cv_predictions.csv'),index=False)
    print('COMPLETE SIXFOLD',json.dumps(summary),flush=True)
   else:
    print('PARTIAL ONLY',tag,'folds_available',len(allpred),flush=True)
if __name__=='__main__':main()
