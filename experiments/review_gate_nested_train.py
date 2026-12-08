"""Strict nested scene-candidate CV: epoch selection on INNER scenes; outer fold never used for model selection.
C4 GRL params are held fixed. Outer train -> inner train/validation, outer test remains untouched.
No historical Fold2. Results are development-selected scenario CV, not participant independent.
"""
from pathlib import Path
import argparse,sys,hashlib,json
import numpy as np,pandas as pd,torch
import torch.nn.functional as F
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error
P=Path(__file__).resolve().parents[1];sys.path.insert(0,str(P/'src'))
from optimization import exp4b_data as data,run_exp4b_phase1_to_3 as train
from optimization.exp4b_models import MultiBranchCSINet
from optimization.metrics_canonical import fixed6_macro_f1
O=P/'results'/'d3ai_scene_gate_04dec';MAN=O/'cv_manifest_6fold_scene_candidate_grouped.csv'
def tag(l,s,k):return 'NESTED_C4_lam'+str(l).replace('.','p')+'_s'+str(s)+'_outer'+str(k)
def sliced_arrays(arr,ix):
 out={}
 for f in ('xc_raw','xc_den','spec','qual'):
  out[f]=np.asarray(arr[f][ix]).copy()
  out[f+'_t']=torch.from_numpy(out[f])
 return out
def validate_output(t,k,m,arr,device):
 ck=torch.load(train.MODEL_DIR/(t+'_fold0_best.pt'),map_location='cpu',weights_only=False)
 model=MultiBranchCSINet(arch='C4',stem_ch=96,emb_dim=64,fusion='concat',head_type='flat',ordinal_aux=False).to(device)
 model.load_state_dict(ck['state_dict']);model.eval()
 sc=ck['scalers']
 outer=np.flatnonzero(m.cv_fold.to_numpy()==k)
 pred=[];prob=[]
 with torch.inference_mode():
  for i in range(0,len(outer),128):
   ix=outer[i:i+128]
   raw=torch.from_numpy(np.clip(arr['xc_raw'][ix].astype('float32')/sc['raw_rms'],-10,10)).to(device)
   den=torch.from_numpy(np.clip(arr['xc_den'][ix].astype('float32')/sc['den_rms'],-10,10)).to(device)
   spec=torch.from_numpy(np.clip((arr['spec'][ix]-sc['spec_mu'])/sc['spec_sd'],-10,10).astype('float32')).to(device)
   qual=torch.from_numpy(np.clip((arr['qual'][ix]-sc['qual_mu'])/sc['qual_sd'],-10,10).astype('float32')).to(device)
   logits=model(raw,den,spec,qual)['logits']
   pb=F.softmax(logits,dim=-1)
   prob.append(pb.cpu().numpy());pred.append(pb.argmax(dim=1).cpu().numpy())
 pr=np.concatenate(pred);pb=np.concatenate(prob)
 output=m.iloc[outer][['label','group_id','scene_candidate_id','cv_fold','wifi_band','number_of_users']].copy()
 output=output.rename(columns={'number_of_users':'true_count'})
 output['pred_count']=pr
 for c in range(6):output[f'prob_{c}']=pb[:,c]
 outfn=O/(t+'_outer_predictions.csv');output.to_csv(outfn,index=False)
 f1=fixed6_macro_f1(output.true_count.to_numpy(),pr)
 mae=float(mean_absolute_error(output.true_count,pr))
 print('OUTER_EVALUATION',t,'n',len(output),'f1',f1,'mae',mae,flush=True)
 return {'tag':t,'fold':k,'n_outer':len(output),'f1_fixed6':f1,'mae':mae,'prediction_path':str(outfn)}
def main():
 ar=argparse.ArgumentParser()
 ar.add_argument('--lam',nargs='+',type=float,default=[0.0])
 ar.add_argument('--seed',nargs='+',type=int,default=[42])
 ar.add_argument('--outer-fold',nargs='+',type=int,default=list(range(6)))
 args=ar.parse_args()
 m=pd.read_csv(MAN,low_memory=False)
 assert len(m)==7524 and m.groupby('scene_candidate_id').cv_fold.nunique().eq(1).all()
 assert m.provisional_fold.isin([0,1]).all()
 digest=hashlib.sha256(MAN.read_bytes()).hexdigest()
 for k in range(6):assert len(m[m.cv_fold==k])>0
 for key,folder in [('MODEL_DIR','nested_model'),('HIST_DIR','nested_hist'),('PRED_DIR','nested_pred'),('METRIC_DIR','nested_metric'),('FIG_DIR','nested_fig')]:
  path=O/folder;path.mkdir(parents=True,exist_ok=True);setattr(train,key,path)
 device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
 arrays=data.load_cached_arrays()
 for seed in args.seed:
  for lam in args.lam:
   for k in args.outer_fold:
    assert 0<=k<6
    t=tag(lam,seed,k)
    ix_train=np.flatnonzero(m.cv_fold.to_numpy()!=k)
    ix_outer=np.flatnonzero(m.cv_fold.to_numpy()==k)
    outer_sc=set(m.iloc[ix_outer].scene_candidate_id)
    inner_sc=set(m.iloc[ix_train].scene_candidate_id)
    assert not outer_sc.intersection(inner_sc)
    sub=m.iloc[ix_train].copy().reset_index(drop=True)
    gss=GroupShuffleSplit(n_splits=1,test_size=0.20,random_state=20261204+seed+k*17)
    ii,iv=next(gss.split(sub,groups=sub.scene_candidate_id))
    assert not set(sub.iloc[ii].scene_candidate_id).intersection(set(sub.iloc[iv].scene_candidate_id))
    # Train 4/5 of original outer training and validate on remaining 1/5; DO NOT use outer test for epoch selection.
    inner_order=np.concatenate([ii,iv])
    inner_manifest=sub.iloc[inner_order].copy().reset_index(drop=True)
    inner_manifest['cv_fold']=np.where(np.arange(len(inner_order))>=len(ii),0,1)
    # "train_and_eval_fold" checks group IDs but not split history; we supply exactly the inner data.
    global_ix=ix_train[inner_order]
    input_arr=sliced_arrays(arrays,global_ix)
    print('START_NESTED',t,'outer_fold',k,'train_groups',sub.iloc[ii].scene_candidate_id.nunique(),
      'inner_val_groups',sub.iloc[iv].scene_candidate_id.nunique(),'heldout_outer_groups',len(outer_sc),flush=True)
    train.train_and_eval_fold(run_tag=t,fold_k=0,manifest_df=inner_manifest,arrays=input_arr,
      device=device,arch='C4',stem_ch=96,fusion='concat',head_type='flat',
      ordinal_aux=False,aug_mode='standard',domain_coral_weight=0.0,
      grl_lam_max=lam,seed=seed)
    record=validate_output(t,k,m,arrays,device)
    record.update({'seed':seed,'lambda_max':lam,'manifest_sha256':digest,'n_inner_train':len(ii),'n_inner_val':len(iv),
       'n_outer_train':len(ix_train),'n_outer_val':len(ix_outer),
       'selection':'scene-disjoint inner validation; fixed hyperparams, outer fold not used to select epoch'})
    (O/(t+'_outer_summary.json')).write_text(json.dumps(record,indent=2),encoding='utf-8')
    del input_arr
    if device.type=='cuda':torch.cuda.empty_cache()
 print('RUN_FINISHED',flush=True)
if __name__=='__main__':main()
