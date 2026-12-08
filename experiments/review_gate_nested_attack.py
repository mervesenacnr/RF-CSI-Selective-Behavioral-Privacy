"""Strong C4 activity attackers on proper nested (inner-epoch-selected) scene-candidate CV.
Requires SIX completed nested outer models for each (lambda, seed). No historical Fold2.
"""
from pathlib import Path
import argparse,sys,json,hashlib
import numpy as np,pandas as pd,torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score
P=Path(__file__).resolve().parents[1];sys.path.insert(0,str(P/'src'))
from optimization import exp4b_data as data
from optimization.exp4b_models import MultiBranchCSINet
from optimization.exp6_metrics import run_6fold_attacker_eval
from review_gate_strong_attackers import boot_delta,score
O=P/'results'/'d3ai_scene_gate_04dec';MAN=O/'cv_manifest_6fold_scene_candidate_grouped.csv'
def modelprefix(lam,seed):return 'NESTED_C4_lam'+str(lam).replace('.','p')+'_s'+str(seed)
def bundle(tag,k,m,arr,device):
 path=O/'nested_model'/(tag+'_outer'+str(k)+'_fold0_best.pt')
 c=torch.load(path,map_location='cpu',weights_only=False)
 assert c['arch']=='C4'
 model=MultiBranchCSINet(arch='C4',stem_ch=96,emb_dim=64,fusion='concat',head_type='flat',ordinal_aux=False).to(device)
 model.load_state_dict(c['state_dict']);model.eval()
 sc=c['scalers']
 n=len(m);z=np.empty((n,64),dtype=np.float32);pr=np.empty(n,dtype=np.int64)
 with torch.inference_mode():
  for i in range(0,n,128):
   j=min(i+128,n)
   raw=np.clip(arr['xc_raw'][i:j].astype(np.float32)/sc['raw_rms'],-10,10)
   den=np.clip(arr['xc_den'][i:j].astype(np.float32)/sc['den_rms'],-10,10)
   spec=np.clip((arr['spec'][i:j]-sc['spec_mu'])/sc['spec_sd'],-10,10).astype(np.float32)
   qual=np.clip((arr['qual'][i:j]-sc['qual_mu'])/sc['qual_sd'],-10,10).astype(np.float32)
   out=model(torch.from_numpy(raw).to(device),torch.from_numpy(den).to(device),
     torch.from_numpy(spec).to(device),torch.from_numpy(qual).to(device))
   z[i:j]=out['z'].cpu().numpy();pr[i:j]=out['logits'].argmax(-1).cpu().numpy()
 del model
 if device.type=='cuda':torch.cuda.empty_cache()
 return z,pr
def main():
 ar=argparse.ArgumentParser()
 ar.add_argument('--lam',type=float,default=0.0)
 ar.add_argument('--seed',type=int,default=42)
 ar.add_argument('--attacker-seed',type=int,default=701)
 ar.add_argument('--surface',choices=['oracle','predicted','both'],default='oracle')
 ar.add_argument('--attacker',choices=['linear','res_mlp_strong','both'],default='res_mlp_strong')
 a=ar.parse_args()
 p=modelprefix(a.lam,a.seed)
 missing=[k for k in range(6) if not (O/'nested_model'/(p+'_outer'+str(k)+'_fold0_best.pt')).exists() or not (O/(p+'_outer'+str(k)+'_outer_predictions.csv')).exists()]
 if missing:raise RuntimeError('NESTED NOT COMPLETE: outer folds '+str(missing))
 m=pd.read_csv(MAN)
 assert len(m)==7524 and m.groupby('scene_candidate_id').cv_fold.nunique().eq(1).all()
 assert set(m.provisional_fold.unique())=={0,1}
 arrays=data.load_cached_arrays()
 dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
 z={};pred={}
 for k in range(6):
  z[k],pred[k]=bundle(p,k,m,arrays,dev)
  print('NESTED_ATTACK_BUNDLE',k,flush=True)
 ma=m.copy();ma['group_id']=ma['scene_candidate_id']
 occ=m.number_of_users.to_numpy(dtype=int)>0
 yt=m.loc[occ,data.ACTIVITY_COLS].to_numpy(dtype=int)
 groups=m.loc[occ,'scene_candidate_id'].to_numpy(dtype=int)
 trueoh=np.eye(6,dtype=np.float32)[m.number_of_users.to_numpy(dtype=int)]
 atypes=('linear','res_mlp_strong') if a.attacker=='both' else (a.attacker,)
 surfaces=('oracle','predicted') if a.surface=='both' else (a.surface,)
 results=[]
 for atype in atypes:
  for surf in surfaces:
   cf=lambda k:trueoh if surf=='oracle' else np.eye(6,dtype=np.float32)[pred[k]]
   seedtuple=(a.attacker_seed,)
   ref=run_6fold_attacker_eval(ma,lambda k:(cf(k),6),(atype,),seedtuple,dev)[(atype,a.attacker_seed)]
   rep=run_6fold_attacker_eval(ma,lambda k:(np.concatenate([cf(k),z[k]],axis=1),6),(atype,),seedtuple,dev)[(atype,a.attacker_seed)]
   rap=score(yt,ref[0]);ap=score(yt,rep[0])
   row={'model':p,'surface':surf,'attacker':atype,'count_only_ap':rap,'count_plus_z_ap':ap,
        'incremental_ap':ap-rap,'scene_cluster_delta_ci95':boot_delta(yt,ref[0],rep[0],groups),'n':len(yt)}
   results.append(row);print('ATTACK_NESTED',json.dumps(row),flush=True)
   df=m.loc[occ,['label','scene_candidate_id','cv_fold','number_of_users']].copy()
   for j,n in enumerate(data.ACTIVITY_COLS):
    df['y_'+n]=yt[:,j];df['ref_'+n]=ref[0][:,j];df['z_'+n]=rep[0][:,j]
   df.to_csv(O/(p+'_'+atype+'_'+surf+'_nested_activity_oof.csv'),index=False)
 result={'model':p,'manifest_sha256':hashlib.sha256(MAN.read_bytes()).hexdigest(),
 'results':results,'protocol':'scene-candidate K6 with INNER separate model-selection groups and OUTER untouched evaluation scenes; aligned fold-specific representations and independent scene-group inner attacker validation','limitations':'No participant/session independent generalization; finite attacker family; prior C4 model architecture selected during exploratory research.'}
 (O/(p+'_nested_strong_attack.json')).write_text(json.dumps(result,indent=2),encoding='utf-8')
if __name__=='__main__':main()
