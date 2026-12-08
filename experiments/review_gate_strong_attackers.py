"""Independent same-encoder-in-fold privacy evaluation on corrected scene-candidate splits.
Refuses to run until ALL SIX fold checkpoints exist for the specified C4-GRL run.
Outputs separate true-count and predicted-count threats. No independent test claims.
"""
from pathlib import Path
import sys,argparse,json,hashlib
import numpy as np,pandas as pd,torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score
P=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(P/'src'))
from optimization import exp4b_data as data
from optimization.exp4b_models import MultiBranchCSINet
from optimization.exp6_metrics import run_6fold_attacker_eval
from optimization.run_exp6a_audit_and_strong_attackers import apply_perturbation
OUT=P/'results'/'d3ai_scene_gate_04dec'
MAN=OUT/'cv_manifest_6fold_scene_candidate_grouped.csv'
ACT=data.ACTIVITY_COLS
def tag(lam,seed): return 'SCENE_C4_lam'+str(lam).replace('.','p')+'_s'+str(seed)
def score(yt,p):
 return float(np.mean([average_precision_score(yt[:,j],p[:,j]) for j in range(9)]))
def boot_delta(yt,p_ref,p_test,groups,reps=1000):
 rng=np.random.default_rng(20261204)
 ids=np.unique(groups)
 by={g:np.flatnonzero(groups==g) for g in ids}
 v=[]
 for i in range(reps):
  sel=np.concatenate([by[g] for g in rng.choice(ids,len(ids),replace=True)])
  if all(np.unique(yt[sel,j]).size==2 for j in range(9)):
   v.append(score(yt[sel],p_test[sel])-score(yt[sel],p_ref[sel]))
 return [float(np.quantile(v,q)) for q in (0.025,0.975)] if v else None
def extract_fold_model(t,k,m,arr,device):
 checkpoint=OUT/'model'/(t+'_fold'+str(k)+'_best.pt')
 ck=torch.load(checkpoint,map_location='cpu',weights_only=False)
 assert ck['fold_k']==k and ck['run_tag']==t
 model=MultiBranchCSINet(arch=ck['arch'],stem_ch=ck['stem_ch'],emb_dim=64,
                         fusion=ck['fusion'],head_type=ck['head_type'],
                         ordinal_aux=ck['ordinal_aux']).to(device)
 model.load_state_dict(ck['state_dict'])
 model.eval();sc=ck['scalers']
 n=len(m);z=np.empty((n,64),dtype=np.float32);pred=np.empty(n,dtype=np.int64)
 with torch.inference_mode():
  for a in range(0,n,128):
   b=min(n,a+128)
   raw=np.clip(arr['xc_raw'][a:b].astype('float32')/sc['raw_rms'],-10,10)
   den=np.clip(arr['xc_den'][a:b].astype('float32')/sc['den_rms'],-10,10)
   spec=np.clip((arr['spec'][a:b]-sc['spec_mu'])/sc['spec_sd'],-10,10).astype('float32')
   qual=np.clip((arr['qual'][a:b]-sc['qual_mu'])/sc['qual_sd'],-10,10).astype('float32')
   oo=model(torch.from_numpy(raw).to(device),torch.from_numpy(den).to(device),
     torch.from_numpy(spec).to(device),torch.from_numpy(qual).to(device))
   z[a:b]=oo['z'].cpu().numpy()
   pred[a:b]=oo['logits'].argmax(dim=-1).cpu().numpy()
 del model
 if device.type=='cuda':torch.cuda.empty_cache()
 return z,pred
def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--lam',type=float,required=True)
 ap.add_argument('--seed',type=int,default=42)
 ap.add_argument('--attacker-seed',type=int,default=701)
 ap.add_argument('--attacker',choices=('linear','res_mlp_strong','both'),default='res_mlp_strong')
 ap.add_argument('--surface',choices=('true','pred','both'),default='true')
 ap.add_argument('--controls',action='store_true',help='evaluate masking/noise and K1/K16')
 args=ap.parse_args()
 m=pd.read_csv(MAN)
 assert len(m)==7524 and m.groupby('scene_candidate_id').cv_fold.nunique().eq(1).all()
 t=tag(args.lam,args.seed)
 missing=[k for k in range(6) if not (OUT/'model'/(t+'_fold'+str(k)+'_best.pt')).exists()]
 if missing: raise RuntimeError('INCOMPLETE_CV: '+t+' missing folds '+str(missing)+'; cannot evaluate strong attackers')
 device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
 print('Loading scene-isolated encoder checkpoints:',t,flush=True)
 arr=data.load_cached_arrays()
 z_by={};pred_by={}
 for k in range(6):
  z_by[k],pred_by[k]=extract_fold_model(t,k,m,arr,device)
  print('aligned_fold',k,flush=True)
 # Use scene-candidate IDs for attacker INNER validation, not the old group IDs.
 attack_m=m.copy();attack_m['group_id']=attack_m['scene_candidate_id']
 active=m.number_of_users.to_numpy()>0
 y=m.loc[active,ACT].to_numpy(dtype=np.int64)
 groups=m.loc[active,'scene_candidate_id'].to_numpy(dtype=int)
 tcount=np.eye(6,dtype=np.float32)[m.number_of_users.to_numpy(dtype=int)]
 attack_seeds=(args.attacker_seed,)
 atk_types=('linear','res_mlp_strong') if args.attacker=='both' else (args.attacker,)
 count_surfaces=('true','pred') if args.surface=='both' else (args.surface,)
 rows=[]
 for atype in atk_types:
  for ct in count_surfaces:
   if ct=='true':
    getcount=lambda k:tcount
   else:
    getcount=lambda k:np.eye(6,dtype=np.float32)[pred_by[k]]
   ref=run_6fold_attacker_eval(attack_m,lambda k:(getcount(k),6),(atype,),attack_seeds,device)[(atype,args.attacker_seed)]
   combined=run_6fold_attacker_eval(attack_m,lambda k:(np.concatenate([getcount(k),z_by[k]],axis=1),6),(atype,),attack_seeds,device)[(atype,args.attacker_seed)]
   r=score(y,ref[0]);v=score(y,combined[0]);ci=boot_delta(y,ref[0],combined[0],groups)
   rows.append(dict(run_tag=t,attacker=atype,count_surface=ct,ref_ap=r,count_plus_z_ap=v,delta_ap=v-r,delta_ci95=ci))
   df=m.loc[active,['label','scene_candidate_id','number_of_users','cv_fold']].copy()
   for j,ac in enumerate(ACT):
    df['y_'+ac]=y[:,j]
    df['ref_'+ac]=ref[0][:,j]
    df['joint_'+ac]=combined[0][:,j]
   df.to_csv(OUT/(t+'_'+atype+'_'+ct+'_activity_oof.csv'),index=False)
   print('ATTACK',rows[-1],flush=True)
 if args.controls:
  # Utility-matching and random masks are sensitivity analyses, NOT formal DP.
  count_ref=np.eye(6,dtype=np.float32)[m.number_of_users.to_numpy(dtype=int)]
  for kind,level,mode in [('mask',0.6,'mask_aware'),('gaussian',1.5,'naive')]:
   for k_query in (1,16):
    z_ctrl={}
    for k in range(6):
     train_idx=np.flatnonzero(m.cv_fold.to_numpy()!=k)
     z_ctrl[k],_,_,_=apply_perturbation(z_by[k],train_idx,kind,level,k_query,mode,20261204+k)
    ref=run_6fold_attacker_eval(attack_m,lambda k:(count_ref,6),('res_mlp_strong',),attack_seeds,device)[('res_mlp_strong',args.attacker_seed)]
    joint=run_6fold_attacker_eval(attack_m,lambda k:(np.concatenate([count_ref,z_ctrl[k]],axis=1),6),('res_mlp_strong',),attack_seeds,device)[('res_mlp_strong',args.attacker_seed)]
    rap=score(y,ref[0]);vap=score(y,joint[0])
    rows.append(dict(run_tag=t,attacker='res_mlp_strong',count_surface='oracle',control=kind,level=level,k_queries=k_query,ref_ap=rap,count_plus_z_ap=vap,delta_ap=vap-rap,delta_ci95=boot_delta(y,ref[0],joint[0],groups)))
    print('CONTROL',rows[-1],flush=True)
 out=OUT/(t+'_attacker_summary.json')
 out.write_text(json.dumps({'model':t,'manifest_sha256':hashlib.sha256(MAN.read_bytes()).hexdigest(),'results':rows,'limitations':'Development CV; scene candidates not certified simultaneous physical recordings or independent participants; other attacks not guaranteed.'},indent=2),encoding='utf-8')
 print('SAVED',out,flush=True)
if __name__=='__main__':main()
