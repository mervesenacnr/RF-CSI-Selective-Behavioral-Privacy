"""Evaluate post-encoder perturbation and repeated-query leakage on nested scene-candidate C4.
Requires completed INNER-validation C4 lambda=0, seed42 6fold. Does not reuse historical folds.
One seeded stochastic draw per scenario and K; re-run with different seeds for stochastic variability.
"""
from pathlib import Path
import sys, argparse, json, hashlib
import numpy as np,pandas as pd,torch
from sklearn.metrics import f1_score,mean_absolute_error
P=Path(__file__).resolve().parents[1];sys.path.insert(0,str(P/'src'))
from optimization import exp4b_data as data
from optimization.exp6_metrics import run_6fold_attacker_eval
from optimization.run_exp6a_audit_and_strong_attackers import apply_perturbation
from review_gate_nested_attack import bundle
from review_gate_strong_attackers import boot_delta,score
O=P/'results'/'d3ai_scene_gate_04dec';MAN=O/'cv_manifest_6fold_scene_candidate_grouped.csv'
prefix='NESTED_C4_lam0p0_s42'
def main():
 parser=argparse.ArgumentParser()
 parser.add_argument('--control',choices=('mask','gaussian','all'),default='all')
 parser.add_argument('--queries',type=int,nargs='+',default=[1,2,4,8,16])
 parser.add_argument('--seed',type=int,default=20261204)
 args=parser.parse_args()
 for k in range(6):
  assert (O/'nested_model'/(prefix+'_outer'+str(k)+'_fold0_best.pt')).exists()
 m=pd.read_csv(MAN)
 assert m.groupby('scene_candidate_id').cv_fold.nunique().eq(1).all()
 arrays=data.load_cached_arrays()
 device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
 bundles={};preds={};heads={}
 for k in range(6):
  bundles[k],preds[k]=bundle(prefix,k,m,arrays,device)
  ck=torch.load(O/'nested_model'/(prefix+'_outer'+str(k)+'_fold0_best.pt'),map_location='cpu',weights_only=False)
  heads[k]=(ck['state_dict']['count_head.weight'].numpy(),ck['state_dict']['count_head.bias'].numpy())
  print('EXTRACTED_NESTED',k,flush=True)
 groups=m.scene_candidate_id.to_numpy(dtype=int)
 folds=m.cv_fold.to_numpy(dtype=int)
 y=m.number_of_users.to_numpy(dtype=int)
 active=y>0;yt=m.loc[active,data.ACTIVITY_COLS].to_numpy(dtype=int)
 attack_m=m.copy();attack_m['group_id']=attack_m['scene_candidate_id']
 oh=np.eye(6,dtype=np.float32)[y]
 attack_seed=(701,)
 ref=run_6fold_attacker_eval(attack_m,lambda k:(oh,6),('res_mlp_strong',),attack_seed,device)[('res_mlp_strong',701)]
 refap=score(yt,ref[0]);rows=[]
 controls=[('mask',0.6,'mask_aware'),('gaussian',1.5,'naive')]
 if args.control!='all':controls=[c for c in controls if c[0]==args.control]
 for kind,level,mode in controls:
  for K in args.queries:
   label=f'{kind}_{str(level).replace(".","p")}_K{K}'
   z_ctrl={};out_count=np.full(len(m),-1,dtype=int)
   summary=[]
   for k in range(6):
    tr=np.flatnonzero(folds!=k)
    va=np.flatnonzero(folds==k)
    z,frac,cos,mse=apply_perturbation(bundles[k],tr,kind,level,K,mode,args.seed+k)
    z_ctrl[k]=z
    W,b=heads[k]
    logit=z[va]@W.T+b
    out_count[va]=logit.argmax(axis=1)
    summary.append({'fold':k,'recovered_fraction':frac,'cosine':cos,'mse':mse})
   assert (out_count>=0).all()
   measured=run_6fold_attacker_eval(attack_m,
      lambda k:(np.concatenate([oh,z_ctrl[k]],axis=1),6),
      ('res_mlp_strong',),attack_seed,device)[('res_mlp_strong',701)]
   ap=score(yt,measured[0])
   diff=ap-refap
   ci=boot_delta(yt,ref[0],measured[0],groups[active])
   macrof1=float(f1_score(y,out_count,labels=list(range(6)),average='macro',zero_division=0))
   mae=float(mean_absolute_error(y,out_count))
   result={'method':kind,'strength':level,'query_count':K,'attacker':'res_mlp_strong','true_count_ap':refap,
    'true_count_plus_perturbed_z_ap':ap,'incremental_ap':diff,'scene_bootstrap_delta_ci95':ci,
    'macro_f1_count_head_on_perturbed_z':macrof1,'mae_count_head_on_perturbed_z':mae,
    'mean_recovered_fraction':float(np.mean([x['recovered_fraction'] for x in summary])),
    'mean_cosine_with_clean':float(np.mean([x['cosine'] for x in summary])),
    'fold_details':summary,'limitations':'One stochastic realization per run, PAIRED candidate scenes not independent participants, K16 assumes repeated access to same representation and fresh randomness.'}
   rows.append(result)
   df=m.loc[active,['label','scene_candidate_id','cv_fold']].copy()
   for j,n in enumerate(data.ACTIVITY_COLS):
    df['y_'+n]=yt[:,j];df['ref_'+n]=ref[0][:,j];df['z_'+n]=measured[0][:,j]
   df.to_csv(O/('nested_repeated_'+label+'_activity_oof.csv'),index=False)
   print('CONTROL',json.dumps({k:v for k,v in result.items() if k!='fold_details'}),flush=True)
   (O/'nested_perturbation_controls_partial.json').write_text(json.dumps({'manifest_sha256':hashlib.sha256(MAN.read_bytes()).hexdigest(),'results':rows},indent=2),encoding='utf-8')
 final=O/'nested_perturbation_controls_summary.json'
 final.write_text(json.dumps({'base_model':prefix,'seed':args.seed,'manifest_sha256':hashlib.sha256(MAN.read_bytes()).hexdigest(),
  'results':rows,'limitation':'Count utility reported from applying the unmodified count head to perturbed z; deployment can instead count locally on unperturbed z before releasing a perturbed representation.'},indent=2),encoding='utf-8')
 print('DONE',final,flush=True)
if __name__=='__main__':main()
