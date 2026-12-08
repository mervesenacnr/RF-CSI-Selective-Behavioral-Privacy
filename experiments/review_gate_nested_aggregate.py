"""Summarize exactly six nested outer folds. Strictly refuses partial experiments."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np,pandas as pd
from sklearn.metrics import f1_score,mean_absolute_error,confusion_matrix,classification_report
P=Path(__file__).resolve().parents[1];O=P/'results'/'d3ai_scene_gate_04dec'
M=pd.read_csv(O/'cv_manifest_6fold_scene_candidate_grouped.csv')
def f1(y,p):return float(f1_score(y,p,labels=list(range(6)),average='macro',zero_division=0))
def runner(lam,seed):
 name='NESTED_C4_lam'+str(lam).replace('.','p')+'_s'+str(seed)
 pp=[];hist=[]
 for k in range(6):
  t=name+'_outer'+str(k)
  pred=O/(t+'_outer_predictions.csv')
  meta=O/(t+'_outer_summary.json')
  if not (pred.exists() and meta.exists()):raise RuntimeError('INCOMPLETE_NESTED_CV fold='+str(k))
  x=pd.read_csv(pred);j=json.loads(meta.read_text())
  assert len(x)==j['n_outer'] and x.cv_fold.eq(k).all()
  hist.append(j);pp.append(x)
 d=pd.concat(pp,ignore_index=True)
 assert len(d)==len(M) and d.label.nunique()==len(d) and set(d.label)==set(M.label)
 assert d.groupby('scene_candidate_id').cv_fold.nunique().eq(1).all()
 y=d.true_count.to_numpy(dtype=int);p=d.pred_count.to_numpy(dtype=int)
 g=d.scene_candidate_id.to_numpy(dtype=int)
 band=d.wifi_band.to_numpy(dtype=float)
 rng=np.random.default_rng(20261204)
 u=np.unique(g);by={id:np.flatnonzero(g==id) for id in u}
 rep=[];comp=[]
 b=pd.read_csv(O/'scene_cv_extratrees_predictions.csv')
 d=d.merge(b[['label','pred_count']].rename(columns={'pred_count':'pred_extratrees'}),on='label',validate='one_to_one')
 pe=d.pred_extratrees.to_numpy(dtype=int)
 for _ in range(1000):
  ids=np.concatenate([by[id] for id in rng.choice(u,len(u),replace=True)])
  fy=f1(y[ids],p[ids]);ma=mean_absolute_error(y[ids],p[ids])
  rep.append((fy,ma))
  comp.append(fy-f1(y[ids],pe[ids]))
 bvals=np.asarray(rep)
 metric={'model':name,'n':len(d),'n_scene_candidates':len(u),'group_split':'candidate scenes, same original environment+99 activity/location pattern across 2.4/5 GHz','selection':'inner scene-disjoint validation; independent outer CV evaluation; all model parameters and seed fixed before outer evaluation',
 'fixed6_macro_f1':f1(y,p),'macro_f1_ci95':[float(np.quantile(bvals[:,0],q)) for q in (.025,.975)],
 'mae':float(mean_absolute_error(y,p)),'mae_ci95':[float(np.quantile(bvals[:,1],q)) for q in (.025,.975)],
 'band':{},'c0_recall':{},'confusion_matrix':confusion_matrix(y,p,labels=list(range(6))).tolist(),
 'count_per_class':classification_report(y,p,labels=list(range(6)),output_dict=True,zero_division=0),
 'delta_macro_f1_vs_extratrees':f1(y,p)-f1(y,pe),
 'delta_f1_vs_extratrees_ci95':[float(np.quantile(comp,q)) for q in (.025,.975)],
 'inner_outer_folds':hist,
 'limitations':'Exploratory development after earlier model/hyperparameter selection, only two candidate empty-scene clusters, physical acquisition pairing and participant/session independence not established.'}
 for bnd in (2.4,5.0):
  sel=band==bnd;sel0=sel&(y==0)
  metric['band'][str(bnd)]={'fixed6_macro_f1':f1(y[sel],p[sel]),'mae':float(mean_absolute_error(y[sel],p[sel]))}
  metric['c0_recall'][str(bnd)]=float(np.mean(p[sel0]==0)) if sel0.any() else None
 out=O/(name+'_sixfold_nested_summary.json')
 out.write_text(json.dumps(metric,indent=2),encoding='utf-8')
 d.to_csv(O/(name+'_sixfold_nested_predictions.csv'),index=False)
 print('NESTED_COMPLETE',name,'F1',metric['fixed6_macro_f1'],'CI',metric['macro_f1_ci95'],'MAE',metric['mae'],'DELTA_F1vsEXTREES',metric['delta_macro_f1_vs_extratrees'],flush=True)
if __name__=='__main__':
 ap=argparse.ArgumentParser()
 ap.add_argument('--lam',type=float,default=0.0)
 ap.add_argument('--seed',type=int,default=42)
 ar=ap.parse_args()
 runner(ar.lam,ar.seed)
