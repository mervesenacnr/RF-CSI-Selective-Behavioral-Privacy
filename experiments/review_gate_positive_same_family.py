from pathlib import Path
import numpy as np,pandas as pd,json
from sklearn.metrics import average_precision_score
P=Path(__file__).resolve().parents[1];O=P/'results'/'d3ai_scene_gate_04dec'
b=pd.read_csv(O/'scene_b4_positive_control_oof.csv')
c=pd.read_csv(O/'scene_count_only_extratrees_oof.csv')
names=['act_'+s for s in ['nothing','walk','rotation','jump','wave','lie_down','pick_up','sit_down','stand_up']]
assert b.label.tolist()==c.label.tolist()
y=b[['true_'+s for s in names]].to_numpy(dtype=int)
sig=b[['p_'+s for s in names]].to_numpy(dtype=float)
cnt=c[['p_'+s for s in names]].to_numpy(dtype=float)
G=b.scene_candidate_id.to_numpy(dtype=int)
def ap(a,t):
 return float(np.mean([average_precision_score(a[:,j],t[:,j]) for j in range(9)]))
u=np.unique(G);by={g:np.flatnonzero(G==g) for g in u};rng=np.random.default_rng(20261204);boot=[]
for i in range(1000):
 idx=np.concatenate([by[g] for g in rng.choice(u,len(u),replace=True)])
 if all(np.unique(y[idx,j]).size==2 for j in range(9)):boot.append(ap(y[idx],sig[idx])-ap(y[idx],cnt[idx]))
out={'model_family':'matched multi-output ExtraTrees, 80 trees; true count only vs B4 signal only','n_occupied':len(b),'n_candidate_scene_clusters':len(u),'count_only_ap':ap(y,cnt),'b4_signal_ap':ap(y,sig),'positive_control_delta_ap':ap(y,sig)-ap(y,cnt),'scene_cluster_bootstrap_95ci':[float(np.quantile(boot,q)) for q in (.025,.975)],'note':'Both attackers use the same model family, frozen 6fold scene-candidate grouped validation. This is a strong signal-feature positive control, not a GRL result or participant-independent guarantee.'}
(O/'scene_b4_positive_control_same_family.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2))
