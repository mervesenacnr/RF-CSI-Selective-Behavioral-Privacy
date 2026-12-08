from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import json,numpy as np,pandas as pd
P=Path(__file__).resolve().parents[1];O=P/'results'/'d3ai_scene_gate_04dec'
F=O/'figures';F.mkdir(exist_ok=True)
a=json.loads((O/'NESTED_C4_lam0p0_s42_nested_strong_attack.json').read_text())
r=a['results'][0]
fig,ax=plt.subplots(figsize=(6,4))
vals=[r['count_only_ap'],r['count_plus_z_ap']]
ax.bar(['Oracle count only','Oracle count + C4 z'],vals)
ax.set_ylim(0,0.55)
ax.set_ylabel('Nine-activity macro-AUPRC')
ax.set_title('Nested six-fold C4: strong attacker positive control')
for j,v in enumerate(vals):ax.text(j,v+.014,f'{v:.4f}',ha='center')
fig.text(.1,.02,'Incremental AP %.4f; paired scene CI [%.4f, %.4f]'%(r['incremental_ap'],*r['scene_cluster_delta_ci95']),fontsize=9)
fig.tight_layout(rect=(0,.05,1,1))
fig.savefig(F/'fig_nested_c4_strong_leakage.png',dpi=200);plt.close(fig)
from sklearn.metrics import confusion_matrix
d=pd.read_csv(O/'NESTED_C4_lam0p0_s42_sixfold_nested_predictions.csv')
for band in (2.4,5.0):
 ds=d.loc[d.wifi_band.astype(float).eq(band)]
 cm=confusion_matrix(ds.true_count,ds.pred_count,labels=list(range(6)))
 norm=cm/np.maximum(cm.sum(axis=1,keepdims=True),1)
 fig,ax=plt.subplots(figsize=(6.4,5))
 im=ax.imshow(norm,vmin=0,vmax=1,cmap='Blues')
 ax.set_title(f'Nested C4: {band} GHz scene-CV (exploratory)')
 ax.set_xticks(range(6));ax.set_yticks(range(6))
 ax.set_xlabel('Predicted occupancy');ax.set_ylabel('True occupancy')
 for i in range(6):
  for j in range(6):
   ax.text(j,i,f'{norm[i,j]:.2f}',ha='center',va='center',fontsize=9,color='white' if norm[i,j]>.6 else 'black')
 fig.colorbar(im,ax=ax,fraction=.046,pad=.04)
 fig.tight_layout();fig.savefig(F/f'fig_nested_c4_confusion_{str(band).replace(".","p")}g.png',dpi=200)
 plt.close(fig)
print('NEW FIGURES',*[x.name for x in F.glob('fig_nested*')],sep='\n')
