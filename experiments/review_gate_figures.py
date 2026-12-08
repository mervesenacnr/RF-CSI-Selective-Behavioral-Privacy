"""Reproducible, actual-data-only figures for the scene-split scientific review gate."""
from pathlib import Path
import json,numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
P=Path(__file__).resolve().parents[1]
O=P/'results'/'d3ai_scene_gate_04dec'
F=O/'figures';F.mkdir(exist_ok=True)
report=json.loads((O/'scene_gate_report.json').read_text())
fig,ax=plt.subplots(figsize=(6.5,4))
ax.bar(['Original K=6','Scene-candidate grouped K=6'],[report['crossfold_scene_candidate_conflicts_previous_manifest'],report['crossfold_scene_candidate_conflicts_new_manifest']])
ax.set_ylabel('Candidate scene groups spanning >1 CV fold')
ax.set_title('Potential cross-band scene leakage: split audit')
for i,v in enumerate([report['crossfold_scene_candidate_conflicts_previous_manifest'],report['crossfold_scene_candidate_conflicts_new_manifest']]):
 ax.text(i,v+0.5,str(v),ha='center')
ax.set_ylim(0,25)
fig.tight_layout();fig.savefig(F/'fig_scene_overlap_before_after.png',dpi=180);plt.close(fig)
m=pd.read_csv(O/'cv_manifest_6fold_scene_candidate_grouped.csv')
ct=pd.crosstab(m.cv_fold,m.number_of_users).reindex(columns=list(range(6)),fill_value=0)
fig,ax=plt.subplots(figsize=(7,3.5))
ax.bar(ct.index,ct[0].to_numpy())
ax.set_xticks(range(6));ax.set_xlabel('Validation fold');ax.set_ylabel('Class-0 recordings')
ax.set_title('Class-0 support under candidate-scene disjoint K=6')
fig.tight_layout();fig.savefig(F/'fig_class0_fold_support.png',dpi=180);plt.close(fig)
pred=pd.read_csv(O/'scene_cv_extratrees_predictions.csv')
for band in (2.4,5.0):
 g=pred.loc[pred.wifi_band.astype(float).eq(band)]
 cm=confusion_matrix(g.number_of_users,g.pred_count,labels=list(range(6)))
 norm=cm/np.maximum(cm.sum(axis=1,keepdims=True),1)
 fig,ax=plt.subplots(figsize=(6,5))
 im=ax.imshow(norm,interpolation='nearest',vmin=0,vmax=1,cmap='Blues')
 ax.set_xticks(range(6));ax.set_yticks(range(6))
 ax.set_xlabel('Predicted occupancy');ax.set_ylabel('True occupancy')
 ax.set_title('ExtraTrees/B4, '+str(band)+' GHz (exploratory)')
 for i in range(6):
  for j in range(6):
   ax.text(j,i,f'{norm[i,j]:.2f}',ha='center',va='center',color='white' if norm[i,j]>.6 else 'black',fontsize=9)
 fig.colorbar(im,ax=ax,fraction=.045,pad=.04)
 fig.tight_layout();fig.savefig(F/('fig_confusion_extratrees_'+str(band).replace('.','p')+'g.png'),dpi=180);plt.close(fig)
print('CREATED',*[x.name for x in sorted(F.glob('*.png'))],sep='\n')

pos=json.loads((O/'scene_b4_positive_control_same_family.json').read_text())
fig,ax=plt.subplots(figsize=(6.8,4.1))
vals=[pos['count_only_ap'],pos['b4_signal_ap']]
ax.bar(['Count only','B4 CSI-derived signals'],vals)
ax.set_ylabel('9-label activity macro-AUPRC')
ax.set_title('Signal-feature positive control under scene-candidate K=6')
ax.set_ylim(0,0.75)
for i,v in enumerate(vals):ax.text(i,v+0.018,f'{v:.4f}',ha='center')
fig.text(0.09,0.01,'Paired delta 95% scene-cluster CI: [%.3f, %.3f]; exploratory.'%tuple(pos['scene_cluster_bootstrap_95ci']),fontsize=9)
fig.tight_layout(rect=(0,.045,1,1))
fig.savefig(F/'fig_signal_positive_control.png',dpi=200);plt.close(fig)
