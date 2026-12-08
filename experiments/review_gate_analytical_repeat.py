"""Analytical repeat-query upper-bound sanity check; NOT an empirical RF privacy result.
Independent Bernoulli random mask per query with zero mask, 64-D vector.
Independent Gaussian noise with fixed variance per query.
"""
from pathlib import Path
import numpy as np,json,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parents[1]
O=P/'results'/'d3ai_scene_gate_04dec'
ks=np.asarray([1,2,4,8,16],dtype=int)
mask_ps=[0.6,0.7]
out={'assumptions':'same underlying latent z on repeated queries; fresh independently sampled masks/noise per query; attacker can detect/normalize unmasked coordinates; no rate limit, no cryptographic protection','masking':{},'gaussian_noise_sd_ratio':{str(k):float(1/np.sqrt(k)) for k in ks},'interpretation':'Information exposure if requests are independently randomized, not attack AP, and not a formal privacy guarantee.'}
fig,ax=plt.subplots(figsize=(6.5,4))
for p in mask_ps:
 coverage=1-p**ks
 out['masking'][str(p)]={'k_to_recovered_fraction':dict(zip(map(str,ks),map(float,coverage)))}
 ax.plot(ks,coverage,marker='o',label=f'masking p={p}')
ax.set_ylim(0,1.04);ax.set_xticks(ks);ax.set_xlabel('Repeated observations K')
ax.set_ylabel('Expected fraction of coordinates ever exposed')
ax.set_title('Random masking under independent repeated queries')
ax.legend();ax.grid(alpha=.2)
fig.tight_layout();(O/'figures').mkdir(exist_ok=True)
fig.savefig(O/'figures'/'fig_theoretical_repeat_query.png',dpi=180)
plt.close(fig)
(O/'theoretical_repeated_query_exposure.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
print('SAVED theoretical repetition: masking p=.6, K16 coverage',out['masking']['0.6']['k_to_recovered_fraction']['16'])
