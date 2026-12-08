from pathlib import Path
import pandas as pd, numpy as np, hashlib, json, collections
P=Path(__file__).resolve().parents[1]
ann=pd.read_csv(P/'data/wimans/annotation.csv')
m=pd.read_csv(P/'results/wimans_exp4a_extended_scaling/manifests/cv_manifest_6fold.csv')
ann['gid']=ann['label'].astype(str).str.split('_').str[1].astype(int)
ann['seq']=ann['label'].astype(str).str.split('_').str[2].astype(int)
grp=ann.groupby('gid').agg(env=('environment','first'),band=('wifi_band','first'),count=('number_of_users','first'),size=('seq','size')).reset_index()
print('GROUP DISTRIBUTION')
print(grp.groupby(['env','band','count']).size().to_string())
print('FIRST GROUPS')
print(grp.head(42).to_string(index=False))
payload_cols=['number_of_users']+[c for c in ann if c.startswith('user_')]
hash_rows=[]
for gid,g in ann.groupby('gid'):
 g=g.sort_values('seq')
 # use stable record representation
 values=g[payload_cols].fillna('<NA>').astype(str).to_csv(index=False,header=False)
 h=hashlib.sha256(values.encode()).hexdigest()[:16]
 hash_rows.append({'gid':int(gid),'fingerprint':h,'band':float(g['wifi_band'].iloc[0]),'env':str(g['environment'].iloc[0]),'count':int(g['number_of_users'].iloc[0])})
hashdf=pd.DataFrame(hash_rows)
sig=hashdf.groupby('fingerprint').agg(n=('gid','size'),bands=('band',lambda x:sorted(set(x))),gids=('gid',lambda x:sorted(x))).reset_index()
print('FINGERPRINT GROUP SIZE COUNTS',sig['n'].value_counts().sort_index().to_dict())
print('DUPLICATE GROUPS',sig[sig.n>1].head(60).to_string(index=False))
mdf=m[['group_id','cv_fold']].drop_duplicates().rename(columns={'group_id':'gid'})
merged=hashdf.merge(mdf,on='gid',how='left')
split=merged.groupby('fingerprint').agg(n_dev=('cv_fold',lambda x:int(x.notna().sum())),n_folds=('cv_fold',lambda x:int(x.dropna().nunique())),gids=('gid',lambda x:sorted(x)),folds=('cv_fold',lambda x:sorted(set(x.dropna().astype(int))))).reset_index()
print('CROSS-FOLD IDENTICAL FINGERPRINTS',len(split[split.n_folds>1]),'OF',len(split))
print(split[split.n_folds>1].head(60).to_string(index=False))
print('UNIQUE FINGERPRINTS',len(sig),'WITH TWO BANDS',sum(sig['bands'].apply(len)>1))
print('CROSSBAND DUPLICATE GROUPS IN DEVELOPMENT',sum((split.n_dev>1)&(split.n_folds>1)))
