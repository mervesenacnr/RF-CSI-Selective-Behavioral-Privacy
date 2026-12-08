"""Build cryptographic hashes of all scientific gate scripts and input dataset/metadata."""
from pathlib import Path
import hashlib,json,platform,datetime,torch,numpy,pandas,sklearn
P=Path(__file__).resolve().parents[1];O=P/'results'/'d3ai_scene_gate_04dec'
paths=sorted((P/'experiments').glob('review_gate_*.py'))+sorted((P/'src/optimization').glob('*.py'))+[
P/'experiments'/'review_gate_full_grid.ps1',P/'data/wimans/annotation.csv',
P/'results/wimans_exp3b_indicon_ablation_27nov/features/b4_hampel_savgol_seg.npy',
O/'cv_manifest_6fold_scene_candidate_grouped.csv']
for d in ['model','nested_model']:
 paths+=sorted((O/d).glob('*.pt')) if (O/d).exists() else []
out={}
for p in paths:
 if not p.is_file():continue
 h=hashlib.sha256()
 with p.open('rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''):
   h.update(chunk)
 out[str(p.relative_to(P)).replace('\\','/')]=h.hexdigest()
info={'generated_at':datetime.datetime.now().astimezone().isoformat(),
 'python':platform.python_version(),'torch':torch.__version__,'cuda':torch.version.cuda,
 'gpu_name':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
 'numpy':numpy.__version__,'pandas':pandas.__version__,'sklearn':sklearn.__version__,
 'sha256':out,
 'warning':'Frozen manifest and code hashes are reproducibility checks; they do not create independent participants or undo prior development selection.'}
(O/'provenance_code_env_sha256.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
print('PROVENANCE_WRITTEN',len(out),'FILES')
