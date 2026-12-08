"""Creates a compact local scientific gate export; does not include raw user CSI arrays."""
from pathlib import Path
import zipfile,json
P=Path(__file__).resolve().parents[1]
O=P/'results'/'d3ai_scene_gate_04dec'
OUT=O/'D3AI_Scene_Gate_Evidence_04Dec2026.zip'
prefix='RF_CSI_Privacy/'
code=[f for f in (list((P/'experiments').glob('review_gate_*.py'))+list((P/'src/optimization').glob('*.py'))+[P/'experiments'/'review_gate_full_grid.ps1',P/'requirements.txt']) if f.is_file()]
evidence=[x for x in O.rglob('*') if x.is_file() and x!=OUT and x.suffix.lower() in {'.md','.csv','.json','.png'}]
models=([x for x in (O/'model').glob('SCENE_C4_*_best.pt')] if (O/'model').exists() else [])+([x for x in (O/'nested_model').glob('NESTED_C4_*_best.pt')] if (O/'nested_model').exists() else [])
with zipfile.ZipFile(OUT,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
 for f in code: z.write(f,prefix+str(f.relative_to(P)).replace('\\','/'))
 for f in evidence+models:z.write(f,prefix+str(f.relative_to(P)).replace('\\','/'))
print('PACKAGE',OUT,'BYTES',OUT.stat().st_size,'CODE',len(code),'EVIDENCE',len(evidence),'CKPT',len(models))
