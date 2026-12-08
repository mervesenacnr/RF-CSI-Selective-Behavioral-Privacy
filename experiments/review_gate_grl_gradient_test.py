"""Numerical unit tests for the GRL sign and λ schedule."""
import torch
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from optimization.exp4b_models import gradient_reverse,progressive_grl_lambda
for lam in [0.0,0.1,0.3,1.0]:
 x=torch.tensor([1.0,-2.0,3.0],requires_grad=True)
 (gradient_reverse(x,lam)*torch.tensor([2.0,-4.0,1.5])).sum().backward()
 target=torch.tensor([-2.0*lam,4.0*lam,-1.5*lam])
 assert torch.allclose(x.grad,target,atol=1e-7),(lam,x.grad,target)
 p=[progressive_grl_lambda(t,lam_max=lam) for t in (0,0.25,0.5,0.75,1.)]
 assert abs(p[0])<1e-8 and all(a<=b for a,b in zip(p,p[1:])) and p[-1]<=lam+1e-7
 print('PASS_GRL_SIGN_AND_SCHEDULE',lam,'schedule',p)

import json
out=Path(__file__).resolve().parents[1]/'results'/'d3ai_scene_gate_04dec'/'grl_gradient_verification.json'
out.write_text(json.dumps({'gradient_sign_verified':True,'lambda_schedule_monotonic_verified':True,'lambda_grid':[0.0,0.1,0.3,1.0]},indent=2),encoding='utf-8')
print('SAVED',str(out))
