"""Separate the start-of-window prior from the likelihood update of each frozen network."""
from pathlib import Path
import os, sys
import torch as t
import numpy as np
from scenarios import batch,bank
H=Path(__file__).resolve().parent
B=Path(os.environ.get('RESIWORLD_ROOT',H.parent))
sys.path[:0]=[str(B/x) for x in ('csd_full_revision_20261205','csd_m1_gru96_four_groups_20261203','csd_m2_fourpath_pilot_20261204')]
import net
out=H/'outputs'
t.set_num_threads(2);t.backends.cuda.matmul.allow_tf32=True
x,z=batch({p:bank(p) for p in ('old','recent')},'test',2048)
X=t.as_tensor(x,device='cuda')
@t.no_grad()
def getpre(m,xx,model):
    s=m.m1.states(xx)
    n=len(xx); r=t.arange(n,device=xx.device)
    if model=='replay':
        j=t.full((n,),12,device=xx.device)
    else:
        change=t.diff(xx[:,:,9],dim=1).abs()>1e-5
        pos=t.arange(1,16,device=xx.device)[None]
        j=t.where(change&(pos<=12),pos,0).amax(1)
    pre=xx[r[:,None],(j[:,None]+t.arange(-12,0,device=xx.device)).clamp_min(0)]
    prior=m.components(s[r,j-1],pre,pre[:,-1:,9:11],xx.new_full((n,1),30.))[0]
    return prior.log_softmax(1).exp()
result={}
for seed in [1203,1204,1205]:
    pred=np.load(out/f'pred{seed}.npz')
    assert np.array_equal(z['truth'],pred['test_truth'])
    for model in ['replay','aligned']:
        m=net.Paths().cuda()
        m.load_state_dict(t.load(out/f'{model}{seed}.pt',map_location='cuda',weights_only=True))
        m.eval()
        w=t.cat([getpre(m,b,model) for b in X.split(256)]).cpu().numpy().reshape(16,2048,4)
        pm=(w[...,None,None]*pred['test_'+model+'_path']).sum(2)
        if model=='aligned':np.testing.assert_allclose(pm,pred['test_aligned_prior'],rtol=1e-4,atol=5e-6)
        alpha=pred['test_'+model+'_w']
        print(seed,model,'TV',np.abs(alpha-w).sum(2).mean()/2,flush=True)
        result[f'{model}{seed}']=w
np.savez(out/'priors.npz',**result)
