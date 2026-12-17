"""Frozen 3-seed inference on minimal arrays, output only anonymous forecast vectors by row.
Run in a restricted directory under the parent of the original model archives.
"""
import os
os.umask(0o077)
import sys, json, time
from pathlib import Path
import numpy as np, torch
H=Path(__file__).resolve().parent
B=H.parent; E=next(B.glob('csd_eicu_map_anchor_20261207.*'))
sys.path.insert(0,str(E))
import infer_prefix as net
import importlib.util
spec=importlib.util.spec_from_file_location("paper_eicu",E/"evaluate.py")
ev=importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)
torch.set_num_threads(2);torch.set_num_interop_threads(1)
torch.backends.mha.set_fastpath_enabled(False)
SEEDS=(1203,1204,1205)
@torch.inference_mode()
def forward(x,a):
    out={}
    for kind in ('M2','EHR','GRU'):
        values=[];variances=[]
        for s in SEEDS:
            if kind=='M2':
                model,pt=net.Paths(),net.REV/f'f3_s{s}/path.pt'
            elif kind=='EHR':
                model,pt=net.ICUWorld(kind),net.WORLD/f'EHR_{s}/backbone.pt'
            else:model,pt=net.baselines.GRU(),net.OLD/f'GRU_{s}.pt'
            model.load_state_dict(torch.load(pt,map_location='cpu',weights_only=True))
            model.eval()
            pred=[];var=[]
            for start in range(0,len(x),64):
                h,act=(torch.as_tensor(t[start:start+64],dtype=torch.float32) for t in [x,a])
                if kind=='M2':
                    # Match CPU inference used by eICU, keeping the uncalibrated variance for threshold transfer.
                    with torch.autocast('cpu',dtype=torch.bfloat16):
                        w,m,v=model(h,act)
                    w=w.float().exp()[:,:,None];m=m.float()[:,:,1];v=v.float()[:,:,1]
                    z=(w*m).sum(1)
                    var.append((w*(v+(m-z[:,None]).square())).sum(1).numpy()[:,3:])
                    y=z[:,3:]
                elif kind=='EHR':
                    h=torch.as_tensor(net.pack(h.numpy()),dtype=torch.float32)
                    y=model(h,act)[:,3:,1]
                else:y=model(h.clamp(-15,15),act.contiguous().clamp(-15,15))[:,3:,1,1]
                pred.append(y.numpy())
            values.append(np.concatenate(pred))
            if var:variances.append(np.concatenate(var))
            print(kind,s,len(x),round(time.time()-tic,1),flush=True)
        out[kind]=np.stack(values)
        if variances:out['variance']=np.stack(variances)
    return out

def main():
    co=ev.coefficients()
    # MIMIC threshold on 4h uncalibrated variance, fixed at 50% patient-level coverage.
    cal=[dict(np.load(B/'resiworld_five_20261216'/f'cal_{s}.npz')) for s in SEEDS]
    d=cal[0];valid=d['known']&np.isfinite(d['y'][:,-1])
    _,ii,n=np.unique(d['p'][valid],return_inverse=True,return_counts=True)
    weight=1/n[ii]
    vals=np.array([q['published'][valid,-1] for q in cal],dtype=float).var(0)+np.array([q['total'][valid,-1] for q in cal],dtype=float).mean(0)
    order=np.argsort(vals);cut=vals[order[np.searchsorted(np.cumsum(weight[order]),.5*weight.sum())]]
    frac=np.clip((.5*weight.sum()-weight[vals<cut].sum())/weight[vals==cut].sum(),0,1)
    d=dict(np.load(H/'inputs.npz',allow_pickle=False))
    pred=forward(d['x'],d['a'])
    for k in ('M2','EHR'):pred['co_'+k]=co[k]
    assert all(np.isfinite(z).all() for z in pred.values())
    np.savez_compressed(H/'out.npz',**pred,cut=cut,frac=frac,n_cal=len(n))
    print('complete',len(n),flush=True)
if __name__=='__main__':
    tic=time.time()
    main()
