"""SepsisAgent state-model refit for 30-min HR/MAP forecasting, without the LLM.
Upstream FreedomIntelligence/SepsisAgent 06040d2388cbf7733bbf06f0f349d40ed3aacb13.
The upstream state model is untouched. Observations and actions are mapped to
this study's fields. The authors provide inference code but no training loop.
"""
import importlib.util
import os
from pathlib import Path
import time
import numpy as np
import torch

src=Path(__file__).resolve().parent/'vendor/SepsisAgent/worldmodel_inference.py'
spec=importlib.util.spec_from_file_location('sepsisagent_upstream',src)
up=importlib.util.module_from_spec(spec)
spec.loader.exec_module(up)

def inputs(x,a,device):
    # Six snapshots ending at the origin, 4 h apart, matching the authors'
    # six-step, 24 h history. Doses are averaged over each intervening window.
    assert x.shape[1:]==(48,34) and a.shape[1:]==(8,2)
    xt=torch.as_tensor(x,dtype=torch.float32,device=device)
    idx=xt[:,7::8].contiguous()
    obs=idx[:,:,:2].contiguous()
    # Remaining history: vital trends, other vitals, treatment context,
    # availability masks and acquisition information. No future masks.
    context=torch.cat((idx[:,:,2:9],idx[:,:,11:]),2)
    past=xt[:,8:,9:11].reshape(len(x),5,8,2).mean(2)
    action=torch.cat((past,torch.as_tensor(a,dtype=torch.float32,device=device)),1)
    return obs,context,action

def roll(net,obs,context,act):
    # No demographic inputs in the benchmark. Use a constant placeholder.
    b=obs.shape[0]
    stat=obs.new_zeros(b,1)
    masks=torch.cat([context,context.new_zeros(b,7,context.shape[-1])],1)
    means=[]; scales=[]
    for j in range(8):
        mu,logsd,_=net(obs,masks[:,j:j+6],stat,act[:,j:j+6])
        means.append(mu); scales.append(logsd)
        # Deterministic conditional means for point forecasts, never test values.
        obs=torch.cat([obs[:,1:],mu[:,None]],1)
    return torch.stack(means,1),torch.stack(scales,1)

def fit(train,valid,seed,out,device):
    smoke=os.environ.get("WM_SMOKE")=="1"
    t0=time.monotonic()
    net=up.SepsisStateModel(dyn_dim=2,mask_dim=30,static_dim=1,act_dim=2).to(device)
    def convert(d):
        x,a,y=[d[k][:128] if smoke else d[k] for k in ('x','a','y')]
        return (*inputs(x,a,device),torch.as_tensor(y,dtype=torch.float32,device=device))
    tr=convert(train); va=convert(valid)
    opt=torch.optim.AdamW(net.parameters(),lr=2e-3,weight_decay=1e-4)
    size=512
    best=1e9; checkpoint=out/'best.pt'
    epochs=1 if smoke else 12
    print('train',len(tr[0]),'val',len(va[0]),'upstream state parameters',sum(p.numel() for p in net.parameters()),flush=True)
    for e in range(1,epochs+1):
        net.train()
        for i,b in enumerate(torch.randperm(len(tr[0]),device=device).split(size)):
            x,m,a,y=[v[b] for v in tr]
            mu,logs=roll(net,x,m,a)
            logs=logs.clamp(-3.,3.)
            mask=torch.isfinite(y)
            loss=(logs+0.5*((mu-y.nan_to_num())*torch.exp(-logs)).square())[mask].mean()
            if not torch.isfinite(loss):raise ValueError('Non-finite loss')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            if i==5 and e==1:print('six batches',time.monotonic()-t0,flush=True)
        net.eval()
        with torch.no_grad():
            vm,_=roll(net,*va[:3])
            err=torch.nanmean((vm-va[3]).abs(),1)
            score=float(torch.nanmean(err[:,1]))
        print(f'epoch {e} validation MAP MAE {score*15:.5f} elapsed {time.monotonic()-t0:.1f}',flush=True)
        if score<best:
            best=score; epoch=e;torch.save(net.state_dict(),checkpoint)
        if e-epoch>=3:break
    net.load_state_dict(torch.load(checkpoint,map_location=device,weights_only=True))
    net.eval()
    print('selected',epoch,'validation',best*15,flush=True)
    @torch.no_grad()
    def predict(x,a):
        return np.concatenate([roll(net,*inputs(x[j:j+size],a[j:j+size],device))[0].cpu().numpy() for j in range(0,len(x),size)])
    return predict
