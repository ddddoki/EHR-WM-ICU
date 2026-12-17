"""Frozen path replay on the original observation and dose change clocks."""
from pathlib import Path
import os,sys,inspect,textwrap,time
import numpy as np
import torch as t
from fit import dataset
from cohort import B
R=B/'csd_full_revision_20261205'
sys.path.insert(0,str(R))
import net
# Keep the fitted equations unchanged. Replace only the evenly spaced future dose clock.
code=textwrap.dedent(inspect.getsource(net.Paths.components))
clock="ts=torch.arange(a.size(1),device=dev)*30."
assert code.count(clock)==1
code=code.replace('actions,ages):','actions,ages,ts):').replace(clock,'ts=ts[:,None,:]')
scope={}
exec(code,vars(net),scope)
forward=scope['components']
t.set_num_threads(2)
t.set_num_interop_threads(1)
tic=time.time()
def log(*a):print(round(time.time()-tic,1),*a,flush=True)
def pack(table,n):
    i=table[:,0].astype(int)
    assert (np.diff(i)>=0).all()
    lengths=np.bincount(i,minlength=n)
    assert lengths.min()>0
    start=lengths.cumsum()-lengths
    return start,lengths
def gather(table,size,indices):
    start,lengths=size
    width=lengths[indices,None]
    j=np.arange(width.max())[None,:]
    return table[start[indices,None]+np.minimum(j,width-1),1:],j<width
@t.inference_mode()
def infer(s):
    def tensor(v): return t.as_tensor(v,device=device,dtype=t.float32)
    a=np.load('trace_'+s+'.npz')
    x,obs,step,idx,check=[a[k] for k in ('x','obs','step','mapping','check')]
    n=len(x);d=dataset(s);r=d['rows'];ii=r[:,0].astype(int)
    np.testing.assert_allclose(check[idx],r[:,2:],atol=1.e-6)
    folds=d['fold'][ii]
    f=np.full(n,-1);f[idx]=folds
    assert (f>=0).all() and np.array_equal(f[idx],folds)
    osize=pack(obs,n);ssize=pack(step,n)
    assert np.allclose(x[:,-1,9],check[:,1],atol=1e-4)
    out=np.full((3,n,3,2),np.nan)
    for fold in np.unique(f):
        ids=np.where(f==fold)[0]
        ids=ids[np.argsort(osize[1][ids]*ssize[1][ids])]
        for k,seed in enumerate((1203,1204,1205)):
            m=net.Paths().eval().to(device)
            m.load_state_dict(t.load(R/f'f{fold}_s{seed}/path.pt',map_location='cpu',weights_only=True))
            for j in range(0,len(ids),96):
                u=ids[j:j+96];batch=t.from_numpy(x[u]).to(device)
                state=m.m1.states(batch)
                alpha,_=m.evidence(batch,state)
                obs0,ok=gather(obs,osize,u)
                steps,_=gather(step,ssize,u)
                ts=tensor(steps[:,:,0]);age=tensor(obs0[:,:,1])
                act=tensor(steps[:,:,1:]);fixed=act[:,:1].clone()
                pre=batch[:,-1:,9:11].clone()
                def paths(a,clock,ages):
                    _,w,mu,_=forward(m,state[:,-1],batch,a,ages,clock)
                    mm=(mu[...,1]*w.exp()[:,None,None,:]).sum(-1)
                    return mm,(mm*alpha.exp()[:,None,:]).sum(-1)
                if j==0:
                    # Verify exact parity on the native half-hour grid and a non-constant schedule.
                    test=t.cat([pre,fixed.expand(-1,7,-1)],1)
                    mm,avg=paths(test,t.arange(8,device=device)[None]*30.,t.arange(1,9,device=device)[None]*30.)
                    wt,mu,_=m.forecast(batch,test,state,alpha)
                    assert t.allclose((wt.exp()[:,:,None]*mu[:,:,1]).sum(1),avg,atol=1.e-5)
                pa,actual=paths(act,ts,age)
                pb,post=paths(fixed,ts[:,:1],age)
                _,old=paths(pre,ts[:,:1],age)
                delta=t.stack([actual-post,actual-old,pa[:,:,0]-pb[:,:,0]],2).cpu().numpy()*15.
                for g in range(2):
                    take=ok&(obs0[:,:,0]==g)
                    np.testing.assert_equal(take.sum(1),check[u,5+g].astype(int))
                    out[k,u,:,g]=(delta*take[:,:,None]).sum(1)/take.sum(1)[:,None]
            log(s,fold,seed,len(ids))
    assert np.isfinite(out).all()
    err=abs(out[:,check[:,7]==0,0,:]).max()
    assert err<1.e-3,err
    log('unchanged max',err)
    np.savez_compressed(f'adjust_{s}.npz',delta=out,mapping=idx)
device="cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu"
log(device)
for s in sys.argv[1:]:infer(s)
log('DONE')
