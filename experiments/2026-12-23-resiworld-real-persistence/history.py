"""Historical repeatability. No evaluation outcomes or model predictions are read."""
import os, sys
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
ROOT=D.parent; P=D/'private'
J=ROOT/'resiworld_joint_history_20261222'/'private'
B=ROOT/'resiworld_persistence_p0_20261221'/'private'
L=ROOT/'resiworld_online_20261218'/'private'
N=17469; V=17782
def get(site):
    ms=site=='mimic'
    ii=np.load(J/f'block_{site}.npz')['ii']
    f=ROOT/('resiworld_paths_20261218/clinical/private/events.npz' if ms else 'resiworld_p0_bridge_20261218/eicu/PRIVATE/inputs.npz')
    z=np.load(f); x=z['x'][ii]
    if not ms:x=x[:,:,[1,9,10,11,12,17,18,19,33]]
    assert x.shape==(26738 if ms else 6741,48,9)
    if ms:assert np.array_equal(np.bincount(z['part'][ii]),[N,V-N,8956])
    c=np.load(L/('timecheck.npz' if ms else 'eicu_time.npz'))
    a=z['a'][ii].copy()
    if ms:a[:,:2]=c['a60'][ii]
    a[:,2:]=a[:,1:2].copy()
    return ii,x,a,c['map60'][ii],c['chart60'][ii]
def measured(x):
    return (x[:,:,5]>0)&(x[:,:,7]>0)&(x[:,:,8]==0)&(x[:,:,6]<1/48)
def pairs(x,mode='main'):
    ok=measured(x)
    if mode=='late':ok=(x[:,:,5]>0)&(x[:,:,7]>0)&(x[:,:,8]==0)
    u=np.log1p(x[:,:,1].clip(0,15));co=(x[:,:,2]>0)
    p=x[:,:,0]*15.
    du=np.diff(u,axis=1,prepend=u[:,:1])
    active=np.abs(du)>.01
    # t is the first grid boundary reflecting a change. Response starts at this boundary.
    out=np.full((len(x),9),np.nan)
    rows=np.arange(len(x))
    for lag in [1,2]:
        if mode=='only30' and lag==2:continue
        if mode=='only60' and lag==1:continue
        m=ok&np.roll(ok,-lag,axis=1)&(np.roll(x[:,:,8],1,axis=1)==0)
        m[:,0]=False;m[:,-lag:]=False
        for k in range(-1,lag+1):
            m&=co==np.roll(co,-k,axis=1)
            m&=np.roll(x[:,:,8],-k,axis=1)==0
            if mode=='isolated' and k>0:m&=~np.roll(active,-k,axis=1)
        m&=active if mode!='placebo' else ~active
        for b in range(47-lag,lag+1,-1):
            r=rows[m[:,b] & (~np.isfinite(out[:,0])|(out[:,0]<b))]
            if not len(r):continue
            q=slice(1,b-lag)
            good=m[r,q]&(co[r,q]==co[r,b,None])&(np.abs(p[r,q]-p[r,b,None])<=10)
            if mode!='placebo':
                ratio=du[r,q]/du[r,b,None]
                good&=(ratio>=.5)&(ratio<=2)
            take=good.any(1);r=r[take]
            if len(r)==0:continue
            a=b-lag-1-np.argmax(good[take,::-1],axis=1)
            assert (a+lag<b).all() and m[r,a].all()
            assert (np.abs(p[r,a]-p[r,b])<=10).all()
            out[r]=np.column_stack([np.full(len(r),b),a,np.full(len(r),lag),du[r,a],du[r,b],p[r,a],p[r,b],p[r,a+lag]-p[r,a],p[r,b+lag]-p[r,b]])
    return out
def run(site):
    ii,x,a,obs,tick=get(site)
    data={}
    for mode in ['main','only30','isolated','late','placebo']:
        z=pairs(x,mode)
        data[mode]=z
        for label,sl in ([('train',slice(N)),('test',slice(V,None))] if site=='mimic' else [('external',slice(None))]):
            h=z[sl];w=h[np.isfinite(h[:,0])]
            print(site,label,mode,len(w),np.round(np.quantile(abs(w[:,-1]-w[:,-2]),[.33,.50,.67]),3),flush=True)
    np.savez(P/f'pair_{site}.npz',ii=ii,**data)
if __name__=='__main__':run(sys.argv[1])
