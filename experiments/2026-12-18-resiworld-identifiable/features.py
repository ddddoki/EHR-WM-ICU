"""Causal, pre-origin measurements. Does not open the outcome array."""
from pathlib import Path
import numpy as np
import json,os
os.umask(0o077)
HOME=Path(__file__).resolve().parent
P=HOME/'private'
EVID=Path(os.environ.get("EVIDENCE",HOME.parent/'resiworld_evidence_20261218'))
OLD=Path(os.environ.get("EVENTS",HOME.parent/'resiworld_paths_20261218'/'clinical'/'private'))
def history():
    ev=np.load(EVID/'private'/'evidence.npz')
    raw=np.load(EVID/'private'/'raw.npz')
    meta=json.loads((EVID/'evidence_summary.json').read_text())
    m=raw['mt'].astype(float); p=raw['mp']
    n=len(p)-1; idx=np.repeat(np.arange(n),np.diff(p))
    t,available,val,kind=m.T[:4]
    assert np.all((t<0)&(available<0)&(available>=t-1e-4)) and np.all(raw['dt'][:,6]<0)
    q=ev['power'].astype(float)*meta['log_dose_gain']
    assert len(q)==n and np.array_equal(q>0,ev['n']>0)
    recency=np.minimum(720,-t)
    def sum_by(x):return np.bincount(idx,weights=x,minlength=n)
    def stat(minutes):
        take=(recency<=minutes)
        k=sum_by(take)
        avg=sum_by(take*val)/k.clip(1)
        sd=np.sqrt((sum_by(take*val**2)/k.clip(1)-avg**2).clip(0))
        return np.log1p(k),np.where(k>0,avg-75,0.),sd
    latest=np.maximum(0,p[1:]-1); have=np.diff(p)>0
    last=np.where(have,val[latest]-75,0.)
    minutes=np.where(have,recency[latest],720)
    lag=np.where(have,(available-t)[latest],0.)
    art=np.where(have,kind[latest]==2,False)
    h=[last,np.log1p(minutes),np.log1p(lag),art,have]
    for w in (30,120,360,720):
        k,avg,sd=stat(w)
        h.extend([k,avg,sd,np.where(k>0,last-avg,0.)])
    x=np.load(OLD/'events.npz')['x']
    h.extend([last-15*x[:,-1,0],x[:,-1,0],x[:,-1,1],x[:,-1,2],x[:,-1,8],
              x[:,-4:,0].mean(1),x[:,-12:,0].std(1),x[:,-12:,1].std(1),
              ev['sigma'],np.log1p(ev['pairs'])])
    ll=ev['full'].astype(float)
    extra=[np.log1p(q*10),np.log1p(ev['n']),np.log1p(ev['amp']),np.log1p(ev['recent']),
           np.ptp(ll,axis=1),ll[:,0]-ll[:,-1],*ll.T]
    hist=np.stack(h,1).astype('f');info=np.stack(extra,1).astype('f')
    assert np.isfinite(hist).all() and np.isfinite(info).all()
    return hist,info,q.astype('f')
if __name__=='__main__':
    h,i,q=history()
    print(h.shape,i.shape,'active',int((q>0).sum()))
