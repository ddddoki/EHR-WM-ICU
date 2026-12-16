"""Aggregate discrimination, calibration, and paired intervals for weighted patient clusters."""
import numpy as np
from sklearn.metrics import average_precision_score,roc_auc_score
def point(y,u,w):
    m=float(np.average(u,weights=w));base=float(np.average(y,weights=w))
    return dict(auc=roc_auc_score(y,u,sample_weight=w),ap=average_precision_score(y,u,sample_weight=w),
        brier=np.average((u-y)**2,weights=w),pred=m,bias=m-base,
        pos=np.average(u[y>0],weights=w[y>0]),neg=np.average(u[y==0],weights=w[y==0]))
def boot(y,p,w):
    # Rows of w are patient bootstrap replicates. Aggregate tied prediction scores together.
    order=np.argsort(-p,kind='stable')
    first=np.flatnonzero(np.r_[True,np.diff(p[order])!=0])
    z=y[order]
    allv=[]
    for off in range(0,len(w),64):
        a=w[off:off+64,order]
        b=np.add.reduceat(a*z,first,axis=1)
        c=np.add.reduceat(a*(1-z),first,axis=1)
        pos=b.cumsum(1);neg=c.cumsum(1)
        n=pos[:,-1];m=neg[:,-1]
        auc=((pos-.5*b)*c).sum(1)/(n*m)
        ap=(pos/np.maximum(pos+neg,1.e-12)*b).sum(1)/n
        bri=(a*(z-p[order])**2).sum(1)/(n+m)
        allv.append(np.stack([auc,ap,bri],1))
    return np.concatenate(allv)
def estimate(y,p,pr,refs,seed=1712,reps=2500):
    ids,index,cnt=np.unique(p,return_inverse=True,return_counts=True)
    w=1/cnt[index]
    n=len(ids)
    d=dict(patients=n,events=len(y),positives=int(y.sum()),rate=np.average(y,weights=w),models={})
    rng=np.random.default_rng(seed)
    multi=rng.multinomial(n,np.full(n,1./n),size=reps)
    W=np.vstack([w,multi[:,index]*w])
    dist={}
    for k,u in pr.items():
        assert np.isfinite(u).all() and u.min()>=0 and u.max()<=1
        pt=point(y,u,w);d['models'][k]=pt
        dist[k]=boot(y,u,W)
        np.testing.assert_allclose(dist[k][0],[pt[a] for a in ['auc','ap','brier']],atol=1e-6)
    def ci(x):
        return {key:[v[0],*np.nanquantile(v[1:],[.025,.975])] for key,v in zip(['auc','ap','brier'],x.T)}
    d['vs_original']={k:ci(v-dist['Original75']) for k,v in dist.items()}
    d['full_vs']={k:ci(dist['Full']-dist[k]) for k in refs}
    d['full_ci']=ci(dist['Full'])
    return d
