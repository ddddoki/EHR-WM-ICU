"""Build pre-origin, time-aligned dose perturbations. Never load response labels."""
from pathlib import Path
import os,json,math
import numpy as np
os.umask(0o077)
H=Path(__file__).resolve().parent;P=H/'private'
OLD=Path(os.environ.get('PREVIOUS_CLINICAL',H.parent/'resiworld_paths_20261218'/'clinical'))/'private'
def kernel(t):
    a=np.maximum(0.,t)[:,None]
    r=np.array([0.,10.,45.,90.])
    return 1-(30*np.exp(-a/30)-r*np.exp(-a/r.clip(.01)))/(30-r)
def rowmed(x,r,N):
    # All r sorted, but not observations within a row
    order=np.lexsort((x,r));x=x[order];p=np.bincount(r,minlength=N)
    end=p.cumsum();lo=(end-p+(p-1)//2).clip(0,len(x)-1);hi=(end-p+p//2).clip(0,len(x)-1)
    return p,.5*(x[lo]+x[hi])
def regression(A,b):
    w=np.ones(len(b))
    for _ in range(6):
        c=np.linalg.solve(A.T@(A*w[:,None])+np.eye(A.shape[1])*1.,A.T@(b*w))
        w=np.minimum(1.,10/np.abs(A@c-b).clip(.001))
    return c
def design(x,d,art):
    p=((x-75)/15).clip(-3,3);q=(d/60).clip(.1,3)
    return np.stack([np.ones_like(p),p,q,p*q,art,p*art],1)
def main():
    data=np.load(OLD/'events.npz');part=data['part'];N=len(part)
    tr=(part==0)
    z=np.load(P/'raw.npz');mt=z['mt'].astype(float);dt=z['dt'].astype(float)
    ir=np.repeat(np.arange(N),np.diff(z['mp']))
    jr=np.repeat(np.arange(N),np.diff(z['dp']))
    t=mt[:,0];ma=mt[:,1];v=mt[:,2];src=mt[:,3]
    u=dt[:,0];old=dt[:,1];new=dt[:,2];delay=dt[:,6]-u
    assert (ma<0).all() and (ma>=t-1e-4).all() and (dt[:,6]<0).all() and (delay>=-1e-4).all()
    te=t+ir*2000; ue=u+jr*2000
    assert (np.diff(te)>0).all() and (np.diff(ue)>0).all()
    # Local difference scale on same-source, stable-dose MAP pairs. Include measurement
    # and process fluctuations. No current episode enters the noise fit as a pair.
    i=np.arange(1,len(ir));gap=np.diff(t)
    stable=(np.diff(ir)==0)&(np.diff(src)==0)&(gap>=5)&(gap<=100)
    stable &= np.searchsorted(ue,te[1:],'right')==np.searchsorted(ue,te[:-1]-20,'left')
    ii=i[stable]; rr=ir[ii]; in_train=tr[rr]
    A=design(v[ii-1],t[ii]-t[ii-1],src[ii]==2)
    dv=v[ii]-v[ii-1]
    coef=regression(A[in_train],dv[in_train])
    resid=dv-A@coef
    pop=float(np.clip(np.median(np.abs(resid[in_train]))/.67449,4.,18.))
    counts,mad=rowmed(abs(resid),rr,N)
    sigma=np.sqrt((counts*(mad/.67449).clip(3,24)**2+4*pop**2)/(counts+4)).clip(4,22)
    # Strict sandwich: last MAP before, last MAP 10-120 min after, no other action
    # between these readings. Labels/response sizes never select a candidate.
    j=np.arange(len(jr))
    pre=np.clip(np.searchsorted(te,ue,'left')-1,0,len(te)-1)
    end=np.minimum(ue+120,np.r_[ue[1:],np.inf]-.001)
    post=np.clip(np.searchsorted(te,end,'right')-1,0,len(te)-1)
    good=(ir[pre]==jr)&(ir[post]==jr)&(src[pre]==src[post])
    good&=(ue-te[pre]>0)&(ue-te[pre]<=90)&(te[post]-ue>=10)&(te[post]<=end)
    good&=(np.r_[-np.inf,ue[:-1]]<te[pre])&(dt[:,5]==0)
    good&=(np.abs(new-old)>1.e-5)&(np.maximum(new,old)<=15)&(np.minimum(new,old)>=0)
    # Keep medication intervals documented before the prediction origin, with no conflicting changes.
    j=j[good];r=jr[j];x=pre[j];y=post[j]
    lag=t[y]-u[j]
    rounded=np.ceil(t[y]/30)*30-np.ceil(u[j]/30)*30
    assert (rounded>=0).all()
    du=np.log1p(new[j])-np.log1p(old[j])
    amp=np.abs(new[j]-old[j])
    correction=design(v[x],t[y]-t[x],src[x]==2)@coef
    residual=(v[y]-v[x]-correction).clip(-60,60)
    timed=kernel(lag)*du[:,None]
    crude=kernel(rounded)*du[:,None]
    # Fit shared MAP gain to observed historical response pairs, training split only.
    # It is associational and is not a causal drug sensitivity.
    use=tr[r]; g=float(regression(timed[use].mean(1,keepdims=True),residual[use])[0])
    def ll(k,scale):
        # Standardized t4 residual, second moment matched to the robust pair scale.
        err=(residual[:,None]-k*g)/np.asarray(scale).reshape(-1,1)
        w=-2.5*np.log1p(err**2/2)
        return w-w.mean(1,keepdims=True)
    coarse=ll(crude,pop);aligned=ll(timed,pop);adaptive=ll(timed,sigma[r])
    # Measurement quality, recency and separability depend on past design only.
    power=np.ptp(timed,axis=1)/sigma[r]
    merit=power*np.exp(u[j]/480)
    ok=(amp>=.10)&(lag>=15)&(u[j]-t[x]<=75)&(np.ptp(timed,axis=1)>=.012)
    recent=(u[j]>=-120)
    # At most four contrasts with no repeated endpoints per origin.
    sel=np.zeros(len(r),bool);n=np.zeros(N,int);used=np.zeros(len(te),bool)
    for a in np.argsort(-merit,kind='stable'):
        if ok[a] and n[r[a]]<4 and not used[x[a]] and not used[y[a]]:
            sel[a]=True;used[x[a]]=used[y[a]]=True;n[r[a]]+=1
    def pool(mask,val,wt):
        out=np.zeros((N,4));np.add.at(out,r[mask],val[mask]*wt[mask,None])
        return out.clip(-4,4).astype('f')
    short=np.exp(u[j]/240);long=np.exp(u[j]/720)
    largest=np.zeros(N);np.maximum.at(largest,r[sel],amp[sel])
    power_by=np.zeros(N);np.add.at(power_by,r[sel],power[sel]**2)
    tables=dict(coarse=pool(recent,coarse,short),aligned=pool(recent,aligned,short),
                noise=pool(recent,adaptive,short),full=pool(sel,adaptive,long),
                extended=pool(np.ones(len(r),bool),adaptive,long),
                filtered=pool(sel,aligned,long),rounded=pool(sel,ll(crude,sigma[r]),long))
    meta=dict(n=n,amp=largest.astype('f'),sigma=sigma.astype('f'),pairs=counts,
              power=np.sqrt(power_by).astype('f'),recent=np.bincount(r[recent],minlength=N))
    assert np.all(tables['full'][n==0]==0) and all(np.isfinite(a).all() for a in [*tables.values(),*meta.values()])
    np.savez(P/'evidence.npz',**meta,**tables)
    report=dict(stable_drift=coef.tolist(),noise_pool=pop,log_dose_gain=g,
                train_stable_pairs=int(in_train.sum()),train_episodes=int(use.sum()),partitions={})
    for name,partnum in [('train',0),('selection',1),('reserved_before_mask',2)]:
        a=part==partnum;b=a[r];active=b&sel
        report['partitions'][name]=dict(origins=int(a.sum()),sigma_q=np.percentile(sigma[a],[10,50,90]).tolist(),
            stable_three_plus=int((counts[a]>=3).sum()),recent_any=int((meta['recent'][a]>0).sum()),
            recent_paired=int((b&recent).sum()),rounded_collision=int((b&recent&(rounded==0)).sum()),
            n_positive=int((n[a]>0).sum()),two_plus=int((n[a]>=2).sum()),large=int((largest[a]>=.5).sum()),
            chosen_pairs=int(active.sum()),per_origin_mean=float(n[a].mean()),
            delayed_med=int((delay[j][active]>0).sum()),delayed_map=int((ma[y][active]>t[y][active]).sum()),
            mean_tv_proxy=float((np.ptp(tables['full'][a],axis=1)).mean()))
    print(json.dumps(report,indent=2))
    (H/'evidence_summary.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
