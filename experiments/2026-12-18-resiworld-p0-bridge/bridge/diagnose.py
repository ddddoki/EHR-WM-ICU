"""Frozen pathway diagnostic with controlled historical information and real held-out observations."""
import numpy as np, sys, json, csv
from pathlib import Path
D=Path(__file__).resolve().parent
H=D.parents[1]/'resiworld_evidence_20261218'
P=H/'private'
sys.path.insert(0,str(H))
from evidence import OLD,kernel,rowmed,regression,design

def reconstruct():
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

    with np.load(P/'evidence.npz') as saved:
        for key in ['n','sigma','power','full']:
            np.testing.assert_allclose(saved[key],{**tables,**meta}[key],atol=2e-6)
    np.testing.assert_allclose(g,json.loads((H/'evidence_summary.json').read_text())['log_dose_gain'])
    # Same non-overlapping pre-forecast measurements as the clinical model.
    # Fill at most four slots per origin. No imputation for absent pairs.
    m=sel.nonzero()[0]; idx=r[m]
    slot=np.arange(len(m))-np.r_[0,np.cumsum(n)[:-1]][idx]
    hist=np.zeros((N,4,4));wt=np.zeros((N,4))
    hist[idx,slot]=timed[m]*g;wt[idx,slot]=long[m]
    return data,meta,tables['full'],hist,wt,g

def save(name,rows):
    with (D/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def weights(pr,L):
    z=pr*np.exp(L)
    return z/z.sum(-1,keepdims=True)
def main():
    d,meta,L,B,W,g=reconstruct()
    idx=(d['part']==2)&(d['x'][:,-1,8]==0)&np.isfinite(d['y'][:,3:]).any(1)
    n=meta['n'][idx];sig=meta['sigma'][idx].astype('d');B=B[idx];W=W[idx];L=L[idx].astype('d')
    power=meta['power'][idx]*g
    Y=d['y'][idx,3:].astype('d')*15
    mask=np.isfinite(Y);on=d['x'][idx,-1,1]>0
    ids=d['pid'][idx]
    assert idx.sum()==22789 and np.unique(ids).size==1707
    obs=mask/mask.sum(1,keepdims=True)
    def patient(v,m):
        _,ix,count=np.unique(ids[m],return_inverse=True,return_counts=True)
        return np.bincount(ix,weights=v[m])/count
    def interval(v,m):
        a=patient(v,m)
        rng=np.random.default_rng(1804)
        y=np.concatenate([rng.choice(a,(250,len(a))).mean(1) for j in range(20)])
        return a.mean(),*np.percentile(y,[2.5,97.5])
    models=[np.load(P/f'pred{i}.npz') for i in (1203,1204,1205)]
    def load(k):return np.stack([z['full_'+k][idx].astype('d') for z in models])
    pr=load('prior');pr/=pr.sum(-1,keepdims=True)
    mu=load('mu')[:,:,:,3:]*15
    post=weights(pr,L)
    np.testing.assert_allclose(post,load('w'),atol=2.e-6)
    def avg(w):return (w[...,None]*mu).sum(2).mean(0)
    def reduce(v):return np.where(mask,v*obs,0).sum(1)
    def loss(v):return reduce(np.abs(v-Y))
    base=avg(pr);error=loss(base)
    assert abs(patient(error,np.ones_like(n,bool)).mean()-8.0535067)<.00002
    cuts=np.quantile(meta['power'][(d['part']==0)&(meta['n']>0)],[.25,.75])*g
    groups={'all':n>=0,'no_pairs':n==0,'any':n>0,'one':n==1,'multiple':n>1,'four':n==4,
            'low_signal':(n>0)&(power<cuts[0]),'high_signal':(n>0)&(power>=cuts[1]),'pre_NE':on}
    rows=[]
    # At fixed weights and emissions, modulate strength only. Reverse is diagnostic, not a candidate.
    for scale in [1,0.25,4,16,-1]:
        w=weights(pr,L*scale)
        forecast=avg(w)
        shift=forecast-base
        first_order=reduce(shift*np.sign(base-Y))
        vals=dict(q=power,noise=sig,tv=np.abs(w-pr).sum(-1).mean(0)/2,
            span=reduce(np.ptp(mu,axis=2).mean(0)),abs_move=reduce(abs(shift)),
            sign_cost=first_order,crossing_cost=loss(forecast)-error-first_order,
            prior_mae=error,mae=loss(forecast))
        for key,m in groups.items():
            delta,lo,hi=interval(loss(forecast)-error,m)
            rows.append(dict(group=key,strength=scale,patients=np.unique(ids[m]).size,origins=m.sum(),
                 **{k:patient(v,m).mean() for k,v in vals.items()},delta=delta,lo95=lo,hi95=hi))
    save('factual',rows)
    print('Real',rows[0],flush=True)
    # Integrate over all four possible hidden labels within each fitted seed.
    # Each artificial patient keeps the same emissions under every visibility/noise condition.
    # Targets are model-internal. Errors are conditional on compatible labels, not estimates of treatment efficacy.
    pr=pr[:,on];C=load('b')[:,on]*15;M=mu[:,on]
    prior=(pr[...,None]*C).sum(2);priorM=(pr[...,None]*M).sum(2)
    wt=np.exp(-np.array([570,420,270,120])/720)[None,:]*np.ones((on.sum(),1))
    strong=np.broadcast_to(kernel(np.full(4,60.))*g,(on.sum(),4,4))
    w0=W[on];b=B[on];s=sig[on,None]
    avail=(w0>0).astype(float)
    strong_subset=strong*avail[:,:,None]
    power_grid=[('four_unit_low',strong,wt,.5),('four_unit_local',strong,wt,s),
            ('actual_slots_unit_low',strong_subset,w0,.5),('actual_slots_unit_local',strong_subset,w0,s),
            ('actual_design_low',b,w0,.5),('actual_design_local',b,w0,s)]
    rng=np.random.default_rng(19283)
    noises=rng.standard_t(4,size=(8,len(w0),4,1))/np.sqrt(2)
    # Aggregate per patient, then across patients, equally over seeds and MC draws.
    synth=[]
    for name,A,U,S in power_grid:
        v=np.zeros((len(w0),8))
        for noise in noises:
            for i in range(4):
                diff=(A[:,:,i,None]-A)/np.asarray(S).reshape(-1,1,1)+noise
                l=-2.5*np.log1p(diff**2/2)
                inc=((l-l.mean(2,keepdims=True))*U[:,:,None]).sum(1).clip(-4,4)
                w=weights(pr,inc)
                shift=((w-pr)[...,None]*C).sum(2)
                shiftM=((w-pr)[...,None]*M).sum(2)
                err=prior-C[:,:,i];errM=priorM-M[:,:,i]
                stat=[abs(w-pr).sum(2)/2,abs(shift).mean(2),abs(err).mean(2),
                  abs(err+shift).mean(2),(err**2).mean(2),((err+shift)**2).mean(2),
                  (shift**2).mean(2),(((errM+shiftM)**2-errM**2)*obs[on]).sum(2)]
                v+=np.mean(np.stack(stat,axis=2)*pr[:,:,i,None],axis=0)/len(noises)
        for group in ['all','any','high_signal']:
            m=on&groups[group]
            def avg1(x):
                a=np.zeros(len(on));a[on]=x
                return patient(a,m).mean()
            tv,shift,mae,new,mse,newmse,indep,m_delta=[avg1(a) for a in v.T]
            row=dict(design=name,group=group,patients=len(np.unique(ids[m])),origins=m.sum(),tv=tv,
             abs_shift=shift,prior_mae=mae,replay_mae=new,prior_rmse=mse**.5,replay_rmse=newmse**.5,
             rmse_reduction_percent=100*(1-(newmse/mse)**.5),independent_label_mse_increase=indep,
             late_map_mse_delta=m_delta)
            synth.append(row)
            if group=='all':print(name,tv,mae,new,100*(1-(newmse/mse)**.5),flush=True)
    save('compatible',synth)
if __name__=='__main__':main()
