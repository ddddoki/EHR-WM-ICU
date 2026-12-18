"""Audit matched factual response differences using previously frozen forecasts."""
from pathlib import Path
import os,csv,hashlib,json
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:
    os.environ[key]='1'
import numpy as np
os.umask(0o077)
D=Path(__file__).resolve().parent
R=Path(os.environ.get('RESIWORLD_ROOT',D.parent))
O=D/'results'
A=R/'resiworld_online_20261218'/'private'
F=R/'resiworld_evidence_20261218'/'private'
S=(1203,1204,1205)
BOOT=2000

def matching(pid,r,pre,actual,hours,kind):
    # Match on covariates and assigned action only. No follow-up in this function.
    def dose(u):
        return np.log1p(u.clip(0,15)/.2)
    d=dose(actual)-dose(pre)
    usable=(r[:,33]==0)&(abs(r[:,9]-pre)<1e-5)&(r[:,17]>0)&(r[:,18]<2/24)&(r[:,13]>0)&(abs(d)>.03)
    state=np.c_[(r[:,1]*15+75)/6,r[:,3]*15/6,r[:,0]*20/18,np.log1p(pre.clip(0)/.2)/.6,r[:,18]*48]
    assert np.isfinite(state).all()
    assert np.all((np.diff(hours)>0)|(np.diff(pid)!=0))
    assert np.all(np.diff(pid)>=0)
    assert np.array_equal(np.where(actual<1e-5,2,np.where(actual>pre,0,1)),kind)
    ids=np.flatnonzero(usable)
    rows={key:[] for key in ['strict','one_use']}
    valid=0
    for ix in np.split(ids,np.flatnonzero(np.diff(pid[ids]))+1):
        if len(ix)<2:continue
        i,j=ix[np.asarray(np.triu_indices(len(ix),1))]
        distance=abs(state[i]-state[j])
        ok=((hours[j]-hours[i])>4.25+1e-6)&(r[i,10]==r[j,10])&(abs(d[i]-d[j])>=.25)&(distance.max(1)<=1+1e-6)
        valid+=int(ok.sum())
        available={k:np.ones(len(ix),bool) for k in rows}
        pos=np.flatnonzero(ok)
        for k in pos[np.argsort((distance[ok]**2).sum(1),kind='stable')]:
            a,b=i[k],j[k]
            if d[a]<d[b]:a,b=b,a
            ia,ib=np.searchsorted(ix,[a,b])
            for key,allowed in available.items():
                if not (allowed[ia] and allowed[ib]):continue
                rows[key].append((a,b))
                allowed[[ia,ib]]=False
                if key=='strict':
                    allowed&=(abs(hours[ix]-hours[a])>4.25+1e-6)&(abs(hours[ix]-hours[b])>4.25+1e-6)
    pairs={k:np.asarray(v,int).reshape(-1,2).T for k,v in rows.items()}
    report=dict(eligible_origins=int(usable.sum()),eligible_patients=len(np.unique(pid[usable])),candidate_pairs=valid)
    for name,(i,j) in pairs.items():
        assert len(np.unique(np.r_[i,j]))==2*len(i)
        assert np.all(pid[i]==pid[j]) and np.all(d[i]-d[j]>=.25)
        if name=='strict':
            ix=np.sort(np.r_[i,j])
            assert np.all((np.diff(pid[ix])!=0)|(np.diff(hours[ix])>4.25+1e-6))
        dif=abs(state[i]-state[j])
        report[name]=dict(pairs=len(i),patients=len(np.unique(pid[i])),both_decrease=int(((kind[i]>0)&(kind[j]>0)).sum()),
            opposite=int((d[i]*d[j]<0).sum()),median_gap_h=float(np.median(abs(hours[i]-hours[j]))),
            median_abs_map_gap=float(np.median(dif[:,0]*6)),median_action_gap=float(np.median(d[i]-d[j])))
    return pairs,report

def read_data():
    with np.load(R/'resiworld_paths_20261218/clinical/private/events.npz') as ev:
        sel=ev['part']==2
        assert sel.sum()==23060
        yy=ev['y']
        pid=ev['pid']
        check=hashlib.sha256(np.column_stack([pid,np.nan_to_num(yy)*1000]).round().astype('<i8').tobytes()).hexdigest()
        pid=pid[sel]
        y=yy[sel]
        x=ev['x'][sel]
    gapbase=R/'resiworld_withinrank_20261217'
    gaps=next(p/'gaps_reserved.npz' for p in (D/'private',gapbase,gapbase/'PRIVATE') if (p/'gaps_reserved.npz').exists())
    with np.load(gaps) as z:
        assert hashlib.sha256(np.round(np.nan_to_num(y)*100).astype('<i4').tobytes()).digest()==z['check'].tobytes()
        tm,kind=z['hours'],z['t']
    with np.load(A/'timecheck.npz') as z:
        assert z['check'].item()==check
        c={k:z[k][sel] for k in ['pre_dose','actual','next_ne','next_co','tgt_chart','map60','aligned60']}
    r=np.load(A/'history34.npy',mmap_mode='r')[sel,-1,:].astype(float)
    np.testing.assert_array_equal(r[:,[1,9,10,11,12,17,18,19,33]],x[:,-1])
    pairs,report=matching(pid,r,c['pre_dose'].astype(float),c['actual'].astype(float),tm,kind)
    print('design',report,flush=True)
    online=np.isfinite(c['map60']).any(1)&c['aligned60']&(r[:,33]==0)
    idx=np.flatnonzero(online&np.isfinite(y[:,3:]).any(1))
    assert len(idx)==8956
    def sstack(folder,fmt,key,mask=None):
        z=[]
        for seed in S:
            with np.load(folder/fmt.format(seed)) as f:
                a=f[key]
                z.append(a if mask is None else a[mask])
        return np.stack(z).astype(float)
    def pred(k):return sstack(F,'pred{}.npz','full_'+k,sel)
    paths,w,common=pred('mu'),pred('w'),pred('var')
    np.testing.assert_allclose(w.sum(-1),1.,atol=2e-5)
    mu=(paths*w[:,:,:,None]).sum(2)
    bw=(w[:,:,:,None]*(paths-mu[:,:,None])**2).sum(2).mean(0)
    unc=dict(between=bw*225,total=(bw+common.mean(0)+mu.var(0))*225)
    base=dict(rw=mu,gru=sstack(A,'base{}.npz','gru',sel),ehr=sstack(A,'base{}.npz','ehr',sel))
    def late(k):return sstack(A,'mimic{}.npz',k)
    corrected={k:late(k) for k in ['rw_online','gru_adapt','gru_simple','gru_level','ehr_adapt','ehr_level','ehr_simple','carry']}
    for k,v in base.items():
        np.testing.assert_allclose(v[:,:,3:],late(k),atol=3e-5,rtol=3e-5)
    with np.load(D/'private/mimic_frozen.npz') as z:
        np.testing.assert_array_equal(z['idx'],idx)
        unc60={}
        for k in ['between','total']:
            u=np.full((len(pid),5),np.nan)
            u[idx]=z[k]
            assert np.isfinite(u[idx]).all() and u[idx].min()>=-1e-6
            unc60[k]=u.clip(0)
    t=c['tgt_chart']
    early=(t<np.minimum(c['next_ne'],c['next_co'])[:,None]-1.e-4)&(t<=240.00001)
    return pid,r[:,1],kind,y.astype(float),x[:,-12:,0].std(1)*15,pairs,report,online,early,base,corrected,unc,unc60


def rank_risk(err,score,weights,cover=(.5,.8)):
    """Exact patient-weighted coverage, including ties. Rows of weights are resamples."""
    order=np.argsort(score,kind='stable')
    group=np.r_[0,1+np.flatnonzero(np.diff(score[order])!=0)]
    mass=np.add.reduceat(weights[:,order],group,axis=1)
    cost=np.add.reduceat(weights[:,order]*err[order],group,axis=1)
    cum=mass.cumsum(1)
    out={}
    for q in cover:
        den=q*cum[:,-1]
        kept=np.clip(den[:,None]-(cum-mass),0,mass)
        frac=np.divide(kept,mass,out=np.zeros_like(kept),where=mass>0)
        out[q]=(cost*frac).sum(1)/den
    return out

def ci(value):
    return [float(value[0]),*np.quantile(value[1:],[.025,.975]).tolist()]

def run():
    pid,b,kind,y,vol,pairs,design,live,early,base,corrected,unc,unc60=read_data()
    metrics=[];diffs=[];selection=[];risks=[]
    width=np.load(D/'private/gru_width.npy')
    assert width.shape==(23060,5) and np.isfinite(width).all()
    def panel(label,window,before=False,updates=False,red=False,choose='strict',rank=False):
        i,j=pairs[choose]
        filt=np.ones(len(i),bool)
        if red:filt&=(kind[i]>0)&(kind[j]>0)
        if updates:filt&=live[i]&live[j]
        i,j=i[filt],j[filt]
        aligned_count=len(i)
        valid=np.isfinite(y)
        if before:valid&=early
        good=valid[i,window]&valid[j,window]
        keep=good.any(1)
        i,j,good=i[keep],j[keep],good[keep]
        patients,inv,n=np.unique(pid[i],return_inverse=True,return_counts=True)
        m=len(n)
        meta=dict(panel=label,matched=aligned_count,pairs=len(i),patients=m,shared_slots=int(good.sum()))
        design['evaluated'][label]=meta
        if m<2:return
        def contrast(z):
            return (z[...,i,:]-z[...,j,:]-(b[i]-b[j])[:,None])*15
        def avg(z):
            return np.where(good,z,0).sum(-1)/good.sum(1)
        truth=contrast(y[:,window])
        Y=avg(truth)
        preds={k:contrast(v[:,:,window]) for k,v in base.items()}
        if updates:
            preds.update({k:contrast(v) for k,v in corrected.items()})
        shape=preds['rw'].shape
        preds['same_change']=np.zeros(shape)
        preds['same_level']=np.broadcast_to(-15*(b[i]-b[j])[:,None],shape)
        err={};direction={};scores={}
        for key,z in preds.items():
            assert np.isfinite(z).all()
            avgz=z.mean(0)
            err[key]=avg(abs(avgz-truth))
            direction[key]=.5+.5*np.sign(np.round(avg(avgz),5))*np.sign(np.round(Y,5))
            sc={'history':np.hypot(vol[i],vol[j])}
            if key not in ('same_change','same_level','carry'):
                sc.update(magnitude=abs(avgz).mean(1),seed=z.std(0).mean(1))
            if key in ('rw','rw_online'):
                vset=unc60 if key=='rw_online' else {tag:a[:,window] for tag,a in unc.items()}
                for tag,a in vset.items():
                    sc[tag]=np.sqrt(a[i]+a[j]).mean(1)
            if rank:
                sc['gru_width']=np.hypot(width[i],width[j]).mean(1)
                # Use the identical full model ranking across all predictors.
                vv=unc60['total'] if updates else unc['total'][:,3:]
                sc['shared_rw']=np.sqrt(vv[i]+vv[j]).mean(1)
            scores[key]=sc
        def pat(x):return np.bincount(inv,weights=x)/n
        rng=np.random.default_rng(121921)
        draws=np.vstack([np.ones(m),rng.multinomial(m,np.full(m,1/m),size=BOOT)])
        loss={};sign={}
        focus='rw_online' if updates else 'rw'
        for k,z in preds.items():
            loss[k]=draws@pat(err[k])/m
            sign[k]=draws@pat(direction[k])/m
            mae,lo,hi=ci(loss[k])
            a,u,v=ci(sign[k])
            seeds=[float(pat(t).mean()) for t in avg(abs(z-truth))]
            metrics.append(dict(**meta,model=k,mae=mae,lo95=lo,hi95=hi,direction=a,dirlo=u,dirhi=v,
               abs_prediction=float(pat(avg(abs(z.mean(0)))).mean()),abs_target=float(pat(avg(abs(truth))).mean()),
               seed1203=seeds[0],seed1204=seeds[1],seed1205=seeds[2]))
        refs=[k for k in preds if k!=focus]
        for k in refs:
            gain,lo,hi=ci(loss[k]-loss[focus])
            sg,sl,sh=ci(sign[focus]-sign[k])
            diffs.append(dict(**meta,model=focus,ref=k,gain=gain,lo95=lo,hi95=hi,dir_gain=sg,dir_lo=sl,dir_hi=sh))
        best=min((k for k in refs if k.startswith(('gru','ehr'))),key=lambda k:loss[k][0])
        print(label,len(i),m,focus,round(loss[focus][0],4),'best neural',best,round(loss[best][0],4),
              'gain',np.round(ci(loss[best]-loss[focus]),4),flush=True)
        if not rank or m<20:return
        # All nominal 2-4 h horizons used in ranking. Resample patients and rerank.
        assert window.start==3 and not before
        raw={}
        for start in range(0,len(draws),128):
            wt=draws[start:start+128,inv]/n[inv]
            for key,methods in scores.items():
                for method,sc in methods.items():
                    assert np.isfinite(sc).all()
                    for q,val in rank_risk(err[key],sc,wt).items():
                        raw.setdefault((key,method,q),[]).append(val)
        res={k:np.concatenate(v) for k,v in raw.items()}
        for q in (.5,.8):
            for k,v in loss.items():res[k,'random_expectation',q]=v
            for (k,method,w),est in res.items():
                if w!=q:continue
                value,lo,hi=ci(est)
                selection.append(dict(**meta,coverage=q,model=k,selector=method,mae=value,lo95=lo,hi95=hi))
            for our in ('between','total'):
                ref=res[focus,our,q]
                for (k,method,w),est in res.items():
                    if w!=q or (k,method)==(focus,our):continue
                    gain,lo,hi=ci(est-ref)
                    risks.append(dict(**meta,coverage=q,model=focus,selector=our,ref_model=k,ref_selector=method,
                                      gain=gain,lo95=lo,hi95=hi))
    design['evaluated']={}
    late=slice(3,None)
    panel('onset',late,rank=True)
    panel('online_common',late,updates=True,rank=True)
    panel('early_before_next',slice(0,2),before=True)
    panel('late_before_next',late,before=True)
    panel('both_reduced',late,red=True)
    panel('one_use',late,choose='one_use')
    panel('online_one_use',late,choose='one_use',updates=True)
    O.mkdir(exist_ok=True)
    for key,rows in [('metrics',metrics),('gains',diffs),('risk',selection),('risk_gains',risks)]:
        if not rows:continue
        with (O/f'within_{key}.csv').open('w',encoding='utf8',newline='') as file:
            writer=csv.DictWriter(file,fieldnames=list(rows[0]),lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
    (O/'within_design.json').write_text(json.dumps(design,indent=2,allow_nan=False)+'\n',encoding='utf8')

if __name__=='__main__':run()
