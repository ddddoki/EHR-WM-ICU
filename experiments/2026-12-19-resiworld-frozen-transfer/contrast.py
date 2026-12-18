"""Clinical weight transfer to three continuations, with no fitted readouts."""
from pathlib import Path
import os,csv
import numpy as np
os.umask(0o077)
D=Path(__file__).resolve().parent;P=D/'private';O=D/'results'
NAMES=['linear','feedback','feedback_half','feedback_double','feedback_clean']
pairs=['hold-taper','hold-stop','taper-stop']
def interval(z):
    avg=z.mean()
    se=z.std(ddof=1)/np.sqrt(len(z))
    return avg,avg-1.96*se,avg+1.96*se
def save(name,rows):
    with (O/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def strata_idx(r):
    # Stored rate = 10 * micrograms/kg/min. Avoid zero-width groups.
    return np.searchsorted([.5,1.,2.,4.],r,side='right')
def retain(score,wt,strata,q):
    # Equal patient weights before selection. Exact tied-mass splitting.
    pi=np.zeros_like(score,dtype='d')
    bands=[]
    for label in np.unique(strata):
        i=np.flatnonzero(strata==label)
        x=score[i];w=wt[i]
        a=np.argsort(x,axis=0,kind='stable')
        ranked=np.take_along_axis(x,a,axis=0)
        mass=w[a].cumsum(0)
        cut=(mass<q*w.sum()).sum(0)
        threshold=ranked[cut,np.arange(x.shape[1])]
        low=x<threshold;equal=x==threshold
        share=(q*w.sum()-(low*w[:,None]).sum(0))/(equal*w[:,None]).sum(0)
        pi[i]=low+equal*share.clip(0,1)
        np.testing.assert_allclose((w[:,None]*pi[i]).sum(0),q*w.sum(),rtol=1.e-10)
        # Local estimate of the conditional loss at the estimated quantile.
        # In an atom, use the tied observations themselves.
        radius=max(.025,3./len(i))*w.sum()
        bd=(mass>=q*w.sum()-radius)&(mass<=q*w.sum()+radius)
        neigh=np.zeros_like(bd)
        np.put_along_axis(neigh,a,bd,axis=0)
        near=np.where((equal.sum(0)>1)[None,:],equal,neigh|equal)
        bands.append((i,near*w[:,None]))
    return pi/q,bands
def assess(scenario):
    with np.load(P/f'{scenario}.npz') as z:
        ix=z['pid'];rate=z['rate'];truth=z['target'].astype(float).reshape(len(ix),15)
        models={k:z[k].reshape(3,len(ix),15).astype(float) for k in
                ['rw_online','rw','same_no_path','gru','ehr','gru_adapt','ehr_adapt']}
        models['zero']=np.zeros_like(models['rw'])
        j=[0,0,1];k=[1,2,2]
        v=z['level'].astype(float).var(0)
        total=z['levelvar'].mean(0)+v[:,j]+v[:,k]
        scoring=dict(bdelta=z['bdelta'].mean(0),total=total,qwidth=z['width'].mean(0),
                     dose=np.broadcast_to(rate[:,None],truth.shape))
    _,pat,count=np.unique(ix,return_inverse=True,return_counts=True)
    w=1./count[pat];n=len(ix);m=len(count)
    def patients(x):return np.bincount(pat,weights=x*w,minlength=m)
    assert np.isfinite(truth).all() and np.all(rate>0)
    assert n==7842 and m==1345
    # Conditional differences are ordered as hold-taper, hold-stop and taper-stop.
    for a in [truth,*models.values()]:
        v=a.reshape(-1,3,5)
        np.testing.assert_allclose(v[:,0]+v[:,2],v[:,1],atol=3e-5,rtol=2e-5)
    pred={k:a.mean(0) for k,a in models.items()}
    errors={k:abs(a-truth) for k,a in pred.items()}
    for k,a in models.items():
        if k!='zero':scoring[k+'_abs']=abs(pred[k]);scoring[k+'_sd']=a.std(0)
    scoring={k:a.reshape(n,15).astype(float) for k,a in scoring.items()}
    assert all(np.isfinite(x).all() for x in scoring.values())
    info=dict(scenario=scenario,events=n,patients=m)
    sums={};sa={};base={}
    for k,a in models.items():
        base[k]=patients(errors[k].mean(1))
        for l,pair in enumerate(pairs):
            sec=slice(5*l,5*l+5)
            v=patients(errors[k][:,sec].mean(1))
            detail.append(dict(**info,pair=pair,model=k,mae=v.mean(),
              true_scale=patients(abs(truth[:,sec]).mean(1)).mean(),
              pred_scale=patients(abs(pred[k][:,sec]).mean(1)).mean()))
    def record(k,rule,mask,bands,scope,q):
        e=errors[k]
        if bands:
            b=np.zeros_like(e)
            for i,tie in bands:
                b[i]=(tie*e[i]).sum(0)/tie.sum(0)
            inf=patients(((e-b)*mask+b).mean(1))
        else:inf=base[k]
        val,l,h=interval(inf)
        np.testing.assert_allclose(val,patients((e*mask).mean(1)).mean(),atol=1.e-9)
        seeds=np.asarray([patients((abs(a-truth)*mask).mean(1)).mean() for a in models[k]])
        sc=patients((mask*abs(truth)).mean(1)).mean()
        row=dict(**info,scope=scope,coverage=q,model=k,selector=rule,mae=val,lo95=l,hi95=h,
             retained_mean_abs_truth=sc,retained_mean_abs_pred=patients((mask*abs(pred[k])).mean(1)).mean(),
             seed1203=seeds[0],seed1204=seeds[1],seed1205=seeds[2])
        metrics.append(row)
        sums[k,rule]=inf
        sa[k,rule]=seeds
    ext=['gru','ehr','gru_adapt','ehr_adapt']
    for scope,q in [('all',1.),('pair_horizon',.5),('pair_horizon',.8),('dose_strata',.5)]:
        sums={};sa={}
        for k in models:record(k,'all' if q==1 else 'random',1.,[],scope,q)
        if q<1:
            for rule,score in scoring.items():
                group=strata_idx(rate) if scope=='dose_strata' else np.zeros(n)
                weights,bands=retain(score,w,group,q)
                which={'rw_online'}
                if rule in ('dose','bdelta','total'):which.update(ext)
                if rule=='qwidth':which.update(['gru','gru_adapt'])
                if rule.endswith(('_abs','_sd')):which.add(rule.rsplit('_',1)[0])
                for k in sorted(which):record(k,rule,weights,bands,scope,q)
        own=('rw_online','bdelta' if q<1 else 'all')
        def best(keys):
            return min([k for k in sums if k[0] in keys and k[1] not in ('bdelta','total')],key=lambda a:sums[a].mean())
        def compare(label,our,ref):
            diff=sums[ref]-sums[our]
            gain,lo,hi=interval(diff)
            coef=sa[ref]-sa[our]
            summary.append(dict(**info,scope=scope,coverage=q,comparison=label,model=our[0],rule=our[1],
              ref=ref[0],ref_rule=ref[1],mae=sums[our].mean(),ref_mae=sums[ref].mean(),gain=gain,lo95=lo,hi95=hi,
              pct=100*gain/sums[ref].mean(),seed1203=coef[0],seed1204=coef[1],seed1205=coef[2]))
        b=best(ext)
        compare('strongest_external',own,b)
        for fam in ['gru','ehr']:compare('best_'+fam,own,best([fam,fam+'_adapt']))
        if q==1:
            for k in models:
                if k!=own[0]:compare('unselected',own,(k,'all'))
            print(scenario,'all',own,round(sums[own].mean(),5),'best',b,round(sums[b].mean(),5),flush=True)
        else:
            for rule in ['total','rw_online_abs','rw_online_sd','random','dose','qwidth']:
                compare('selector_only',own,('rw_online',rule))
            compare('same_cases_external',('rw_online',b[1]),b)
            compare('same_cases_bdelta',own,min([(k,'bdelta') for k in ext],key=lambda a:sums[a].mean()))
            if q==.5:print(scenario,scope,round(sums[own].mean(),6),b,round(sums[b].mean(),6),flush=True)
if __name__=='__main__':
    detail=[];summary=[];metrics=[]
    for s in NAMES:assess(s)
    for tag,r in [('pair',detail),('summary',summary),('metrics',metrics)]:save('contrast_'+tag,r)
