"""Weighted selective risk of factual 2-4 h MAP forecasts. Export aggregates only."""
from pathlib import Path
import argparse,csv,os,time
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[name]='1'
import numpy as np
os.umask(0o077)
SEEDS=[1203,1204,1205]
COVER=[50,80]
HERE=Path(__file__).resolve().parent
NEW=HERE.parent
ROOT=NEW.parent
OLD=ROOT/'resiworld_paths_20261218'/'clinical'/'private'
NBOOT=2000
def write(folder,key,rows):
    with (folder/f'{key}.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
def group(ids):
    _,inv,cnt=np.unique(ids,return_inverse=True,return_counts=True)
    return inv,1./cnt[inv],len(cnt)
def avg(t):
    # Average only forecast-time scores across ALL five horizons, ignoring follow-up masks.
    return t[:,3:].mean(1)*15
def weight(z):
    assert z.ndim==3 and z.shape[-1]==4 and z.min()>=0 and np.isfinite(z).all()
    np.testing.assert_allclose(z.sum(2),1.,atol=2e-5)
    return z
def mean(z,p):return (z*p[:,:,:,None]).sum(2)
def var(z,p):
    m=mean(z,p)
    return (((z-m[:,:,None,:])**2*p[:,:,:,None]).sum(2)).mean(0)
def sd(z,p):return avg(np.sqrt(var(z,p)))
def error(actual,pred):
    e=abs(actual[:,3:]-pred[:,3:])*15
    assert np.isfinite(e).any(1).all()
    return np.nanmean(e,axis=1)
def fitted(scores,labels,ids,fit_ids):
    """Five admission folds for OOF development scores. Apply a common model to reserved origins."""
    ref=['map_sd','recent_level','density','pre_ne','hist_ne','dose','seed','within','sigma','n','amp']
    keys=ref+['prior','path']
    X=np.column_stack([scores[k] for k in keys])
    rng=np.random.default_rng(81246)
    inv,_,n=group(ids[fit_ids])
    assert n>=50
    fold=rng.permutation(n)[inv]%5
    subsets={'fit_basic':list(range(len(ref))),
             'fit_prior':list(range(len(ref)+1)),
             'fit_path':list(range(len(ref)))+[len(ref)+1],
             'fit_prior_path':list(range(len(ref)+2))}
    outputs={k:np.zeros(len(ids)) for k in subsets}
    for f in list(range(5))+[-1]:
        sub=fit_ids[fold!=f]; target=fit_ids[fold==f] if f>=0 else np.setdiff1d(np.arange(len(ids)),fit_ids)
        _,w,n=group(ids[sub]);w=w/n
        def transform(xx):
            v=np.zeros((len(xx),len(keys)))
            for j in range(len(keys)):
                col=X[sub,j]
                if col.min()==col.max():continue
                ix=np.argsort(col)
                xc=col[ix];wc=np.r_[0,np.cumsum(w[ix])]
                v[:,j]=(wc[np.searchsorted(xc,xx[:,j],'left')]+wc[np.searchsorted(xc,xx[:,j],'right')])/2
            return v
        a=transform(X[sub]);z=transform(X[target])
        offset=w@a
        scale=np.sqrt(w@((a-offset)**2)).clip(.08)
        a=(a-offset)/scale; z=(z-offset)/scale
        base=w@labels[sub]
        gram=(a.T*w)@a+.25*np.eye(a.shape[1])
        rhs=a.T@(w*(labels[sub]-base))
        for name,j in subsets.items():
            coef=np.linalg.solve(gram[np.ix_(j,j)],rhs[j])
            outputs[name][target]=base+z[:,j]@coef
    scores.update(outputs)
def load(opt):
    with np.load(opt.old/'events.npz') as z:
        part=z['part'];sel=part==2; yy=z['y'];ids=z['pid']
        d=(part==1)&np.isfinite(yy[:,3:]).any(1)
        with np.load(opt.frozen/'sample.npz') as old:
            np.testing.assert_array_equal(old['p'],ids[sel])
            np.testing.assert_array_equal(old['y'],yy[sel])
            test=old['sel']
        idx=np.concatenate([np.flatnonzero(d),np.flatnonzero(sel)[test]])
        assert d.sum()==767 and test.sum()==22789 and np.unique(ids[sel][test]).size==1707
        ii=np.flatnonzero(part[idx]==2)
        jj=np.flatnonzero(part[idx]==1)
        x=z['x'][idx];u=z['a'][idx,:,0].astype(float);y=yy[idx].astype(float);pid=ids[idx]
    # One conditional dose plan per sample; y is only used in scoring and development calibration.
    def grab(files,key,ix):
        out=np.stack([f[key][ix] for f in files]).astype(float)
        assert np.isfinite(out).all(),key
        return out
    paths=[np.load(opt.input/f'pred{s}.npz') for s in SEEDS]
    def g(k):return grab(paths,k,idx)
    mu=g('full_mu');w=weight(g('full_w'));p=weight(g('full_prior'))
    common=g('full_var');b=g('full_b')
    assert mu.shape==(3,len(idx),4,8) and b.shape==mu.shape
    assert common.shape==(3,len(idx),8) and common.min()>=0
    v=var(mu,w);m=mean(mu,w);u0=x[:,-1,1]
    score=dict(path=sd(mu,w),prior=sd(mu,p),uniform=sd(mu,np.full_like(w,.25)),
               seed=avg(m.std(0)),within=avg(common.mean(0)**.5),
               total=avg((common.mean(0)+v+m.var(0))**.5),
               map_sd=x[:,-12:,0].std(1)*15,recent_level=np.abs(x[:,-1,0])*15,
               density=(x[:,-12:,7]>0).mean(1),pre_ne=u0,
               hist_ne=np.abs(np.diff(x[:,-13:,1],axis=1)).max(1),
               dose=np.abs(u-u0[:,None]).mean(1),tv=np.abs(w-p).sum(2).mean(0)/2)
    with np.load(opt.input/'evidence.npz') as z:
        tr=(part==0)&(z['n']>0)
        cutoff=np.quantile(z['power'][tr],.75)
        for k in ('n','amp','sigma','power'):
            assert z[k].shape==(len(part),)
            score[k]=z[k][idx].astype(float)
    score['amp']=np.where(score['n']==0,0.,score['amp'])
    for k,v in score.items():
        if not np.isfinite(v).all():raise ValueError('Nonfinite score '+k)
    e=error(y,m.mean(0))
    fitted(score,e,pid,jj)
    transfers={k:v.copy() for k,v in score.items()}
    errs={'full':e[ii]}
    sc={k:v[ii] for k,v in score.items()}
    for name in ('coarse','aligned','noise','fixed'):
        zz=g(name+'_mu');ww=weight(g(name+'_w'))
        sc[name]=sd(zz,ww)[ii]
        errs[name]=error(y,mean(zz,ww).mean(0))[ii]
    for k in ('coarse','aligned','noise','extended','filtered','rounded'):
        sc['reroute_'+k]=sd(mu,weight(g('full_reroute_'+k)))[ii]
    for f in paths:f.close()
    # These are direct scores and conditional forecast comparators only.
    base=[np.load(opt.frozen/f'seed{s}.npz') for s in SEEDS]
    prev=[np.load(opt.old/f'paths{s}.npz') for s in SEEDS]
    def old(k):return grab(base,k,test)
    def previous(k):return grab(prev,k,test)
    original_mu=old('path_fact');old_w=weight(old('original'))
    previous_mu=previous('both_mu'); prev_w=weight(previous('both_w'))
    sc['original']=sd(original_mu,old_w)
    sc['previous']=sd(previous_mu,prev_w)
    errs['original']=error(y[ii],mean(original_mu,old_w).mean(0))
    errs['previous']=error(y[ii],mean(previous_mu,prev_w).mean(0))
    for k in ('gru','ehr'):
        v=old(k);sc[k+'_seed']=avg(v.std(0));errs[k]=error(y[ii],v.mean(0))
    sc['Bdelta']=sd(b,w)[ii]
    sc['Bdelta_prior']=sd(b,p)[ii]
    sc['Bdelta_original']=sd(old('path_maintain')-old('path_stop'),old_w)
    sc['Bdelta_previous']=sd(previous('both_contrast'),prev_w)
    for f in base+prev:f.close()
    # Cross-check the priors, uncertainty scores and all calibration covariates.
    for k,v in sc.items():
        if not np.isfinite(v).all():raise ValueError('Nonfinite '+k)
    seeds={}
    for i,k in enumerate(SEEDS):
        a=w[i:i+1];prior=p[i:i+1];z=mu[i:i+1]
        seeds[k]=(error(y[ii],m[i,ii]),dict(path=sd(z,a)[ii],prior=sd(z,prior)[ii],
           total=avg((common[i]+var(z,a))**.5)[ii],map_sd=sc['map_sd']))
    # Compatibility checks against the previous clinical study.
    inv,w0,n=group(pid[ii])
    np.testing.assert_allclose([w0@errs[k]/n for k in ('original','previous','gru','ehr')],
                                [8.061802,8.066010,8.098395,8.163821],atol=1e-5)
    return pid[ii],errs,sc,seeds,transfers,pid[jj],jj,ii,cutoff,tr.sum()
def choose(r,w,target):
    mass=np.cumsum(w[r]);q=np.searchsorted(mass,target-1.e-10)
    keep=np.zeros(len(w))
    keep[r[:q]]=1
    keep[r[q]]=np.clip((target-(mass[q-1] if q else 0))/w[r[q]],0,1)
    np.testing.assert_allclose(w@keep,target,rtol=1e-9)
    return keep
def bootstrap_fixed(boot,g,w,y,keep):
    z=w*keep
    v=boot@np.bincount(g,weights=z*y)
    m=boot@np.bincount(g,weights=z)
    return v/np.maximum(m,1e-12)
def bootstrap_rank(boot,g,w,y,r,target):
    """Re-estimate each rank cutoff, including the final fractional event, in every resample."""
    n=boot.shape[1];y=y[r];g=g[r];w=w[r];cs=w.cumsum()
    # Pre-sum groups far from the boundary; widen if any resample falls outside.
    radius=2.3*np.sqrt(n)
    while True:
        a=np.searchsorted(cs,target-radius);b=min(np.searchsorted(cs,target+radius)+1,len(g))
        pre=boot@np.bincount(g[:a],weights=w[:a],minlength=n)
        pre_e=boot@np.bincount(g[:a],weights=w[:a]*y[:a],minlength=n)
        end=boot@np.bincount(g[:b],weights=w[:b],minlength=n)
        if pre.max()<=target+1e-8 and end.min()>=target-1e-8:break
        radius*=2
        assert radius<10*n
    cash=np.empty(len(boot))
    for l in range(0,len(boot),96):
        rows=slice(l,l+96)
        mass=boot[rows][:,g[a:b]]*w[None,a:b]
        cut=np.minimum(mass,np.maximum(target-pre[rows,None]-np.cumsum(mass,axis=1)+mass,0))
        np.testing.assert_allclose(cut.sum(1)+pre[rows],target,atol=1e-7)
        cash[rows]=(pre_e[rows]+cut@y[a:b])/target
    return cash
def ci(v):return np.quantile(v,[.025,.975])
def cdfcut(v,w,p):
    order=v.argsort()
    x=v[order[np.searchsorted(w[order].cumsum(),p*w.sum())]]
    prob=(p*w.sum()-w[v<x].sum())/w[v==x].sum()
    return x,prob
def trial(group_key,ids,errors,sc,rows,bounds,nb,retrospective=False):
    g,w,n=group(ids)
    e=errors['full']
    def grouped(v):return np.bincount(g,weights=w*v)
    if retrospective:
        e=grouped(e)
        sc={k:grouped(v) for k,v in sc.items()}
        g=np.arange(n);w=np.ones(n)
    rng=np.random.default_rng(27);ticket=rng.random(len(e))
    boot=np.random.default_rng(411).multinomial(n,np.full(n,1/n),nb).astype(float)
    baseline=w@e/n;b0=boot@grouped(e)/n
    for cover in COVER:
        c=cover/100
        target=int(c*n) if retrospective else c*n
        tags=dict(panel=group_key,groups=n,origins=len(ids),target_pct=cover)
        boot_mae={'random':b0};maes={'random':baseline};selected={}
        for what,v in sc.items():
            order=np.lexsort((ticket,v));keep=choose(order,w,target)
            s=keep*w
            maes[what]=s@e/target
            selected[what]=keep
            boot_mae[what]=bootstrap_rank(boot,g,w,e,order,target)
            lo,hi=ci(boot_mae[what]);dl,du=ci(boot_mae[what]-b0)
            rows.append(dict(**tags,rule=what,coverage=target/n,origins_kept=int(np.sum(keep>1e-9)) if not retrospective else '',
                             groups_touched=int((grouped(keep)>1e-9).sum()),mae=maes[what],lo=lo,hi=hi,
                             random=baseline,change=maes[what]-baseline,change_lo=dl,change_hi=du))
        requests=[('path',k) for k in sc if k!='path']
        requests.extend([('fit_path','fit_basic'),('fit_prior','fit_basic'),('fit_path','fit_prior'),
                         ('fit_prior_path','fit_prior'),('fit_prior_path','fit_basic'),
                         ('Bdelta','Bdelta_prior'),('Bdelta','path'),('Bdelta','Bdelta_original'),
                         ('Bdelta','map_sd')])
        for a,b in requests:
            if a not in maes or b not in maes:continue
            low,high=ci(boot_mae[a]-boot_mae[b])
            bounds.append(dict(**tags,rule=a,ref=b,delta=maes[a]-maes[b],lo=low,hi=high,
                               changed_mass=.5*w@np.abs(selected[a]-selected[b])/n,
                               changed_rows=int((abs(selected[a]-selected[b])>1e-7).sum())))
def matched(pid,err,sc,boot):
    g,w,n=group(pid)
    def strat(v):
        boundaries=[cdfcut(v,w,q)[0] for q in [.2,.4,.6,.8]]
        return np.searchsorted(boundaries,v,side='left')
    strata=strat(sc['map_sd'])+5*strat(sc['dose'])
    cells=[np.flatnonzero(strata==k) for k in np.unique(strata)]
    ticket=np.random.default_rng(27).random(len(pid))
    rows=[]
    for c in COVER:
        values={};errors={};overlap={}
        for k in ['path','prior','original','previous','uniform','total','seed','sigma','map_sd','dose','fit_basic','fit_path']:
            z=sc[k];keep=np.zeros(len(pid))
            for idx in cells:
                r=np.lexsort((ticket[idx],z[idx]))
                keep[idx]=choose(r,w[idx],c*w[idx].sum()/100)
            s=w*keep;np.testing.assert_allclose(s.sum(),n*c/100,atol=1e-6)
            values[k]=s@err/s.sum()
            errors[k]=bootstrap_fixed(boot,g,w,err,keep)
            overlap[k]=keep
        random=boot@np.bincount(g,weights=w*err)/n
        for k in values:
            lo,hi=ci(errors[k]-random)
            alt='fit_path' if k.startswith('fit') else 'path'
            clo,chi=ci(errors[alt]-errors[k])
            rows.append(dict(target_pct=c,nonempty_strata=len(cells),rule=k,mae=values[k],change=values[k]-w@err/n,
                             lo=lo,hi=hi,comparison=alt,comparison_minus_rule=values[alt]-values[k],diff_lo=clo,diff_hi=chi,
                             changed_mass=.5*w@np.abs(overlap[alt]-overlap[k])/n))
    return rows

def main(opt):
    tic=time.time();opt.output.mkdir(exist_ok=True,parents=True)
    pid,errs,sc,seeds,transfers,dev_id,jj,ii,cutoff,tr_count=load(opt)
    print('loaded',len(pid),'active',int((sc['n']>0).sum()),'dev',len(dev_id),flush=True)
    inv,w,N=group(pid);wdev=group(dev_id)[1]
    pts=[];paired=[];transfer=[];other=[];seed_rows=[]
    # Threshold fixed using all training origins with at least one historical perturbation.
    write(opt.output,'settings',[dict(power_cut=cutoff,training_usable=tr_count,
          valid_dev=len(jj),validation_groups=len(np.unique(dev_id)),bootstrap=opt.reps)])
    for key,mask in [('all',np.ones(len(pid),bool)),('admission',np.ones(len(pid),bool)),
                     ('pre_ne',sc['pre_ne']>0),('usable',sc['n']>0),('multiple',sc['n']>=2),
                     ('large',sc['amp']>=.5-1.e-6),('high_power',sc['power']>=cutoff),('none',sc['n']==0)]:
        if np.unique(pid[mask]).size<40:continue
        basic=['path','prior','original','previous','total','seed','dose','hist_ne','map_sd','fixed','sigma','fit_basic','fit_prior','fit_path','fit_prior_path']
        if key in ('all','admission'):basic=[k for k in sc if not k.startswith('Bdelta')]
        if key=='pre_ne':basic+=[k for k in sc if k.startswith('Bdelta')]
        if key in ('usable','high_power','large'):basic+=[k for k in sc if k.startswith('reroute_')]
        trial(key,pid[mask],{'full':errs['full'][mask]}, {k:sc[k][mask] for k in basic},
              pts,paired,opt.reps,retrospective=key=='admission')
        print('completed',key,round(time.time()-tic,1),flush=True)
        write(opt.output,'risk',pts);write(opt.output,'paired',paired)
    boot=np.random.default_rng(411).multinomial(N,np.full(N,1/N),opt.reps).astype(float)
    ticket=np.random.default_rng(27).random(len(pid))
    for c in COVER:
        target=N*c/100
        y=errs['full'];pop=boot@np.bincount(inv,weights=y*w)/N
        for k in ('path','prior','within','total','seed','map_sd','fit_basic','fit_path','fit_prior','fit_prior_path'):
            scores=transfers[k];v=scores[ii]
            th,prob=cdfcut(scores[jj],wdev,c/100)
            keep=(v<th)|((v==th)&(ticket<prob));s=w*keep
            if s.sum()<=0:continue
            bm=bootstrap_fixed(boot,inv,w,y,keep)
            lo,hi=ci(bm-pop)
            transfer.append(dict(rule=k,target_pct=c,coverage=s.sum()/N,retained=keep.sum(),mae=s@y/s.sum(),
                                 random=w@y/N,change=s@y/s.sum()-w@y/N,lo=lo,hi=hi))
        for k,e in errs.items():
            methods=['map_sd','path']
            if k in ('gru','ehr'):methods.append(k+'_seed')
            elif k!='full':methods.append(k)
            other.append(dict(model=k,rule='all',target_pct=c,mae=w@e/N))
            for method in methods:
                r=np.lexsort((ticket,sc[method]));q=choose(r,w,target)
                other.append(dict(model=k,rule=method,target_pct=c,mae=(q*w)@e/target))
        for seed,(e,ss) in seeds.items():
            for method,z in ss.items():
                r=np.lexsort((ticket,z));q=choose(r,w,target)
                seed_rows.append(dict(seed=seed,rule=method,target_pct=c,mae=(q*w)@e/target,random=w@e/N))
    write(opt.output,'transfer',transfer);write(opt.output,'model_risk',other);write(opt.output,'seed',seed_rows)
    write(opt.output,'matched',matched(pid,errs['full'],sc,boot))
    print('complete',round(time.time()-tic,1))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--input',type=Path,default=NEW/'private')
    parser.add_argument('--old',type=Path,default=OLD)
    parser.add_argument('--frozen',type=Path)
    parser.add_argument('--output',type=Path,default=HERE/'results')
    parser.add_argument('--reps',type=int,default=NBOOT)
    opt=parser.parse_args()
    if opt.frozen is None:opt.frozen=next(ROOT.glob('resiworld_replay_clinical*/PRIVATE'))
    main(opt)
