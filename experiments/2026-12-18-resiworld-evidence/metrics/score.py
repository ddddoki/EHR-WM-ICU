"""Factual 2-4 h MAP and history-only replay checks. Private arrays remain on the server."""
from pathlib import Path
import os,sys,math,csv,json,argparse
os.umask(0o077)
for name in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name]='1'
import numpy as np
ap=argparse.ArgumentParser()
for name in ('private','previous','frozen','registry','output'):
    ap.add_argument('--'+name,type=Path,required=True)
ap.add_argument('--verify-only',action='store_true')
ap.add_argument('--seeds',type=int,choices=[1,2,3],default=3)
args=ap.parse_args()
seeds=[1203,1204,1205][:args.seeds]
NSEED=len(seeds)
dst=args.output
dst.mkdir(exist_ok=True,parents=True)
def save(filename,rows):
    with (dst/filename).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)

registry=json.loads(args.registry.read_text())
assert int(registry['registry_development_reserved_subject_overlap'])==0
S=dict(np.load(args.frozen/'sample.npz'))
P,Y,ok=S['p'],S['y'].astype('d'),S['sel']
with np.load(args.previous/'events.npz') as f:
    part=f['part'];hold=part==2
    assert np.bincount(part).tolist()==[43433,782,23060]
    pid=f['pid']
    assert not np.intersect1d(pid[part==0],pid[part==1]).size
    np.testing.assert_array_equal(pid[hold],P)
    np.testing.assert_array_equal(f['y'][hold],Y)
    xx=f['x'][hold]
    np.testing.assert_array_equal((xx[:,-1,8]==0)&np.isfinite(Y[:,3:]).any(1),ok)
    np.testing.assert_array_equal(xx[:,-1,1],S['dose'])
assert len(np.unique(P[ok]))==1707 and ok.sum()==22789
old=[np.load(args.frozen/f'seed{i}.npz') for i in seeds]
prev=[np.load(args.previous/f'paths{i}.npz') for i in seeds]
groups={'all':ok,'increased':S['typ']==0,'reduced':S['typ']==1,'stopped':S['typ']==2,'pre_ne':S['dose']>0}
if not args.verify_only:
    new=[np.load(args.private/f'pred{i}.npz') for i in seeds]
    with np.load(args.private/'evidence.npz') as f:
        n,amp,sigma,power=(np.asarray(f[k])[hold] for k in ('n','amp','sigma','power'))
        train_event=(part==0)&(f['n']>0)
        cut={k:np.quantile(f[k][train_event],[.25,.5,.75]) for k in ('sigma','power')}
        evidence={k:f[k][hold].astype('d') for k in ('coarse','aligned','noise','extended','filtered','rounded','full')}
    assert n.shape==amp.shape==sigma.shape==P.shape and np.isfinite(n).all() and (n>=0).all()
    assert np.isfinite(amp[n>0]).all()
    groups.update(none=n==0,any_event=n>0,multiple=n>=2,large=(n>0)&(amp>=.5-1e-6),
                  small=(n>0)&(amp<.5-1e-6),multiple_large=(n>=2)&(amp>=.5-1e-6))
    # Group definitions fixed from the training origins with at least one
    # usable historical dose perturbation. No follow-up outcomes in the split.
    for key,v in [('power',power),('sigma',sigma)]:
        bucket=np.digitize(v,cut[key])
        for i in range(4):groups[f'{key}_q{i+1}']=(n>0)&(bucket==i)
    save('training_cuts.csv',[dict(signal=k,q25=v[0],q50=v[1],q75=v[2],
                                origins=int(train_event.sum())) for k,v in cut.items()])
def get(files,k):
    a=np.stack([z[k][hold] if not args.verify_only and files is new else z[k] for z in files])
    return a.astype('d')
def mean_score(v):
    mask=np.isfinite(Y[:,3:])
    return np.sum(np.where(mask,v[...,3:],0.),axis=-1)/np.maximum(1,mask.sum(1))
def errors(mu):
    assert mu.shape==(NSEED,len(P),8) and np.isfinite(mu).all()
    m=np.concatenate([mu.mean(0,keepdims=True),mu],0)
    return mean_score(np.abs(m-Y)*15)
E={k:errors(get(old,k)) for k in ('base','gru','ehr')}
D={}
def wrong_replay(mu,post,prior,repeats):
    # Preserve prior and path responses. Derange likelihood increments across
    # stays with a nonzero update only. Never use the future outcome mask here.
    active=np.flatnonzero(np.max(np.abs(post-prior),axis=(0,2))>1e-8)
    if not len(active):return errors((mu*prior[...,None]).sum(2))
    p=P[active]
    shift=np.unique(p,return_counts=True)[1].max()
    if 2*shift>len(p):raise ValueError('Need two distinct donor groups')
    rng=np.random.default_rng(181205)
    base=prior.clip(1e-20)
    delta=np.log(post.clip(1e-20))-np.log(base)
    result=0.
    for i in range(repeats):
        ordered=active[np.lexsort((rng.random(len(p)),p))]
        donor=np.roll(ordered,rng.integers(shift,len(p)-shift+1))
        assert np.all(P[ordered]!=P[donor])
        w=post.copy()
        logits=np.log(base[:,ordered])+delta[:,donor]
        a=np.exp(logits-logits.max(-1,keepdims=True))
        w[:,ordered]=a/a.sum(-1,keepdims=True)
        result=result+errors((mu*w[...,None]).sum(2))
    return result/repeats
def diagnose(name,mu,w,prior,d):
    assert mu.shape==d.shape==(NSEED,len(P),4,8)
    for a in (w,prior):
        assert a.shape==(NSEED,len(P),4) and a.min()>=0
        np.testing.assert_allclose(a.sum(2),1,atol=2e-5)
    assert np.isfinite(mu).all() and np.isfinite(d).all()
    def combine(z,q):return (z*q[...,None]).sum(2)
    def update(ll):
        p=prior*np.exp(ll)[None]
        return p/p.sum(2,keepdims=True)
    if name not in ('original','prev'):
        expected=prior if name=='fixed' else update(evidence[name])
        np.testing.assert_allclose(w,expected,atol=2e-5)
    post=combine(mu,w);pre=combine(mu,prior)
    E[name]=errors(post)
    E[name+'_prior']=errors(pre)
    E[name+'_equal']=errors(mu.mean(2))
    if name=='full':E[name+'_wrong_update']=wrong_replay(mu,w,prior,20)
    if name=='full':
        assert np.max(np.abs(w[:,n==0]-prior[:,n==0]))<1.e-5
        for alt in ('coarse','aligned','noise','extended','filtered','rounded'):
            v=get(new,'full_reroute_'+alt)
            assert v.shape==w.shape and np.all(v>=0)
            np.testing.assert_allclose(v.sum(2),1,atol=2e-5)
            np.testing.assert_allclose(v,update(evidence[alt]),atol=2e-5)
            E['swap_'+alt]=errors(combine(mu,v))
    # Oracle only for scoring, an optimistic bound. Each seed and each horizon
    # can choose independent weights with knowledge of the observed outcome.
    lo=mu.min(2).mean(0);hi=mu.max(2).mean(0)
    ceiling=mean_score(np.abs(Y-np.clip(Y,lo,hi))*15)
    assert np.all(ceiling[ok]-E[name][0,ok] < 2e-4)
    E[name+'_oracle']=np.broadcast_to(ceiling,E[name].shape)
    def sd(z):
        m=combine(z,w)
        return np.sqrt(combine((z-m[:,:,None])**2,w).mean(0))*15
    bd=sd(d)
    move=np.abs(post.mean(0)-pre.mean(0))*15
    # Per-event geometric limit. Each seed's mean movement is bounded by
    # (max-min)*TV; include the midpoint term for float32 normalization error.
    tv=np.abs(w-prior).sum(2)*.5
    lower=mu.min(2);upper=mu.max(2);mid=(lower+upper)*.5
    rounding=np.abs(mid*(w-prior).sum(2)[...,None])
    limit=((upper-lower)*tv[...,None]+rounding).mean(0)*15
    assert np.max(move-limit)<1e-7
    shift=mean_score(move)
    assert np.max(abs(E[name+'_prior'][0]-E[name][0])-shift)<1e-7
    D[name]=dict(span=mean_score(hi-lo)*15,within_span=mean_score((Y>=lo)&(Y<=hi)),
        path_sd=mean_score(sd(mu)),tv=tv.mean(0),tv_span_bound=mean_score(limit),
        mean_abs_shift=shift,shift_over_0_1=mean_score(move>.1),shift_over_1=mean_score(move>1),
        plan_sd_30m=bd[:,0],plan_sd_2h=bd[:,3],plan_sd_4h=bd[:,7],
        plan_shift_4h=np.abs((combine(d,w)-combine(d,prior)).mean(0)[:,7])*15,
        plan_abs_4h=np.abs(combine(d,w).mean(0)[:,7])*15,
        effective_paths=np.exp(-(w*np.log(w.clip(1e-20))).sum(2)).mean(0))
diagnose('original',get(old,'path_fact'),get(old,'original'),get(old,'prior'),
         get(old,'path_maintain')-get(old,'path_stop'))
diagnose('prev',*(get(prev,'both_'+k) for k in ('mu','w','prior','contrast')))
if not args.verify_only:
    for name in ('coarse','aligned','noise','fixed','full'):
        diagnose(name,*(get(new,name+'_'+k) for k in ('mu','w','prior','b')))
def summarize(n,inv,v):
    return np.bincount(inv,weights=v)/n
comparisons=[(name,name+'_'+suffix) for name in D for suffix in ('prior','equal','oracle')]
for name in D:
    if name!='original':comparisons.append((name,'original'))
    for ref in ('gru','ehr','base'):
        comparisons.append((name,ref))
if not args.verify_only:
    comparisons.extend(('full',r) for r in ('prev','fixed','coarse','aligned','noise','full_wrong_update'))
    comparisons.extend(('full','swap_'+r) for r in ('coarse','aligned','noise','extended','filtered','rounded'))
    comparisons.extend([('swap_noise','swap_aligned'),('swap_aligned','swap_coarse')])
    comparisons.extend([('aligned','coarse'),('noise','aligned'),('coarse','prev')])
rows=[];diags=[];pair=[];did=[]
for j,(group,mask) in enumerate(groups.items()):
    sel=mask&ok
    ids,inv,c=np.unique(P[sel],return_inverse=True,return_counts=True)
    m=len(ids)
    if m<20:continue
    meta=dict(group=group,stay_groups=m,origins=int(sel.sum()))
    def agg(v):return summarize(c,inv,v[sel])
    means={k:np.stack([agg(v) for v in val]) for k,val in E.items()}
    for model,val in means.items():
        rows.append(dict(**meta,model=model,mae=val[0].mean(),**{f'seed{s}':e.mean() if not model.endswith('_oracle') else '' for s,e in zip(seeds,val[1:])}))
    for model,metrics in D.items():
        m0={k:agg(v).mean() for k,v in metrics.items()}
        benefit=(means[model+'_prior'][0]-means[model][0]).mean()
        movement=m0['mean_abs_shift']
        diags.append(dict(**meta,model=model,**m0,prior_minus_model=benefit,
                          gain_over_shift=benefit/movement if movement>1e-5 else ''))
    if group=='all' and NSEED==3:
        for key,expected in dict(base=8.066656558845564,gru=8.098395468059273,ehr=8.163820963333427,
                                 original=8.061802165001964,prev=8.066009679876348).items():
            np.testing.assert_allclose(means[key][0].mean(),expected,atol=1e-9,rtol=0)
    # One shared, paired resample of stay groups for every within-arm and
    # between-arm error contrast. Fixed trained seeds, no multiplicity correction.
    rng=np.random.default_rng(181206+j)
    extra={} if args.verify_only else {
        f'{model}_minus_{ref}':(means[model]-means[model+'_prior'])-(means[ref]-means[ref+'_prior'])
        for model,ref in [('full','coarse'),('full','prev'),('full','original'),('aligned','coarse'),('noise','aligned'),('full','noise')]}
    vec=[means[a]-means[b] for a,b in comparisons]+list(extra.values())
    fit=np.stack([v[0] for v in vec],1)
    def bootstrap():
        for _ in range(20 if NSEED==3 else 2):
            yield (rng.multinomial(m,np.full(m,1/m),size=250)@fit)/m
    q=np.quantile(np.vstack(list(bootstrap())),[.025,.975],axis=0)
    for i,z in enumerate(vec):
        summary=dict(delta=z[0].mean(),lo=q[0,i],hi=q[1,i])
        if i<len(comparisons):
            a,b=comparisons[i]
            summary.update({f'seed{s}':v.mean() if not b.endswith('_oracle') else '' for s,v in zip(seeds,z[1:])})
            pair.append(dict(**meta,model=a,ref=b,**summary))
        else:
            did.append(dict(**meta,comparison=list(extra)[i-len(comparisons)],**summary))
save('metrics.csv',rows);save('paths.csv',diags);save('paired.csv',pair)
if did:save('replay_delta.csv',did)
if not args.verify_only:
    # Heterogeneity check. Cluster-resample the same stays for both strata.
    # First estimate the difference across all stays represented in each;
    # then repeat restricted to stays that contributed to both quartiles.
    heterogeneity=[]
    ids=np.unique(P[ok]);pt=np.searchsorted(ids,P)
    for signal in ('power','sigma'):
        top=groups[signal+'_q4']&ok
        bottom=groups[signal+'_q1']&ok
        counts=[np.bincount(pt[mask],minlength=len(ids)) for mask in (top,bottom)]
        for shared in (False,True):
            keep=(counts[0]>0)&(counts[1]>0) if shared else (counts[0]+counts[1])>0
            size=int(keep.sum())
            rng=np.random.default_rng(181230)
            arrays=[];columns=[]
            for ref in ('full_prior','fixed','full_wrong_update'):
                per=E['full'][0]-E[ref][0]
                for mask,num in zip((top,bottom),counts):
                    pp=np.bincount(pt[mask],weights=per[mask],minlength=len(ids))/np.maximum(1,num)
                    arrays.extend([pp[keep],(num[keep]>0).astype(float)])
                columns.append(ref)
            matrix=np.stack(arrays,axis=1)
            def difference(z):
                means=z[...,::2]/z[...,1::2]
                return means[...,::2]-means[...,1::2]
            estimate=difference(matrix.sum(0))
            draws=[difference(rng.multinomial(size,np.full(size,1/size),size=250)@matrix)
                   for _ in range(20 if NSEED==3 else 2)]
            bands=np.quantile(np.vstack(draws),[.025,.975],axis=0)
            for j,ref in enumerate(columns):
                heterogeneity.append(dict(signal=signal,only_shared=int(shared),stay_groups=size,
                     q4_stays=int((counts[0][keep]>0).sum()),q1_stays=int((counts[1][keep]>0).sum()),
                     model='full',ref=ref,delta_q4_minus_q1=estimate[j],lo=bands[0,j],hi=bands[1,j]))
    save('heterogeneity.csv',heterogeneity)
for z in rows:
    if z['group']=='all' and z['model'] in ('original','base','gru','ehr','prev','aligned','coarse','noise','fixed','full','full_wrong_update','full_prior','full_equal','full_oracle'):
        print(z['model'],round(z['mae'],8))
print('Paired checks passed. Groups:',len(set(r['group'] for r in rows)),flush=True)
