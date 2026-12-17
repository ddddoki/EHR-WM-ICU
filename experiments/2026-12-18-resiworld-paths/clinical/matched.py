"""Retrospective check of incremental information carried by disagreement.
All rankings are label-free. Retaining half the patients is not an online clinical policy.
"""
import os,argparse,csv
from pathlib import Path
import numpy as np
os.umask(0o077)
ap=argparse.ArgumentParser()
for k in ('private','frozen','output'):ap.add_argument('--'+k,type=Path,required=True)
ap.add_argument('--nseed',type=int,default=3)
args=ap.parse_args()
H=args.private
F=args.frozen
s=dict(np.load(F/'sample.npz'))
seeds=[1203,1204,1205][:args.nseed]
with np.load(H/'events.npz') as a:
    test=a['part']==2
    x,u=a['x'][test],a['a'][test,:,0]
    np.testing.assert_array_equal(a['pid'][test],s['p'])
old=[dict(np.load(F/f'seed{k}.npz')) for k in seeds]
new=[dict(np.load(H/f'paths{k}.npz')) for k in seeds]
def col(pool,k):return np.stack([v[k] for v in pool]).astype(float)
def path(pool,k):
    return col(pool,k)
def mean(mu,w):return (mu*w[:,:,:,None]).sum(2)
def spread(mu,w):
    return (((mu-mean(mu,w)[:,:,None])**2*w[:,:,:,None]).sum(2).mean(0))**.5
m=col(new,'both_mu')
w=col(new,'both_w')
d=col(new,'both_contrast')
prior=col(new,'both_prior')
eq=np.full_like(w,.25)
old_mu=col(old,'path_fact')
old_w=col(old,'original')
old_delta=col(old,'path_maintain')-col(old,'path_stop')
measure=dict(original=spread(old_mu,old_w),off=spread(col(new,'off_mu'),col(new,'off_w')),
             both=spread(m,w),prior=spread(m,prior),uniform=spread(m,eq),seed=mean(m,w).std(0))
score={k:v[:,3:].mean(1) for k,v in measure.items()}
score.update(past_std=x[:,-12:,0].std(1),dose=np.abs(u-x[:,-1:,1]).mean(1))
contrasts=dict(original_Bdelta=spread(old_delta,old_w)[:,-1],both_Bdelta=spread(d,w)[:,-1],
               Bdelta_without_replay=spread(d,prior)[:,-1],Bdelta_uniform=spread(d,eq)[:,-1])
rows=[]
def agg(v):return np.bincount(inv,weights=v[mask])/n
def rank(v):return np.lexsort((tie,v)).argsort()
def designated(z):
    keep=np.zeros(len(z),bool)
    for v in np.unique(strata):
        members=np.where(strata==v)[0]
        keep[members[np.argsort(rank(z)[members])[:len(members)//2]]]=True
    return keep
for group,mask in [('all',s['sel']),('pre_ne',s['sel']&(s['dose']>0))]:
    pid,inv,n=np.unique(s['p'][mask],return_inverse=True,return_counts=True)
    ep=np.abs((mean(m,w).mean(0)-s['y'])[:,3:])*15
    e=agg(np.nansum(ep,axis=1)/np.maximum(np.isfinite(ep).sum(1),1))
    tie=np.random.default_rng(27).random(len(pid))
    z={k:agg(v) for k,v in score.items()}
    if group=='pre_ne':z.update({k:agg(v) for k,v in contrasts.items()})
    boot=np.random.default_rng(145).multinomial(len(pid),np.full(len(pid),1/len(pid)),
            size=5000 if len(seeds)==3 else 200).astype(float)
    def quintile(v):return np.searchsorted(np.quantile(v,[.2,.4,.6,.8]),v,side='left')
    for bins in [1,5,25]:
        strata=np.zeros(len(pid),int)
        if bins>=5:strata+=quintile(z['past_std'])
        if bins==25:strata+=5*quintile(z['dose'])
        members=np.unique(strata)
        use={k:designated(v) for k,v in z.items()}
        # Same number selected per stratum, accounting for odd sizes.
        wt=np.zeros(len(pid))
        km=use['both']
        for v in members:wt[strata==v]=km[strata==v].mean()
        use['random']=wt
        names=list(use)
        mat=np.column_stack([use[k] for k in names]).astype(float)
        value=e@mat/mat.sum(0)
        bs=boot@(mat*e[:,None])/np.maximum(boot@mat,1.e-9)
        for j,k in enumerate(names[:-1]):
            ci=np.quantile(bs[:,j]-bs[:,-1],[.025,.975])
            q=names.index('both')
            cd=np.quantile(bs[:,q]-bs[:,j],[.025,.975])
            rows.append(dict(group=group,target='both',strata=bins,observed_strata=len(members),patients=len(pid),
                retained=int(km.sum()),scorer=k,mae=value[j],random=value[-1],delta=value[j]-value[-1],
                lo=ci[0],hi=ci[1],both_minus_scorer=value[q]-value[j],paired_lo=cd[0],paired_hi=cd[1],
                changed_patients=int((use[k]!=km).sum())))
args.output.mkdir(exist_ok=True,parents=True)
with (args.output/'matched.csv').open('w',newline='',encoding='utf8') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
