"""Exploratory, test-only attribution of the observed path-disagreement result.
Keep each mean predictor fixed; switch only the ranking score. Do not tune on these data.
"""
from pathlib import Path
import sys
import numpy as np
from eval_risk import SEEDS,save_csv,strata,pair,select
src,dst=map(Path,sys.argv[1:3])
files=[np.load(src/f'pred{s}.npz') for s in SEEDS]
def read(k):return np.array([q['test_'+k] for q in files],float)
Y=strata(pair(files[0]['test_truth'].astype(float)))
N=Y.shape[1]
rules={}
preds={}
priors=np.load(src/'priors.npz',allow_pickle=False)
diag=[]
for name in ['aligned','replay']:
    preds[name]=np.abs(strata(pair(read(name).mean(0)))-Y)
    d=pair(read(name+'_path'))
    alpha=read(name+'_w')
    alpha/=alpha.sum(3,keepdims=True)
    prior=np.array([priors[f'{name}{s}'] for s in SEEDS],float)
    prior/=prior.sum(3,keepdims=True)
    p0=strata((prior[...,None,None]*d).sum(3).mean(0))
    diff=(preds[name]-abs(p0-Y)).reshape(16,24,N).mean(1)
    se=1.96*np.sqrt(diff.var(1,ddof=1).sum()/N)/16
    diag.append(dict(model=name,prior_mae=abs(p0-Y).mean(),model_mae=preds[name].mean(),
                     mean_tv=np.abs(prior-alpha).sum(3).mean()/2,delta=diff.mean(),lo=diff.mean()-se,hi=diff.mean()+se))
    for spec,w in [('personal',alpha),('equal',np.full_like(alpha,.25)),
                   ('prior',prior),
                   ('mean',alpha.mean(2,keepdims=True)),('permuted',np.roll(alpha,1,axis=2))]:
        wt=w[...,None,None]
        v=(wt*(d-(wt*d).sum(3,keepdims=True))**2).sum(3).mean(0)
        rules[name+'_'+spec]=strata(v)
ties=np.random.default_rng(21721).random(Y.shape)
ranks={k:np.lexsort((ties,v),axis=1) for k,v in rules.items()}
ranks['random']=None
rows=[]
for cov in (50,80):
    for name,loss in preds.items():
        scores={k:select(loss,r,round(cov*N/100))[2] for k,r in ranks.items()}
        for group,ix in [('all',slice(None)),('linear',slice(0,8)),('feedback',slice(8,None))]:
            ref=scores[name+'_personal'][ix]
            for k,v in scores.items():
                d=ref-v[ix]
                m=d.mean();e=1.96*np.sqrt(d.var(1,ddof=1).sum()/N)/len(d)
                rows.append(dict(fixed_predictor=name,ranking=k,group=group,coverage_pct=cov,
                                 mae=v[ix].mean(),own_personal_minus_row=m,lo=m-e,hi=m+e))
save_csv(dst,'component_check',rows)
save_csv(dst,'prior_check',diag)
for r in rows:
    if r['coverage_pct']==50 and r['group']=='all':
        print(r['fixed_predictor'],r['ranking'],*[round(r[k],7) for k in ('mae','own_personal_minus_row','lo','hi')])
