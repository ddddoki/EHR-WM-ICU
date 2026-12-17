"""Exploratory frozen-checkpoint test. Increasing likelihood influence is not retraining."""
import json,csv,os
import numpy as np
from evidence import P,H,OLD
def write(name,rows):
    with open(H/(name+'.csv'),'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
e=np.load(OLD/'events.npz'); z=np.load(P/'evidence.npz')
prev=next(H.parent.glob('resiworld_replay_clinical_*/PRIVATE')) if not os.environ.get('FROZEN') else os.environ['FROZEN']
from pathlib import Path
base=np.load(Path(prev)/'sample.npz')
test=e['part']==2;ii=np.flatnonzero(test)[base['sel']];tr=e['part']==0
y=e['y'][ii,3:].astype(float)
p=e['pid'][ii]
assert np.all(np.isfinite(y).any(1))
assert np.array_equal(base['p'],e['pid'][test]) and np.allclose(base['y'],e['y'][test],equal_nan=True)
seeds=[1203,1204,1205]
data=[np.load(P/f'pred{s}.npz') for s in seeds]
def read(k):return np.array([r['full_'+k][ii] for r in data],float)
prior=np.log(read('prior').clip(1e-10))
mu=read('mu')[:,:,:,3:]
ll=z['full'][ii]
gain=json.loads((H/'evidence_summary.json').read_text())['log_dose_gain']
n=z['n'][ii];power=z['power'][ii]*abs(gain)
q=np.quantile(z['power'][tr&(z['n']>0)],.75)*abs(gain)
groups={'all':n>=0,'active':n>0,'two':n>=2,'large':z['amp'][ii]>=.5,'strong':power>=q,'none':n==0}
summary=[]
for k,v in groups.items():
    a=power[v]
    summary.append(dict(group=k,n=int(v.sum()),patients=len(np.unique(p[v])),sigma_median=np.median(z['sigma'][ii][v]),gap_noise_l2_median=np.median(a),
                        gap_noise_p90=np.quantile(a,.9),gap_noise_p95=np.quantile(a,.95),gap_noise_ge_1=(a>=1).mean(),
                        minute_active=(np.ptp(z['aligned'][ii][v],1)>0).sum(),coarse_active=(np.ptp(z['coarse'][ii][v],1)>0).sum()))
write('information',summary)
def calc(a):
    logits=prior+ll[None]*a
    w=np.exp(logits-logits.max(2,keepdims=True));w/=w.sum(2,keepdims=True)
    if a==1:np.testing.assert_allclose(w,read('w'),atol=1e-6)
    yhat=(mu*w[:,:,:,None]).sum(2).mean(0)
    return np.nanmean(np.abs(yhat-y),1)*15,yhat,w
rows=[];err0,y0,w0=calc(0)
for a in [-1,0,.5,1,2,4,8,16]:
    err,yhat,w=calc(a)
    shift=np.nanmean(np.where(np.isfinite(y),np.abs(yhat-y0),np.nan),1)*15
    tv=abs(w-w0).sum(2).mean(0)/2
    assert (abs(err-err0)<=shift+1e-8).all()
    for name,mask in groups.items():
        _,ix,r=np.unique(p[mask],return_inverse=True,return_counts=True)
        def agg(x):return np.bincount(ix,weights=x[mask])/r
        diff=agg(err-err0);delta=diff.mean();ci=1.96*diff.std(ddof=1)/np.sqrt(len(r))
        rows.append(dict(group=name,multiplier=a,mae=agg(err).mean(),vs_prior=delta,lo=delta-ci,hi=delta+ci,shift=agg(shift).mean(),tv=agg(tv).mean()))
        if name=='all': print(a,*[round(x,7) for x in [agg(err).mean(),delta,delta-ci,delta+ci,agg(shift).mean()]])
write('likelihood',rows)
curves=[]
for s in seeds:
    for k,v in json.loads((P/f'fit{s}.json').read_text())['arms'].items():
        for j,l in enumerate(v['curve']):
            curves.append(dict(seed=s,arm=k,epoch=j+1,selected=int(j+1==v['epoch']),dev_mae=l))
write('learning',curves)
