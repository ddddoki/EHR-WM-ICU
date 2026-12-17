"""Exploratory diagnostics. Do not feed held-out gate bounds back into the models."""
from pathlib import Path
import os
os.umask(0o077)
import numpy as np
from scipy.optimize import minimize_scalar
from risk.evaluate import evaluate,Paired,interval,write
from features import HOME,OLD,P
data=np.load(OLD/'events.npz')
part=data['part']
Y=data['y'][:,3:].astype(float)*15
pid=data['pid']
train=(part==0)&np.isfinite(Y).any(1)
valid=(part==1)&np.isfinite(Y).any(1)
test=(part==2)&np.isfinite(Y).any(1)&(data['x'][:,-1,8]==0)
assert train.sum()==42898 and valid.sum()==767 and test.sum()==22789
def get(k):
    return np.stack([f[k] for f in fs]).astype(float)
fs=[np.load(P/f'pred{s}.npz') for s in (1203,1204,1205)]
q=get('strength')[0]
qs=np.quantile(q[(part==0)&(q>0)],.75)
gate=get('gate')
m=get('mu')[:,:,:,3:]*15
pre,post,adapt=map(get,['prior','always','adaptive'])
np.testing.assert_allclose(pre+(post-pre)*gate[:,:,None],adapt,atol=1e-7)
np.testing.assert_allclose(pre+(post-pre)*(q*q/(1+q*q))[None,:,None],get('physical'),atol=1e-7)
assert np.all((gate>=0)&(gate<=1)) and (gate[:,q==0]==0).all()
def point(weight):return (m*weight[...,None]).sum(2)
p0,p1,pa=map(point,[pre,post,adapt])
def score(index,mu):return np.nanmean(np.abs(mu-Y[index]),1)
def wgt(index):
    _,i,c=np.unique(pid[index],return_inverse=True,return_counts=True)
    return 1./c[i]/len(c)
# Uniform reliability fitted only on the original selection subset.
def objective(t):
    return score(valid,((1-t)*p0[:,valid]+t*p1[:,valid]).mean(0))@wgt(valid)
t0=min([0.,1.,minimize_scalar(objective,method='bounded',bounds=(0.,1.)).x],key=objective)
results=[]
for group,idx in [('all',test),('active',test&(q>0)),('strong',test&(q>=qs))]:
    p=p0[:,idx].mean(0); d=p1[:,idx].mean(0)-p
    e=score(idx,p); opt=np.minimum(e,score(idx,p+d))
    # For one scalar gate shared by all seeds and horizons, MAE is piecewise linear.
    # Candidate minima are endpoints and the observed per-horizon error zeros.
    exact=opt.copy()
    for j in range(d.shape[1]):
        alpha=np.divide(Y[idx,j]-p[:,j],d[:,j],out=np.zeros(len(p)),where=np.abs(d[:,j])>1e-10)
        a=np.nan_to_num(alpha).clip(0,1)
        exact=np.minimum(exact,score(idx,p+a[:,None]*d))
    # A still more optimistic ceiling allows a different gate per horizon and seed.
    lo,hi=[z(p0[:,idx],p1[:,idx]).mean(0) for z in (np.minimum,np.maximum)]
    best=score(idx,np.clip(Y[idx],lo,hi))
    a=score(idx,pa[:,idx].mean(0))
    assert np.all(best<=exact+1.e-6) and np.all(best<=a+1.e-4)
    res=Paired(pid[idx],3000)
    def row(key,x):
        value,b=res.full(x)
        results.append(dict(group=group,origins=int(idx.sum()),patients=res.n,measure=key,
                            estimate=value,**interval(b)))
    row('q',q[idx]);row('q_ge_one',(q[idx]>=1).astype(float));row('gate',gate[:,idx].mean(0))
    row('prior_mae',e);row('gain_binary_oracle',e-opt);row('gain_scalar_oracle',e-exact)
    row('gain_flexible_oracle',e-best);row('gain_adaptive',e-a)
    row('gain_constant',e-score(idx,p+t0*d));row('constant_gate',np.full(len(p),t0))
    row('adaptive_minus_constant',a-score(idx,p+t0*d))
    # Preserve the magnitude of the mean gate conditional on q via the fixed cap.
    cap=q/(q+np.quantile(q[train&(q>0)],.25))
    row('adaptive_minus_half_cap',a-score(idx,p+.5*cap[idx,None]*d))
    row('adaptive_minus_half',a-score(idx,p+.5*d))
    row('pred_move',np.nanmean(np.where(np.isfinite(Y[idx]),np.abs(p-pa[:,idx].mean(0)),np.nan),1))
write(HOME,'gate_ceiling',results)
print('Ceiling checked',flush=True)

# Separately re-fit one global width multiplier per arm on selection patients only.
var=get('var')[:,:,3:]*225
w=adapt/adapt.sum(-1,keepdims=True)
def distribution(idx,scale,mode):
    return evaluate(Y[idx],m[:,idx],w[:,idx],var[:,idx]*scale**2,mode)[0]
ww=wgt(valid)
out=[];comp={}
boot=Paired(pid[test],2000)
for mode in ['mixture','collapsed']:
    opt=minimize_scalar(lambda s:distribution(valid,s,mode)['crps']@ww,bounds=(.5,1.5),
                        method='bounded',options=dict(xatol=1e-4))
    assert opt.success
    scale=opt.x
    measures=distribution(test,scale,mode)
    comp[mode]={}
    for k in ('crps','cover90','width90','is90'):
        v,b=boot.full(measures[k]);comp[mode][k]=(v,b)
        out.append(dict(arm=mode,dev_scale=scale,metric=k,value=v,**interval(b)))
for k in comp['mixture']:
    v,b=comp['mixture'][k];v2,b2=comp['collapsed'][k]
    out.append(dict(arm='mixture_minus_collapsed',dev_scale='',metric=k,value=v-v2,**interval(b-b2)))
write(HOME,'width_refit',out)
print('Development refit checked',flush=True)
