"""Hindsight-only geometric bound on the benefit of reweighting frozen components."""
from pathlib import Path
import argparse, os, csv
import numpy as np
os.umask(0o077)
args=argparse.ArgumentParser()
for name in ("private","core","out"):
    args.add_argument("--"+name,type=Path,required=True)
a=args.parse_args()
import torch
s=dict(np.load(a.private/'sample.npz'))
seeds=(1203,1204,1205)
rx=[dict(np.load(a.private/f'seed{k}.npz')) for k in seeds]
def take(name):return np.stack([z[name] for z in rx]).astype(float)
def gate(k):
    v=torch.load(a.core/f'f3_s{k}/path.pt',map_location="cpu",weights_only=True)
    return torch.tanh(v["correction"])[:,1].numpy()
y=s["y"][:,3:].astype(float)*15
fact=take("path_fact")[:,:,:,3:]*15
low=fact.min(2).mean(0)
high=fact.max(2).mean(0)
def forecast(name):
    return (take(name)[:,:,:,None]*fact).sum(2).mean(0)
base=forecast('original')
assert ((low-1.e-4<=base)&(base<=high+1.e-4)).all()
delta=(take("path_maintain")-take("path_stop"))[:,:,:,-1]*15
# This relaxes the constraint that weights be the same at all horizons.
# Projecting target onto the reachable interval gives a lower error bound.
minimum=np.maximum(0,np.maximum(low-y,y-high))
mae=np.abs(y-base)
possible=mae-minimum
assert np.nanmin(possible)>-1.e-4
rows=[]
ix=s["idx"]
rng=np.random.default_rng(151221)
for group,ok in (('all',s['sel']), ('eligible',s['sel']&(ix>=0)), ('moved',s['sel']&(ix>=0)&(ix<44)),
                 ('quiet',s['sel']&s['quiet']),('observed2plus',s['sel']&(s['nobs']>=2))):
    pid,inv,count=np.unique(s['p'][ok],return_inverse=True,return_counts=True)
    def by(v):
        q=v[ok]
        if q.ndim==2:q=np.nanmean(q,axis=1)
        return np.bincount(inv,weights=q)/count
    def avg(v):return by(v).mean()
    mass=len(pid)
    boot=rng.multinomial(mass,np.full(mass,1/mass),size=5000)/mass
    v=by(possible)
    ci=np.quantile(boot@v,[.025,.975])
    sub=ok&(s["dose"]>1.e-5)
    ids,i,n=np.unique(s['p'][sub],return_inverse=True,return_counts=True)
    cspan=np.ptp(delta,axis=2).mean(0)
    span=np.bincount(i,weights=cspan[sub])/n
    rows.append(dict(group=group,patients=len(pid),origins=ok.sum(),
                     map_mae=avg(mae),relaxed_floor=avg(minimum),max_gain=v.mean(),lo=ci[0],hi=ci[1],
                     reachable_width=avg(np.where(np.isfinite(y),high-low,np.nan)),
                     dose_positive_patients=len(ids),dose_positive_n=sub.sum(),contrast_width4=span.mean(),
                     prior_to_replay_tv=avg(np.abs(take('original')-take('prior')).sum(2).mean(0)/2),
                     event_prior_to_event_tv=avg(np.abs(take('event')-take('event_prior')).sum(2).mean(0)/2),
                     event_prior_to_event_map_shift=avg(np.abs(forecast('event')-forecast('event_prior')))))
with open(a.out/'headroom.csv','w',encoding='utf8',newline='') as out:
    w=csv.DictWriter(out,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
with open(a.out/'fixed_gates.csv','w',encoding='utf8',newline='') as out:
    w=csv.writer(out)
    w.writerow(['seed','direct','min10','min45','min90'])
    for k in seeds:w.writerow([k,*gate(k)])
