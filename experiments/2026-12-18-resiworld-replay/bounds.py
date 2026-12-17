"""Post hoc paired diagnostic only. Hindsight bounds are not usable forecasts."""
from pathlib import Path
import sys, csv
import numpy as np
from scenarios import DESIGN
src=Path(sys.argv[1]);dst=Path(sys.argv[2])
F=[np.load(src/f'pred{s}.npz',allow_pickle=False) for s in (1203,1204,1205)]
def read(name):return np.array([f['test_'+name] for f in F],float)
def delta(u):return u[...,[0,0,1],:]-u[...,[1,2,2],:]
Y=delta(read('truth')[0])
gru=abs(delta(read('gru').mean(0))-Y)
def ci(x):
    p=x.mean(axis=(2,3))
    mu=p.mean();half=1.96*np.sqrt(p.var(axis=1,ddof=1).sum()/p.shape[1])/len(p)
    return [mu,mu-half,mu+half]
rows=[]
for mod in ['replay','aligned']:
    d=delta(read(mod+'_path'))
    l=d.min(axis=3).mean(0);h=d.max(axis=3).mean(0)
    pred=delta(read(mod).mean(0))
    assert (l-1.e-5<=pred).all() and (pred<=h+1.e-5).all()
    err=abs(pred-Y);best=np.maximum(0,np.maximum(l-Y,Y-h))
    gap=err-best
    assert gap.min()>-1.e-5
    # Relaxing constraints on shared path weights across plans and time can only reduce MAE.
    for name,idx in [('all',np.arange(16)),('feedback',np.arange(8,16)),('linear',np.arange(8))]+[(f'cell{j}',[j]) for j in range(16)]:
        gain,a,b=ci(gap[idx]);v,c,e=ci(best[idx]-gru[idx])
        rows.append(dict(model=mod,group=name,mae=err[idx].mean(),relaxed_lower_bound=best[idx].mean(),max_gain=gain,lo=a,hi=b,gru=gru[idx].mean(),bound_minus_gru=v,diff_lo=c,diff_hi=e,reachable_width=(h-l)[idx].mean(),target_inside_fraction=((l[idx]<=Y[idx])&(h[idx]>=Y[idx])).mean()))
with (dst/'bounds.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
