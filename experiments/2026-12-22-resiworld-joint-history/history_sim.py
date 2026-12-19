"""Stress-test the schedule branch on archived simulator draws and original models."""
import sys,os
from pathlib import Path
J=Path(__file__).resolve().parent
sys.path.insert(0,str(J.parent/'resiworld_review_ab_20261220'))
from bdata import *
from dynamics import fit
from collections import defaultdict
old=J.parent/'resiworld_persistence_p0_20261221/private'
def bypt(pid,loss):
    u,i,n=np.unique(pid,return_inverse=True,return_counts=True)
    return np.bincount(i,weights=loss.mean(1))/n
def main():
    testgpu()
    src=panel()
    output=[]
    for reg in ['stable','independent','drift','ood','clean']:
        X,x,u,tick,prefix,b,h,rate=synth(src,reg,661931)
        past=[np.load(old/f'sim_{reg}_{s}.npz') for s in [1203,1204,1205]]
        pid=past[0]['patient'];truth0=past[0]['truth']
        np.testing.assert_array_equal(pid,src[5]);np.testing.assert_allclose(arr(b),truth0,atol=.0005,rtol=.0001)
        d=fit(x,u,tick,prefix)
        preds={k:arr(pair(d[k])) for k in ['single','dual','four','lin','lin45']}
        # Check propagated differences at a finer integration step.
        z=fit(x[:256],u[:256],tick[:256],prefix[:256],dt=2)
        check=float((z['four']-d['four'][:256]).abs().mean())
        assert check<.1
        preds.update({k:np.mean([v[k] for v in past if k in v.files],0) for k in ['rw','gru','ehr','bank','k2','k13','no_history_fit']})
        sd=arr((d['sd'][:,[0,0,1]]+d['sd'][:,[1,2,2]]).mean((1,2)))
        np.savez_compressed(J/'private'/f'sim_{reg}.npz',**preds,truth=truth0,pid=pid,sd=sd)
        row={k:float(bypt(pid,abs(v-truth0)).mean()) for k,v in preds.items()}
        output.append(dict(regime=reg,step_check=check,**row));print(reg,row,'step_check',check,flush=True)
    with (J/'results/history_sim.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(output[0]));w.writeheader();w.writerows(output)
if __name__=='__main__':main()
