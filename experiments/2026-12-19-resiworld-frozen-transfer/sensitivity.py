"""Diagnostic controls, independent of the headline selector comparison."""
import numpy as np
import sys, csv
from pathlib import Path
D=Path(__file__).resolve().parent;P=D/'private';O=D/'results'
def widths():
    from infer import G,A,L,t,T,arr,freeze,GRU,state,tr,m
    with t.inference_mode():
        x=np.load(L/'private/history34.npy',mmap_mode='r')[-23060:]
        a=T(np.load(A/'events.npz')['a'][-23060:])
        items=[]
        for seed in m.SEEDS:
            net=freeze(GRU(),state(G/f'GRU_{seed}.pt'))
            pred=t.cat([net(T(x[i].copy()),a[i]) for i in tr.slices(len(x),512)])
            truth=np.load(L/'private'/f'base{seed}.npz')['gru'][-23060:]
            delta=abs(truth-arr(pred[:,:,1]))*15
            assert delta.mean()<.002 and delta.max()<.10
            items.append(abs(arr(pred[:,3:,2]-pred[:,3:,0]))*15)
        v=np.mean(items,0)
        z=np.load(P/'mimic_frozen.npz')
        np.testing.assert_allclose(v[z['idx']],z['qwidth'],atol=1.e-3,rtol=1.e-4)
        np.save(P/'gru_width.npy',v)
def stress():
    from contrast import NAMES,interval,save
    import json
    from infer import B
    gain=json.loads((B/'evidence_summary.json').read_text())['log_dose_gain']
    r=[]
    for name in NAMES:
        z=np.load(P/f'{name}.npz')
        y=z['target'].astype(float)
        u=z['rate'].astype(float)
        _,pt,c=np.unique(z['pid'],return_inverse=True,return_counts=True)
        def avg(e):return np.bincount(pt,weights=e.mean((1,2))/c[pt])
        a=np.array([[1.]*6,[2/3,2/3,1/3,1/3,0,0],[0.]*6])
        q=np.log1p((u[:,None,None]*a).clip(0,15))
        du=np.diff(q,axis=2,prepend=0.)
        lag=30*np.maximum(0,np.arange(2,7)[:,None]-np.arange(6))
        # The clinical historical replay kernel, fixed. Its gain is also in the simulator.
        h=np.array([0.,10.,45.,90.])[:,None,None]
        w=(1-(30*np.exp(-lag/30)-h*np.exp(-lag/h.clip(.01)))/(30-h)).mean(0)
        v=gain*(du@w.T)
        pred=v[:,[0,0,1]]-v[:,[1,2,2]]
        ref=avg(abs(pred-y))
        for k in ['rw_online','rw','same_no_path','gru_adapt','ehr_adapt','zero']:
            zz=z[k].mean(0) if k!='zero' else np.zeros_like(pred)
            mae=avg(abs(zz-y))
            diff,l,h=interval(ref-mae)
            r.append(dict(scenario=name,model=k,mae=mae.mean(),population_mae=ref.mean(),
                 pop_minus_model=diff,lo95=l,hi95=h,mean_abs_prediction=avg(abs(zz)).mean(),
                 mean_abs_target=avg(abs(y)).mean(),sign_agreement=avg(.5+.5*np.sign(zz)*np.sign(y)).mean()))
        print(name,'population and rw',ref.mean(),r[-6]['mae'],flush=True)
    save('population_check',r)
if __name__=='__main__':
    stress()
    widths()
