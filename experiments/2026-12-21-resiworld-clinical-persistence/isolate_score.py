"""Separate changing the drive from changing replay on identical trajectories."""
from aggregate import *
def main():
 for site in ('mimic','eicu'):
    a=[np.load(P/f'check_{site}_hold_{s}.npz') for s in seeds]
    np.savez_compressed(P/f'control_{site}.npz',**{k:np.mean([r[k] for r in a],0) for k in a[0].files})
 rows=[];pool={}
 for reg in ['stable','independent','drift','ood','clean']:
    a=[np.load(P/f'check_{reg}_{s}.npz') for s in seeds]
    z=[np.load(P/f'sim_{reg}_{s}.npz') for s in seeds]
    t=z[0]['truth'];p=z[0]['patient']
    if not pool:p0=p.copy()
    np.testing.assert_array_equal(p,p0)
    preds={k:np.mean([r[k] for r in a],0,dtype=float) for k in a[0].files}
    for k,key in [('rw','rw'),('raw','0123_auto'),('raw_replay','0123_replay'),('raw_prior','0123_prior')]:
        preds[k]=np.mean([r[key] for r in z],0,dtype=float)
    assert abs(preds['rw']-preds['frozen_replay']).mean()<.00001
    pool[reg]={k:grouped(p,abs(y-t).mean(1)) for k,y in preds.items()}
 n=len(pool['stable']['rw'])
 w=np.random.default_rng(9821).multinomial(n,np.full(n,1/n),size=5000).astype(float)/n
 pool['four-regime mean']={k:np.mean([v[k] for r,v in pool.items() if r!='clean'],0) for k in pool['stable']}
 pool['interaction']={k:pool['stable'][k]-pool['independent'][k] for k in pool['stable']}
 for reg,v in pool.items():
    for model,refs in [('frozen_auto',['frozen_replay','frozen_prior','frozen_half','frozen_shuffle','rw']),('auto',['prior','replay','half','shuffle','raw','rw','frozen_auto']),('replay',['rw','raw_replay']),('prior',['raw_prior'])]:
        for ref in refs:
            d=v[ref]-v[model]
            lo,hi=np.quantile(w@d,[.025,.975])
            rows.append(dict(regime=reg,model=model,ref=ref,mae=v[model].mean(),base=v[ref].mean(),gain=d.mean(),lo=lo,hi=hi))
 save('control_sim',rows)
if __name__=='__main__':main()
