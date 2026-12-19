"""Paired MAE scoring for aligned in-memory arrays, with no file access.
Use standardized MAP arrays (one unit = 15 mmHg) with NaNs at missing
targets. Supply predictions averaged over seeds, ResiWorld first.
Pass subject groups in pid and hospitals in site for external evaluation.
"""
import numpy as np
DRAWS=5000

def boot(points, groups, seed):
    """Shared draws. In eICU resample sites, keeping every patient at each site."""
    _, group, count = np.unique(groups, return_inverse=True, return_counts=True)
    m = len(count)
    block = np.column_stack([np.bincount(group, weights=x) for x in points.T])
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(DRAWS // 250):
        w = rng.multinomial(m, np.full(m, 1/m), size=250)
        draws.append((w @ block) / (w @ count)[:, None])
    return np.vstack(draws)


def evaluate(name,pid,site,y,pred,expected):
    # Same target mask per event and patient weighting as paired_native.evaluate.
    ok=np.isfinite(y)
    ids,first,inv,n=np.unique(pid,return_index=True,return_inverse=True,return_counts=True)
    assert ok.any(1).all()
    groups=ids if site is None else site[first]
    if site is not None:np.testing.assert_array_equal(groups[inv],site)
    counts=len(pid),len(ids),int(ok.sum()),len(np.unique(groups))
    assert counts==expected,(counts,expected)
    losses=[]
    for label,z in pred.items():
        assert z.shape==ok.shape and np.isfinite(z[ok]).all(),label
        v=np.where(ok,np.abs(z-y)*15.,0.).sum(-1)/ok.sum(1)
        losses.append(np.bincount(inv,weights=v)/n)
    matrix=np.column_stack(losses)
    assert list(pred)[0]=='ResiWorld'
    samples=boot(matrix,groups,181206 if name=="mimic_late" else (20261218 if site is None else 181223))
    point=matrix.mean(0)
    rows=[]
    for j,model in enumerate(pred):
        low,high=np.quantile(samples[:,j],[.025,.975])
        dlo,dhi=np.quantile(samples[:,j]-samples[:,0],[.025,.975])
        rows.append(dict(endpoint=name,model=model,events=counts[0],patients=counts[1],
             observed_slots=counts[2],cluster='patient' if site is None else 'hospital',
             clusters=counts[3],draws=DRAWS,mae=float(point[j]),lo95=low,hi95=high,
             gain_mmHg=point[j]-point[0],gain_lo95=dlo,gain_hi95=dhi))
        print(name,model,counts,'MAE %.6f, gain %.6f [%.6f,%.6f]'%(point[j],point[j]-point[0],dlo,dhi),flush=True)
    return rows
