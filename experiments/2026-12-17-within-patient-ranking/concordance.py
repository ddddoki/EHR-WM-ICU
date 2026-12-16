"""Patient-weighted within-person ordering including tied forecasts."""
import numpy as np
def compare(p,y,pairs,scores,rep=5000):
    i,j=pairs.T
    assert np.all(p[i]==p[j]) and np.all(y[i]>y[j])
    pts,index,n=np.unique(p[i],return_inverse=True,return_counts=True)
    count=len(n)
    ids=np.random.default_rng(17121).integers(count,size=(rep,count))
    def summary(x):
        return [x.mean(),*np.quantile(x[ids].mean(1),[.025,.975])]
    def model(q):
        return np.bincount(index,weights=(q[i]>q[j])+.5*(q[i]==q[j]))/n
    values={k:model(q) for k,q in scores.items()}
    return dict(patients=count,pairs=len(i),events=len(np.unique(pairs)),models={k:summary(v) for k,v in values.items()},
        rank_vs={k:summary(values['Rank']-v) for k,v in values.items()},
        logrank_vs_log=summary(values['LogRank']-values['Margin']),
        changes={k:[int((values['Rank']>values[k]).sum()),int((values['Rank']==values[k]).sum()),int((values['Rank']<values[k]).sum())] for k in ['Unranked','Original75','Margin']},
        per_seed_rank_vs_plain={str(s):summary(values['Rank'+str(s)]-values['Plain'+str(s)]) for s in [1203,1204,1205]})
