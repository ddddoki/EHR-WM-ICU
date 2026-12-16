"""Check status discrimination and censoring on independent withdrawal events."""
from resilience import *
from sklearn.metrics import roc_auc_score
runs=[json.loads((D/(k+'.json')).read_bytes())['cells'] for k in ('sensitivity1','sensitivity2')]
out=[]
for a,b in zip(*runs):
    if not all(c['allplans'] and c['mixed'] for c in (a,b)):continue
    ra,rb,cv,k,T=[b[q] for q in ['drug_fast','slow','cv','k','T']]
    P=par(cv);P[:8,:2]=[ra,rb];P[8:,:2]=[rb,ra];P[:,3]*=k/4;P[:,4]*=T/90
    v=sim(P,{0:-1,30:1})[:,:,5::6];F=np.c_[v[:,1],.2*v[:,0]]
    x,h,c=targets(P)
    coarse=phen(x[:,0,5::6])[1]
    n=32768
    r=np.random.default_rng(17200+len(out))
    idx=r.integers(16,size=n)
    p=cpu(((F[idx]+.6*r.normal(size=(n,16)))@F.T-.5*(F**2).sum(1))/.36)
    y=c[idx,0];pr=p@c[:,0]
    true=h[idx,0,2];est=p@h[:,0,2];er=abs(true-est)
    ref=abs(true-h[:,0,2].mean())
    out.append(dict(case=[ra,rb,cv,k,T],rate=y.mean(),coarse_rate=coarse.mean(),
        auc=roc_auc_score(y,pr),brier_vs_prior=metric((y-pr)**2-(y-c[:,0].mean())**2),
        time=metric(er),time_vs_prior=metric(er-ref),time_hit=metric(er[y]),time_censored=metric(er[~y]),
        time_equal_weight=.5*(er[y].mean()+er[~y].mean())))
    print(ra,rb,cv,T,*(round(out[-1][k],4) for k in ['rate','coarse_rate','auc','time_equal_weight']),np.round(out[-1]['time_hit'],2))
assert len(out)==7
(D/'withdrawal.json').write_text(json.dumps(out,indent=1,allow_nan=False))
