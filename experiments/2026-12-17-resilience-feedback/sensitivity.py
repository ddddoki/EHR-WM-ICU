"""Post hoc robustness panel. Change physics, never thresholds. Fixed one 30-minute pulse."""
from resilience import *
from scipy.special import expit
pairs=[(5,30),(10,30),(10,45),(15,30),(10,60),(15,60),(15,90),(30,60)]
def robustness(n,seed,file):
    rng=np.random.default_rng(seed)
    idx=rng.integers(16,size=n)
    eps=rng.normal(size=(n,16))
    run=executor(n)
    out=[]
    for ra,rb in pairs:
        L=[];keys=[]
        for cv,k,T in itertools.product([.05,.15],[2,4,6],[45,90,135]):
            P=par(cv)
            P[:8,:2]=[ra,rb];P[8:,:2]=[rb,ra]
            P[:,3]*=k/4;P[:,4]*=T/90
            L.append(P);keys.append((cv,k,T))
        q=np.concatenate(L)
        x,h,c=targets(q)
        v=sim(q,{0:-1,30:1})[:,:,5::6]
        for j,(cv,k,T) in enumerate(keys):
            s=slice(j*16,j*16+16)
            F=np.c_[v[s,1],.2*v[s,0]]
            p=run(((F[idx]+.6*eps)@F.T-.5*(F*F).sum(1))/.36)
            d=assess(p,idx,x[s],h[s],c[s],q[s])
            d['II']=region(d)
            d['allplans']=bool(d['II'] and all(acceptable(u) for u in d['plans']))
            d['mixed']=bool(.1<d['plans'][0]['hit']<.9)
            d.update(drug_fast=ra,slow=rb,cv=cv,k=k,T=T)
            out.append(d)
        print(file,ra,rb,len(out),flush=True)
    (D/file).write_text(json.dumps(dict(n=n,seed=seed,cells=out),allow_nan=False))
if __name__=='__main__':
    robustness(8192,17123,'sensitivity1.json')
    robustness(16384,17124,'sensitivity2.json')
