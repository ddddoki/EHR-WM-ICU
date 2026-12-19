"""Paired subgroup interactions; cluster bootstrap keeps overlapping patient sets."""
from support import *
def interact(z,k1,k2,x,r):
 ids,idx=np.unique(z['cluster'][k1|k2],return_inverse=True)
 def pieces(k):
    w=wt(z['pid'][k])
    j=np.searchsorted(ids,z['cluster'][k])
    return np.bincount(j,weights=w*x[k],minlength=len(ids)),np.bincount(j,weights=w,minlength=len(ids))
 x1,n1=pieces(k1);x2,n2=pieces(k2)
 def score(a,w,b,v):
    return a/np.maximum(w,1.e-9)-b/np.maximum(v,1.e-9)
 d=score(x1.sum(),n1.sum(),x2.sum(),n2.sum())
 n=len(ids);rng=np.random.default_rng(6320)
 boot=[]
 for _ in range(20):
    a=rng.multinomial(n,np.ones(n)/n,size=250)
    w=a@n1;v=a@n2
    boot.extend(score(a@x1,w,a@x2,v)[(w>0)&(v>0)])
 return dict(group=r,n1=k1.sum(),n2=k2.sum(),interaction=d,lo=np.quantile(boot,.025),hi=np.quantile(boot,.975))
def run():
 rows=[];rates=[];cal=[]
 for site in ['reserved','eicu']:
    z=dataset(site);e=z['eligible'];a=z['a'];c=z['co'];r=old(site)
    m=e&(c[:,0]==1)
    same=np.isclose(a[:,2:,1],a[:,1:2,1],atol=1e-5,rtol=1e-5).all(1)
    high=np.load(P/f'{site}_support.npz')['high']
    changes=(c[:,-1]>0)&(c[:,-1]<4)
    for nm,f in [('all',m&same),('known',m&same&(c[:,2]==0))]:
        x=changes.astype(float)
        mean=agg(z,f,x)
        _,lo,hi=delta(z,f,x,x*0)
        rates.append(dict(site=site,group=nm,events=f.sum(),changed=(f&changes).sum(),patients=len(np.unique(z['pid'][f])),event_rate=x[f].mean(),patient_rate=mean,lo=lo,hi=hi))
    E={k:err(z,r[k]) for k in ['rw','gru','ehr','level']}
    if (P/'mimic_hold_score.npz').exists() and (P/'eicu_hold_score.npz').exists():
        nm='mimic' if site=='reserved' else site
        from score import getpack
        d=getpack(site,'hold',False)
        for k in ['A','simple']:E[k]=err(z,d[k][-len(e):])
    for name,k1,k2 in [('combo-mono',m,e&~m),('high-low',e&high,e&~high),('hidden-visibleStable',m&same&changes,m&same&~changes)]:
        for model in ['rw']+(['A'] if 'A' in E else []):
            for ref in ['gru','ehr','level']+(['simple','rw'] if model=='A' else []):
                rows.append(dict(site=site,ref=ref,model=model,**interact(z,k1,k2,E[ref]-E[model],name)))
 save('interaction',rows);save('hidden',rates)
if __name__=='__main__':run()
