"""Exploratory interaction on the retained and rejected sets. Preserve original weights."""
from clinical_score import *
def main():
    rows=[]
    for site,part in [('reserved',slice(0,8956)),('eicu',slice(8956,None))]:
        z=dataset(site);m=z['mask'];r=old(site);q=r['total50'][m]
        y=z['y'][m]*15
        pred=[np.load(P/f'out_{seed}.npz') for seed in (1203,1204,1205)]
        errors={k:np.nanmean(abs(np.mean([v[k][part] for v in pred],0)-y),1) for k in ['H','rw','C','J']}
        w=wt(z['pid'][m]);ids,g=np.unique(z['cluster'][m],return_inverse=True);n=len(ids)
        def blocks(sel,d):return np.bincount(g,weights=sel*w*d,minlength=n)
        for model,ref in [('H','rw'),('H','C'),('C','rw'),('J','rw')]:
            y0=errors[ref]-errors[model]
            a=blocks(q,y0);b=blocks(q,1.);c=blocks(~q,y0);d=blocks(~q,1.)
            u=a.sum()/b.sum();v=c.sum()/d.sum();boot=[]
            rng=np.random.default_rng(1516)
            for _ in range(10):
                M=rng.multinomial(n,np.full(n,1/n),size=500).astype(float)
                boot.extend(M@c/(M@d)-M@a/(M@b))
            lo,hi=np.quantile(boot,[.025,.975])
            rows.append(dict(site=site,model=model,ref=ref,accepted=u,rejected=v,interaction=v-u,lo=lo,hi=hi))
    save('selection_check',rows)
if __name__=='__main__':main()
