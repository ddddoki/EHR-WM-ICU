"""Post hoc matched gain-CV intervention in the original 30-state simulator."""
from information import H,write,linear,posterior,interval
import csv,numpy as np
from resilience import plans
with open(H/'cells.csv') as f: contexts=sorted(set((int(q['n']),int(q['dt']),float(q['sd']),float(q['proxy'])) for q in csv.DictReader(f)))
P=linear();s=P[:,0]+P[:,1];z=P[:,2];m=P[:,0]>P[:,1]
def make(u,dt,cv):
    t=np.arange(dt,241,dt)[None,:];a,b=P[:,0,None],P[:,1,None];v=d=0.
    for j,w in u.items():
        e=np.maximum(t-j,0);v=v+w*(1-(a*np.exp(-e/a)-b*np.exp(-e/b))/(a-b))
        d=d+w*(1-np.exp(-e/a))
    return v*(1+cv*(z-1)/.15)[:,None],d
rows=[]
for case,(n,dt,sd,amp) in enumerate(contexts):
    for seed in (47100,48100):
        N=16384;rng=np.random.default_rng(seed+case)
        idx=rng.integers(len(P),size=N)
        esp=rng.normal(size=(n,N,2*(240//dt)))
        for cv in (.05,.15,.35):
            y=np.stack([make(u,30,cv)[0] for u in plans],1);c=y-y[:,[1,2,0]]
            ll=0
            for j in range(n):
                x,d=make({0:1,30*(j+1):-1},dt,cv)
                mu=np.c_[x,amp*d]
                ll+=((mu[idx]+sd*esp[j])@mu.T-.5*np.sum(mu**2,1))/sd**2
            for label,key in [('history',None),('assignment',m),('gain',z),('unordered_times',s),('gain_and_times',z[:,None]+s[:,None])]:
                mask=False if key is None else np.ravel(key)[idx,None]!=np.ravel(key)[None,:]
                q=posterior(ll-1e10*mask)
                a=dict(context=case,history=n,dt=dt,sd=sd,amp=amp,seed=seed+case,N=N,cv=cv,known=label)
                for name,r in [('trajectory',y),('contrast',c)]:
                    M=r.reshape(len(r),-1)
                    error=((q@M-M[idx])**2).mean(1);base=(M[idx]**2).mean(1)
                    ratio=np.sqrt(error.mean()/base.mean());a[name]=ratio
                    a[name+'_abs']=np.sqrt(error.mean())
                    if ratio>1e-10:
                        a[name+'_lo'],a[name+'_hi']=interval(ratio+(error-ratio**2*base)/(2*ratio*base.mean()))[1:]
                    else:a[name+'_lo']=a[name+'_hi']=ratio
                if label=='gain_and_times':assert a['contrast']<1.e-12
                rows.append(a)
write('gain_control.csv',rows)
for cv in (.05,.15,.35):
    for label in ('history','assignment','gain','unordered_times'):
        q=[t for t in rows if t['cv']==cv and t['known']==label]
        print(cv,label,len(q),*(round(np.mean([t[k] for t in q]),5) for k in ('trajectory','contrast','contrast_abs')),sum(t['contrast_hi']<=.2 for t in q))
