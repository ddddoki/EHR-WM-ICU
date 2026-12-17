"""Can a person's other nonoverlapping episodes predict their residual sensitivity? Retrospective diagnostic."""
from audit import *
from sklearn.linear_model import Ridge
z=np.load('resid.npz')
A,T=map(load,('dev','reserved'))
def other(dt,past,shift=0,seed=0):
    tag='_train' if dt['s']=='dev' else ''
    u=z['u'+tag];r=z['r'+tag].copy()
    p=dt['p'];t=dt['time']
    if shift:
        # unobserved random slope, shared across episodes of the same person
        _,ix=np.unique(p,return_inverse=True)
        r+=shift*np.random.default_rng(seed+(100 if tag else 200)).choice([-1.,1.],int(ix.max())+1)[ix]*u
    f=np.zeros((len(r),4))
    for key in np.unique(p):
        i=np.flatnonzero(p==key)
        gap=t[i,None]-t[i]
        keep=gap>4.250001 if past else abs(gap)>4.250001
        n=keep.sum(1)
        su=keep@u[i];sr=keep@r[i];suu=keep@(u[i]**2);sur=keep@(u[i]*r[i])
        beta=(sur-su*sr/(n+2))/(suu+1-su*su/(n+2))
        f[i]=np.c_[sr/(n+2),beta*u[i],u[i],n]
    return r,f
def trial(past,shift=0,seed=0):
    a,x=other(A,past,shift,seed)
    y,v=other(T,past,shift,seed)
    i=x[:,-1]>=2;j=v[:,-1]>=2
    w=wt(A['p'][i])
    def fit(cols):
        m=Ridge(alpha=20).fit(x[i][:,cols],a[i],sample_weight=w)
        return m.predict(v[j][:,cols]),m.coef_
    base,_=fit([2]);mean,_=fit([0,2]);full,beta=fit([0,1,2])
    u=np.abs(y[j]-base);m=np.abs(y[j]-mean);s=np.abs(y[j]-full)
    r=means(T['p'][j],dict(base=u,mean=m,full=s,mean_gain=u-m,slope_gain=m-s,total_gain=u-s))
    r['slope_transfer']=beta[1];r['dev_n']=int(i.sum())
    return r
q={}
for k,past in [('prior',True),('other',False)]:
    q[k]=trial(past)
    print(k,q[k],flush=True)
save('repeat',q)
