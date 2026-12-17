"""Synthetic histories and paired potential responses. All times are minutes."""
from itertools import product
import numpy as np

DESIGN=list(product([0,4],['old','recent'],[.2,.6],[.15,.35]))
PLANS=np.array([[1.]*8,[2/3]*2+[1/3]*2+[0.]*4,[0.]*8])
PAIRS=((0,1),(0,2),(1,2))
def schedules():
    extra=[]
    for start,drop in product(range(1,7),[.2,.4,.6,.8,1.]):
        for end in (0.,1-drop/2,1.):
            if end==0 and drop==1:continue
            extra.append([1-drop]*start+[end]*(8-start))
    u=np.vstack((PLANS,np.array(extra)))
    assert len(u)==87 and len(np.unique(u,axis=0))==87
    return u
U=schedules()

def bank(timing,step=.25):
    """All schedules share the actual residual state at forecast origin."""
    P=[]
    for k,cv,(r,t),swap,j,b,e in product([0,4],[.15,.35],[(10,45),(15,90)],[0,1],[-1,1],[-1,1],[-1,1]):
        P.append([t if swap else r,r if swap else t,1+cv*j,k*(1+.15*b),90*(1+.15*e),k,cv])
    P=np.asarray(P)
    r,tau,g,k,T=P[:,:5].T[...,None]
    def f(z,u):
        d,y,c=z
        return ((u-d)/r,(g*d-y+c)/tau,(k*np.maximum(-y,0)-c)/T)
    def inc(z,h,v):return tuple(a+h*b for a,b in zip(z,v))
    def interval(z,u):
        for _ in range(round(30/step)):
            a=f(z,u); b=f(inc(z,step*.5,a),u);c=f(inc(z,step*.5,b),u);d=f(inc(z,step,c),u)
            z=tuple(a0+step/6*(j+2*b0+2*c0+d0) for a0,j,b0,c0,d0 in zip(z,a,b,c,d))
        return z
    rate=np.ones(16)
    anchor=8 if timing=='old' else 12
    rate[anchor:anchor+2]=0.
    z=(np.zeros_like(g),)*3;H=[];Y=[]
    for u in rate:
        z=interval(z,u-1);H.append(z[1][:,0])
    for u in U.T:
        z=interval(z,u[None]-1);Y.append(z[1])
    h=np.stack(H,axis=-1);y=np.stack(Y,axis=-1)
    assert np.isfinite(y).all()
    return rate,h,y,P

def batch(banks,part,n):
    """Split and design-specific random streams. No shared simulated subjects across cells."""
    split={'train':11001,'select':22002,'val':33003,'test':44004}[part]
    X=[];A=[];Y=[];pop=[];oracle=[]
    for j,(k,t,sd,cv) in enumerate(DESIGN):
        rng=np.random.default_rng(split+j)
        rate,H,F,P=banks[t]
        idx=rng.choice(np.flatnonzero((P[:,5]==k)&(P[:,6]==cv)),size=n)
        obs=H[idx]+rng.normal(size=(n,16))*sd
        x=np.zeros((n,16,34),'f')
        x[:,:,1]=obs;x[:,:,9]=rate;x[:,:,17]=1;x[:,:,19]=1;x[:,:,24]=sd
        X.append(x)
        if part in ('train','select'):
            a=rng.integers(3,len(U),size=n)
            A.append(U[a]);Y.append(F[idx,a])
        else:
            ll=(obs@H.T-.5*(H**2).sum(1))/sd**2
            q=np.exp(ll-ll.max(1,keepdims=True));q/=q.sum(1,keepdims=True)
            oracle.append((q@F[:,:3].reshape(len(F),-1)).reshape(n,3,8))
            pop.append(np.broadcast_to(F[:,:3].mean(0),(n,3,8)))
            Y.append(F[idx,:3])
    if A:return tuple(np.concatenate(v).astype('f') for v in (X,A,Y))
    return np.concatenate(X),dict(truth=np.array(Y,'f'),population=np.array(pop,'f'),oracle=np.array(oracle,'f'))

if __name__=='__main__':
    for t in ['old','recent']:
        a=bank(t);b=bank(t,.125)
        err=np.max(abs(a[2]-b[2]))
        print(t,err)
        assert err<1e-5
        # Swap is exact when the feedback gain is zero.
        y=a[2].reshape(2,2,2,2,8,87,8)
        assert np.max(abs(y[0,:,:,0]-y[0,:,:,1]))<1e-9
        assert np.max(abs(y[1,:,:,0]-y[1,:,:,1]))>.05
