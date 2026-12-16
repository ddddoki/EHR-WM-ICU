"""Finite-prior experiment, CPU reference and optional GPU OpenCL posterior."""
import numpy as np, itertools, json, time, os, sys
from pathlib import Path
D=Path(__file__).resolve().parent
def par(cv):
    r,a,b,c=np.array(list(itertools.product([0,1],[-1,1],[-1,1],[-1,1]))).T
    return np.array([10+35*r,45-35*r,1+cv*a,4*(1+cv*b),90*(1+cv*c)]).T.astype(float)
def sim(P,changes,step=.25):
    r,t,g,k,T=P.T
    def f(z,u):
        d,x,c=z
        return np.array([(u-d)/r,(-x+g*d+c)/t,(-c+k*np.maximum(-x,0))/T])
    z=np.zeros((3,len(P))); out=[];u=0
    for j in range(round(240/step)):
        u+=changes.get(j*step,0)
        a=f(z,u);b=f(z+.5*step*a,u);c=f(z+.5*step*b,u);d=f(z+step*c,u)
        z+=step*(a+2*b+2*c+d)/6
        if (j+1)*step%5==0:out.append(z.copy())
    return np.stack(out,-1).transpose(1,0,2)
plans=[{0:-1},{0:-1/3,60:-1/3,120:-1/3},{0:-1,90:.6}]
def phen(x):
    y=np.maximum(-x,0)
    peak=y.max(-1)
    f=1+x[...,-1]/np.maximum(peak,1.e-8)
    hit=(np.arange(x.shape[-1])>y.argmax(-1)[...,None])&(y<=peak[...,None]*.5)
    tm=np.where(hit.any(-1),5*(1+hit.argmax(-1)),240)
    area=(y.sum(-1)-.5*y[...,-1])*5
    return np.stack([peak,f,tm,area],-1),hit.any(-1)
def targets(P):
    x=np.stack([sim(P,u)[:,1] for u in plans],1)
    h,c=phen(x)
    return x,h,c
def cpu(ll):
    p=np.exp(ll-ll.max(1,keepdims=True))
    return p/p.sum(1,keepdims=True)
SRC="""
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
__kernel void calc(__global double *L,__global double *p){
 int i=16*get_global_id(0); double s=0,m=-1e200;
 for(int j=0;j<16;j++)m=fmax(m,L[i+j]);
 for(int j=0;j<16;j++){double v=exp(L[i+j]-m);p[i+j]=v;s+=v;}
 for(int j=0;j<16;j++)p[i+j]/=s;
}
"""
def executor(n):
    if '--gpu' not in sys.argv:return cpu
    import pyopencl as cl
    dev=next(d for q in cl.get_platforms() for d in q.get_devices() if d.type&cl.device_type.GPU and 'cl_khr_fp64' in d.extensions)
    print('GPU posterior',dev.name,flush=True)
    ctx=cl.Context([dev]);q=cl.CommandQueue(ctx)
    kernel=cl.Program(ctx,SRC).build().calc
    a,b=[cl.Buffer(ctx,cl.mem_flags.READ_WRITE,128*n) for _ in range(2)]
    def posterior(ll):
        y=np.empty_like(ll,order='C')
        cl.enqueue_copy(q,a,np.ascontiguousarray(ll))
        kernel(q,(n,),None,a,b)
        cl.enqueue_copy(q,y,b)
        return y
    v=np.random.default_rng(23).normal(size=(n,16))*200
    np.testing.assert_allclose(posterior(v),cpu(v),atol=1e-10)
    return posterior
def metric(x,y=None,inv=False):
    if y is None:u=x.mean();diff=x-u
    else:
        a,b=x.mean(),y.mean()
        u=np.sqrt(a/b)
        diff=(x-y*u*u)/(2*b*max(u,1.e-14))
    if inv:u=1-u
    d=1.959964*diff.std(ddof=1)/np.sqrt(len(diff))
    return [u,u-d,u+d]
def assess(p,idx,truth,h,hit,P):
    prob=p[:,:8].sum(1)
    acc=metric(np.maximum(prob,1-prob))
    g=P[:,3:]/[4,90]
    def rel(g):
        z=g[idx];return metric(((p@g-z)**2).mean(1),((g.mean(0)-z)**2).mean(1))
    gain=rel(g)
    z=h[idx];e=(p@h.reshape(16,-1)).reshape(z.shape)-z
    sc=np.array([1,1,240,240])
    benefit=metric(((e/sc)**2).mean((1,2)),(((z-h.mean(0))/sc)**2).mean((1,2)),True)
    v=p.copy();v[np.arange(len(p)),idx]-=1
    def score(j):
        w=truth[:,j].reshape(16,-1)
        gram=w@w.T
        t=metric(((v@gram)*v).sum(1).clip(0),np.diag(gram)[idx])
        E=e[:,j].reshape(len(idx),-1,4);Z=z[:,j].reshape(E.shape)
        def rr(m):return metric((E[:,:,m]**2).mean(1),(Z[:,:,m]**2).mean(1))
        return dict(peak=rr(0),fraction=metric(abs(E[:,:,1]).mean(1)),time=metric(abs(E[:,:,2]).mean(1)),
            area=rr(3),trajectory=t,hit=hit[idx,j].mean())
    return dict(acc=acc,benefit=benefit,parameter=gain,**score(slice(None)),plans=[score(j) for j in range(3)])
def acceptable(d,strict=False):
    th=[.15,.075,20,.15,.15] if strict else [.20,.10,30,.20,.2]
    return all(d[k][2]<=v for k,v in zip(['peak','fraction','time','area','trajectory'],th))
def region(d,s=False):
    return bool(acceptable(d,s) and d['acc'][2]<=(.55 if s else .6) and d['benefit'][2]<=(.03 if s else .05) and d['parameter'][1]>=(.95 if s else .9))
def grid(n,seed,name):
    post=executor(n);rng=np.random.default_rng(seed);idx=rng.integers(16,size=n)
    out=[]; start=time.time()
    for dt in [15,30,60]:
        eps=rng.normal(size=(16,2,n,240//dt))
        for cv in [.05,.15,.35]:
            P=par(cv);x,h,hit=targets(P)
            hist=[sim(P,{0:-1,j:1})[:,:,dt//5-1::dt//5] for j in (30,60,120,180)]
            det=np.zeros((2,n,16));rnd=det.copy()
            for j in range(17):
                if j:
                    for b in range(2):
                        v=hist[(j-1)%4][:,1-b].copy()
                        det[b]+=v[idx]@v.T-.5*(v**2).sum(1)
                        rnd[b]+=eps[j-1,b]@v.T
                if j not in [0,1,2,4,8,16]:continue
                for sd,A in itertools.product([.05,.2,.6],[0.,.2,1.]):
                    ll=(det[0]+A*A*det[1])/sd**2+(rnd[0]+A*rnd[1])/sd
                    p=post(ll)
                    u=assess(p,idx,x,h,hit,P)
                    if not j:assert abs(u['acc'][0]-.5)<1.e-9 and abs(u['benefit'][0])<1.e-9
                    out.append(dict(n=j,dt=dt,cv=cv,sd=sd,proxy=A,II=region(u),strict=region(u,True),**u))
            print(name,dt,cv,len(out),round(time.time()-start,1),flush=True)
    assert len(out)==486
    (D/(name+'.json')).write_text(json.dumps(dict(n=n,seed=seed,cells=out),allow_nan=False))
if __name__=='__main__':
    P=par(.15)
    for u in plans:assert np.max(abs(sim(P,u)-sim(P,u,.125)))<1e-5
    P[:,3]=0
    X=targets(P)[0]
    assert np.max(abs(X[:8]-X[8:]))<1.e-10
    print('exchange no feedback',np.max(abs(X[:8]-X[8:])))
    grid(8192,17121,'discovery')
    grid(16384,17122,'replication')
    print('DONE')
