"""Compact response memory. No target outcomes are used to construct history."""
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize

def thin(rows):
    # At each query, retain the most recent complete windows backwards.
    idx=np.lexsort((rows[:,1],rows[:,0]))
    out=[];prev=-1
    for k in idx:
        i,age=rows[k,:2]
        assert age>4.25
        if i!=prev or age>last+4.25+1.e-6:
            out.append(k);last=age;prev=i
    return rows[out]

def components(r):
    _,age,b,u,v,e,l,ne,nl,change,rescue,co=r.T
    context=np.c_[(b-75)/15,np.log1p(u/.2),(u-v)/u,(v<1.e-5),change,rescue,co,
                  np.log1p(ne),np.log1p(nl)]
    early=(e-b)/10
    rebound=(l-.5*(b+e))/10
    return context.clip(-5,5),early.clip(-4,4),rebound.clip(-4,4)

def reference(rows,unique):
    x,e,r=components(rows)
    def ridge(a,y):
        a=np.c_[a,np.ones(len(a))][unique]
        return np.linalg.solve(a.T@a+np.eye(a.shape[1])*1.,a.T@y[unique])
    return ridge(x,e),ridge(np.c_[x,e],r)

def memory(rows,n,ref,half,mode):
    if mode=='stable':rows=rows[rows[:,9]==0]
    i=rows[:,0].astype(int);lag=rows[:,1]-4.25
    x,e,r=components(rows)
    dev=np.c_[e-np.c_[x,np.ones(len(x))]@ref[0],r-np.c_[x,e,np.ones(len(x))]@ref[1]].clip(-3,3)
    def agg(w):return np.bincount(i,weights=w,minlength=n)
    def pool(a,w):
        return np.column_stack([agg(w*v) for v in a.T])/(1+agg(w)[:,None])
    quality=np.sqrt(np.minimum(rows[:,7],2)*np.minimum(rows[:,8],2))/2
    quality*=np.where(rows[:,9]>0,.35,1.)
    w=quality*np.exp2(-lag/half)
    counts=agg(np.ones(len(i)))
    c=np.c_[counts>0,np.log1p(counts),np.log1p(agg(w)),pool(x,w)]
    # Control includes action/observation context only. MAP dynamics enter through dev.
    recent=pool(dev,w);long=pool(dev,quality)
    if mode=='context':return c
    if mode=='static':return np.c_[c,long]
    if mode=='last':return np.c_[c,pool(dev,quality*np.r_[True,np.diff(i)!=0])] if len(i) else np.c_[c,long]
    if mode=='recent':return np.c_[c,recent]
    return np.c_[c,recent,recent-long]

def logistic(x,y,w,offset=0,penalty=0):
    def loss(b):
        a=offset+x@b
        f=np.average(np.logaddexp(0,a)-y*a,weights=w)+penalty*(b@b)/2
        g=x.T@(w*(expit(a)-y))/w.sum()+penalty*b
        return f,g
    sol=minimize(loss,np.zeros(x.shape[1]),jac=True,tol=1e-9)
    assert abs(sol.jac).max()<1e-5
    return sol.x

def update(X,tr,y,w,anchor,penalty):
    # RMS normalization with no centering keeps the zero-history offset exactly zero.
    scale=np.sqrt(np.average(X[tr]**2,axis=0,weights=w[tr])).clip(.03)
    x=X/scale
    beta=logistic(x[tr],y[tr],w[tr],anchor[tr],penalty)
    return expit(anchor+x@beta),beta/scale
