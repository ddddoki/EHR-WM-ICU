"""Factorial experiment: symmetric candidate bank, feedback and information source."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import itertools,sys,csv
import numpy as np
from scipy.stats import rankdata
H=Path(__file__).resolve().parent
sys.path[:0]=[str(H.parents[1]/name) for name in ('resiworld_compensation_20261217','2026-12-17-resilience-feedback')]
from resilience import par,sim,plans,phen
def write(name,rows):
    with open(H/name,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def linear():
    s,z,r=np.array(list(itertools.product([.75,1,1.25],[-2,-1,0,1,2],[0,1]))).T
    return np.c_[s*np.where(r,90,15),s*np.where(r,15,90),1+.15*z/np.sqrt(2),0*s,90+0*s]
def bank(pair,k):
    if pair=='linear30':P=linear()
    else:
        P=par(.15);a,b=map(int,pair.split('-'))
        P[:8,:2]=a,b;P[8:,:2]=b,a;P[:,3]*=k/4
    return P
def features(P):
    X=np.stack([sim(P,u)[:,1] for u in plans],1)
    F,_=phen(X)
    Y=np.stack([sim(P,{0:-1,m:1})[:,1,5::6] for m in (30,60,120,180)],1)
    return X,F,Y
def posterior(L):
    z=np.exp(L-L.max(1,keepdims=True));return z/z.sum(1,keepdims=True)
def auc(y,p):
    n=y.sum()
    if not n or n==len(y):return None
    return (rankdata(p)[y].sum()-n*(n+1)/2)/(n*(len(y)-n))
def interval(v):
    avg=v.mean();half=1.96*v.std(ddof=1)/np.sqrt(len(v));return [avg,avg-half,avg+half]
def rel(e,b):
    r=np.sqrt(max(1e-24,e.mean())/b.mean())
    return r,(e-b*r*r)/(2*b.mean()*r)
def pack(lab,x):
    return dict(zip([lab,lab+'_lo',lab+'_hi'],x))
rows=[];diffs=[];swaps=[];stress=[]
def run(pair,k):
    P=bank(pair,k);X,F,Y=features(P);m=len(P)
    mech=P[:,0]<P[:,1];opposite=np.arange(m)^1 if m==30 else np.roll(np.arange(m),8)
    gd=abs(X-X[opposite]);frac=F[:,0,1];hit=frac>=.5
    if k==0:assert gd.max()<1e-9
    if k>0:assert gd.max()>.01
    # Confirm convergence of nonlinear solver using two step sizes.
    integ=max(abs(X[:,i]-sim(P,u,.125)[:,1]).max() for i,u in enumerate(plans))
    assert integ<1e-5
    swaps.append(dict(pair=pair,k=k,swap_max=gd.max(),swap_rms=np.sqrt((gd**2).mean()),fourhour_flip=(hit!=hit[opposite]).mean(),fourhour_prevalence=hit.mean(),max_ode_error=integ))
    r,tau=map(float,('15-90' if m==30 else pair).split('-'))
    a=min(30,r*tau/(tau-r)*np.log(tau/r))
    D=-(1-np.exp(-a/P[:,0]))[:,None]
    truth=X.reshape(m,3,-1)
    contrast=(truth-truth[:,[1,2,0]]).reshape(m,-1)
    truth=truth.reshape(m,-1)
    def gram(f):return f@f.T/f.shape[1]
    G=gram(truth);C=gram(contrast)
    if k>0:
        wrong=bank(pair,0);X0,F0,Y0=features(wrong)
    for seed in (121801,121802):
        rng=np.random.default_rng(seed);N=16384
        ix=rng.integers(m,size=N);eye=np.eye(m)[ix]
        nn=rng.normal(size=(N,1));ny=rng.normal(size=(N,1))
        eps=rng.normal(size=(16,N,8))
        def score(L,kernel,sd,err):
            return ((kernel[ix]+sd*err)@kernel.T-.5*np.sum(kernel**2,1)[None])/sd**2
        def stats(q):
            prob=q@mech
            ac=np.maximum(prob,1-prob)
            acc=np.where(abs(prob-.5)<1e-9,.5,((prob>.5)==mech[ix]).astype(float))
            v=q-eye
            st=[ac,acc,abs(q@frac-frac[ix]),(q@hit-hit[ix])**2,(q@P[:,2]-P[ix,2])**2]
            res={}
            for label,val in zip(('assignment','realized','fraction_MAE','recovery_Brier','gain_MSE'),st):
                res.update(pack(label,interval(val)))
            for label,g in [('trajectory',G),('contrast',C)]:
                e=((v@g)*v).sum(1).clip(0);b=g.diagonal()[ix]
                r,ifn=rel(e,b);res.update(pack(label,interval(r+ifn)));st.append(r+ifn)
            res['recovery_AUC']=auc(hit[ix],q@hit)
            return res,np.asarray(st)
        for sd in [.2,.6]:
            spec=dict(pair=pair,k=k,seed=seed,n=N,sd=sd)
            one=score(None,D,sd,nn)
            tail=score(None,Y[:,0,-1:],sd,ny)
            ll=np.zeros((N,m));wrongll=ll.copy()
            store={}
            for count in range(1,17):
                u=Y[:,(count-1)%4]
                ll+=score(None,u,sd,eps[count-1])
                if k>0:
                    w=Y0[:,(count-1)%4];wrongll+=((u[ix]+sd*eps[count-1])@w.T-.5*(w*w).sum(1))/sd**2
                if count not in (1,2,4,8,16):continue
                opts=[('pressure',ll),('plus_d',ll+one)]
                if count==1:opts.extend([('plus_y240',ll+tail),('weak_d',ll+score(None,.2*D,sd,nn))])
                for label,L in opts:
                    q=posterior(L)
                    out,v=stats(q)
                    if k==0 and label=='pressure':assert abs(out['assignment']-.5)<1.e-9
                    rows.append(dict(**spec,histories=count,extra=label,sample_min=a if 'd' in label else None,**out))
                    store[count,label]=v
                if k>0 and count in [1,16]:
                    # Same future targets, different candidate supports. Never condition on unknown feedback setting through outcomes.
                    for label,L,f,x in [('full',ll,frac,truth),('no_feedback',wrongll,F0[:,0,1],X0.reshape(m,-1)),('force_fast_drug',ll-1e8*(~mech),frac,truth),('force_slow_drug',ll-1e8*mech,frac,truth)]:
                        q=posterior(L);v=q@(f>=.5);pred=q@x
                        stress.append(dict(**spec,histories=count,candidates=label,trajectory=np.linalg.norm(pred-truth[ix])/np.linalg.norm(truth[ix]),recovery_Brier=((v-hit[ix])**2).mean(),fraction_MAE=abs(q@f-frac[ix]).mean()))
            for left,right in [((1,'plus_d'),(1,'pressure')),((16,'pressure'),(1,'pressure')),((1,'plus_d'),(16,'pressure')),((16,'plus_d'),(16,'pressure')),((1,'plus_d'),(1,'plus_y240'))]:
                z=store[left]-store[right];di=dict(**spec,left=str(left[0])+left[1],right=str(right[0])+right[1])
                for label,v in zip(('assignment','realized','fraction_MAE','recovery_Brier','gain_MSE','trajectory','contrast'),z):
                    di.update(pack(label,interval(v)))
                diffs.append(di)
    print(swaps[-1],flush=True)
if __name__=='__main__':
    run('linear30',0)
    for p,k in itertools.product(['10-45','15-90'],[0,2,4]):run(p,k)
    for f,v in [('info.csv',rows),('info_paired.csv',diffs),('swap.csv',swaps),('stress.csv',stress)]:write(f,v)
