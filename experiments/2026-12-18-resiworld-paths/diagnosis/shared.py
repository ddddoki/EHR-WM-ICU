"""Paired diagnostic of fixed four-path ensembles. Only aggregate summaries are retained.
Run with '--models replay aligned' or without '--models' for the complete comparison.
"""
from pathlib import Path
import argparse, sys, os, csv, warnings, time
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import numpy as np
from scipy import sparse
from scipy.optimize import linprog, OptimizeWarning

def contrast(a):
    return (a[..., [0,0,1],:]-a[..., [1,2,2],:]).reshape(*a.shape[:-2],24)

def hindsight(P,Y):
    """P=[n, nseeds, 4, 24] or [n,1,4,24] for tied weights across seeds.
    Each subject has one simplex per seed shared across all schedules, pairs and times.
    LPs are independent but stacked in small batches for low solver overhead.
    """
    N,S=P.shape[:2]
    out=[]
    for j in range(0,N,128):
        p=P[j:j+128]; y=Y[j:j+128]
        b=len(p); d=p.transpose(0,3,1,2).reshape(b,24,4*S)/S
        # Outside the reachable interval the absolute loss has a fixed sign.
        # Reduce such terms exactly to a linear objective plus a constant.
        lo=p.min(2).mean(1);hi=p.max(2).mean(1)
        sign=np.where(y<=lo,1.,np.where(y>=hi,-1.,0.))
        i,t=np.where(sign==0)
        nr=len(i); na=4*S*b
        eq=sparse.kron(sparse.eye(S*b),np.ones((1,4)),'csr')
        ae=sparse.hstack((eq,sparse.csr_matrix((S*b,nr))))
        c=np.r_[np.einsum('btk,bt->bk',d,sign).ravel(),np.ones(nr)]
        col=(i[:,None]*(4*S)+np.arange(4*S)).ravel()
        X=sparse.csr_matrix((d[i,t].ravel(),col,np.arange(nr+1)*4*S),shape=(nr,na))
        I=sparse.eye(nr,format='csr')
        A=sparse.bmat([[X,-I],[-X,-I]],format='csc')
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore',category=OptimizeWarning,message='Unrecognized options detected.*')
            sol=linprog(c,A_ub=A,b_ub=np.r_[y[i,t],-y[i,t]],A_eq=ae,b_eq=np.ones(b*S),
                        method='highs-ds',options={'threads':1,'primal_feasibility_tolerance':1e-8})
        assert sol.success,sol.message
        w=sol.x[:4*S*b].reshape(b,S,4)
        assert w.min()>-5e-7 and np.abs(w.sum(-1)-1).max()<5e-7
        error=np.abs(mix(p,w)-y).mean(-1)
        assert abs((sol.fun-(sign*y).sum())/(b*24)-error.mean())<1e-6
        out.append(error)
    return np.concatenate(out)

def mix(P,W):
    return np.einsum('nskt,nsk->nt',P,W)/P.shape[1]

def read(banks,tag):
    return np.stack([f['test_'+tag] for f in banks],axis=2).reshape(-1,len(banks),*banks[0]['test_'+tag].shape[2:]).astype(float)

def summary(file,rows):
    with file.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)

def mean(x): return float(np.mean(x))
def ci(x):
    mu=mean(x);h=1.96*np.sqrt(x.var(axis=1,ddof=1).sum()/x.shape[1])/len(x)
    return mu,mu-h,mu+h
def blocks(n):
    return dict(all=np.arange(16),linear=np.arange(8),feedback=np.arange(8,16),
                low_noise=np.arange(16).reshape(-1,4)[:,:2].ravel(),
                high_noise=np.arange(16).reshape(-1,4)[:,2:].ravel(),
                **{f'cell{i}':[i] for i in range(16)})

def main():
    a=argparse.ArgumentParser()
    a.add_argument('prev',type=Path);a.add_argument('new',type=Path);a.add_argument('dest',type=Path)
    a.add_argument('--models',nargs='+',default=('joint','replay','aligned','base','spec','time','static'))
    a.add_argument('--limit',type=int,default=2048)
    a.add_argument('--skip-tied',action='store_true')
    opt=a.parse_args()
    opt.dest.mkdir(exist_ok=True,parents=True)
    prev={'replay','aligned'}
    ss=(1203,1204,1205)
    old=[np.load(opt.prev/f'pred{s}.npz') for s in ss]
    new=[np.load(opt.new/f'pred{s}.npz') for s in ss] if set(opt.models)-prev else []
    n=opt.limit
    assert 2<=n<=2048
    truth=old[0]['test_truth']
    assert truth.shape==(16,2048,3,8)
    for f in old+new:np.testing.assert_array_equal(f['test_truth'],truth)
    take=(np.arange(16)[:,None]*2048+np.arange(n)).ravel()
    Y=contrast(truth.astype(float).reshape(-1,3,8))[take]
    err=lambda p:np.abs(p-Y).mean(1)
    gr=err(contrast(read(old,'gru')[take].mean(1)))
    rows=[];pairs=[];results={}
    for tag in opt.models:
        t0=time.perf_counter()
        banks=old if tag in prev else new
        f=lambda suffix: read(banks,tag+suffix)[take]
        P=contrast(f('_path'))
        W=f('_w')
        assert W.min()>=0 and abs(W.sum(-1)-1).max()<1.e-5
        yhat=contrast(f('').mean(1))
        np.testing.assert_allclose(mix(P,W),yhat,atol=3e-6)
        l=P.min(2).mean(1);h=P.max(2).mean(1)
        assert (l-1e-5<=yhat).all() and (yhat<=h+1e-5).all()
        lower=err(Y.clip(l,h))
        actual=err(yhat)
        tied_P=P.mean(1,keepdims=True)
        shared=hindsight(P,Y)
        tied=hindsight(tied_P,Y) if not opt.skip_tied else np.full_like(shared,np.nan)
        best_path=np.abs(tied_P[:,0]-Y[:,None]).mean(-1).min(1)
        assert (lower<=shared+2e-6).all() and (shared<=actual+2e-6).all()
        if not opt.skip_tied:assert (shared<=tied+2e-6).all() and (tied<=best_path+2e-6).all()
        spread=(h-l).mean(-1)
        inside=((l<=Y)&(Y<=h)).mean(-1)
        metrics=dict(mae=actual,gru=gr,width=spread,inside=inside,
                     relaxed=lower,shared=shared,tied=tied,best_single_path=best_path,
                     relaxed_gain=actual-lower,shared_gain=actual-shared,shared_minus_gru=shared-gr,
                     shared_gt_gru=(shared>gr).astype(float),gain_gt_01=(actual-shared>.01).astype(float))
        if opt.skip_tied: del metrics['tied']
        results[tag]={k:v.reshape(16,n) for k,v in metrics.items()}
        for name,ix in blocks(n).items():
            line=dict(model=tag,group=name)
            for key,values in results[tag].items():
                mu,lo,hi=ci(values[ix]);line[key]=mu
                if key in ('shared_gain','shared_minus_gru'):line[key+'_lo']=lo;line[key+'_hi']=hi
            rows.append(line)
            if name=='all':print(tag,'seconds',round(time.perf_counter()-t0,2),line,flush=True)
        summary(opt.dest/'bounds.csv',rows)
    for ref in ['replay','aligned','base','spec','time','static']:
        if 'joint' not in results or ref not in results:continue
        for name,ix in blocks(n).items():
            for metric in ('mae','width','inside','relaxed','shared','tied','shared_gain'):
                if metric not in results['joint']:continue
                mu,lo,hi=ci(results['joint'][metric][ix]-results[ref][metric][ix])
                pairs.append(dict(ref=ref,group=name,metric=metric,delta=mu,lo=lo,hi=hi))
    if pairs:summary(opt.dest/'paired.csv',pairs)

if __name__=='__main__':main()
