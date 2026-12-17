"""Simulator-aware diagnostic. The prediction rule can access the simulator prior,
visible historical pulse, measurement noise and past measurements; it never gets
individual latent parameters, the design-cell feedback or gain label, or future truth.
"""
from shared import Path, np, time, sys, argparse, contrast, summary, read, blocks, ci
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scenarios import batch,bank,DESIGN

class Posterior:
    def __init__(self,H,F,X,sd):
        # All 128 parameter settings have equal mass before observing the record.
        L=(X@H.T-.5*(H**2).sum(1))/sd**2
        q=np.exp(L-L.max(axis=1,keepdims=True))
        q/=q.sum(axis=1,keepdims=True)
        D=contrast(F[:,:3]);self.mu=q@D
        # Prefix arrays for exact expected absolute loss under the posterior.
        Q=q.shape[0]; self.K=D.shape[1]
        self.y=np.sort(D,axis=0).T.copy()
        ix=np.argsort(D,axis=0).T
        self.index=np.arange(Q*self.K)
        ordered=q[:,ix].reshape(Q*self.K,-1)
        self.mass=np.zeros((Q*self.K,D.shape[0]+1))
        self.psum=np.zeros_like(self.mass)
        np.cumsum(ordered,axis=1,out=self.mass[:,1:])
        np.cumsum(ordered.reshape(Q,self.K,-1)*self.y,axis=2,out=self.psum[:,1:].reshape(Q,self.K,-1))
        np.testing.assert_allclose(self.psum[:,-1],self.mu.ravel(),atol=1e-10)
        medindex=(self.mass<.5).sum(axis=1).reshape(Q,self.K)-1
        self.median=self.y[np.arange(self.K),medindex]
    def risk(self,x):
        idx=np.stack([np.searchsorted(a,b,side='right') for a,b in zip(self.y,x.T)],axis=1).ravel()
        grad=2*self.mass[self.index,idx].reshape(x.shape)-1
        value=x*grad+self.mu-2*self.psum[self.index,idx].reshape(x.shape)
        return value.mean(1),grad
    def optimize(self,p,w,nsteps):
        # Frank-Wolfe on the product of one simplex per seed. The minimum posterior
        # risk is bracketed by feasible iterates and supporting hyperplanes.
        N,S,K,T=p.shape
        assert K==4 and T==24
        r=np.arange(N)[:,None];s=np.arange(S)
        x=np.einsum('nskt,nsk->nt',p,w/w.sum(-1,keepdims=True))/S
        best=x.copy();upper=np.full(N,np.inf);lower=self.risk(self.median)[0]
        for j in range(nsteps):
            loss,g=self.risk(x)
            if j==0: start=loss
            pick=loss<upper;best[pick]=x[pick]
            upper=np.minimum(upper,loss)
            idx=np.einsum('nskt,nt->nsk',p,g).argmin(-1)
            v=p[r,s,idx].mean(1)
            lower=np.maximum(lower,loss+((v-x)*g).mean(1))
            x=x+2/(j+2)*(v-x)
        assert (lower<=upper+1e-8).all() and (upper<=start+1e-8).all()
        return best,start,upper,lower

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('prev',type=Path);parser.add_argument('new',type=Path);parser.add_argument('dest',type=Path)
    parser.add_argument('--models',nargs='+',default=('joint','replay','aligned','base','spec','time','static'))
    parser.add_argument('--steps',type=int,default=32); parser.add_argument('--limit',type=int,default=2048)
    opt=parser.parse_args();opt.dest.mkdir(exist_ok=True,parents=True)
    n=opt.limit
    assert 2<=n<=2048
    prev={'replay','aligned'}
    ss=(1203,1204,1205)
    old=[np.load(opt.prev/f'pred{s}.npz') for s in ss]
    new=[np.load(opt.new/f'pred{s}.npz') for s in ss] if set(opt.models)-prev else []
    for f in old+new:np.testing.assert_array_equal(f['test_truth'],old[0]['test_truth'])
    banks={t:bank(t) for t in ('old','recent')}
    X,Z=batch(banks,'test',2048)
    np.testing.assert_array_equal(Z['truth'],old[0]['test_truth'])
    X=X.reshape(16,2048,16,-1).astype(float)[:,:n]
    Y=contrast(Z['truth'].astype(float)[:,:n]); gr=contrast(read(old,'gru').reshape(16,2048,3,3,8)[:,:n].mean(2))
    paths={};weights={}
    for model in opt.models:
        src=old if model in prev else new
        p=read(src,model+'_path').reshape(16,2048,3,4,3,8)[:,:n]
        w=read(src,model+'_w').reshape(16,2048,3,4)[:,:n]
        np.testing.assert_allclose(w.sum(-1),1,atol=1.e-5);assert w.min()>=0
        np.testing.assert_allclose((p*w[...,None,None]).sum(3).mean(2),read(src,model).reshape(16,2048,3,3,8)[:,:n].mean(2),atol=4.e-6)
        paths[model]=contrast(p);weights[model]=w
    agg={m:[] for m in opt.models}
    t0=time.perf_counter()
    for j,(_,t,sd,_) in enumerate(DESIGN):
        R,H,F,_=banks[t]
        assert np.allclose(X[j,:,:,9],R) and np.allclose(X[j,:,:,24],sd)
        posterior=Posterior(H,F,X[j,:,:,1],sd)
        np.testing.assert_allclose(posterior.mu,contrast(Z['oracle'][j,:n]),atol=3.e-6)
        err=lambda y: np.abs(y-Y[j]).mean(1)
        for m in opt.models:
            p=paths[m][j];w=weights[m][j]
            x=np.einsum('nskt,nsk->nt',p,w)/p.shape[1]
            v,prior,hi,lo=posterior.optimize(p,w,opt.steps)
            gr_risk=posterior.risk(gr[j])[0]
            agg[m].append(dict(mae=err(x),posterior_mae=err(v),posterior_gain=err(x)-err(v),
                             posterior_minus_gru=err(v)-err(gr[j]),gru=err(gr[j]),unrestricted_median=err(posterior.median),
                             expected_base=prior,expected_achieved=hi,expected_lower_bound=lo,expected_gru=gr_risk,
                             feasible_expected_gain=prior-hi,max_expected_gain=prior-lo,avg_gap=hi-lo))
        if j in (0,7,15):print(j,round(time.perf_counter()-t0,2),flush=True)
    rows=[]
    for m in opt.models:
        for group,ix in blocks(n).items():
            row=dict(model=m,group=group,iters=opt.steps)
            for key in agg[m][0]:
                mu,lo,hi=ci(np.stack([a[key] for a in agg[m]])[ix])
                row[key]=mu
                if key in ('posterior_gain','posterior_minus_gru'):row[key+'_lo']=lo;row[key+'_hi']=hi
            if group=='all':print(row,flush=True)
            rows.append(row)
    summary(opt.dest/'posterior.csv',rows)

if __name__=='__main__':main()
