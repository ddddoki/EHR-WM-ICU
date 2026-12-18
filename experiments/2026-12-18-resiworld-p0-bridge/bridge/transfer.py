"""Frozen-head, held-out timing templates. No value measured after the origin enters simulated history."""
from diagnose import *
import hashlib
def select(tm,src,mp,dt,dp,sigma,g):
    N=len(mp)-1
    ir=np.repeat(np.arange(N),np.diff(mp))
    jr=np.repeat(np.arange(N),np.diff(dp))
    te=tm+ir*2000
    ue=dt[:,0]+jr*2000
    assert (np.diff(te)>0).all() and (np.diff(ue)>0).all()
    pre=np.clip(np.searchsorted(te,ue,'left')-1,0,len(te)-1)
    end=np.minimum(ue+120,np.r_[ue[1:],np.inf]-.001)
    post=np.clip(np.searchsorted(te,end,'right')-1,0,len(te)-1)
    good=(ir[pre]==jr)&(ir[post]==jr)&(src[pre]==src[post])
    good&=(ue-te[pre]>0)&(ue-te[pre]<=75)&(te[post]-ue>=15)&(te[post]<=end)
    good&=(np.r_[-np.inf,ue[:-1]]<te[pre])&(dt[:,3]==0)
    old,new=dt[:,1:3].T
    good&=(np.abs(new-old)>=.1)&(np.maximum(new,old)<=15)&(np.minimum(new,old)>=0)
    j=np.where(good)[0];r=jr[j];x=pre[j];y=post[j]
    lag=tm[y]-dt[j,0]
    du=np.log1p(new[j])-np.log1p(old[j])
    a=kernel(lag)*du[:,None]
    merit=np.ptp(a,axis=1)*np.exp(dt[j,0]/480)/sigma[r]
    n=np.zeros(N,int);sel=np.zeros(len(r),bool);used=np.zeros(len(te),bool)
    ok=np.ptp(a,axis=1)>=.012
    for i in np.argsort(-merit,kind='stable'):
        if ok[i] and n[r[i]]<4 and not used[x[i]] and not used[y[i]]:
            sel[i]=True;used[x[i]]=used[y[i]]=True;n[r[i]]+=1
    sel=np.flatnonzero(sel);idx=r[sel]
    slot=np.arange(len(sel))-np.r_[0,np.cumsum(n)[:-1]][idx]
    out=np.zeros((N,4,3))
    out[idx,slot]=np.stack([du[sel],lag[sel],np.exp(dt[j[sel],0]/720)],axis=1)
    return out
def run():
    D0=D.parent/'private'
    d,meta,L,B,W,g=reconstruct()
    tr=d['part']==2
    ok=(d['x'][tr,-1,8]==0)&np.isfinite(d['y'][tr,3:]).any(1)&(d['x'][tr,-1,1]>0)
    a=np.load(D0/'timing.npz')
    ck=np.column_stack([d['pid'][tr],np.nan_to_num(d['y'][tr])*1000]).round().astype('<i8')
    assert hashlib.sha256(ck.tobytes()).hexdigest()==str(a['check'])
    sig=meta['sigma'][tr].astype(float);N=len(sig)
    raw=np.load(P/'raw.npz')
    mp=raw['mp'][-N-1:];dp=raw['dp'][-N-1:]
    mt=raw['mt'][mp[0]:].astype(float)
    visible=select(mt[:,0],mt[:,3],mp-mp[0],raw['dt'][dp[0]:].astype(float)[:,[0,1,2,5]],dp-dp[0],sig,g)[ok]
    np.testing.assert_allclose(visible[:,:,2],W[tr][ok],atol=1e-8)
    np.testing.assert_allclose(g*kernel(visible[:,:,1].reshape(-1)).reshape(-1,4,4)*visible[:,:,[0]],B[tr][ok])
    time=a['mt'].astype(float)
    allpre=select(time[:,0],time[:,1],a['mp'],a['dt'].astype(float),a['dp'],sig,g)[ok]
    dense=select(np.tile(np.arange(-720.,0.,5.),N),np.ones(N*144,'b'),np.arange(N+1)*144,
        a['dt'].astype(float),a['dp'],sig,g)[ok]
    sig=sig[ok,None]
    dose=np.log1p(d['x'][tr][ok,-1,1].astype(float).clip(0,15))
    pid=d['pid'][tr][ok];_,ix,num=np.unique(pid,return_inverse=True,return_counts=True)
    assert len(pid)==15615 and len(num)==1616
    def mean(v):return np.bincount(ix,weights=v)/num
    def ci(v):
        p=mean(v);rng=np.random.default_rng(1864)
        vals=np.concatenate([rng.choice(p,(250,len(p))).mean(1) for _ in range(20)])
        return p.mean(),*np.percentile(vals,[2.5,97.5])
    pred=[np.load(P/f'pred{i}.npz') for i in (1203,1204,1205)]
    def load(k):return np.stack([z[k][tr][ok].astype(float) for z in pred])
    prior=load('full_prior');prior/=prior.sum(-1,keepdims=True)
    C=load('full_b')*15
    base=(prior[...,None]*C).sum(2).mean(0)
    fixed=(load('fixed_prior')[...,None]*load('fixed_b')).sum(2).mean(0)*15
    gru=None if '--pilot' in sys.argv else np.load(D0/'gru.npz')['b'][ok]
    if gru is not None:assert gru.shape==base.shape and np.isfinite(gru).all()
    # Keep all weights fixed. Exchange only the mapping from a change in weight to a change in forecast.
    reference=kernel(np.arange(1,9)*30).T[None]*dose[:,None,None]*g
    anchor=(prior.mean(0)[...,None]*reference).sum(1)
    # Independent latent response generator, not sampled from the clinical model.
    # The latent label, outcome and standardized residuals are paired across all arms.
    rng=np.random.default_rng(181203)
    R=16
    shape=(R,len(pid),1)
    rho=rng.choice([5.,20.,60.,120.],size=shape)
    tau=rng.choice([25.,50.],size=shape)
    gain=rng.choice([.8,1.2],size=shape)*g
    eps=rng.standard_t(4,size=(R,len(pid),4))/np.sqrt(2)
    def response(t):
        return gain*(1-(tau*np.exp(-t/tau)-rho*np.exp(-t/rho))/(tau-rho))
    truth=response(np.arange(1,9)*30)*dose[None,:,None]
    def err(z):return abs(z-truth).mean((0,2))
    err_base=err(base);err_fixed=err(fixed);err_gru=None if gru is None else err(gru)
    simulations=[];swap=[]
    for k,timing,scale in [('dense_low',dense,.5),('pre_low',allpre,.5),('visible_low',visible,.5),
                           ('dense_local',dense,sig),('pre_local',allpre,sig),('visible_local',visible,sig)]:
        du,lag,wt=timing.transpose(2,0,1)
        ref=kernel(lag.flatten()).reshape(-1,4,4)*g*du[...,None]
        z=response(lag)*du+scale*eps
        tv=[];shift=[];est=[];analytic=[]
        for y in z:
            e=(y[...,None]-ref)/np.asarray(scale).reshape(-1,1,1)
            l=-2.5*np.log1p(e**2/2)
            inc=((l-l.mean(2,keepdims=True))*wt[...,None]).sum(1).clip(-4,4)
            post=weights(prior,inc)
            f=(post[...,None]*C).sum(2).mean(0)
            analytic.append((post.mean(0)[...,None]*reference).sum(1))
            tv.append(np.abs(post-prior).sum(2).mean(0)/2);shift.append(abs(f-base).mean(1));est.append(f)
        em=err(np.array(est))
        analytic=np.array(analytic)
        for label,level in [('learned',base),('kernel',anchor)]:
            for disp,mv in [('learned',np.array(est)-base),('kernel',analytic-anchor)]:
                e0=level-truth
                old=err(level);new=err(level+mv)
                delta,lo,hi=ci(new-old)
                cross=mean((2*e0*mv).mean((0,2))).mean()
                shift2=mean((mv**2).mean((0,2))).mean()
                swap.append(dict(design=k,prior_mean=label,shift_map=disp,mae_before=mean(old).mean(),
                  mae_after=mean(new).mean(),delta=delta,lo=lo,hi=hi,mse_delta=cross+shift2,
                  cross=cross,move2=shift2,mean_abs_shift=mean(abs(mv).mean((0,2))).mean()))
        print('swap MAE',k,[round(t['delta'],7) for t in swap[-4:]],flush=True)
        row=dict(design=k,origins=len(pid),patients=len(num),replicas=R,any_pair=(wt>0).any(1).sum(),
                 mean_pairs=mean((wt>0).sum(1)).mean(),tv=mean(np.mean(tv,0)).mean(),abs_move=mean(np.mean(shift,0)).mean(),
                 mae=mean(em).mean(),prior_mae=mean(err_base).mean(),fixed_mae=mean(err_fixed).mean())
        if gru is not None:row['gru_mae']=mean(err_gru).mean()
        for name,ref in [('prior',err_base),('fixed',err_fixed),('gru',err_gru)]:
            if ref is None:continue
            row[name+'_delta'],row[name+'_lo'],row[name+'_hi']=ci(em-ref)
        simulations.append(row);print(k,row['any_pair'],row['tv'],row['abs_move'],row['mae'],row['prior_delta'],flush=True)
    save('transfer' if gru is not None else 'pilot',simulations);save('swap',swap)
if __name__=='__main__':run()
