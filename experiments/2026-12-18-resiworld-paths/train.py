"""Matched synthesis study, one response per training history and no parameter labels."""
import math,sys,os,hashlib,json,time,copy
import torch as t
import numpy as np
from torch import nn
from scenarios import bank,batch,DESIGN,PLANS
from features import H,OLD,OUT,sha,anchor
KINDS=('base','spec','time','joint','static')
L=16
def templates():
    # Unit-step solution of two first-order processes; residual is a basis of
    # causal piecewise responses filtered on each path's own drug time scale.
    age=t.arange(1,L+1).float()*30
    rho=t.tensor([0.,10.,45.,90.])[:,None]
    a=(-30/rho.clamp_min(.01)).exp()
    ref=1-(45*(-age/45).exp()-rho*(-age/rho.clamp_min(.01)).exp())/(45-rho).where(rho!=45,t.ones_like(rho))
    ref=t.where(rho==45,1-(1+age/45)*(-age/45).exp(),ref)
    d=t.arange(L)[:,None]-t.arange(L)[None]
    filt=(1-a[:,None,:])*a[:,None,:]**d.clamp_min(0)*(d>=0)
    return ref,filt
def design(rate,ix):
    # Sum over all dose changes visible by each readout. The lead-in is at equilibrium.
    step=t.diff(rate,dim=1,prepend=rate[:,:1])
    k=ix[:,:,None]-t.arange(L,device=rate.device)
    r=t.arange(len(rate),device=rate.device)
    return step[r[:,None,None],k.clamp_min(0)]*(k>=0)
def data(banks,part,seed,dev):
    n=dict(train=640,select=128,val=512,test=2048)[part]
    row=batch(banks,part,n)
    cache=np.load(OUT/f'features{seed}_{part}.npz')
    assert str(cache['xsha'])==hashlib.sha256(row[0].tobytes()).hexdigest()
    assert str(cache['src'])==sha(OLD/f'single{seed}.pt')
    def X(x):return t.as_tensor(x,dtype=t.float32,device=dev)
    train=len(row)==3
    x=X(row[0]);r=t.arange(len(x),device=dev)
    a=X(row[1])[:,None] if train else X(PLANS)[None].expand(len(x),-1,-1)
    doses=x[:,:,9];j=anchor(x);h=j[:,None]+t.arange(4,device=dev)
    assert j.min()>=8 and h.max()<16
    hist=design(doses,h)
    plans=a.size(1)
    full=t.cat([doses[:,None].expand(-1,plans,-1),a],2).flatten(0,1)
    future=design(full,t.arange(16,24,device=dev)[None].expand(len(full),-1)).reshape(len(x),-1,L)
    state=X(cache['z'])
    # Both pre-replay and current encodings are strictly causal. Only the four
    # outcomes in hist can update the start-of-replay likelihood.
    d=(state[:,0],state[:,1],hist,x[r[:,None],h,1],x[:,0,24],future)
    if train:return (*d,X(row[2]))
    return d,row[1],n
class Heads(nn.Module):
    def __init__(self):
        super().__init__()
        ref,filt=templates()
        self.register_buffer('ref',ref);self.register_buffer('filt',filt)
        self.trunk=nn.Sequential(nn.LayerNorm(224),nn.Linear(224,96),nn.SiLU(),nn.Linear(96,64),nn.SiLU())
        self.read=nn.Linear(64,4*(L+3))
        nn.init.normal_(self.read.weight,0,.02);nn.init.zeros_(self.read.bias)
    def step(self,z):
        raw=self.read(self.trunk(z)).view(-1,4,L+3)
        prior=raw[:,:,0]
        gain=1+.65*raw[:,:,1].tanh()
        adj=.95*raw[:,:,3:].tanh()
        f=t.matmul(self.filt[None],adj.unsqueeze(-1)).squeeze(-1)
        response=gain[:,:,None]*self.ref+f
        sig=.04+.32*raw[:,:,2].sigmoid()
        return prior,response,sig,adj
    def forward(self,kind,start,now,hist,yhist,noise,future):
        prior,old,_,_=self.step(start)
        est=t.bmm(old,hist.transpose(1,2))
        vv=noise[:,None].square()+.08**2
        ll=-.5*((est-yhist[:,None]).square().sum(-1))/vv
        w=(prior+ll).log_softmax(1) if kind!='static' else prior.log_softmax(1)
        _,u,sig,adj=self.step(now)
        paths=t.bmm(u,future.transpose(1,2))
        return w,prior.log_softmax(1),paths,sig,u,adj,old
    def loss(self,kind,*d):
        target=d[-1]
        w,_,mu,sig,u,adj,old=self(kind,*d[:-1])
        mse=((w.exp()[:,None]@mu).squeeze(1)-target).square().mean()
        e=(mu-target[:,None]).square()
        nll=-t.logsumexp((w-sig.log())[:,:,None]-.5*e/sig[:,:,None].square(),1).mean()
        loss=mse+.015*nll
        if kind in ('spec','joint','static'):
            # Responsibilities depend on fit to the whole observed training trajectory.
            temp=.012
            soft_best=-temp*(t.logsumexp(-e.mean(2)/temp,1)-math.log(4)).mean()
            loss=loss+.45*soft_best
        if kind in ('time','joint','static'):
            # Early response is constrained, late rebound allowed. No forced pairwise distance.
            def early(q):return (q[:,:,:2]-self.ref[None,:,:2]).square().mean()
            smooth=t.diff(adj,n=2,dim=2).square().mean()
            loss=loss+.06*(early(u)+early(old))+.02*smooth
        return mse,loss
def fit(kind,initial,tr,va,seed,smoke=False):
    m=copy.deepcopy(initial)
    opt=t.optim.AdamW(m.parameters(),lr=.002,weight_decay=.001)
    rng=t.Generator().manual_seed(seed)
    curve=[];best=float('inf')
    for ep in range(1 if smoke else 16):
        if ep==11:opt.param_groups[0]['lr']*=.25
        for i in t.randperm(len(tr[0]),generator=rng).split(320):
            opt.zero_grad(set_to_none=True)
            loss=m.loss(kind,*[x[i] for x in tr])[1]
            loss.backward();t.nn.utils.clip_grad_norm_(m.parameters(),1.)
            opt.step()
            if smoke:break
        with t.no_grad():
            v=m.loss(kind,*va)[0].item()
        assert math.isfinite(v)
        curve.append(v)
        if v<best:best=v;state=copy.deepcopy(m.state_dict());be=ep+1
    m.load_state_dict(state);m.eval()
    return m,dict(epoch=be,validation=curve)
@t.no_grad()
def evaluate(models,part,seed,banks,dev):
    datax,arr,n=data(banks,part,seed,dev)
    with np.load(OLD/f'pred{seed}.npz') as src:
        for k,a in arr.items():assert np.array_equal(a,src[part+'_'+k])
    for k,m in models.items():
        store={}
        for i in t.arange(len(datax[0])).split(1024):
            w,p,u,sd,kernel,_,_=m(k,*[x[i] for x in datax])
            a=w.exp();pr=p.exp()
            mean=(a[:,None]@u).squeeze(1)
            var=(a[:,:,None]*((u-mean[:,None]).square()+sd[:,:,None].square())).sum(1)
            z=dict(path=u.view(-1,4,3,8),w=a,prior_w=pr,var=var.reshape(-1,3,8),
                   prior=(pr[:,None]@u).reshape(-1,3,8),equal=u.mean(1).view(-1,3,8),
                   kernel=kernel,main=mean.view(-1,3,8))
            for name,v in z.items():store.setdefault(name,[]).append(v.cpu().numpy())
        for name,vs in store.items():
            x=np.concatenate(vs)
            arr[k+('_'+name if name!='main' else '')]=x.reshape(16,n,*x.shape[1:])
        arr[k+'_shuffle']=(np.roll(arr[k+'_w'],1,axis=1)[...,None,None]*arr[k+'_path']).sum(2)
        np.testing.assert_allclose((arr[k+'_w'][...,None,None]*arr[k+'_path']).sum(2),arr[k],atol=2e-5)
        if k=='static':np.testing.assert_allclose(arr[k],arr[k+'_prior'],atol=2e-5)
    assert all(np.isfinite(v).all() for v in arr.values())
    return {part+'_'+k:v for k,v in arr.items()}
def run(seed,banks,dev,smoke=False):
    t.manual_seed(seed)
    t0=time.time()
    tr,va=[data(banks,p,seed,dev) for p in ('train','select')]
    initial=Heads().to(dev)
    models={};results={}
    for kind in KINDS:
        m,meta=fit(kind,initial,tr,va,seed,smoke)
        print(seed,kind,meta['epoch'],min(meta['validation']),round(time.time()-t0,1),flush=True)
        if not smoke:t.save(m.state_dict(),OUT/f'{kind}{seed}.pt')
        models[kind]=m;results[kind]=meta
    if smoke:return
    arrays={}
    for part in ('val','test'):
        arrays.update(evaluate(models,part,seed,banks,dev))
    np.savez(OUT/f'pred{seed}.tmp.npz',**arrays)
    (OUT/f'pred{seed}.tmp.npz').replace(OUT/f'pred{seed}.npz')
    res=dict(seed=seed,params=sum(v.numel() for v in initial.parameters()),device=dev,models=results,
             seconds=time.time()-t0,sha256={p.name:sha(p) for p in (H/'scenarios.py',H/'train.py',H/'features.py',OLD/f'single{seed}.pt',OLD/f'pred{seed}.npz')})
    (OUT/f'fit{seed}.json').write_text(json.dumps(res,indent=2))
    print('done',seed,round(time.time()-t0,1),flush=True)
if __name__=='__main__':
    t.set_num_threads(2);t.backends.cuda.matmul.allow_tf32=False
    dev='cuda' if t.cuda.is_available() else 'cpu'
    print('starting',dev,flush=True)
    banks={p:bank(p) for p in ['old','recent']}
    for s in sys.argv[1:]:
        if s.isdigit():run(int(s),banks,dev,'--smoke' in sys.argv)
