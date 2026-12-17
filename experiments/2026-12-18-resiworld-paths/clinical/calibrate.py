"""Train conditional path heads using fixed ResiWorld patient states.
All time units in minutes, MAP normalized by 15 mmHg. No clinical IDs are exported.
"""
import argparse,os,sys,time,json,copy
from pathlib import Path
os.umask(0o077)
import numpy as np
import torch as t
from torch import nn
from torch.nn import functional as F
t.set_num_threads(2)
parser=argparse.ArgumentParser()
parser.add_argument('--private',type=Path,required=True)
parser.add_argument('--gpu',action='store_true')
parser.add_argument('--seed',type=int,required=True)
parser.add_argument('--smoke',action='store_true')
args=parser.parse_args()
dev='cuda' if args.gpu else 'cpu'
seed=args.seed
root=args.private
tic=time.time()
def log(*s):print(round(time.time()-tic,2),*s,flush=True)
def T(v):return t.as_tensor(v,dtype=t.float32,device=dev)
def tod(value):return value.detach().cpu().numpy()
def slices(n,B=2048):return (slice(i,i+B) for i in range(0,n,B))
tau=T([15,15,30,30,60,60,120,120])
rho=T([0,10,45,90])[:,None]
def kernel(age):
    a=age.clamp_min(0)[...,None,None]
    exp=(-a/tau).exp()
    return t.where(rho==0,1-exp,1-(tau*exp-rho*(-a/rho.clamp_min(1)).exp())/(tau-rho))
def pw(v):
    _,j,n=np.unique(v,return_counts=True,return_inverse=True)
    return (len(v)/len(n)/n[j]).astype('f')
def response(p,u,h,u0,starts):
    """Return MAP reference at constant NE, direct factual forecast, and four unit-gain responses."""
    beta=p[:,12:].softmax(1)
    k=(kernel(h[:,:,None]-starts[:,None])*beta[:,None,None,None]).sum(-1)
    u=u.clamp(0,15)
    c=t.diff(u[:,:,1],dim=1,prepend=t.zeros_like(u[:,:1,1]))
    du=t.diff(u[:,:,0],dim=1,prepend=u0[:,None])
    signals=(du[:,None,:,None]*k).sum(2).transpose(1,2)
    decay=((-h[:,:,None]/tau).exp()*beta[:,None]).sum(-1)
    ref=p[:,1:2]*decay+(p[:,3:4]+p[:,6:7]*u0[:,None])*(1-decay)
    ref=ref+p[:,7:8]*(k[:,:,:,0]*c[:,None]).sum(2)
    return ref,ref+p[:,6:7]*signals[:,0],signals
def features(x,a,p):
    n=len(x)
    # x = MAP, NE, co, last jump, jump age, MAP mask, measurement age, record count, unknown dose
    u0=x[:,-1,1].clamp(0,15)
    old=x[:,-5,1].clamp(0,15)
    age=T(np.arange(1,9)*30)[None].expand(n,-1)
    ref,base,k=response(p[:,1],a,age,u0,age-30)
    # Reconstruct the available historical action changes within each half-hour bin.
    z=x[:,-4:]
    end=age[:,:4]
    t_obs=end-(z[:,:,6]*1440).clamp(0,30)
    starts=end-(z[:,:,4]*1440).clamp(0,30)
    dx=x[:,-4:,1]-x[:,-5:-1,1]
    valid_history=(x[:,-5:,8]==0).all(1)&(t.diff(x[:,-5:,2],dim=1).abs()<1e-5).all(1)
    nonzero=(dx.abs()>1e-5)
    stamp=(z[:,:,4]*1440<=30.0001)&(z[:,:,3].abs()>1e-5)
    valid_history&=t.where(nonzero,stamp&((z[:,:,3]-dx).abs()<1.e-4),~stamp).all(1)
    mask=(z[:,:,5]>0)&(z[:,:,7]>0)&(z[:,:,6]*1440<30-1e-3)&valid_history[:,None]
    histref,_,kh=response(p[:,0],z[:,:,1:3],t_obs,old,starts)
    # Co-pressor is constant when eligible and starts at time zero like in the factual reference.
    b=p[:,0,12:].softmax(1)
    co_bias=((kernel(t_obs)[:,:,0]-kernel(t_obs-starts[:,:1])[:,:,0])*b[:,None]).sum(-1)
    histref=histref+co_bias*p[:,0,7:8]*z[:,:1,2].clamp(0,15)
    target=z[:,:,0]-histref
    # Shared, branch-independent MAP uncertainty. No variance head can absorb replay differences.
    std=(.05+F.softplus(p[:,0,[9,11]])).square().sum(-1).sqrt().clamp(.35,2)
    wt=mask*(T(np.arange(-3,1))/4).exp()[None]/std[:,None].square()
    return dict(ref=ref,base=base,k=k,kh=kh,err=target,wt=wt,
                hold_stop=(kernel(age)*p[:,1,12:].softmax(1)[:,None,None]).sum(-1).transpose(1,2)*u0[:,None,None],
                f=t.cat([p,t.stack([old,u0],1)[:,:,None]],2),g=p[:,:,6])
def encode(x,a,p):
    tmp={}
    for sl in slices(len(x),1024):
        for k,v in features(x[sl],a[sl],p[sl]).items():tmp.setdefault(k,[]).append(v)
    return {k:t.cat(v) for k,v in tmp.items()}
class PathHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(21,48),nn.SiLU(),nn.Linear(48,12))
        nn.init.zeros_(self.encoder[-1].weight)
        nn.init.zeros_(self.encoder[-1].bias)
    def forward(self,d):
        z=self.encoder(d['f'])
        prior=z[:,0,:4]
        # A small bounded correction to the patient model's signed NE gain.
        g=d['g'][:,:,None]+.18*t.tanh(z[:,:,4:8])
        mix=(z[:,:,8:]-1.4).sigmoid()
        def dynamic(k,j):
            return g[:,j,:,None]*(k[:,0:1]+mix[:,j,:,None]*(k-k[:,0:1]))
        replay=dynamic(d['kh'],0)
        ll=-.5*((d['err'][:,None]-replay).square()*d['wt'][:,None]).sum(-1)
        alpha=(prior+ll).softmax(1)
        mu=d['ref'][:,None]+dynamic(d['k'],1)
        return mu,alpha,prior,mix,dynamic(d['hold_stop'],1)
def auxiliary(d,y,observed):
    """Soft teacher from normalized temporal alignment after a recorded dose adjustment.
    Neither labels nor future observations are presented to the inference network.
    """
    w=observed[:,None].float()
    def center(v):return (v-(v*w).sum(2,keepdim=True)/w.sum(2,keepdim=True).clamp_min(1))*w
    r=center((y-d['ref'])[:,None].clamp(-2,2))
    k=center(d['k'])
    sim=(r*k).sum(2)/(r.square().sum(2)+.04).sqrt()/(k.square().sum(2)+.01).sqrt()
    score=(sim*5.).softmax(1)
    useful=(observed.sum(1)>=2)&(k.square().sum((1,2))>.01)
    return score,useful.float()
def task(m,d,arm):
    mu,a,prior,mix,_=m(d)
    diff=mu-d['y'][:,None]
    w=d['obs'].float()
    wm=w[:,3:]/w[:,3:].sum(1,keepdim=True).clamp_min(1)
    mae=(((diff*a[:,:,None]).sum(1)[:,3:]).abs()*wm).sum(1)
    def hub(v):
        ab=v.abs()
        return t.where(ab<1/3,1.5*v.square(),ab-1/6)
    avgerr=(diff*a[:,:,None]).sum(1)
    loss=(hub(avgerr[:,3:])*wm).sum(1)
    if arm in ('supervised','both'):
        wp=w/w.sum(1,keepdim=True).clamp_min(1)
        q=d['teacher']
        per=(hub(diff)*wp[:,None]).sum(2)
        aux=(q*per).sum(1)-.15*(q*prior.log_softmax(1)).sum(1)
        loss=loss+.5*d['use']*aux
    if arm in ('clock','both'):
        # Require each lagged branch to approach its assigned analytical temporal filter.
        loss=loss+.1*(1-mix[:,:,1:]).square().mean((1,2))
    return (loss*d['pw']).mean(),mae
def select(d,i):return {k:v[i] for k,v in d.items()}
def fit(d,tr,va,arm):
    t.manual_seed(seed)
    m=PathHead().to(dev)
    opt=t.optim.AdamW(m.parameters(),lr=.004,weight_decay=.001)
    best=np.inf
    curve=[]
    with t.no_grad():valid=select(d,va)
    for e in range(1 if args.smoke else 15):
        if e==10:opt.param_groups[0]['lr']=.001
        m.train()
        ix=np.random.default_rng(seed*1000+e+1).permutation(tr)
        for sl in slices(len(ix),2048):
            batch=select(d,ix[sl])
            opt.zero_grad(set_to_none=True)
            task(m,batch,arm)[0].backward()
            nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        m.eval()
        with t.no_grad():score=float((task(m,valid,arm)[1]*valid['pw']).mean()*15)
        curve.append(score)
        if score<best:
            best=score;state=copy.deepcopy(m.state_dict());ep=e+1
    m.load_state_dict(state)
    log(arm,'validation',best,ep)
    return m,dict(epoch=ep,curve=curve)
def run():
    inp=np.load(root/'events.npz')
    part=inp['part'];pid=inp['pid'];y=T(inp['y']);x=T(inp['x']);a=T(inp['a'])
    p=T(np.load(root/f'cache{seed}.npz')['p'])
    assert not np.intersect1d(pid[part==0],pid[part==1]).size
    idx=np.flatnonzero(part!=2);te=np.flatnonzero(part==2)
    if args.smoke:idx=np.r_[idx[:2048],idx[-300:]];te=te[:256]
    train=part[idx]==0
    ok=tod(y[idx,3:].isfinite().any(1))
    tr,va=np.flatnonzero(train&ok),np.flatnonzero((~train)&ok)
    d=encode(x[idx],a[idx],p[idx])
    loc=d['f'][tr].mean((0,1));scale=d['f'][tr].std((0,1)).clamp_min(.01)
    d['f']=((d['f']-loc)/scale).clamp(-5,5)
    d['y']=y[idx].nan_to_num()
    d['obs']=y[idx].isfinite()
    d['teacher'],d['use']=auxiliary(d,d['y'],d['obs'])
    d['pw']=T(np.zeros(len(idx)))
    for ids in [tr,va]:d['pw'][ids]=T(pw(pid[idx][ids]))
    log(seed,dev,len(tr),len(va),'with shape target',int(d['use'][tr].sum()))
    meta=dict(n_train=len(tr),n_patients=len(np.unique(pid[idx][tr])),n_select=len(va),
              n_shape=int(d['use'][tr].sum()),n_valid_patients=len(np.unique(pid[idx][va])),arms={})
    models={}
    for arm in ['off','supervised','clock','both']:
        models[arm],meta['arms'][arm]=fit(d,tr,va,arm)
    if args.smoke:return
    with t.no_grad():
        # No test labels passed into feature generation, training, monitoring or checkpoint choice.
        d=encode(x[te],a[te],p[te])
        d['f']=((d['f']-loc)/scale).clamp(-5,5)
        z=dict(base=tod(d['base']),valid=tod((d['wt']>0).sum(1)),excited=tod(d['kh'].abs().amax((1,2))>1e-5))
        for arm,m in models.items():
            mu,alpha,prior,gates,con=m(d)
            for k,v in dict(mu=mu,w=alpha,prior=prior.softmax(1),gates=gates,contrast=con).items():
                z[arm+'_'+k]=tod(v)
            t.testing.assert_close(alpha[d['wt'].sum(1)==0],prior.softmax(1)[d['wt'].sum(1)==0])
            t.save(dict(model=m.state_dict(),loc=loc,scale=scale),root/f'head{seed}_{arm}.pt')
    assert all(np.isfinite(v).all() for v in z.values())
    np.savez(root/f'paths{seed}.npz',**z)
    (root/f'train{seed}.json').write_text(json.dumps(meta,indent=2))
    log('finished',seed)
if __name__=='__main__':run()
