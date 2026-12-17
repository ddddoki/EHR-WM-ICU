"""Fit the evidence gate, a shared historical residual, and conditional scales."""
import os,sys,copy,time,csv
import numpy as np
import torch as t
from torch import nn
from torch.nn import functional as F
from features import P,OLD,EVID,history,HOME
t.set_num_threads(2)
dev='cpu' if '--cpu' in sys.argv else 'cuda'
if dev=='cuda':
    assert t.cuda.device_count()==1
    t.backends.cuda.matmul.allow_tf32=False
tic=time.monotonic()
def log(*a):print(round(time.monotonic()-tic,2),*a,flush=True)
def T(a):return t.as_tensor(a,dtype=t.float32,device=dev)
def ar(x):return x.detach().cpu().numpy()
def net(n,m):
    z=nn.Sequential(nn.Linear(n,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,m)).to(dev)
    nn.init.zeros_(z[-1].bias);nn.init.normal_(z[-1].weight,std=.01)
    return z
def std(z,tr):
    a=z[tr].mean(0);s=z[tr].std(0).clamp_min(1e-3)
    return ((z-a)/s).clamp(-5,5),a,s
def integrate(mu,w):
    return (mu*w[:,:,None]).sum(1)
def run(seed,hist,info,q,smoke):
    log('start',seed,dev);t.manual_seed(seed)
    f=np.load(OLD/'events.npz');part=f['part'];pid=f['pid']
    nt=int(np.sum(part<2)); assert (part[nt:]==2).all()
    y=T(f['y'][:nt]); mask=y.isfinite().float()
    elig=ar(mask[:,3:].sum(1))>0
    y=y.nan_to_num()
    mask[:,:3]=0; mask/=mask.sum(1,keepdim=True).clamp_min(1)
    tr,va=[np.flatnonzero((part[:nt]==k)&elig) for k in (0,1)]
    assert len(tr)==42898 and len(va)==767 and not np.intersect1d(pid[tr],pid[va]).size
    pw=T(np.zeros(nt))
    for i in (tr,va):
        _,ix,c=np.unique(pid[i],return_inverse=True,return_counts=True)
        pw[i]=T(len(i)/len(c)/c[ix])
    old=np.load(EVID/'private'/f'pred{seed}.npz')
    mu0,pre,post,rawvar=[T(old['full_'+k]) for k in ('mu','prior','w','var')]
    # Cache at the origin only. The future schedule enters only the frozen dose response.
    z=np.load(OLD/f'cache{seed}.npz')['p'][:,1]
    X,loc,scale=std(t.cat([T(hist),T(z),pre,rawvar[:,[0,7]].log()],1),tr)
    L,lloc,lscale=std(t.cat([T(info),post-pre],1),tr)
    Xg=t.cat([X,L],1)
    active=q[tr]>0
    q25=float(np.quantile(q[tr][active],.25))
    cap=T(q/(q+q25))
    physical=T(q**2/(1+q**2))
    mean_model=net(X.shape[1],2);gate_model=net(Xg.shape[1],1);scale_model=net(Xg.shape[1],2)
    states=dict(loc=loc,scale=scale,lloc=lloc,lscale=lscale,q25=q25)
    rows=[]
    def train(kind,model,objective,select):
        opt=t.optim.AdamW(model.parameters(),lr=.002,weight_decay=.015)
        best=np.inf;epoch=0
        for ep in range(1 if smoke else 18):
            if ep==12:opt.param_groups[0]['lr']*=.25
            order=np.random.default_rng(seed*100+ep).permutation(tr)
            model.train()
            for j in range(0,len(order),2048):
                i=order[j:j+2048];opt.zero_grad(set_to_none=True)
                loss=(objective(i)*pw[i]).mean()
                loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                if smoke:break
            model.eval()
            with t.no_grad():score=float((select(va)*pw[va]).mean())
            assert np.isfinite(score)
            rows.append(dict(seed=seed,stage=kind,epoch=ep+1,selection_score=score))
            if score<best:
                best=score;epoch=ep+1;params=copy.deepcopy(model.state_dict())
        model.load_state_dict(params)
        states[kind]=params
        log(seed,kind,'best',epoch,round(best,6))
    a=t.linspace(0,1,8,device=dev);basis=t.stack([1-a,a])
    def shift(i):return .30*(mean_model(X[i]).tanh()@basis)
    def avg(v,i):return (v*mask[i]).sum(1)
    prior0=integrate(mu0,pre)
    def mean_error(i):return (prior0[i]+shift(i)-y[i]).abs()
    train('trend',mean_model,lambda i:avg(t.sqrt(mean_error(i)**2+.09**2),i),
          lambda i:15*avg(mean_error(i),i))
    with t.no_grad():
        mu=mu0+shift(slice(None))[:,None]
        u=integrate(mu,pre);v=integrate(mu,post)
        # A decision target, not a mechanism label. Stop gradients to the mean head.
        def score(x):return (15*(x[:nt]-y).abs()*mask).sum(1)
        gain=score(u)-score(v)
    def gate(i):return cap[i]*t.sigmoid(gate_model(Xg[i]).squeeze(1)/.5)
    def gate_loss(i):
        logits=gate_model(Xg[i]).squeeze(1)
        wt=gain[i].abs().clamp_max(.5)*cap[i]
        return 50*wt*F.binary_cross_entropy_with_logits(logits,(gain[i]>0).float(),reduction='none')
    def gate_eval(i):
        estimate=u[i]+gate(i)[:,None]*(v[i]-u[i])
        return 15*avg((estimate-y[i]).abs(),i)
    train('gate',gate_model,gate_loss,gate_eval)
    with t.no_grad():
        r=gate(slice(None))
        def mix(a):return pre+a[:,None]*(post-pre)
        adaptive=mix(r)
        fixedq=mix(physical)
        assert (r[T(q)==0]==0).all()
        assert (adaptive[T(q)==0]==pre[T(q)==0]).all()
    def var(i):
        return rawvar[i]*(1.4*(scale_model(Xg[i]).tanh()@basis)).exp()
    def nll(i):
        vv=var(i)[:,None].clamp_min(1e-6)
        e=mu[i]-y[i,None,:]
        density=adaptive[i].clamp_min(1e-12).log()[:,:,None]-.5*(vv.log()+e.square()/vv)
        return avg(-t.logsumexp(density,dim=1),i)
    train('scale',scale_model,nll,nll)
    with t.no_grad():
        vv=var(slice(None))
        out=dict(mu=mu,prior=pre,always=post,adaptive=adaptive,physical=fixedq,
                 strength=T(q),gate=r,var=vv,rawvar=rawvar)
        assert all(t.isfinite(v).all() for v in out.values()) and (vv>0).all()
        assert all((out[k]>=0).all() for k in ('prior','always','adaptive','physical'))
        assert (mu-mu0-(mu-mu0)[:,:1]).abs().max()<1e-5
        count=sum(p.numel() for m in (mean_model,gate_model,scale_model) for p in m.parameters())
        log('trainable',count,'train',len(tr),'validation',len(va),'gate_cap_half',round(q25,5))
        if not smoke:
            t.save(states,P/f'learned{seed}.pt')
            np.savez(P/f'pred{seed}.tmp.npz',b=old['full_b'],**{k:ar(z) for k,z in out.items()})
            (P/f'pred{seed}.tmp.npz').replace(P/f'pred{seed}.npz')
        return rows
if __name__=='__main__':
    P.mkdir(mode=0o700,exist_ok=True)
    h,i,q=history()
    rows=[]
    for s in sys.argv[1:]:
        if s.isdigit():rows.extend(run(int(s),h,i,q,'--smoke' in sys.argv))
    if '--smoke' not in sys.argv:
        with (HOME/'learning.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    log('complete',dev)
