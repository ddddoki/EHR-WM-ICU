"""Clinical replay. Shared conditioning and future plans are identical across arms."""
from pathlib import Path
import os,sys,copy,json,time,hashlib
import numpy as np
import torch as t
from torch import nn
from torch.nn import functional as F
from evidence import OLD,P,H
os.umask(0o077)
t.set_num_threads(2)
cpu='--cpu' in sys.argv
dev='cpu' if cpu else 'cuda'
if not cpu:assert t.cuda.is_available()
t.backends.cuda.matmul.allow_tf32=False
arms=('fixed','coarse','aligned','noise','full')
extras=('coarse','aligned','noise','extended','filtered','rounded')
tic=time.monotonic()
def log(*s):print(round(time.monotonic()-tic,1),*s,flush=True)
def T(x):return t.as_tensor(x,device=dev,dtype=t.float32)
def ar(x):return x.detach().cpu().numpy()
def slices(n,b=2048):return (slice(i,i+b) for i in range(0,n,b))
def weights(p):
    _,ix,n=np.unique(p,return_inverse=True,return_counts=True)
    return T(len(p)/len(n)/n[ix])
def make(x,a,p):
    # p is the unchanged patient head at -2h and at the landmark. Never given future MAP.
    z=p[:,1]; beta=z[:,12:].softmax(1)
    age=t.arange(1,9,device=dev)*30.
    tau=T([15,15,30,30,60,60,120,120])
    rho=T([0,10,45,90])[:,None]
    lag=(age[:,None]-age+30).relu()[:,:,None,None]
    k=1-(tau*t.exp(-lag/tau)-rho*t.exp(-lag/rho.clamp_min(1)))/(tau-rho)
    k=t.einsum('ijpq,bq->bpij',k,beta)
    u0=x[:,-1,1].clamp(0,15)
    a=a.clamp(0,15)
    dose=t.diff(a,dim=1,prepend=t.zeros_like(a[:,:1]))
    eff=t.bmm(k[:,0],dose)
    decay=t.exp(-age[:,None]/tau)@beta.T
    base=z[:,1:2]*decay.T+z[:,3:4]*(1-decay.T)+(eff*z[:,None,6:8]).sum(2)
    # Each causal dose path is relative to holding the current dose.
    nu=t.diff(a[:,:,0].log1p(),dim=1,prepend=u0.log1p()[:,None])
    resp=(k*nu[:,None,None,:]).sum(3)
    contrast=k[:,:,:,0]*u0.log1p()[:,None,None]
    vel=x[:,-12:,0]
    aux=t.stack([vel[:,-1],vel.mean(1),vel.std(1),vel[:,-4:].mean(1),vel[:,-1]-vel[:,-4],
        x[:,-1,6],x[:,-12:,7].mean(1),u0.log1p(),x[:,-1,2],x[:,-1,4]],1)
    feat=t.cat([z,aux],1)
    proc,meas=(.05+F.softplus(z[:,[9,11]])).square().split(1,1)
    v=meas+proc*(1-decay.T.square()).clamp_min(.01)
    return dict(f=feat,base=base,resp=resp,contrast=contrast,var=v)
class Head(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.nn=nn.Sequential(nn.Linear(n,64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,48),nn.SiLU(),nn.Linear(48,13))
        nn.init.zeros_(self.nn[-1].bias)
        nn.init.normal_(self.nn[-1].weight,std=.01)
    def forward(self,d,arm):
        z=self.nn(d['f'])
        prior=z[:,:4]
        ll=0 if arm=='fixed' else d[arm]
        w=(prior+ll).softmax(1)
        # Dose increments change the lagged response. Each branch has a learned
        # log-dose sensitivity around the historical train-only population gain.
        gains=d['g0']+.38*z[:,4:8].tanh()
        mean_gain=.32*z[:,8:9].tanh()
        slow=1-t.exp(-t.arange(1,9,device=z.device)/3.)
        trend=.24*(z[:,9:10].tanh()*(1-slow)+z[:,10:11].tanh()*slow)
        bend=.12*z[:,11:12].tanh()*slow*(1-slow)*4
        def shift(k):
            v=k*gains[:,:,None]
            return v-v.mean(1,keepdim=True)+mean_gain[:,:,None]*k.mean(1,keepdim=True)
        # Absolute level and average response stay anchored on the frozen patient forecast.
        mu=(d['base']+trend+bend)[:,None]+shift(d['resp'])
        b=d['hold0'][:,None]+shift(d['contrast'])
        var=d['var']*t.exp(.65*z[:,12:13].tanh())
        return mu,w,prior,b,var
def fit(kind,d,tr,va,seed,initial,smoke):
    t.manual_seed(seed);m=copy.deepcopy(initial)
    opt=t.optim.AdamW(m.parameters(),lr=.0025,weight_decay=.005)
    best=np.inf;vals=[]
    def run(i):
        a={k:d[k][i] for k in ['f','base','resp','contrast','var','g0','hold0',kind,'y','mask','pw'] if k in d}
        u,w,p,b,v=m(a,kind)
        err=u-a['y'][:,None];res=(err*w[:,:,None]).sum(1)
        h=a['mask'][:,3:]
        h=h/h.sum(1,keepdim=True).clamp_min(1)
        ab=res.abs()[:,3:]
        mae=(ab*h).sum(1)
        hub=t.where(ab<.35,.5*ab**2/.35,ab-.175)
        nll=-t.logsumexp(w.clamp_min(1e-12).log()[:,:,None]-.5*(err.square()/v[:,None]+v[:,None].log()),1)
        score=(hub*h).sum(1)+.045*(nll*a['mask']).sum(1)/a['mask'].sum(1).clamp_min(1)
        # Weak path-wise trajectory assignment remains active in every arm.
        e=err.abs().clamp_max(3.)
        e=(e*a['mask'][:,None]).sum(2)/a['mask'].sum(1,keepdim=True).clamp_min(1)
        score=score-.012*t.logsumexp(-e/.12,1)+.001*p.square().mean(1)
        return (score*a['pw']).mean(),15*(mae*a['pw']).mean()
    for ep in range(1 if smoke else 18):
        if ep==12:opt.param_groups[0]['lr']*=.25
        rng=np.random.default_rng(seed*100+ep)
        seq=rng.permutation(tr)
        m.train()
        for sl in slices(len(tr)):
            opt.zero_grad(set_to_none=True)
            loss=run(seq[sl])[0];loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step()
            if smoke:break
        m.eval()
        with t.no_grad():v=float(run(va)[1])
        assert np.isfinite(v);vals.append(v)
        if v<best:best=v;be=ep+1;state=copy.deepcopy(m.state_dict())
    m.load_state_dict(state);log(seed,kind,be,round(best,5))
    return m,dict(epoch=be,curve=vals)
def seed_run(seed,smoke):
    e=np.load(OLD/'events.npz');p=T(np.load(OLD/f'cache{seed}.npz')['p'])
    part=e['part'];pid=e['pid']
    x,a=T(e['x']),T(e['a'])
    evidence=np.load(P/'evidence.npz')
    d={k:T(evidence[k]) for k in set(extras+('full',))}
    feats=[make(x[i],a[i],p[i]) for i in slices(len(x))]
    d.update({k:t.cat([b[k] for b in feats]) for k in feats[0]})
    del feats
    gain=json.loads((H/'evidence_summary.json').read_text())['log_dose_gain']
    d['g0']=T(np.full((len(x),1),gain/15))
    d['hold0']=d['contrast'][:,0]*p[:,1,6:7]*x[:,-1,1:2].clamp(0,15)/x[:,-1,1:2].clamp(0,15).log1p().clamp_min(1e-5)
    nt=int((part<2).sum());assert (part[nt:]==2).all()
    y=T(e['y'][:nt])
    valid=ar(y[:,3:].isfinite().any(1))
    tr,va=[np.flatnonzero((part[:nt]==j)&valid) for j in (0,1)]
    assert len(tr)==42898 and len(va)==767 and not np.intersect1d(pid[tr],pid[va]).size
    d['pw']=T(np.zeros(nt))
    for ix in (tr,va):d['pw'][ix]=weights(pid[ix])
    d['y']=y.nan_to_num();d['mask']=y.isfinite().float()
    loc=d['f'][tr].mean(0);scale=d['f'][tr].std(0).clamp_min(.01)
    d['f']=((d['f']-loc)/scale).clamp(-5,5)
    t.manual_seed(seed);initial=Head(len(loc)).to(dev)
    meta=dict(seed=seed,device=dev,n_train=len(tr),n_select=len(va),params=sum(v.numel() for v in initial.parameters()),arms={})
    pred={}
    for k in arms:
        model,meta['arms'][k]=fit(k,d,tr,va,seed,initial,smoke)
        with t.no_grad():
            mu,w,logit,b,var=model(d,k)
            pr=logit.softmax(1)
            if k!='fixed':t.testing.assert_close(w[d[k].abs().sum(1)==0],pr[d[k].abs().sum(1)==0])
            else:t.testing.assert_close(w,pr)
            values={'mu':mu,'w':w,'prior':pr,'b':b,'var':var}
            if k=='full':
                for suffix in extras:values['reroute_'+suffix]=(logit+d[suffix]).softmax(1)
            for name,z in values.items():
                assert t.isfinite(z).all()
                pred[k+'_'+name]=ar(z)
        if not smoke:t.save(dict(params=model.state_dict(),loc=loc,scale=scale),P/f'head{seed}_{k}.pt')
    if smoke:return
    (P/f'fit{seed}.json').write_text(json.dumps(meta,indent=2))
    np.savez(P/f'pred{seed}.tmp.npz',**pred)
    (P/f'pred{seed}.tmp.npz').replace(P/f'pred{seed}.npz')
    log(seed,'complete')
if __name__=='__main__':
    log('start',dev)
    for s in sys.argv[1:]:
        if s.isdigit():seed_run(int(s),'--smoke' in sys.argv)
