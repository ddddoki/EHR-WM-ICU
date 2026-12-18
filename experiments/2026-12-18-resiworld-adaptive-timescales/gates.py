"""Frozen-head gating. No test plans or outcomes enter Gate.forward."""
from prepare import (P,OUT,EQ,HERE,SRC,META,OLD,SEEDS,TESTS,DESIGN,setup,load,tr)
import torch as t, numpy as np
from torch import nn
import time,copy,json
CANDIDATES=['global_soft','global_sparse','dense','sparse']
def sparsemax(a):
    a=a-a.amax(-1,keepdim=True)
    s=a.sort(descending=True,dim=-1).values
    c=s.cumsum(-1)-1
    j=t.arange(1,5,dtype=a.dtype,device=a.device)
    k=(s*j>c).sum(1,keepdim=True).clamp(min=1)
    return (a-c.gather(1,k-1)/k).clamp_min(0)
def combine(weights,paths):
    return (weights[:,None]@paths).squeeze(1)
class Gate(nn.Module):
    def __init__(self,d,name):
        super().__init__()
        self.sparse=name.endswith('sparse')
        self.offset=nn.Parameter(t.zeros(4))
        self.log_scale=nn.Parameter(t.zeros(()))
        if name.startswith('global'):self.net=None
        else:
            self.net=nn.Sequential(nn.Linear(d,32),nn.SiLU(),nn.Linear(32,4))
            nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
    def delta(self,x):
        return self.net(x) if self.net is not None else x.new_zeros((len(x),4))
    def forward(self,w,x,shift=None):
        u=self.delta(x) if shift is None else shift
        a=self.log_scale.clamp(-2,2).exp()*w + self.offset + u
        return sparsemax(a*.25) if self.sparse else a.softmax(1)
def checked(q):
    assert t.isfinite(q).all() and (q>=0).all()
    t.testing.assert_close(q.sum(1),t.ones(len(q)),rtol=0,atol=2e-5)
    return q
def get(part,seed):
    with np.load(P/f'{part}.npz') as a, np.load(P/f'{part}_{seed}.npz') as b:
        f={k:t.from_numpy(a[k]) for k in a.files}
        f.update({k:t.from_numpy(b[k]) for k in b.files})
    return f
@t.no_grad()
def extract(f,m):
    start,now=f['z'].unbind(1)
    h,y,sd=f['hist'],f['yh'],f['sd']
    w,p,u,_,_,_,old=m('joint',start,now,h,y,sd,f['future'])
    residual=(old@h.transpose(1,2)-y[:,None])/(sd[:,None,None]**2+.08**2).sqrt()
    # One shared correction across plans. No future inputs in the feature construction.
    x=t.cat((now,y,sd[:,None],h[:,0,:4],residual.flatten(1),w.exp()),1)
    if not h.abs().any():t.testing.assert_close(w,p,rtol=2e-5,atol=2e-5)
    return w,x,u
def fit(name,dev,sel,seed):
    w,x,u,y=dev
    a,b,c,d=sel
    t.manual_seed(seed)
    gate=Gate(x.shape[1],name)
    opt=t.optim.AdamW(gate.parameters(),lr=.003,weight_decay=.001)
    rng=t.Generator().manual_seed(seed)
    best=float('inf');losses=[]
    for ep in range(25):
        if ep>0:
            if ep==18:opt.param_groups[0]['lr']*=.25
            for ix in t.randperm(len(x),generator=rng).split(320):
                opt.zero_grad(set_to_none=True)
                weight=gate(w[ix],x[ix])
                loss=(combine(weight,u[ix])-y[ix]).square().mean()
                loss.backward()
                t.nn.utils.clip_grad_norm_(gate.parameters(),1.)
                opt.step()
        with t.no_grad():
            s=float((combine(checked(gate(a,b)),c)-d).square().mean())
        assert np.isfinite(s)
        losses.append(s)
        if s<best:best=s;chosen=ep;state=copy.deepcopy(gate.state_dict())
    gate.load_state_dict(state);gate.eval().requires_grad_(False)
    return gate,dict(params=sum(r.numel() for r in gate.parameters()),epoch=chosen,validation=losses,
                     scale=float(gate.log_scale.clamp(-2,2).exp()),offset=gate.offset.tolist())
def train_all():
    # Hold out every test panel until all gates and feature statistics are fixed.
    for seed in SEEDS:
        source=EQ/f'E_{seed}.pt'
        m=load(tr.Heads(),source)
        splits=[]
        for part in ('fit','choose'):
            f=get(part,seed)
            w,x,u=extract(f,m)
            if not splits:
                mu=x.mean(0);sd=x.std(0).clamp_min(.01)
            splits.append((w,((x-mu)/sd).clamp(-6,6),u,f['y']))
        save={'mu':mu,'sd':sd}
        info=dict(seed=seed,torch=str(t.__version__),numpy=np.__version__,device='cpu',
                  head_sha=tr.sha(source),encoder_sha=tr.sha(OLD/f'single{seed}.pt'),
                  pair_sha=tr.sha(EQ/f'D0_45_{seed}.pt'),gru_sha=tr.sha(OLD/f'gru{seed}.pt'),
                  script_sha={q.name:tr.sha(q) for q in (HERE/'PROTOCOL.md',HERE/'gates.py',HERE/'prepare.py',SRC/'scenarios.py',SRC/'train.py')})
        for name in CANDIDATES:
            g,meta=fit(name,*splits,seed)
            info[name]=meta;save[name]=g.state_dict()
            print(seed,name,meta['epoch'],min(meta['validation']),flush=True)
        t.save(save,P/f'gate{seed}.pt')
        (OUT/f'fit{seed}.json').write_text(json.dumps(info,indent=2)+'\n')
@t.no_grad()
def infer(part,seed):
    f=get(part,seed)
    m=load(tr.Heads(),EQ/f'E_{seed}.pt')
    w,x,u=extract(f,m)
    y=f['y']
    assert u.shape==(len(x),4,24)
    # Change every future dose. The gate inputs and replay logits must not change.
    ww,xx,_=extract(dict(f,future=t.zeros_like(f['future'])),m)
    assert t.equal(w,ww) and t.equal(x,xx)
    base=w.exp()
    picked=base.topk(2,dim=1).indices
    top=t.zeros_like(base).scatter_(1,picked,base.gather(1,picked))
    q={'E':base,'raw_sparse':sparsemax(.25*w),'top2':top/top.sum(1,keepdim=True)}
    save=t.load(P/f'gate{seed}.pt',map_location='cpu',weights_only=True)
    x=((x-save['mu'])/save['sd']).clamp(-6,6)
    for name in CANDIDATES:
        g=Gate(x.shape[1],name)
        g.load_state_dict(save[name]);g.eval()
        q[name]=g(w,x)
        if name=='sparse':
            delta=g.delta(x)
            calibrated=g.log_scale.clamp(-2,2).exp()*w+g.offset
            t.testing.assert_close(q[name],sparsemax(.25*(calibrated+delta)))
    pred={k:combine(checked(v),u).reshape(-1,3,8) for k,v in q.items()}
    dm=load(tr.Heads(),EQ/f'D0_45_{seed}.pt')
    wd,_,ud=extract(f,dm)
    pred['pair']=combine(wd.exp(),ud).reshape(-1,3,8)
    pred['GRU']=f['GRU']
    if part=='original':
        with np.load(EQ/f'pred{seed}.npz') as arch:
            for k,key in [('pair','D0_45'),('E','E'),('GRU','GRU')]:
                np.testing.assert_allclose(pred[k].numpy(),arch[key].reshape(y.shape),atol=3e-6,rtol=1e-5)
    payload={k:v.numpy() for k,v in pred.items()}
    payload.update({'weight_'+k:v.numpy() for k,v in q.items()})
    payload.update(delta=delta.numpy(),calibrated=calibrated.numpy(),paths=u.numpy())
    assert all(np.isfinite(q).all() for q in payload.values())
    np.savez(P/f'output_{part}_{seed}.npz',**payload)
if __name__=='__main__':
    setup();tic=time.time()
    train_all()
    print('training complete',round(time.time()-tic,1),flush=True)
    for part in TESTS:
        for seed in SEEDS:infer(part,seed)
        print('inference',part,round(time.time()-tic,1),flush=True)
    print('gates complete',flush=True)
