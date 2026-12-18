"""Pre-specified, single-factual-action training of residual routing gates."""
from fresh import P,HOME,OLD,OUT,EQ,SEEDS,checked,combine,extract,get,load,tr,pre,sparsemax,start
from torch import nn
import sys,numpy as np,torch as t,copy,json,time

NAMES=('projected','factual','unguarded','soft','temperature','global')
class Residual(nn.Module):
    def __init__(self,d,kind):
        super().__init__();self.kind=kind
        if kind=='global':
            self.delta=nn.Parameter(t.zeros(4))
        else:
            self.net=nn.Sequential(nn.Linear(d,32),nn.SiLU(),nn.Linear(32,1 if kind=='temperature' else 4))
            nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
    def correction(self,x):
        if self.kind=='global':return self.delta.tanh().expand(len(x),4)
        return self.net(x).tanh()
    def route(self,w,r,u):
        if self.kind=='unguarded':r=t.ones_like(r)
        z=r*u
        if self.kind=='soft':out=(w+z).softmax(1)
        elif self.kind=='temperature':out=(w*z.exp()).softmax(1)
        else:out=sparsemax(w.exp()+.25*z)
        return t.where(r==0,w.exp(),out)
    def forward(self,w,r,x):return self.route(w,r,self.correction(x))
def strength(f):
    # Unit-dose reference. Hist contains only pre-origin changes.
    v=f['hist'].abs().amax((1,2)).square()
    return (v/(v+f['sd'].square()))[:,None]
def action_mean(future):
    # Keep all past increments. Average only future increments over training plans.
    assert future.shape[1:]==(8,16)
    changes=t.from_numpy(np.diff(pre.U[3:],axis=1,prepend=1.).astype('f'))
    lag=t.arange(8)[:,None]-t.arange(16)[None]
    expanded=changes[:,lag.clamp_min(0)]
    bar=t.where(lag>=0,expanded.mean(0),future)
    return bar,lag,expanded
@t.no_grad()
def make(seed,part,model,norm=None):
    f=get(part,seed)
    w,x,u=extract(f,model)
    if norm is None:norm=(x.mean(0),x.std(0).clamp_min(.01))
    x=((x-norm[0])/norm[1]).clamp(-6,6)
    bar,lag,plans=action_mean(f['future'])
    # Kernel convolution is linear in the dose increments. B needs no other outcome.
    kernel=model.step(f['z'][:,1])[1]
    ub=t.bmm(kernel,bar.transpose(1,2))
    direct=t.where(lag>=0,plans[None],f['future'][:6,None])
    brute=t.einsum('nkl,nahl->nkah',kernel[:6],direct).mean(2)
    t.testing.assert_close(ub[:6],brute,rtol=3e-5,atol=2e-6)
    assert ((f['future'][:,0,0]<0)&(f['future'][:,0,0]>=-1)).all()
    centered=u-ub
    target=f['y']-combine(w.exp(),ub)
    t.testing.assert_close(combine(w.exp(),centered)-target,combine(w.exp(),u)-f['y'],atol=3e-6,rtol=1e-5)
    return (w,strength(f),x,u,f['y'],centered,target),norm
def fit(seed,kind,dev,sel):
    t.manual_seed(seed)
    m=Residual(dev[2].shape[1],kind)
    opt=t.optim.AdamW(m.parameters(),lr=.0015,weight_decay=.001)
    rng=t.Generator().manual_seed(seed)
    pred_idx=3 if kind=='factual' else 5
    candidates={kind:pred_idx}
    if kind=='factual':candidates['factual_cs']=5
    loss_curve=[];states=[]
    for ep in range(25):
        if ep>0:
            if ep==18:opt.param_groups[0]['lr']*=.25
            for ix in t.randperm(len(dev[0]),generator=rng).split(320):
                opt.zero_grad(set_to_none=True)
                q=m(*[a[ix] for a in dev[:3]])
                loss=(combine(q,dev[pred_idx][ix])-dev[pred_idx+1][ix]).square().mean()
                loss.backward();t.nn.utils.clip_grad_norm_(m.parameters(),1.)
                opt.step()
        with t.no_grad():
            q=checked(m(*sel[:3]))
            if ep==0:
                t.testing.assert_close(q,sel[0].exp(),rtol=1e-5,atol=1e-6)
                q=sel[0].exp()
            v=[float((combine(q,sel[i])-sel[i+1]).square().mean()) for i in (3,5)]
            assert np.isfinite(v).all()
            loss_curve.append(v);states.append(copy.deepcopy(m.state_dict()))
    info={};params={}
    for name,col in candidates.items():
        epoch=int(np.argmin(np.asarray(loss_curve)[:,int(col==5)]))
        info[name]={'architecture':kind,'params':sum(p.numel() for p in m.parameters()),
                    'select':'centered' if col==5 else 'factual','epoch':epoch,'objective':['factual','centered'],'curve':loss_curve}
        params[name]=states[epoch]
    return info,params
def main():
    start();tic=time.time()
    for seed in SEEDS:
        frozen=load(tr.Heads(),EQ/f'E_{seed}.pt')
        dev,norm=make(seed,'fit',frozen)
        sel,_=make(seed,'choose',frozen,norm)
        info={'seed':seed,'torch':str(t.__version__),'device':'cpu','np':np.__version__,
              'sha':{x.name:tr.sha(x) for x in (HOME/'PROTOCOL.md',HOME/'fresh.py',HOME/'learn.py',OLD/'gates.py',OLD/'prepare.py',EQ/f'E_{seed}.pt',OLD/f'private/gate{seed}.pt')}}
        saved={'mu':norm[0],'sd':norm[1]}
        for kind in NAMES:
            meta,state=fit(seed,kind,dev,sel)
            info.update(meta);saved.update(state)
            print(seed,kind,'selected',meta[kind]['epoch'],'s',round(time.time()-tic,1),flush=True)
        t.save(saved,P/f'model{seed}.pt')
        (OUT/f'fit{seed}.json').write_text(json.dumps(info,indent=2)+'\n')
    print('training complete',flush=True)
if __name__=='__main__':main()
