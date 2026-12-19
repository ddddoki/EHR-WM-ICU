"""Matched calibrators. The optimization and budget follow the clinical full-history model."""
from history import *
import torch as t
from torch import nn
import json
device='cuda' if os.getenv('CUDA_VISIBLE_DEVICES') else 'cpu'
t.set_num_threads(1)
t.backends.cuda.matmul.allow_tf32=False
M=V
weights={}
def T(x):return t.as_tensor(x,dtype=t.float32,device=device)
def npy(x):return x.detach().cpu().numpy()
def wt(a):
    _,i,c=np.unique(a,return_inverse=True,return_counts=True)
    w=1/c[i];return T(w/w.mean())
def risk(pred,y,w):
    m=y.isfinite();a=pred-y.nan_to_num()
    return ((m*a.abs()).sum(1)/m.sum(1)*w).mean()
def train(x,base,y,w,seed,key):
    t.manual_seed(seed)
    model=nn.Sequential(nn.Linear(x.size(1),64),nn.SiLU(),nn.Dropout(.2),
                        nn.Linear(64,32),nn.SiLU(),nn.Linear(32,5)).to(device)
    nn.init.zeros_(model[-1].bias);nn.init.normal_(model[-1].weight,std=.01)
    opt=t.optim.AdamW(model.parameters(),lr=.002,weight_decay=.025)
    def adj(v):return 6*t.tanh(model(v))
    weights[key]=None
    zero=float(risk(base[N:M],y[N:],w[N:]))
    best=zero;epoch=0;out=base
    for step in range(1,41):
        model.train()
        for i in t.randperm(N,device=device).split(1024):
            r=adj(x[i]);mask=y[i].isfinite()
            diff=base[i]+r-y[i].nan_to_num()
            loss=((mask*(diff.square()+.5**2).sqrt()).sum(1)/mask.sum(1)*w[i]).mean()+.007*r.square().mean()
            opt.zero_grad(set_to_none=True);loss.backward();t.nn.utils.clip_grad_norm_(model.parameters(),2.)
            opt.step()
        model.eval()
        with t.no_grad():
            value=float(risk(base[N:M]+adj(x[N:M]),y[N:],w[N:]))
            if value<best:
                best=value;out=base+adj(x);epoch=step
                weights[key]={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    assert out.isfinite().all()
    return out,dict(epoch=epoch,val=best,initial=zero,parameters=sum(p.numel() for p in model.parameters()))

def predict(site,seed):
    import types
    # Reuse recorded checkpoints and the exact observation-update functions.
    if 'clinical' not in sys.modules:
        sys.path.insert(0,str(B.parent))
        import clinical as c
        t.set_num_threads(1)
        c.tr.dev=c.I.m.DEVICE=device
        t.set_grad_enabled(False)
    import clinical as c
    ii,x,act,maps,tick=get(site)
    xx=T(x);a=T(act)
    obs={'map60':T(maps),'chart60':T(tick)}
    rep=c.I.representation(site,ii,seed)
    ll=t.zeros((len(ii),4),device=device)
    gate=c.lam(xx)
    out={}
    for key,g in zip('SDF',['3','23','0123']):
        name=g+'_prior'
        saved=c.I.state(B/f'{seed}_{name}.pt')
        head=c.tr.Head(len(saved['mean'])).to(device)
        head.load_state_dict(saved['head']);head.eval()
        st=saved['update'] if device=='cpu' else c.cuda(saved['update'])
        d=c.mats(xx,a,rep,g)
        d['f']=((d['f']-saved['mean'].to(device))/saved['sd'].to(device)).clamp(-5,5)
        c.hist(d,ll,gate,'prior',g)
        y,mu,w,var=c.apply(d,head,st,xx,a,ll,gate,obs,'prior',g)
        assert not c.update_inputs(xx,a,mu,w,obs,g,'prior')['drive'].any()
        v=npy(y)
        anchor=np.load(B/f'{site}_hold_{seed}.npz')[name]
        if site=='mimic':
            v0,idx=v[N:],ii[N:]-43433
        else:v0,idx=v,ii
        print('check',site,seed,key,float(np.max(abs(anchor[idx]-v0))))
        np.testing.assert_allclose(v0,anchor[idx],atol=2.e-5,rtol=2.e-5)
        out[key]=v*15
        out[key+'var']=npy(var[:,3:])
    return out
def run(seed):
    sites=['mimic','eicu']
    old=[np.load(J/f'block_{s}.npz') for s in sites]
    banks=[np.load(P/f'grid_{s}.npz') for s in sites]
    with t.no_grad():orig=[predict(site,seed) for site in sites]
    t.set_grad_enabled(True)
    def take(collection,key):return T(np.concatenate([d[key] for d in collection]))
    def scale(val):
        mean=val[:N].mean(0);sd=val[:N].std(0).clamp_min(.05)
        return ((val-mean)/sd).clamp(-5,5)
    pid=old[0]['patient']
    y=T(old[0]['y'])
    w=t.cat([wt(pid[:N]),wt(pid[N:])])
    assert len(y)==V
    out={};report={}
    features=take(old,'basic')
    width=(old[0]['drug'].shape[2]+10)*old[0]['drug'].shape[1]
    zeros=t.zeros((len(features),width),device=device)
    for key in 'SDF':
        base=take(orig,key)
        common=scale(t.column_stack([features,base,take(orig,key+'var')]))
        out[key]=npy(base[V:])
        out['analytic'+key]=npy(take(banks,key)[V:])
        for grid in key+'C'+''.join([k for k in 'SDF' if k!=key]):
            label=key+grid
            h=grid if grid!='C' else 'S'
            hist=scale(t.column_stack([take(banks,h+'extra'),take(banks,h)-base,
                                      take(banks,'S')-base,take(banks,h+'lin')-base]))
            X=t.cat([common,zeros,hist*(grid!='C')],1)
            assert X.isfinite().all()
            z,report[label]=train(X,base,y,w,seed,label)
            print(seed,label,report[label],flush=True)
            out[label]=npy(z[V:])
    assert len({d['parameters'] for d in report.values()})==1
    np.savez_compressed(P/f'eval_{seed}.npz',**out)
    t.save(weights,P/f'weights_{seed}.pt')
    (D/'results'/f'fit_{seed}.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':run(int(sys.argv[1]))
