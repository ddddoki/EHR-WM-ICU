"""Learn a common-pressure forecast plus two separate schedule responses."""
import os,sys,json,math
from pathlib import Path
import numpy as np
import torch as t
from torch import nn
P=Path(__file__).resolve().parent/'private'
t.set_num_threads(2)
t.backends.cuda.matmul.allow_tf32=False
N=17469;M=17782
weights={}
def T(x):return t.as_tensor(x,dtype=t.float32,device='cuda')
def npy(x):return x.detach().cpu().numpy()
def wt(a):
    _,i,c=np.unique(a,return_inverse=True,return_counts=True)
    w=1/c[i];return T(w/w.mean())
def features(seed):
    q=[np.load(P/f'block_{s}.npz') for s in ('mimic','eicu')]
    b=[np.load(P/f'base_{s}_{seed}.npz') for s in ('mimic','eicu')]
    def pack(k,p=q):return T(np.concatenate([a[k] for a in p]))
    y=T(q[0]['y']);pid=q[0]['patient']
    w=t.cat([wt(pid[:N]),wt(pid[N:])])
    base=pack('hold',b)
    F=pack('four');single=pack('single');li=pack('lin')
    basic=t.column_stack([pack('basic'),base,pack('var',b)])
    e=pack('extra')
    hist=t.column_stack([e,F[:,0]-base,single[:,0]-base,li[:,0]-base])
    agent=pack('drug')
    ne=pack('ne')
    # Each agent retains its own onset, rate, rate-change directions and missingness.
    # Norepinephrine interactions change conditioning, without a common dose conversion.
    drug=t.cat([agent,agent[:,:,:5]*ne[:,None,None],
                agent[:,:,:5]*basic[:,[7],None]/15],2).flatten(1)
    def z(v):
        a=v[:N]
        mean=a.mean(0);scale=a.std(0).clamp_min(.05)
        weights.setdefault('stats',[]).append((mean.cpu(),scale.cpu()))
        return ((v-mean)/scale).clamp(-5,5)
    x=[z(v) for v in [basic,drug,hist]]
    assert all(a.isfinite().all() for a in x)
    store={'rw':base,'record':pack('record',b),'analytic':F[:,0],'analytic1':single[:,0],
          'contrast':F[:,1]-F[:,0],'contrast1':single[:,1]-single[:,0]}
    return x,store,y,w,pack('future')
def risk(pred,y,w):
    m=y.isfinite();a=pred-y.nan_to_num()
    return ((m*a.abs()).sum(1)/m.sum(1)*w).mean()
def ridge(x,y,w):
    # Same information, direct linear readout. Choose a single ridge penalty on development.
    x=t.column_stack([t.ones(len(x),device='cuda'),x]).double()
    valid=y.isfinite()
    best=1.e9
    for penalty in [100.,1000.,10000.,100000.]:
        ans=[]
        for j in range(5):
            v=(w[:N]*valid[:N,j])[:,None]
            X=x[:N]
            h=X.T@(v*X)
            h.diagonal()[1:].add_(penalty)
            ans.append(x@t.linalg.solve(h,X.T@(v[:,0]*y[:N,j].nan_to_num()).double()))
        p=t.stack(ans,1).float()
        sc=float(risk(p[N:M],y[N:],w[N:]))
        if sc<best:best=sc;keep=p;alpha=penalty
    return keep,alpha
def train(x,base,y,w,seed,key):
    t.manual_seed(seed)
    model=nn.Sequential(nn.Linear(x.size(1),64),nn.SiLU(),nn.Dropout(.2),
                        nn.Linear(64,32),nn.SiLU(),nn.Linear(32,5)).cuda()
    nn.init.zeros_(model[-1].bias);nn.init.normal_(model[-1].weight,std=.01)
    opt=t.optim.AdamW(model.parameters(),lr=.002,weight_decay=.025)
    def adj(v):return 6*t.tanh(model(v))
    weights[key]=None
    zero=float(risk(base[N:M],y[N:],w[N:]))
    best=zero;epoch=0;out=base
    for step in range(1,41):
        model.train()
        for i in t.randperm(N,device='cuda').split(1024):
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
def joint_suffix(future,x,base,y,w):
    # Directional co-treatment changes anchored at the second-bin hold.
    # For a constant continuation this entire residual is exactly zero.
    last=base['J']+base['contrast']
    add=[]
    for j in range(5):
        q=future[:,:j+2]
        dec=T(range(j+1,-1,-1))
        z=t.stack([t.einsum('nhdl,h->ndl',q,(-30*dec/b).softmax(0)) for b in [30,120]],-1).flatten(1)
        z=t.cat([z,z*x[0][:,[7]],z*x[0][:,[18]]],1)
        add.append(z)
    # Mask other horizons when fitting each horizon. Features only use the requested plan up to that horizon.
    best=1.e9
    for alpha in [10.,100.,1000.,10000.,1.e10]:
        p=[];coef=[]
        for j,z in enumerate(add):
            X=z[:N].double()
            ww=(w[:N]*y[:N,j].isfinite()).double()
            target=(y[:N,j].nan_to_num()-last[:N,j]).double()
            mat=X.T@(ww[:,None]*X);mat.diagonal().add_(alpha)
            coef.append(t.linalg.solve(mat,X.T@(ww*target)).float());p.append(z@coef[-1])
        shift=t.stack(p,1).clamp(-5,5)
        value=float(risk((last+shift)[N:M],y[N:],w[N:]))
        if value<best:best=value;out=shift;penalty=alpha;weights['suffix']=t.stack(coef).cpu()
    return out,penalty
def run(seed):
    x,base,y,w,future=features(seed)
    print('original development',float(risk(base['rw'][N:M],y[N:],w[N:])),flush=True)
    args={}
    for key,d,h in [('C',0,0),('D',1,0),('H',0,1),('J',1,1)]:
        X=t.cat([x[0],x[1]*d,x[2]*h],1)
        base[key],args[key]=train(X,base['rw'],y,w,seed,key)
        print(key,args[key],flush=True)
    for key,xx in [('ridge',x),('basic_ridge',x[:1])]:
        X=t.cat(xx,1)
        base[key],args[key]=ridge(X,y,w)
        r,alpha=ridge(X,y-base['rw'][:M],w)
        base[key+'_resid']=base['rw']+r;args[key+'_resid']=alpha
    base['joint_shift'],args['joint_shift']=joint_suffix(future,x,base,y,w)
    # Output order matches prior masks. No identifiers leave the evaluation workspace.
    assert len(base['J'])==M+8956+6741
    target=P/f'out_{seed}.npz'
    if target.exists():
        earlier=np.load(target)
        gaps={k:float(np.abs(npy(v[M:])-earlier[k]).max()) for k,v in base.items()}
        print('Reproduction',gaps,flush=True)
        assert max(gaps.values())<.01
    else:np.savez_compressed(target,**{k:npy(v[M:]) for k,v in base.items()})
    t.save(weights,P/f'joint_{seed}.pt')
    (P.parent/'results'/f'fit_{seed}.json').write_text(json.dumps(args,indent=2))
    print(seed,'complete',flush=True)
if __name__=='__main__':run(int(sys.argv[1]))
