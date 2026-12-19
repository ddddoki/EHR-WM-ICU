"""Patient-specific continuous timescales. No future plan enters the routing network."""
from pathlib import Path
import numpy as np
import torch as t
from torch import nn
import os,sys,json,math,itertools,time
from torch.nn import functional as fn
H=Path(__file__).resolve().parent
P=H/'private';O=H/'results'
N=17469; V=17782
GRID=(0,10,45,90)
ARMS=['A'+str(i) for i in range(4)]+['B'+str(i)+str(j) for i,j in itertools.combinations(range(4),2)]+list('CDEF')
SEEDS=(1203,1204,1205)
t.set_num_threads(1)
t.backends.cuda.matmul.allow_tf32=False
DEV='cuda' if os.getenv('CUDA_VISIBLE_DEVICES') else 'cpu'
def T(x):return t.as_tensor(x,dtype=t.float32,device=DEV)
def arr(x):return x.detach().cpu().numpy()
def weight(pid):
    _,j,n=np.unique(pid,return_inverse=True,return_counts=True)
    z=1/n[j];return T(z/z.mean())
def load(part,seed):
    with np.load(P/(part+'.npz')) as f:
        data={k:f[k] for k in ['ii','surface','basic','a','on','fresh']+(['y','pid'] if part=='training' else [])}
        data['z']=f['z'+str(seed)]
    return data
def clinical(q):
    # The frozen forecast uses only the direct input for the shared pressure regression.
    # Dose-dependent drug lags for the new model are confined to the response paths.
    z=T(q['z'])[:,1]; a=T(q['a']); h=T(q['basic'])
    tick=T(range(1,9))*30
    tau=T([15,15,30,30,60,60,120,120])
    mix=z[:,12:].softmax(1)
    lag=(tick[:,None]-tick+30).relu()
    K=t.einsum('ijr,br->bij',1-(-lag[:,:,None]/tau).exp(),mix)
    w=mix@(-tick[None,:]/tau[:,None]).exp()
    def smooth(u):
        diff=t.diff(u,dim=1,prepend=t.zeros_like(u[:,:1]))
        return t.bmm(K,diff)
    filtered=smooth(a[:,0].clamp(0,15))
    base=15*(z[:,1:2]*w+z[:,3:4]*(1-w)+(filtered*z[:,None,6:8]).sum(-1))
    co=smooth(a[:,1,:,1:2]-a[:,0,:,1:2])[:,3:,0]*z[:,7:8]*15
    X=t.column_stack([h,z,base,T(q['fresh'])])
    return X,co
def prep(q,stats=None):
    x,co=clinical(q); surface=T(q['surface'])
    if stats is None:
        avg=x[:N].mean(0); sd=x[:N].std(0).clamp_min(.025)
        stats={'avg':avg,'sd':sd}
    x=((x-stats['avg'])/stats['sd']).clamp(-5,5)
    design=t.column_stack([t.ones(len(x),device=DEV),x]).double()
    if 'ridge' not in stats:
        y=T(q['y']); w=t.cat([weight(q['pid'][:N]),weight(q['pid'][N:])])
        # One robust reference, independent of any specific NE time constants.
        coef=[]; a=design[:N]
        for k in range(5):
            yj=y[:N,k].double();valid=w[:N]*yj.isfinite()
            truth=yj.nan_to_num();wt=valid
            for _ in range(5):
                X=a.T*wt
                mat=X@a
                mat.diagonal()[1:].add_(150.)
                b=t.linalg.solve(mat,X@truth)
                wt=valid/(1+((a@b-truth)/5).square()).sqrt()
            coef.append(b)
        stats['ridge']=t.stack(coef,1)
    base=(design@stats['ridge']).float()
    assert x.isfinite().all() and surface.isfinite().all()
    return (x,base,surface,co),stats

def sample(surface,rho):
    # Interpolate conditional forecasts, sufficient features and log evidences.
    v=rho/2.5
    j=v.floor().long().clamp(0,surface.size(1)-2)
    def pick(i):return surface.gather(1,i[:,:,None].expand(-1,-1,surface.size(-1)))
    return t.lerp(pick(j),pick(j+1),(v-j.float())[:,:,None])
class Model(nn.Module):
    def __init__(self,dim,arm):
        super().__init__()
        self.arm=arm
        self.net=nn.Sequential(nn.Linear(dim,80),nn.SiLU(),nn.Dropout(.15),nn.Linear(80,48),nn.SiLU())
        self.personal=nn.Linear(48,14)
        # Shared mapping from history fit, patient context and timescale to path values.
        self.cell=nn.Sequential(nn.Linear(48+8+5,32),nn.SiLU(),nn.Linear(32,7))
        for head in [self.personal,self.cell[-1]]:
            nn.init.normal_(head.weight,std=.025);nn.init.zeros_(head.bias)
        self.register_buffer('gh',T([-2.33441421834,-.74196378430,.74196378430,2.33441421834]))
        self.register_buffer('quad',T([.04587585477,.45412414523,.45412414523,.04587585477]))
        self.register_buffer('spacing2',T([16.,55.,19.]).log())
        self.register_buffer('spacing4',T([2.,11.,27.,35.,15.]).log())
        fixed=([GRID[int(j)] for j in arm[1:]] if arm[0] in 'AB' else list(GRID))
        self.register_buffer('fixed',T(sorted(fixed*(4//len(fixed)))))
    def nodes(self,z):
        n=len(z)
        prior=t.zeros_like(z[:,:4])
        if self.arm=='D':
            lengths=(self.spacing2+1.5*z[:,:3]).softmax(1)
            r=90*lengths.cumsum(1)[:,:2].repeat_interleave(2,1)
        elif self.arm=='E':
            lengths=(self.spacing4+1.5*z[:,:5]).softmax(1)
            r=90*lengths.cumsum(1)[:,:4]
        elif self.arm=='F':
            loc=z[:,:1]-.55
            sigma=.12+2.6*z[:,1:2].sigmoid()
            r=90*(loc+sigma*self.gh).sigmoid()
            prior=self.quad.log().expand(n,-1)
        else:r=self.fixed[None].expand(n,-1)
        return r,prior
    def forward(self,x,base,surface,co):
        hidden=self.net(x)
        z=self.personal(hidden)
        r,prior=self.nodes(z)
        q=sample(surface,r)
        means=q[:,:,:20].reshape(-1,4,4,5)
        h=q[:,:,20:]
        ll=h[:,:,0]
        info=t.stack([(r-45)/45,h[:,:,1]-1,h[:,:,2]*4,(h[:,:,3]-55)/40,(h[:,:,4]-2)/2,
                      (h[:,:,5]-8)/5,h[:,:,6]/8,h[:,:,7]-2],-1)
        dev=(means[:,:,0]-base[:,None]).clamp(-22,22)
        v=self.cell(t.cat([hidden[:,None].expand(-1,4,-1),info.clamp(-5,5),dev/8],-1))
        # A common evidence temperature and contextual tilt for every arm.
        post=(prior+(.25+.75*z[:,5:6].sigmoid())*(ll-ll.mean(1,True)).clamp(-20,20)+v[:,:,0]).softmax(1)
        # All outputs participate in the common pressure term for every model.
        level=base[:,None,:]+6*(z[:,None,6:11]+.15*z[:,None,:5]+v[:,:,1:6]).tanh()
        level=level+(.35*z[:,11:12].sigmoid())[:,None]*dev
        scale=(.5+(z[:,12:13]+v[:,:,6]).sigmoid())
        effect=(means-means[:,:,:1])*scale[:,:,None,None]
        mu=(post[:,:,None]*level).sum(1)
        inc=(post[:,:,None,None]*effect).sum(1)
        record=mu+inc[:,1]+(.5+z[:,13:14].sigmoid())*co
        return mu,record,post,r,effect,inc
def score(u,y):
    f=y.isfinite()
    return ((u-y.nan_to_num()).abs()*f).sum(1)/f.sum(1)
def robust(u,y):
    m=y.isfinite()
    return (((u-y.nan_to_num()).square()+.25).sqrt()*m).sum(1)/m.sum(1)
def train(seed,arm,epochs=40):
    start=time.monotonic()
    assert arm in ARMS
    t.manual_seed(seed)
    q=load('training',seed)
    data,stats=prep(q)
    y=T(q['y']);pid=q['pid'];w=weight(pid[:N]);wv=weight(pid[N:])
    assert len(y)==V and np.isfinite(q['y']).any(1).all()
    assert len(set(pid[:N])&set(pid[N:]))==0
    net=Model(data[0].size(1),arm).to(DEV)
    val=[v[N:] for v in data]
    opt=t.optim.AdamW(net.parameters(),lr=.0018,weight_decay=.025)
    best=1e9;trace=[];grad=0.
    rng=t.Generator().manual_seed(seed)
    for epoch in range(epochs+1):
        if epoch:
            net.train()
            for ix in t.randperm(N,generator=rng).to(DEV).split(1024):
                yy=y[ix];b=data[1][ix]
                v,factual,p,r,e,inc=net(*(u[ix] for u in data))
                loss=((robust(v,yy)+.3*robust(factual,yy))*w[ix]).mean()+.006*(v-b).square().mean()
                if epoch==1 and grad==0 and arm in 'DEF':r.retain_grad()
                opt.zero_grad(set_to_none=True);loss.backward()
                if epoch==1 and grad==0 and arm in 'DEF':grad=float(r.grad.abs().sum())
                t.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
                opt.step()
        net.eval()
        with t.no_grad():
            out=net(*val)
            v=float((score(out[0],y[N:])*wv).mean());trace.append(v)
            if v<best:
                best=v;step=epoch
                saved={k:q.detach().cpu().clone() for k,q in net.state_dict().items()}
    assert (arm not in 'DEF' or grad>0) and np.isfinite(trace).all()
    meta=dict(seed=seed,arm=arm,epoch=step,val=best,parameter_count=sum(v.numel() for v in net.parameters()),
              node_gradient=grad,device=DEV,seconds=round(time.monotonic()-start,2))
    path=P/f'model_{seed}_{arm}.pt'
    t.save(dict(model=saved,stats={k:q.detach().cpu() for k,q in stats.items()},meta=meta,trace=trace),path.with_suffix('.part'))
    path.with_suffix('.part').replace(path)
    print(json.dumps(meta),flush=True)
if __name__=='__main__':
    seed,arm=sys.argv[1].split('_')
    train(int(seed),arm)
