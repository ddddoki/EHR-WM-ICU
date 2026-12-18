"""New single-action gate fitting panels and independent stress tests on a frozen simulator."""
from pathlib import Path
import numpy as np, torch as t
from torch import nn
import os,sys,json,hashlib,time
ROOT=Path(os.environ.get("RESIWORLD_ROOT",Path(__file__).resolve().parent.parent))
HERE=Path(__file__).resolve().parent
P=HERE/'private'
OUT=HERE/'results'
EQ=ROOT/'resiworld_eqscale_20261218'/'private'
SRC=ROOT/'resiworld_paths_20261218'
OLD=ROOT/'resiworld_replay_20261218'/'outputs'
sys.path[:0]=[str(ROOT/q) for q in ['resiworld_paths_20261218','csd_full_revision_20261205',
    'csd_m1_gru96_four_groups_20261203','csd_m2_fourpath_pilot_20261204']]
import train as tr
from scenarios import DESIGN,PLANS,U,bank
from itertools import product
SEEDS=(1203,1204,1205)
TESTS=['novel','original','weak','none']
META={'fit':(86100,640,1.),'choose':(86200,128,1.),'novel':(86300,1024,1.),
      'weak':(86400,512,.25),'none':(86500,512,0.),'original':(44004,2048,1.)}
def setup():
    t.set_num_threads(2)
    t.set_num_interop_threads(1)
    t.backends.cuda.matmul.allow_tf32=False
    for h in (OUT,P):h.mkdir(exist_ok=True)
def load(model,path):
    model.load_state_dict(t.load(path,map_location='cpu',weights_only=True))
    return model.eval().requires_grad_(False)
class GRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.GRU(34,96,2,batch_first=True)
        self.decoder=nn.GRU(2,96,2,batch_first=True)
        self.head=nn.Linear(96,6)
    def forward(self,x,a):
        _,h=self.encoder(x)
        z,_=self.decoder(a,h)
        return self.head(z).reshape(len(x),8,2,3)[:,:,1,1]
def simulate(timing,pulse,novel,step=.25):
    # Same feedback law as scenarios.bank; only the specified inputs change.
    pairs=[(20,60),(30,120)] if novel else [(10,45),(15,90)]
    params=[]
    for k,cv,(r,tau),swap,j,b,e in product([0,4],[.15,.35],pairs,[0,1],[-1,1],[-1,1],[-1,1]):
        params.append([tau if swap else r,r if swap else tau,1+cv*j,k*(1+.15*b),90*(1+.15*e),k,cv])
    params=np.array(params)
    r,tau,g,k,T=params[:,:5].T[...,None]
    def f(z,u):
        d,y,c=z
        return ((u-d)/r,(g*d-y+c)/tau,(k*np.maximum(-y,0)-c)/T)
    def inc(z,h,v):return tuple(a+h*b for a,b in zip(z,v))
    def interval(z,u):
        for _ in range(round(30/step)):
            a=f(z,u); b=f(inc(z,step*.5,a),u);c=f(inc(z,step*.5,b),u);d=f(inc(z,step,c),u)
            z=tuple(a0+step/6*(j+2*b0+2*c0+d0) for a0,j,b0,c0,d0 in zip(z,a,b,c,d))
        return z
    rate=np.ones(16)
    anchor=8 if timing=='old' else 12
    rate[anchor:anchor+2]=1.-pulse
    z=(np.zeros_like(g),)*3;H=[];Y=[]
    for u in rate:
        z=interval(z,u-1);H.append(z[1][:,0])
    for u in U.T:
        z=interval(z,u[None]-1);Y.append(z[1])
    return rate,np.stack(H,axis=-1),np.stack(Y,axis=-1),params
def panel(part,banks):
    base,n,pulse=META[part]
    train=part in ('fit','choose')
    X=[];A=[];Y=[]
    for j,(k,timing,sd,cv) in enumerate(DESIGN):
        rng=np.random.default_rng(base+j)
        rate,H,F,Q=banks[timing]
        idx=rng.choice(np.flatnonzero((Q[:,5]==k)&(Q[:,6]==cv)),size=n)
        obs=H[idx]+rng.normal(size=(n,16))*sd
        x=np.zeros((n,16,34),'f')
        x[:,:,1]=obs;x[:,:,9]=rate;x[:,:,17]=1;x[:,:,19]=1;x[:,:,24]=sd
        X.append(x)
        if train:
            a=rng.integers(3,len(U),size=n)
            A.append(U[a,None,:]);Y.append(F[idx,a])
        else:
            A.append(np.broadcast_to(PLANS,(n,3,8)));Y.append(F[idx,:3])
    x,plans,y=[np.concatenate(rows).astype('f') for rows in (X,A,Y)]
    assert np.isfinite(y).all()
    if train:
        assert not (plans==PLANS[None]).all(-1).any()
    else:assert y.shape==(n*16,3,8)
    return x,plans,y
def make_inputs(x,plans):
    x=t.from_numpy(x);a=t.from_numpy(plans)
    j=tr.anchor(x)
    j=t.where(j>0,j,12)
    h=j[:,None]+t.arange(4)
    assert h.max()<16 and j.min()>=8
    doses=x[:,:,9]; hist=tr.design(doses,h)
    full=t.cat([doses[:,None].expand(-1,a.size(1),-1),a],2).flatten(0,1)
    future=tr.design(full,t.arange(16,24)[None].expand(len(full),-1)).reshape(len(x),-1,16)
    return x,j,hist,x[t.arange(len(x))[:,None],h,1],x[:,0,24],future
@t.no_grad()
def encode(part,seed,x,j,plans):
    if part=='original':
        with np.load(tr.OUT/f'features{seed}_test.npz') as cache:
            assert str(cache['xsha'])==hashlib.sha256(x.numpy().tobytes()).hexdigest()
            assert str(cache['src'])==tr.sha(OLD/f'single{seed}.pt')
            return t.from_numpy(cache['z'])
    import net
    enc=load(net.Patient(),OLD/f'single{seed}.pt')
    states=[]
    for b,a in zip(x.split(256),j.split(256)):
        u=enc.states(b)
        states.append(t.stack([u[t.arange(len(b)),a-1],u[:,-1]],1))
    return t.cat(states)
@t.no_grad()
def run():
    setup()
    start=time.time()
    print('start',t.__version__,flush=True)
    orig={q:bank(q) for q in ['old','recent']}
    for q in orig:
        for x,y in zip(orig[q],simulate(q,1.,False)):np.testing.assert_array_equal(x,y)
    for part in ['fit','choose']+TESTS:
        pulse=META[part][2]
        data=orig if part in ['fit','choose','original'] else {q:simulate(q,pulse,part=='novel') for q in orig}
        if part=='novel':
            for q in orig:
                fine=simulate(q,pulse,True,.125)
                assert abs(fine[2]-data[q][2]).max()<1e-5
        x,plans,y=panel(part,data)
        x,j,hist,yh,sd,future=make_inputs(x,plans)
        if part=='none':assert hist.abs().max()==0
        np.savez(P/f'{part}.npz',hist=hist.numpy(),yh=yh.numpy(),sd=sd.numpy(),future=future.numpy(),y=y)
        for seed in SEEDS:
            dest=P/f'{part}_{seed}.npz'
            if dest.exists():continue
            z=encode(part,seed,x,j,plans)
            arr={'z':z.numpy()}
            if part in TESTS:
                if part=='original':
                    with np.load(EQ/f'pred{seed}.npz') as p:
                        np.testing.assert_array_equal(y,p['truth'].reshape(y.shape))
                        arr['GRU']=p['GRU'].reshape(y.shape)
                else:
                    gru=load(GRU(),OLD/f'gru{seed}.pt')
                    rows=[]
                    for xx,aa in zip(x.split(512),t.from_numpy(plans).split(512)):
                        u=aa.reshape(-1,8)
                        rows.append(gru(xx.repeat_interleave(3,0),t.stack([u,u*0],2)).reshape(-1,3,8))
                    arr['GRU']=t.cat(rows).numpy()
            np.savez(P/'writing.npz',**arr)
            (P/'writing.npz').replace(dest)
            print(part,seed,len(z),round(time.time()-start,1),flush=True)
    print('features complete',flush=True)
if __name__=='__main__':run()
