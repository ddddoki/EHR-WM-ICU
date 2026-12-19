"""Clinical inputs at the minute-60 landmark."""
import os, sys
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
ROOT=D.parent; P=D/'private'
J=ROOT/'resiworld_joint_history_20261222'/'private'
B=ROOT/'resiworld_persistence_p0_20261221'/'private'
L=ROOT/'resiworld_online_20261218'/'private'
N=17469; V=17782
def get(site):
    ms=site=='mimic'
    ii=np.load(J/f'block_{site}.npz')['ii']
    f=ROOT/('resiworld_paths_20261218/clinical/private/events.npz' if ms else 'resiworld_p0_bridge_20261218/eicu/PRIVATE/inputs.npz')
    z=np.load(f); x=z['x'][ii]
    if not ms:x=x[:,:,[1,9,10,11,12,17,18,19,33]]
    assert x.shape==(26738 if ms else 6741,48,9)
    if ms:assert np.array_equal(np.bincount(z['part'][ii]),[N,V-N,8956])
    c=np.load(L/('timecheck.npz' if ms else 'eicu_time.npz'))
    raw=z['a'][ii].copy()
    a=raw.copy()
    if ms:a[:,:2]=c['a60'][ii]
    a[:,2:]=a[:,1:2].copy()
    assert np.max(abs(a[:,:2]-raw[:,:2]))<1.e-5
    plans=np.repeat(a[:,None],4,axis=1)
    plans[:,1,2:]=raw[:,2:]
    plans[:,2,2:,0]*=np.array([2/3,2/3,1/3,1/3,0.,0.])
    plans[:,3,2:,0]=0
    assert np.all(plans[:,:,:2]==a[:,None,:2])
    return ii,x,plans,c['map60'][ii],c['chart60'][ii]
def measured(x):
    return (x[:,:,5]>0)&(x[:,:,7]>0)&(x[:,:,8]==0)&(x[:,:,6]<1/48)
"""History fit with negative-pressure feedback. All forecasts are in mmHg relative to 75.
No clinical or simulated post-prefix observations enter the response fit.
"""
import torch as t
from functools import lru_cache
NODES=tuple(k*2.5 for k in range(37))
SCALE=5.207179
@lru_cache(None)
def matrices(device,dt):
    # column state: filtered dose, pressure deviation, compensation, constant input.
    # exact transition on an interval of unchanged feedback sign.
    grid=t.tensor([[r,s,k] for r in NODES for s in [15,30,60,120] for k in [0,2,5]],device=device,dtype=t.float64)
    r,s,k=grid.T
    tr=[]
    for f in (0,1):
        m=t.zeros((len(grid),4,4),device=device,dtype=t.float64)
        lag=(r>0).double()
        m[:,0,0]=-lag/r.clamp_min(1);m[:,0,3]=-m[:,0,0]
        m[:,1,0]=lag/s;m[:,1,3]=(1-lag)/s
        m[:,1,1]=-1/s;m[:,1,2]=1/s
        m[:,2,1]=-f*k/90;m[:,2,2]=-1/90
        tr.append(t.linalg.matrix_exp(m*dt).float())
    return grid,tr
def advance(state,u,mat):
    v=t.cat([state,u.expand(-1,state.shape[1],1)],2)
    def apply(m):return t.bmm(v.transpose(0,1),m[:,:3,:].transpose(1,2)).transpose(0,1)
    return t.where(state[:,:,1:2]<0,apply(mat[1]),apply(mat[0]))
def walk(rate,u,tick,dt=5):
    # Pre-titration grid is from -23.5 h to index, then two observed dose intervals.
    grid,m=matrices(rate.device,dt)
    ref=rate[:,:1]
    first=u[:,0,:,:].clamp(0,15).log1p()[:,:,0]
    drive=(t.cat([rate[:,:47],first[:,:2]],1)-ref)*SCALE
    state=rate.new_zeros((len(rate),len(grid),3))
    hist=[state[:,:,1]]
    for j in range(47):
        for _ in range(30//dt):state=advance(state,drive[:,j:j+1,None],m)
        hist.append(state[:,:,1])
    early=[hist[-1]]
    for j in [47,48]:
        for _ in range(30//dt):
            state=advance(state,drive[:,j:j+1,None],m)
            early.append(state[:,:,1])
    a=t.stack(early,1)
    ix=(tick.nan_to_num().clamp(0,60)/dt).unsqueeze(-1)
    def at(i):return a.gather(1,i.long().expand(-1,-1,len(grid)))
    v=at(ix.floor())+(ix-ix.floor())*(at(ix.ceil())-at(ix.floor()))
    n,q=u.shape[:2]
    state=state[:,None].expand(-1,q,-1,-1).reshape(n*q,len(grid),3)
    after=(u[:,:,2:,0].clamp(0,15).log1p()-ref[:,None])*SCALE
    end=[]
    for j in range(6):
        for _ in range(30//dt):state=advance(state,after[:,:,j].reshape(-1,1,1),m)
        if j>=1:end.append(state[:,:,1].reshape(n,q,-1))
    return grid,t.cat([t.stack(hist,1),v],1),t.stack(end,2)
def fit(x,u,tick,early,dt=5):
    rate=x[:,:,1].clamp(0,15).log1p()
    grid,basis,plans=walk(rate,u,tick,dt)
    h=x[:,:,0]*15
    ok=(x[:,:,5]>0)&(x[:,:,7]>0)&(x[:,:,8]==0)
    # Do not count copied pressure values as new measurements.
    valid=t.cat([ok,tick.isfinite()&early.isfinite()],1)
    w=valid.float().unsqueeze(-1);n=w.sum(1).clamp_min(1)
    y=t.cat([h,early.nan_to_num()*15],1).unsqueeze(-1)
    assert (n>0).all()
    def center(v):return (v*w).sum(1)/n
    xb,yb=center(basis),center(y)
    xx=basis-xb[:,None];yy=y-yb[:,None]
    # Same noise convention as the original analytical bank on dense histories.
    pairs=ok[:,1:]&ok[:,:-1];dh=t.diff(h,dim=1)
    m=pairs.sum(1,True)
    mu=(dh*pairs).sum(1,True)/m.clamp_min(1)
    sigma=t.where(m>=4,(((dh-mu).square()*pairs).sum(1,True)/(m-1).clamp_min(1)/2).sqrt(),6.842).clamp(1,22)
    a=(xx.square()*w).sum(1)/sigma.square()+4
    b=(xx*yy*w).sum(1)/sigma.square()+4
    gain=(b/a).clamp_min(0)
    # Positive gain prior, normal with unit mean and sd 0.5 truncated at zero.
    logp=t.special.log_ndtr(b.double()/a.double().sqrt())
    evidence=(.5*b.double().square()/a-.5*a.log()+logp).float()
    curve=(plans-xb[:,None,None])*gain[:,None,None]+yb[:,None,None]
    # Posterior over adjustment time and feedback conditional on each drug timescale.
    # Every continuation is scored with the same posterior at the 60-minute cutoff.
    nr=len(NODES)
    loglik=evidence.reshape(len(x),nr,12)
    prob=loglik.softmax(-1)
    logm=t.logsumexp(loglik,-1)
    def mix(f):return (prob*f.reshape(-1,nr,12)).sum(-1)
    r,s,k=grid.float().T
    weights=prob.flatten(1)
    means=(curve*weights[:,None,None]).reshape(len(x),4,5,nr,12).sum(-1).permute(0,3,1,2)
    # PRESSURE predictions, cell counts and residuals never use a target label.
    residual=yy-xx*gain[:,None]
    rmse=((residual.square()*w).sum(1)/n).sqrt()
    last=(residual[:,-2:]*w[:,-2:]).sum(1)/w[:,-2:].sum(1).clamp_min(1)
    stats=t.stack([logm,mix(gain),mix(gain.square())-mix(gain).square(),
                   mix(s),mix(k),mix(rmse),mix(last),-mix(prob.clamp_min(1.e-9).log())],-1)
    return t.cat([means.flatten(2),stats],-1)

def T(x):return t.as_tensor(x,dtype=t.float32,device=device)
def compute(part):
    global device
    t.set_num_threads(1)
    device='cuda' if os.getenv('CUDA_VISIBLE_DEVICES') else 'cpu'
    site='mimic' if part!='external' else 'eicu'
    ii,x,plans,early,tick=get(site)
    old=np.load(J/f'block_{site}.npz')
    sel={'training':slice(0,V),'internal':slice(V,None),'external':slice(None)}[part]
    x,plans,early,tick,ii=[v[sel] for v in [x,plans,early,tick,ii]]
    pieces=[]
    for i in range(0,len(x),768):
        sub=slice(i,i+768)
        q=fit(T(x[sub]),T(plans[sub]),T(tick[sub]),T(early[sub]))
        assert t.isfinite(q).all()
        pieces.append(q.cpu().numpy())
        if i%3840==0:print(part,i,len(x),flush=True)
    out=np.concatenate(pieces)
    orig=old['four'][sel]
    support=out[:,[0,4,18,36]]
    prior=t.tensor(support[:,:,20]).softmax(1).numpy()
    recovered=(prior[:,:,None]*support[:,:,:10]).sum(1).reshape(-1,2,5)
    delta=abs(recovered-orig)
    print('reproduction mean / max',float(delta.mean()),float(delta.max()))
    assert delta.max()<.003
    assert np.max(abs(out[:,18,:10].reshape(-1,2,5)-old['single'][sel]))<.003
    inactive=plans[:,0,1,0]<=1.e-7
    if inactive.any():assert np.max(abs(out[inactive,:,:5]-out[inactive,:,15:20]))<.002
    # Numerical check at intermediate nodes against direct integration, using only
    # training histories. This bound does not use the outcomes being forecast.
    if part=='training':
        truth=out[:2048,1:-1:2,:20]
        interp=.5*(out[:2048,:-2:2,:20]+out[:2048,2::2,:20])
        err=abs(truth-interp)
        print('coarse 5min half-grid check',err.mean(),np.quantile(err,.99))
    payload=dict(ii=ii,surface=out,basic=old['basic'][sel],on=(plans[:,0,1,0]>1.e-5),
                 obs=early,ticks=tick,a=plans,history=x[:,-1,[0,1,2]],fresh=measured(x).sum(1))
    if part=='training':payload.update(y=old['y'],pid=old['patient'])
    for seed in (1203,1204,1205):
        z=(np.load(ROOT/'resiworld_paths_20261218/clinical/private'/f'cache{seed}.npz')['p'][ii]
           if site=='mimic' else np.load(ROOT/'resiworld_clinical_gate_20261218/private'/f'eicu{seed}.npy')[ii])
        assert z.shape==(len(ii),2,20)
        payload[f'z{seed}']=z
    np.savez(P/f'{part}.npz',**payload)
    print('complete',part,out.shape,flush=True)
if __name__=='__main__':
    with t.no_grad():compute(sys.argv[1])
