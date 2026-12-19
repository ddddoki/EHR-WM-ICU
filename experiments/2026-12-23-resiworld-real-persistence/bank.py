"""History fit with negative-pressure feedback. All forecasts are in mmHg relative to 75.
No clinical or simulated post-prefix observations enter the response fit.
"""
import torch as t
from functools import lru_cache
SCALE=5.207179
@lru_cache(None)
def matrices(device,dt):
    # column state: filtered dose, pressure deviation, compensation, constant input.
    # exact transition on an interval of unchanged feedback sign.
    grid=t.tensor([[r,s,k] for r in [0,10,45,90] for s in [15,30,60,120] for k in [0,2,5]],device=device,dtype=t.float64)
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
    hat=yy-xx*gain[:,None]
    residual=((hat.square()*w).sum(1)/n).sqrt()
    r,s,k=grid.float().T
    out={}
    for key,sel in [('S',r==90),('D',(r==45)|(r==90)),('F',r>=0)]:
        p=evidence.masked_fill(~sel,-t.inf).softmax(1)
        assert (p[:,~sel]==0).all()
        est=(curve*p[:,None,None]).sum(-1)
        out[key]=est[:,0]
        pl=evidence.masked_fill(~(sel&(k==0)),-t.inf).softmax(1)
        out[key+'lin']=(curve*pl[:,None,None]).sum(-1)[:,0]
        var=((curve-est[:,:,:,None]).square()*p[:,None,None]).sum(-1)
        last=hat[:,-2:];w0=w[:,-2:]
        def mix(a):return (p*a).sum(1)
        out[key+'extra']=t.column_stack([n,sigma,mix(gain),mix(gain.square())-mix(gain).square(),
                mix(r),mix(s),mix(k),mix(residual),mix((last*w0).sum(1)/w0.sum(1).clamp_min(1)),
                -mix(p.clamp_min(1.e-9).log()),var[:,0].sqrt()])
    assert all(a.isfinite().all() for a in out.values())
    return out
