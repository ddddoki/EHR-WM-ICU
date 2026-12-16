"""Exact finite-prior inference. Run with Python, PyTorch and NumPy, no EHR inputs."""
from pathlib import Path
import itertools, time, json, math, sys, os
import torch as t, numpy as np
os.umask(0o077)
H=Path(__file__).resolve().parent
device='cuda' if t.cuda.is_available() else 'cpu'
t.set_default_dtype(t.float64)
tic=time.time()
steps=[0,1,2,4,8,16]
def arr(z):return t.as_tensor(z,device=device,dtype=t.float64)
def latent(cv):
    p=arr(list(itertools.product([.75,1.,1.25],[-2,-1,0,1,2],[0,1])))
    a,b=p[:,0]*15,p[:,0]*90
    return t.where(p[:,2]==0,a,b)[:,None],t.where(p[:,2]==0,b,a)[:,None],1+cv*p[:,1]/math.sqrt(2)
def simulate(params,tt,jumps):
    a,b,g=params
    y,d=0,0
    for at,size in jumps:
        dt=(tt[None]-at).clamp_min(0)
        ea=t.exp(-dt/a);eb=t.exp(-dt/b)
        y=y+size*g[:,None]*(1-(a*ea-b*eb)/(a-b))
        d=d+size*(1-ea)
    return y,d
def forecast(params):
    tt=arr(np.arange(15,241,15))
    return t.cat([simulate(params,tt,acts)[0] for acts in (
      [(0,-1)],[(0,-1/3),(60,-1/3),(120,-1/3)],[(0,-1),(90,.6)])],1)
def noise(n,m,rng):return t.randn(n,m,generator=rng,device=device)
def summary(x):
    avg=x.mean(0)
    return t.cat([avg,((x-avg).T@(x-avg)/len(x)).flatten()])
def run(seed,n):
    z=t.Generator(device=device).manual_seed(seed)
    ix=t.randint(30,(n,),generator=z,device=device)
    out={}
    for dt in [15,30,60]:
        tt=arr(np.arange(dt,241,dt))
        eps=[(noise(n,len(tt),z),noise(n,len(tt),z)) for _ in range(16)]
        for cv in [.05,.15,.35]:
            par=latent(cv);g=par[-1];F=forecast(par)
            assert (F[::2]-F[1::2]).abs().max()<1e-11
            true=F[ix];sig=true.square().mean(1);pool=(true-F.mean(0)).square().mean(1)
            gain=(g[ix]-1).square()
            zero=t.zeros(n,30,device=device)
            yy,yd,zz,zd=[zero.clone() for _ in range(4)]
            for count in range(17):
                if count:
                    j=count-1;sgn=(-1)**(j//4)
                    y,d=simulate(par,tt,[(0,sgn),([30,60,120,180][j%4],-sgn)])
                    for obs,epsi,det,rand in [(y,eps[j][0],yy,yd),(d,eps[j][1],zz,zd)]:
                        det.add_(obs[ix]@obs.T-.5*obs.square().sum(1))
                        rand.add_(epsi@obs.T)
                if count not in steps:continue
                for sd,amp in itertools.product([.05,.2,.6],[0.,.2,1.]):
                    ll=(yy+amp**2*zz)/(sd**2)+(yd+amp*zd)/sd
                    p=ll.softmax(1)
                    prob=p[:,1::2].sum(1)
                    acc=t.maximum(prob,1-prob)
                    observed=t.where(abs(prob-.5)<1.e-9,.5,((prob>.5)==(ix%2==1)).double())
                    if count==0 or amp==0:assert (acc-.5).abs().max()<1e-9
                    err=(p@F-true).square()
                    gainerr=(p@g-g[ix]).square()
                    vals=t.stack([acc,observed,err.mean(1),sig,pool,gainerr,gain,
                                  *err.view(n,3,-1).mean(2).unbind(1),*true.square().view(n,3,-1).mean(2).unbind(1)],1)
                    out[(count,dt,cv,sd,amp)]=summary(vals)
        print(seed,dt,round(time.time()-tic,2),flush=True)
    keys=list(out)
    return keys,t.stack(list(out.values())).cpu().numpy()
def summarize(m,n):
    a=m[:13];v=m[13:].reshape(13,13)/max(n-1,1)
    def metric(i,j=None,invert=False):
        der=np.zeros(13)
        if j is None:q=a[i];der[i]=1
        else:
            q=math.sqrt(max(1.e-28,a[i])/a[j]);der[i]=.5/(q*a[j]);der[j]=-.5*q/a[j]
        if invert:q=1-q
        pad=1.95996398*math.sqrt(max(0.,der@v@der))
        return [float(q),float(q-pad),float(q+pad)]
    return dict(acc=metric(0),realized=metric(1),error=metric(2,3),benefit=metric(2,4,True),
        gain=metric(5,6),withdraw=metric(7,10),taper=metric(8,11),restore=metric(9,12))
def classify(r):
    a,e,b,g=[r[k] for k in ['acc','error','benefit','gain']]
    if a[2]<=.60 and e[2]<=.20 and b[2]<=.05 and g[1]>=.90:return 'II'
    if a[1]>=.85 and e[2]<=.20 and b[1]>=.20:return 'I'
    if a[2]<=.60 and e[1]>=.30 and b[2]<=.05:return 'III'
    return '-'
def grid(name,seeds,n):
    pre=[]
    for seed in seeds:
        keys,m=run(seed,n);pre.append(m)
    J=np.stack(pre);avg=J.mean(0)
    for i in range(len(keys)):
        diff=J[:,i,:13]-avg[i,:13]
        avg[i,13:]+=(diff.T@diff/len(seeds)).flatten()
    rows=[]
    for i,key in enumerate(keys):
        r=summarize(avg[i],n*len(seeds))
        row=dict(zip(['n','dt','cv','sd','proxy'],key))
        row.update(r,region=classify(r),strict=(r['acc'][2]<=.55 and r['error'][2]<=.15 and r['benefit'][2]<=.03 and r['gain'][1]>=.95))
        row['seed_metrics']=[[summarize(u[i],n)[k][0] for k in ['acc','error','benefit','gain']] for u in pre]
        rows.append(row)
    assert len(rows)==486
    (H/f'{name}.json').write_text(json.dumps(dict(seeds=seeds,patients=n*len(seeds),cells=rows),allow_nan=False))
    print(name,len(rows),device,round(time.time()-tic,1),flush=True)
if __name__=='__main__':
    grid('screen',[1203,1204,1205],8192)
    grid('replicate',[161226],32768)
    print('DONE')
