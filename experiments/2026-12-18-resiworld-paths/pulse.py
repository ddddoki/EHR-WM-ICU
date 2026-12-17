"""Exploratory test: vary the size of the historical pulse only. No refitting."""
import sys,os,importlib.util
from itertools import product
import torch as t
import numpy as np
from features import OLD,ROOT,OUT,anchor
from train import design,Heads
from scenarios import DESIGN,PLANS
from score import SEEDS,contrast,ci,save
sys.path.insert(0,str(ROOT/'csd_full_revision_20261205'))
import net
path=next(ROOT.glob('csd_stage1_external_baselines_20261204/run.py'),ROOT/'csd_baselines_3AkV8qXz/run.py')
spec=importlib.util.spec_from_file_location('baseline',path)
bl=importlib.util.module_from_spec(spec);spec.loader.exec_module(bl)
N=256
U=PLANS
def bank(timing,drop,step=.25):
    """All schedules share the actual residual state at forecast origin."""
    P=[]
    for k,cv,(r,t),swap,j,b,e in product([0,4],[.15,.35],[(10,45),(15,90)],[0,1],[-1,1],[-1,1],[-1,1]):
        P.append([t if swap else r,r if swap else t,1+cv*j,k*(1+.15*b),90*(1+.15*e),k,cv])
    P=np.asarray(P)
    r,tau,g,k,T=P[:,:5].T[...,None]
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
    rate[anchor:anchor+2]=1.-drop
    z=(np.zeros_like(g),)*3;H=[];Y=[]
    for u in rate:
        z=interval(z,u-1);H.append(z[1][:,0])
    for u in U.T:
        z=interval(z,u[None]-1);Y.append(z[1])
    h=np.stack(H,axis=-1);y=np.stack(Y,axis=-1)
    assert np.isfinite(y).all()
    return rate,h,y,P


def sample(drop):
    banks={p:bank(p,drop) for p in ('old','recent')}
    X=[];Y=[]
    for i,(k,timing,sd,cv) in enumerate(DESIGN):
        rng=np.random.default_rng(55105+i)
        rate,h,y,p=banks[timing]
        r=rng.choice(np.flatnonzero((p[:,5]==k)&(p[:,6]==cv)),size=N)
        x=np.zeros((N,16,34),'f')
        x[:,:,1]=h[r]+rng.normal(size=(N,16))*sd
        x[:,:,9]=rate;x[:,:,17]=1;x[:,:,19]=1;x[:,:,24]=sd
        X.append(x);Y.append(y[r])
    return t.from_numpy(np.concatenate(X)),contrast(np.array(Y))
@t.no_grad()
def evaluate(m,g,heads,x):
    r=t.arange(len(x))
    j=anchor(x);j=t.where(j>0,j,12)
    h=j[:,None]+t.arange(4)
    history=design(x[:,:,9],h)
    plan=t.as_tensor(PLANS,dtype=t.float32).repeat(len(x),1)
    xx=x.repeat_interleave(3,0)
    doses=t.cat((xx[:,:,9],plan),1)
    act=t.stack([plan,plan*0],2)
    future=design(doses,t.arange(16,24)[None].expand(len(doses),-1)).reshape(len(x),-1,16)
    s=m.m1.states(x)
    prior=m.evidence(x,s)[0]
    w,u,_=m.forecast(xx,act,s.repeat_interleave(3,0),prior.repeat_interleave(3,0))
    res={'replay':(w.exp()[:,:,None]*u[:,:,1]).sum(1).view(-1,3,8),'gru':g(xx,act)[:,:,1,1].view(-1,3,8)}
    for k,mod in heads.items():
        w,p,paths,sd,_,_,_=mod(k,s[r,j-1],s[:,-1],history,x[r[:,None],h,1],x[:,0,24],future)
        v=(w.exp()[:,None]@paths).view(-1,3,8)
        res[k]=v
        if k=='joint':
            res['joint_prior']=(p.exp()[:,None]@paths).view(-1,3,8)
            z=paths.view(-1,4,3,8)
            delta=z[:,:,[0,0,1]]-z[:,:,[1,2,2]]
            a=w.exp()[:,:,None,None]
            res['bd']=(a*(delta-(a*delta).sum(1,keepdim=True)).square()).sum(1)
            var=(w.exp()[:,:,None]*((paths-v.view(-1,1,24)).square()+sd[:,:,None].square())).sum(1).view(-1,3,8)
            res['tv']=var[:,[0,0,1]]+var[:,[1,2,2]]
    return {k:v.numpy() for k,v in res.items()}
def main():
    t.set_num_threads(2)
    rows=[]
    for d in (1.,.5,.25,0.):
        X,Y=sample(d)
        predictions={}
        for seed in SEEDS:
            def get(cls,name,source):
                m=cls();m.load_state_dict(t.load(source/f'{name}{seed}.pt',map_location='cpu',weights_only=True))
                return m.eval()
            m=get(net.Paths,'replay',OLD);g=get(bl.GRU,'gru',OLD)
            heads={k:get(Heads,k,OUT) for k in ('joint','static','base')}
            batches=[evaluate(m,g,heads,xx) for xx in X.split(256)]
            for k in batches[0]:
                z=np.concatenate([b[k] for b in batches]).reshape(Y.shape)
                predictions.setdefault(k,[]).append(z)
        z={k:np.mean(v,0) for k,v in predictions.items()}
        err={k:abs(contrast(v)-Y) for k,v in z.items() if k not in ('bd','tv')}
        if d==0:np.testing.assert_allclose(z['joint'],z['joint_prior'],atol=1e-5)
        for k,v in err.items():
            rows.append(dict(drop=d,model=k,mae=v.mean(),**ci((v-err['joint']).mean((2,3)))))
        for label in ('bd','tv'):
            ix=np.argsort(z[label],axis=1)[:,:N//2]
            val=np.take_along_axis(err['joint'],ix,axis=1).mean()
            # Descriptive only: different estimands under selection.
            rows.append(dict(drop=d,model=label+'_50pct',mae=val,delta='',lo='',hi=''))
        print(d,[(a['model'],round(a['mae'],6)) for a in rows if a['drop']==d],flush=True)
        save('pulse',rows)
if __name__=='__main__':main()
