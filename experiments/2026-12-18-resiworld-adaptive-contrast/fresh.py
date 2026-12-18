"""Fresh synthetic panel, isolated from the training and selection inputs."""
from pathlib import Path
import os,sys,hashlib,time,json
import numpy as np,torch as t
from itertools import product
HOME=Path(__file__).resolve().parent
BASE=Path(os.environ.get("RESIWORLD_ROOT",HOME.parent))
OLD=BASE/'resiworld_adaptive_20261218'
sys.path.insert(0,str(OLD))
import prepare as pre
from gates import get,extract,Gate,checked,combine,sparsemax
from prepare import tr,load,SEEDS,DESIGN,EQ
P=HOME/'private';OUT=HOME/'results'
def start():
    t.set_num_threads(2);t.set_num_interop_threads(1)
    for d in (P,OUT):d.mkdir(exist_ok=True)
def sim(timing,pairs,step=.25):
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
    rate[anchor:anchor+2]=0.
    z=(np.zeros_like(g),)*3;H=[];Y=[]
    for u in rate:
        z=interval(z,u-1);H.append(z[1][:,0])
    for u in pre.U.T:
        z=interval(z,u[None]-1);Y.append(z[1])
    return rate,np.stack(H,axis=-1),np.stack(Y,axis=-1),params
@t.no_grad()
def main():
    start();t0=time.time()
    pre.META['fresh']=(99120,1024,1.)
    pairs=[(12,70),(25,100)]
    banks={}
    for timing in ('old','recent'):
        for x,y in zip(pre.simulate(timing,1.,False),sim(timing,[(10,45),(15,90)])):np.testing.assert_array_equal(x,y)
        banks[timing]=sim(timing,pairs)
        assert abs(banks[timing][2]-sim(timing,pairs,.125)[2]).max()<1.e-5
    x,a,y=pre.panel('fresh',banks)
    assert y.shape==(16384,3,8)
    x,j,hist,yh,sd,future=pre.make_inputs(x,a)
    np.savez(P/'fresh.npz',hist=hist.numpy(),yh=yh.numpy(),sd=sd.numpy(),future=future.numpy(),y=y)
    print('Fresh simulator validated',flush=True)
    for seed in SEEDS:
        z=pre.encode('fresh',seed,x,j,a)
        gru=load(pre.GRU(),pre.OLD/f'gru{seed}.pt')
        rows=[]
        for xx,aa in zip(x.split(512),t.from_numpy(a).split(512)):
            u=aa.reshape(-1,8)
            rows.append(gru(xx.repeat_interleave(3,0),t.stack([u,u*0],2)).reshape(-1,3,8))
        np.savez(P/f'fresh_{seed}.npz',z=z.numpy(),GRU=t.cat(rows).numpy())
        print(seed,len(z),round(time.time()-t0,1),flush=True)
    print('fresh complete',flush=True)
if __name__=='__main__':main()
