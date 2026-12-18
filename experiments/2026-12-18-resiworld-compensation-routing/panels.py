"""History reconstruction and independent simulator splits. No row or class labels passed to estimators."""
from pathlib import Path
import os,sys,time,numpy as np,torch as t
HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get('RESIWORLD_ROOT',HERE.parent))
LAST=ROOT/'resiworld_gate2_20261218'
sys.path.insert(0,str(LAST))
from fresh import pre,sim,get,SEEDS,EQ,load,tr,extract,checked,combine
from learn import make,Residual,strength
import assess as ev
P=HERE/'private';OUT=HERE/'results'
NEW={'D':(99620,1024,[(14,65),(27,95)]),'X':(99680,512,[(6,35),(40,135)])}
OLD={'fresh':(99120,1024,[(12,70),(25,100)]),'confirm':(99320,512,[(18,55),(35,85)])}
def start():
    t.set_num_threads(2);t.set_num_interop_threads(1)
    for h in [P,OUT]:h.mkdir(exist_ok=True)
def inputs(part,seed):
    if part in NEW:
        with np.load(P/f'{part}.npz') as a,np.load(P/f'{part}_{seed}.npz') as b:
            return {k:t.from_numpy(z[k]) for z in [a,b] for k in z.files}
    if part=='confirm':
        with np.load(LAST/'private'/f'confirm_{seed}.npz') as z:return {k:t.from_numpy(z[k]) for k in z.files}
    return ev.inputs(part,seed)
def data(part):
    if part in NEW or part in OLD:
        key,n,pairs=(NEW|OLD)[part]
        pre.META[part]=(key,n,1.)
        b={q:sim(q,pairs) for q in ['old','recent']}
        if part in NEW:
            for q in b:assert abs(b[q][2]-sim(q,pairs,.125)[2]).max()<1.e-5
    else:b={q:pre.simulate(q,pre.META[part][2],part=='novel') for q in ['old','recent']}
    x,a,y=pre.panel(part,b)
    x,j,h,obs,sd,f=pre.make_inputs(x,a)
    fields=dict(hist=h,yh=obs,sd=sd,future=f,y=t.from_numpy(y))
    if part not in NEW:
        old=inputs(part,SEEDS[0])
        for k,v in fields.items():assert t.equal(v,old[k]),(part,k)
    return x,a,j,fields
def history(x):
    y=x[:,8:,1].clone()
    delta=t.diff(x[:,7:,9],dim=1)
    return y,delta,x[:,0,24].clone()
@t.no_grad()
def run():
    start();tic=time.time()
    for part in NEW:
        x,a,j,f=data(part)
        np.savez(P/f'{part}.npz',**{k:v.numpy() for k,v in f.items()})
        for seed in SEEDS:
            z=pre.encode(part,seed,x,j,a)
            g=load(pre.GRU(),pre.OLD/f'gru{seed}.pt')
            rows=[]
            for xx,aa in zip(x.split(512),t.from_numpy(a).split(512)):
                u=aa.reshape(-1,8)
                rows.append(g(xx.repeat_interleave(3,0),t.stack([u,u*0],2)).reshape(len(xx),3,8))
            np.savez(P/f'{part}_{seed}.npz',z=z.numpy(),GRU=t.cat(rows).numpy())
            print(part,seed,len(x),'elapsed',round(time.time()-tic,2),flush=True)
    print('encoded',flush=True)
if __name__=='__main__':run()
