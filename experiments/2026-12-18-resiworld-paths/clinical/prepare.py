"""Precompute frozen patient representations inside the approved clinical runtime."""
import os,sys,time,argparse,json
from pathlib import Path
os.umask(0o077)
import numpy as np
import torch
torch.set_num_threads(2)
a=argparse.ArgumentParser()
for k in ('core','pre','data','test','frozen','private'):
    a.add_argument('--'+k,type=Path,required=True)
a.add_argument('--gpu',action='store_true')
args=a.parse_args()
sys.path.insert(0,str(args.core))
from net import Paths
dev='cuda' if args.gpu else 'cpu'
start=time.time()
def status(*s):print(round(time.time()-start,1),*s,flush=True)
out=args.private
out.mkdir(mode=0o700,exist_ok=True,parents=True)
def join(rows):return tuple(np.concatenate(v) for v in zip(*rows))
rows=[]
for f in sorted(args.data.glob('shard_*.npz')):
    with np.load(f) as z, np.load(args.pre/f.name) as r:
        rows.append((r['pre'],z['act'][:,:,:2],z['fy'][:,:,1],z['ep'],z['eg'],z['typ'],z['patient'][z['group']==1]))
X,A,Y,P,G,T,R=join(rows)
del rows
val=np.unique(np.r_[R,P[G==1]])
np.random.default_rng(20261204).shuffle(val)
train=(G==0)&(T!=3)&(np.load(args.core/'fold.npy')[P]!=3)
sel=(G==1)&(T!=3)&np.isin(P,val[1::2])
assert train.sum()==43433 and np.unique(P[train]).size==3135
assert not np.intersect1d(P[train],P[sel]).size
rows=[]
for f in sorted(args.test.glob('part*.npz')):
    with np.load(f) as z:
        if 'sx' in z:rows.append((z['sx'],z['sa'][:,:,:2],z['sy'][:,:,1],z['sp']))
x,u,y,p=join(rows)
del rows
with np.load(args.frozen/'sample.npz') as v:
    np.testing.assert_array_equal(v['p'],p)
    np.testing.assert_array_equal(v['y'],y)
status('train/selection/test',train.sum(),sel.sum(),len(x),'patients',*(len(np.unique(t)) for t in [P[train],P[sel],p]))
# The two partitions reindex separately. Raw numeric codes cannot be joined between them.
assert json.loads((args.test/'ready.json').read_text())['development_overlap']==0
status('partition-local numeric codes reused',len(np.intersect1d(P[train|sel],p)))
idx=np.r_[np.where(train)[0],np.where(sel)[0]]
X=np.concatenate([X[idx],x]).astype('f')
A=np.concatenate([A[idx],u]).astype('f')
Y=np.concatenate([Y[idx],y]).astype('f')
P=np.concatenate([P[idx],p])
part=np.repeat([0,1,2],[train.sum(),sel.sum(),len(x)])
assert np.isfinite(X).all() and np.isfinite(A).all()
status('XAY',X.shape,A.shape,Y.shape,np.isfinite(Y[part==0]).mean(0))
np.savez(out/'events.npz',x=X[:,:, [1,9,10,11,12,17,18,19,33]],a=A,y=Y,pid=P,part=part)
with torch.no_grad():
    for seed in [1203,1204,1205]:
        target=out/f'cache{seed}.npz'
        if target.exists():continue
        m=Paths()
        m.load_state_dict(torch.load(args.core/f'f3_s{seed}/path.pt',map_location='cpu',weights_only=True))
        m=m.m1.to(dev).eval()
        z=[]
        for j in range(0,len(X),512):
            xx=torch.as_tensor(X[j:j+512],device=dev)
            with torch.autocast('cpu',dtype=torch.bfloat16,enabled=(dev=='cpu')):
                h=m.states(xx)[:,[-5,-1]].float()
            pp=m.head(h)
            z.append(pp.cpu().numpy())
            if j in [0,2048,20480,40960,61440]:status(seed,dev,j)
        f=np.concatenate(z)
        assert np.isfinite(f).all()
        np.savez(target,p=f)
        status(seed,'training NE gain percentiles',np.percentile(f[part==0,1,6],[5,25,50,75,95]))
status('done')
