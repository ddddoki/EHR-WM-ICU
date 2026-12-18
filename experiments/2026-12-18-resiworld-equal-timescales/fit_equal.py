"""Equal-capacity response dictionaries. Run in a sibling of resiworld_paths_20261218."""
import os, sys, time, json, hashlib
from pathlib import Path
from itertools import combinations
import numpy as np
import torch as t

HERE=Path(__file__).resolve().parent
SRC=Path(os.environ.get("RESI_PATHS",HERE.parent/"resiworld_paths_20261218"))
sys.path.insert(0,str(SRC))
import train as tr
from scenarios import bank,DESIGN
OUT=HERE/'private'
SEEDS=(1203,1204,1205)
CONFIGS={'A':[0]*4, 'B':[2]*4, 'C':[1,2]*2, 'D':[0,3]*2, 'E':[0,1,2,3],
         'S10':[1]*4, 'S90':[3]*4, 'D0_10':[0,1]*2, 'D0_45':[0,2]*2,
         'D10_90':[1,3]*2, 'D45_90':[2,3]*2}
assert {tuple(sorted(set(v))) for v in CONFIGS.values()}=={x for k in (1,2,4) for x in combinations(range(4),k)}
assert len(CONFIGS)==11
def build(ids,seed,dev):
    t.manual_seed(seed)
    m=tr.Heads()  # Never reindex or tie any output. Change only non-trainable buffers.
    ref,filt=tr.templates()
    m.ref.copy_(ref[ids])
    m.filt.copy_(filt[ids])
    return m.to(dev)
def digest(m):
    h=hashlib.sha256()
    for p in m.parameters():h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()
def check(m,train):
    assert sum(p.numel() for p in m.parameters() if p.requires_grad)==33196
    q=t.arange(0,len(train[0]),32)
    loss=m.loss('joint',*[a[q] for a in train])[-1]
    g=t.autograd.grad(loss,m.read.weight)[0].reshape(4,tr.L+3,-1)
    assert t.isfinite(g).all() and (g.norm(dim=2)>0).all()
    assert t.pdist(g.flatten(1)).min()>0
    return g.flatten(1).norm(dim=1).tolist()
@t.no_grad()
def predict(m,x):
    out=[]
    for chunk in t.arange(len(x[0])).split(1024):
        w,_,u,*_=m("joint",*[a[chunk] for a in x])
        out.append((w.exp()[:,None]@u).reshape(-1,3,8).cpu().numpy())
    return np.concatenate(out).reshape(16,-1,3,8)
def main():
    t.set_num_threads(2)
    t.backends.cuda.matmul.allow_tf32=False
    dev=sys.argv[1]
    assert dev in ('cuda','cpu')
    if dev=='cuda':
        assert t.cuda.is_available() and t.cuda.device_count()==1
    print('device',dev,'torch',t.__version__,'numpy',np.__version__,flush=True)
    OUT.mkdir(exist_ok=True)
    banks={p:bank(p) for p in ['old','recent']}
    src_hash={p.name:tr.sha(p) for p in [SRC/'train.py',SRC/'features.py',SRC/'scenarios.py',Path(__file__),HERE/'PROTOCOL.md']}
    t0=time.time()
    for seed in SEEDS:
        dest=OUT/f'pred{seed}.npz'
        if dest.exists():
            assert json.loads((OUT/f'fit{seed}.json').read_text())['sha']==src_hash
            continue
        prev=json.loads((tr.OUT/f'fit{seed}.json').read_text())
        for name in ('train.py','features.py','scenarios.py'):assert prev['sha256'][name]==src_hash[name]
        train,select=[tr.data(banks,p,seed,dev) for p in ('train','select')]
        test,truth,n=tr.data(banks,'test',seed,dev)
        assert n==2048 and len(train[0])==10240 and len(select[0])==2048
        meta=dict(seed=seed,parameters=33196,device=dev,torch=str(t.__version__),numpy=np.__version__,sha=src_hash,
                  encoder=tr.sha(tr.OLD/f'single{seed}.pt'),design=DESIGN,runs={})
        pred=dict(truth=truth['truth'])
        with np.load(tr.OLD/f'pred{seed}.npz') as leg:
            assert np.array_equal(pred['truth'],leg['test_truth'])
            pred['GRU']=leg['test_gru']
        start_hash=None
        for name,ids in CONFIGS.items():
            init=build(ids,seed,dev)
            ident=digest(init)
            if start_hash is None:start_hash=ident
            assert ident==start_hash
            g=check(init,train)
            model,run=tr.fit('joint',init,train,select,seed)
            assert len(run['validation'])==16 and run['epoch']==1+np.argmin(run['validation'])
            run.update(ids=ids,init=ident,gradient_norms=g,head_params=33196)
            meta['runs'][name]=run
            assert t.pdist(model.read.weight.reshape(4,-1)).min()>0
            pred[name]=predict(model,test)
            assert pred[name].shape==(16,n,3,8) and np.isfinite(pred[name]).all()
            t.save(model.state_dict(),OUT/f'{name}_{seed}.pt')
            if name=='E':
                with np.load(tr.OUT/f'pred{seed}.npz') as orig:
                    assert np.array_equal(pred['truth'],orig['test_truth'])
                    meta['max_abs_diff_previous_E']=float(np.abs(pred[name]-orig['test_joint']).max())
            print(seed,name,'epoch',run['epoch'],'val',round(min(run['validation']),7),'seconds',round(time.time()-t0,2),flush=True)
        meta['seconds_elapsed']=time.time()-t0
        (OUT/f'fit{seed}.json').write_text(json.dumps(meta,indent=2))
        np.savez(OUT/f'tmp{seed}.npz',**pred)
        (OUT/f'tmp{seed}.npz').replace(dest)
        print('complete seed',seed,'E vs previous max difference',meta['max_abs_diff_previous_E'],flush=True)
    print('fit complete',round(time.time()-t0,2),flush=True)
if __name__=='__main__':main()
