"""Aligned loss targets for tied paths, and paired thinning of frozen replay."""
from pathlib import Path
import sys,csv,time
import numpy as np
import torch as t
H=Path(__file__).resolve().parent
OLD=H.parents[1]/'resiworld_paths_20261218'
sys.path.insert(0,str(OLD))
import train as tr
from scenarios import bank
class Tied(tr.Heads):
    def __init__(self,ids):
        super().__init__()
        self.ids=ids
        self.ref.copy_(self.ref[ids].clone())
        self.filt.copy_(self.filt[ids].clone())
    def step(self,z):
        raw=self.read(self.trunk(z)).view(-1,4,tr.L+3)[:,self.ids]
        gain=1+.65*raw[:,:,1].tanh()
        adj=.95*raw[:,:,3:].tanh()
        f=t.matmul(self.filt[None],adj.unsqueeze(-1)).squeeze(-1)
        return raw[:,:,0],gain[:,:,None]*self.ref+f,.04+.32*raw[:,:,2].sigmoid(),adj
def contrast(x):return x[...,[0,0,1],:]-x[...,[1,2,2],:]
def err(x,y):return np.abs(contrast(x)-contrast(y)).mean((-1,-2))
@t.no_grad()
def thin(d,seed,truth,dev):
    m=tr.Heads().to(dev)
    m.load_state_dict(t.load(tr.OUT/f'joint{seed}.pt',map_location=dev,weights_only=True))
    m.eval()
    start,now,hist,y,sd,future=d
    prior,old,_,_=m.step(start)
    est=t.bmm(old,hist.transpose(1,2))
    paths=t.bmm(m.step(now)[1],future.transpose(1,2))
    rng=np.random.default_rng(13145)
    eps=t.as_tensor(rng.standard_normal(y.shape),device=dev,dtype=y.dtype)
    out={}
    from itertools import combinations
    for scale,n in [(1,0),(1,1),(1,2),(1,4),(2,4),(4,4),(8,4),(4,1)]:
        ll=-.5*(est-(y+(scale**2-1)**.5*sd[:,None]*eps)[:,None]).square()/((sd[:,None,None]*scale)**2+.08**2)
        es=[]
        for ii in combinations(range(4),n):
            w=(prior+ll[:,:,list(ii)].sum(2)).softmax(1)
            x=(w[:,None]@paths).cpu().numpy().reshape(16,-1,3,8)
            es.append(x)
        out[f'frozen_n{n}_noise{scale}']=np.array(es)
    return out
if __name__=='__main__':
    t.set_num_threads(2);t.backends.cuda.matmul.allow_tf32=False
    dev='cuda' if t.cuda.is_available() else 'cpu'
    print('device',dev,flush=True)
    banks={p:bank(p) for p in ['old','recent']}
    allscores=[];t0=time.time()
    for seed in (1203,1204,1205):
        a,b=[tr.data(banks,p,seed,dev) for p in ('train','select')]
        models={}
        for kind,ids in dict(one_direct=[0]*4,one_45=[2]*4,two_wide=[0,3]*2,two_mid=[1,2]*2).items():
            t.manual_seed(seed)
            model,info=tr.fit('joint',Tied(ids).to(dev),a,b,seed)
            models[kind]=model
            print(seed,kind,info['epoch'],round(time.time()-t0,1),flush=True)
        z=tr.evaluate(models,'test',seed,banks,dev)
        y=z['test_truth']
        for k in models:
            pp=z['test_'+k+'_path']
            assert np.array_equal(pp[:,:,:2],pp[:,:,2:])
        scores={k:z['test_'+k][None] for k in models}
        with np.load(tr.OUT/f'pred{seed}.npz') as old:
            assert np.array_equal(y,old['test_truth'])
            for k in ['joint','joint_prior','static','oracle','population','gru']:
                if 'test_'+k in old:scores[k]=old['test_'+k][None]
        with np.load(tr.OLD/f'pred{seed}.npz') as leg:
            scores['gru']=leg['test_gru'][None]
        scores.update(thin(tr.data(banks,'test',seed,dev)[0],seed,y,dev))
        for a1,b1 in [('joint','frozen_n4_noise1'),('joint_prior','frozen_n0_noise1')]:
            np.testing.assert_allclose(scores[a1],scores[b1],atol=3e-6)
        allscores.append(scores)
    with (H/'summary.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['method','mae','delta_vs_joint','lo95','hi95','seed1203','seed1204','seed1205'])
        for k in scores:
            def errors(q):
                return np.abs(contrast(q)-contrast(y.astype(float))).mean((-1,-2)).mean(-3)
            pp=np.array([r[k] for r in allscores],float)
            vals=errors(pp)
            ens=errors(pp.mean(0))
            d=ens-errors(np.mean([r['joint'] for r in allscores],0,dtype=float))
            margin=1.96*np.sqrt(d.var(axis=1,ddof=1).sum()/d.shape[1])/len(d)
            w.writerow([k,ens.mean(),d.mean(),d.mean()-margin,d.mean()+margin,*vals.mean((1,2))])
            print(k,ens.mean(),flush=True)
