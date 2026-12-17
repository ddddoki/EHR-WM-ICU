"""Secondary ablations. Same training loop as joint; tie outputs or tie drug timescales."""
import sys,time,copy,json
import numpy as np
import torch as t
from train import Heads,fit,data,bank,OUT,evaluate
class Ablate(Heads):
    def __init__(self,which):
        super().__init__()
        self.which=which
        if which=='same_direct': ix=[0]*4
        elif which=='same45': ix=[2]*4
        else: ix=[0,1,2,3]
        self.ref.copy_(self.ref[ix]);self.filt.copy_(self.filt[ix])
    def step(self,z):
        output=super().step(z)
        opts={'single_direct':[0]*4,'two_wide':[0,3,0,3],'two_mid':[1,2,1,2]}
        if self.which in opts:
            return tuple(x[:,opts[self.which]] for x in output)
        return output
def ablate(seed,banks,dev):
    tr,va=[data(banks,p,seed,dev) for p in ('train','select')]
    start=time.time();meta={};models={}
    for kind in ['single_direct','two_wide','two_mid','same_direct','same45']:
        t.manual_seed(seed)
        model=Ablate(kind).to(dev)
        model,info=fit('joint',model,tr,va,seed)
        models[kind]=model;meta[kind]=info
        print(kind,info['epoch'],round(time.time()-start,2),flush=True)
    z=evaluate(models,'test',seed,banks,dev)
    np.savez(OUT/f'ablate{seed}.npz',**{k:v for k,v in z.items() if any(k=='test_'+name+s for name in models for s in ('','_prior','_path','_w'))})
    (OUT/f'ablate{seed}.json').write_text(json.dumps(meta))
if __name__=='__main__':
    t.set_num_threads(2);t.backends.cuda.matmul.allow_tf32=False
    banks={p:bank(p) for p in ['old','recent']}
    for s in sys.argv[1:]:
        ablate(int(s),banks,'cuda' if t.cuda.is_available() else 'cpu')
