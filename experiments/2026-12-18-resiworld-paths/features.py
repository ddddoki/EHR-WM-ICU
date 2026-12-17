"""Cache the unchanged patient encoder before training response heads. Never read test outcomes as features."""
from pathlib import Path
import torch as t
import numpy as np
import sys,os,hashlib,time
from scenarios import bank,batch
H=Path(__file__).resolve().parent
ROOT=Path(os.environ.get('RESIWORLD_ROOT',H.parent))
OLD=Path(os.environ.get('PREVIOUS_RUN',H.parent/'resiworld_replay_20261218'))/'outputs'
OUT=H/'outputs'
def anchor(x):
    j=t.arange(1,16,device=x.device)[None]
    return t.where((t.diff(x[:,:,9],dim=1).abs()>1.e-5)&(j<=12),j,0).amax(1)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
@t.no_grad()
def prepare(seed,banks,dev):
    sys.path.insert(0,str(ROOT/'csd_full_revision_20261205'))
    import net
    src=OLD/f'single{seed}.pt'
    m=net.Patient().to(dev)
    m.load_state_dict(t.load(src,map_location=dev,weights_only=True))
    m.eval()
    start=time.time()
    for part,n in [('train',640),('select',128),('val',512),('test',2048)]:
        target=OUT/f'features{seed}_{part}.npz'
        if target.exists():continue
        x=batch(banks,part,n)[0]; result=[]
        for xx in t.as_tensor(x,device=dev).split(256):
            j=anchor(xx)
            state=m.states(xx)
            zz=t.stack((state[t.arange(len(xx),device=dev),j-1],state[:,-1]),1)
            result.append(zz.cpu().numpy())
        np.savez(target.with_suffix('.tmp.npz'),z=np.concatenate(result),xsha=hashlib.sha256(x.tobytes()).hexdigest(),src=sha(src),net=sha(Path(net.__file__)))
        target.with_suffix('.tmp.npz').replace(target)
        print(seed,part,round(time.time()-start,2),flush=True)
if __name__=='__main__':
    t.set_num_threads(2); t.backends.cuda.matmul.allow_tf32=True
    banks={x:bank(x) for x in ['old','recent']}
    for seed in sys.argv[1:]:
        prepare(seed,banks,'cuda' if t.cuda.is_available() else 'cpu')
