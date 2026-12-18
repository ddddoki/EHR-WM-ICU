"""Replicate the frozen CPU bfloat16 eICU encoder. No external labels here."""
from pathlib import Path
import os,sys,time,hashlib,numpy as np,torch
os.umask(0o077)
HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get('RESIWORLD_ROOT',HERE.parent))
REV=ROOT/'csd_full_revision_20261205'
SRC=ROOT/'resiworld_p0_bridge_20261218/eicu/PRIVATE/inputs.npz'
P=HERE/'private';P.mkdir(exist_ok=True)
sys.path.insert(0,str(REV))
from net import Paths
@torch.inference_mode()
def run():
    torch.backends.mha.set_fastpath_enabled(False)
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    x=np.load(SRC)['x'];assert x.shape==(6877,48,34)
    print('start',hashlib.sha256(SRC.read_bytes()).hexdigest(),flush=True)
    t=time.time()
    for seed in (1203,1204,1205):
        model=Paths()
        model.load_state_dict(torch.load(REV/f'f3_s{seed}/path.pt',map_location='cpu',weights_only=True))
        encoder=model.m1.eval();states=[]
        for i in range(0,len(x),128):
            z=torch.as_tensor(x[i:i+128],dtype=torch.float32)
            with torch.autocast('cpu',dtype=torch.bfloat16):
                h=encoder.states(z)[:,[-5,-1]].float()
            states.append(encoder.head(h).numpy())
        p=np.concatenate(states);assert np.isfinite(p).all()
        np.save(P/f'eicu{seed}.npy',p)
        print('cached',seed,p.shape,round(time.time()-t,2),flush=True)
if __name__=='__main__':run()
