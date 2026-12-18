"""Reconstruct identical stepwise baseline forecasts. Keep all arrays private."""
from pathlib import Path
import os,sys,time
os.umask(0o077)
import numpy as np
H=Path(__file__).resolve().parent
B=Path(os.environ.get('RESIWORLD_ROOT',H.parent))
P=H/'private';P.mkdir(exist_ok=True)
A=B/'resiworld_paths_20261218/clinical/private/events.npz'
EXT=B/'resiworld_p0_bridge_20261218/eicu/PRIVATE/inputs.npz'
G=B/'csd_baselines_3AkV8qXz'
W=next(B.glob('csd_world_clinical_20261206.*'))
F=next(B.glob('resiworld_replay_clinical_20261218*/PRIVATE'))
C=P/'history34.npy'
COLS=[1,9,10,11,12,17,18,19,33]
tic=time.monotonic()
def log(*args):print(round(time.monotonic()-tic,2),*args,flush=True)

def prepare():
    # Same split rule as resiworld_paths_20261218/clinical/prepare.py.
    rows=[]
    for f in sorted((B/'m1-two-stage.6SCqroTu/private_all').glob('shard_*.npz')):
        with np.load(f) as z,np.load(B/'m1-gru96.GGYSHJFU/private_all'/f.name) as r:
            rows.append((r['pre'],z['ep'],z['eg'],z['typ'],z['patient'][z['group']==1]))
    X,pp,g,t,reg=map(np.concatenate,zip(*rows));del rows
    va=np.unique(np.r_[reg,pp[g==1]])
    np.random.default_rng(20261204).shuffle(va)
    train=(g==0)&(t!=3)&(np.load(B/'csd_full_revision_20261205/fold.npy')[pp]!=3)
    val=(g==1)&(t!=3)&np.isin(pp,va[1::2])
    ix=np.r_[np.flatnonzero(train),np.flatnonzero(val)]
    assert (train.sum(),val.sum())==(43433,782)
    rows=[]
    for f in sorted((B/'csd_scaling_20261204/reserved').glob('part*.npz')):
        with np.load(f) as z:
            if 'sx' in z:rows.append((z['sx'],z['sp']))
    xx,pi=map(np.concatenate,zip(*rows));del rows
    with np.load(A) as e:
        np.testing.assert_array_equal(e['pid'],np.r_[pp[ix],pi])
        np.testing.assert_array_equal(e['part'],np.repeat([0,1,2],[43433,782,23060]))
        x=np.concatenate([X[ix],xx]).astype('f',copy=False)
        np.testing.assert_array_equal(e['x'],x[:,:,COLS])
    assert x.shape==(67275,48,34) and np.isfinite(x).all()
    tmp=P/('history'+str(os.getpid())+'.npy')
    np.save(tmp,x);tmp.replace(C)
    log('aligned',x.shape)

def run():
    import torch as t
    from device import choose
    from torch import nn
    t.set_num_threads(2);t.set_num_interop_threads(1)
    t.backends.mha.set_fastpath_enabled(False)
    sys.path.insert(0,str(W))
    from world_clinical import ICUWorld
    from prepare import pack
    class GRU(nn.Module):
        # Exact architecture and median MAP readout from the archived action GRU.
        def __init__(self):
            super().__init__()
            self.encoder=nn.GRU(34,96,2,batch_first=True)
            self.decoder=nn.GRU(2,96,2,batch_first=True)
            self.head=nn.Linear(96,6)
        def forward(self,x,a):
            _,h=self.encoder(x)
            z,_=self.decoder(a,h)
            return self.head(z).reshape(len(x),8,2,3)[:,:,1,1]
    @t.inference_mode()
    def forward(model,kind,x,a,external):
        t.set_float32_matmul_precision('highest' if external else 'high')
        t.backends.cudnn.allow_tf32=not external
        values=[];err=0.
        for i in range(0,len(x),512):
            h,u=(t.as_tensor(k[i:i+512],device=device,dtype=t.float32) for k in (x,a))
            if kind=='gru':h=h.clamp(-15,15);u=u.contiguous().clamp(-15,15)
            def predict(action):
                q=model(h,action)
                return q[:,:,1] if kind=='ehr' else q
            v=predict(u)
            # Check causal prefixes on every row, for both online observation times.
            for k in ([1,2] if i==0 or device!='cpu' else []):
                ue=u.clone();ue[:,k:]=.25+ue[:,k:]*.2
                diff=(predict(ue)[:,:k]-v[:,:k]).abs().max()
                err=max(err,float(diff));assert float(diff)<1.e-5
            values.append(v.cpu().numpy())
        z=np.concatenate(values)
        assert z.shape==(len(x),8) and np.isfinite(z).all()
        log('prefix max',kind,external,err)
        return z
    x=np.load(C,mmap_mode='c')
    with np.load(A) as e:
        np.testing.assert_array_equal(e['x'],x[:,:,COLS])
        u=e['a']
    with np.load(EXT) as e:xe=e['x'];ue=e['a']
    assert xe.shape==(6877,48,34) and ue.shape==(6877,8,2)
    samples={'gru':(x,xe),'ehr':(pack(x),pack(xe))}
    for seed in (1203,1204,1205):
        device=choose();log('starting',seed,device)
        out={}
        for k,(xx,ex) in samples.items():
            m,p=(GRU(),G/f'GRU_{seed}.pt') if k=='gru' else (ICUWorld('EHR'),W/f'EHR_{seed}/backbone.pt')
            m.load_state_dict(t.load(p,map_location='cpu',weights_only=True));m.to(device).eval()
            z=forward(m,k,xx,u,False)
            with np.load(F/f'seed{seed}.npz') as arch:q=arch[k]
            err=np.abs(z[-23060:]-q)
            log('archive difference (mmHg) mean/max',seed,k,15*float(err.mean()),15*float(err.max()))
            assert err.mean()<.002 and err.max()<.10
            # Consistent precision across development, reserved and external predictions.
            out[k]=z
            out['e'+k]=forward(m,k,ex,ue,True)
        np.savez(P/f'base{seed}.npz',**out)
        log('done',seed)
if __name__=='__main__':
    if not C.exists() or '--prepare' in sys.argv:prepare()
    if '--prepare' not in sys.argv:run()
