"""Read-only inference on clinical checkpoints. No training or optimization."""
from pathlib import Path
import os, sys, json, hashlib, time
import numpy as np
import torch as t
from torch import nn
import truth
os.umask(0o077)
D=Path(__file__).resolve().parent
R=Path(os.environ.get('RESIWORLD_ROOT',D.parent))
O=D/'results';P=D/'private'
for q in [P,O]:q.mkdir(exist_ok=True)
A=R/'resiworld_paths_20261218/clinical/private'
B=R/'resiworld_evidence_20261218'
L=R/'resiworld_online_20261218'
G=R/'csd_baselines_3AkV8qXz'
W=next(R.glob('csd_world_clinical_20261206.*'))
E=R/'resiworld_p0_bridge_20261218/eicu/PRIVATE/inputs.npz'
sys.path[:0]=[str(L),str(B),str(W)]
if '--cpu' not in sys.argv:sys.argv.append('--cpu')
import online as m, bridge, train as tr
from world_clinical import ICUWorld
from prepare import pack
m.DEVICE=tr.dev='cpu'
from online import arr, T, mix, log
t.backends.mha.set_fastpath_enabled(False)
t.set_num_threads(2)
GAIN=json.loads((B/'evidence_summary.json').read_text())['log_dose_gain']/15
hashes={}
def state(p):
    hashes[str(p.relative_to(R))]=hashlib.sha256(p.read_bytes()).hexdigest()
    return t.load(p,map_location='cpu',weights_only=True)
def freeze(q,s):
    q.load_state_dict(s)
    return q.eval().requires_grad_(False)
class GRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.GRU(34,96,2,batch_first=True)
        self.decoder=nn.GRU(2,96,2,batch_first=True)
        self.head=nn.Linear(96,6)
    def forward(self,x,a):
        _,h=self.encoder(x.clamp(-15,15))
        z,_=self.decoder(a.contiguous().clamp(-15,15),h)
        return self.head(z).reshape(len(x),8,2,3)[:,:,1,:]
def load(seed):
    s=state(B/'private'/f'head{seed}_full.pt')
    return (freeze(tr.Head(len(s['loc'])),s['params']),s,
            freeze(GRU(),state(G/f'GRU_{seed}.pt')),
            freeze(ICUWorld('EHR'),state(W/f'EHR_{seed}/backbone.pt')),
            state(L/'private'/f'online{seed}.pt'))
def evaluate(models,X,x,p,ll,u):
    rw,s,g,e,_=models
    rows=[]
    for i in tr.slices(len(x),512):
        a=u[i]
        d=tr.make(x[i],a,p[i])
        v=x[i,-1,1:2].clamp(0,15)
        d.update(full=ll[i],g0=t.full_like(v,GAIN),
          hold0=d['contrast'][:,0]*p[i,1,6:7]*v/v.log1p().clamp_min(1e-5))
        d['f']=((d['f']-s['loc'])/s['scale']).clamp(-5,5)
        mu,w,_,_,var=rw(d,'full')
        q=g(T(X[i]),a)
        ehr=e(T(pack(X[i])),a)[:,:,1]
        rows.append((mu,w,var,q[:,:,1],ehr,(q[:,:,2]-q[:,:,0]).abs()))
    return [t.cat(a) for a in zip(*rows)]
def update(models,x,a,c,out):
    states=models[-1]
    mu,w,var,gru,ehr,width=out
    y={};errors={}
    for key,base in [('rw',mix(w,mu)),('gru',gru),('ehr',ehr)]:
        z=m.features(x,a,base,w,mu,c)
        errors[key+'_err']=15*z['e'].abs().sum(1)/z['n'][:,0]
        y[key]=z['base']
        y[key+'_simple']=z['base']+.3*z['avg']
        k=key+('_online' if key=='rw' else '_adapt')
        y[k]=m.apply(states[k],z)
        if key=='rw':
            dx,dw=bridge.read(z,states[k])
            post=w+dw
            offsets=m.apply(states[k],z,remove=True)-z['base']
            pm=mu[:,:,3:]+offsets[:,None]
            t.testing.assert_close(mix(post,pm),y[k],rtol=1e-5,atol=4.e-6)
            y['same_no_path']=z['base']+offsets
            y['rw_level']=m.apply(states['rw_level'],z)
    return y,post,pm,var[:,3:],width[:,3:],errors
def data(name):
    ext=name=='eicu'
    c=np.load(L/'private'/('eicu_time.npz' if ext else 'timecheck.npz'))
    if ext:
        ev=np.load(E);ii=np.flatnonzero(np.isfinite(c['map60']).any(1))
        index=ii;X=ev['x'][ii];ll=ev['ll'][ii];pid=None
    else:
        ev=np.load(A/'events.npz')
        h=ev['part']==2
        good=(h&c['aligned60']&np.isfinite(c['map60']).any(1)&
              (ev['x'][:,-1,8]==0)&np.isfinite(ev['y'][:,3:]).any(1))
        ii=np.flatnonzero(good); index=np.flatnonzero(good[h])
        X=np.load(L/'private/history34.npy',mmap_mode='r')[ii]
        pid=ev['pid'][ii];ll=np.load(B/'private/evidence.npz')['full'][ii]
    assert len(ii)==(6741 if ext else 8956)
    x=X[:,:,[1,9,10,11,12,17,18,19,33]]
    if not ext:np.testing.assert_array_equal(ev['x'][ii],x)
    inf={k:T(c[k][ii]) for k in ['map60','chart60']}
    return ii,index,X,T(x),T(ll),T(ev['a'][ii]),pid,inf
def representation(name,ii,seed):
    if name=='mimic':return T(np.load(A/f'cache{seed}.npz')['p'][ii])
    return T(np.load(R/f'resiworld_clinical_gate_20261218/private/eicu{seed}.npy')[ii])
@t.inference_mode()
def factual(name):
    ii,index,X,x,ll,a,pid,c=data(name)
    rows=[];check=[]
    for seed in m.SEEDS:
        log('replay',name,seed,len(index))
        models=load(seed);p=representation(name,ii,seed)
        out=evaluate(models,X,x,p,ll,a)
        y,post,pm,v,q,errors=update(models,x,a,c,out)
        z=np.load(L/'private'/f'{name}{seed}.npz')
        for k,b in y.items():
            err=np.abs(z[k][index]-arr(b))*15
            check.append(dict(seed=seed,key=k,avg_mmHg=float(err.mean()),max_mmHg=float(err.max())))
            assert err.mean()<.002 and err.max()<.1,check[-1]
        between=mix(post,(pm-y['rw_online'][:,None])**2)
        rows.append(dict(between=between,within=v,pred=y['rw_online'],qwidth=15*q,**errors))
    z={k:t.stack([l[k] for l in rows]) for k in rows[0]}
    u={k:v.mean(0) for k,v in z.items()}
    d=dict(idx=index,between=225*arr(u['between']),
        total=225*arr(u['between']+u['within']+z['pred'].var(0,unbiased=False)),
        history=15*arr(x[:,-12:,0].std(1)),**{k:arr(v) for k,v in u.items() if k.endswith('_err') or k=='qwidth'})
    assert all(np.isfinite(v).all() for v in d.values())
    np.savez_compressed(P/f'{name}_frozen.npz',**d)
    (O/f'{name}_check.json').write_text(json.dumps(dict(rows=len(index),checks=check,weights=hashes),indent=2)+'\n')
    log('verified',name,max(i['avg_mmHg'] for i in check))
@t.inference_mode()
def sim():
    ii,index,X,x,ll,a,pid,c=data('mimic')
    k=arr(a[:,1,0]>1e-5)
    ii,X,x,ll,a,pid=ii[k],X[k],x[k],ll[k],a[k],pid[k]
    ticks=c['chart60'][k]
    plans=truth.plans(a)
    scenarios=list(truth.generate(x,a,ticks,m.noise_scale(x)))
    log('semi-synthetic',len(ii),len(np.unique(pid)))
    acc={name:[] for name,_,_ in scenarios}
    for seed in m.SEEDS:
        models=load(seed);p=representation('mimic',ii,seed)
        out=[]
        for j in range(3):
            log('rollout',seed,j)
            o=evaluate(models,X,x,p,ll,plans[:,j])
            if j:
                for key in range(6):
                    b=o[key];v=out[0][key]
                    if key!=1:b=b[...,:2];v=v[...,:2]
                    t.testing.assert_close(b,v,atol=1.e-5,rtol=1.e-5)
            out.append(o)
        for name,prefix,_ in scenarios:
            tmp=[update(models,x,plans[:,j],dict(map60=prefix,chart60=ticks),out[j]) for j in range(3)]
            post=tmp[0][1]
            for elem in tmp[1:]:t.testing.assert_close(elem[1],post,atol=1.e-5,rtol=1.e-5)
            z={k:t.stack([v[0][k] for v in tmp],1)*15 for k in tmp[0][0]}
            pm=t.stack([v[2] for v in tmp],1)*15
            var=225*t.stack([v[3] for v in tmp],1)
            width=15*t.stack([v[4] for v in tmp],1)
            i=[0,0,1];j=[1,2,2]
            row={k:arr(v[:,i]-v[:,j]) for k,v in z.items()}
            dm=pm[:,i]-pm[:,j]
            row['bdelta']=arr(((dm-T(row['rw_online'])[:,:,None,:]).square()*post[:,None,:,None]).sum(2))
            vu=var+((pm-z['rw_online'][:,:,None,:]).square()*post[:,None,:,None]).sum(2)
            row.update(levelvar=arr(vu[:,i]+vu[:,j]),width=arr(width[:,i]+width[:,j]),level=arr(z['rw_online']))
            for model in ['gru','ehr','rw']:
                np.testing.assert_allclose(row[model],row[model+'_simple'],rtol=1.e-4,atol=1.e-5)
            acc[name].append(row)
    for name,_,target in scenarios:
        rows=acc[name]
        z={k:np.stack([v[k] for v in rows]) for k in rows[0]}
        z.update(pid=pid,rate=arr(a[:,1,0]),target=15*arr(target[:,i]-target[:,j]))
        assert all(np.isfinite(v).all() for v in z.values())
        np.savez(P/f'{name}.npz',**z)
    log('finished simulated and factual inference')
if __name__=='__main__':
    if 'real' in sys.argv:
        for lab in ['mimic','eicu']:factual(lab)
    if 'sim' in sys.argv:sim()
