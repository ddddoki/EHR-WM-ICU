"""Independent author architectures. Keep all per-event data and weights on server."""
import os, sys, json, time, logging, hashlib, argparse, importlib
from pathlib import Path
os.umask(0o077)
import numpy as np
import torch
D=Path(__file__).resolve().parent
R=D.parent
sys.path.insert(0,str(D/'vendor'))
if os.environ.get('WM_OPTIONAL_SITE'):
    sys.path.append(os.environ['WM_OPTIONAL_SITE'])
W=next(R.glob('csd_world_clinical_20261206.*'))
P=R/'resiworld_paths_20261218/clinical/private/events.npz'
X=R/'resiworld_online_20261218/private/history34.npy'
EXT=R/'resiworld_p0_bridge_20261218/eicu/PRIVATE/inputs.npz'
TIT=R/'resiworld_p0_feedback_20261216/pred_reserved.npz'
SEEDS=(1203,1204,1205)
def get_data():
    # There are no model-derived features here. Only original observations,
    # dose sequences, patient split and masked clinical labels.
    ev=dict(np.load(P)); x=np.load(X,mmap_mode='r')
    part=ev['part']; n=int((part!=2).sum())
    assert np.bincount(part).tolist()==[43433,782,23060]
    assert np.all(np.diff(part)>=0)
    np.testing.assert_array_equal(x[:,:,[1,9,10,11,12,17,18,19,33]],ev['x'])
    w={k:np.load(W/(k+'.npy')) for k in ('p','g','a','y')}
    dev=[]
    for code,num in ((0,3135),(1,67)):
        ix=np.where(part==code)[0]
        pid=ev['pid'][ix]
        assert np.unique(pid).size==num
        select=(w['g']==code)&np.isin(w['p'],pid)
        np.testing.assert_array_equal(w['p'][select],pid)
        np.testing.assert_allclose(w['a'][select],ev['a'][ix],atol=1e-5)
        np.testing.assert_allclose(w['y'][select,:,1],ev['y'][ix],equal_nan=True,atol=1e-5)
        dev.append(dict(x=np.asarray(x[ix],dtype='f'),a=ev['a'][ix].astype('f'),p=pid,
                        y=w['y'][select].astype('f')))
    assert not np.intersect1d(dev[0]['p'],dev[1]['p']).size
    # The two partitions have separate patient ID mappings.
    assert json.loads((R/'csd_scaling_20261204/reserved/ready.json').read_text())['development_overlap']==0
    with np.load(TIT) as f:
        np.testing.assert_array_equal(f['p'],ev['pid'][n:])
        np.testing.assert_allclose(f['raw'][:,[1,9,10,11,12,17,18,19,33]],ev['x'][n:,-1],atol=1.e-5)
        actual=f['info'][:,1].astype('f')
    hold=np.repeat(x[n:,-1:,9:11],8,axis=1).astype('f')
    new=hold.copy();new[:,:,0]=actual[:,None]
    with np.load(EXT) as f:
        ext=f['x'].astype('f');ea=f['a'].astype('f')[:,:,:2]
    assert ext.shape==(6877,48,34) and ea.shape==(6877,8,2)
    xx=np.asarray(x[n:],dtype='f'); aa=ev['a'][n:].astype('f')
    print('verified split',len(dev[0]['p']),len(dev[1]['p']),len(xx),len(ext),flush=True)
    return dev,{'mimic':(xx,aa),'eicu':(ext,ea),'new':(xx,new),'hold':(xx,hold)}
def export_external(tag):
    import hashlib
    folder=D/'private'/tag
    with np.load(folder/'forecast.npz') as src:
        a=src['eicu']
    assert a.shape==(6877,8,2)
    with (folder/'external.tmp').open('wb') as f:
        np.savez_compressed(f,eicu=a,source=hashlib.sha256(EXT.read_bytes()).hexdigest())
    (folder/'external.tmp').replace(folder/'external.npz')
def run():
    ap=argparse.ArgumentParser()
    ap.add_argument('model',choices=['sepsis','hisar','hisar_roll','dreamer','check'])
    ap.add_argument('seed',type=int,nargs='?',default=1203,choices=SEEDS)
    ap.add_argument('--cpu',action='store_true')
    args=ap.parse_args()
    start=time.monotonic()
    smoke=os.getenv('WM_SMOKE')=='1'
    tag=f'{args.model}_{args.seed}'
    out=D/('smoke' if smoke else 'private')/tag
    out.mkdir(parents=True,exist_ok=True)
    import fcntl
    lock=(out/'run.lock').open('a')
    try:fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        print('already running on another worker',tag);return
    dest=out/'forecast.npz'
    if dest.is_file() and not smoke:
        print('complete',tag);return
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS',2)))
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s')
    np.random.seed(args.seed);torch.manual_seed(args.seed)
    dev='cpu' if args.cpu else 'cuda'
    if args.model=='check':
        get_data();return
    mod=importlib.import_module('native_'+args.model)
    if dev=='cuda':print('GPU',torch.cuda.get_device_name(0),flush=True)
    (train,valid),panels=get_data()
    pred=mod.fit(train,valid,args.seed,out,dev)
    # Perturbing only doses after hour 2 must not revise the first 4 forecasts.
    xx,aa=panels['mimic'];a=aa[:64].copy()
    y=pred(xx[:64],a)
    a[:,4:,0]=np.where(a[:,4:,0]>.5,0.,1.)
    alt=pred(xx[:64],a)
    drift=float(np.abs(alt[:,:4]-y[:,:4]).max())
    response=float(np.abs(alt[:,4:,1]-y[:,4:,1]).mean()*15)
    print('prefix drift',drift,'future dose response',response,flush=True)
    assert drift<1e-4 and np.isfinite(y).all() and np.isfinite(alt).all()
    info=dict(model=args.model,device=dev,seed=args.seed,smoke=smoke,prefix_drift=drift,
              inputs='original patient history and supplied treatment only',future_change=response)
    if not smoke:
        forecasts={}
        for name,(x,a) in panels.items():
            if name=='hold':continue
            f=pred(x,a).astype('f')
            assert f.shape==(len(x),8,2) and np.isfinite(f).all()
            print('predicted',name,f.shape,flush=True)
            forecasts[name]=f
        with (out/'temp.npz').open('wb') as f:np.savez(f,**forecasts)
        info['sha256']=hashlib.sha256((out/'temp.npz').read_bytes()).hexdigest()
    info.update(seconds=time.monotonic()-start)
    (out/'status.json').write_text(json.dumps(info,indent=2)+'\n')
    if not smoke:(out/'temp.npz').replace(dest)
    if not smoke:export_external(tag)
    print('done',tag,info['seconds'],flush=True)
if __name__=='__main__':run()
