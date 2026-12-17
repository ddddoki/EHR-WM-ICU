"""Train and score original and action-anchored replay on shared synthetic histories."""
from pathlib import Path
import os,sys,time,math,json,importlib.util,hashlib,copy
import numpy as np
import torch as t
from scenarios import DESIGN,PLANS,bank,batch
H=Path(__file__).resolve().parent
B=Path(os.environ.get("RESIWORLD_ROOT",H.parent))
sys.path[:0]=[str(B/x) for x in ('csd_full_revision_20261205','csd_m1_gru96_four_groups_20261203','csd_m2_fourpath_pilot_20261204')]
import net
bl=next(B.glob('csd_stage1_external_baselines_20261204/run.py'),B/'csd_baselines_3AkV8qXz/run.py')
spec=importlib.util.spec_from_file_location('baselines',bl);baseline=importlib.util.module_from_spec(spec);spec.loader.exec_module(baseline)
seed=int(sys.argv[1]);quick='--smoke' in sys.argv
out=H/('smoke' if quick else 'outputs');out.mkdir(exist_ok=True)
dev='cuda' if t.cuda.is_available() else 'cpu'
if not quick:assert dev=='cuda'
t.set_num_threads(2);t.manual_seed(seed);t.backends.cuda.matmul.allow_tf32=True
tic=time.time()
def log(*a):print(round(time.time()-tic,2),*a,flush=True)
def tensor(x):return t.as_tensor(x,dtype=t.float32,device=dev)
def pair(a):return t.stack([a,a*0],-1)
def direct(m,x,a):
    w,mu,var=m(x,a)
    return (w.exp()[:,:,None]*mu[:,:,1]).sum(1),w,mu[:,:,1],var[:,:,1]
def anchor(x):
    # Most recent *past* switch leaving four fully observed half-hour bins.
    changed=t.diff(x[:,:,9],dim=1).abs()>1.e-5
    j=t.arange(1,16,device=x.device)[None]
    loc=t.where(changed&(j<=12),j,0).amax(1)
    return t.where(loc>0,loc,12)
def score_window(m,x,s,mode):
    # At t=j-1 the prefix is known. Roll out the 4 recorded past actions in one pass.
    # For earlier anchors the 2 prepended bins replicate the already stable lead-in dose.
    n=len(x);r=t.arange(n,device=x.device)
    j=anchor(x) if mode=='aligned' else t.full((n,),12,device=x.device)
    pre=x[r[:,None],(j[:,None]+t.arange(-12,0,device=x.device)).clamp_min(0)]
    ix=j[:,None]+t.arange(4,device=x.device)
    window=x[r[:,None],ix]
    acts=window[:,:,9:11]
    ages=t.arange(1,5,device=x.device)[None].expand(n,-1).float()*30
    prior,beta,mu,var=m.components(s[r,j-1],pre,acts,ages)
    err=window[:,:,1,None,None]-mu[...,1]
    vv=var[...,1].clamp_min(1e-4)
    ll=t.logsumexp(beta[:,None,None,:]-.5*(vv.log()+err.square()/vv+math.log(2*math.pi)),dim=-1)
    decay=t.exp(t.arange(-3,1,device=x.device).float()/4)
    return (prior+(ll*decay[None,:,None]).sum(1)).log_softmax(1),prior.log_softmax(1)
def weights(kind,m,x,s):
    if kind=='uniform':return x.new_full((len(x),4),-math.log(4))
    if kind=='replay':return m.evidence(x,s)[0]
    return score_window(m,x,s,kind)[0]
def output(kind,m,x,a,s=None):
    if kind=='gru':return m(x,a)[:,:,1,1],None,None,None
    if kind=='single':return direct(m,x,a)
    al=weights(kind,m,x,s)
    w,mu,var=m.forecast(x,a,s,al)
    return (w.exp()[:,:,None]*mu[:,:,1]).sum(1),w,mu[:,:,1],var[:,:,1]
def fit(kind,m,epochs,lr):
    t.manual_seed(seed);rng=t.Generator().manual_seed(seed)
    opt=t.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=lr,weight_decay=.001)
    best=np.inf;curves=[]
    stages=kind in ('uniform','replay','aligned')
    tr,va=(cached if stages else raw)
    def get(d,i):
        x,a,y=[v[i] for v in d[:3]]
        v,w,mu,var=output(kind,m,x,a,d[3][i] if stages else None)
        mse=(v-y).square().mean()
        if kind=='gru':return mse,mse
        vv=var.clamp_min(.0001)
        nll=-t.logsumexp(w[:,:,None]-.5*((mu-y[:,None]).square()/vv+vv.log()),1).mean()
        return mse,mse+.015*nll
    for e in range(1 if quick else epochs):
        if e==int(epochs*.7):opt.param_groups[0]['lr']*=.25
        m.train()
        for i in t.randperm(len(tr[0]),generator=rng).split(320):
            opt.zero_grad(set_to_none=True);loss=get(tr,i)[1];loss.backward();t.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
        m.eval()
        with t.no_grad():v=sum(float(get(va,i)[0])*len(i) for i in t.arange(len(va[0])).split(512))/len(va[0])
        curves.append(v)
        if v<best:best=v;ep=e+1;state=copy.deepcopy(m.state_dict())
        if e in (0,7,15,epochs-1):log(kind,e+1,v)
    assert math.isfinite(best)
    m.load_state_dict(state);m.eval()
    if not quick:t.save(state,out/f'{kind}{seed}.pt')
    return dict(epoch=ep,validation=curves)
def prepare(part,n):
    x,a,y=batch(banks,part,n)
    return tensor(x),pair(tensor(a)),tensor(y)
@t.no_grad()
def cache(d):
    return (*d,t.cat([rw.m1.states(x) for x in d[0].split(512)]))
@t.no_grad()
def forecast_model(kind,m,x,s):
    a=pair(tensor(PLANS)).repeat(len(x),1,1)
    xb=x.repeat_interleave(3,0)
    if kind in ('gru','single'):
        return {kind:output(kind,m,xb,a)[0].reshape(-1,3,8)}
    al=weights(kind,m,x,s)
    sb=s.repeat_interleave(3,0)
    w,mu,v=m.forecast(xb,a,sb,al.repeat_interleave(3,0))
    # Integrate patient components before computing across-path variability.
    beta=m.m1.head(s[:,-1])[:,12:].softmax(1)
    mu=mu[:,:,1,:].reshape(-1,3,4,8,8)
    v=v[:,:,1,:].reshape_as(mu)
    pm=(beta[:,None,None,:,None]*mu).sum(3).transpose(1,2)
    mean=(al.exp()[:,:,None,None]*pm).sum(1)
    if quick:
        ref=(w.exp()[:,:,None]*mu.reshape(len(xb),32,8)).sum(1).reshape(-1,3,8)
        t.testing.assert_close(mean,ref,rtol=1e-4,atol=2e-6)
    if kind=='uniform':return {kind:mean}
    sec=(beta[:,None,None,:,None]*(mu.square()+v)).sum(3).transpose(1,2)
    var=((al.exp()[:,:,None,None]*sec).sum(1)-mean.square()).clamp_min(1e-6)
    z={kind:mean,kind+'_var':var,kind+'_w':al.exp(),kind+'_path':pm}
    def mix(alt):return (alt.exp()[:,:,None,None]*pm).sum(1)
    z[kind+'_equal']=pm.mean(1)
    z[kind+'_anchor']=mix(score_window(m,x,s,'aligned')[0])
    z[kind+'_fixed']=mix(score_window(m,x,s,'fixed')[0])
    z[kind+'_prior']=mix(score_window(m,x,s,'aligned')[1])
    z[kind+'_original']=mix(m.evidence(x,s)[0])
    return z
@t.no_grad()
def evaluate(part,n):
    x,z=batch(banks,part,n);X=tensor(x)
    tmp={}
    assert set(anchor(X).cpu().tolist())=={10,12}
    for xx in X.split(256):
        s=rw.m1.states(xx)
        for k,m in models.items():
            for name,y in forecast_model(k,m,xx,s).items():
                tmp.setdefault(name,[]).append(y.cpu().numpy())
    for k,v in tmp.items():
        vec=np.concatenate(v)
        z[k]=vec.reshape(16,n,*vec.shape[1:])
    # A common, label-blind circular derangement of weights within each design.
    for k in ['replay','aligned']:
        z[k+'_shuffle']=(np.roll(z[k+'_w'],1,axis=1)[...,None,None]*z[k+'_path']).sum(2)
        np.testing.assert_allclose(z[k],z[k+('_original' if k=='replay' else '_anchor')],rtol=1e-4,atol=2e-6)
    assert all(np.isfinite(a).all() for a in z.values())
    log('evaluated',part,n)
    return {part+'_'+k:v for k,v in z.items()}

log('start',seed,dev)
banks={p:bank(p) for p in ('old','recent')}
raw=prepare('train',5 if quick else 640),prepare('select',2 if quick else 128)
gru=baseline.GRU().to(dev);rw=net.Paths().to(dev)
meta={'gru':fit('gru',gru,40,.001),'single':fit('single',rw.m1,24,.00025)}
rw.m1.requires_grad_(False)
cached=tuple(cache(d) for d in raw)
uniform=copy.deepcopy(rw);aligned=copy.deepcopy(rw)
models={'gru':gru,'single':rw.m1,'uniform':uniform,'replay':rw,'aligned':aligned}
for kind in ('uniform','replay','aligned'):
    model=models[kind]
    meta[kind]=fit(kind,model,16,.002)
    meta[kind]['gates']=model.correction.detach().tanh()[:,1].tolist()
    (out/f'progress{seed}.json').write_text(json.dumps(meta))
arrays=evaluate('val',8 if quick else 512)
arrays.update(evaluate('test',10 if quick else 2048))
if not quick:
    np.savez(out/f'pred{seed}.tmp.npz',**arrays)
    (out/f'pred{seed}.tmp.npz').replace(out/f'pred{seed}.npz')
    (out/f'fit{seed}.json').write_text(json.dumps(dict(seed=seed,models=meta,cells=DESIGN,sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(net.__file__),bl,H/'scenarios.py',H/'train.py')},peak_gb=t.cuda.max_memory_allocated()/1e9),indent=2))
log('complete',seed)
