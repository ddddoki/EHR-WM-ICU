"""Single-observed-plan transfer to the frozen ResiWorld clinical path head."""
from pathlib import Path
import os,sys,math,json,hashlib,copy,time
import numpy as np
import torch as t
from torch import nn
import torch.nn.functional as F
os.umask(0o077)
ROOT=Path(os.environ.get('RESIWORLD_ROOT',Path(__file__).resolve().parent.parent))
H=Path(__file__).resolve().parent;P=H/'private';OUT=H/'results'
P.mkdir(exist_ok=True);OUT.mkdir(exist_ok=True)
PRE=ROOT/'resiworld_paths_20261218/clinical/private'
OLD=ROOT/'resiworld_evidence_20261218'
EXT=ROOT/'resiworld_p0_bridge_20261218/eicu/PRIVATE'
sys.path.insert(0,str(OLD))
import train as tr
assert Path(tr.__file__).resolve()==(OLD/'train.py').resolve()
t.set_num_threads(2);t.set_num_interop_threads(1);t.backends.cuda.matmul.allow_tf32=False
assert tr.dev=='cuda'
CFG=json.loads((OLD/'evidence_summary.json').read_text())
GAIN=CFG['log_dose_gain']/15
POOL=CFG['noise_pool']/15
T=tr.T;arr=tr.ar
SEEDS=[1203,1204,1205]
start=time.time()
def log(*s):print(round(time.time()-start,1),*s,flush=True)
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def net(d,n,h=32):
    m=nn.Sequential(nn.Linear(d,h),nn.SiLU(),nn.Linear(h,n)).cuda()
    if n==4:
        nn.init.zeros_(m[-1].weight);nn.init.zeros_(m[-1].bias)
    return m
def norm(x):return x.mean(0),x.std(0).clamp_min(.05)
def Z(x,s):return ((x-s[0])/s[1]).clamp(-6,6)
def dot(q,k):return (q[:,:,None]*k).sum(1)
def sparse(q):
    z=q-q.amax(1,True);v=z.sort(1,descending=True).values
    c=v.cumsum(1)-1
    s=(v*t.arange(1,5,device=v.device)>c).sum(1,True).clamp_min(1)
    return (z-c.gather(1,s-1)/s).clamp_min(0.)
def update(q,r,change):
    u=sparse(q+.25*r*change.tanh())
    return t.where(r>0,u,q)
def templates():
    a=T([3,5,8,12,18,26,38,55,80,115,165,240]).double()
    i,j=t.triu_indices(12,12,device='cuda');r=a[i,None];s=a[j,None]
    time=t.arange(1,9,device='cuda').double()[None]*30
    y=1-(s*(-time/s).exp()-r*(-time/r).exp())/t.where(r==s,1.,s-r)
    return t.where(r==s,1-(1+time/s)*(-time/s).exp(),y).float()
def design(d):
    k=t.arange(8,device=d.device)
    lag=k[:,None]-k
    return d[:,lag.clamp_min(0)]*(lag>=0)
def increments(x):
    dose=x[:,:,1].clamp(0,15).log1p()
    known=x[:,:,8]==0
    return t.diff(dose,dim=1)*(known[:,1:]&known[:,:-1])
@t.no_grad()
def history(x):
    # Recent MAP is carried forward in this archive. Column 7 flags actual new entries.
    observed=(x[:,:,7]>0)&(x[:,:,5]>0)
    du=increments(x)
    stable=(du.abs()<1.e-5)&(x[:,1:,8]==0)&(x[:,:-1,8]==0)&observed[:,1:]&observed[:,:-1]
    n=stable.sum(1,True)
    dif=t.diff(x[:,:,0],dim=1).abs().masked_fill(~stable,t.nan)
    local=(dif.nanmedian(1,True).values.nan_to_num(POOL*.67449)/.67449).clamp(3/15,24/15)
    noise=((n*local.square()+4*POOL**2)/(n+4)).sqrt().clamp(4/15,22/15)
    d=du[:,-8:]*GAIN
    amp=d.abs().amax(1,True)
    r=amp.square()/(amp.square()+noise.square())
    y=((x[:,-8:,0]-x[:,[-9],0])*(x[:,-8:,5]>0)).clamp(-5,5)
    z=(y/noise).clamp(-8,8)
    ids=t.arange(8,device='cuda')[None]
    down=t.where(d< -1e-6,ids,-1).amax(1,True)
    mask=((ids>=down)&(down>=0)&observed[:,-8:]).float()
    after=mask*z;L=mask.sum(1,True).clamp_min(1);age=mask.cumsum(1)-(L+1)/2
    extras=[after.sum(1,True)/L.sqrt(),(after*age).sum(1,True)/(age*mask).norm(dim=1,keepdim=True).clamp_min(1),
        after.relu().sum(1,True)/L.sqrt(),after.amax(1,True),z.amin(1,True),L/6,noise]
    resp=design(d)@templates().T
    for factor in [.7,1.,1.3]:
        e=(y[:,:,None]-factor*resp)/noise[:,:,None]
        v=-.5*(e.square()*observed[:,-8:,None]).sum(1)
        extras.extend([v.logsumexp(1,True),(((e*mask[:,:,None]).sum(1)/L.sqrt())*v.softmax(1)).sum(1,True)])
    signals=t.cat([d,z,y,*extras],1)
    assert signals.shape[1]==37 and t.isfinite(signals).all()
    return signals,d,y,noise,r
@t.no_grad()
def mismatch(x,a,y,hold,noise):
    # Only executed outcomes in fit rows. Never called on selection, reserved, or eICU.
    step=t.diff(a[:,:,0].clamp(0,15).log1p(),dim=1,prepend=x[:,[-1],1].clamp(0,15).log1p())
    mask=y.isfinite()
    us=design(step)@templates().T
    us=us*mask[:,:,None];v=(y-hold).nan_to_num()
    b=((us*v[:,:,None]).sum(1)/us.square().sum(1).clamp_min(1e-7)).clamp_min(0.)
    rms=(v[:,:,None]-us*b[:,None]).norm(dim=1).amin(1,True)
    score=rms/(v.norm(dim=1,keepdim=True)+noise*mask.sum(1,True).float().sqrt()).clamp_min(.01)
    ok=(mask.sum(1)>=3)&(step.abs().amax(1)>1.e-5)&(x[:,-1,8]==0)&(us.square().sum((1,2))>1e-6)
    return score.clamp(0,1),ok
def frozen(seed):
    state=t.load(OLD/'private'/f'head{seed}_full.pt',map_location='cpu',weights_only=True)
    m=tr.Head(len(state['loc']));m.load_state_dict(state['params'])
    return m.cuda().eval().requires_grad_(False),T(state['loc']),T(state['scale'])
@t.no_grad()
def paths(seed,x,a,p,ll):
    model,loc,scale=frozen(seed)
    def run(xx,aa,pp,l):
        u=xx[:,-1,1:2].clamp(0,15)
        def read(plan,unit=False):
            d=tr.make(xx,plan,pp)
            if unit:
                v=xx.clone();v[:,-1,1]=1.
                d['contrast']=tr.make(v,plan,pp)['contrast']
                d['hold0']=d['contrast'][:,0]*pp[:,1,6:7]/math.log(2.)
            else:d['hold0']=d['contrast'][:,0]*pp[:,1,6:7]*u/u.log1p().clamp_min(1e-5)
            d['full']=l;d['g0']=t.full_like(u,GAIN)
            d['f']=((d['f']-loc)/scale).clamp(-5,5)
            return model(d,'full')
        hold=xx[:,[-1],1:3].expand(-1,8,-1)
        mh,w,_,k,_=read(hold,True)
        mu,q,_,_,_=read(aa)
        assert t.equal(w,q)
        # Unit-step kernels from the frozen model do not use the executed sequence.
        if not hasattr(run,'checked'):
            _,wa,_,ka,_=read(aa.flip(1),True)
            assert t.equal(k,ka) and t.equal(w,wa)
            run.checked=True
        return w,k,mu,dot(w,mh)
    out=[run(x[i],a[i],p[i],ll[i]) for i in tr.slices(len(x),4096)]
    return tuple(t.cat(z) for z in zip(*out))
def batchdata(seed,x,a,p,ll):
    q,K,u,hold=paths(seed,x,a,p,ll)
    sig,d,y,noise,r=history(x)
    # History-only counterpart of the earlier 252-feature simulation MLP, now with a clinical state.
    residual=((K@design(d).transpose(1,2))[:,:,-4:]-y[:,None,-4:])/noise[:,:,None]
    old=t.cat([p[:,1],y[:,-4:],noise,d[:,-4:],residual.flatten(1),q],1)
    assert old.shape[1]==49 and t.isfinite(old).all()
    return dict(q=q,K=K,u=u,hold=hold,sig=sig,noise=noise,r=r,single=old)
def inputs(d,s,k):
    if k=='single':return d[k]
    q=d['q'];K=d['K'];b=dot(q,K)
    ev=t.cat([s,4*s*(1-s),s*b,(1-s)*b],1)
    if k=='no_score':ev=t.zeros_like(ev)
    out=t.cat([b,K.flatten(1),q,d['r'],d['noise'],ev],1)
    assert out.size(1)==64
    return out
def evidence(seed,ds,x,a,pid,y,tridx):
    # OOF at patient level. Fixed training duration; no selection outcome is used by this stage.
    target,ok=mismatch(x[tridx],a[tridx],y[tridx],ds['hold'][tridx],ds['noise'][tridx])
    p=pid[arr(tridx)]
    people,idx=np.unique(p,return_inverse=True)
    assignment=t.as_tensor(np.random.default_rng(181219).permutation(len(people))[idx]%3,device='cuda')
    signal=ds['sig']
    fit_x=signal[tridx]
    oof=t.zeros_like(target)
    for fold in [0,1,2,3]:
        use=ok&(assignment!=fold)
        sel=t.where(use)[0];st=norm(fit_x[sel]);v=Z(fit_x,st);w=tr.weights(p[arr(sel)])
        t.manual_seed(seed+fold*777)
        m=net(37,1,24);opt=t.optim.AdamW(m.parameters(),lr=.003,weight_decay=.001)
        prior=(target[sel,0]*w).mean().clamp(.05,.95)
        for ep in range(16):
            ii=np.random.default_rng(seed*100+ep).permutation(len(sel))
            for sl in tr.slices(len(sel),1024):
                j=t.as_tensor(ii[sl],device='cuda')
                z=sel[j];logits=m(v[z])[:,0];a0=target[z,0]
                loss=.5*((F.softplus(-logits)*a0/prior+F.softplus(logits)*(1-a0)/(1-prior))*w[j]).mean()
                opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step()
        with t.no_grad():
            if fold<3:oof[assignment==fold]=m(v[assignment==fold]).sigmoid()
            else:score=m(Z(signal,st)).sigmoid()
    assert (oof>0).all() and (oof<1).all()
    score[tridx]=oof
    meta={'aux_train':int(ok.sum()),'fitted_patients':int(len(np.unique(p[arr(ok)]))),
          'proxy_quantiles':np.percentile(arr(target[ok]),[5,50,95]).tolist(),'score_params':sum(p.numel() for p in m.parameters())}
    return score,dict(model=m.state_dict(),stats=st),meta
def gate(seed,k,d,score,fit,va,pw,y,B):
    h=inputs(d,score,k)
    stats=norm(h[fit]);feat=Z(h,stats)
    t.manual_seed(seed)
    m=net(h.size(1),4)
    opt=t.optim.AdamW(m.parameters(),lr=.0015,weight_decay=.001)
    q0=d['q'];mu=d['u'];refs=dot(q0,mu)
    curve=[];best=np.inf
    mask=y[:,3:].isfinite().float()
    mask/=mask.sum(1,True).clamp_min(1)
    def obj(ids,train):
        q=update(q0[ids],d['r'][ids],m(feat[ids]))
        if train:pred=refs[ids]+dot(q-q0[ids],mu[ids]-B[ids])
        else:pred=dot(q,mu[ids])
        return (((pred[:,3:]-y[ids,3:].nan_to_num()).abs()*mask[ids]).sum(1)*pw[ids]).mean()
    for ep in range(25):
        if ep>0:
            if ep==18:opt.param_groups[0]['lr']*=.25
            ii=np.random.default_rng(100*seed+ep).permutation(len(fit))
            for sl in tr.slices(len(fit),1024):
                ids=fit[t.as_tensor(ii[sl],device='cuda')]
                cost=obj(ids,True)
                opt.zero_grad(set_to_none=True);cost.backward();nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step()
        with t.no_grad():z=float(obj(va,False)*15)
        assert math.isfinite(z);curve.append(z)
        if z<best:state=copy.deepcopy(m.state_dict());be=ep;best=z
    log(seed,k,be,round(best,6))
    return dict(model=state,stats=stats),dict(epoch=be,mae_curve=curve,parameters=sum(p.numel() for p in m.parameters()))
ARMS=('single','no_score','joint')
@t.no_grad()
def predict(d,states):
    aux=states['score'];m=net(37,1,24);m.load_state_dict(aux['model'])
    s=m(Z(d['sig'],aux['stats'])).sigmoid()
    out={'full':d['q']}
    for k in ARMS:
        f=inputs(d,s,k);state=states[k]
        m=net(f.size(1),4);m.load_state_dict(state['model'])
        q=update(d['q'],d['r'],m(Z(f,state['stats'])))
        assert t.isfinite(q).all() and (q>=0).all() and (q.sum(1)-1).abs().max()<1e-5
        none=d['r'][:,0]==0
        assert t.equal(q[none],d['q'][none])
        out[k]=q
    return out,s.flatten()
def work(seed):
    ev=np.load(PRE/'events.npz');part=ev['part'];pid=ev['pid']
    assert np.bincount(part).tolist()==[43433,782,23060]
    n=int((part<2).sum());assert (part[n:]==2).all()
    x=T(ev['x']);a=T(ev['a']);y=T(ev['y'][:n])
    p=T(np.load(PRE/f'cache{seed}.npz')['p'])
    ll=T(np.load(OLD/'private/evidence.npz')['full'])
    ok=arr(y[:,3:].isfinite().any(1))
    fit,va=[t.as_tensor(np.flatnonzero(ok&(part[:n]==j)),device='cuda') for j in [0,1]]
    assert len(fit)==42898 and len(va)==767
    assert not np.intersect1d(pid[arr(fit)],pid[arr(va)]).size
    registry=next(ROOT.glob('csd_resilience_20261207.*/registry.json'))
    assert json.loads(registry.read_text())['registry_development_reserved_subject_overlap']==0
    pw=T(np.zeros(n))
    for i in (fit,va):pw[i]=tr.weights(pid[arr(i)])
    # Training and selection arrays only. Prediction on either test site is done after locking weights.
    d=batchdata(seed,x[:n],a[:n],p[:n],ll[:n])
    old=np.load(OLD/'private'/f'pred{seed}.npz')
    for key,b in [('full_w','q'),('full_mu','u')]:
        t.testing.assert_close(d[b],T(old[key][:n]),atol=3e-5,rtol=1e-5)
    meanplan=a[fit].clamp(0,15).log1p().mean(0,keepdim=True).expm1().expand(n,-1,-1)
    B=paths(seed,x[:n],meanplan,p[:n],ll[:n])[2]
    score,states0,meta=evidence(seed,d,x,a,pid,y,fit)
    states={'score':states0}
    meta.update(seed=seed,arm={},n_train=len(fit),n_validation=len(va),
                sha={v.name:sha(v) for v in [H/'PROTOCOL.md',H/'clinical_gate.py',OLD/'train.py',OLD/'private'/f'head{seed}_full.pt']})
    log(seed,'evidence',meta['aux_train'])
    for k in ARMS:states[k],meta['arm'][k]=gate(seed,k,d,score,fit,va,pw,y,B)
    t.save(states,P/f'locked{seed}.pt')
    log(seed,'locked')
    s=slice(n,None)
    d=batchdata(seed,x[s],a[s],p[s],ll[s])
    q,sv=predict(d,states)
    pp=np.load(ROOT/'resiworld_p0_feedback_20261216/pred_reserved.npz')
    np.testing.assert_array_equal(pp['p'],pid[s])
    aa=x[s,-1:,1:3].expand(-1,8,-1).clone();aa[:,:,0]=T(pp['info'][:,1:2])
    d2=batchdata(seed,x[s],aa,p[s],ll[s])
    q2,_=predict(d2,states)
    assert all(t.equal(q[k],q2[k]) for k in q)
    res={k:arr(dot(v,d['u'])) for k,v in q.items()}
    res.update({k+'_new':arr(dot(v,d2['u'])) for k,v in q.items()})
    res.update(score=arr(sv),strength=arr(d['r'][:,0]))
    np.savez(P/f'clinical{seed}.npz',**res)
    ext=np.load(EXT/'inputs.npz')
    xe=T(ext['x'][:,:,[1,9,10,11,12,17,18,19,33]])
    de=batchdata(seed,xe,T(ext['a']),T(np.load(P/f'eicu{seed}.npy')),T(ext['ll']))
    qe,se=predict(de,states)
    o={k:arr(dot(v,de['u'])) for k,v in qe.items()}
    prev=np.load(EXT/'output.npz')['full_recorded'][SEEDS.index(seed)]
    diff=float(abs(o['full']-prev).max()); assert diff<5.e-5,diff
    np.savez(P/f'out{seed}.npz',**o)
    meta.update(external_max_diff=diff,peak_mb=round(t.cuda.max_memory_allocated()/2**20),
                internal_zero_update=int((d['r']==0).sum()),external_zero_update=int((de['r']==0).sum()))
    (OUT/f'fit{seed}.json').write_text(json.dumps(meta,indent=2)+'\n')
    log(seed,'done',meta['peak_mb'])
if __name__=='__main__':
    log('GPU',t.cuda.get_device_name())
    for seed in SEEDS:work(seed)
    pred=[np.load(P/f'out{seed}.npz') for seed in SEEDS]
    np.savez_compressed(P/'external.npz',digest=sha(EXT/'inputs.npz'),**{k:np.stack([z[k] for z in pred]) for k in ['full',*ARMS]})
    log('completed')
