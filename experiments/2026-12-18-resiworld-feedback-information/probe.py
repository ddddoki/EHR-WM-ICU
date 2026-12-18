"""Clinical probes. Original weights stay locked. Output private arrays for scoring only."""
from pathlib import Path
import os,sys
os.umask(0o077)
DIR=Path(__file__).resolve().parent
BASE=Path(os.environ.get('RESIWORLD_ROOT',DIR.parent))
PREV=BASE/'resiworld_clinical_gate_20261218'
sys.path.insert(0,str(PREV))
import clinical_gate as cg
from clinical_gate import (t,nn,np,T,Z,tr,arr,json,SEEDS,GAIN,POOL,dot,norm,net,mismatch,
        inputs,predict,batchdata,update,log,copy,sha)
PR=DIR/'private';OUTD=DIR/'results'
for path in (PR,OUTD):path.mkdir(exist_ok=True)
def idx(m):return t.as_tensor(np.flatnonzero(m),device='cuda')
def wc(pp):return tr.weights(pp)
@t.no_grad()
def features(x,d,p,ll):
    dx=cg.increments(x);x0=x[:,:,0]
    known=x[:,:,8]==0
    obs=(x[:,:,7]>0)&(x[:,:,5]>0)
    delta=t.diff(x0,dim=1)*(x[:,1:,5]*x[:,:-1,5]>0)
    # Crop and pad instead of varying probe capacity. No dose/MAP levels for process.
    noise=d['noise']
    process=t.cat([noise,x[:,-1,6:7],x[:,-1,8:9],obs[:,-8:].float().mean(1,True),
        (x[:,-8:,7]).mean(1,True),known[:,-8:].float().mean(1,True),
        obs.float().mean(1,True),x[:,:,7].mean(1,True),known.float().mean(1,True)],1)
    def group(k):
        return (t.cat([x0[:,-k:],delta[:,-k+1:],x[:,-k:,6],obs[:,-k:].float()],1),
            t.cat([x[:,-k:,1].clamp(0,15).log1p(),dx[:,-k+1:],x[:,-k:,2],known[:,-k:].float()],1))
    m,a=group(8);mm,aa=group(48)
    both=[process,m,a,d['sig']]
    wide=[*both,mm,aa,ll]
    return {'process':process,'map4':t.cat([process,m],1),'dose4':t.cat([process,a],1),
        'both4':t.cat(both,1),'both24':t.cat(wide,1),'state24':t.cat([*wide,p[:,1]],1)}
@t.no_grad()
def targets(x,a,y,d):
    v=d['noise'];h=d['hold']
    b,ok=mismatch(x,a,y,h,v)
    constant,_=mismatch(x,a,y,h,t.full_like(v,POOL))
    last,_=mismatch(x,a,y,x[:,[-1],0].expand_as(y),v)
    half=t.arange(8,device='cuda')%2==0
    u,i=mismatch(x,a,y.masked_fill(half[None],t.nan),h,v)
    w,j=mismatch(x,a,y.masked_fill(~half[None],t.nan),h,v)
    du=t.diff(a[:,:,0].clamp(0,15).log1p(),dim=1,prepend=x[:,[-1],1].clamp(0,15).log1p())
    fixed=(a[:,:,1]-x[:,[-1],2]).abs().amax(1)<1.e-6
    return dict(proxy=b[:,0],valid=ok,fixed=constant[:,0],last=last[:,0],
        odd=w[:,0],even=u[:,0],repeat=i&j,simple=fixed&((du.abs()>1.e-5).sum(1)==1),
        count=y.isfinite().sum(1))
def order(n,seed,epoch):
    return t.as_tensor(np.random.default_rng(100*seed+epoch).permutation(n),device='cuda')
def history_probe(seed,X,A,ids,pid,ho):
    # Two-label regression with the same padded network on identical batches.
    W=wc(pid[arr(ids)])[:,None]
    Y=t.stack([A['proxy'],A['fixed']],1)
    mean=(Y[ids]*W).mean(0)
    width=max(h.shape[1] for h in X.values())
    out=dict(mean=mean.expand(len(ho),2));meta={}
    for k,H in X.items():
        feat=t.nn.functional.pad(Z(H,norm(H[ids])),(0,width-H.size(1)))
        t.manual_seed(seed)
        m=net(width,2,48)
        opt=t.optim.AdamW(m.parameters(),lr=.002,weight_decay=.005)
        for ep in range(16):
            seq=order(len(ids),seed,ep)
            for s in tr.slices(len(ids),2048):
                j=seq[s];i=ids[j]
                yhat=mean+.1*m(feat[i])
                loss=100*((yhat-Y[i]).square()*W[j]).mean()
                opt.zero_grad(set_to_none=True);loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step()
        with t.no_grad():
            out[k]=(mean+.1*m(feat[ho])).clamp(0,1)
            meta[k]={'d':H.size(1),'padded':width,'epochs':16}
    return out,meta
def router(seed,d,X,y,pid,fit,va,free):
    f=Z(X,norm(X[fit]));q=d['q'];mu=d['u']
    r=t.ones_like(d['r']) if free else d['r']
    t.manual_seed(seed);m=net(X.size(1),4,48)
    opt=t.optim.AdamW(m.parameters(),lr=.0015,weight_decay=.001)
    w=t.zeros(len(q),device='cuda')
    for i in [fit,va]:w[i]=wc(pid[arr(i)])
    mask=y[:,3:].isfinite().float()
    mask=mask/mask.sum(1,True).clamp_min(1)
    def obj(ii):
        u=update(q[ii],r[ii],m(f[ii]))
        z=(dot(u,mu[ii])[:,3:]-y[ii,3:].nan_to_num()).abs()
        return (w[ii]*(z*mask[ii]).sum(1)).mean()
    best=np.inf
    for ep in range(25):
        if ep>0:
            if ep==18:opt.param_groups[0]['lr']*=.25
            seq=order(len(fit),seed,ep)
            for s in tr.slices(len(fit),1024):
                loss=obj(fit[seq[s]])
                opt.zero_grad(set_to_none=True);loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step()
        with t.no_grad():ev=float(obj(va)*15)
        if ev<best:
            best=ev;bst=copy.deepcopy(m.state_dict());be=ep
    m.load_state_dict(bst)
    with t.no_grad():
        w=update(q,r,m(f))
        return dot(w,mu),dict(epoch=be,dev_mae=best)
@t.no_grad()
def audit(d,ck):
    qs,s=predict(d,ck)
    out={k:dot(q,d['u']) for k,q in qs.items()}
    state=ck['joint'];model=net(64,4)
    model.load_state_dict(state['model']);model.eval()
    z=model(Z(inputs(d,s[:,None],'joint'),state['stats']))
    q=update(d['q'],t.ones_like(d['r']),z)
    out['unshrink']=dot(q,d['u'])
    vv=(qs['joint']-qs['full']).abs().sum(1)*.5
    r=d['r'][:,0]
    assert (vv<=.5*r+1.e-5).all()
    out.update(paths=d['u'],weight=d['q'],tv=vv,strength=r,noise=d['noise'][:,0],score=s)
    return out
def work(seed):
    E=np.load(cg.PRE/'events.npz')
    part=E['part'];pid=E['pid'];hold=part==2
    x=T(E['x']);a=T(E['a']);p=T(np.load(cg.PRE/f'cache{seed}.npz')['p'])
    hist=np.load(cg.OLD/'private/evidence.npz')
    ll=T(hist['full'])
    ck=t.load(cg.P/f'locked{seed}.pt',map_location='cuda',weights_only=True)
    y0=E['y'];valid=np.isfinite(y0[:,3:]).any(1)
    fit,va,ho=[idx(s) for s in (valid&(part==0),valid&(part==1),hold)]
    assert (len(fit),len(va),len(ho))==(42898,767,23060)
    assert not np.intersect1d(pid[arr(fit)],pid[arr(va)]).size
    assert json.loads(next(BASE.glob('csd_resilience_20261207.*/registry.json')).read_text())['registry_development_reserved_subject_overlap']==0
    d=batchdata(seed,x,a,p,ll)
    out=audit(d,ck)
    prior=np.load(cg.P/f'clinical{seed}.npz')
    for k in ['joint','no_score','full','score']:
        np.testing.assert_allclose(arr(out[k][ho]),prior[k],atol=2.e-6)
    log(seed,'reproduced')
    y=T(y0)
    # Targets outside fit and selection are used only for diagnostics and scoring.
    A=targets(x,a,y,d)
    ids=fit[A['valid'][fit]]
    dev=va[A['valid'][va]]
    assert len(ids)==38392
    F=features(x,d,p,ll)
    reg,config=history_probe(seed,F,A,ids,pid,ho)
    prior_mean=reg['mean'][0,0]
    s=out['score'][ho]
    orig=s*prior_mean/(s*prior_mean+(1-s)*(1-prior_mean))
    meta=dict(seed=seed,probes=config,train_valid=len(ids),dev_valid=len(dev),router={},
        proxy_mean=float(prior_mean),sha={h.name:sha(h) for h in
        [DIR/'PROTOCOL.md',DIR/'probe.py',cg.P/f'locked{seed}.pt',PREV/'clinical_gate.py',cg.OLD/'train.py']})
    log(seed,'regression',float(prior_mean))
    # All direct history routers exclude any post-origin evidence. Blank channels keep widths fixed.
    rout={}
    head=inputs(d,t.zeros_like(d['r']),'no_score')[:,:46]
    feat=t.cat([head,F['state24']],1)
    def one(k,px,free,eligible):
        dat=t.cat([feat,px[:,None]],1)
        i,j=(ids,dev) if eligible else (fit,va)
        v,c=router(seed,d,dat,y,pid,i,j,free)
        rout[k]=v[ho];meta['router'][k]=c;log(seed,k,c['epoch'])
    blank=t.zeros_like(A['proxy'])
    one('direct',blank,False,False)
    one('direct_free',blank,True,False)
    one('eligible_free',blank,True,True)
    one('privileged_free',A['proxy'],True,True)
    save={k:arr(z[ho]) for k,z in {**out,**A}.items()}
    save.update({k:arr(z) for k,z in {**rout,**reg,'oldscore':orig}.items()})
    np.savez(PR/f'mimic{seed}.npz',**save)
    ext=np.load(cg.EXT/'inputs.npz')
    xe=T(ext['x'][:,:,[1,9,10,11,12,17,18,19,33]])
    de=batchdata(seed,xe,T(ext['a']),T(np.load(cg.P/f'eicu{seed}.npy')),T(ext['ll']))
    ex=audit(de,ck)
    for k in ['full','joint']:
        np.testing.assert_allclose(arr(ex[k]),np.load(cg.P/f'out{seed}.npz')[k],atol=2.e-6)
    np.savez_compressed(PR/f'ex{seed}.npz',digest=sha(cg.EXT/'inputs.npz'),
        **{k:arr(ex[k]) for k in ['full','joint','no_score','unshrink','paths','weight','tv','strength']})
    meta.update(peak_mb=round(t.cuda.max_memory_allocated()/2**20))
    (OUTD/f'fit{seed}.json').write_text(json.dumps(meta,indent=2)+'\n')
    log(seed,'done',meta['peak_mb'])
if __name__=='__main__':
    log('GPU',t.cuda.get_device_name())
    for seed in SEEDS:work(seed)
    log('complete')
