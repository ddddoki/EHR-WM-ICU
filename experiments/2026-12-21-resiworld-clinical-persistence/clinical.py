"""Equal-slot clinical ablation. No simulator labels, no target-hospital fitting."""
import sys,os,json,time,copy,itertools
from pathlib import Path
H=Path(__file__).resolve().parent; ROOT=H.parent; loc=H/'private'
sys.path.insert(0,str(ROOT/'resiworld_review_ab_20261220'))
from bdata import *
tr=I.tr; online=I.m
t.set_grad_enabled(True)
G=(0,10,45,90)
choices=[''.join(map(str,v)) for n in (1,2,4) for v in itertools.combinations(range(4),n)]
def feature(x):
    # Estimate history transfer from pre-titration data only. Move one step beyond
    # a dose change to observe its MAP. Old fit and recent fit exclude the held-out response.
    dose=x[:,:,1].clamp(0,15).log1p()
    y=x[:,:,0]*15
    valid=(x[:,:,7]>0)&(x[:,:,5]>0)&(x[:,:,8]==0)
    u=t.diff(dose,dim=1)[:,:-1]
    dy=t.diff(y,dim=1)[:,1:]
    mask=valid[:,1:-1]&valid[:,2:]&(u.abs()>.01)&(x[:,:-2,8]==0)
    idx=t.arange(u.size(1),device=u.device)[None]
    last=(mask*idx).amax(1,True)
    prior=mask&(idx<last-1)
    recent=prior&(idx>=last-8)
    test=mask&(idx==last)
    def ridge(ok):
        return ((ok*dy*u).sum(1,True)+.5*I.GAIN*15)/((ok*u*u).sum(1,True)+.5)
    long=ridge(prior).clamp(-30,30); short=ridge(recent).clamp(-30,30)
    gain=((long/(I.GAIN*15)) - 1).clamp(-1,1)
    val=(dy-short*u).abs()-(dy-long*u).abs()
    diff=(test*val).sum(1,True)/6.842
    n=prior.sum(1,True).float()
    evidence=diff.clamp(-2.,2.)*n/(n+2)
    return evidence,gain*n/(n+2)
def lam(x):
    evidence,gain=feature(x)
    return (6*evidence).sigmoid(),gain
def slots(g):return [int(k) for k in g]*(4//len(g))
def kernels(x,a,p,g):
    d=tr.make(x,a,p) # shared direct effect is identical across all arms
    v=x[:,-1,1:2].clamp(0,15)
    d['g0']=t.full_like(v,I.GAIN)
    d['hold0']=d['contrast'][:,0]*p[:,1,6:7]*v/v.log1p().clamp_min(1e-5)
    if g!='0123':
        for k in ['resp','contrast']: d[k]=d[k][:,slots(g)]
    return d
def hist(d,ll,gate,kind,g):
    fac,adj=gate
    if kind=='shuffle':fac=t.roll(fac,1,0)
    w=fac if kind in ('auto','shuffle','both') else (.5 if kind=='half' else (1. if kind=='replay' else 0.))
    score=ll[:,slots(g)]
    d['full']=w*(score-score.mean(1,True))
    if kind in ('gain','both'):d['g0']=d['g0']*(1+fac*adj)
class Uniform(tr.Head):
    def forward(self,d,arm):
        mu,w,p,b,v=super().forward(d,arm)
        return mu,t.full_like(w,.25),p*0,b,v
def update_inputs(x,a,mu,w,obs,g,kind):
    z=online.features(x,a,I.mix(w,mu),w,mu,obs)
    # Remove the legacy fixed 45-minute sensitivity branch in all factorial arms.
    # Keep the exact original checkpoint as a separate unchanged comparator.
    if kind!='original':
        step=a[:,:,0].clamp(0,15).log1p()-x[:,[-1],1].clamp(0,15).log1p()
        q=[]
        for j in range(8):
            ds=step[:,j:j+1]
            q.append(ds)
        z['drive']=step[:,3:]-step[:,1:2]
    return z
def mats(x,a,p,g):
    batches=[kernels(x[i],a[i],p[i],g) for i in tr.slices(len(x),4096)]
    return {k:t.cat([v[k] for v in batches]) for k in batches[0]}
def apply(d,head,st,x,a,ll,gate,obs,kind,g):
    mu,w,_,_,var=head(d,'full')
    z=update_inputs(x,a,mu,w,obs,g,kind)
    y=online.apply(st,z,remove=(kind=='uniform'))
    assert y.isfinite().all()
    return y,mu,w,var
def train(seed):
    testgpu()
    ev=np.load(I.A/'events.npz');c=np.load(I.L/'private/timecheck.npz')
    part=ev['part'];pid=ev['pid'];y=ev['y'];nt=int((part<2).sum())
    assert nt==44215
    x=T(ev['x'][:nt]);a=T(ev['a'][:nt]);p=I.representation('mimic',np.arange(nt),seed)
    ll=T(np.load(I.B/'private/evidence.npz')['full'][:nt])
    obs={k:T(c[k][:nt]) for k in ('map60','chart60')}
    yy=T(y[:nt])
    ok=np.isfinite(y[:nt,3:]).any(1)
    train,val=[np.flatnonzero(ok&(part[:nt]==j)) for j in (0,1)]
    assert len(train)==42898 and len(val)==767
    sel=ok & c['aligned60'][:nt] & np.isfinite(c['map60'][:nt]).any(1)&(ev['x'][:nt,-1,8]==0)
    trn,va=[online.idx(sel&(part[:nt]==j)) for j in (0,1)]
    assert len(trn)==17469 and len(va)==313
    pw=T(np.zeros(nt))
    for ix in (train,val):pw[ix]=tr.weights(pid[ix])
    gate=lam(x)
    log('history evidence fraction',float((gate[0][trn]!=.5).float().mean()))
    meta=[]
    for g in choices:
        d=mats(x,a,p,g)
        d.update(y=yy.nan_to_num(),mask=yy.isfinite().float(),pw=pw)
        mean=d['f'][train].mean(0);sd=d['f'][train].std(0).clamp_min(.01)
        d['f']=((d['f']-mean)/sd).clamp(-5,5)
        # Duplicating one kernel makes historical reassignment mathematically inert.
        kinds=['prior','both'] if len(g)==1 else ['prior','auto','both']
        if len(g)==4:kinds+=['uniform','replay','half','shuffle','gain']
        for kind in kinds:
            label=g+'_'+kind
            dest=loc/f'{seed}_{label}.pt'
            if dest.exists():
                meta.append(I.state(dest)['meta']);continue
            t.manual_seed(seed)
            m=(Uniform if kind=='uniform' else tr.Head)(len(mean)).cuda()
            d['g0']=t.full_like(d['g0'],I.GAIN)
            hist(d,ll,gate,kind,g)
            head,h=tr.fit('full',d,train,val,seed,m,False)
            with t.no_grad():
                mu,w,_,_,_=head(d,'full')
                z=update_inputs(x,a,mu,w,obs,g,kind)
            # No online weight changes for the uniform arm.
            mode='adapt' if kind=='uniform' else 'online'
            q,st=online.train(seed,mode,z,trn,va,pid[:nt],yy)
            with t.no_grad():
                yh=online.apply(st,z)
                target=yy[va,3:]
                loss=(yh[va]-target).abs().nanmean(1)
                assert abs(float((loss*online.weight(pid[arr(va)])).mean()*15)-min(q['curve']))<1.e-4
            row=dict(seed=seed,label=label,head_epoch=h['epoch'],update_epoch=q['epoch'],
                     head_val=min(h['curve']),val=min(q['curve']),params=sum(v.numel() for v in head.parameters()))
            log('fit',row)
            meta.append(row)
            t.save(dict(head=head.state_dict(),mean=mean,sd=sd,update=st,meta=row,curve=h,adapt=q),dest.with_suffix('.part'))
            dest.with_suffix('.part').replace(dest)
            (H/'results'/f'train{seed}.json').write_text(json.dumps(meta,indent=1))
    (H/'results'/f'train{seed}.json').write_text(json.dumps(meta,indent=1))
    log('complete',seed,len(meta))
if __name__=='__main__':train(int(sys.argv[1]))
