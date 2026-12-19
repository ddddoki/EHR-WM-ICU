"""Additional mechanistic control. Same original 45 minute update throughout."""
from evaluate import *
def fit(seed):
    ev=np.load(I.A/'events.npz'); c=np.load(I.L/'private/timecheck.npz')
    n=44215;ii=np.arange(n)
    x=T(ev['x'][:n]);a=T(ev['a'][:n]);p=I.representation('mimic',ii,seed)
    ll=T(np.load(I.B/'private/evidence.npz')['full'][:n]); obs={k:T(c[k][:n]) for k in ('map60','chart60')}
    sel=(ev['x'][:n,-1,8]==0)&c['aligned60'][:n]&np.isfinite(c['map60'][:n]).any(1)&np.isfinite(ev['y'][:n,3:]).any(1)
    iv=[online.idx(sel&(ev['part'][:n]==q)) for q in (0,1)]
    assert list(map(len,iv))==[17469,313]
    d=mats(x,a,p,'0123');f=d['f'];gate=lam(x)
    nets={}
    for kind in ['replay','auto','prior','half','shuffle']:
        h,_,mean,sd=bundle('0123_'+kind,seed)
        hist(d,ll,gate,kind,'0123');d['f']=((f-mean)/sd).clamp(-5,5)
        with t.no_grad():
            mu,w,_,_,_=h(d,'full')
            z=online.features(x,a,I.mix(w,mu),w,mu,obs)
        q,st=online.train(seed,'online',z,*iv,ev['pid'][:n],T(ev['y'][:n]))
        nets[kind]=(h,st,mean,sd)
    return nets
def run(nets,ori,x,a,p,ll,obs):
    d=mats(x,a,p,'0123');f=d['f'];gate=lam(x)
    rw,s=ori[:2]
    for label in ['replay','auto','prior','half','shuffle','frozen_replay','frozen_auto','frozen_prior','frozen_half','frozen_shuffle']:
        kind=label.split('_')[-1]
        if label.startswith('frozen'):
            h,st,mean,sd=rw,ori[-1]['rw_online'],s['loc'],s['scale']
        else:h,st,mean,sd=nets[label]
        hist(d,ll,gate,kind,'0123'); d['f']=((f-mean)/sd).clamp(-5,5)
        mu,w,_,_,_=h(d,'full')
        z=online.features(x,a,I.mix(w,mu),w,mu,obs)
        pred=online.apply(st,z)
        yield label,pred
@t.no_grad()
def evaluate(seed,nets):
    ori=cuda(I.load(seed))
    for site in ['mimic','eicu']:
        ii,index,X,x,ll,a,pid,obs=I.data(site)
        hold=a.clone();hold[:,2:]=hold[:,1:2].clone()
        old=np.load(ROOT/f'resiworld_review_p0_20261220/private/{site}_hold.npz')
        for task,act in [('hold',hold),('record',a)]:
            out={k:arr(y) for k,y in run(nets,ori,x,act,I.representation(site,ii,seed),ll,obs)}
            np.savez(loc/f'check_{site}_{task}_{seed}.npz',**out)
            log('check',seed,site,task,len(x))
    src=panel();enc=backbone(seed)
    for reg in ['stable','independent','drift','ood','clean']:
        X,x,u,tick,prefix,b,h,rate=synth(src,reg,661931)
        p=encode(enc,X);ll,_=replay(h,rate)
        bag={}
        for act in u.unbind(1):
            for k,y in run(nets,ori,x,act,p,ll,dict(map60=prefix,chart60=tick)):
                bag.setdefault(k,[]).append(y*15)
        pred={k:arr(pair(t.stack(vals,1))) for k,vals in bag.items()}
        z=np.load(loc/f'sim_{reg}_{seed}.npz')
        log('check',seed,reg,'mean abs diff',abs(z['rw']-pred['frozen_replay']).mean())
        np.savez(loc/f'check_{reg}_{seed}.npz',**pred)
if __name__=='__main__':
 seed=int(sys.argv[1])
 evaluate(seed,fit(seed))
