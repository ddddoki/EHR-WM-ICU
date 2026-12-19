"""Fixed prediction time. Fit the history once for every plan. No label enters these features."""
import os,sys,numpy as np
from pathlib import Path
J=Path(__file__).resolve().parent;P0=J/'private'
sys.path.insert(0,str(J.parent/'resiworld_review_ab_20261220'))
from bdata import *
from dynamics import fit
def population(site):
    ext=site=='eicu'
    ev=np.load(I.E if ext else I.A/'events.npz')
    c=np.load(I.L/'private'/('eicu_time.npz' if ext else 'timecheck.npz'))
    valid=np.isfinite(c['map60']).any(1)
    if ext:
        x=ev['x'][:,:,[1,9,10,11,12,17,18,19,33]]
        ii=np.flatnonzero(valid);assert len(ii)==6741
        ll=ev['ll'][ii]
    else:
        x=ev['x'];part=ev['part']
        ii=np.flatnonzero(valid&c['aligned60']&(x[:,-1,8]==0)&np.isfinite(ev['y'][:,3:]).any(1))
        assert list(np.bincount(part[ii]))==[17469,313,8956]
        ll=np.load(I.B/'private/evidence.npz')['full'][ii]
    a=T(ev['a'][ii]);hold=a.clone()
    if not ext:hold[:,:2]=T(c['a60'][ii])
    hold[:,2:]=hold[:,1:2].clone()
    obs={k:T(c[k][ii]) for k in ['map60','chart60']}
    return ii,T(x[ii]),T(ll),a,hold,obs,ev
def drug_block(site,ii):
    if site=='mimic':
        v=np.concatenate([np.load(P0/f'link_{k}.npz')['v'] for k in ('dev','reserved')])
    else:v=np.load(P0/'link_eicu.npz')['v']
    d=T(v[ii]);past=d[:,:50]
    # Anchored at minute 60. Prefix features never access the next six bins.
    u=past[:,:,:,1]+.4*past[:,:,:,0]
    # Per-drug levels, short and long filtered exposure, recent positive and negative changes.
    last=past[:,-1]
    rank=T(range(49,-1,-1))
    filters=t.stack([(rank*(-30/q)).softmax(0) for q in (30.,120.,360.)])
    block=t.einsum('qt,ntdl->ndql',filters,past).flatten(2)
    days=(past[:,:,:,0]>0).float()
    age=t.where((past[:,:,:,3:].sum(-1)>.01),rank[:,None],50.).amin(1)
    d0=t.cat([last,past[:,-2],block,(days.mean(1))[:,:,None],(age/50)[:,:,None]],-1)
    # Separate retrospective probe. Future co-pressor schedules are never passed into the primary fit.
    diff=d[:,50:,:,:3]-d[:,49:50,:,:3]
    return d0,diff
def common(site):
    ii,x,ll,a,hold,obs,ev=population(site)
    print(site,len(ii),'assembling',flush=True)
    h=x[:,:,0]*15
    y=obs['map60']*15
    v=t.where(y[:,1].isfinite(),y[:,1],y[:,0])
    mask=y.isfinite().float()
    n=mask.sum(1)
    ne=hold[:,:2,0].clamp(0,15).log1p()
    q=hold[:,:2,1]
    pre=x[:,-1,1].clamp(0,15).log1p()
    d,diff=drug_block(site,ii)
    f=t.column_stack([h[:,-1],h[:,-4:].mean(1),h[:,-12:].mean(1),h.std(1),h[:,-4:].std(1),x[:,-1,6],I.m.noise_scale(x),
        v,y.nan_to_num(),mask,obs['chart60'].nan_to_num(),v-h[:,-1],(v-h[:,-1]).abs(),pre,ne,ne-pre[:,None],q,x[:,-1,2],x[:,-8:,2].mean(1)])
    # History trajectories include only actual measurements or first-hour observations; old history masks distinguish copies.
    u=t.stack([hold,t.cat([hold[:,:2],a[:,2:]],1)],1)
    parts={}
    for i in range(0,len(x),8192):
        sl=slice(i,i+8192)
        sub=fit(x[sl],u[sl],obs['chart60'][sl],obs['map60'][sl])
        for k,val in sub.items():parts.setdefault(k,[]).append(arr(val))
    payload={k:np.concatenate(q) for k,q in parts.items()}
    payload.update(basic=arr(f),drug=arr(d),future=arr(diff),ne=arr(ne[:,1]),ii=ii)
    if site=='mimic':
        trn=ii[:17782]
        payload.update(y=ev['y'][trn,3:]*15,patient=ev['pid'][trn])
    np.savez(P0/f'block_{site}.npz',**payload)
    print(site,'completed features',flush=True)
def rw(site,seed):
    ii,x,ll,a,hold,obs,ev=population(site)
    p=I.representation(site,ii,seed)
    model,s,_,_,ad=cuda(I.load(seed))
    out={}
    for key,act in [('hold',hold),('record',a)]:
        preds=[];spread=[]
        for i in I.tr.slices(len(x),3072):
            d=I.tr.make(x[i],act[i],p[i])
            v=x[i,-1,1:2].clamp(0,15)
            d.update(full=ll[i],g0=t.full_like(v,I.GAIN),
                hold0=d['contrast'][:,0]*p[i,1,6:7]*v/v.log1p().clamp_min(1.e-5))
            d['f']=((d['f']-s['loc'])/s['scale']).clamp(-5,5)
            mu,w,_,_,var=model(d,'full')
            zz=I.m.features(x[i],act[i],I.mix(w,mu),w,mu,{k:a0[i] for k,a0 in obs.items()})
            y=I.m.apply(ad['rw_online'],zz)
            preds.append(arr(y*15));spread.append(arr(var[:,3:]))
        out[key]=np.concatenate(preds)
        if key=='hold':out['var']=np.concatenate(spread)
    assert all(np.isfinite(z).all() for z in out.values())
    np.savez(P0/f'base_{site}_{seed}.npz',**out)
    print(site,seed,'original',flush=True)
if __name__=='__main__':
 testgpu()
 for site in ('mimic','eicu'):
    if int(sys.argv[1])==0:common(site)
    else:rw(site,int(sys.argv[1]))
