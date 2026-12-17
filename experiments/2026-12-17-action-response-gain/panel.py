"""Build landmarks and matched actions from existing frozen out-of-fold predictions."""
import numpy as np,sys
from pathlib import Path
from scipy.spatial import cKDTree
from cohort import B,H,wts,read
def exposure(s,a):
    if s=='dev':
        x=np.concatenate([np.load(p)['pre'] for p in sorted((B/'m1-gru96.GGYSHJFU/private_all').glob('shard_*.npz'))])
        idx=np.concatenate([np.load(B/'csd_full_revision_20261205'/f'f{k}_s1203/traj_oof.npz')['index'] for k in range(3)])
        x=x[idx]
    else:
        files=sorted((B/'csd_scaling_20261204/reserved').glob('part*.npz'))
        x=np.concatenate([np.load(p)['sx'] for p in files if 'sx' in np.load(p)])
        idx=np.arange(len(x))
    x=x.astype('f')
    np.testing.assert_allclose(x[:,-1],a['raw'],atol=1.e-5)
    tm=np.load(H/f'gaps_{s}.npz')['hours'][idx]
    return x,tm
def evidence(x):
    # Prior 24h, consecutive 30-minute bins. No future index data.
    u=x[:,:,9].clip(0,15)
    b=x[:,:,1]*15+75
    known=x[:,:,33]==0
    seen=(x[:,:,17]>0)&(x[:,:,18]<1/48-1e-6)
    dose=np.log1p(u/.2)
    def past(lag):
        k=48-lag
        du=dose[:,1:k+1]-dose[:,:k]
        ok=(abs(du)>.05)&seen[:,:k]&seen[:,lag:]&(x[:,lag:,19]>0)
        for j in range(lag+1):
            ok&=known[:,j:k+j]&(x[:,j:k+j,10]==x[:,:k,10])
            if j>1:ok&=abs(dose[:,j:k+j]-dose[:,1:k+1])<.01
        dy=((b[:,lag:]-b[:,:k])/10).clip(-3,3)
        z=dy-.35*x[:,:k,3].clip(-2,2)
        w=ok*np.exp2(-np.arange(k-1,-1,-1)/16)
        out=[];power=(w*du**2).sum(1)
        for valid in [du>0,du<0]:
            g=w*valid
            den=(g*du**2).sum(1)
            out.extend([(g*du*dy).sum(1)/(den+.25),(g*du*z).sum(1)/(den+.25),
                (g*dy).sum(1)/(g.sum(1)+.5),np.log1p(den)])
        return np.column_stack(out),power,ok.sum(1)
    e1,p1,n1=past(1);e2,p2,n2=past(2)
    strength=p1+.5*p2
    return np.c_[e1,e2],strength/(strength+1),n1+n2
def inputs(s):
    a=read(s);x,tm=exposure(s,a)
    h,g,n=evidence(x)
    r=a['raw'];u=a['info'];p=a['p'];y=a['y'];fold=a['fold']
    old=r[:,9];new=u[:,1];d=np.log1p(new.clip(0,15)/.2)-np.log1p(old.clip(0,15)/.2)
    b=r[:,1]*15+75
    keep=(r[:,33]==0)&(a['t']<3)
    align=keep&(abs(u[:,0]-old)<1.e-5)&(r[:,17]>0)&(r[:,18]<2/24)
    stable=u[:,6:]<u[:,3:5].min(1)[:,None]-1.e-6
    obs=np.isfinite(y)&keep[:,None]
    primary=stable&obs&align[:,None]
    # Pair on initial MAP, recent MAP change, HR and visible dose. Use the first eligible target.
    jj=primary[:,:2].argmax(1)
    usable=primary[:,:2].any(1)&(r[:,13]>0)&(abs(d)>.03)
    candidates=[]
    for f in np.unique(fold):
        ix=np.flatnonzero(usable&(fold==f))
        c=np.c_[b/6,r[:,3]*15/6,r[:,0]*20/18,np.log1p(old/.2)/.6,r[:,18]*48]
        near=cKDTree(c[ix]).query_pairs(1,p=np.inf,output_type='ndarray')
        i,j=ix[near.T]
        good=(jj[i]==jj[j])&(abs(d[i]-d[j])>=.25)&(r[i,10]==r[j,10])
        i=i[good];j=j[good]
        diff=((c[i]-c[j])**2).sum(1)
        for same in (False,True):
            ok=(p[i]==p[j]) if same else (p[i]!=p[j])
            if same:ok&=abs(tm[i]-tm[j])>4.25+1.e-6
            used=set()
            for k in np.argsort(diff,kind='stable'):
                if not ok[k] or i[k] in used or j[k] in used:continue
                used.update((i[k],j[k]))
                l,m=(i[k],j[k]) if d[i[k]]>d[j[k]] else (j[k],i[k])
                candidates.append((l,m,jj[l],int(same)))
    pairs=np.array(candidates,dtype=int)
    w=np.zeros_like(y);ow=np.zeros_like(y)
    for mask,z in [(primary,w),(obs,ow)]:
        i,j=np.nonzero(mask);z[i,j]=wts(p[i],i)
    hist=np.c_[r[:,:9],np.log1p(old/.2),r[:,10:13],r[:,14],r[:,18],a['holdmu'][:,[0,3,7]]]
    assert np.isfinite(hist).all() and np.isfinite(h).all()
    v=dict(x=hist,e=h,g=g,du=d,base=a['indexmu']*15+75,hold=a['holdmu']*15+75)
    print(s,len(y),'past',int((g>0).sum()),'eligible',usable.sum(),'pairs cross/within',np.bincount(pairs[:,3]),'aligned',align.sum(),flush=True)
    meta=dict(p=p,y=y,b=b,stable=primary,obs=obs,pairs=pairs,n=n,tm=tm,fresh=r[:,18]<1/48-1e-6,align=align)
    np.savez_compressed('meta_'+s+'.npz',**meta)
    if s=='dev':v.update(y=np.nan_to_num(y),b=b,fold=fold,pairs=pairs,w=w,ow=ow)
    return v
if __name__=='__main__':
    arrays={}
    for s in ('dev','reserved'):
        v=inputs(s)
        for key,x in v.items():arrays[('test_' if s=='reserved' else '')+key]=x.astype('f')
    np.savez_compressed('data.npz',**arrays)
