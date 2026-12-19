"""Reconstruct exact patient-disjoint training and scoring indices locally."""
from pathlib import Path
import numpy as np, hashlib
H=Path(__file__).resolve().parent;P=H/'private'; D=H.parent
U=D/'resiworld_online_20261218/private'
def gather(folder,glob,keys):
    z=[];vl=[]
    for f in sorted(folder.glob(glob)):
        with np.load(f) as v:
            if keys[0] in v:z.append([v[k] for k in keys])
            if 'group' in v:vl.append(v['patient'][v['group']==1])
    return [np.concatenate(v) for v in zip(*z)],vl
def build():
    (pid,typ,y,a,g,x),vals=gather(D/'csd_m1_two_stage_20261203/PRIVATE_all','shard*.npz',['ep','typ','fy','act','eg','pre'])
    vv=np.unique(np.r_[np.concatenate(vals),pid[g==1]])
    np.random.default_rng(20261204).shuffle(vv)
    fold=np.load(D/'csd_vnext_full_20261204/PRIVATE/fold.npy')
    ii=np.r_[np.flatnonzero((g==0)&(typ!=3)&(fold[pid]!=3)),np.flatnonzero((g==1)&(typ!=3)&np.isin(pid,vv[1::2]))]
    assert len(ii)==44215
    (rp,ry,ra,rx),_=gather(D/'csd_full_blueprint_20261204/PRIVATE/reserved','part*.npz',['sp','sy','sa','sx'])
    c=np.load(U/'timecheck.npz')
    allp=np.r_[pid[ii],rp];ally=np.r_[y[ii,:,1],ry[:,:,1]]
    assert hashlib.sha256(np.column_stack([allp,np.nan_to_num(ally)*1000]).round().astype('<i8').tobytes()).hexdigest()==c['check'].item()
    full=np.r_[a[ii,:,:2],ra]
    hist=np.r_[x[ii][:,:,[1,6,7,8]],rx[:,:,[1,9,10,33]]]
    for key,sl in [('dev',slice(0,44215)),('reserved',slice(44215,None))]:
        mask=(hist[sl,-1,3]==0)&c['aligned60'][sl]&np.isfinite(c['map60'][sl]).any(1)&np.isfinite(ally[sl,3:]).any(1)
        print(key,mask.sum())
        assert mask.sum()==(17782 if key=='dev' else 8956)
        np.savez(P/f'{key}.npz',pid=allp[sl],cluster=allp[sl],mask=mask,y=ally[sl,3:],a=full[sl],h=hist[sl,-12:],maps=c['map60'][sl],ticks=c['chart60'][sl])
    e=np.load(D/'resiworld_review6_20261217/eicu/PRIVATE/external.npz')
    te=np.load(U/'eicu_time.npz')
    good=np.isfinite(te['map60']).any(1)
    assert good.sum()==6741
    np.savez(P/'eicu.npz',pid=e['sp'],cluster=e['s_site'],mask=good,y=e['sy'][:,3:,1],a=e['sa'],h=e['sx'][:,-12:,[1,9,10,33]],maps=te['map60'],ticks=te['chart60'])
    print('checked',good.sum())
if __name__=='__main__':build()
