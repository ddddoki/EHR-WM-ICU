"""Score all locked arms with identical masks. No eICU target arrays go to the training host."""
from pathlib import Path
import numpy as np
import os,csv,json,hashlib,sys
os.umask(0o077)
D=Path(__file__).resolve().parent;P=D/'private';O=D/'results';O.mkdir(exist_ok=True)
R=Path(os.environ.get('RESIWORLD_ROOT',D.parent))
def write(name,r):
    with (O/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=r[0],lineterminator='\n')
        w.writeheader();w.writerows(r)
def dataset(name):
    c=np.load(P/('timecheck.npz' if name=='mimic' else 'eicu_time.npz'))
    for seed in (1203,1204,1205):
        info=json.loads((O/f'clinical{seed}.json').read_text())
        for k in ['timecheck.npz','eicu_time.npz']:
            assert info['sha'][k]==hashlib.sha256((P/k).read_bytes()).hexdigest()
    if name=='mimic':
        ev=np.load(R/'resiworld_paths_20261218/clinical/private/events.npz')
        h=ev['part']==2
        y=ev['y'][h].astype('d')
        pid=ev['pid'][h];site=pid
        ok=np.isfinite(y[:,3:]).any(1)&(ev['x'][h,-1,8]==0)
        assert ok.sum()==22789
        early=ok&np.isfinite(y[:,:2]).any(1)
        assert early.sum()==19838
        aligned=c['aligned60'][h]
        report=dict(old_early=int(early.sum()),old_live=int((early&(c['tgt_avail'][h,:2]<=60.00001).any(1)).sum()),
            second_total=int(np.isfinite(y[early,1]).sum()),second_live=int((c['tgt_avail'][h,1][early]<=60.00001).sum()))
        assert (c['avail60'][h][np.isfinite(c['map60'][h])]<=60.00001).all()
        assert np.allclose(c['tgt_chart'][h]>=119.99999,np.isfinite(y)&(np.arange(8)>=3)[None]) or np.nanmin(c['tgt_chart'][h,3:])>=119.999
    else:
        f=np.load(R/'resiworld_review6_20261217/eicu/PRIVATE/external.npz')
        pid,site=f['sp'],f['s_site'];y=f['sy'][:,:,1].astype('d')
        h=slice(None)
        ok=np.isfinite(y[:,3:]).any(1)
        assert ok.sum()==6877 and len(np.unique(site))==49
        aligned=ok.copy()
        report=dict(recording_time='measurement time only')
    v=np.isfinite(c['map60'][h]);live=v.any(1);both=v.all(1)
    primary=ok&live&aligned
    earlier=np.isfinite(c['map30'][h]).any(1)
    paired=primary&earlier
    if name=='mimic':paired&=c['aligned30'][h]
    next_action=np.minimum(c['next_ne'][h],c['next_co'][h])
    masks={'primary':primary,'no_redose':primary&(next_action>60.0001),
       'all_aligned':ok&aligned,'both':primary&both,'matched_30':paired}
    if name=='mimic':
        masks.update(plan_given=ok&live,first_only=primary&v[:,0]&~v[:,1],late_only=primary&~v[:,0]&v[:,1])
    else:
        masks['ten_hospitals']=primary&f['unseen_all'].astype(bool)
    no_action=c['tgt_chart'][h,3:]<next_action[:,None]-1.e-4
    masks['before_next']=primary&(np.isfinite(y[:,3:])&no_action).any(1)
    report.update(eligible=int(ok.sum()),visible=int((ok&live).sum()),aligned=int((ok&aligned).sum()),
        visible_aligned=int(primary.sum()),visible_two=int((primary&both).sum()),
        first_only=int((primary&v[:,0]&~v[:,1]).sum()),second_only=int((primary&~v[:,0]&v[:,1]).sum()),
        median_last_minute=float(np.median(np.nanmax(c['chart60'][h][primary],1))),
        no_redose=int(masks['no_redose'].sum()))
    print(name,report,flush=True)
    return pid,site,y[:,3:],masks,no_action,report
def score(name):
    pid,site,y,masks,noredose,report=dataset(name)
    pred=[np.load(P/f'{name}{s}.npz') for s in (1203,1204,1205)]
    u={k:np.stack([p[k] for p in pred]).astype('d') for k in pred[0].files}
    diag=u.pop('diagnostic').mean(0)
    assert all(v.shape==(3,len(y),5) for v in u.values())
    assert all(np.isfinite(v).all() for k,v in u.items() if k!='carry')
    rows=[];comp=[];detail=[]
    for group,mask in masks.items():
        if mask.sum()<20:continue
        y0=y[mask].copy()
        if group=='before_next':y0[~noredose[mask]]=np.nan
        assert np.isfinite(y0).any(1).all()
        people,first,j,c=np.unique(pid[mask],return_index=True,return_inverse=True,return_counts=True)
        hospital=site[mask][first]
        assert (hospital[j]==site[mask]).all()
        _,p,cs=np.unique(hospital,return_inverse=True,return_counts=True)
        meta=dict(group=group,events=int(mask.sum()),patients=len(c),clusters=len(cs),slots=int(np.isfinite(y0).sum()))
        def patient(x):return np.bincount(j,weights=x)/c
        methods={}
        for k,arr in u.items():
            if k=='carry' and group=='all_aligned':continue
            if k=='rw_30' and group!='matched_30':continue
            z=arr[:,mask]
            err=15*np.nanmean(abs(np.concatenate((z.mean(0,keepdims=True),z))-y0),axis=2)
            assert np.isfinite(err).all()
            methods[k]=np.stack([patient(v) for v in err],1)
        avg={'tv':0,'path_shift':1,'gain_shift':2,'level_shift':3}
        detail.append(dict(**meta,**{key:patient(diag[mask,q]).mean() for key,q in avg.items()}))
        contrasts=[('rw_online',k) for k in methods if k!='rw_online']
        for k in ['gru','ehr','rw']:
            contrasts.extend([(k+'_level',k),(k+'_adapt',k),(k+'_adapt',k+'_level'),(k+'_adapt',k+'_simple')])
        contrasts+=[('rw_adapt','gru_adapt'),('rw_adapt','ehr_adapt'),('same_no_path','rw_level')]
        values=[*methods.values(),*(methods[ref]-methods[k] for k,ref in contrasts)]
        mat=np.stack(values,1)
        avg=mat.mean(0)
        sums=np.column_stack([np.bincount(p,weights=row) for row in mat[:,:,0].T])
        draws=np.random.default_rng(121823).multinomial(len(cs),np.ones(len(cs))/len(cs),size=5000).astype('f')
        lo,hi=np.quantile((draws@sums)/(draws@cs)[:,None],[.025,.975],axis=0)
        def stats(i):
            return dict(estimate=avg[i,0],lo95=lo[i],hi95=hi[i],seed1203=avg[i,1],seed1204=avg[i,2],seed1205=avg[i,3])
        for i,k in enumerate(methods):
            rows.append(dict(**meta,model=k,**stats(i)))
            if group=='primary':print(k,round(avg[i,0],6),flush=True)
        for i,(k,ref) in enumerate(contrasts,len(methods)):
            comp.append(dict(**meta,model=k,ref=ref,**stats(i)))
            if group=='primary' and k=='rw_online':print('gain',ref,*np.round([avg[i,0],lo[i],hi[i]],6),flush=True)
    (O/f'{name}_time.json').write_text(json.dumps(report,indent=2)+'\n')
    for suffix,vals in [('metrics',rows),('pairs',comp),('movement',detail)]:
        write(name+'_'+suffix+'.csv',vals)
if __name__=='__main__':score(sys.argv[1])
