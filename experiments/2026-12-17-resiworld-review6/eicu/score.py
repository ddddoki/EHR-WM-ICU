"""Patient- and hospital-paired forecast errors. All reports contain aggregate data only."""
import json, numpy as np
from pathlib import Path
H=Path(__file__).resolve().parent
D=H/'PRIVATE'
N=5000
MODELS=['ResiWorld','EHR-WM','GRU']
rng=np.random.default_rng(121723)
def q(x):
    return np.quantile(x,[.025,.975],axis=0).tolist()
def combine(pid,values):
    pts,ix,ii,n=np.unique(pid,return_index=True,return_inverse=True,return_counts=True)
    return pts,ix,np.column_stack([np.bincount(ii,weights=v)/n for v in values.T])
def delta(diff,site):
    _,ix,ss,ns=np.unique(site,return_index=True,return_inverse=True,return_counts=True)
    n=len(diff);k=len(ix)
    means=np.bincount(ss,weights=diff)/ns
    per_patient=diff[rng.integers(n,size=(N,n))].mean(1)
    b=rng.integers(k,size=(N,k))
    group=np.average(means[b],weights=ns[b],axis=1)
    loo=(diff.sum()-means*ns)/(n-ns) if k>1 else [0.]
    return dict(estimate=float(diff.mean()),patient_ci=q(per_patient),cluster_ci=q(group) if k>1 else None,
                macro_site=float(means.mean()),macro_cluster_ci=q(means[b].mean(1)) if k>1 else None,
                macro_wins=int((means<0).sum()),patient_wins=int((diff<0).sum()),
                median_patient=float(np.median(diff)),leave_site_out=[float(min(loo)),float(max(loo))] if k>1 else None)
def ptmat(p,site,err,m):
    pts,ix,e=combine(p[m],err[m]);s=site[m][ix]
    assert np.array_equal(s[np.searchsorted(pts,p[m])],site[m])
    return pts,s,e
def summary(p,site,err,m):
    pts,s,e=ptmat(p,site,err,m)
    u,ns=np.unique(s,return_counts=True)
    ret=dict(n=len(pts),hospitals=len(u),events=int(m.sum()),max_site_patients=int(ns.max()),singleton_sites=int((ns==1).sum()),
         MAE=dict(zip(MODELS,e.mean(0).tolist())),vs_EHR=delta(e[:,0]-e[:,1],s),vs_GRU=delta(e[:,0]-e[:,2],s))
    return ret
def selective(m):
    ok=m&np.isfinite(y[:,-1])
    if not ok.any():return None
    err=abs(unpred[ok,-1]-y[ok,-1])
    cut=pred['cut'];v=variance[ok,-1]
    keep=(v<cut)+pred['frac']*(v==cut)
    patients,ix,z=combine(p[ok],np.stack([keep,err,keep*err],axis=1))
    return dict(n_cal=int(pred['n_cal']),patients=len(patients),coverage=float(z[:,0].mean()),kept_patients=int((z[:,0]>0).sum()),
                MAE_uncalibrated=float(z[:,1].mean()),MAE_uncalibrated_kept=float(z[:,2].sum()/z[:,0].sum()) if z[:,0].sum() else None)
def comp_pair(p1,s1,e1,m1,p2,s2,e2,m2):
    u,s,a=ptmat(p1,s1,e1,m1);v,l,b=ptmat(p2,s2,e2,m2)
    shared,ii,jj=np.intersect1d(u,v,return_indices=True)
    assert np.array_equal(s[ii],l[jj])
    x=a[ii];y=b[jj];g=s[ii];z=x-y
    return dict(patients=len(shared),hospitals=len(np.unique(g)),events_first=int(np.isin(p1[m1],shared).sum()),
          events_second=int(np.isin(p2[m2],shared).sum()),mae_first=x.mean(0).tolist(),mae_second=y.mean(0).tolist(),
          RW_minus_EHR_first=delta(x[:,0]-x[:,1],g),RW_minus_EHR_second=delta(y[:,0]-y[:,1],g),
          change_RW_minus_EHR=delta(z[:,0]-z[:,1],g),
          changes={k:delta(z[:,j],g) for j,k in enumerate(MODELS)})
def errs(v,y):
    assert np.isfinite(v).all() and np.isfinite(y).any(1).all()
    return np.nanmean(abs(v-y[:,None,:]),2)
d=dict(np.load(D/'external.npz'));old=dict(np.load(D/'original.npz'))
p,site,y=d['sp'],d['s_site'],d['sy'][:,3:,1]*15+75
oldy=old['y'][:,3:,1]*15+75
pred=dict(np.load(D/'out.npz'))
ends=np.load(D/'splits.npy')
def convert(k):
    z=pred[k].astype('float64')
    if 'co_'+k in pred:
        coef=pred['co_'+k]
        z=z*(1+coef[:,1])+coef[:,0]
    return z*15+75
full=np.stack([convert(k) for k in ['M2','EHR','GRU']],axis=2)
assert full.shape==(3,ends[-1],3,5)
v0,vold,v85,v115=np.split(full.mean(0),ends[:-1])
unpred=pred['M2'][:,:len(p)].astype(float).mean(0)*15+75
variance=pred['M2'][:,:len(p)].astype(float).var(0)+pred['variance'][:,:len(p)].astype(float).mean(0)
err=errs(v0,y);err_old=errs(vold,oldy)
allmask=p>0
masks={'fresh_all10':d['unseen_all'],'fresh_map17':d['unseen_map'],'new_patient':d['archive']=='new','all':allmask,
       'earlier_patients':d['archive']!='new','absolute':d['absolute'],'explicit_weight_norm':~d['absolute'],
       'complete':d['whole'],'cutoff3':d['s3'],'cutoff6_only':~d['s3'],'old_prefix':d['archive']=='prefix','old_absolute':d['archive']=='absolute','old_eicu_uniform':d['archive']=='eicu'}
masks.update(new_patients_known_map_sites=masks['new_patient']&~d['unseen_map'],
             new_patients_known_any_sites=masks['new_patient']&~d['unseen_all'],
             fresh10_cutoff3=d['s3'] & d['unseen_all'])
assert masks['fresh_all10'].sum()==193 and (d['absolute'][masks['fresh_map17']]).all()
out=dict(seeds=[1203,1204,1205],draws=N,model_order=MODELS,groups={},same_people={},check={})
for label,m in masks.items():
    z=out['groups'][label]=summary(p,site,err,m);z['4h_selective']=selective(m)
    z['action_events']=dict(zip(['increase','decrease','stop'],np.bincount(d['st'][m].astype(int),minlength=3).tolist()))
    if label in ['fresh_all10','fresh_map17','all','new_patient']:
        seed_diff=[]
        for each in full[:,:len(p)]:
            _,_,e=ptmat(p,site,errs(each,y),m)
            seed_diff.append((e[:,0]-e[:,1]).mean().item())
        z['seed_difference']=seed_diff
        print(label,z['n'],z['MAE'],z['vs_EHR'],flush=True)
oldm=old['p']>0
out['groups']['old_eicu']=summary(old['p'],old['site'],err_old,oldm)
scores=json.loads((H.parents[1]/'resiworld_five_20261216/scores.json').read_text())
for name in ['eicu','prefix','absolute']:
    got=out['groups']['old_'+name]['MAE']
    prior=scores[name]['all']['mae']
    out['check'][name]={k:got[k]-prior[kk] for k,kk in zip(MODELS,('M2','EHR','GRU'))}
assert max(abs(d) for c in out['check'].values() for d in c.values())<.03,out['check']
# Compare two horizon-coverage criteria within patients; numerator of both models identical within each rule.
same=out['same_people']
same['3h_minus_6h']=comp_pair(p,site,err,d['s3'],p,site,err,allmask)
same['fresh10_3h_minus_6h']=comp_pair(p,site,err,d['s3']&d['unseen_all'],p,site,err,d['unseen_all'])
same['uniform_minus_original']=comp_pair(p,site,err,masks['old_eicu_uniform'],old['p'],old['site'],err_old,oldm)
for k,v in [('085',v85),('115',v115)]:
    ab=d['absolute']
    uu=errs(v,y[ab]);u=ab[ab]
    z=same['kg_'+k+'_minus_recorded']=comp_pair(p[ab],site[ab],uu,u,p,site,err,ab)
    _,_,sh=ptmat(p[ab],site[ab],np.nanmean(np.where(np.isfinite(y[ab,None,:]),abs(v-v0[ab]),np.nan),2),u)
    z['abs_change_in_prediction']=sh.mean(0).tolist()
(H/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False))
print('Archive check',out['check'],flush=True)
print('Rule changes',[(k,z['patients'],z['change_RW_minus_EHR']['estimate']) for k,z in same.items()])
