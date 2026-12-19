"""Server-side development selection, anonymous predictions and simulator scores."""
from pathlib import Path
import os,sys
os.umask(0o077)
os.environ.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
import numpy as np,json,csv
H=Path(__file__).resolve().parent;P=H/'private';O=H/'results'
seeds=[1203,1204,1205]
def save(n,rs):
 with (O/(n+'.csv')).open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
def grouped(pid,err):
 _,i,n=np.unique(pid,return_counts=True,return_inverse=True)
 return np.bincount(i,err)/n
def select():
 val=np.load(H.parent/'resiworld_review_p0_20261220/private/mimic_record_gated.npz')
 ii=(val['part']==1)&val['valid']&val['aligned']&np.isfinite(val['y']).any(1)
 assert ii.sum()==313
 pid=val['pid'][ii]
 loads=[np.load(P/f'mimic_record_{s}.npz') for s in seeds]
 scores={}
 for key in loads[0].files:
    pred=np.mean([q[key][ii] for q in loads],0)
    err=15*np.nanmean(abs(pred-val['y'][ii]),1)
    scores[key]=grouped(pid,err).mean()
 def best(n,kinds):
    return min((k for k in scores if len(k.split('_')[0])==n and k.split('_')[1] in kinds),key=scores.get)
 keys={}
 for n,q in [(1,'S'),(2,'D'),(4,'P')]:
    keys[q]=best(n,['prior'])
    keys[q+'plus']=best(n,['auto','both','shared','prior'])
 keys.update(U='0123_uniform',R='0123_replay',A='0123_auto',half='0123_half',shuffle='0123_shuffle',gain='0123_gain',both='0123_both',shared='0123_shared')
 keys['simple']=min([keys['Splus'],keys['Dplus']],key=scores.get)
 keys['fixed']=min([keys['P'],keys['half'],keys['R']],key=scores.get)
 keys['Dauto']=best(2,['auto'])
 (O/'choice.json').write_text(json.dumps(dict(arms=keys,val_mae=scores),indent=2))
 print('fixed from validation',keys,flush=True)
 return keys
def pack(keys):
 for site in ['mimic','eicu']:
    for target in ['hold','record','isolate']:
        inp=[np.load(P/f'{site}_{target}_{s}.npz') for s in seeds]
        data={};var=[np.load(P/f'{site}_var_{s}.npz') for s in seeds] if target=='hold' else None
        for k,q in keys.items():
            if q not in inp[0].files:continue
            scores=np.stack([a[q] for a in inp])
            assert np.isfinite(scores).all()
            data[k]=scores.mean(0)
            if target=='hold':
                data['sd_'+k]=(np.maximum(0,np.mean([a[q] for a in var],0)+scores.var(0))**.5).mean(1)
                if k in ['A','simple','R','D','P']:data['seed_'+k]=scores
        np.savez_compressed(P/f'{site}_{target}_pred.npz',**data)
        print('reduced',site,target,flush=True)
def sim(keys):
 out=[];dif=[];singles=[];track={}
 for reg in ['stable','independent','drift','ood','clean']:
    z=[np.load(P/f'sim_{reg}_{s}.npz') for s in seeds]
    pid=z[0]['patient'];truth=z[0]['truth']
    for row in z[1:]:np.testing.assert_allclose(row['truth'],truth,rtol=.0002,atol=.0001)
    if reg=='stable':
        n=len(np.unique(pid))
        w=np.random.default_rng(9821).multinomial(n,np.full(n,1/n),size=5000).astype(float)/n
    pool=dict(keys)
    pool.update({k:k for k in ['rw','gru','ehr','anchor','bank','k2','k13','no_history_fit']})
    pool.update({'anchor_'+k:'anchored_'+keys[k] for k in ['A','simple','P','D','R','shared']})
    vals={}
    for k,field in pool.items():
        pred=np.stack([v[field] for v in z if field in v.files])
        assert len(pred) in [1,3]
        if len(pred)==3:
            for i,a in enumerate(pred):
                singles.append(dict(regime=reg,model=k,seed=seeds[i],mae=grouped(pid,abs(a-truth).mean(1)).mean()))
        a=pred.mean(0,dtype=float)
        vals[k]=grouped(pid,abs(a-truth).mean(1))
        out.append(dict(regime=reg,model=k,mae=vals[k].mean(),sign=grouped(pid,(.5+.5*np.sign(a)*np.sign(truth)).mean(1)).mean(),amplitude=grouped(pid,abs(a).mean(1)).mean()))
    track[reg]=vals
    print(reg,[(k,round(vals[k].mean(),5)) for k in ['A','simple','rw','gru','bank']],flush=True)
 def compare(reg,ref,k,d):
    lo,hi=np.quantile(w@d,[.025,.975])
    dif.append(dict(regime=reg,ref=ref,model=k,gain=d.mean(),lo=lo,hi=hi))
 for k,refs in [('A',['simple','Dauto','S','D','P','fixed','R','rw','gru','ehr','bank','k2','k13','half','shuffle']),
                ('both',['simple','A','R','P']),('shared',['A','simple','P']),('bank',['no_history_fit','k2','k13']),('anchor_A',['anchor_simple','anchor_P','anchor_R'])]:
    for ref in refs:
        ds={r:v[ref]-v[k] for r,v in track.items()}
        for r,d in ds.items():compare(r,ref,k,d)
        compare('interaction',ref,k,ds['stable']-ds['independent'])
        compare('four-regime mean',ref,k,np.mean([v for r,v in ds.items() if r!='clean'],0))
 save('simulation',out);save('sim_seed',singles);save('sim_effect',dif)
if __name__=='__main__':
 keys=select()
 pack(keys);sim(keys)
