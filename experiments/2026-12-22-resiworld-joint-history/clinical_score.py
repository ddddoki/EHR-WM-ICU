"""Audit against the archived ensemble. Aggregate only across patients and hospitals."""
from pathlib import Path
import csv,sys,os
os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'resiworld_persistence_p0_20261221'))
from score import getpack,old,dataset,wt
O=H/'results';P=H/'private'
from sim_score import save
def test(z,sub,base,errors,tests):
    ids=np.unique(z['cluster'][sub],return_inverse=True)[1]
    w=np.zeros(len(base));w[base]=wt(z['pid'][base])
    w=w[sub]
    means={k:np.average(v[sub],weights=w) for k,v in errors.items()}
    mat=np.stack([np.bincount(ids,weights=w*(errors[r][sub]-errors[k][sub])) for k,r in tests],1)
    den=np.bincount(ids,weights=w);n=len(den)
    rng=np.random.default_rng(3366);boot=[]
    for _ in range(10):
        b=rng.multinomial(n,np.full(n,1/n),size=500).astype(float)
        boot.append((b@mat)/(b@den)[:,None])
    lo,hi=np.quantile(np.vstack(boot),[.025,.975],axis=0)
    return means,[dict(model=k,ref=r,gain=means[r]-means[k],lo=l,hi=h) for (k,r),l,h in zip(tests,lo,hi)]
def main():
    rows=[];diff=[];seeds=[];impact=[]
    source=[dict(np.load(P/f'out_{s}.npz')) for s in (1203,1204,1205)]
    for site,part in [('reserved',slice(0,8956)),('eicu',slice(8956,None))]:
        z=dataset(site);m=z['mask'];prev=old(site);rr=old(site,'record')
        assert m.sum()==len(source[0]['rw'][part])
        Q={k:np.mean([r[k][part] for r in source],0) for k in source[0]}
        assert np.max(abs(prev['rw'][m]*15-Q['rw']))<.001
        assert np.max(abs(rr['rw'][m]*15-Q['record']))<.001
        target=z['y'][m]*15
        def loss(a):
            e=np.zeros(len(m));e[m]=np.nanmean(abs(a-target),1)
            assert np.isfinite(e).all()
            return e
        e=z['eligible'];co=z['co'][:,0]>0;hot=prev['total50']
        cover=(np.isclose(z['a'][:,2:,1],z['a'][:,1:2,1],rtol=1.e-5,atol=1.e-5)).all(1)
        hidden=e&co&cover&(z['co'][:,-1]>0)&(z['co'][:,-1]<4)
        same=e&co&cover&(z['co'][:,-1]==0)
        for seed,a in enumerate(source,1203):
            for k in ('rw','C','D','H','J','ridge','ridge_resid'):
                seeds.append(dict(site=site,seed=seed,model=k,mae=np.average(loss(a[k][part])[m],weights=wt(z['pid'][m]))))
        hold={k:loss(Q[k]) for k in ('rw','C','D','H','J','analytic','analytic1','ridge','basic_ridge','basic_ridge_resid','ridge_resid')}
        for k in ('gru','ehr','level'):hold[k]=loss(prev[k][m]*15)
        ctrl=getpack(site,'hold',False)
        for k in ('S','D','simple','A'):hold['prev_'+k]=loss(ctrl[k][m]*15)
        recorded={k:loss(rr[k][m]*15) for k in ['gru','ehr','level','rw']}
        # Diagnostic decomposition under the recorded input, with unchanged clinical cases.
        recorded['H']=loss(Q['H']+Q['contrast'])
        recorded['H_orig_delta']=loss(Q['H']+Q['record']-Q['rw'])
        recorded['H_held']=hold['H']
        recorded['C_orig_delta']=loss(Q['C']+Q['record']-Q['rw'])
        recorded['J']=loss(Q['J']+Q['contrast']+Q['joint_shift'])
        recorded['NEonly']=loss(Q['J']+Q['contrast'])
        recorded['one']=loss(Q['J']+Q['contrast1']+Q['joint_shift'])
        recorded['held']=hold['J']
        recorded['orig_delta']=loss(Q['J']+Q['record']-Q['rw'])
        for task,err in [('hold',hold),('record',recorded)]:
            if task=='hold':
                groups={'all':m,'on':e,'mono':e&~co,'combo':e&co,'hidden':hidden,'unchanged':same,
                        'retained':m&hot,'rejected':m&~hot,'vaso':e&(z['co'][:,3]>0)}
                tests=[(k,r) for k in ['J','H','D','C'] for r in err if k!=r]
            else:
                groups={'all':m,'on':e,'combo':e&co,'hidden':hidden,'unchanged':same,'coverage_changed':e&~cover}
                tests=[('J',r) for r in err if r!='J']+[('NEonly','held'),('NEonly','orig_delta')]+[('H',r) for r in ('rw','H_orig_delta','H_held','C_orig_delta','gru','ehr','level')]+[('H_orig_delta',r) for r in ['rw','gru','ehr','C_orig_delta','level']]
            for name,sub in groups.items():
                b=m if name in ('retained','rejected') else sub
                row=dict(site=site,task=task,group=name,events=sub.sum(),patients=len(np.unique(z['pid'][sub])))
                means,ef=test(z,sub,b,err,tests)
                for k,v in means.items():rows.append(dict(**row,model=k,mae=v))
                for q in ef:diff.append(dict(**row,**q))
                if task=='record':
                    ix=sub[m];a=np.abs(Q['joint_shift'][ix]).mean(1)
                    impact.append(dict(**row,shift=np.average(a,weights=wt(z['pid'][sub]))))
                if name in ['all','combo']:print(site,task,name,{k:round(float(v),5) for k,v in means.items()},flush=True)
    save('clinical_mae',rows);save('clinical_gain',diff);save('clinical_seeds',seeds);save('drug_shift',impact)
if __name__=='__main__':main()
