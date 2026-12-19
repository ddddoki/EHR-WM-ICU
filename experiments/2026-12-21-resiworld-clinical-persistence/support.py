"""Observed action support and co-intervention audit. No new patient data exported."""
import os
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2')
from pathlib import Path
import csv
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
H=Path(__file__).resolve().parent;P=H/'private';O=H/'results'
def save(name,out):
 with (O/(name+'.csv')).open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
def wt(p):
 _,j,n=np.unique(p,return_counts=True,return_inverse=True);return 1/n[j]
def dataset(site):
 z=dict(np.load(P/f'{site}.npz')); c=np.load(P/f'link_{site}.npz')['co'];a=z['a']
 v=a[:,1,0];z['eligible']=z['mask']&(v>1e-5)
 b=a[:,2,0];direction=np.select([b<1e-5,b<v-1e-5,b>v+1e-5],[2,1,3],0)
 z.update(co=c,direction=direction,action=direction*2+(c[:,4]!=0))
 m=z['maps'];x=z['h'];pre=x[:,-1,0];cur=np.where(np.isfinite(m[:,1]),m[:,1],np.where(np.isfinite(m[:,0]),m[:,0],pre))
 z['X']=np.column_stack([x[:,:,0].std(1),pre,cur,cur-pre,np.nan_to_num(m[:,1]-m[:,0]),np.isfinite(m),np.nan_to_num(z['ticks']).max(1),np.log1p(a[:,:2,0]),a[:,:2,1],x[:,-1,1:3],c[:,1]])
 return z
def fit(z,tr,X):
 sc=StandardScaler().fit(z['X'][tr]); w=wt(z['pid'][tr])
 model=LogisticRegression(C=.1,max_iter=500).fit(sc.transform(z['X'][tr]),z['action'][tr],sample_weight=w/w.mean())
 pred=np.zeros((len(X),8))
 pred[:,model.classes_]=model.predict_proba(sc.transform(X))
 return pred
def delta(z,keep,ref,pred,bs=5000):
 pid=z['pid'][keep];g=np.unique(z['cluster'][keep],return_inverse=True)[1];w=wt(pid)
 va=np.bincount(g,weights=w*(ref-pred)[keep]);base=np.bincount(g,weights=w)
 rng=np.random.default_rng(3366);n=len(base)
 diffs=[]
 for j in range(0,bs,250):
    ix=rng.integers(n,size=(250,n))
    diffs.extend(va[ix].sum(1)/base[ix].sum(1))
 return np.r_[va.sum()/base.sum(),np.quantile(diffs,[.025,.975])]
def maes(z,fore):
 return np.nanmean(abs(fore[z['mask']]-z['y'][z['mask']]),1)*15
def err(z,fore):
 s=np.zeros(len(fore));s[z['mask']]=maes(z,fore);return s
def old(site,record='hold'):
 nm='mimic' if site=='reserved' else site
 d=dict(np.load(P/f'{nm}_{record}_old.npz'))
 return {k:v[d['part']==2] for k,v in d.items()}
def agg(z,k,v):
 return np.average(v[k],weights=wt(z['pid'][k])) if k.sum()>=10 else None
def subavg(z,base,ij,x):
 assert not np.any(ij&~base)
 w=np.zeros(len(base))
 w[base]=wt(z['pid'][base])
 return np.average(x[ij],weights=w[ij]) if ij.sum()>=10 else None
def run():
 d=dataset('dev')
 tr=np.flatnonzero(d['eligible']&(np.arange(len(d['pid']))<43433))
 oof=np.zeros((len(tr),8))
 for a,b in GroupKFold(n_splits=5).split(tr,groups=d['pid'][tr]):
    oof[b]=fit(d,tr[a],d['X'][tr[b]])
 cut=np.quantile(oof[:,0],.25)
 print('training events, threshold, Brier',len(tr),cut,((oof[:,0]-(d['action'][tr]==0))**2).mean())
 curves=[];over=[];perf=[];cal=[];plans=[]
 for site in ['reserved','eicu']:
    z=dataset(site);m=z['eligible'];c=z['co'];a=z['a'];v=a[:,1:2,0]
    r=old(site)
    np.testing.assert_array_equal(z['mask'],r['valid']&r['aligned']&np.isfinite(z['y']).any(1))
    np.testing.assert_array_equal(r['on'][m],v[m,0]>1e-5)
    E={k:err(z,r[k]) for k in ('rw','gru','ehr','level')}
    ps=fit(d,tr,z['X'])
    high=ps[:,0]>=cut
    np.savez(P/f'{site}_support.npz',high=high,probs=ps)
    print(site,'events/eligible',z['mask'].sum(),m.sum(), 'RW',agg(z,z['mask'],E['rw']))
    for k in range(4):
        q=(z['direction']==k)
        cal.append(dict(site=site,action=['hold','reduce','stop','increase'][k],
          predicted_NE=agg(z,m,ps[:,2*k:2*k+2].sum(1)),actual_NE=agg(z,m,q),predicted_joint=agg(z,m,ps[:,2*k]),observed_joint=agg(z,m,q&(c[:,4]==0))))
    for key,flt in [('all',np.ones_like(m)),('mono',c[:,0]==0),('combo',c[:,0]==1),('vasopressin',c[:,3]==1),('other_changed',c[:,4]!=0),('high',high),('low',~high)]:
        mask=m&flt;pid=z['pid'][mask]
        if len(np.unique(pid))<10:continue
        b=a[:,2:,1];same=np.isclose(b,a[:,1:2,1],atol=1e-5,rtol=1e-5)
        match=mask&same.all(1)
        over.append(dict(site=site,group=key,n=mask.sum(),patients=len(np.unique(pid)),hospitals=len(np.unique(z['cluster'][mask])) if site=='eicu' else '',
            changed30=(mask&(c[:,4]!=0)).sum(),changed180=(mask&(c[:,-1]!=0)).sum(),same_fraction_180=match.sum(),hidden_change=(match&(c[:,-1]>0)&(c[:,-1]<4)).sum(),unclear=(match&(c[:,-1]==4)).sum(),entry_mismatch=(mask&(c[:,2]>0)).sum()))
        for baseline in ('gru','ehr','level'):
            dif,lo,hi=delta(z,mask,E[baseline],E['rw'])
            perf.append(dict(site=site,group=key,n=mask.sum(),baseline=baseline,ref=agg(z,mask,E[baseline]),rw=agg(z,mask,E['rw']),gain=dif,lo=lo,hi=hi,cover=agg(z,mask,r['total50']),kept=subavg(z,mask,mask&r['total50'],E['rw']),rejected=subavg(z,mask,mask&~r['total50'],E['rw'])))
        if key!='all':continue
        for name,plan in [('hold',np.ones(6)),('taper',np.array([2,2,1,1,0,0])/3),('stop',np.zeros(6))]:
            for tolerance in ([0.,.10,.20] if name!='stop' else [0.]):
                ne=np.isclose(a[:,2:,0],v*plan,atol=1e-5+(plan>0)*tolerance*v,rtol=1e-5)
                for rule,test in [('NE',ne),('fraction',ne&same),('drug',ne&same&(c[:,4:]==0))]:
                    counts=np.logical_and.accumulate(test[m],1).sum(0)
                    plans.append(dict(site=site,plan=name,tolerance=tolerance,rule=rule,n=m.sum(),**{'m'+str(90+30*j):int(n) if n>=10 or n==0 else '<10' for j,n in enumerate(counts)}))
 save('bundle',over);save('bundle_forecast',perf);save('plan_support',plans);save('joint_calibration',cal)
if __name__=='__main__':run()
