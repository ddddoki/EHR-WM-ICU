"""Cell-stratified estimates. A whole synthetic patient is the unit of pairing."""
import csv,sys
from pathlib import Path
import numpy as np
from scenarios import DESIGN
I=Path(sys.argv[1]);D=Path(sys.argv[2]);D.mkdir(exist_ok=True)
seeds=(1203,1204,1205)
files=[np.load(I/f'pred{s}.npz') for s in seeds]
truth=files[0]['test_truth'].astype(float)
for f in files[1:]:
    for k in ('truth','population','oracle'): assert np.array_equal(f['test_'+k],files[0]['test_'+k])
N=truth.shape[1];assert truth.shape==(16,2048,3,8)
choices=np.arange(16)
groups={'all':choices}
for i,(nm,opts) in enumerate([('k',[0,4]),('time',['old','recent']),('sd',[.2,.6]),('cv',[.15,.35])]):
    for opt in opts:groups[nm+str(opt)]=np.array([j for j,x in enumerate(DESIGN) if x[i]==opt])
for j in choices: groups['cell'+str(j)]=[j]
def diff(u):return u[:,:,[0,0,1]]-u[:,:,[1,2,2]]
target=diff(truth)
def save(name,records):
    with (D/(name+'.csv')).open('w',newline='') as fo:
        w=csv.DictWriter(fo,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
def ci(d):
    e=1.96*np.sqrt(d.var(axis=1,ddof=1).sum()/N)/len(d)
    m=d.mean()
    return dict(delta=m,lo=m-e,hi=m+e)
def rm(a):return np.mean(np.square(a))**.5
scores=[];comp=[];mom=[];specific=[]
kinds=['population','oracle','gru','single','uniform','replay','aligned','replay_anchor','replay_fixed','replay_equal','replay_shuffle','replay_prior','aligned_fixed','aligned_original','aligned_equal','aligned_shuffle','aligned_prior']
def load(name):return np.stack([f['test_'+name] for f in files]).astype(float)
for m in ['aligned','replay']:
    a=load(m+'_w')
    ps=load(m+'_path')
    assert np.min(a)>=0 and abs(a.sum(3)-1).max()<1e-5
    assert abs((a[...,None,None]*ps).sum(3)-load(m)).max()<1e-5
    cd=ps[:,:,:,:,[0,0,1]]-ps[:,:,:,:,[1,2,2]]
    w=a[...,None,None]
    bd=(w*(cd-(w*cd).sum(3,keepdims=True))**2).sum(3)
    for name,ix in groups.items():
        mom.append(dict(model=m,group=name,**{f'w{i}':a[:,:, :,i][:,ix].mean() for i in range(4)},
                        mean_sd=np.sqrt(bd[:,ix]).mean(),median_sd=np.median(np.sqrt(bd[:,ix])),
                        alpha_tv_equal=np.abs(a[:,ix]-.25).sum(3).mean()/2))
    del cd,ps,w
arr={m:load(m) for m in kinds}
for s in [0,1,2,3]:
    seed='ensemble' if s==3 else seeds[s]
    E={}
    for m in kinds:
        y=arr[m].mean(0) if s==3 else arr[m][s]
        e=np.abs(diff(y)-target);t=np.abs(y-truth)
        E[m]=e.mean((2,3))
        for name,ix in groups.items():
            if s!=3 and name.startswith('cell'):continue
            scores.append(dict(seed=seed,model=m,group=name,contrast_mae=E[m][ix].mean(),contrast_rmse=rm(e[ix]),contrast_nrmse=rm(e[ix])/rm(target[ix]),trajectory_mae=t[ix].mean(),trajectory_rmse=rm(t[ix]),trajectory_nrmse=rm(t[ix])/rm(truth[ix])))
        if s==3:
            for pair in range(3):
                for j in range(8):
                    specific.append(dict(model=m,pair=['hold-taper','hold-stop','taper-stop'][pair],minutes=30*(j+1),mae=e[:,:,pair,j].mean(),rmse=rm(e[:,:,pair,j]),target_abs=np.mean(abs(target[:,:,pair,j]))))
    for m,refs in [('aligned',[r for r in kinds if r!='aligned']),('replay_anchor',['replay','replay_fixed','replay_prior']),('replay',['uniform','replay_equal','replay_shuffle','gru','single','population'])]:
        for r in refs:
            for name,ix in groups.items():
                if s!=3 and name.startswith('cell'):continue
                comp.append(dict(seed=seed,model=m,ref=r,group=name,**ci(E[m][ix]-E[r][ix])))
save('metrics',scores);save('paired',comp);save('moments',mom);save('by_plan',specific)
save('design',[dict(cell='cell'+str(i),k=c[0],pulse=c[1],sd=c[2],gain_cv=c[3],N=N) for i,c in enumerate(DESIGN)])
for r in scores:
    if r['group']=='all' and r['seed']=='ensemble':
        print(r['model'],round(r['contrast_mae'],7),round(r['contrast_nrmse'],6),round(r['trajectory_mae'],7))
for r in comp:
    if r['seed']=='ensemble' and r['model']=='aligned' and r['ref']=='replay' and not r['group'].startswith('cell'):
        print(r['group'],*[round(r[k],7) for k in ['delta','lo','hi']])
