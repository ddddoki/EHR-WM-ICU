"""Compare paired forecasts. All inference-time ablations share the same patient states."""
from pathlib import Path
import csv,sys,os,json
import numpy as np
from scenarios import DESIGN
H=Path(__file__).resolve().parent
OLD=Path(os.environ.get('PREVIOUS_RUN',H.parent/'resiworld_replay_20261218'))/'outputs'
OUT=H/'outputs'
D=H/'sim';D.mkdir(exist_ok=True)
SEEDS=(1203,1204,1205)
LEGACY=('population','oracle','single','uniform','gru','replay','aligned')
NEW=('base','spec','time','joint','static')
GROUPS={'all':np.arange(16)}
for k,levels in enumerate([('linear','feedback'),('old','recent'),('quiet','noisy'),('lowcv','highcv')]):
    for key,v in zip(levels,sorted(set(row[k] for row in DESIGN))):
        GROUPS[key]=np.array([i for i,c in enumerate(DESIGN) if c[k]==v])
def contrast(x):return x[...,[0,0,1],:]-x[...,[1,2,2],:]
def save(name,rows):
    with (D/(name+'.csv')).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
def ci(d):
    v=1.96*np.sqrt(d.var(axis=1,ddof=1).sum()/d.shape[1])/len(d)
    return dict(delta=d.mean(),lo=d.mean()-v,hi=d.mean()+v)
def evaluate():
    pred={};new=[np.load(OUT/f'pred{s}.npz') for s in SEEDS]
    old=[np.load(OLD/f'pred{s}.npz') for s in SEEDS]
    z=np.load(OLD/'priors.npz')
    truth=new[0]['test_truth'].astype(float)
    for f in new+old:assert np.array_equal(truth,f['test_truth'])
    assert truth.shape==(16,2048,3,8)
    goal=contrast(truth)
    def load(m,key=''):
        return np.stack([f['test_'+m+key] for f in (old if m in LEGACY else new)]).astype(float)
    details=[]; spread=[];curves=[];sv=[];kernel=[];epoch=[]
    for s in SEEDS:
        fp=json.loads((OUT/f'fit{s}.json').read_text())
        for name,info in fp['models'].items():
            epoch.append(dict(model=name,seed=s,selected=info['epoch'],mse=min(info['validation']),params=fp['params'],device=fp['device']))
    for m in LEGACY+NEW:
        pred[m]=load(m)
        if m not in ('replay','aligned')+NEW:continue
        a=load(m,'_w');ps=load(m,'_path')
        p=load(m,'_prior_w') if m in NEW else np.stack([z[f'{m}{s}'] for s in SEEDS]).astype(float)
        def mix(w):return (w[...,None,None]*ps).sum(3)
        np.testing.assert_allclose(pred[m],mix(a),atol=1e-5)
        pred[m+'_prior']=mix(p)
        pred[m+'_equal']=ps.mean(3)
        pred[m+'_shuffle']=mix(np.roll(a,1,axis=2))
        # Swap likelihood updates only, preserving each patient's prior. Match
        # observation timing and noise but not latent feedback or gain heterogeneity.
        logit=np.log(a.clip(1e-25))-np.log(p.clip(1e-25))
        rolled=np.empty_like(logit)
        for timing in ('old','recent'):
            for sd in (.2,.6):
                ix=[i for i,q in enumerate(DESIGN) if q[1]==timing and q[2]==sd]
                rolled[:,ix]=np.roll(np.roll(logit[:,ix],1,axis=1),5,axis=2)
        def softmax(l):
            v=np.exp(l-l.max(-1,keepdims=True));return v/v.sum(-1,keepdims=True)
        # A separate exchange within each full cell preserves the true feedback class.
        pred[m+'_wrong_ll_cell']=mix(softmax(np.log(p.clip(1e-25))+np.roll(logit,1,axis=2)))
        pred[m+'_wrong_ll']=mix(softmax(np.log(p.clip(1e-25))+rolled))
        d=contrast(ps)
        r=np.ptp(d,axis=3)
        sd=np.sqrt((a[...,None,None]*(d-contrast(pred[m])[:,:,:,None])**2).sum(3))
        tv=.5*np.abs(a-p).sum(3)
        flip=np.abs(contrast(pred[m])-contrast(pred[m+'_prior']))
        for group,ix in GROUPS.items():
            spread.append(dict(model=m,group=group,mean_range=r[:,ix].mean(),median_range=np.median(r[:,ix]),
                weighted_sd=sd[:,ix].mean(),TV=tv[:,ix].mean(),change=flip[:,ix].mean(),
                effective_paths=(1/(a[:,ix]**2).sum(3)).mean(),**{f'mean_w{i}':a[:,ix,:,i].mean() for i in range(4)}))
        for j,pair in enumerate(['hold-taper','hold-stop','taper-stop']):
            for i in range(8):
                curves.append(dict(model=m,pair=pair,minute=30*(i+1),truth=goal[:,:,j,i].mean(),mae=np.abs(contrast(pred[m].mean(0))[:,:,j,i]-goal[:,:,j,i]).mean(),span=r[:,:,:,j,i].mean(),**{f'path{k}':d[:,:,:,k,j,i].mean() for k in range(4)}))
        if m in NEW:
            kern=load(m,'_kernel')
            for j in range(8):
                kernel.append(dict(model=m,minute=(j+1)*30,**{f'path{k}':kern[:,:,:,k,j].mean() for k in range(4)}))
            del kern
        del ps,d,r,sd
    for s in (3,0,1,2):
        E={};seed=SEEDS[s] if s<3 else 'ensemble'
        for m,u in pred.items():
            f=u.mean(0) if s==3 else u[s]
            e=np.abs(contrast(f)-goal)
            E[m]=e.mean((2,3))
            for group,ix in GROUPS.items():
                details.append(dict(model=m,group=group,seed=seed,contrast_mae=E[m][ix].mean(),trajectory_mae=np.abs(f[ix]-truth[ix]).mean(),
                                    contrast_rmse=np.sqrt((e[ix]**2).mean())))
        for m in ('joint','spec','time','base','replay','aligned','static'):
            refs=[m+e for e in ('_prior','_equal','_shuffle','_wrong_ll_cell','_wrong_ll')]+list(LEGACY+NEW)
            for ref in refs:
                if ref==m:continue
                for group,ix in GROUPS.items():
                    sv.append(dict(model=m,ref=ref,seed=seed,group=group,**ci(E[m][ix]-E[ref][ix])))
        for group,ix in GROUPS.items():
            for m,diff in [('spec_effect',(E['spec']-E['base']+E['joint']-E['time'])/2),
                         ('time_effect',(E['time']-E['base']+E['joint']-E['spec'])/2),
                         ('interaction',E['joint']-E['time']-E['spec']+E['base']),
                         ('update_increment',(E['joint']-E['joint_prior'])-(E['base']-E['base_prior']))]:
                sv.append(dict(model=m,ref='factorial',seed=seed,group=group,**ci(diff[ix])))
    for name,rows in [('metrics',details),('paired',sv),('spread',spread),('curves',curves),('kernel',kernel),('selected',epoch)]:save(name,rows)
    for row in details:
        if row['group']=='all' and row['seed']=='ensemble' and ('_' not in row['model'] or row['model'].startswith('joint')):
            print(row['model'],round(row['contrast_mae'],7),round(row['trajectory_mae'],7))
    for row in spread:
        if row['group']=='all':print(row['model'],*[round(row[k],6) for k in ('mean_range','weighted_sd','TV','effective_paths')])
if __name__=='__main__':evaluate()
