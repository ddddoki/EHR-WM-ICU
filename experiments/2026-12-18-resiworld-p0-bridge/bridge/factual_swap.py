"""Post hoc transplant of the analytical dose term. Keep frozen history, patient forecast and replay scores."""
import sys
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'clinical'))
from clinical import load_events,load_origin,origin_panels,schedules,infer,save,SEEDS
import numpy as np, json
root=D.parents[1]
folder=root/'resiworld_evidence_20261218'
prev=root/'resiworld_paths_20261218/clinical/private'
sys.path.insert(0,str(folder))
from evidence import kernel
ix,x,recorded,y,p,ll,obs=load_events(prev,folder/'private')
info,raw,_=load_origin(root/'resiworld_p0_feedback_20261216/pred_reserved.npz',p,x,recorded,y)
panels,_,_,_=origin_panels(root,p,y,obs,info,raw)
plans=schedules(x,recorded,info[:,1])
pred=infer(folder,prev,ix,x,ll,plans,{})
g=json.loads((folder/'evidence_summary.json').read_text())['log_dose_gain']
pr,post=[np.mean([np.load(folder/'private'/f'pred{i}.npz')['full_'+k][ix].astype(float) for i in SEEDS],0) for k in ['prior','w']]
ref=kernel(np.arange(1,9)*30)*g
rows=[]
for arm in ['new','recorded']:
    u0=x[:,-1,1:2].clip(0,15)
    du=np.diff(np.log1p(plans[arm][:,:,0].clip(0,15).astype(float)),prepend=np.log1p(u0.astype(float)),axis=1)
    A=np.zeros((len(p),8,4))
    for i in range(8):A[:,i:]+=du[:,i,None,None]*ref[None,:8-i]
    # Preserve the clinical forecast for other pressors on the recorded plan by using an NE-only difference.
    other=pred['prior_recorded']-pred['prior_recorded_ne'] if arm=='recorded' else 0.
    anchor=(pred['prior_hold']+other).mean(0)
    baseline=pred['prior_'+arm].mean(0)
    clinical=pred['full_'+arm].mean(0)-baseline
    analytic=((post-pr)[:,None]*A).sum(2)
    core=(pr[:,None]*A).sum(2)+anchor
    for key in ['verified_early_before_next','early','late','verified_late_before_next']:
        mask=panels[key];m=mask.any(1)
        _,ids,num=np.unique(p[m],return_inverse=True,return_counts=True)
        def patient(a):return np.bincount(ids,weights=np.where(mask,a,0)[m].sum(1)/mask[m].sum(1))/num
        def err(a):return patient(abs(a-y))
        def ci(d):
            rng=np.random.default_rng(21812)
            v=np.concatenate([rng.choice(d,(250,len(d))).mean(1) for _ in range(20)])
            return d.mean(),*np.percentile(v,[2.5,97.5])
        for mode,level in [('learned',baseline),('kernel',core)]:
            for name,move in [('learned',clinical),('kernel',analytic)]:
                old=err(level);new=err(level+move)
                dl,l,h=ci(new-old);db,bl,bh=ci(new-err(baseline+clinical))
                rows.append(dict(plan=arm,window=key,patients=len(num),origins=m.sum(),prior_mean=mode,shift_map=name,
                    mae_before=old.mean(),mae_after=new.mean(),move=patient(abs(move)).mean(),
                    replay_delta=dl,replay_lo=l,replay_hi=h,delta_vs_full=db,full_lo=bl,full_hi=bh))
                if key=='verified_early_before_next' or key=='late':print(arm,key,mode,name,new.mean(),dl,db,flush=True)
save(D/'factual_swap.csv',rows)
