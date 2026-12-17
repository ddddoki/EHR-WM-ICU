"""Clinical patient-paired factual errors and action spread. Export aggregates only."""
from pathlib import Path
import os,sys,argparse,csv,json
import numpy as np
os.umask(0o077)
p=argparse.ArgumentParser()
for k in ('private','frozen','output'):p.add_argument('--'+k,type=Path,required=True)
p.add_argument('--nseed',type=int,default=3)
args=p.parse_args()
seeds=[1203,1204,1205][:args.nseed]
H=args.private
O=args.output
O.mkdir(exist_ok=True,parents=True)
F=args.frozen
S=dict(np.load(F/'sample.npz'))
P=S['p'];Y=S['y'].astype(float)
with np.load(H/'events.npz') as src:
    reserved=src['part']==2
    np.testing.assert_array_equal(P,src['pid'][reserved])
    np.testing.assert_array_equal(Y,src['y'][reserved])
    xx=src['x'][reserved]
    dose0=xx[:,-1,1]
    map_history_sd=xx[:,-12:,0].std(1)
    future_dose_delta=np.abs(src['a'][reserved,:,0]-dose0[:,None]).mean(1)
old=[dict(np.load(F/f'seed{z}.npz')) for z in seeds]
new=[dict(np.load(H/f'paths{z}.npz')) for z in seeds]
for z in new[1:]:
    np.testing.assert_array_equal(z['valid'],new[0]['valid'])
def get(pool,k):return np.stack([z[k] for z in pool]).astype(float)
def auc_error(mu):
    a=np.concatenate([mu.mean(0,keepdims=True),mu],0)
    resid=np.abs(a[:,:,3:]-Y[None,:,3:])*15
    return np.nansum(resid,axis=2)/np.maximum(np.isfinite(resid).sum(2),1)
def measured(e):
    mask=np.isfinite(Y[:,3:])
    return (mask*e[:,3:]).sum(1)/np.maximum(1,mask.sum(1))
def write(file,rows):
    with (O/file).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
pred={k:get(old,k) for k in ['base','gru','ehr']}
pred['cached_base']=get(new,'base')
probes={}
def assess(name,paths,w,prior,c,gate=None):
    # c = hold minus stop, four paths across all horizons.
    for t in (w,prior):np.testing.assert_allclose(t.sum(2),1,atol=1e-5)
    mu=(paths*w[:,:,:,None]).sum(2)
    pre=(paths*prior[:,:,:,None]).sum(2)
    pred[name]=mu
    if name!='original':
        # Exact old patient point forecast plus only the learned change in the NE response.
        pred[name+'_reanchored']=pred['base']+(mu-pred['cached_base'])
    pred[name+'_prior']=pre
    pred[name+'_uniform']=paths.mean(2)
    # Shuffle full weight vectors between neighboring *different* patients for a sensitivity check.
    # Avoid using the permutation as a clinical prediction model; no labels are involved.
    order=np.argsort(P,kind='stable')
    shift=np.unique(P,return_counts=True)[1].max()
    dest=np.empty_like(order);dest[order]=np.roll(order,shift)
    assert (P!=P[dest]).all()
    pred[name+'_permuted']=(paths*w[:,dest,:,None]).sum(2)
    lo=np.min(paths,axis=2).mean(0)
    hi=np.max(paths,axis=2).mean(0)
    pred[name+'_oracle']=np.clip(np.nan_to_num(Y),lo,hi)[None].repeat(len(seeds),axis=0)
    def sv(v):
        vv=(v*w[:,:,:,None]).sum(2)
        return ((((v-vv[:,:,None,:])**2*w[:,:,:,None]).sum(2)).mean(0))**.5*15
    path=sv(paths)
    contrast=sv(c)
    c_avg=(c*w[:,:,:,None]).sum(2).mean(0)*15
    probes[name]=dict(
        span=measured(hi-lo)*15,
        fact_sd=measured(path),
        action_sd_half=contrast[:,0],action_sd2=contrast[:,3],action_sd4=contrast[:,-1],
        action_abs4=np.abs(c_avg[:,-1]),action_signed4=c_avg[:,-1],
        weight_tv=np.abs(w-prior).sum(2).mean(0)*.5,
        replay_shift=measured(np.abs(pre.mean(0)-mu.mean(0)))*15,
        effective_paths=np.exp(-(w*np.log(w.clip(1e-20))).sum(2)).mean(0),
        lag_gate=gate.mean((0,2)) if gate is not None else np.full(len(P),np.nan))
assess('original',get(old,'path_fact'),get(old,'original'),get(old,'prior'),get(old,'path_maintain')-get(old,'path_stop'))
for v,seed in zip(new,seeds):
    if (H/f'stress{seed}.npz').exists():
        v.update(dict(np.load(H/f'stress{seed}.npz')))
for name in ['off','supervised','clock','both']+(['hard'] if 'hard_mu' in new[0] else []):
    assess(name,*(get(new,name+'_'+k) for k in ('mu','w','prior','contrast')),get(new,name+'_gates')[:,:,1,1:])
errors={k:auc_error(v) for k,v in pred.items()}
if len(seeds)==3:
    pred0=errors['original'][0][S['sel']]
    assert np.isfinite(pred0).all()
ok=S['sel']
valid=new[0]['valid']>0
groups=dict(all=ok,evidence=valid,pre_ne=S['dose']>0,
            comparability=(S['dose']>0)&(S['idx']>=0),increased=S['typ']==0,reduced=S['typ']==1,stopped=S['typ']==2)
# An additional, pre-outcome split at 0.05 mcg/kg/min in the past two hours only.
z=xx[:,-4:]
bin_end=np.arange(1,5)[None]*30
action_min=bin_end-np.clip(z[:,:,4]*1440,0,30)
obs_min=bin_end-np.clip(z[:,:,6]*1440,0,30)
obs_ok=(z[:,:,5]>0)&(z[:,:,7]>0)&(z[:,:,6]*1440<30-1e-3)
post=((obs_min[:,:,None]>action_min[:,None,:]+1e-3)&obs_ok[:,:,None]).any(1)
amp=np.max(np.where(post,np.abs(np.diff(xx[:,-5:,1],axis=1)),0),axis=1)
large=valid&(amp>=.5-1e-6)
small=valid&(amp>1e-5)&~large
groups.update(large_history=large,small_history=small,other_history=~large,unconfirmed_history=~(large|small))
groups['action_evidence']=large|small
mae=[];pairs=[];diagnostics=[];risk=[]
for j,(group,mask) in enumerate(groups.items()):
    sel=mask&ok
    ids,inv,n=np.unique(P[sel],return_inverse=True,return_counts=True)
    if len(ids)<20:continue
    npt=len(ids)
    meta=dict(group=group,patients=npt,origins=int(sel.sum()))
    def aggregate(v):return np.bincount(inv,weights=v[sel])/n
    per={k:np.stack([aggregate(v) for v in arr]) for k,arr in errors.items()}
    for arm,e in per.items():
        mae.append(dict(**meta,arm=arm,mae=e[0].mean(),**{'s'+str(z):(u.mean() if not arm.endswith('_oracle') else '') for z,u in zip(seeds,e[1:])}))
    if group=='all' and len(seeds)==3:
        assert npt==1707 and sel.sum()==22789
        np.testing.assert_allclose(per['original'][0].mean(),8.061802,atol=1e-5)
    for arm,measure in probes.items():
        diagnostics.append(dict(**meta,arm=arm,**{k:(aggregate(v).mean() if np.isfinite(v).all() else '') for k,v in measure.items()}))
    rng=np.random.default_rng(180812+j)
    boot=rng.multinomial(npt,np.full(npt,1/npt),size=5000 if len(seeds)==3 else 300).astype(float)/npt
    diffs=[]
    for arm in probes:
        if arm!='original':
            for ref in ('original','base'):
                diffs.append((arm+'_reanchored',ref,per[arm+'_reanchored'][0]-per[ref][0]))
        for ref in [arm+'_prior',arm+'_uniform',arm+'_permuted',arm+'_oracle','original','ehr','gru','base','cached_base','off','supervised','clock']:
            if ref==arm:continue
            if arm not in ['original','both'] and ref not in [arm+'_prior',arm+'_uniform','original','off']:continue
            diffs.append((arm,ref,per[arm][0]-per[ref][0]))
    ci=np.quantile(boot@np.stack([a[-1] for a in diffs]).T,[.025,.975],axis=0)
    for k,(arm,ref,d) in enumerate(diffs):
        pairs.append(dict(**meta,arm=arm,ref=ref,delta=d.mean(),low=ci[0,k],high=ci[1,k]))
    if group not in ['all','action_evidence','pre_ne']:continue
    # Patient-level retrospective selection. No outcome labels select the retained patients.
    # Per-patient expected 2-4h spread over all five horizons is available without follow-up masks.
    for arm,measure in probes.items():
        z=new if arm!='original' else old
        mu=get(z,arm+'_mu' if arm!='original' else 'path_fact')
        w=get(z,arm+'_w' if arm!='original' else 'original')
        spread=(((mu-pred[arm][:,:,None])**2*w[:,:,:,None]).sum(2).mean(0)**.5)[:,3:].mean(1)
        for scorer,score in [('path_sd',spread),('seed_sd',pred[arm].std(0)[:,3:].mean(1)),('action_sd4',measure['action_sd4']),
                             ('past_map_std',map_history_sd),('abs_dose_change',future_dose_delta),('initial_dose',dose0)]:
            if scorer=='seed_sd' and len(seeds)==1:continue
            if scorer=='action_sd4' and group!='pre_ne':continue
            value=aggregate(score)
            e=per[arm][0]
            # Inject randomness only to break ties. Shared deterministic stream for equal patient counts.
            tie=np.random.default_rng(27).random(npt)
            rank=np.lexsort((tie,value))
            keep=rank[:npt//2]
            r=e[keep].mean()
            # Conditional intervals retain the empirical threshold. Scoring is retrospective.
            w=boot[:,keep]
            ratio=w@e[keep]/np.maximum(w.sum(1),1e-9)-boot@e
            low,high=np.quantile(ratio,[.025,.975])
            risk.append(dict(**meta,arm=arm,by=scorer,retained=npt//2,MAE=r,random_expected=e.mean(),change=r-e.mean(),low=low,high=high))
write('mae.csv',mae);write('paired.csv',pairs);write('diagnostics.csv',diagnostics);write('risk.csv',risk)
write('validation.csv',[dict(seed=z,arm=k,selected_epoch=row['epoch'],best=min(row['curve']),last=row['curve'][-1],
    **{k:v for k,v in d.items() if k!='arms'}) for z in seeds for d in [json.loads((H/f'train{z}.json').read_text())] for k,row in d['arms'].items()])
for r in mae:
    if r['group']=='all' and r['arm'] in ('base','cached_base','original','original_prior','off','supervised','clock','both','both_prior','both_uniform','gru','ehr'):
        print(r['arm'],r['mae'])
for r in diagnostics:
    if r['group']=='all':print(r['arm'],'span',r['span'],'TV',r['weight_tv'])
