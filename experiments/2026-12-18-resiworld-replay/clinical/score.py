"""Aggregate held-out clinical replay metrics. Export tables only."""
import argparse,csv,os
from pathlib import Path
import numpy as np
os.umask(0o077)
parser=argparse.ArgumentParser()
parser.add_argument('--private',type=Path,required=True)
parser.add_argument('--out',type=Path,required=True)
args=parser.parse_args()
args.out.mkdir(exist_ok=True,parents=True)
s=dict(np.load(args.private/'sample.npz'))
seeds=[1203,1204,1205]
inputs=[dict(np.load(args.private/f'seed{seed}.npz')) for seed in seeds]
def get(k):return np.stack([v[k] for v in inputs]).astype(float)
p=s['p']
y=s['y'].astype(float)
sel=s['sel'];idx=s['idx'];changed=idx>=0
fact=get('path_fact')
contrast=(get('path_maintain')-get('path_stop'))[:,:,:,-1]*15
modes=['original','event','event_hold','event_prior','evidence_only','strict_event','prior','uniform']
pred={k:get(k) for k in ['base','gru','ehr']}
diagnostics={}
for k in modes:
    a=get(k)
    np.testing.assert_allclose(a.sum(-1),1,atol=1e-6)
    pred[k]=(a[:,:,:,None]*fact).sum(2)
    d=(contrast*a).sum(-1)
    bdelta=((contrast-d[:,:,None])**2*a).sum(-1)
    diagnostics[k]=dict(tv=(np.abs(a-get('original')).sum(-1)/2).mean(0),
        entropy=-(a*np.log(a.clip(1e-30))).sum(-1).mean(0),
        effective_paths=np.exp(-(a*np.log(a.clip(1e-30))).sum(-1)).mean(0),
        between_sd4=np.sqrt((((fact[:,:,:,-1]-pred[k][:,:,-1,None])**2*a).sum(-1)*225).mean(0)),
        direct=a[:,:,0].mean(0),min10=a[:,:,1].mean(0),min45=a[:,:,2].mean(0),min90=a[:,:,3].mean(0),
        contrast_sd4=np.sqrt(bdelta.mean(0)),contrast_abs4=np.abs(d.mean(0)),
        contrast_change4=np.abs(d.mean(0)-(contrast*get('original')).sum(-1).mean(0)),
        forecast_change=np.abs(pred[k].mean(0)[:,3:]-pred['original'].mean(0)[:,3:]).mean(1)*15)
assert (pred['event'][:,~changed]==pred['original'][:,~changed]).all()
def err(v):
    q=np.concatenate((v.mean(0,keepdims=True),v),0)
    delta=np.abs(q[:,:,3:]-y[None,:,3:])*15
    return np.nansum(delta,axis=2)/np.maximum(1,np.isfinite(delta).sum(2))
errors={k:err(v) for k,v in pred.items()}
arms=['original','event','event_hold','event_prior','evidence_only','prior','uniform','base','gru','ehr']
groups={'all':sel,'eligible':changed,'moved':changed&(idx<44),'same_window':idx==44,
        'quiet':s['quiet'],'quiet_eligible':changed&s['quiet'],'fallback':~changed,
        'observed2plus':changed&(s['nobs']>=2),'observed4_strict':s['strict']>=0,
        'increased':s['typ']==0,'reduced':s['typ']==1,'stopped':s['typ']==2}
for name,t in enumerate(('increased','reduced','stopped')):
    groups['eligible_'+t]=changed&(s['typ']==name)
scores=[];compares=[];details=[]
def aggregate(x):return np.bincount(inv,weights=x[ok])/n
def ci(x):
    r=boot@x
    return [float(x.mean()),*np.quantile(r,[.025,.975])]
for i,(group,mask) in enumerate(groups.items()):
    ok=sel&mask
    ids,inv,n=np.unique(p[ok],return_inverse=True,return_counts=True)
    if len(ids)<10:
        print('group suppressed',group)
        continue
    rows=dict(group=group,patients=len(ids),origins=int(ok.sum()))
    rng=np.random.default_rng(121800+i)
    boot=rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),size=5000).astype(float)/len(ids)
    tag='strict_event' if group=='observed4_strict' else 'event'
    keys=['original',tag,'prior','uniform','base','gru','ehr'] if tag=='strict_event' else arms
    full={k:np.stack([aggregate(e) for e in errors[k]]) for k in keys}
    for k in keys:
        x=full[k]
        scores.append(dict(**rows,arm=k,mae=x[0].mean(),**{f'seed{u}':q.mean() for u,q in zip(seeds,x[1:])}))
        if k!=tag:
            diff=full[tag]-x
            d,lo,hi=ci(diff[0])
            compares.append(dict(**rows,arm=tag,reference=k,delta=d,lo=lo,hi=hi,
                    **{f'seed{u}':q.mean() for u,q in zip(seeds,diff[1:])}))
    if group=='all':
        for k,t in [('original',8.06180216),('base',8.06665656),('gru',8.09839547),('ehr',8.16382096)]:
            print(k,full[k][0].mean())
            assert abs(full[k][0].mean()-t)<2.e-5
    for k in keys:
        if k not in modes:continue
        allstats={col:aggregate(val).mean() for col,val in diagnostics[k].items() if not col.startswith('contrast')}
        pos=ok&(s['dose']>1e-5)
        pids,iv,cnt=np.unique(p[pos],return_inverse=True,return_counts=True)
        count=len(pids)
        if count>=10:
            cstats={col:(np.bincount(iv,weights=val[pos])/cnt).mean() for col,val in diagnostics[k].items() if col.startswith('contrast')}
            cstats.update(on_patients=count,on_origins=int(pos.sum()))
        else:
            cstats={}
        details.append(dict(**rows,arm=k,**allstats,**cstats))
    print(group,rows,ci(full[tag][0]-full['original'][0]))
def write(file,rows):
    with open(args.out/file,'w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(c for r in rows for c in r)))
        w.writeheader()
        for r in rows:w.writerow({k:(f'{v:.10f}' if isinstance(v,(float,np.floating)) else v) for k,v in r.items()})
write('mae.csv',scores)
write('paired.csv',compares)
write('weights.csv',details)
print('complete')
