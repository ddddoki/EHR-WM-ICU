"""Paired delay x action audit. Only aggregate outputs, no raw records.
Usage: python delay_action.py --base /path/to/controlled/project
"""
from pathlib import Path
import os, sys, argparse, json, csv, hashlib
for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[v]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
os.umask(0o077)
import numpy as np
import sklearn
from sklearn.linear_model import HuberRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
ap=argparse.ArgumentParser()
ap.add_argument('--base', type=Path, required=True)
args=ap.parse_args()
B=args.base
outdir=Path(__file__).resolve().parent
clock=B/'resiworld_clock_20261217'
limit=B/'resiworld_limit_20261217'
gain=B/'resiworld_gain_20261217'
orig=B/'resiworld_p0_feedback_20261216'
NBOOT=5000
SEED=20261217
rows=[]
def agg(pid,arr):
    ids,ix,num=np.unique(pid,return_inverse=True,return_counts=True)
    x=np.column_stack([np.bincount(ix,weights=v)/num for v in arr.T])
    return ids,x

def summ(label,kind,ids,z,total,other=0):
    mat=np.column_stack(list(z.values()))
    assert len(ids)>1 and len(mat)==len(ids) and np.isfinite(mat).all()
    n=len(ids)
    rng=np.random.default_rng(SEED)
    res=[]
    for j in range(0,NBOOT,250):
        w=rng.multinomial(n,np.full(n,1/n),size=250)
        res.append(w@mat/n)
    q=np.quantile(np.vstack(res),[.025,.975],axis=0)
    for nm,mid,a,b in zip(z,mat.mean(0),q[0],q[1]):
        rows.append(dict(panel=label,comparison=kind,patients=n,events_or_pairs=total,other_group_events=other,
                         metric=nm,estimate=mid,lo=a,hi=b))

def analyze(label,p,values,mask=None):
    if mask is None:mask=np.ones(len(p),bool)
    ids,x=agg(p[mask],np.column_stack(list(values.values()))[mask])
    summ(label,'patient_means',ids,dict(zip(values,x.T)),int(mask.sum()))

def within(label,p,values,mask1,mask0):
    assert not np.any(mask0&mask1)
    x=np.column_stack(list(values.values()))
    a,u=agg(p[mask1],x[mask1])
    b,v=agg(p[mask0],x[mask0])
    ii,j,k=np.intersect1d(a,b,return_indices=True)
    summ(label,'paired_subgroup_difference',ii,dict(zip(values,(u[j]-v[k]).T)),int(np.isin(p[mask1],ii).sum()),int(np.isin(p[mask0],ii).sum()))

def panel(s):
    m=np.load(gain/f'meta_{s}.npz')
    a=np.load(gain/'data.npz')
    fids=['0','1','2'] if s=='dev' else ['reserved']
    raw=[np.load(orig/f'pred_{i}.npz') for i in fids]
    def cat(k):
        return np.concatenate([v[k] for v in raw])
    v='' if s=='dev' else 'test_'
    p=m['p'];d=a[v+'du']
    assert np.array_equal(p,cat('p')) and np.array_equal(m['y'],cat('y'),equal_nan=True)
    take=m['stable'][:,:2].any(1)&(abs(d)>.03)&(cat('raw')[:,13]>0)
    j=np.flatnonzero(take); k=m['stable'][j,:2].argmax(1)
    t=np.load(limit/f'hidden_{s}.npz')
    assert np.array_equal(j,t['rows']) and np.allclose(t['visible'],m['b'][j],atol=1.e-4)
    assert len(j)==(11966 if s=='dev' else 6484)
    z=dict(idx=j,p=p[j],k=k,d=d[j].astype('d'),b=m['b'][j].astype('d'),y=m['y'][j,k].astype('d'),
           action=a[v+'base'][j,k].astype('d'),hold=a[v+'hold'][j,k].astype('d'),
           history=a[v+'g'][j].astype('d'),late=t['available']>0,by75=t['shift75']>0,
           offset=t['updated']-t['visible'],offset75=t['by75']-t['visible'],
           age=t['age'],oldage=cat('raw')[j,18].astype('d')*24,
           dose=cat('info')[j,1].astype('d'),feature_t=cat('hist')[j].astype('d'))
    assert np.isfinite(z['y']).all() and np.all(z['late']|~z['by75'])
    assert np.allclose(z['action'],cat('indexmu')[j,k]*15+75,atol=1e-4)
    assert np.allclose(z['hold'],cat('holdmu')[j,k]*15+75,atol=1e-4)
    return z

A,T=panel('dev'),panel('reserved')
# p values are split-local integer positions, not comparable IDs across partitions.
# The actual development/reserved subject-set audit runs in verify_partition.py.
p=T['p'];d=T['d'];y=T['y'];b=T['b'];delay=T['late'];j=T['idx'];k=T['k']
assert delay.sum()==1463 and len(np.unique(p))==1410
print('Setup verified',len(p),int(delay.sum()),flush=True)
q={name:np.load(limit/f'pred_{name}.npz') for name in ('history','dose','oracle','oracledose')}
def interaction(err):
    g=err[0]-err[1];h=err[2]-err[3]
    return dict(gain_visible=g,gain_complete=h,gain_drop=g-h,
        value_of_completion_no_action=err[0]-err[2],value_of_completion_action=err[1]-err[3])
metrics={}
for arm in ('ensemble','ridge','hgb','extra'):
    forecasts=[a[arm] for a in q.values()]
    for e,powr in [('mae',1),('mse',2)]:
        losses=[abs(v-y)**powr for v in forecasts]
        metrics.update({arm+'_'+e+'_'+label:val for label,val in interaction(losses).items()})
for z in q.values():assert np.allclose(z['ensemble'],np.mean([z[v] for v in ('ridge','hgb','extra')],axis=0))

# ResiWorld was never given the hidden records at test time. Measure direct changes under fixed weights.
models={'ResiWorld':(T['action'],T['hold'])}
new=np.load(clock/'scores.npz')
assert np.array_equal(np.load(clock/'audit.npz')['flag'][j]>0,delay)
assert np.allclose(np.load(clock/'clock.npz')['test_base'][j,k],T['action'])
for m,label in enumerate(['Off','Gate','State','Full']):
    models[label]=tuple(new[nm][:,m].mean(0)[j,k].astype('d') for nm in ('index','hold'))
for nm in ('GRU','EHR'):
    models[nm]=tuple((np.load(x)[nm][j,k]*15+75).astype('d') for x in (B/'resiworld_compensation_20261217'/'panel.npz',gain/'hold.npz'))
for nm,(u,v) in models.items():
    metrics[nm+'_action_mae']=abs(u-y)
    metrics[nm+'_action_gain']=abs(v-y)-abs(u-y)
    metrics[nm+'_separation']=abs(u-v)
    metrics[nm+'_signed_response']=(u-v)*np.sign(d)
    metrics[nm+'_action_concordance']=(np.sign(u-v)*np.sign(d)+1)*.5
for nm in ('ResiWorld','State','Off'):
    for tag in ('action_gain','separation','action_mae'):
        metrics['Full_minus_'+nm+'_'+tag]=metrics['Full_'+tag]-metrics[nm+'_'+tag]
metrics.update(hidden_update=T['offset'],abs_hidden_update=abs(T['offset']),
               signed_pre_action=T['offset']*np.sign(d),signed_post_visible=(y-b)*np.sign(d),
               signed_post_complete=(y-b-T['offset'])*np.sign(d),abs_log_dose=abs(d))
strict=delay&(T['age']<T['oldage']-1e-4)
for name,mask in {'all':d!=0,'delayed':delay,'visible':~delay,'entered75':T['by75'],
                  'newer_only':strict,'up_delayed':delay&(d>0),'down_delayed':delay&(d<0),
                  '30min':k==0,'60min':k==1,'up':d>0,'taper':(d<0)&(T['dose']>=1e-5),
                  'stop':T['dose']<1e-5}.items():analyze(name,p,metrics,mask)
within('delayed_minus_visible',p,metrics,delay,~delay)
within('up_minus_down_delayed',p,metrics,delay&(d>0),delay&(d<0))
print('Paired comparisons done',flush=True)

# Refit fixed-size Huber residual heads. Only dose plan changes in the sensitivity metric.
# Match archived Huber diagnostic with additional, clock-matched variants.
def features(X,mode,dose):
    g=X['history'];u=X['d'];n=len(u)
    if mode=='complete':
        meta=np.c_[X['late'],X['offset']/10]
    elif mode=='by75':
        meta=np.c_[X['by75'],X['offset75']/10]
    elif mode=='delay_flag':
        meta=np.c_[X['late'],np.zeros(n)]
    elif mode=='visible':
        meta=np.zeros((n,2))
    if dose=='action':act=np.c_[u,u*np.sqrt(g)]
    elif dose=='delta':act=np.c_[X['action']-X['hold'],np.zeros(n)]
    elif dose=='none':act=np.zeros((n,2))
    return np.c_[(X['hold']-75)/10,(X['b']-75)/10,X['k'],act,meta]
_,ii,nn=np.unique(A['p'],return_inverse=True,return_counts=True)
w=1./nn[ii];w/=w.mean()
err={};heads={}
for mode in ('visible','delay_flag','by75','complete'):
    for dose in ('none','action','delta'):
        z=features(A,mode,dose);v=features(T,mode,dose)
        m=HuberRegressor(alpha=15,max_iter=500,tol=1.e-7).fit(z,A['y']-A['hold'],sample_weight=w)
        assert m.n_iter_<500
        pred=T['hold']+m.predict(v)
        err[mode,dose]=abs(y-pred)
        heads[mode+'_'+dose+'_mae']=err[mode,dose]
        if dose!='none':
            heads[mode+'_'+dose+'_gain']=err[mode,'none']-err[mode,dose]
            heads[mode+'_'+dose+'_gain_drop']=heads['visible_'+dose+'_gain']-heads[mode+'_'+dose+'_gain']
            heads[mode+'_'+dose+'_information_gain']=err['visible',dose]-err[mode,dose]
for name,mask in {'all':d!=0,'delayed':delay,'visible':~delay}.items():analyze('Huber_'+name,p,heads,mask)

# Predict strictly PRE-index measurements from treatment decisions. Falsification target.
pre={}
for field in ('offset','offset75'):
    for use in (False,True):
        def feat(X):
            hist=X['feature_t']
            return np.c_[hist,X['hold'],X['k'],X['d'] if use else np.zeros(len(hist))]
        m=HistGradientBoostingRegressor(max_iter=85,learning_rate=.06,max_leaf_nodes=10,
            min_samples_leaf=100,l2_regularization=10.,early_stopping=False,random_state=1203)
        m.fit(feat(A),A[field],sample_weight=w)
        v=m.predict(feat(T))
        for tag,powr in [('mae',1),('mse',2)]:
            name=field+'_'+tag
            pre[name+('_action' if use else '_history')]=abs(v-T[field])**powr
            if use:pre[name+'_action_gain']=pre[name+'_history']-pre[name+'_action']
for name,mask in {'all':d!=0,'delayed':delay,'visible':~delay}.items():analyze('pre_measurement_'+name,p,pre,mask)

# Same-person response-pair panel, with aligned goals and no reused events.
pairs=np.load(gain/'meta_reserved.npz')['pairs']
pairs=pairs[pairs[:,3]==1]
where=np.full(len(np.load(gain/'meta_reserved.npz')['p']),-1)
where[j]=np.arange(len(j))
u,v=where[pairs[:,:2]].T
assert min(u.min(),v.min())>=0 and np.array_equal(p[u],p[v]) and np.array_equal(k[u],k[v]) and np.array_equal(k[u],pairs[:,2])
assert len(np.unique(np.r_[u,v]))==len(u)*2 and len(u)==440
doub=delay[u]|delay[v]
def mae(a):
    return abs((a[u]-a[v])-(y[u]-y[v]))
pair=interaction([mae(z['ensemble']) for z in q.values()])
for nm,(a,m) in models.items():
    pair[nm+'_pair_mae']=mae(a);pair[nm+'_pair_gain']=mae(m)-mae(a)
    pair[nm+'_pair_separation']=abs((a[u]-m[u])-(a[v]-m[v]))
for nm in ('ResiWorld','State','Off'):
    pair['Full_minus_'+nm+'_pair_mae']=pair['Full_pair_mae']-pair[nm+'_pair_mae']
    pair['Full_minus_'+nm+'_pair_gain']=pair['Full_pair_gain']-pair[nm+'_pair_gain']
for nm,mask in [('all',np.ones(len(u),bool)),('any_delay',doub),('no_delay',~doub)]:analyze('within_pairs_'+nm,p[u],pair,mask)
if len(np.intersect1d(p[u][doub],p[u][~doub]))>=20:within('within_pairs_any_minus_no',p[u],pair,doub,~doub)

def get(panel,metric):
    return next(row for row in rows if row['panel']==panel and row['metric']==metric)['estimate']
for panel,metric,prior in [('all','ResiWorld_action_mae',7.06503797),('all','ensemble_mae_gain_visible',.0156491187),
                           ('all','ensemble_mae_gain_complete',.0061625078),('all','ResiWorld_action_gain',.003284716),
                           ('within_pairs_all','ResiWorld_pair_mae',8.87130126),('within_pairs_all','Full_pair_mae',8.86438305)]:
    assert abs(get(panel,metric)-prior)<.00001
with open(outdir/'delay_action.csv','w',newline='',encoding='utf8') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]))
    w.writeheader();w.writerows(rows)
meta=dict(development_events=len(A['p']),dev_patients=len(np.unique(A['p'])),reserved_events=len(p),
          reserved_patients=len(np.unique(p)),visible_count=int((~delay).sum()),delayed_count=int(delay.sum()),
          strictly_new_measurement=int(strict.sum()),bootstrap=NBOOT,seed=SEED,numpy=np.__version__,sklearn=sklearn.__version__,
          generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),cpu_threads=1,
          checks='six archival metrics verified, timestamps aligned, each within-pair event used once',
          rows=len(rows))
(outdir/'checks.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
print('Finished',len(rows),flush=True)
