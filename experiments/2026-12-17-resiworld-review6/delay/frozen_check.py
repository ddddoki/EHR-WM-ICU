"""Frozen-parameter sensitivity to the presence of previously uncharted baseline MAP information."""
import os, json, csv, argparse, hashlib
from pathlib import Path
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
os.umask(0o077)
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
ap=argparse.ArgumentParser()
ap.add_argument('--base',required=True,type=Path)
root=ap.parse_args().base
G=root/'resiworld_gain_20261217';L=root/'resiworld_limit_20261217'
H=Path(__file__).resolve().parent
def panel(s):
    data=np.load(G/'data.npz');meta=np.load(G/f'meta_{s}.npz')
    prefix='' if s=='dev' else 'test_'
    r=[np.load(root/'resiworld_p0_feedback_20261216'/('pred_'+k+'.npz')) for k in (('0','1','2') if s=='dev' else ['reserved'])]
    def cat(k):return np.concatenate([v[k] for v in r])
    z=np.load(L/f'hidden_{s}.npz')
    j=z['rows'];k=meta['stable'][j,:2].argmax(1)
    assert np.array_equal(meta['p'],cat('p'))
    y=meta['y'][j,k].astype('d')
    b=meta['b'][j].astype('d')
    d=data[prefix+'du'];u=cat('info')[:,1]
    a=np.c_[d,np.log1p(u.clip(0,15)/.2),np.sign(d),u<1.e-5][j]
    x=np.c_[cat('hist')[j],data[prefix+'e'][j],data[prefix+'g'][j],data[prefix+'hold'][j],k]
    x=np.nan_to_num(x).clip(-200,200)
    late=z['available']>0
    x1=np.c_[x,z['updated'],z['available'],z['updated']-b,z['age']]
    x0=x1.copy()
    # For uncharted updates only, replace with the most recent visible record in the same slots.
    x0[late,-4]=b[late];x0[late,-3]=0;x0[late,-2]=0;x0[late,-1]=cat('raw')[j[late],18]*24
    x2=x1.copy()
    # Keep record age and delay indicator. Suppress only the new MAP value.
    x2[late,-4]=b[late];x2[late,-2]=0
    return dict(vis=x0,full=x1,flag=x2,a=a,p=meta['p'][j],y=y,b=b,delay=late,d=d[j],rows=j)
D=panel('dev');T=panel('reserved')
p=T['p'];y=T['y'];late=T['delay'];d=T['d']
assert len(y)==6484 and late.sum()==1463
_,ix,n=np.unique(D['p'],return_inverse=True,return_counts=True)
w=1./n[ix];w/=w.mean()
pred={};checks={}
for action in [0,1]:
    def mat(X,tag):
        return np.c_[X[tag],X['a']] if action else X[tag]
    x=mat(D,'full');v=np.vstack([mat(T,t) for t in ('full','vis','flag')])
    s=StandardScaler().fit(x,sample_weight=w)
    match=np.load(L/('pred_oracledose.npz' if action else 'pred_oracle.npz'))
    models=dict(ridge=Ridge(alpha=600),hgb=HistGradientBoostingRegressor(max_iter=85,learning_rate=.06,max_leaf_nodes=10,min_samples_leaf=100,l2_regularization=10.,early_stopping=False,random_state=1203),extra=ExtraTreesRegressor(n_estimators=100,max_features=.45,min_samples_leaf=25,n_jobs=1,random_state=1203))
    pred[action]={}
    for tag,m in models.items():
        m.fit(s.transform(x) if tag=='ridge' else x,D['y']-D['b'],sample_weight=w)
        out=m.predict(s.transform(v) if tag=='ridge' else v).reshape(3,-1)+T['b']
        assert np.allclose(out[0,~late],out[1,~late]) and np.allclose(out[0,~late],out[2,~late])
        checks[str(action)+'_'+tag]=float(abs(out[0]-match[tag]).max())
        pred[action][tag]=out
        print(action,tag,'max difference vs archive',checks[str(action)+'_'+tag],flush=True)
    pred[action]['ensemble']=np.mean(list(pred[action].values()),axis=0)
rows=[]
def check(panel,mask,meas,ids):
    u,i,n=np.unique(ids[mask],return_inverse=True,return_counts=True)
    arr=np.column_stack([np.bincount(i,weights=x[mask])/n for x in meas.values()])
    m=len(n);rng=np.random.default_rng(20261217)
    w=rng.multinomial(m,np.full(m,1/m),size=5000)
    lo,hi=np.quantile(w@arr/m,[.025,.975],axis=0)
    for metric,val,l,h in zip(meas,arr.mean(0),lo,hi):
        rows.append(dict(panel=panel,n=int(mask.sum()),patients=m,metric=metric,estimate=val,lo=l,hi=h))
def values(err):
    res={}
    for name in pred[0]:
        a,b=[err(pred[j][name]) for j in [0,1]]
        for k,tag in enumerate(('full','vis','flag')):
            res[name+'_'+tag+'_action_gain']=a[k]-b[k]
            if k>0:
                res[name+'_'+tag+'_minus_full_action_gain']=(a[k]-b[k])-(a[0]-b[0])
                res[name+'_'+tag+'_minus_full_noaction_error']=a[k]-a[0]
                res[name+'_'+tag+'_minus_full_action_error']=b[k]-b[0]
    return res
v=values(lambda x:abs(x-y))
for tag,mask in {'all':p>=0,'delayed':late,'delayed_increase':late&(d>0),'delayed_decrease':late&(d<0)}.items():check(tag,mask,v,p)
pairs=np.load(G/'meta_reserved.npz')['pairs']
where=np.full(T['rows'].max()+1,-1)
where[T['rows']]=np.arange(len(y))
u,v=where[pairs[pairs[:,3]==1,:2]].T
assert len(u)==440 and min(u.min(),v.min())>=0
q=values(lambda x:abs((x[:,u]-x[:,v])-(y[u]-y[v])))
check('same_person_pairs',u>=0,q,p[u])
check('same_person_pairs_with_delay',late[u]|late[v],q,p[u])
with (H/'frozen.csv').open('w',newline='',encoding='utf8') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(H/'frozen_checks.json').write_text(json.dumps({'max_absolute_forecast_difference_mmHg':checks,'code_hash':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'cpu_threads':1,'bootstrap':5000},indent=2))
print('Finished',len(rows))
