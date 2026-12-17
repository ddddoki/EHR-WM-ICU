from pathlib import Path
from cohort import read,B,wts
import numpy as np,json
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingRegressor as HGB,ExtraTreesRegressor as ETR
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
G=B/'resiworld_gain_20261217'
def save(name,obj):
    Path(name+'.json').write_text(json.dumps(obj,indent=1,allow_nan=False,default=lambda x:x.item()))
def load(s):
    a=read(s);m=np.load(G/f'meta_{s}.npz')
    base=np.load(G/'data.npz');pre='test_' if s=='reserved' else ''
    r=a['raw'];d=base[pre+'du'];old=r[:,9];new=a['info'][:,1]
    j=m['stable'][:,:2].argmax(1)
    use=m['stable'][:,:2].any(1)&(r[:,13]>0)&(abs(d)>.03)
    i=np.flatnonzero(use)
    assert len(i)==(11966 if s=='dev' else 6484)
    b=m['b']
    c=np.c_[b/6,r[:,3]*15/6,r[:,0]*20/18,np.log1p(old/.2)/.6,r[:,18]*48]
    pos=use.cumsum()-1;ij=m['pairs'].copy()
    assert np.all(use[ij[:,:2]])
    ij[:,:2]=pos[ij[:,:2]]
    h=a['holdmu']*15+75;u=a['indexmu']*15+75
    x=np.c_[a['hist'],base[pre+'e'],base[pre+'g'],h,j]
    x=np.nan_to_num(x).clip(-200,200)
    action=np.c_[d,np.log1p(new.clip(0,15)/.2),np.sign(d),new<1.e-5]
    return dict(p=a['p'][i],s=s,i=i,b=b[i].astype(float),y=a['y'][i,j[i]].astype(float),fold=a['fold'][i],h=j[i],
        raw=r[i],x=x[i],act=action[i],d=d[i].astype(float),old=old[i],new=new[i],time=m['tm'][i],history=base[pre+'g'][i],
        c=c[i],pairs=ij,hold=h[i,j[i]],original=u[i,j[i]],fresh=m['fresh'][i])
def features(a,mode):
    x=a['x']
    if mode.startswith('oracle'):
        z=np.load('hidden_'+a['s']+'.npz')
        np.testing.assert_array_equal(z['rows'],a['i'])
        x=np.c_[x,z['updated'],z['available'],z['updated']-a['b'],z['age']]
    if mode.endswith('dose'):x=np.c_[x,a['act']]
    if mode=='contrast':x=np.c_[x,a['original']-a['hold']]
    return x
def wt(p):
    _,j,n=np.unique(p,return_inverse=True,return_counts=True)
    w=1./n[j]
    return w/w.mean()
def forecast(x,y,p,v,method):
    w=wt(p)
    if method=='ridge':
        s=StandardScaler().fit(x,sample_weight=w)
        return Ridge(alpha=600).fit(s.transform(x),y,sample_weight=w).predict(s.transform(v))
    if method=='hgb':
        model=HGB(max_iter=85,learning_rate=.06,max_leaf_nodes=10,min_samples_leaf=100,l2_regularization=10.,early_stopping=False,random_state=1203)
    if method=='extra':
        model=ETR(n_estimators=100,max_features=.45,min_samples_leaf=25,n_jobs=2,random_state=1203)
    return model.fit(x,y,sample_weight=w).predict(v)
if __name__=='__main__':
    import sys,time
    a,b=map(load,('dev','reserved'))
    start=time.time()
    for mode in sys.argv[1:]:
        x,v=features(a,mode),features(b,mode)
        pr={}
        for kind in ['ridge','hgb','extra']:
            pr[kind]=forecast(x,a['y']-a['b'],a['p'],v,kind)+b['b']
            print(mode,kind,round(time.time()-start,1),flush=True)
        pr['ensemble']=np.mean(list(pr.values()),0)
        np.savez_compressed('pred_'+mode+'.npz',**pr)
