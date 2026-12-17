"""Conditional associations, temporal falsification, held-out spike recovery and variable-gain checks."""
from design import *
from audit import means,stats,pairs
D,T=map(load,('dev','reserved'))
p=T['p'];y=T['y'];b=T['b'];d=T['d'];z=np.load('hidden_reserved.npz')
late=z['available']>0
def fit(a,k):
    tr=features(D,a);te=features(T,a)
    if k=='outcome':
        return np.load('pred_'+a+'.npz')['ensemble']
    if k=='action':
        dep=D['d']
    elif k=='before':
        dep=np.load('hidden_dev.npz')['updated']-D['b']
    elif k=='before75':
        dep=np.load('hidden_dev.npz')['by75']-D['b']
    if k in ('before','before75'):
        return forecast(tr,dep,D['p'],te,'hgb')
    return np.mean([forecast(tr,dep,D['p'],te,model) for model in ('ridge','hgb','extra')],0)
def assoc(a,b,p):
    ids,j,n=np.unique(p,return_inverse=True,return_counts=True)
    r=np.random.default_rng(1712);m=len(n)
    w=np.vstack([np.ones(m),r.multinomial(m,np.full(m,1/m),2500)])
    def agg(v):return w@(np.bincount(j,weights=v)/n)/m
    va=agg(a*a);vb=agg(b*b);cov=agg(a*b)
    slope=cov/va
    return dict(events=len(p),patients=m,slope=stats(slope),residual_r=stats(cov/np.sqrt(va*vb)),
        beta_noise=float(np.std(slope[1:],ddof=1)),dose_rms=float(np.sqrt(va[0])),outcome_rms=float(np.sqrt(vb[0])))
def subgroups(a,b):
    masks={'all':p>=0,'late':late,'no_late':~late,'fresh':T['fresh'],'with_history':T['history']>0,
           'high_info':T['history']>=.5,'30min':T['h']==0,'60min':T['h']==1,
           'reduce':(d<0)&(T['new']>=1.e-5),'stop':T['new']<1.e-5,'increase':d>0}
    return {k:assoc(a[v],b[v],p[v]) for k,v in masks.items()}
report={}
for mode in ['history','oracle']:
    dh=fit(mode,'action');yh=fit(mode,'outcome')
    a=d-dh;v=y-yh
    report[mode]=subgroups(a,v)
    print(mode,report[mode]['all'],flush=True)
    if mode=='history':
        report['before']=subgroups(a,z['updated']-b-fit(mode,'before'))
        report['before75']=subgroups(a,z['by75']-b-fit(mode,'before75'))
        report['original']=subgroups(a,y-T['hold'])
        print('pre',report['before']['all'],flush=True)
        base_d=dh;rv=v
    # Test only a known additive marginal shift; conditional association is not a drug effect.
    report[mode+'_strength']={'mse':means(p,dict(dose_err=a*a,response_err=v*v)),
        'dose_r2':1-np.average(a*a,weights=wt(p))/np.average((d-np.average(d,weights=wt(p)))**2,weights=wt(p))}
save('associations',report)
# Independent nuisance fits on other patient folds, frozen before evaluating held-out outcomes.
x=D['x'];oof_d=np.zeros(len(x));oof_y=oof_d.copy()
for f in range(3):
    i=D['fold']!=f;j=~i
    for k,h in [('ridge',1),('hgb',1),('extra',1)]:
        oof_d[j]+=forecast(x[i],D['d'][i],D['p'][i],x[j],k)/3
        oof_y[j]+=forecast(x[i],D['y'][i]-D['b'][i],D['p'][i],x[j],k)/3
    print('oof',f,flush=True)
r_train=D['y']-D['b']-oof_y;u_train=D['d']-oof_d
u=d-base_d
def test(s,r,p):
    ww=wt(p);return np.sum(ww*s*r)/np.sum(ww*s*s)
# Simulate on a normalized increment. One unit is an e-fold change of the shifted dose.
w=wt(D['p'])
def spike(train_feature,test_feature):
    out={}
    for scale in [0,.5,1,2,4,8]:
        st=u_train*train_feature;sv=u*test_feature
        # Add scale * d * feature to observed outcomes; the no-action comparator gets
        # its conditional expected shift using the fitted treatment model.
        tr=r_train+scale*st;val=rv+scale*sv
        slope=test(st,tr,D['p'])
        pred=slope*sv
        mae=means(p,dict(added=np.abs(scale*sv),mae0=abs(val),mae1=abs(val-pred),gain=abs(val)-abs(val-pred),
            mse_gain=val**2-(val-pred)**2))['values']
        out[str(scale)]=dict(fitted=slope,**mae)
    return out
spikes={'population':spike(np.ones(len(x)),np.ones(len(y)))}
# Heterogeneous spike where the known modifier is derived exclusively from the prior chart.
def hist(a):return np.sqrt(a['history'])
spikes['history']=spike(hist(D),hist(T))
for k,vals in spikes.items():
    print(k,[(s,round(v['fitted'],3),np.round(v['gain'],4).tolist()) for s,v in vals.items()])
save('injection',spikes)
np.savez_compressed('resid.npz',r_train=r_train,u_train=u_train,r=rv,u=u)
