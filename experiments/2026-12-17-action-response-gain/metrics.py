import numpy as np,json
from pathlib import Path
from cohort import B,OLD,cohort,wts
from fit import dataset
from memory import logistic,expit
from evaluate import compare
from paired import estimate,point
from scipy.special import logit
arms=['Shared','Difference','Personal','Joint']
def write(name,v):
    Path(name).write_text(json.dumps(v,allow_nan=False,default=lambda a:a.item(),indent=1))
def summarize(v):
    return [v[0],*np.quantile(v[1:],[.025,.975])]
def paired(values,p,q=None,refs=('Original','Shared','Joint')):
    keys=list(values)
    x=np.array(list(values.values())).T
    rng=np.random.default_rng(20261217)
    if q is None:
        u,i,n=np.unique(p,return_inverse=True,return_counts=True)
        m=np.column_stack([np.bincount(i,weights=a)/n for a in x.T])
        draws=rng.multinomial(len(u),np.ones(len(u))/len(u),size=2500)
        out=np.vstack([m.mean(0),draws@m/len(u)])
    else:
        # Dyadic cluster bootstrap: assign one multiplier to each patient on both sides.
        u,iv=np.unique(np.r_[p,q],return_inverse=True)
        i,j=np.split(iv,2)
        draws=rng.multinomial(len(u),np.full(len(u),1./len(u)),size=2500)
        weights=draws[:,i]*draws[:,j]
        out=np.vstack([x.mean(0),(weights@x)/weights.sum(1)[:,None]])
    return dict(patients=len(u),n=len(p),models={k:summarize(a) for k,a in zip(keys,out.T)},
        differences={r:{k:summarize(out[:,keys.index(r)]-a) for k,a in zip(keys,out.T)} for r in refs})
def action():
    m=np.load('meta_reserved.npz')
    v=np.load('data.npz');z=np.load('chosen.npz')
    y=m['y'];b=m['b'];p=m['p'];g=v['test_g'];du=v['test_du']
    orig=v['test_base'];hold=v['test_hold']
    pr={'Original':orig,'Hold':hold}
    pred=z['full'].mean(0)+orig
    for k,t in zip(arms,pred):pr[k]=t
    for seed,q in enumerate(z['full'][:,3],1203):pr[str(seed)]=q+orig
    bas=np.load(B/'resiworld_compensation_20261217/panel.npz')
    bh=np.load('hold.npz')
    for k in ['GRU','EHR']:
        pr[k]=bas[k]*15+75
    holds={k:bh[k]*15+75 if k in ['GRU','EHR'] else hold for k in pr}
    def contrast(rows):
        i,j,k,same=rows.T
        truth=y[i,k]-y[j,k]-(b[i]-b[j])
        def difference(a):return a[i,k]-a[j,k]-(b[i]-b[j])
        err={name:np.abs(difference(a)-truth) for name,a in pr.items()}
        q=paired(err,p[i],None if same.all() else p[j])
        q['sign']={name:np.mean((difference(a)*truth>0)+.5*(difference(a)*truth==0)) for name,a in pr.items()}
        q['actual_abs']=np.mean(abs(truth))
        return q
    rows=m['pairs'];i,j,k,same=rows.T
    out={}
    for name,mask in [('cross',same==0),('within',same==1),('both_history',(same==0)&(g[i]>0)&(g[j]>0)),('same_direction',(same==0)&(du[i]*du[j]>0)),('opposing',(same==0)&(du[i]*du[j]<0)),('fresh',(same==0)&m['fresh'][i]&m['fresh'][j])]:
        if mask.sum()>30:out[name]=contrast(rows[mask])
    def events(mask):
        r=mask.any(1)
        def average(a):return np.where(mask,a,0).sum(1)[r]/mask.sum(1)[r]
        err={k:average(abs(a-y)) for k,a in pr.items()}
        sep={k:average(abs(a-holds[k])) for k,a in pr.items()}
        cost={k:average(abs(holds[k]-y))-err[k] for k in pr}
        q=paired(err,p[r])
        q['separation']=paired(sep,p[r])['models']
        q['hold_cost']=paired(cost,p[r])['models']
        return q
    late=np.arange(8)[None,:]>=3
    early=np.arange(8)[None,:]<2
    for k,mask in [('late',m['obs']&late),('stable_late',m['stable']&late),('stable_early',m['stable']&early),('stable_early_history',m['stable']&early&(g>0)[:,None])]:
        out[k]=events(mask)
    for k,q in out.items():
        print(k,q['patients'],q['n'],*[round(q['models'][model][0],5) for model in ('Original',*arms,'GRU','EHR')],flush=True)
    write('action.json',out);write('selection.json',json.loads(str(z['selection'])))
def recovery():
    z=np.load('chosen.npz');v=np.load('data.npz')
    base=np.load(OLD/'refs.npz')
    pr={k:base[tag].astype(float) for k,tag in [('Original','Original75'),('GRU','GRUTree'),('EHR','EHRTree')]}
    def vectors(s):
        d=dataset(s);a,_,m,_,_=cohort(s)
        key='test_' if s=='reserved' else ''
        assert np.array_equal(a['indexmu']*15+75,v[key+'base'])
        return d,m,v[key+'g'][m]
    a,im,_=vectors('dev');ev,it,g=vectors('reserved')
    p=ev['p'];y=ev['y']
    w=wts(a['p'],np.arange(len(a['p'])))
    def updated(d,delta):
        x=d['x'].copy();x[:,1]+=delta[:,3:].mean(1)/10
        return x
    def read(x,r):return expit(r@logistic(x,a['y'],w))
    pr['Logistic']=read(a['x'],ev['x'])
    assert np.max(abs(pr['Logistic']-np.load(B/'resiworld_longitudinal_20261217/predictions.npz')['Logistic']))<1.e-7
    for name,h,k in zip(arms,z['oof'],z['full'].mean(0)):
        pr[name]=read(updated(a,h[im]),updated(ev,k[it]))
    for seed,q in enumerate(z['full'][:,3],1203):
        pr[str(seed)]=read(updated(a,z['oof'][3,im]),updated(ev,q[it]))
    main=ev['pairs']['matched']['ids'];out={}
    for key,s in [('matched',main),('both_history',main[(g[main]>0).all(1)]),('either_history',main[(g[main]>0).any(1)]),('one_use',ev['pairs']['one_use']['ids']),('separate',ev['pairs']['separate']['ids'])]:
        if len(s)<20:continue
        vals=dict(pr);vals['longitudinal']=vals.pop('Joint')
        u=compare(p,y,s,vals)
        for k in ('models','changes','delta'):u[k]['Joint']=u[k].pop('longitudinal')
        i,j=s.T
        new=np.sign(pr['Joint'][i]-pr['Joint'][j]);old=np.sign(pr['Logistic'][i]-pr['Logistic'][j])
        u['flips_vs_logistic']=[int((new>old).sum()),int((new<old).sum())]
        out[key]=u
        print(key,u['patients'],u['pairs'],*[round(u['models'][m][0],5) for m in ('Original','Logistic',*arms,'GRU','EHR')],flush=True)
    pr={k:q for k,q in pr.items() if not k.isdigit()}
    pr['Full']=pr.pop('Joint')
    pr['Original75']=pr.pop('Original')
    d=estimate(y,p,pr,list(pr))
    for key in ('models','vs_original','full_vs'):d[key]['Original']=d[key].pop('Original75')
    d['models']['Joint']=d['models'].pop('Full');d['vs_original']['Joint']=d['vs_original'].pop('Full')
    d['delta']=d.pop('full_vs');d['delta'].pop('Full');d['joint_ci']=d.pop('full_ci')
    out.update(overall=d,history=int((g>0).sum()))
    write('recovery.json',out)
if __name__=='__main__':action();recovery()
