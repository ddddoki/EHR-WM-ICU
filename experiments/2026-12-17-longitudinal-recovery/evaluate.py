from fit import *
from paired import estimate
def counts(ev):
    rows=ev['rows'];p=ev['p']
    i=rows[:,0].astype(int)
    n=np.bincount(i,minlength=len(p))
    stable=np.bincount(i,weights=1-rows[:,9],minlength=len(p))
    u=np.unique(np.c_[p[i],np.round(ev['times'][i]-rows[:,1],6)],axis=0,return_index=True)[1]
    return n,dict(patients=len(np.unique(p)),events=len(p),positives=int(ev['y'].sum()),prior_uses=len(rows),
       prior_unique=len(u),re_titrated=int(rows[u,9].sum()),with_history=int((n>0).sum()),with_stable=int((stable>0).sum()),
       at_least_two=int((n>=2).sum()),median_prior=float(np.median(n)),patients_with_history=len(np.unique(p[n>0])))
def compare(p,y,pairs,scores):
    i,j=pairs.T
    assert np.all(p[i]==p[j]) and np.all(y[i]>y[j])
    pts,index,n=np.unique(p[i],return_inverse=True,return_counts=True)
    ids=np.random.default_rng(17121).integers(len(n),size=(5000,len(n)))
    def summary(x):
        return [x.mean(),*np.quantile(x[ids].mean(1),[.025,.975])]
    vals={k:np.bincount(index,weights=(q[i]>q[j])+.5*(q[i]==q[j]))/n for k,q in scores.items()}
    return dict(patients=len(n),pairs=len(i),models={k:summary(v) for k,v in vals.items()},
        delta={k:summary(vals['longitudinal']-v) for k,v in vals.items()},
        changes={k:[int((vals['longitudinal']>v).sum()),int((vals['longitudinal']==v).sum()),int((vals['longitudinal']<v).sum())] for k,v in vals.items()})
def run():
    ev=dataset('reserved');y=ev['y'];p=ev['p'];n,r=counts(ev)
    base=np.load(OLD/'refs.npz');prev=np.load(H/'scores.npz')['scores'].astype(float)
    pr={k:base[k].astype(float) for k in ['Original75','GRUTree','EHRTree']}
    pr['Dynamic']=prev[:,0].mean(0);pr['Rank']=prev[:,1].mean(0)
    pr['PublishedLogistic']=np.load(OLD/'checks.npz')['1203_Margin']
    pr.update(dict(np.load(root/'predictions.npz')))
    z=pr['longitudinal']-pr['Logistic'];assert np.all(z[n==0]==0)
    out=dict(dev=counts(dataset('dev'))[1],reserved=r,paired={},average_abs_update=np.abs(z[n>0]).mean())
    pairs={k:ev['pairs'][k]['ids'] for k in ['matched','one_use','matched_long','separate','clean']}
    a=pairs['matched']
    for k in [1,2]:pairs['both'+str(k)]=a[(n[a]>=k).all(1)]
    for k,v in pairs.items():
        u=compare(p,y,v,pr);out['paired'][k]=u
        print(k,u['patients'],u['pairs'],*[round(u['models'][m][0]*100,3) for m in ['Logistic','context','static','last','recent','longitudinal','stable']],np.round(u['delta']['Logistic'],5),flush=True)
    write('paired_results.json',out)
    for key,mask in [('overall',n>=0),('history',n>0),('clean',ev['clean'])]:
        x={k:v[mask] for k,v in pr.items() if key=='overall' or k in ['Original75','Logistic','context','longitudinal','static']}
        x['Full']=x.pop('longitudinal')
        d=estimate(y[mask],p[mask],x,list(x))
        d['models']['longitudinal']=d['models'].pop('Full');d['delta']=d.pop('full_vs');del d['delta']['Full']
        d['longitudinal_ci']=d.pop('full_ci');d['vs_original']['longitudinal']=d['vs_original'].pop('Full')
        out[key]=d
        print(key,d['models']['longitudinal'],d['delta']['Logistic'],flush=True)
    write('results.json',out)
if __name__=='__main__':run()
