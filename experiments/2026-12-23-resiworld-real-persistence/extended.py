"""Evaluate temporal transfer, negative control, and factual within-person contrasts."""
from score import *
import hashlib
def match(m):
    sys.path.insert(0,str(ROOT/'resiworld_frozen_20261219'))
    from within import matching
    src=ROOT/'csd_full_blueprint_20261204/PRIVATE/reserved'
    records=sorted(src.glob('part*.npz'))
    data=[]
    for f in records:
        with np.load(f) as a:
            if 'sp' in a:data.append((a['sx'][:,-1],a['sp'],a['sy'][:,:,1]))
    h,pid,y=[np.concatenate(v) for v in zip(*data)]
    with np.load(ROOT/'resiworld_withinrank_20261217/PRIVATE/gaps_reserved.npz') as z:
        assert hashlib.sha256(np.round(np.nan_to_num(y)*100).astype('<i4').tobytes()).digest()==z['check'].tobytes()
        tm,kind=z['hours'],z['t']
    with np.load(L/'timecheck.npz') as z:
        j=slice(-len(pid),None)
        pairs,_=matching(pid,h.astype(float),z['pre_dose'][j].astype(float),z['actual'][j].astype(float),tm,kind)
    # Both members must have a valid 60 min update.
    i,j=pairs['strict']
    active=m[i]&m[j]
    i,j=i[active],j[active]
    first=np.where(tm[i]<tm[j],i,j)
    ii=m.cumsum()-1
    return ii[i],ii[j],ii[first]
def run():
    results=[];effect=[];test=[]
    def compare(site,label,groups,b,errors):
        for ref,model in [('SS','FF'),('DD','FF'),('S','F'),('D','F'),('rw','H'),('gru','H')]:
            ds={}
            for name,m in groups.items():
                info=b.info(m)
                if info['patients']<10 or info['clusters']<10:continue
                d=ds[name]=b.values(m,errors[ref]-errors[model])
                results.append(dict(site=site,test=label,group=name,reference=ref,model=model,**info,
                    ref_mae=b.mean(m,errors[ref]),model_mae=b.mean(m,errors[model]),**ci(d)))
            if 'high' in ds and 'low' in ds:
                effect.append(dict(site=site,test=label,reference=ref,model=model,**contrast(ds['high'],ds['low'])))
    for site in ['mimic','eicu']:
        pid,cluster,y,g,raw,ens=load(site)
        t=np.load(P/f'transfer_{site}.npz')
        b=Sampler(pid,cluster);E={k:err(v,y) for k,v in ens.items()}
        for key in ['transfer','level','fixed60']:
            tag=t[key]
            compare(site,key,dict(high=tag==1,low=tag==-1),b,E)
        for label,tag in [('all',np.ones(len(pid),bool)),('high',t['transfer']==1),('low',t['transfer']==-1)]:
            m=tag&np.isfinite(t['third_pop']);info=b.info(m)
            if info['clusters']<10 or info['patients']<10:continue
            test.append(dict(site=site,group=label,**info,population=b.mean(m,t['third_pop']),individual=b.mean(m,t['third_ind']),
                         **ci(b.values(m,t['third_pop']-t['third_ind']))))
        if site!='mimic':continue
        i,j,first=match(np.load(B/'reserved.npz')['mask'])
        assert (pid[i]==pid[j]).all()
        good=np.isfinite(y[i]-y[j]).any(1)
        i,j,first=i[good],j[good],first[good]
        e={k:err(v[i]-v[j],y[i]-y[j]) for k,v in ens.items()}
        tag=g['main'][first]
        print('matched at 60 min',len(i),'repeatable pairs',int((tag==1).sum()))
        compare(site,'paired_difference',dict(all=np.ones(len(i),bool),high=tag==1,low=tag==-1),
                Sampler(pid[i],cluster[i]),e)
    for name,data in [('extended',results),('extended_interaction',effect),('forward_validation',test)]:
        save(name,data)
if __name__=='__main__':run()
