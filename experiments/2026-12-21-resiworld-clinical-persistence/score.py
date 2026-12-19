"""Score model predictions locally on linked cohorts without revisiting selection."""
from support import *
def qcut(v,w):
 s=np.argsort(v,kind='stable')
 return v[s[np.searchsorted(np.cumsum(w[s]),w.sum()/2)]]
def getpack(site,task,split):
 nm='mimic' if site=='reserved' else site
 import json
 q=np.load(P/f'{nm}_{task}_score.npz');mask=q['mask'];pred={}
 for k in q.files:
    if k in ('mask','alias'):continue
    a=q[k]
    y=np.zeros((*(a.shape[:-2] if a.ndim>1 else ()),len(mask),*(a.shape[-1:] if a.ndim>1 else ())),dtype=a.dtype)
    if y.ndim>1:y[...,mask,:]=a
    else:y[mask]=a
    pred[k]=y
 for k,b in json.loads(q['alias'].item()).items():pred[k]=pred[b]
 keep=np.load(P/f'{nm}_hold_old.npz')
 np.testing.assert_array_equal(mask,keep['valid']&keep['aligned'])
 if site=='eicu':return dict(pred)
 ix=(slice(0,782) if split else slice(782,None))
 return {k:(x[:,ix] if x.ndim==3 else x[ix]) for k,x in pred.items()}
def boot(z,m,x,y,base=None):
 _,i,n=np.unique(z['pid'][m],return_inverse=True,return_counts=True)
 group=np.unique(z['cluster'][m],return_inverse=True)[1]
 w=1/n[i]
 if base is not None:
    w=np.zeros(len(z["pid"]));w[base]=wt(z["pid"][base]);w=w[m]
 num=np.bincount(group,weights=w*(x-y)[m]);den=np.bincount(group,weights=w)
 k=len(den)
 W=cache.get(k)
 if W is None:
    W=np.random.default_rng(3366).multinomial(k,np.ones(k)/k,size=5000).astype(float)
    cache[k]=W
 a=W@num/(W@den)
 return np.r_[num.sum()/den.sum(),np.quantile(a,[.025,.975])]
cache={}
def run():
 d=dataset('dev')
 cal=getpack('reserved','hold',True)
 valid=d['mask'][43433:];wt0=wt(d['pid'][43433:][valid])
 assert valid.sum()==313
 scores=[];ab=[];sens=[];sd=[];seeds=[]
 for site in ['reserved','eicu']:
    z=dataset(site);m=z['mask']; e=z['eligible']; co=z['co'][:,0].astype(bool)
    s=np.load(P/(site+'_support.npz'))['high']
    r=old(site)
    h=getpack(site,'hold',False)
    mix=getpack(site,'isolate',False)
    rec=getpack(site,'record',False)
    names=list(rec)
    assert set(mix)<=set(rec)
    cut=qcut(cal['sd_A'][valid],wt0)
    own=h['sd_A']<=cut
    other=np.isclose(z['a'][:,2:,1],z['a'][:,1:2,1],rtol=1e-5,atol=1e-5).all(1)
    for k in mix:
        change=(abs(rec[k]-mix[k])*15).mean(1)
        assert change[m&other].max()<.001
        for cat,g in [('visible',~other),('hidden',other&(z['co'][:,-1]>0))]:
            sel=e&g
            sens.append(dict(site=site,model=k,test=cat,n=sel.sum(),diff=agg(z,sel,change),vs_hold_full=agg(z,sel,15*abs(rec[k]-h[k]).mean(1)),vs_hold_iso=agg(z,sel,15*abs(mix[k]-h[k]).mean(1))))
    for task,raw in [('hold',h),('record',rec)]:
        rr=old(site,task)
        errors={k:err(z,raw[k]) for k in names}
        errors.update({k:err(z,rr[k]) for k in ('rw','gru','ehr','level')})
        for k in ['A','simple','R','D','P']:
            if task=='hold':
                for sn,pred in enumerate(raw['seed_'+k]):
                    seeds.append(dict(site=site,seed=1203+sn,model=k,mae=agg(z,m,err(z,pred))))
        cases={'all':m}
        if task=='hold':
            cases.update(monitor=m&r['simple50'],joint=m&r['joint50'],sameRW=m&r['total50'],sameA=m&own,mono=e&~co,combo=e&co,high=e&s,low=e&~s)
            for rule,flt in [('monitor',r['simple50']),('joint',r['joint50']),('RW',r['total50']),('within_RW',r['within_seed50']),('A',own)]:
                for name in ['A','simple','rw','gru','ehr']:
                    sd.append(dict(site=site,rule=rule,model=name,coverage=agg(z,m,flt),mae=subavg(z,m,m&flt,errors[name]),rejected=subavg(z,m,m&~flt,errors[name])))
        for label,ij in cases.items():
            base=m if label in ['monitor','joint','sameRW','sameA'] else ij
            for k,a in errors.items():scores.append(dict(site=site,task=task,group=label,model=k,n=ij.sum(),mae=subavg(z,base,ij,a)))
            for name,refs in [('A',['S','D','P','U','R','Dauto','fixed','simple','rw','gru','ehr','level','shuffle','half','both']),('P',['S','D','U']),('R',['P']),('both',['A','gain','simple']),('simple',['gru','ehr','rw'])]:
                if label!='all' and name!='A':continue
                for ref in refs:
                    if label!='all' and ref not in ('simple','rw','gru','ehr','level'):continue
                    gain,lo,hi=boot(z,ij,errors[ref],errors[name],base)
                    ab.append(dict(site=site,task=task,group=label,model=name,ref=ref,gain=gain,lo=lo,hi=hi))
        print(site,task,{k:round(agg(z,m,errors[k]),5) for k in ['A','simple','rw','gru','ehr','level']})
 save('mae',scores);save('effects',ab);save('case_selection',sd);save('bundle_sensitivity',sens);save('seeds',seeds)
if __name__=='__main__':run()
