"""Paired comparisons. Run in the private evaluation workspace with linked labels."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from classify import checkhash
from history import *
import csv,json
O=D/'results'; SEEDS=[1203,1204,1205]
def save(name,rows):
    assert rows
    with (O/(name+'.csv')).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        for row in rows:
            w.writerow({k:round(float(v),7) if isinstance(v,(float,np.floating)) else v for k,v in row.items()})
def load(site):
    ms=site=='mimic'
    sl=slice(0,8956) if ms else slice(8956,None)
    z=np.load(B/('reserved.npz' if ms else 'eicu.npz'));mask=z['mask']
    g=dict(np.load(P/f'groups_{site}.npz'))
    assert g['intersection']==checkhash(np.flatnonzero(mask)+(44215 if ms else 0),z['ticks'][mask],z['maps'][mask])
    nt=mask.sum()
    assert nt==(8956 if ms else 6741)
    pid=z['pid'][mask];cluster=z['cluster'][mask]
    assert len(np.unique(pid))==len(np.unique(np.column_stack([pid,cluster]),axis=0))
    y=z['y'][mask]*15.
    q=[np.load(P/f'eval_{seed}.npz') for seed in SEEDS]
    preds={k:np.stack([v[k][sl] for v in q]).astype(float) for k in q[0].files}
    f=[np.load(J/f'out_{seed}.npz') for seed in SEEDS]
    for k in ['H','C','rw']:preds[k]=np.stack([v[k][sl] for v in f]).astype(float)
    ens={k:x.mean(0) for k,x in preds.items()}
    old=np.load(B/f'{site}_hold_old.npz')
    for k in ['rw','gru','ehr']:
        a=old[k][old['part']==2][mask]*15.
        if k=='rw':np.testing.assert_allclose(a,ens[k],atol=.002)
        else:ens[k]=a
    for role in ['hold','record']:
        pack=np.load(B/f'{site}_{role}_score.npz')
        ix=(np.flatnonzero(mask)+(782 if ms else 0))
        valid=pack['mask']
        assert valid[ix].all()
        positions=valid.cumsum()[ix]-1
        for code,name in zip('SDPR',['S','D','F','R']):
            v=pack[code][positions]*15
            if role=='hold' and name!='R':np.testing.assert_allclose(ens[name],v,atol=.001)
            else:ens[role+name]=v
    for v in ens.values(): assert v.shape==y.shape and np.isfinite(v).all()
    return pid,cluster,y,g,preds,ens
def err(u,y):
    d=abs(y-u)
    return np.nansum(d,axis=-1)/np.maximum(1,np.isfinite(y).sum(-1))
class Sampler:
    def __init__(self,pid,cluster):
        self.pid=pid
        self.keys,self.idx=np.unique(cluster,return_inverse=True)
        k=len(self.keys)
        self.mult=np.random.default_rng(98126).multinomial(k,np.full(k,1/k),size=5000).astype(float)
    def info(self,m):
        return dict(events=m.sum(),patients=len(np.unique(self.pid[m])),clusters=len(np.unique(self.idx[m])))
    def values(self,m,data):
        vals=data[m]
        assert np.isfinite(vals).all()
        _,i,n=np.unique(self.pid[m],return_inverse=True,return_counts=True)
        k=len(self.keys);h=self.idx[m]
        den=np.bincount(h,weights=1/n[i],minlength=k)
        num=np.bincount(h,weights=vals/n[i],minlength=k)
        est=num.sum()/den.sum()
        sel=den>0
        if sel.sum()<5:return est,None,None
        mm=self.mult[:,sel]
        norm=mm@den[sel]
        bt=(mm@num[sel])/np.where(norm>0,norm,np.nan)
        loo=(num.sum()-num)/(den.sum()-den)
        return est,bt,loo
    def mean(self,m,data):
        _,i,n=np.unique(self.pid[m],return_inverse=True,return_counts=True)
        return np.average(data[m],weights=1/n[i])
def ci(d):
    est,draws,loo=d
    if draws is None:return dict(gain=est,lower='',upper='',loo_min='',loo_max='')
    a,b=np.nanquantile(draws,[.025,.975])
    return dict(gain=est,lower=a,upper=b,loo_min=loo.min(),loo_max=loo.max())
def contrast(d1,d2):
    return ci(tuple(x-y if x is not None and y is not None else None for x,y in zip(d1,d2)))
def run():
    results=[];inter=[];rates=[];checks=[];seeds=[];cross=[]
    for site in ['mimic','eicu']:
        pid,cls,y,g,raw,ens=load(site)
        b=Sampler(pid,cls)
        errors={k:err(v,y) for k,v in ens.items()}
        losses={k:err(v,y) for k,v in raw.items()}
        val=g['main'];high=val==1;low=val==-1
        allm=np.ones(len(pid),bool)
        layers={'all':allm,'paired':val!=-2,'high':high,'middle':val==0,'low':low,'unclassified':val==-2}
        for key,m in layers.items():
            desc=dict(site=site,group=key,**b.info(m))
            rates.append(dict(**desc,mean_fresh_bins=b.mean(m,g['density']),**{k:b.mean(m,loss) for k,loss in errors.items()}))
            for a,c in [('SS','FF'),('DD','FF'),('S','F'),('D','F'),('FS','FF'),('FD','FF'),('SC','FC'),('DC','FC'),('FC','FF')]:
                ss=losses[a]-losses[c]
                seeds.append(dict(**desc,reference=a,model=c,**{'s'+str(seed):b.mean(m,v) for seed,v in zip(SEEDS,ss)}))
            for h in ['S','D','F','C']:
                for base in 'SDF':
                    cross.append(dict(**desc,base=base,history=h,mae=b.mean(m,errors[base+h])))
        # Both held-out exports store titrations in chronological order within patient.
        # Choose one first eligible pair per person, including the middle third.
        paired=np.flatnonzero(val!=-2)
        first=np.zeros(len(pid),bool)
        first[paired[np.unique(pid[paired],return_index=True)[1]]]=True
        assert len(np.intersect1d(pid[first&high],pid[first&low]))==0
        matched=[('SS','FF'),('DD','FF'),('S','F'),('D','F'),('analyticS','analyticF'),('analyticD','analyticF'),
                 ('SC','FC'),('DC','FC'),('FC','FF'),('FS','FF'),('FD','FF'),('SF','FF'),('DF','FF'),
                 ('F','holdR'),('rw','H'),('C','H'),('gru','H'),('ehr','H'),('H','FF')]
        def compare(test,mc,a,c,e=errors):
            cache={}
            for group,m in mc.items():
                info=b.info(m)
                if info['patients']<10:continue
                d=cache[group]=b.values(m,e[a]-e[c])
                results.append(dict(site=site,test=test,group=group,reference=a,model=c,**info,ref_mae=b.mean(m,e[a]),model_mae=b.mean(m,e[c]),**ci(d)))
            if 'high' in cache and 'low' in cache:
                inter.append(dict(site=site,test=test,reference=a,model=c,**contrast(cache['high'],cache['low'])))
        for a,c in matched:compare('hold',layers,a,c)
        # Sensitivities do not change the primary comparison.
        for s in 'SD':
            a=s+s;c='FF'
            compare('first_eligible',{'high':first&high,'low':first&low},a,c)
            compare('recorded_base',layers,'record'+s,'recordF')
            for test in ['only30','late','isolated','placebo']:
                compare(test,{'high':g[test]==1,'low':g[test]==-1},a,c)
            for test in ['strong','separated','isolated_pat','same_direction']:
                compare(test,{'high':high&g[test],'low':low&g[test]},a,c)
            for test in ['lag30','lag60']:
                flag=g['duration']==(1 if test=='lag30' else 2)
                compare(test,{'high':high&flag,'low':low&flag},a,c)
            hourly=y[:,::2]
            ok=np.isfinite(hourly).all(1)
            compare('hourly_complete',{'high':high&ok,'low':low&ok},a,c,{k:err(ens[k][:,::2],hourly) for k in [a,c]})
            compare('tight',{'high':g['gap']<=2.001,'low':g['gap']>=14.999},a,c)
            # Remove crossover patients without assuming that rows are chronological.
            compare('no_crossover',{'high':high&~np.isin(pid,pid[low]),'low':low&~np.isin(pid,pid[high])},a,c)
        for test in ['all','high','middle','low']:
            sub=layers[test]&np.isfinite(g['third_mae'])
            inf=b.info(sub)
            if inf['patients']>=10:
                checks.append(dict(site=site,group=test,**inf,repeat=b.mean(sub,g['third_mae']),no_change=b.mean(sub,g['third_zero']),**ci(b.values(sub,g['third_zero']-g['third_mae']))))
        for key in ['high','low','all']:
            print(site,key,[(k,round(b.mean(layers[key],errors[k]),5)) for k in ['SS','DD','FF','H','C','gru','S','D','F']])
    for name,rows in [('mae',rates),('comparisons',results),('interaction',inter),('seed_gains',seeds),('cross',cross),('validation',checks)]:
        if rows:save(name,rows)
if __name__=='__main__':run()
