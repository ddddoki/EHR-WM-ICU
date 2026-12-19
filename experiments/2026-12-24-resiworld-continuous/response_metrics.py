"""Selected-path uncertainty versus action contrast. Reuses the paired cluster draws."""
from clinical_metrics import HERE,load,Pool,Sampler,np,csv,SEEDS,bounds
P=HERE/'private'
def estimate(site,sl,rows,comp,knots):
    pid,cluster,y,g,_,_=load(site)
    sampler=Sampler(pid,cluster)
    by={}
    for arm in 'ABCDEFH':
        m=[np.load(P/f'pred_{seed}_{arm}.npz') for seed in SEEDS]
        d={k:np.stack([u[k][sl] for u in m],axis=0).astype(float) for k in ['sd','early','width','r','effective','mix']}
        on=m[0]['on'][sl]
        assert all(np.array_equal(on,u['on'][sl]) for u in m)
        assert np.all(d['r']>=0) and np.all(d['r']<=90.001)
        assert np.all(d['sd']<=d['width']/2+.0001)
        assert np.all((d['effective']>.9998)&(d['effective']<4.0002))
        if arm=='A':assert d['sd'].max()<.0002
        if arm!='A':assert np.array_equal(on,all_on)
        all_on=on
        by[arm]=d
    for group,mask in [('on',on),('high_on',on&(g['main']==1))]:
        p=Pool(sampler,mask)
        assert min(p.info.values())>=10
        meta=dict(site=site,group=group,**p.info)
        for k,d in by.items():
            x=d['r'].mean(0)
            mu=p.mean(x)
            num=1 if k=='A' else (2 if k in 'BD' else 4)
            row=dict(**meta,model=k,distinct_nodes=num)
            for j in range(4):
                row['r'+str(j+1)]=mu[j]
                row['r'+str(j+1)+'_sd']=np.sqrt(p.mean((x[:,j]-mu[j])**2))
            row['across_seed_sd']=p.mean(d['r'].std(0).mean(1))
            row['effective_nodes']=p.mean(d['effective'].mean(0))
            knots.append(row)
        for j,plan in enumerate(['taper','stop']):
            def diff(k):return by[k]['mix'][:,:,j].mean(0)
            def val(k,key):return by[k][key][:,:,j].mean(0)
            names=list(by)
            sd=np.column_stack([val(k,'sd') for k in names])
            avg,draws,_,_=p.reduce(sd)
            for i,k in enumerate(names):
                per_seed=p.mean(by[k]['sd'][:,:,j].T)
                row=dict(**meta,plan=plan,model=k,weighted_sd=avg[i],range=p.mean(val(k,'width')),
                         sd_at_2h=p.mean(val(k,'early')),mean_abs_contrast=p.mean(abs(diff(k)).mean(1)),
                         signed_contrast=p.mean(diff(k).mean(1)),vs_hold_4h=p.mean(diff(k)[:,-1]),
                         **{'sd_'+str(seed):per_seed[z] for z,seed in enumerate(SEEDS)})
                rows.append(row)
                for ref in ['A','B','C','D','E','H']:
                    if k==ref:continue
                    h=names.index(ref)
                    lo,hi=bounds(draws[:,i]-draws[:,h])
                    seed_gap=per_seed-p.mean(by[ref]['sd'][:,:,j].T)
                    comp.append(dict(**meta,plan=plan,reference=ref,model=k,
                        sd_increase=avg[i]-avg[h],lower=lo,upper=hi,
                        mixture_gap=p.mean(np.abs(diff(k)-diff(ref)).mean(1)),
                        **{f'delta_{seed}':seed_gap[z] for z,seed in enumerate(SEEDS)}))
def run():
    rows,comp,knots=[],[],[]
    for site,sl in [('mimic',slice(0,8956)),('eicu',slice(8956,None))]:
        estimate(site,sl,rows,comp,knots)
    for name,rr in [('path_spread',rows),('path_comparisons',comp),('timescales',knots)]:
        with (HERE/'results'/(name+'.csv')).open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rr[0].keys(),lineterminator='\n')
            w.writeheader()
            for r in rr:w.writerow({k:round(float(v),8) if isinstance(v,(float,np.floating)) else v for k,v in r.items()})
    print('Sharpness and spread verified for',len(rows),'clinical model/plan/subgroup combinations')
if __name__=='__main__':run()
