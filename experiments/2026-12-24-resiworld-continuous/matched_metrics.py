"""Clinical sensitivity analysis for a uniform training backend."""
from clinical_metrics import HERE,load,Pool,Sampler,np,csv,SEEDS,bounds,err
P=HERE/'private'
def run():
    rows=[]
    for site,sl in [('mimic',slice(0,8956)),('eicu',slice(8956,None))]:
        pid,cluster,y,g,_,_=load(site)
        s=Sampler(pid,cluster);b=Pool(s,np.ones(len(y),bool))
        outputs={};sd={}
        for arm in ['B12','B_cpu','B','C','D','E','F']:
            pred=[];stop=[]
            for seed in SEEDS:
                ref=P/f'pred_{seed}_B.npz'
                f=(P/f'alt_{seed}.npz' if arm=='B12' else (P/'matched_B.npz' if seed==1205 else ref)
                    if arm=='B_cpu' else P/f'pred_{seed}_{arm}.npz')
                with np.load(f) as d, np.load(ref) as q:
                    assert np.array_equal(d['iix'],q['iix'])
                    pred.append(d['hold'][sl].astype(float))
                    stop.append(d['sd'][sl,1].astype(float))
                    on=d['on'][sl]
            outputs[arm]=err(np.mean(pred,axis=0),y)
            sd[arm]=s.mean(on,np.mean(stop,axis=0))
        keys=list(outputs)
        avg,boot,loo,by=b.reduce(np.column_stack(list(outputs.values())))
        for ref in ['B12','B_cpu','B']:
            i=keys.index(ref)
            for arm in 'CDEF':
                j=keys.index(arm)
                lo,hi=bounds(boot[:,i]-boot[:,j])
                rows.append(dict(site=site,reference=ref,model=arm,ref_mae=avg[i],model_mae=avg[j],
                   gain=avg[i]-avg[j],lower=lo,upper=hi,hospital_gain=(by[:,i]-by[:,j]).mean() if site=='eicu' else '',
                   ref_stop_sd=sd[ref],model_stop_sd=sd[arm]))
    with (HERE/'results'/'matched_controls.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader()
        for r in rows:w.writerow({k:round(float(v),9) if isinstance(v,(float,np.floating)) else v for k,v in r.items()})
if __name__=='__main__':run()
