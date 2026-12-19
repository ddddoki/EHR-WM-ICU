"""Effects from disabling only the time-scale personalization at inference."""
from clinical_metrics import HERE,load,Pool,Sampler,np,csv,SEEDS,bounds,err
P=HERE/'private'
def main():
    rows=[]
    for site,sl in [('mimic',slice(0,8956)),('eicu',slice(8956,None))]:
        pid,cluster,y,g,_,_=load(site)
        s=Sampler(pid,cluster);b=Pool(s,np.ones(len(y),bool))
        for arm in 'DEF':
            actual=[];base=[];diff=[];train=[]
            for seed in SEEDS:
                with np.load(P/f'pred_{seed}_{arm}.npz') as d,np.load(P/f'personal_{seed}.npz') as f:
                    on=d['on'][sl].astype(bool)
                    actual.append(d['hold'][sl].astype(float));base.append(f[arm+'hold'][sl].astype(float))
                    diff.append(d['mix'][sl,1].astype(float)-f[arm+'stop'][sl])
                    train.append(f[arm+'mean'])
            a=np.mean(actual,axis=0);m=np.mean(base,axis=0)
            losses=err(m,y)-err(a,y)
            v,k,_=s.values(np.ones(len(y),bool),losses)
            lo,hi=bounds(k)
            rows.append(dict(site=site,model=arm,mean_nodes_mae=b.mean(err(m,y)),personal_mae=b.mean(err(a,y)),
                gain=v,lower=lo,upper=hi,hold_gap=b.mean(abs(m-a).mean(1)),
                stop_contrast_gap=s.mean(on,abs(np.mean(diff,axis=0)).mean(1)),
                **{f'train_r{j+1}':val for j,val in enumerate(np.mean(train,0))}))
    with (HERE/'results'/'personal.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader()
        for r in rows:w.writerow({k:round(float(v),9) if isinstance(v,(float,np.floating)) else v for k,v in r.items()})
if __name__=='__main__':main()
