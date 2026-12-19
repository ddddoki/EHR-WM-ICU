"""Aggregate known treatment differences with identical patient draws in each environment."""
from model import *
import csv
def main():
    rr={k:dict(np.load(P/f'sim_{k}.npz')) for k in ['stable','independent','drift','ood']}
    for reg,src in rr.items():
        check=P/f'check_{reg}.npz'
        if check.exists():
            with np.load(check) as data:
                for k in ['B_cpu','B12']:src[k]=data[k]
    rr['mean']={k:np.mean([q[k] for q in rr.values()],axis=0) for k in rr['stable']}
    rr['stable_minus_independent']={k:rr['stable'][k]-rr['independent'][k] for k in rr['stable']}
    n=1345
    draws=np.random.default_rng(9821).multinomial(n,np.full(n,1./n),size=5000).astype(float)/n
    results=[];effects=[]
    for label,src in rr.items():
        keys=list(src);mat=np.column_stack(list(src.values()))
        boot=draws@mat
        avg=mat.mean(0)
        for k,name in enumerate(keys):
            z=dict(regime=label,model=name)
            results.append(dict(**z,mean=avg[k]))
            if name not in 'ABCDEF':continue
            for i,r in enumerate(keys):
                if name==r:continue
                a,b=np.quantile(boot[:,i]-boot[:,k],[.025,.975])
                effects.append(dict(**z,reference=r,gain=avg[i]-avg[k],lower=a,upper=b))
        print(label,dict(zip(keys,avg.round(5).tolist())))
    for nm,rows in [('mae',results),('pairs',effects)]:
        with (O/('simulation_'+nm+'.csv')).open('w',newline='') as f:
            wr=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');wr.writeheader()
            for row in rows:wr.writerow({k:round(float(v),9) if isinstance(v,(float,np.floating)) else v for k,v in row.items()})
if __name__=='__main__':main()
