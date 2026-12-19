"""Paired comparisons of clinical predictions under a common 45 minute update."""
from score import *
def main():
 rows=[]
 for site,nm in [('reserved','mimic'),('eicu','eicu')]:
    z=dataset(site);m=z['mask'];rr=old(site); raw=getpack(site,'hold',False)
    y=np.load(P/f'control_{nm}.npz')
    change=abs(y['frozen_replay']-rr['rw'][m])*15
    print(site,'reproduction mean abs diff, max in mmHg',change.mean(),change.max())
    assert change.mean()<.0001 and change.max()<.01
    errors={'rw':err(z,rr['rw']),'raw':err(z,raw['A']),'raw_replay':err(z,raw['R']),'raw_prior':err(z,raw['P']),'simple':err(z,raw['simple'])}
    for k in y.files:
        p=np.zeros_like(rr['rw']);p[m]=y[k];errors[k]=err(z,p)
    for model,refs in [('frozen_auto',['frozen_replay','frozen_prior','frozen_half','frozen_shuffle','rw']),('auto',['prior','replay','half','shuffle','raw','rw','frozen_auto','simple']),('replay',['rw','raw_replay']),('prior',['raw_prior'])]:
        for ref in refs:
            gain,lo,hi=boot(z,m,errors[ref],errors[model])
            rows.append(dict(site=site,model=model,ref=ref,mae=agg(z,m,errors[model]),base=agg(z,m,errors[ref]),gain=gain,lo=lo,hi=hi))
 save('control_clinical',rows)
if __name__=='__main__':main()
