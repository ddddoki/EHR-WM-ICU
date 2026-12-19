"""Condition only on history evidence. Keep all weights and the updater frozen."""
from score import *
def main():
 rows=[]
 for site,nm in [('reserved','mimic'),('eicu','eicu')]:
    z=dataset(site);m=z['mask'];y=np.load(P/f'control_{nm}.npz')
    a=np.load(P/f'activity_{nm}.npz')['a']
    assert len(a)==m.sum()
    es={}
    for k in ['auto','replay','half','prior','shuffle']:
        p=np.zeros_like(z['y'])
        p[m]=y['frozen_'+k]
        es[k]=err(z,p)
    for group,sel in [('neutral',a==.5),('active',a!=.5),('change10',abs(a-.5)>=.1)]:
        q=m.copy();q[m]=sel
        if len(np.unique(z['pid'][q]))<10:continue
        for ref in ['half','prior','shuffle','replay']:
            gain,lo,hi=boot(z,q,es[ref],es['auto'])
            rows.append(dict(site=site,group=group,n=q.sum(),patients=len(np.unique(z['pid'][q])),fraction=sel.mean(),ref=ref,gain=gain,lo=lo,hi=hi))
            if ref=='half':
                if group=='neutral':assert abs(gain)<1.e-5
                print(site,group,sel.sum(),gain,lo,hi)
 save('activity',rows)
if __name__=='__main__':main()
