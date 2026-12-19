"""Run in the separate authorized external evaluation workspace."""
import numpy as np,csv
from pathlib import Path
d=Path(__file__).resolve().parent
s=d.parent
e=np.load(s/'resiworld_review6_20261217/eicu/PRIVATE/external.npz')
c=np.load(s/'resiworld_online_20261218/private/eicu_time.npz')
for label,file in [('A','external_guard'),('C','external_matched')]:
 q=np.load(d/'private'/(file+'.npz'))
 i=q['index']
 np.testing.assert_array_equal(i,np.flatnonzero(np.isfinite(c['map60']).any(1)))
 p,j,n=np.unique(e['sp'][i],return_inverse=True,return_counts=True)
 hosp,g=np.unique(e['s_site'][i],return_inverse=True)
 assert (len(p),len(hosp),len(i))==(698,49,6741)
 y=e['sy'][i,3:,1].astype(float)
 mass=1/n[j]
 draw=np.random.default_rng(9821).multinomial(len(hosp),np.full(len(hosp),1./len(hosp)),size=5000)
 den=np.bincount(g,weights=mass)
 scores={}
 for key in q.files:
  if key=='index':continue
  err=15*np.nanmean(abs(y-q[key]),1)
  assert np.isfinite(err).all()
  num=np.bincount(g,weights=mass*err)
  scores[key]=(num.sum()/den.sum(),(draw@num)/(draw@den))
 assert abs(scores['rw'][0]-7.707349)<.001
 results=[]
 for k,(val,boot) in scores.items():
  lo,hi=np.quantile(scores['rw'][1]-boot,[.025,.975])
  results.append(dict(panel='eicu',n=len(i),patients=len(p),sites=len(hosp),model=k,mae=val,rw_save=scores['rw'][0]-val,rw_lo=lo,rw_hi=hi))
  print(label,k,np.round([val,lo,hi],5))
 with (d/'results'/(label+'_eicu.csv')).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
