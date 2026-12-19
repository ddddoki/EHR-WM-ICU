"""Local read-only linkage. Keep patient-level arrays in private/."""
import numpy as np,sys,os
from pathlib import Path
os.umask(0o077)
ROOT=Path(__file__).resolve().parent
D=ROOT.parent
P=ROOT/'private'; P.mkdir(exist_ok=True)
L=D/'resiworld_online_20261218'
out={}
def audit(i,h,med):
 # Co-pressor changes through 240 min relative to the instant before 60.
 r=h+1
 drug=[(s,e,n,v,(unit or '').lower().strip(),at) for s,at,e,n,v,unit in med if n!='norepinephrine' and s<h+4 and e>r-.5 and e>s]
 def active(time,early=False):
  z={}
  for s,e,n,v,u,at in drug:
   if s<time<=e and (not early or at<=r+1e-9):z.setdefault(n,[]).append((v,u))
  a={}
  for n,b in z.items():
   u=set(u for v,u in b)
   bad=len(u)!=1 or '' in u or 'unknown' in u or 'other' in u or any(v is None or not np.isfinite(v) or v<=0 for v,_ in b)
   a[n]=None if bad else (sum(v for v,_ in b),b[0][1])
  return a
 b=active(r); visible=active(r,True)
 points=sorted(set([r]+[t for s,e,*_ in drug for t in [s,e] if r<t<h+4]))
 flag=0; labels=[];j=0
 for k in range(6):
  while j<len(points) and points[j]<r+.5*(k+1)-1e-9:
   a=active(points[j]+1e-8);j+=1
   if set(a)-set(b):flag|=1
   if set(b)-set(a):flag|=2
   for n in set(a)&set(b):
    if a[n] is None or b[n] is None or a[n][1]!=b[n][1]:flag|=4
    elif not np.isclose(a[n][0],b[n][0],rtol=1e-4,atol=1e-9):flag|=1 if a[n][0]>b[n][0] else 2
  labels.append(4 if flag&4 else flag)
 assert i not in out
 out[i]=[int(bool(b)),int(bool(visible)),int(visible!=b),int('vasopressin' in b),*labels]
def save(n,keys):
 assert set(out)==set(range(n))
 a=np.array([out[i] for i in range(n)],dtype='i1')
 np.savez(P/(keys+'.npz'),co=a)
 print('Linked',keys,n,'prefix presence',a[:,0].sum(),'actions',np.bincount(a[:,4]))
 out.clear()
def run(site):
 # Reuse the archived cohort, timing and exact feature checks. Do not rewrite inputs.
 if site=='eicu':
  s=(L/'eicu_time.py').read_text('utf-8-sig')
  s=s.replace("P=H/'private'","P=scratch").replace('    f=P/',"    save(N,'link_eicu');return\n    f=P/")
  s=s.replace('for j,t in enumerate(h[good],k):','for j,t in enumerate(h[good],k):\n            audit(j,t,med)')
  # Recover units for non-NE using source spans. Conflicting units stay unknown.
  s=s.replace('NULL::double finish','NULL::double finish,NULL::varchar units').replace('least(until_t,cutoff)\\n','least(until_t,cutoff)\\n')
  s=s.replace('least(until_t,cutoff)\n        from spans join chosen using(sid)',"""least(until_t,cutoff),uom
        from spans join chosen using(sid)
        left join (select stay_id sid,family,t,case when count(distinct unit)=1 then min(unit) end uom
          from med.usable group by all) units using(sid,family,t)""")
  s=s.replace('cutoff,NULL,NULL,NULL,NULL,NULL from chosen','cutoff,NULL,NULL,NULL,NULL,NULL,NULL from chosen').replace('dose,finish from series','dose,finish,units from series').replace('name,dose,finish in chunk','name,dose,finish,unit in chunk').replace("else 'other'))","else (unit or 'unknown')))")
  env=dict(__name__='linkage',__file__=str(L/'eicu_time.py'),scratch=P,audit=audit,save=save)
  exec(compile(s,'link_eicu','exec'),env)
  env['main']()
 else:
  s=(L/'timecheck.py').read_text('utf-8-sig')
  s=s.replace('out[\'pre_dose\'][oi]=','audit(oi,tm,med[sid])\n                out[\'pre_dose\'][oi]=')
  env=dict(__name__='linkage',__file__=str(L/'timecheck.py'),audit=audit)
  sys.argv=sys.argv[:1]
  exec(compile(s,'link_mimic','exec'),env)
  for k in ['reserved','dev']:
   a,_,_,_=env['run'](k)
   old=np.load(L/'private/timecheck.npz')
   sl=slice(44215,None) if k=='reserved' else slice(0,44215)
   np.testing.assert_allclose(a['a60'],old['a60'][sl],equal_nan=True)
   save(len(a['a60']),'link_'+k)
if __name__=='__main__':run(sys.argv[1])
