"""Local read-only linkage. Keep patient-level arrays in private/."""
import numpy as np,sys,os
from pathlib import Path
os.umask(0o077)
ROOT=Path(__file__).resolve().parent
D=ROOT.parent
P=ROOT/'private'; P.mkdir(exist_ok=True)
L=D/'resiworld_online_20261218'
out={}
# Columns are drug-specific exposure, mean rate (in separate units),
# unsupported exposure, step-ups and step-downs. Zero exposure is distinct.
NAMES=['vasopressin','epinephrine','phenylephrine','dopamine']
def audit(i,h,med):
 assert i not in out
 vals=np.zeros((56,4,5),np.float32)
 left=h-24;cut=h+1
 for s,at,e,name,v,unit in med:
    if name=='norepinephrine' or e<=left or s>=h+4 or e<=s:continue
    k=NAMES.index(name)
    u=(unit or '').strip().lower()
    if v is None or not np.isfinite(v) or v<=0:b=None
    elif k==0 and u in ('units/hour','units/hr','units/min'):b=v/(60 if u!='units/min' else 1)
    elif k!=0 and u in ('ug/kg/min','mcg/kg/min'):b=v
    else:b=None
    # Bins before minute 60 can only use information available by that cutoff.
    a=max(left,s,cut if at>cut+1e-9 else left)
    if a>=min(e,h+4):continue
    l=(a-left)*2;r=min(56.,(e-left)*2)
    ix=np.arange(max(0,int(l)),min(56,int(np.ceil(r))))
    time=(np.minimum(r,ix+1)-np.maximum(l,ix)).clip(0,1)
    vals[ix,k,0]+=time
    if b is None:vals[ix,k,2]+=time
    else:vals[ix,k,1]+=time*b
 # The scale of each rate is fixed before fitting. No population-equivalent conversions.
 vals[:,:,0]=np.minimum(vals[:,:,0],1.)
 vals[:,:,1]=np.log1p(np.minimum(30.,vals[:,:,1]/np.array([.04,.05,1.,5.])))
 vals[:,:,2]=np.minimum(vals[:,:,2],1.)
 u=vals[:,:,1]+.4*vals[:,:,0]
 d=np.diff(u,axis=0,prepend=u[:1])
 vals[:,:,3]=np.maximum(d,0)
 vals[:,:,4]=np.maximum(-d,0)
 out[i]=vals.astype(np.float16)
def save(n,keys):
 assert set(out)==set(range(n))
 x=np.stack([out[i] for i in range(n)])
 assert np.isfinite(x).all()
 np.savez_compressed(P/(keys+'.npz'),v=x)
 print(keys,x.shape,'active drug counts',(x[:,49,:,0]>0).sum(0),'unknown',(x[:,49,:,2]>0).sum(0),flush=True)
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
  s=s.replace('family,rate,least(until_t,cutoff),uom',"""family,
        case when uom='mcg/min' and family!='norepinephrine' and kg between 40 and 200 then rate/kg else rate end,
        least(until_t,cutoff),case when uom='mcg/min' and family!='norepinephrine' and kg between 40 and 200 then 'mcg/kg/min' else uom end""")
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
