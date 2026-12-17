"""Reconstruct prior histories in the previous order, plus exact chart-available dose changes and MAP ages."""
import numpy as np,sys,hashlib,importlib.util,duckdb,csv,gzip,json
from pathlib import Path
from collections import defaultdict
H=Path(__file__).resolve().parent;B=H.parent;A=B/'csd_stage_a_20261126'
P=H/'PRIVATE';P.mkdir(exist_ok=True)
T=B/'csd_m1_two_stage_20261203'
spec=importlib.util.spec_from_file_location('prep',T/'prepare.py')
prep=importlib.util.module_from_spec(spec);spec.loader.exec_module(prep)
src=B/'resiworld_p0_feedback_20261216'/'landmark.py'
s=src.read_text(encoding='utf8')
defs=s[s.index('def registry('):s.index('            rt,rv=prep.timeline')]
defs=defs.replace("('hr','map')","('hr','map','rr','spo2','temperature_c')")
code=(B/'csd_m1_gru96_four_groups_20261203'/'prepare.py').read_text(encoding='utf8')
exec(code[code.index('def timeline('):code.index('    def labels(')].replace('def build(end,obs,meds):','def pre(end,obs,meds,tm):')+
     '    return features(np.nextafter(tm[:,None]-np.arange(47,-1,-1)/2,-np.inf))')
code=(B/'resiworld_longitudinal_20261217'/'past.py').read_text(encoding='utf8')
exec(code[:code.index('def link(')].replace('return m[ii]','return m[ii],t[ii]').replace('b=vals','b,_=vals').replace('        e=vals','        e,te=vals').replace('late=vals','late,tl=vals').replace('rv[j+1,1]])','rv[j+1,1],te-tm,tl-tm])'))
defs=defs.replace('    allrows=[];ahead=[]','''    lut=np.load(H/f"lookup_{s}.npz")["rows"]
    order=np.argsort(lut[:,0],kind="stable")
    lut=lut[order]
    remap=np.full(len(lut),-1)
    seen=[];obslist=[];step=[];check=[];count=0''')
defs+="""
            lo,hi=np.searchsorted(lut[:,0],[ij.start,ij.stop])
            if hi<=lo:continue
            rt,rv=prep.timeline(med[sid],True)
            ev=episodes(rt,rv,obs[sid],end)
            refclock=np.array([r[0] for r in ev])
            occ=times[lut[lo:hi,0].astype(int)-ij.start]-lut[lo:hi,1]
            ptr=np.abs(occ[:,None]-refclock).argmin(1)
            assert abs(occ-refclock[ptr]).max()<1e-7
            which,inv=np.unique(ptr,return_inverse=True)
            remap[order[lo:hi]]=count+inv
            seen.append(pre(end,obs[sid],med[sid],refclock[which]))
            for k in which:
                row=ev[k];tm=row[0];check.append(row[1:11])
                e,l=row[11:]
                for group,ages in enumerate((e,l)):
                    obslist.extend((count,group,age*60) for age in ages)
                ix=np.searchsorted(rt,tm,'right')
                assert rv[ix,0]==row[3]
                step.append([count,0,rv[ix,0],rv[ix,1]])
                for z in range(ix,np.searchsorted(rt,tm+4.25,'right')):
                    if np.max(abs(rv[z+1,:2]-rv[z,:2]))>1e-5:
                        step.append([count,(rt[z]-tm)*60,rv[z+1,0],rv[z+1,1]])
                count+=1
        print(s,b,count,flush=True)
    con.close()
    assert np.all(remap>=0) and len(check)==count
    xx=np.concatenate(seen)
    np.testing.assert_allclose(xx[:,-1,1]*15+75,np.array(check)[:,0],atol=1.e-4)
    np.savez_compressed(P/f'trace_{s}.npz',x=xx,obs=np.asarray(obslist),step=np.asarray(step),mapping=remap,check=np.asarray(check))
"""
exec(defs)
for split in sys.argv[1:]:run(split)
print("DONE")
