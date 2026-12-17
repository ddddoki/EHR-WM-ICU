"""Diagnostic only. Require measurement before onset. Compare charted vs retrospectively latest."""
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
defs=defs.replace('    allrows=[];ahead=[]','''    sel=np.load(H/f"pick_{s}.npz")
    ix=sel['idx'];lookup=np.full(len(t),-1);lookup[ix]=np.arange(len(ix))
    out=np.full((len(ix),6),np.nan)''')
defs+="""
            v=sorted((t,rank,a,val) for k,t,a,val,rank in obs[sid] if k=='map' and 0<=t<=a<=end)
            if not v:continue
            clock,_,entered,value=np.array(v).T
            for q,tm in enumerate(times):
                k=lookup[ij.start+q]
                if k<0:continue
                right=np.searchsorted(clock,tm,'left')
                new=right-1
                old=np.flatnonzero(entered[:right]<tm)[-1]
                by=np.flatnonzero(entered[:right]<=tm+1.25)[-1]
                assert clock[new]<tm and clock[old]<tm and clock[by]<tm
                out[k]=[value[old],value[new],float(new!=old),tm-clock[new],value[by],float(by!=old)]
        print(s,b,flush=True)
    con.close()
    assert np.isfinite(out).all()
    np.savez_compressed(P/f'hidden_{s}.npz',rows=sel['rows'],visible=out[:,0],updated=out[:,1],
        available=out[:,2],age=out[:,3],by75=out[:,4],shift75=out[:,5])
"""
exec(defs)
for split in sys.argv[1:]:run(split)
print('done')
