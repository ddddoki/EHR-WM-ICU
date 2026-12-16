"""Reuse prior event construction and assert exact order. All linked time values are durations."""
import numpy as np,sys,hashlib,importlib.util,duckdb,csv,gzip,json
from pathlib import Path
from collections import defaultdict
from past import episodes,link
H=Path(__file__).resolve().parent;B=H.parent;A=B/'csd_stage_a_20261126'
P=H/'PRIVATE';P.mkdir(exist_ok=True)
T=B/'csd_m1_two_stage_20261203'
spec=importlib.util.spec_from_file_location('prep',T/'prepare.py')
prep=importlib.util.module_from_spec(spec);spec.loader.exec_module(prep)
src=B/'resiworld_p0_feedback_20261216'/'landmark.py'
s=src.read_text(encoding='utf8')
defs=s[s.index('def registry('):s.index('            rt,rv=prep.timeline')]
defs+="""
            rt,rv=prep.timeline(med[sid],True)
            ev=episodes(rt,rv,obs[sid],end)
            for x in link(ev,times):
                x[0]+=ij.start
                allrows.append(x)
        print(s,b,len(allrows),flush=True)
    con.close()
    ref=np.load(src.parent/'PRIVATE'/f'land_{s}.npz')
    np.testing.assert_equal(ref['t'],t)
    assert hashlib.sha256(np.round(np.nan_to_num(y[:,:,1])*100).astype('<i4').tobytes()).digest()==ref['check'].tobytes()
    z=np.array(allrows,dtype='d')
    assert z[:,1].min()>4.25 and np.isfinite(z).all()
    np.savez_compressed(P/f'past_{s}.npz',rows=z,check=ref['check'])
"""
exec(defs)
for split in sys.argv[1:]:run(split)
print("DONE")
