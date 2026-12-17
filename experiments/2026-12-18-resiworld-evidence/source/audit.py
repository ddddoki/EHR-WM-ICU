"""Check stream alignment against observable dose and MAP at the forecast boundary."""
from pathlib import Path
import numpy as np
import json,argparse
p=argparse.ArgumentParser()
p.add_argument('--frozen',required=True,type=Path)
p.add_argument('--raw',required=True,type=Path)
a=p.parse_args()
e=np.load(a.frozen); z=np.load(a.raw)
dt=z['dt']; dp=z['dp']; mp=z['mp']; mt=z['mt']
def verify_order(ptr,records):
    assert ptr[0]==0 and ptr[-1]==len(records) and np.all(np.diff(ptr)>=0)
    changes=np.diff(records[:,0]);mark=np.unique(ptr[1:-1])
    changes[mark[(mark>0)&(mark<len(records))]-1]=1.
    assert (changes>0).all()
verify_order(mp,mt);verify_order(dp,dt)
rows=np.diff(dp)>0
last=dt[dp[1:][rows]-1];x=e['x'][rows,-1]
ok=np.isfinite(last[:,2])&(x[:,8]==0)
assert (last[:,4]==x[:,2]).all()
assert np.all(np.abs(last[ok,2]-x[ok,1])<.0001)
def delay(v):
    return {str(i):float(q) for i,q in zip([25,50,75,95],np.percentile(v,[25,50,75,95]))}
print(json.dumps(dict(origins_with_drug_events=int(rows.sum()),matching_last_doses=int(ok.sum()),
       matching_last_co=int(len(last)),map_delay_minutes=delay(mt[:,1]-mt[:,0]),
       drug_delay_minutes=delay(dt[:,6]-dt[:,0]),missing_transition=int(np.isnan(dt).any(1).sum())),indent=2))
