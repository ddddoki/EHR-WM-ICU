"""Accept a private stream and verify frozen panel correspondence before releasing it."""
import io,os,sys,argparse,hashlib,json
from pathlib import Path
import numpy as np
os.umask(0o077)
def digest(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
ap=argparse.ArgumentParser()
ap.add_argument('--frozen',type=Path,required=True)
ap.add_argument('--dest',type=Path,required=True)
a=ap.parse_args()
buf=io.BytesIO(sys.stdin.buffer.read())
assert buf.getbuffer().nbytes>1000
z=dict(np.load(buf))
base=np.load(a.frozen);pid=base['pid'];x=base['x'];part=base['part']
sig=digest(np.column_stack([pid,np.nan_to_num(base['y'])*1000]).round().astype('<i8'))
assert str(z.pop('check'))==sig
mp,mt,dp,dt=[z[k] for k in ('mp','mt','dp','dt')]
assert len(mp)==len(dp)==len(pid)+1==67276
assert mp[-1]==len(mt) and dp[-1]==len(dt)
assert np.all((mt[:,0]>=-720)&(mt[:,0]<=mt[:,1])&(mt[:,1]<0))
assert np.all((dt[:,0]>=-720)&(dt[:,0]<=dt[:,6])&(dt[:,6]<0))
have=np.diff(mp)>0
assert np.allclose(mt[mp[1:][have]-1,2],x[have,-1,0]*15+75,atol=.0002)
assert np.allclose(mt[mp[1:][have]-1,0],-x[have,-1,6]*1440,atol=.001)
report={'matched':len(pid),'aligned_latest_map':int(have.sum()),'by_partition':{}}
for j,name in enumerate(['train','selection','test']):
    w=part==j
    report['by_partition'][name]=dict(origins=int(w.sum()),has_map=int(have[w].sum()),has_drug_change=int((np.diff(dp)[w]>0).sum()),
      ne_known=int(z['ne_known'][w].sum()),co_any=int(z['co_any'][w].sum()),co_changed=int(z['co_changed'][w].sum()))
report['events']=dict(map=len(mt),drug=len(dt),delayed_map=int((mt[:,1]>mt[:,0]).sum()),delayed_drug=int((dt[:,6]>dt[:,0]).sum()))
print(json.dumps(report,indent=2))
tmp=a.dest.with_suffix('.tmp.npz')
np.savez(tmp,**z)
tmp.replace(a.dest)
