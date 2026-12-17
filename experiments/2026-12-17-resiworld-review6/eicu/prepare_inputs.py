"""Prepare anonymous model inputs only. All original labels and joins stay in local PRIVATE/."""
from pathlib import Path
import numpy as np, json
from cohort import PRIV, BLUE, ANCH

def make():
    d=dict(np.load(PRIV/'external.npz'))
    x,a=d['sx'],d['sa']
    xs=[x];actions=[a]
    # Reproducibility check against old frozen pools, do not transport observed responses.
    for k,files in [('eicu',(BLUE/'PRIVATE/eicu').glob('part*.npz'))]+[(k,ANCH.glob(k+'_[0-9]*.npz')) for k in ('prefix','absolute')]:
        old=[]
        for f in sorted(files):
            with np.load(f) as z:
                if 'sp' not in z:continue
                keep=np.isfinite(z['sy'][:,3:,1]).any(1)
                old.append([z[g][keep] for g in ('sx','sa','sp','sy','st','s_site')])
        ox,oa,op,oy,ot,os=(np.concatenate(v) for v in zip(*old))
        now=d['archive']==k
        assert np.array_equal(np.unique(op),np.unique(d['sp'][now]))
        # Ordered by stay, then event. Find full match on patient, action, targets and input.
        # A 15 min margin beyond 4 h excludes one event in the earliest archive.
        from collections import Counter
        def signature(p,xx,aa,y,t):
            return Counter((int(pid),xxi.tobytes(),aai.tobytes(),np.nan_to_num(yi).tobytes(),int(ti)) for pid,xxi,aai,yi,ti in zip(p,xx,aa,y,t))
        a1=signature(op,ox,oa,oy,ot)
        a2=signature(d['sp'][now],x[now],a[now],d['sy'][now],d['st'][now])
        print(k,'old/common/current',len(op),sum((a1&a2).values()),now.sum(),flush=True)
        if k=='eicu':
            xs.append(ox);actions.append(oa)
            np.savez_compressed(PRIV/'original.npz',p=op,y=oy,t=ot,site=os)
    # Same-patient, same-origin sensitivity to admission-weight conversion.
    # Scale history NE levels, prior NE changes and NE schedule only.
    for f in (.85,1.15):
        mask=d['absolute']; hx=x[mask].copy(); hu=a[mask].copy()
        hx[:,:,[9,11]]/=f;hu[:,:,0]/=f
        xs.append(hx);actions.append(hu)
    np.savez_compressed(PRIV/'inputs.npz',x=np.concatenate(xs),a=np.concatenate(actions))
    np.save(PRIV/'splits.npy',np.cumsum([len(v) for v in xs]))
if __name__=='__main__':make()
