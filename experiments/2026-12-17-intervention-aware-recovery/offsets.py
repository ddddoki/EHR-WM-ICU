from fit import dataset
from cohort import B
import numpy as np
for s in ('dev','reserved'):
    d=dataset(s)
    idx=np.concatenate([np.load(B/'csd_full_revision_20261205'/f'f{k}_s1203/traj_oof.npz')['index'] for k in range(3)]) if s=='dev' else None
    from cohort import cohort
    a,_,m,_,_=cohort(s)
    if idx is None:idx=np.arange(len(m))
    r=d['rows'];i=r[:,0].astype(int)
    # Only row offsets into the existing array and gaps. No patient key or absolute timestamps.
    rows=np.c_[idx[m][i],r[:,1]]
    np.savez_compressed(f'lookup_{s}.npz',rows=rows)
    print(s,len(rows))
