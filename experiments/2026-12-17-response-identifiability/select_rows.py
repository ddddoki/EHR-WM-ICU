"""Only row offsets for the audit. Run on the restricted workspace."""
from design import *
for s in ('dev','reserved'):
    a=load(s)
    idx=np.concatenate([np.load(B/'csd_full_revision_20261205'/f'f{f}_s1203/traj_oof.npz')['index'] for f in range(3)]) if s=='dev' else np.arange(23060)
    np.savez_compressed('pick_'+s+'.npz',idx=idx[a['i']],rows=a['i'])
