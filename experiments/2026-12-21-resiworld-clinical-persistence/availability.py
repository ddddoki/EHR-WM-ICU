"""Exploratory check of how often replay departs from the neutral setting."""
from clinical import *
def main():
 t.set_num_threads(2)
 for site in ['mimic','eicu']:
    if site=='mimic':
        e=np.load(I.A/'events.npz')
        x=e['x'][44215:]
    else:x=np.load(I.E)['x'][:,:,[1,9,10,11,12,17,18,19,33]]
    mask=np.load(loc/f'{site}_hold_score.npz')['mask'][-len(x):]
    ref=np.load(ROOT/f'resiworld_review_p0_20261220/private/{site}_hold_gated.npz')
    if site=='mimic':mask=mask & np.isfinite(ref['y'][-len(x):]).any(1)
    print(x.shape,mask.shape,mask.sum())
    a=lam(t.as_tensor(x[mask],dtype=t.float32))[0].flatten().numpy()
    assert len(a)==(8956 if site=='mimic' else 6741)
    np.savez_compressed(loc/f'activity_{site}.npz',a=a)
    print(site,len(a),(a!=.5).sum(),(abs(a-.5)>=.1).sum())
if __name__=='__main__':main()
