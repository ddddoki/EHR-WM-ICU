from aggregate import *
keys=select()
pack(keys)
# Omit nonscored events and redundant arrays, retain full precision.
for site in ['mimic','eicu']:
 z=np.load(H.parent/f'resiworld_review_p0_20261220/private/{site}_hold_gated.npz')
 active=z['valid']&z['aligned']
 for tab in ['hold','record','isolate']:
    r=np.load(P/f'{site}_{tab}_pred.npz')
    new={'mask':active}
    aliases={}
    for q in r.files:
        if q.startswith('sd_') and q!='sd_A':continue
        mask=r[q][...,active,:] if r[q].ndim>1 else r[q][active]
        src=next((k for k in new if new[k].shape==mask.shape and np.array_equal(new[k],mask)),None)
        if src is not None:aliases[q]=src
        else:new[q]=mask
    np.savez_compressed(P/f'{site}_{tab}_score.npz',**new,alias=np.array(json.dumps(aliases)))
