"""Keep all delayed values outside the inference feature schema."""
from cohort import *
G=B/'resiworld_gain_20261217'
L=B/'resiworld_limit_20261217'
data=np.load(G/'data.npz')
out={};counts={}
for s in ('dev','reserved'):
    a=read(s);r=a['raw'];pre='' if s=='dev' else 'test_'
    idx=np.concatenate([np.load(B/'csd_full_revision_20261205'/f'f{f}_s1203/traj_oof.npz')['index'] for f in range(3)]) if s=='dev' else np.arange(len(r))
    z=np.load('hidden_'+s+'.npz')
    np.testing.assert_allclose(z['visible'][idx],r[:,1]*15+75,atol=.0001)
    prev=np.load(L/f'hidden_{s}.npz')
    for k in ('updated','available','visible','by75','age'):
        np.testing.assert_array_equal(z[k][idx][prev['rows']],prev[k])
    np.testing.assert_allclose(data[pre+'base'],a['indexmu']*15+75)
    np.testing.assert_allclose(data[pre+'hold'],a['holdmu']*15+75)
    # Last chart state and past observation counts/trends. Include only the history-only hold projection.
    x=np.c_[r,a['hist'][:,16:40],a['holdmu'][:,[0,3,7]],a['holdsd'][:,[0,3,7]]]
    assert x.shape[1]==64 and np.isfinite(x).all()
    out[pre+'x']=x
    for name in ['base','hold','du']:out[pre+name]=data[pre+name]
    flag=z['available'][idx]
    delta=z['updated'][idx]-z['visible'][idx]
    assert np.all(delta[flag==0]==0)
    counts[s]=dict(total=len(flag),late=int(flag.sum()),patients=len(np.unique(a['p'])))
    if s=='dev':
        for k in ('y','w','ow','fold'):out[k]=data[k]
        out['aux']=np.c_[flag,delta,wts(a['p'],np.arange(len(flag)))]
    else:
        np.savez_compressed('audit.npz',flag=flag,delta=delta)
assert set(k for k in out if k.startswith('test_'))=={'test_x','test_base','test_hold','test_du'}
np.savez_compressed('clock.npz',**{k:v.astype('f') for k,v in out.items()})
print(counts,flush=True)
Path('counts.json').write_text(json.dumps(counts,indent=2))
