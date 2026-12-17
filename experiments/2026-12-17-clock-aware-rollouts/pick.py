from model import *
import json
t.set_num_threads(2)
V=np.load('clock.npz')
seeds=[1203,1204,1205]
oof=sum(np.load(f'oof_{k}.npy')/3 for k in seeds)
def score(z):
    err=abs(z-V['y'])
    return [float(np.average(err,weights=V[k])) for k in ('ow','w')]
grid=[[score(q) for q in v] for v in oof]
choice=min(range(len(STEPS)),key=lambda i:sum(grid[-1][i]))
selection=dict(steps=STEPS,choice=STEPS[choice],metrics=['all','stable'],grid=dict(zip(ARMS,grid)),original=score(V['base']))
print(selection,flush=True)
@t.inference_mode()
def predict(seed,arm):
    d=t.load(f'{seed}_{arm}_{STEPS[choice]}.pt',weights_only=True,map_location='cpu')
    m=Clock().eval();m.load_state_dict(d['model'])
    x=((t.tensor(V['test_x'])-d['mean'])/d['sd']).clamp(-5,5)
    du,base,hold=[t.tensor(V['test_'+k]) for k in ['du','base','hold']]
    mu,h,logit,loc,sigma=m(x,du,base,hold,arm)
    z=m(x,t.zeros_like(du),hold,hold,arm)
    t.testing.assert_close(z[0],h,rtol=0,atol=0)
    for a,b in zip(z[2:],(logit,loc,sigma)):t.testing.assert_close(a,b,rtol=0,atol=0)
    return [mu.numpy(),h.numpy(),t.stack([logit.sigmoid(),loc*10,sigma*10],1).numpy()]
out=[[predict(k,arm) for arm in ARMS] for k in seeds]
a,b,c=[np.array([[item[i] for item in row] for row in out]) for i in range(3)]
assert all(np.isfinite(x).all() for x in [a,b,c])
np.savez_compressed('scores.npz',oof=oof[:,choice],index=a,hold=b,state=c,selection=json.dumps(selection))
print('EVALUATED')
