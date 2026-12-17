"""Use only the shared model's development out-of-fold scores to fix the common budget."""
import numpy as np,json
v=np.load('data.npz')
b=v['b'];ix=v['pairs'].astype(int)
i,j,k=ix[:,:3].T
y=v['y'];w=v['ow'];u=v['w']
seeds=[1203,1204,1205]
oof=np.mean([np.load(f'pred_{s}.npz')['oof'] for s in seeds],0)+v['base']
def metric(a):
    e=a-y
    return [float(abs(e[i,k]-e[j,k]).mean()),float(np.average(abs(e),weights=w)),float(np.average(abs(e),weights=u))]
ref=metric(v['base']);metrics=[[metric(a) for a in model] for model in oof]
eligible=[k for k,q in enumerate(metrics[0]) if q[1]<=ref[1]+.02 and q[2]<=ref[2]+.02]
choice=min(eligible or range(5),key=lambda k:sum(metrics[0][k]))
report=dict(epochs=[5,10,20,40,80],selected=choice,eligible=eligible,reference=ref,dev=metrics)
print(report['epochs'][choice],ref,[a[choice] for a in metrics])
full=np.stack([np.load(f'pred_{s}.npz')['full'][:,choice] for s in seeds])
np.savez_compressed('chosen.npz',full=full,oof=oof[:,choice]-v['base'],selection=json.dumps(report))
