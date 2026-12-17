"""Descriptive checks on expected hidden MAP and shared state, after all weights are fixed."""
from evaluate_clock import *
from sklearn.metrics import roc_auc_score
out={}
q=S['state'].astype('d')
mu=(q[:,:,:,0]*q[:,:,:,1]).mean(0)
late=flag
for key,mask in [('all',np.ones(len(flag),bool)),('delayed',late),('visible',~late),('matched_eligible',np.load(B/'resiworld_limit_20261217/hidden_reserved.npz')['rows'])]:
    pid=p[mask];w=wts(pid,np.arange(len(pid)))
    z=delta[mask]
    def mean(a):return np.average(a,weights=w)
    table={}
    for k,x in zip(ARMS,mu):
        u=x[mask]
        e=z-u
        den=np.sqrt(mean((u-mean(u))**2)*mean((z-mean(z))**2))
        table[k]=dict(mae=mean(abs(e)),rmse=mean(e**2)**.5,corr=mean((z-mean(z))*(u-mean(u)))/den if den>0 else None,
            abs_shift=mean(abs(u)),observed_abs_shift=mean(abs(z)))
    out[key]=table
# Same paired-bootstrap checks for sign of effective drug response and all 3 individual seeds
t=M['stable']&(np.arange(8)<2)
v=t.any(1)&(abs(V['test_du'])>.03)&(V['test_x'][:,13]>0)
def avg(x):return np.where(t,x,0).sum(1)[v]/t.sum(1)[v]
signed={k:(index[k]-hold[k])*np.sign(V['test_du'])[:,None] for k in index}
out['sign']=stats({k:avg(z>0) for k,z in signed.items()},p[v])
out['magnitude']=stats({k:avg(abs(z)) for k,z in signed.items()},p[v])
out['signed']=stats({k:avg(z) for k,z in signed.items()},p[v])
write('diagnostics.json',out)
