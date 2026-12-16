"""Post-hoc response-only readouts with frozen hyperparameters."""
from evaluate import *
dev=dataset('dev');ev=dataset('reserved')
r,ref,y,w,tr,a,b=next(fitdata(dev,ev))
choice=json.loads((root/'selection.json').read_text())['choice']
pr=dict(np.load(root/'predictions.npz'))
for key in ['last','static','recent','longitudinal','stable']:
    X=memory(r,len(y),ref,choice['half'],key)
    z,_=update(X[:,12:],tr,y,w,a,choice['penalty'])
    pr['only_'+key]=z[~tr]
p=ev['p'];y=ev['y']
paired=compare(p,y,ev['pairs']['matched']['ids'],pr)
w=wts(p,np.arange(len(p)))
from paired import point
out=dict(paired=paired,overall={k:point(y,z,w) for k,z in pr.items()})
for k,v in pr.items():
    print(k,round(paired['models'][k][0],5),round(out['overall'][k]['auc'],6))
def contrast(y,p,q,base):
    u,idx,n=np.unique(p,return_inverse=True,return_counts=True)
    cases=[np.flatnonzero(idx==i) for i in range(len(u))]
    diffs=[]
    for z in cases:
        pos=z[y[z]>0];neg=z[y[z]==0]
        if len(pos)*len(neg)==0:continue
        def auc(v):
            d=v[pos,None]-v[neg]
            return np.mean((d>0)+.5*(d==0))
        diffs.append(auc(q)-auc(base))
    return [len(diffs),np.mean(diffs)]
out['all_pairs_delta']={k:contrast(y,p,v,pr['Logistic']) for k,v in pr.items()}
write('response_only.json',out)
