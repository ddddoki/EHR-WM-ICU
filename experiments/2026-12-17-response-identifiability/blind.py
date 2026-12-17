"""Post hoc confirmation with unknown injected slope and separately retrained flexible predictors."""
from audit import *
from sklearn.linear_model import HuberRegressor
A=load('dev');T=load('reserved')
p=T['p'];w=wt(A['p']);y=T['y']
res={}
def adjust(X,y,V):
    return HuberRegressor(alpha=15,max_iter=500).fit(X,y,sample_weight=w).predict(V)
def versions(a):
    z=np.load('hidden_'+a['s']+'.npz')
    return [np.c_[a['original']-a['hold']],np.c_[a['d'],a['d']*np.sqrt(a['history'])],
        np.c_[z['available'],(z['updated']-a['b'])/10],np.c_[z['shift75'],(z['by75']-a['b'])/10]]
tr=versions(A);te=versions(T)
pr={'Original':T['original'],'Hold':T['hold']}
for name,base,ids in [('calibration','hold',[]),('contrast','hold',[0]),('action','hold',[1]),('hidden','hold',[2]),('hidden_action','hold',[1,2]),('visible75_action','hold',[1,3]),('origcal','original',[]),('orig_hidden','original',[2])]:
    def mat(a,v):return np.column_stack([(a[base]-75)/10,(a['b']-75)/10,a['h']]+[v[k] for k in ids])
    pr[name]=T[base]+adjust(mat(A,tr),A['y']-A[base],mat(T,te))
for subset,mask in [('all',p>=0),('late',te[2][:,0]>0),('no_late',te[2][:,0]==0)]:
    err={k:abs(v-y)[mask] for k,v in pr.items()}
    for l,r in [('orig_hidden','origcal'),('action','calibration'),('orig_hidden','Original'),('hidden_action','hidden'),('visible75_action','action'),('origcal','Original')]:
        err[l+'-'+r]=err[l]-err[r]
    res[subset]=means(p[mask],err)
save('calibration',res)
out={}
for scale in [0,1,2,4,8]:
    pred=[];Y=y+scale*T['d']
    for mode in ('history','dose'):
        x=features(A,mode);v=features(T,mode)
        target=A['y']-A['b']+scale*A['d']
        u=[forecast(x,target,A['p'],v,model) for model in ('ridge','hgb')]
        pred.append(T['b']+np.mean(u,axis=0))
    e0,e1=[abs(z-Y) for z in pred]
    out[str(scale)]=means(p,dict(base=e0,action=e1,gain=e0-e1,physical=abs(scale*T['d'])))['values']
    print(scale,out[str(scale)]['gain'],flush=True)
save('blind',out)
