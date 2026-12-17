from evaluate_clock import *
from memory import update
out={}
data=[np.load(f'pre_{s}.npz') for s in (1203,1204,1205)]
X,Z,H=[np.mean([v[k] for v in data],0) for k in ('oof','index','hold')]
use=M['obs'].any(1)
wt=wts(p[use],np.arange(use.sum()))
out['state']=dict(auc=roc_auc_score(flag[use],Z[use,8],sample_weight=wt),
    abs_shift=np.average(abs(10*Z[use,9]),weights=wt),
    error=stats({'Full':abs(delta[use]-10*Z[use,9]),'Off':abs(delta[use])},p[use]))
for key,mask in [('early',M['stable']&(np.arange(8)<2)),('late',M['obs']&(np.arange(8)>=3))]:
    pick=mask.any(1)
    def avg(v):return np.where(mask,v,0).sum(1)[pick]/mask.sum(1)[pick]
    d=stats({'Full':avg(abs(y-Z[:,:8])),'Off':avg(abs(y-index['Original'])),'main':avg(abs(y-index['Full']))},p[pick])
    d['sep']=stats({'Full':avg(abs(Z[:,:8]-H)),'Off':avg(abs(index['Original']-hold['Original']))},p[pick])['models']
    out[key]=d
i,j,k,kind=M['pairs'].T
for key,mask in [('within',kind==1),('cross',kind==0)]:
    def loss(z):
        err=z-y
        return abs(err[i,k]-err[j,k])[mask]
    out[key]=stats({'Full':loss(Z[:,:8]),'Off':loss(index['Original']),'main':loss(index['Full'])},p[i[mask]],p[j[mask]] if key=='cross' else None)
dev,ev=dataset('dev'),dataset('reserved')
im=cohort('dev')[2];it=cohort('reserved')[2]
x=dev['x'].copy();z=ev['x'].copy()
w=wts(dev['p'],np.arange(len(x)))
def lr(x,z):return expit(z@logistic(x,dev['y'],w))
ps={'Logistic':lr(x,z)}
x[:,1]+=(X[im,3:8]-V['base'][im,3:]).mean(1)/10
z[:,1]+=(Z[it,3:8]-V['test_base'][it,3:]).mean(1)/10
ps['Staged']=lr(x,z)
# Fixed penalty, learned only from out-of-fold state summaries on development patients.
n=len(x);a=np.vstack([X[im,8:11],Z[it,8:11]]).astype(float)
a-=a[:n].mean(0)
posterior,coef=update(a,np.arange(len(a))<n,np.r_[dev['y'],np.full(len(z),np.nan)],np.r_[w,np.zeros(len(z))],np.vstack([x,z])@logistic(x,dev['y'],w),.03)
ps['Direct']=posterior[n:]
for key in ('Direct','Staged'):
    values=dict(ps);values['longitudinal']=values.pop(key)
    out[key]=compare(ev['p'],ev['y'],ev['pairs']['matched']['ids'],values)
    out[key]['overall']=point(ev['y'].astype(float),ps[key],wts(ev['p'],np.arange(len(z))))
    print(key,out[key]['models'],out[key]['delta']['Logistic'],out[key]['overall']['auc'])
for k in ('early','late','within','cross'):print(k,out[k]['differences']['Full']['Off'])
print(out['state']['auc'],out['state']['error']['models'])
write('stage.json',out)
